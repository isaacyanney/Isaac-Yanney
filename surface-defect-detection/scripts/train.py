"""
Main training script for surface defect detection.
"""

import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data import SurfaceDefectDataset, get_train_transforms, get_val_transforms
from src.models import (
    get_baseline_model,
    get_resnet50,
    get_efficientnet_b0,
    print_model_summary,
    save_checkpoint,
    EarlyStopping
)
from src.training.losses import get_loss_function
from src.training.metrics import MetricsCalculator, AverageMeter
from tqdm import tqdm


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_model(config: dict) -> nn.Module:
    """Get model based on configuration."""
    model_name = config['model']['name']
    num_classes = config['data']['num_classes']
    pretrained = config['model']['pretrained']
    
    if model_name == 'baseline':
        model = get_baseline_model(num_classes=num_classes)
    elif model_name == 'resnet50':
        model = get_resnet50(num_classes=num_classes, pretrained=pretrained)
    elif model_name == 'efficientnet_b0':
        model = get_efficientnet_b0(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    use_amp: bool = False
) -> float:
    """Train for one epoch."""
    model.train()
    loss_meter = AverageMeter()
    
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        
        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, targets)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        
        loss_meter.update(loss.item(), images.size(0))
        pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}'})
    
    return loss_meter.avg


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list
) -> dict:
    """Validate model."""
    model.eval()
    loss_meter = AverageMeter()
    metrics_calc = MetricsCalculator(len(class_names), class_names)
    
    for images, targets in tqdm(val_loader, desc="Validating"):
        images = images.to(device)
        targets = targets.to(device)
        
        outputs = model(images)
        loss = criterion(outputs, targets)
        
        # Get predictions
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        
        # Update metrics
        loss_meter.update(loss.item(), images.size(0))
        metrics_calc.update(preds, targets, probs)
    
    # Compute metrics
    metrics = metrics_calc.compute()
    metrics['loss'] = loss_meter.avg
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train surface defect detection model")
    parser.add_argument('--config', type=str, default='configs/train_config.yaml',
                       help='Path to configuration file')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set seed
    torch.manual_seed(config['seed'])
    
    # Set device
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create datasets
    train_transform = get_train_transforms(tuple(config['data']['image_size']))
    val_transform = get_val_transforms(tuple(config['data']['image_size']))
    
    train_dataset = SurfaceDefectDataset(
        root_dir=config['data']['root_dir'],
        csv_file=config['data']['train_csv'],
        transform=train_transform,
        class_names=config['data']['class_names']
    )
    
    val_dataset = SurfaceDefectDataset(
        root_dir=config['data']['root_dir'],
        csv_file=config['data']['val_csv'],
        transform=val_transform,
        class_names=config['data']['class_names']
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory']
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory']
    )
    
    # Create model
    model = get_model(config)
    model = model.to(device)
    print_model_summary(model, config['model']['name'])
    
    # Get class weights if needed
    class_weights = None
    if config['training'].get('use_class_weights', False):
        class_weights = train_dataset.get_class_weights().to(device)
        print(f"Using class weights: {class_weights}")
    
    # Create loss function
    criterion = get_loss_function(
        config['training']['loss'],
        class_weights=class_weights
    )
    
    # Create optimizer
    optimizer_name = config['training']['optimizer'].lower()
    if optimizer_name == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=config['training']['learning_rate'],
            momentum=0.9,
            weight_decay=config['training']['weight_decay']
        )
    elif optimizer_name == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
    
    # Create scheduler
    scheduler_name = config['training'].get('scheduler', 'cosine')
    if scheduler_name == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['training']['num_epochs']
        )
    elif scheduler_name == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=10,
            gamma=0.1
        )
    
    # Early stopping
    early_stopping = None
    if config['training']['early_stopping']['enabled']:
        early_stopping = EarlyStopping(
            patience=config['training']['early_stopping']['patience'],
            min_delta=config['training']['early_stopping']['min_delta'],
            mode='max'  # Maximize validation metric
        )
    
    # Training loop
    best_metric = 0.0
    save_dir = Path(config['logging']['save_dir'])
    save_dir.mkdir(parents=True, exist_ok=True)
    
    for epoch in range(1, config['training']['num_epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['training']['num_epochs']}")
        print("-" * 60)
        
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch, config['training'].get('use_amp', False)
        )
        
        # Validate
        if epoch % config['validation']['frequency'] == 0:
            val_metrics = validate(
                model, val_loader, criterion, device,
                config['data']['class_names']
            )
            
            print(f"\nTrain Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}")
            print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"Val F1: {val_metrics['f1']:.4f}")
            
            # Check if best model
            metric_value = val_metrics[config['validation']['metric']]
            if metric_value > best_metric:
                best_metric = metric_value
                save_path = save_dir / 'best_model.pth'
                save_checkpoint(
                    model, optimizer, epoch, best_metric, str(save_path),
                    model_name=config['model']['name'],
                    config=config
                )
                print(f"✓ New best model saved! ({config['validation']['metric']}: {best_metric:.4f})")
            
            # Early stopping check
            if early_stopping:
                if early_stopping(metric_value):
                    print(f"\nEarly stopping triggered at epoch {epoch}")
                    break
        
        # Update learning rate
        scheduler.step()
    
    print("\nTraining complete!")
    print(f"Best {config['validation']['metric']}: {best_metric:.4f}")


if __name__ == '__main__':
    main()
