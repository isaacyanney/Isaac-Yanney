"""
Preview: How to use metrics in train.py
This demonstrates the clean "contract" for metrics in training loop.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.metrics import EpochMetricAccumulator, format_metrics_for_logging


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_classes: int,
    class_names: list[str],
) -> dict:
    """
    Train for one epoch.
    
    Clean contract:
    - Model returns logits
    - Metrics computed from logits
    - No metric logic inside the training loop
    """
    model.train()
    
    # Initialize metric accumulator
    train_metrics = EpochMetricAccumulator(num_classes=num_classes)
    
    epoch_loss = 0.0
    
    for batch_idx, (images, targets) in enumerate(train_loader):
        images = images.to(device)
        targets = targets.to(device)
        
        # Forward pass - model returns logits
        logits = model(images)
        loss = criterion(logits, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update metrics accumulator with logits
        train_metrics.update(logits, targets, store_logits=True)
        
        epoch_loss += loss.item()
    
    # Compute all metrics at epoch end
    metrics = train_metrics.compute(class_names=class_names, compute_top2=False)
    
    # Format for logging
    metrics_dict = format_metrics_for_logging(metrics)
    metrics_dict['loss'] = epoch_loss / len(train_loader)
    
    return metrics_dict


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    class_names: list[str],
) -> dict:
    """
    Validate model.
    
    Same clean contract as training.
    """
    model.eval()
    
    # Initialize metric accumulator
    val_metrics = EpochMetricAccumulator(num_classes=num_classes)
    
    epoch_loss = 0.0
    
    for images, targets in val_loader:
        images = images.to(device)
        targets = targets.to(device)
        
        # Forward pass - model returns logits
        logits = model(images)
        loss = criterion(logits, targets)
        
        # Update metrics accumulator
        val_metrics.update(logits, targets, store_logits=True)
        
        epoch_loss += loss.item()
    
    # Compute all metrics at epoch end
    metrics = val_metrics.compute(class_names=class_names, compute_top2=False)
    
    # Format for logging
    metrics_dict = format_metrics_for_logging(metrics)
    metrics_dict['loss'] = epoch_loss / len(val_loader)
    
    # Add per-class metrics for analysis
    for class_name, class_metrics in metrics.per_class.items():
        metrics_dict[f'{class_name}_f1'] = class_metrics['f1']
        metrics_dict[f'{class_name}_precision'] = class_metrics['precision']
        metrics_dict[f'{class_name}_recall'] = class_metrics['recall']
    
    return metrics_dict


def training_loop_example():
    """
    Example training loop showing how everything fits together.
    """
    # Setup (abbreviated)
    model = None  # Your model
    train_loader = None  # Your train loader
    val_loader = None  # Your val loader
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    num_classes = 6
    class_names = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
    
    # Training
    best_f1_macro = 0.0
    patience = 5
    patience_counter = 0
    
    for epoch in range(50):
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, num_classes, class_names
        )
        
        # Validate
        val_metrics = validate(
            model, val_loader, criterion, device, num_classes, class_names
        )
        
        # Log
        print(f"Epoch {epoch+1}")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, "
              f"F1-Macro: {train_metrics['f1_macro']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.4f}, "
              f"F1-Macro: {val_metrics['f1_macro']:.4f}, "
              f"Bal-Acc: {val_metrics['balanced_accuracy']:.4f}")
        
        # Early stopping on Macro F1 (PRIMARY METRIC)
        if val_metrics['f1_macro'] > best_f1_macro:
            best_f1_macro = val_metrics['f1_macro']
            patience_counter = 0
            # Save checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1_macro': best_f1_macro,
            }, 'best_model.pth')
            print(f"  ✓ New best F1-Macro: {best_f1_macro:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        # Per-class analysis (optional, for debugging)
        if epoch % 5 == 0:
            print("  Per-class F1:")
            for class_name in class_names:
                f1 = val_metrics[f'{class_name}_f1']
                print(f"    {class_name}: {f1:.4f}")


if __name__ == "__main__":
    """
    Key Points:
    
    1. CLEAN CONTRACT:
       - Model returns logits
       - Metrics computed from logits
       - No metric logic inside training loop
    
    2. PRIMARY METRIC:
       - Use val_metrics['f1_macro'] for model selection
       - NOT accuracy, NOT loss
    
    3. ACCUMULATOR PATTERN:
       - Initialize: EpochMetricAccumulator(num_classes)
       - During epoch: update(logits, targets)
       - At epoch end: compute(class_names)
    
    4. LOGGING:
       - format_metrics_for_logging() for clean output
       - Per-class metrics for debugging hard classes
    
    5. EARLY STOPPING:
       - Monitor val_metrics['f1_macro']
       - Save checkpoint when new best found
    """
    print(__doc__)
