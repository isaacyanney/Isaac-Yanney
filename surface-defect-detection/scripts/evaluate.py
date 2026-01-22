"""
Model evaluation script.
"""

import argparse
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.data import SurfaceDefectDataset, get_val_transforms
from src.models import load_checkpoint, get_resnet50, get_baseline_model
from src.training.metrics import MetricsCalculator
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import json


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    class_names: list
) -> dict:
    """Evaluate model on test set."""
    model.eval()
    
    metrics_calc = MetricsCalculator(len(class_names), class_names)
    
    for images, targets in test_loader:
        images = images.to(device)
        targets = targets.to(device)
        
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        
        metrics_calc.update(preds, targets, probs)
    
    return metrics_calc


def plot_confusion_matrix(cm: np.ndarray, class_names: list, save_path: str = None):
    """Plot confusion matrix."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Evaluate surface defect detection model")
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/train_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--output-dir', type=str, default='evaluation_results',
                       help='Directory to save evaluation results')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create test dataset
    test_transform = get_val_transforms(tuple(config['data']['image_size']))
    test_dataset = SurfaceDefectDataset(
        root_dir=config['data']['root_dir'],
        csv_file=config['data']['test_csv'],
        transform=test_transform,
        class_names=config['data']['class_names']
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['num_workers']
    )
    
    # Load model
    print(f"Loading model from {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)
    
    model_name = checkpoint.get('model_name', 'resnet50')
    if model_name == 'baseline':
        model = get_baseline_model(num_classes=len(config['data']['class_names']))
    else:
        model = get_resnet50(num_classes=len(config['data']['class_names']), pretrained=False)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    # Evaluate
    print("\nEvaluating model on test set...")
    metrics_calc = evaluate_model(model, test_loader, device, config['data']['class_names'])
    
    # Compute metrics
    metrics = metrics_calc.compute()
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision (weighted): {metrics['precision']:.4f}")
    print(f"Recall (weighted): {metrics['recall']:.4f}")
    print(f"F1-Score (weighted): {metrics['f1']:.4f}")
    print("\n" + "="*60)
    
    # Print classification report
    print("\nDetailed Classification Report:")
    print(metrics_calc.get_classification_report())
    
    # Print per-class accuracy
    print("\nPer-Class Accuracy:")
    per_class_acc = metrics_calc.get_per_class_accuracy()
    for class_name, acc in per_class_acc.items():
        print(f"  {class_name}: {acc:.4f}")
    
    # Save metrics to JSON
    metrics_path = output_dir / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")
    
    # Plot and save confusion matrix
    cm = metrics_calc.get_confusion_matrix()
    cm_path = output_dir / 'confusion_matrix.png'
    plot_confusion_matrix(cm, config['data']['class_names'], str(cm_path))
    
    # Save confusion matrix data
    np.save(output_dir / 'confusion_matrix.npy', cm)
    
    print(f"\nAll results saved to {output_dir}")


if __name__ == '__main__':
    main()
