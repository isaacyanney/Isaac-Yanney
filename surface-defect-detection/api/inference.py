"""
Inference logic for defect detection.
"""

import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from typing import Dict, List, Any
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import get_resnet50, get_baseline_model, get_efficientnet_b0
from src.data.transforms import get_val_transforms


class DefectDetector:
    """
    Defect detection inference class.
    
    Args:
        model_path: Path to saved model checkpoint
        device: Device to run inference on ('cuda' or 'cpu')
        class_names: List of class names
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = None,
        class_names: List[str] = None
    ):
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Default class names
        if class_names is None:
            self.class_names = [
                "Crazing",
                "Inclusion",
                "Patches",
                "Pitted_surface",
                "Rolled-in_scale",
                "Scratches"
            ]
        else:
            self.class_names = class_names
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        # Get transforms
        self.transform = get_val_transforms(image_size=(224, 224))
        
        print(f"Model loaded on {self.device}")
    
    def _load_model(self, model_path: str) -> nn.Module:
        """Load model from checkpoint."""
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Determine model architecture from checkpoint or use default
        model_name = checkpoint.get('model_name', 'resnet50')
        num_classes = len(self.class_names)
        
        # Create model
        if model_name == 'baseline':
            model = get_baseline_model(num_classes=num_classes)
        elif model_name == 'resnet50':
            model = get_resnet50(num_classes=num_classes, pretrained=False)
        elif model_name == 'efficientnet_b0':
            model = get_efficientnet_b0(num_classes=num_classes, pretrained=False)
        else:
            # Default to ResNet50
            model = get_resnet50(num_classes=num_classes, pretrained=False)
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        
        return model
    
    @torch.no_grad()
    def predict(self, image: Image.Image) -> Dict[str, Any]:
        """
        Predict defect class for a single image.
        
        Args:
            image: PIL Image
        
        Returns:
            Dictionary with prediction results
        """
        # Convert PIL image to numpy array for albumentations
        image_np = np.array(image)
        
        # Apply transforms
        transformed = self.transform(image=image_np)
        image_tensor = transformed['image'].unsqueeze(0).to(self.device)
        
        # Forward pass
        outputs = self.model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        
        # Get prediction
        confidence, predicted_idx = torch.max(probabilities, 1)
        predicted_class = self.class_names[predicted_idx.item()]
        
        # Get all class probabilities
        class_probs = {
            class_name: float(prob)
            for class_name, prob in zip(self.class_names, probabilities[0])
        }
        
        return {
            'class_name': predicted_class,
            'class_idx': predicted_idx.item(),
            'confidence': confidence.item(),
            'probabilities': class_probs
        }
    
    @torch.no_grad()
    def predict_batch(self, images: List[Image.Image]) -> List[Dict[str, Any]]:
        """
        Predict defect classes for multiple images.
        
        Args:
            images: List of PIL Images
        
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for image in images:
            result = self.predict(image)
            results.append(result)
        
        return results
    
    @torch.no_grad()
    def predict_with_tta(self, image: Image.Image, n_tta: int = 5) -> Dict[str, Any]:
        """
        Predict with test-time augmentation for improved robustness.
        
        Args:
            image: PIL Image
            n_tta: Number of augmented predictions to average
        
        Returns:
            Dictionary with averaged prediction results
        """
        from src.data.transforms import get_tta_transforms
        
        tta_transforms = get_tta_transforms(image_size=(224, 224))
        image_np = np.array(image)
        
        all_probs = []
        
        # Apply each TTA transform
        for transform in tta_transforms[:n_tta]:
            transformed = transform(image=image_np)
            image_tensor = transformed['image'].unsqueeze(0).to(self.device)
            
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            all_probs.append(probabilities[0].cpu().numpy())
        
        # Average probabilities
        avg_probs = np.mean(all_probs, axis=0)
        predicted_idx = np.argmax(avg_probs)
        confidence = avg_probs[predicted_idx]
        
        class_probs = {
            class_name: float(prob)
            for class_name, prob in zip(self.class_names, avg_probs)
        }
        
        return {
            'class_name': self.class_names[predicted_idx],
            'class_idx': int(predicted_idx),
            'confidence': float(confidence),
            'probabilities': class_probs
        }
