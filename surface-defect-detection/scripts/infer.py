"""
Simple inference script for command-line use.
"""

import argparse
import torch
from PIL import Image
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from api.inference import DefectDetector


def main():
    parser = argparse.ArgumentParser(description="Run inference on surface defect images")
    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--model', type=str, default='models/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to run inference on')
    parser.add_argument('--tta', action='store_true',
                       help='Use test-time augmentation')
    
    args = parser.parse_args()
    
    # Check if image exists
    if not Path(args.image).exists():
        print(f"Error: Image not found: {args.image}")
        return
    
    # Check if model exists
    if not Path(args.model).exists():
        print(f"Error: Model not found: {args.model}")
        return
    
    # Load image
    print(f"Loading image: {args.image}")
    image = Image.open(args.image).convert('RGB')
    
    # Initialize detector
    print(f"Loading model: {args.model}")
    detector = DefectDetector(model_path=args.model, device=args.device)
    
    # Run inference
    print("\nRunning inference...")
    if args.tta:
        result = detector.predict_with_tta(image)
        print("(Using test-time augmentation)")
    else:
        result = detector.predict(image)
    
    # Print results
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    print(f"Predicted Class: {result['class_name']}")
    print(f"Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
    print("\nClass Probabilities:")
    print("-"*60)
    
    # Sort probabilities
    sorted_probs = sorted(
        result['probabilities'].items(),
        key=lambda x: x[1],
        reverse=True
    )
    
    for class_name, prob in sorted_probs:
        bar = "█" * int(prob * 50)
        print(f"{class_name:20s}: {prob:.4f} |{bar}")
    
    print("="*60)


if __name__ == '__main__':
    main()
