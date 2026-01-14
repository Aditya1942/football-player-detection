#!/usr/bin/env python3
"""
🎓 Fine-tune YOLO for Football Detection
========================================

Train a custom model specifically for football player and ball detection.
This will improve accuracy significantly compared to the general COCO model.

Datasets for football detection:
1. SoccerNet - https://www.soccer-net.org/
2. Roboflow Football Datasets - https://universe.roboflow.com/search?q=football
3. Custom annotated data using Roboflow or Label Studio

Usage:
    # Train on custom dataset
    python train_football_model.py --data path/to/data.yaml --epochs 100
    
    # Resume training
    python train_football_model.py --resume path/to/last.pt
    
    # Export optimized model
    python train_football_model.py --export path/to/best.pt
"""

import argparse
import os
from ultralytics import YOLO


def create_sample_data_yaml():
    """Create a sample data.yaml for reference."""
    sample = '''# Football Detection Dataset
# Save this as data.yaml in your dataset folder

# Paths (relative to this yaml file)
train: train/images
val: val/images
test: test/images  # optional

# Number of classes
nc: 3

# Class names
names:
  0: player
  1: ball
  2: goalkeeper  # optional, can merge with player

# Notes:
# - Images should be in train/images, val/images, test/images
# - Labels should be in train/labels, val/labels, test/labels  
# - Label format: class_id x_center y_center width height (normalized 0-1)
# - Example label line: "0 0.5 0.5 0.1 0.2"

# Recommended dataset structure:
# dataset/
# ├── data.yaml
# ├── train/
# │   ├── images/
# │   │   ├── frame_001.jpg
# │   │   └── ...
# │   └── labels/
# │       ├── frame_001.txt
# │       └── ...
# ├── val/
# │   ├── images/
# │   └── labels/
# └── test/  (optional)
#     ├── images/
#     └── labels/
'''
    return sample


def train_model(
    data_yaml: str,
    model_size: str = "nano",
    epochs: int = 100,
    batch_size: int = 16,
    imgsz: int = 640,
    device: str = None,
    project: str = "football_models",
    name: str = "train"
):
    """
    Train YOLO model on football dataset.
    
    Args:
        data_yaml: Path to data.yaml file
        model_size: Base model size (nano, small, medium, large)
        epochs: Number of training epochs
        batch_size: Batch size
        imgsz: Image size for training
        device: Device to train on
        project: Project name for saving
        name: Run name
    """
    # Load base model
    model_map = {
        "nano": "yolo11n.pt",
        "small": "yolo11s.pt", 
        "medium": "yolo11m.pt",
        "large": "yolo11l.pt",
        "xlarge": "yolo11x.pt"
    }
    
    base_model = model_map.get(model_size, "yolo11n.pt")
    print(f"📦 Loading base model: {base_model}")
    
    model = YOLO(base_model)
    
    # Train
    print(f"\n🏋️ Starting training...")
    print(f"   Dataset: {data_yaml}")
    print(f"   Epochs: {epochs}")
    print(f"   Batch size: {batch_size}")
    print(f"   Image size: {imgsz}")
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        project=project,
        name=name,
        
        # Augmentation for football
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        
        # Training params
        patience=50,
        save=True,
        save_period=10,
        
        # Optimizer
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        
        # For small objects (ball)
        box=7.5,  # box loss weight
        cls=0.5,  # classification loss weight
    )
    
    print(f"\n✅ Training complete!")
    print(f"📁 Best model saved to: {project}/{name}/weights/best.pt")
    
    return results


def export_model(model_path: str, format: str = "onnx"):
    """
    Export trained model to optimized format.
    
    Args:
        model_path: Path to trained .pt model
        format: Export format (onnx, coreml, tflite, etc.)
    """
    print(f"📤 Exporting model: {model_path}")
    print(f"   Format: {format}")
    
    model = YOLO(model_path)
    
    # Export
    exported = model.export(
        format=format,
        imgsz=640,
        half=True,  # FP16 for speed
        simplify=True
    )
    
    print(f"✅ Exported to: {exported}")
    return exported


def validate_model(model_path: str, data_yaml: str):
    """Validate model on test set."""
    print(f"🔍 Validating model: {model_path}")
    
    model = YOLO(model_path)
    results = model.val(data=data_yaml)
    
    print("\n📊 Validation Results:")
    print(f"   mAP50: {results.box.map50:.3f}")
    print(f"   mAP50-95: {results.box.map:.3f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="🎓 Train YOLO for Football Detection"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train model")
    train_parser.add_argument("--data", type=str, required=True,
                              help="Path to data.yaml")
    train_parser.add_argument("--model", type=str, default="nano",
                              choices=["nano", "small", "medium", "large"],
                              help="Base model size")
    train_parser.add_argument("--epochs", type=int, default=100,
                              help="Training epochs")
    train_parser.add_argument("--batch", type=int, default=16,
                              help="Batch size")
    train_parser.add_argument("--imgsz", type=int, default=640,
                              help="Image size")
    train_parser.add_argument("--device", type=str, default=None,
                              help="Device (cuda, mps, cpu)")
    train_parser.add_argument("--name", type=str, default="football",
                              help="Run name")
    
    # Export command
    export_parser = subparsers.add_parser("export", help="Export model")
    export_parser.add_argument("--model", type=str, required=True,
                               help="Path to trained model")
    export_parser.add_argument("--format", type=str, default="onnx",
                               choices=["onnx", "coreml", "tflite", "openvino"],
                               help="Export format")
    
    # Validate command
    val_parser = subparsers.add_parser("validate", help="Validate model")
    val_parser.add_argument("--model", type=str, required=True,
                            help="Path to model")
    val_parser.add_argument("--data", type=str, required=True,
                            help="Path to data.yaml")
    
    # Sample command
    sample_parser = subparsers.add_parser("sample", 
                                          help="Show sample data.yaml")
    
    args = parser.parse_args()
    
    if args.command == "train":
        train_model(
            data_yaml=args.data,
            model_size=args.model,
            epochs=args.epochs,
            batch_size=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            name=args.name
        )
        
    elif args.command == "export":
        export_model(args.model, args.format)
        
    elif args.command == "validate":
        validate_model(args.model, args.data)
        
    elif args.command == "sample":
        print(create_sample_data_yaml())
        
    else:
        parser.print_help()
        print("\n" + "="*50)
        print("📚 QUICK START GUIDE")
        print("="*50)
        print("""
1. Get a football dataset:
   - Roboflow: https://universe.roboflow.com/search?q=soccer%20player
   - SoccerNet: https://www.soccer-net.org/
   - Or annotate your own with Roboflow/CVAT

2. Prepare data.yaml:
   python train_football_model.py sample > data.yaml

3. Train:
   python train_football_model.py train --data data.yaml --epochs 100

4. Use your model:
   python run_football.py --video match.mp4 --custom-model football_models/football/weights/best.pt
""")


if __name__ == "__main__":
    main()
