#!/usr/bin/env python3
"""
YOLO11 Fine-tuning Script for Football Detection

Fine-tune YOLO11 model on custom football dataset for improved
player and ball detection accuracy.

Usage:
    python finetune_yolo11.py --dataset /path/to/dataset --epochs 100
    python finetune_yolo11.py --dataset /path/to/dataset --model-size large --batch 16
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

# Add parent directory to path for model imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.yolo11.config import YOLO11Config, MODEL_DESCRIPTIONS


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO11 for Football Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic fine-tuning
  python finetune_yolo11.py --dataset /path/to/dataset --epochs 100
  
  # Fine-tune with specific model size
  python finetune_yolo11.py --dataset /path/to/dataset --model-size large --epochs 50
  
  # Resume training from checkpoint
  python finetune_yolo11.py --resume /path/to/last.pt
        """
    )
    
    # Dataset options
    parser.add_argument(
        "--dataset", type=str,
        default="datasets",
        help="Path to dataset (default: datasets/)"
    )
    parser.add_argument(
        "--dataset-yaml", type=str,
        help="Path to custom dataset.yaml configuration"
    )
    
    # Model options
    parser.add_argument(
        "--model-size", type=str, default="xlarge",
        choices=["nano", "small", "medium", "large", "xlarge"],
        help="Base model size to fine-tune (default: xlarge)"
    )
    parser.add_argument(
        "--pretrained", type=str,
        help="Path to pretrained weights (optional)"
    )
    parser.add_argument(
        "--resume", type=str,
        help="Resume training from checkpoint"
    )
    
    # Training hyperparameters
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Number of training epochs (default: 100)"
    )
    parser.add_argument(
        "--batch", type=int, default=16,
        help="Batch size (default: 16)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Image size for training (default: 640)"
    )
    parser.add_argument(
        "--lr", type=float, default=0.01,
        help="Initial learning rate (default: 0.01)"
    )
    parser.add_argument(
        "--patience", type=int, default=50,
        help="Early stopping patience (default: 50)"
    )
    
    # Data augmentation
    parser.add_argument(
        "--augment", action="store_true", default=True,
        help="Enable data augmentation (default: True)"
    )
    parser.add_argument(
        "--no-augment", action="store_false", dest="augment",
        help="Disable data augmentation"
    )
    parser.add_argument(
        "--mosaic", type=float, default=1.0,
        help="Mosaic augmentation probability (default: 1.0)"
    )
    parser.add_argument(
        "--mixup", type=float, default=0.0,
        help="Mixup augmentation probability (default: 0.0)"
    )
    
    # Output options
    parser.add_argument(
        "--project", type=str, default="runs/train",
        help="Project directory for saving results"
    )
    parser.add_argument(
        "--name", type=str,
        help="Experiment name (default: auto-generated)"
    )
    
    # Device options
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Training device (default: auto)"
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Number of data loading workers (default: 8)"
    )
    
    return parser.parse_args()


def get_device(preference: str = "auto") -> str:
    """Determine the best available device."""
    import torch
    
    if preference != "auto":
        return preference
    
    if torch.cuda.is_available():
        return "0"  # YOLO uses GPU index
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def create_dataset_yaml(dataset_path: Path) -> Path:
    """Create dataset YAML configuration if not provided."""
    import yaml
    
    yaml_path = dataset_path / "dataset.yaml"
    
    if yaml_path.exists():
        return yaml_path
    
    # Auto-detect dataset structure
    train_path = dataset_path / "train" / "images"
    val_path = dataset_path / "valid" / "images"
    
    if not train_path.exists():
        train_path = dataset_path / "images" / "train"
    if not val_path.exists():
        val_path = dataset_path / "images" / "val"
    
    config = {
        "path": str(dataset_path),
        "train": str(train_path.relative_to(dataset_path)) if train_path.exists() else "train/images",
        "val": str(val_path.relative_to(dataset_path)) if val_path.exists() else "valid/images",
        "names": {
            0: "player",
            1: "ball",
        }
    }
    
    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Created dataset config: {yaml_path}")
    return yaml_path


def run_finetuning(args: argparse.Namespace):
    """Run YOLO11 fine-tuning."""
    from ultralytics import YOLO
    
    # Validate dataset
    if not args.dataset and not args.resume:
        print("Error: --dataset is required for training")
        print("Dataset will be added later. Use --help to see all options.")
        sys.exit(1)
    
    device = get_device(args.device)
    
    # Load or resume model
    if args.resume:
        print(f"Resuming training from: {args.resume}")
        model = YOLO(args.resume)
    else:
        config = YOLO11Config(model_size=args.model_size)
        model_path = args.pretrained or config.model_name
        print(f"Loading base model: {model_path}")
        print(f"  Size: {args.model_size} - {MODEL_DESCRIPTIONS[args.model_size]}")
        model = YOLO(model_path)
    
    # Dataset configuration
    dataset_path = Path(args.dataset)
    if args.dataset_yaml:
        data_yaml = args.dataset_yaml
    elif dataset_path.suffix == ".yaml":
        data_yaml = str(dataset_path)
    else:
        data_yaml = str(create_dataset_yaml(dataset_path))
    
    # Experiment name
    if args.name:
        exp_name = args.name
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"football_yolo11{args.model_size[0]}_{timestamp}"
    
    print(f"\nStarting fine-tuning...")
    print(f"  Dataset: {data_yaml}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch}")
    print(f"  Image size: {args.imgsz}")
    print(f"  Device: {device}")
    print(f"  Output: {args.project}/{exp_name}")
    print()
    
    # Training
    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr,
        patience=args.patience,
        device=device,
        workers=args.workers,
        project=args.project,
        name=exp_name,
        exist_ok=True,
        pretrained=True,
        augment=args.augment,
        mosaic=args.mosaic,
        mixup=args.mixup,
        save=True,
        save_period=10,
        val=True,
        plots=True,
    )
    
    # Save best model info
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Best model saved to: {args.project}/{exp_name}/weights/best.pt")
    print(f"Last model saved to: {args.project}/{exp_name}/weights/last.pt")
    
    return results


def main():
    """Main entry point."""
    args = parse_args()
    
    print("=" * 60)
    print("YOLO11 Fine-tuning for Football Detection")
    print("=" * 60)
    print(f"Model size: {args.model_size}")
    print(f"Dataset: {args.dataset}")
    print()
    
    try:
        run_finetuning(args)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
