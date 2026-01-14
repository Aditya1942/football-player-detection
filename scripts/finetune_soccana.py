#!/usr/bin/env python3
"""
Soccana Model Fine-tuning Script

Fine-tune the Soccana model from HuggingFace on custom football dataset
for improved player and ball detection.

Model: Adit-jain/soccana
Dataset: Adit-jain/Soccana_player_ball_detection_v1

Usage:
    python finetune_soccana.py --epochs 50
    python finetune_soccana.py --epochs 100 --batch 16 --lr 0.001
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

# Add parent directory to path for model imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.soccana.config import SoccanaConfig


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune Soccana Model for Football Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic fine-tuning with default dataset
  python finetune_soccana.py --epochs 50
  
  # Fine-tune with custom settings
  python finetune_soccana.py --epochs 100 --batch 16 --lr 0.001
  
  # Resume from checkpoint
  python finetune_soccana.py --resume /path/to/checkpoint
        """
    )
    
    # Dataset options
    parser.add_argument(
        "--dataset", type=str,
        default="datasets",
        help="Path to dataset (default: datasets/)"
    )
    parser.add_argument(
        "--download-dataset", action="store_true",
        help="Download dataset before training if not present"
    )
    
    # Model options
    parser.add_argument(
        "--model-id", type=str, default="Adit-jain/soccana",
        help="HuggingFace model ID (default: Adit-jain/soccana)"
    )
    parser.add_argument(
        "--pretrained", type=str,
        help="Path to local pretrained weights"
    )
    parser.add_argument(
        "--resume", type=str,
        help="Resume training from checkpoint"
    )
    
    # Training hyperparameters
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of training epochs (default: 50)"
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
        "--lr", type=float, default=0.001,
        help="Initial learning rate (default: 0.001)"
    )
    parser.add_argument(
        "--patience", type=int, default=20,
        help="Early stopping patience (default: 20)"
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
    
    # Output options
    parser.add_argument(
        "--project", type=str, default="runs/soccana",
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
        return "0"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def download_dataset_if_needed(dataset_path: Path) -> bool:
    """Check and download dataset if needed."""
    if dataset_path.exists() and any(dataset_path.iterdir()):
        print(f"Dataset found at: {dataset_path}")
        return True
    
    print("Dataset not found. Please run the download script first:")
    print("  python scripts/download_soccana_dataset.py")
    return False


def create_dataset_yaml(dataset_path: Path) -> Path:
    """Create or verify dataset YAML configuration."""
    import yaml
    
    yaml_path = dataset_path / "dataset.yaml"
    
    if yaml_path.exists():
        print(f"Using existing dataset config: {yaml_path}")
        return yaml_path
    
    # Create default configuration for Soccana dataset
    config = {
        "path": str(dataset_path.absolute()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {
            0: "player",
            1: "ball",
        },
        "nc": 2,  # number of classes
    }
    
    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Created dataset config: {yaml_path}")
    return yaml_path


def download_soccana_model(config: SoccanaConfig) -> Path:
    """Download Soccana model from HuggingFace."""
    from huggingface_hub import hf_hub_download
    
    print(f"Downloading Soccana model: {config.model_id}")
    
    # Soccana model is at Model/weights/best.pt in the repo
    model_path = hf_hub_download(
        repo_id=config.model_id,
        filename="Model/weights/best.pt",
        cache_dir=str(config.cache_dir) if config.cache_dir else None,
    )
    return Path(model_path)


def run_finetuning(args: argparse.Namespace):
    """Run Soccana model fine-tuning."""
    from ultralytics import YOLO
    
    device = get_device(args.device)
    dataset_path = Path(args.dataset)
    
    # Check dataset
    if args.download_dataset:
        # Import and run download
        from download_soccana_dataset import download_dataset
        download_dataset(dataset_path)
    
    if not download_dataset_if_needed(dataset_path):
        sys.exit(1)
    
    # Create dataset configuration
    data_yaml = str(create_dataset_yaml(dataset_path))
    
    # Load model
    config = SoccanaConfig(model_id=args.model_id)
    
    if args.resume:
        print(f"Resuming training from: {args.resume}")
        model = YOLO(args.resume)
    elif args.pretrained:
        print(f"Loading pretrained weights: {args.pretrained}")
        model = YOLO(args.pretrained)
    else:
        model_path = download_soccana_model(config)
        print(f"Loaded Soccana model from: {model_path}")
        model = YOLO(str(model_path))
    
    # Experiment name
    if args.name:
        exp_name = args.name
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"soccana_finetune_{timestamp}"
    
    print(f"\nStarting Soccana fine-tuning...")
    print(f"  Model: {config.model_id}")
    print(f"  Dataset: {data_yaml}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch}")
    print(f"  Image size: {args.imgsz}")
    print(f"  Learning rate: {args.lr}")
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
        save=True,
        save_period=5,
        val=True,
        plots=True,
    )
    
    # Save results
    print("\n" + "=" * 60)
    print("Fine-tuning Complete!")
    print("=" * 60)
    print(f"Best model saved to: {args.project}/{exp_name}/weights/best.pt")
    print(f"Last model saved to: {args.project}/{exp_name}/weights/last.pt")
    
    return results


def main():
    """Main entry point."""
    args = parse_args()
    
    print("=" * 60)
    print("Soccana Model Fine-tuning")
    print("=" * 60)
    print(f"Model: {args.model_id}")
    print(f"Dataset: {args.dataset}")
    print()
    
    try:
        run_finetuning(args)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
