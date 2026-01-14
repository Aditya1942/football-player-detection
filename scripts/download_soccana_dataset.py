#!/usr/bin/env python3
"""
Soccana Dataset Download Script

Downloads the Soccana player and ball detection dataset from HuggingFace
and sets it up in YOLO format for training.

Dataset: Adit-jain/Soccana_player_ball_detection_v1

Usage:
    python download_soccana_dataset.py
    python download_soccana_dataset.py --output /custom/path
"""

import argparse
import sys
import os
from pathlib import Path
from typing import Optional


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Download Soccana Dataset from HuggingFace",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download to default location
  python download_soccana_dataset.py
  
  # Download to custom path
  python download_soccana_dataset.py --output /path/to/datasets/soccana
  
  # Force re-download
  python download_soccana_dataset.py --force
        """
    )
    
    parser.add_argument(
        "--output", type=str,
        default="datasets",
        help="Output directory for dataset (default: datasets/)"
    )
    parser.add_argument(
        "--dataset-id", type=str,
        default="Adit-jain/Soccana_player_ball_detection_v1",
        help="HuggingFace dataset ID"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-download even if dataset exists"
    )
    parser.add_argument(
        "--verify", action="store_true",
        help="Verify dataset integrity after download"
    )
    
    return parser.parse_args()


def check_dependencies():
    """Check if required packages are installed."""
    missing = []
    
    try:
        import datasets
    except ImportError:
        missing.append("datasets")
    
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        missing.append("huggingface_hub")
    
    try:
        from tqdm import tqdm
    except ImportError:
        missing.append("tqdm")
    
    if missing:
        print("Missing required packages. Install them with:")
        print(f"  pip install {' '.join(missing)}")
        sys.exit(1)


def download_dataset(
    output_dir: Path,
    dataset_id: str = "Adit-jain/Soccana_player_ball_detection_v1",
    force: bool = False
) -> Path:
    """
    Download Soccana dataset from HuggingFace.
    
    Args:
        output_dir: Directory to save the dataset
        dataset_id: HuggingFace dataset ID
        force: Force re-download if dataset exists
        
    Returns:
        Path to the downloaded dataset
    """
    from datasets import load_dataset
    from tqdm import tqdm
    import shutil
    
    output_dir = Path(output_dir)
    
    # Check if dataset already exists
    if output_dir.exists() and not force:
        if any(output_dir.iterdir()):
            print(f"Dataset already exists at: {output_dir}")
            print("Use --force to re-download")
            return output_dir
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading dataset: {dataset_id}")
    print(f"Output directory: {output_dir}")
    print()
    
    try:
        # Load dataset from HuggingFace
        dataset = load_dataset(dataset_id)
        
        print(f"Dataset loaded successfully!")
        print(f"Splits available: {list(dataset.keys())}")
        
        # Process each split
        for split_name in dataset.keys():
            split_data = dataset[split_name]
            print(f"\nProcessing {split_name} split ({len(split_data)} samples)...")
            
            # Create directories
            split_dir = output_dir / split_name
            images_dir = split_dir / "images"
            labels_dir = split_dir / "labels"
            images_dir.mkdir(parents=True, exist_ok=True)
            labels_dir.mkdir(parents=True, exist_ok=True)
            
            # Process samples
            for idx, sample in enumerate(tqdm(split_data, desc=f"  {split_name}")):
                # Save image
                if "image" in sample:
                    image = sample["image"]
                    image_path = images_dir / f"{idx:06d}.jpg"
                    image.save(image_path)
                
                # Save labels (YOLO format)
                if "objects" in sample:
                    labels = []
                    for obj in sample["objects"]:
                        # Convert to YOLO format: class_id x_center y_center width height
                        bbox = obj.get("bbox", obj.get("bounding_box", []))
                        if len(bbox) >= 4:
                            class_id = obj.get("category_id", obj.get("class_id", 0))
                            x_center = (bbox[0] + bbox[2]) / 2
                            y_center = (bbox[1] + bbox[3]) / 2
                            width = bbox[2] - bbox[0]
                            height = bbox[3] - bbox[1]
                            labels.append(f"{class_id} {x_center} {y_center} {width} {height}")
                    
                    label_path = labels_dir / f"{idx:06d}.txt"
                    with open(label_path, "w") as f:
                        f.write("\n".join(labels))
        
        # Create dataset.yaml
        create_dataset_yaml(output_dir)
        
        print("\n" + "=" * 60)
        print("Download Complete!")
        print("=" * 60)
        print(f"Dataset saved to: {output_dir}")
        
        return output_dir
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nTrying alternative download method...")
        return download_dataset_alternative(output_dir, dataset_id)


def download_dataset_alternative(output_dir: Path, dataset_id: str) -> Path:
    """
    Alternative download method using huggingface_hub directly.
    """
    from huggingface_hub import snapshot_download
    import zipfile
    
    print(f"Downloading dataset files from: {dataset_id}")
    
    try:
        # Download entire repository
        local_dir = snapshot_download(
            repo_id=dataset_id,
            repo_type="dataset",
            local_dir=str(output_dir),
        )
        
        print(f"Dataset downloaded to: {local_dir}")
        
        # Check for V1.zip and extract it
        zip_path = output_dir / "V1.zip"
        if zip_path.exists():
            print(f"Extracting {zip_path}...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(output_dir)
            print("Extraction complete!")
        
        # Create dataset.yaml pointing to V1 folder
        v1_dir = output_dir / "V1"
        if v1_dir.exists():
            create_dataset_yaml_for_v1(output_dir, v1_dir)
        else:
            create_dataset_yaml(output_dir)
        
        return Path(local_dir)
        
    except Exception as e:
        print(f"Error with alternative download: {e}")
        raise


def create_dataset_yaml_for_v1(dataset_dir: Path, v1_dir: Path) -> Path:
    """Create dataset.yaml for V1 folder structure."""
    import yaml
    
    yaml_path = dataset_dir / "dataset.yaml"
    
    config = {
        "names": {
            0: "Player",
            1: "Ball",
            2: "Referee",
        },
        "nc": 3,
        "path": str(v1_dir.absolute()),
        "train": "images/train",
        "val": "images/test",
    }
    
    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Created dataset config: {yaml_path}")
    return yaml_path


def create_dataset_yaml(dataset_dir: Path) -> Path:
    """Create YOLO-format dataset.yaml configuration."""
    import yaml
    
    yaml_path = dataset_dir / "dataset.yaml"
    
    # Detect splits
    splits = {}
    for split_name in ["train", "valid", "val", "test"]:
        split_dir = dataset_dir / split_name
        if split_dir.exists():
            images_dir = split_dir / "images"
            if images_dir.exists():
                splits[split_name] = f"{split_name}/images"
    
    # Normalize split names
    if "val" in splits and "valid" not in splits:
        splits["valid"] = splits.pop("val")
    
    config = {
        "path": str(dataset_dir.absolute()),
        "train": splits.get("train", "train/images"),
        "val": splits.get("valid", splits.get("val", "valid/images")),
        "names": {
            0: "player",
            1: "ball",
        },
        "nc": 2,
    }
    
    if "test" in splits:
        config["test"] = splits["test"]
    
    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Created dataset config: {yaml_path}")
    return yaml_path


def verify_dataset(dataset_dir: Path) -> bool:
    """Verify dataset integrity."""
    print("\nVerifying dataset integrity...")
    
    issues = []
    stats = {}
    
    for split_name in ["train", "valid", "test"]:
        split_dir = dataset_dir / split_name
        if not split_dir.exists():
            continue
        
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        
        if not images_dir.exists():
            issues.append(f"{split_name}: images directory missing")
            continue
        
        images = list(images_dir.glob("*.[jJ][pP][gG]")) + list(images_dir.glob("*.[pP][nN][gG]"))
        labels = list(labels_dir.glob("*.txt")) if labels_dir.exists() else []
        
        stats[split_name] = {
            "images": len(images),
            "labels": len(labels),
        }
        
        if len(images) != len(labels):
            issues.append(f"{split_name}: image/label count mismatch ({len(images)} vs {len(labels)})")
    
    # Print stats
    print("\nDataset Statistics:")
    for split, info in stats.items():
        print(f"  {split}: {info['images']} images, {info['labels']} labels")
    
    if issues:
        print("\nIssues found:")
        for issue in issues:
            print(f"  ⚠️  {issue}")
        return False
    
    print("\n✅ Dataset verification passed!")
    return True


def main():
    """Main entry point."""
    args = parse_args()
    
    print("=" * 60)
    print("Soccana Dataset Download")
    print("=" * 60)
    print(f"Dataset: {args.dataset_id}")
    print(f"Output: {args.output}")
    print()
    
    # Check dependencies
    check_dependencies()
    
    # Change to project root
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    os.chdir(project_root)
    
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    
    try:
        # Download dataset
        dataset_path = download_dataset(
            output_dir,
            args.dataset_id,
            args.force
        )
        
        # Verify if requested
        if args.verify:
            verify_dataset(dataset_path)
        
        print("\nDone! You can now use this dataset for training:")
        print(f"  python scripts/finetune_soccana.py --dataset {dataset_path}")
        
    except KeyboardInterrupt:
        print("\nDownload interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
