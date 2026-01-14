#!/usr/bin/env python3
"""
📥 Download Football Dataset from Roboflow
==========================================

Downloads pre-annotated football datasets for training.

Usage:
    # Interactive mode (will prompt for API key)
    python download_dataset.py
    
    # With API key
    python download_dataset.py --api-key YOUR_API_KEY
"""

import os
import argparse


def download_football_dataset(api_key: str = None, dataset_name: str = "players-and-ball"):
    """
    Download football detection dataset from Roboflow.
    
    Available datasets:
    - players-and-ball: Players + ball detection (recommended)
    - football-players: Players only
    - football-ball: Ball only
    """
    from roboflow import Roboflow
    
    # Dataset options
    datasets = {
        "players-and-ball": {
            "workspace": "roboflow-jvuqo",
            "project": "football-players-detection-2frwp",
            "version": 1,
            "description": "Football players and ball detection"
        },
        "football-field": {
            "workspace": "footballfield-segmentationpitch",
            "project": "footballfield-segmentation",
            "version": 1,
            "description": "Football field/pitch segmentation"
        }
    }
    
    if dataset_name not in datasets:
        print(f"Available datasets: {list(datasets.keys())}")
        return None
    
    ds = datasets[dataset_name]
    
    print(f"\n📥 Downloading: {ds['description']}")
    print(f"   Workspace: {ds['workspace']}")
    print(f"   Project: {ds['project']}")
    
    # Initialize Roboflow
    if api_key:
        rf = Roboflow(api_key=api_key)
    else:
        # Try without API key (public datasets)
        rf = Roboflow()
    
    try:
        project = rf.workspace(ds['workspace']).project(ds['project'])
        version = project.version(ds['version'])
        
        # Download in YOLO format
        dataset = version.download("yolov8", location="datasets/football")
        
        print(f"\n✅ Dataset downloaded to: datasets/football/")
        print(f"\n📋 Next steps:")
        print(f"   1. Check the data.yaml file in the dataset folder")
        print(f"   2. Train your model:")
        print(f"      python train_football_model.py train --data datasets/football/data.yaml --epochs 100")
        
        return dataset
        
    except Exception as e:
        print(f"\n⚠️ Error downloading dataset: {e}")
        print("\n📋 To download datasets, you need a free Roboflow account:")
        print("   1. Go to: https://app.roboflow.com/")
        print("   2. Sign up for free")
        print("   3. Go to Settings → API Key")
        print("   4. Run: python download_dataset.py --api-key YOUR_KEY")
        return None


def download_from_url():
    """Alternative: Download from direct URLs (no API key needed)."""
    import urllib.request
    import zipfile
    
    print("\n📥 Downloading sample football dataset...")
    
    # Create datasets directory
    os.makedirs("datasets/football_sample", exist_ok=True)
    
    # Note: This is a placeholder - actual download would need a public URL
    print("""
⚠️ For the best datasets, please:

1. Go to Roboflow Universe:
   https://universe.roboflow.com/search?q=football+player+ball+detection

2. Recommended datasets:
   • "Football Player Detection" - Players + referees + ball
   • "Soccer Players Detection" - High quality annotations
   • "Football Ball Detection" - Ball-focused dataset

3. Click "Download Dataset" → Select "YOLOv8" format

4. Extract to: datasets/your_dataset_name/

5. Train:
   python train_football_model.py train --data datasets/your_dataset_name/data.yaml
""")


def create_manual_dataset_structure():
    """Create folder structure for manual dataset creation."""
    
    base = "datasets/my_football_data"
    
    # Create directories
    for split in ["train", "val", "test"]:
        os.makedirs(f"{base}/{split}/images", exist_ok=True)
        os.makedirs(f"{base}/{split}/labels", exist_ok=True)
    
    # Create data.yaml
    data_yaml = """# Football Detection Dataset
# Put your images in train/images, val/images, test/images
# Put corresponding labels in train/labels, val/labels, test/labels

path: .  # dataset root dir
train: train/images
val: val/images
test: test/images

# Classes
nc: 3
names:
  0: player
  1: ball
  2: referee

# Label format (YOLO):
# Each image needs a .txt file with same name
# Each line: class_id x_center y_center width height
# Values are normalized (0-1)
# Example: 0 0.5 0.5 0.1 0.2
"""
    
    with open(f"{base}/data.yaml", "w") as f:
        f.write(data_yaml)
    
    # Create sample label file
    sample_label = """# Sample label file
# Delete this and add your real labels
# Format: class_id x_center y_center width height
# 0 = player, 1 = ball, 2 = referee
0 0.25 0.50 0.10 0.30
0 0.75 0.45 0.10 0.28
1 0.50 0.60 0.02 0.02
"""
    
    with open(f"{base}/train/labels/sample.txt", "w") as f:
        f.write(sample_label)
    
    print(f"\n✅ Created dataset structure at: {base}/")
    print(f"\n📁 Structure:")
    print(f"   {base}/")
    print(f"   ├── data.yaml")
    print(f"   ├── train/")
    print(f"   │   ├── images/  (put training images here)")
    print(f"   │   └── labels/  (put training labels here)")
    print(f"   ├── val/")
    print(f"   │   ├── images/  (put validation images here)")
    print(f"   │   └── labels/  (put validation labels here)")
    print(f"   └── test/")
    print(f"       ├── images/  (optional)")
    print(f"       └── labels/  (optional)")
    
    print(f"\n📋 Next steps:")
    print(f"   1. Add your images to train/images/ and val/images/")
    print(f"   2. Add YOLO format labels to train/labels/ and val/labels/")
    print(f"   3. Run: python train_football_model.py train --data {base}/data.yaml")
    
    return base


def main():
    parser = argparse.ArgumentParser(
        description="📥 Download Football Dataset"
    )
    
    parser.add_argument("--api-key", type=str, help="Roboflow API key")
    parser.add_argument("--dataset", type=str, default="players-and-ball",
                        help="Dataset to download")
    parser.add_argument("--create-structure", action="store_true",
                        help="Create empty dataset structure for manual labeling")
    parser.add_argument("--manual", action="store_true",
                        help="Show manual download instructions")
    
    args = parser.parse_args()
    
    if args.create_structure:
        create_manual_dataset_structure()
    elif args.manual:
        download_from_url()
    else:
        # Try to get API key from environment or prompt
        api_key = args.api_key or os.environ.get("ROBOFLOW_API_KEY")
        
        if not api_key:
            print("\n" + "="*60)
            print("📥 FOOTBALL DATASET DOWNLOAD")
            print("="*60)
            print("\nOptions:")
            print("\n1️⃣  Download from Roboflow (recommended, requires free account):")
            print("    • Go to: https://app.roboflow.com/")
            print("    • Sign up (free)")
            print("    • Settings → API Key")
            print("    • Run: python download_dataset.py --api-key YOUR_KEY")
            print("\n2️⃣  Manual download from Roboflow Universe:")
            print("    python download_dataset.py --manual")
            print("\n3️⃣  Create empty structure for your own data:")
            print("    python download_dataset.py --create-structure")
            print("\n" + "="*60)
            
            response = input("\nDo you have a Roboflow API key? (y/n): ").strip().lower()
            if response == 'y':
                api_key = input("Enter your API key: ").strip()
                download_football_dataset(api_key, args.dataset)
            else:
                print("\n📋 Getting started without API key...")
                create_structure = input("Create empty dataset structure? (y/n): ").strip().lower()
                if create_structure == 'y':
                    create_manual_dataset_structure()
                else:
                    download_from_url()
        else:
            download_football_dataset(api_key, args.dataset)


if __name__ == "__main__":
    main()
