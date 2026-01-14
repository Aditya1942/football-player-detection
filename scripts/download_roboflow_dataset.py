#!/usr/bin/env python3
"""
Roboflow Dataset Download Script

Downloads datasets from Roboflow Universe and sets them up for YOLO training.
Compatible with finetune_soccana.py requirements.

Usage:
    # Interactive mode (recommended)
    python scripts/download_roboflow_dataset.py
    
    # Direct download with URL
    python scripts/download_roboflow_dataset.py --url https://universe.roboflow.com/workspace/project/dataset/1
    
    # Specify API key
    python scripts/download_roboflow_dataset.py --api-key YOUR_KEY ...
"""

import argparse
import sys
import os
import shutil
from pathlib import Path
from typing import Optional, Tuple

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Roboflow Dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--url", type=str,
        help="Roboflow Universe URL (e.g., https://universe.roboflow.com/...)"
    )
    parser.add_argument(
        "--api-key", type=str,
        help="Roboflow API Key (or set ROBOFLOW_API_KEY env var)"
    )
    parser.add_argument(
        "--workspace", type=str,
        help="Roboflow workspace name"
    )
    parser.add_argument(
        "--project", type=str,
        help="Roboflow project name"
    )
    parser.add_argument(
        "--version", type=int,
        help="Dataset version"
    )
    parser.add_argument(
        "--output", type=str, default="datasets",
        help="Output directory (default: datasets/)"
    )
    parser.add_argument(
        "--format", type=str, default="yolov8",
        help="Export format (default: yolov8)"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-download"
    )
    parser.add_argument(
        "--preset", type=str,
        help="Use a preset dataset (e.g., 'players-and-ball')"
    )
    parser.add_argument(
        "--list-presets", action="store_true",
        help="List available dataset presets"
    )
    
    return parser.parse_args()

# User-provided datasets
PRESETS = {
    "players-and-ball": {
        "workspace": "roboflow-jvuqo",
        "project": "football-players-detection-2frwp",
        "version": 1,
        "description": "Football players and ball detection (Public)"
    },
    "footballs-large": {
        "workspace": "mftest",
        "project": "footballs",
        "version": 1,
        "description": "4.34k images focused on footballs (Public)"
    },
    "player-detection": {
        "workspace": "augmented-startups",
        "project": "football-player-detection",
        "version": 1,
        "description": "High quality football player detection (Public)"
    },
    "ball-detection-cv": {
        "workspace": "cvprojects",
        "project": "football-ball-detection",
        "version": 1,
        "description": "Specialized ball detection (Public)"
    },
    "soccer-players": {
        "workspace": "sc-1",
        "project": "soccer-player-detection",
        "version": 1,
        "description": "Alternative soccer player detection (Public)"
    },
    "football-field": {
        "workspace": "footballfield-segmentationpitch",
        "project": "footballfield-segmentation",
        "version": 1,
        "description": "Football field/pitch segmentation (Public)"
    }
}

def check_dependencies():
    try:
        import roboflow
    except ImportError:
        print("Missing 'roboflow' package. Installing...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "roboflow"])
        print("Installed roboflow.")

def get_api_key(args_key: Optional[str]) -> str:
    if args_key:
        return args_key
    
    env_key = os.environ.get("ROBOFLOW_API_KEY")
    if env_key:
        return env_key
        
    print("\n⚠️  Roboflow API Key required.")
    print("You can find it at: https://app.roboflow.com/settings/api")
    try:
        return input("Enter your Roboflow API Key: ").strip()
    except KeyboardInterrupt:
        sys.exit(0)

def parse_url(url: str) -> Tuple[str, str, int]:
    """Parse workspace, project, version from URL if possible."""
    # Example: https://universe.roboflow.com/joseph-nelson/playing-cards/dataset/4
    try:
        parts = url.strip("/").split("/")
        if "universe.roboflow.com" in parts:
            idx = parts.index("universe.roboflow.com")
            workspace = parts[idx + 1]
            project = parts[idx + 2]
            
            # Try to get version from end
            if "dataset" in parts:
                v_idx = parts.index("dataset")
                if len(parts) > v_idx + 1:
                    version = int(parts[v_idx + 1])
                    return workspace, project, version
            
            return workspace, project, 1 # Default to version 1 if not found
    except Exception:
        pass
    return None, None, None

def post_process_dataset(dataset_path: Path):
    """Ensure dataset.yaml exists for finetune script compatibility."""
    print(f"\nPost-processing dataset at {dataset_path}...")
    
    # 1. Rename data.yaml to dataset.yaml if needed
    data_yaml = dataset_path / "data.yaml"
    dataset_yaml = dataset_path / "dataset.yaml"
    
    if data_yaml.exists() and not dataset_yaml.exists():
        print(f"Renaming {data_yaml.name} to dataset.yaml")
        shutil.move(str(data_yaml), str(dataset_yaml))
    
    # 2. Fix paths in dataset.yaml to be absolute
    if dataset_yaml.exists():
        import yaml
        
        with open(dataset_yaml, 'r') as f:
            config = yaml.safe_load(f)
        
        if config:
            # Roboflow sometimes exports relative paths like '../train/images' or just 'train/images'
            # We want to make sure they work relative to the yaml location or are absolute
            
            # Just ensure 'path' key is set to absolute directory path
            config['path'] = str(dataset_path.absolute())
            
            # Simple check to see if train/val/test paths need adjustment?
            # Usually Roboflow export is fine, but adding 'path' helps YOLO
            
            with open(dataset_yaml, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)
            print("Updated dataset.yaml with absolute path.")

def main():
    args = parse_args()
    check_dependencies()
    
    from roboflow import Roboflow
    
    # Handle listing presets
    if args.list_presets:
        print("\nAvailable Presets:")
        for name, info in PRESETS.items():
            print(f"  - {name}: {info['description']} ({info['workspace']}/{info['project']} v{info['version']})")
        sys.exit(0)

    # Handle preset selection
    workspace = args.workspace
    project = args.project
    version = args.version
    
    if args.preset:
        if args.preset in PRESETS:
             info = PRESETS[args.preset]
             workspace = info["workspace"]
             project = info["project"]
             version = info["version"]
             print(f"Using preset '{args.preset}': {workspace}/{project} v{version}")
        else:
             print(f"Error: Preset '{args.preset}' not found. Use --list-presets to see available options.")
             sys.exit(1)

    api_key = get_api_key(args.api_key)
    if not api_key:
        print("Error: API Key is required.")
        sys.exit(1)
    
    # Try parsing URL if provided and other args missing
    if args.url and (not workspace or not project):
        ws, proj, ver = parse_url(args.url)
        if ws and proj:
            workspace = ws
            project = proj
            if not version:
                version = ver
            print(f"Parsed from URL: {workspace}/{project} (v{version})")
            
    # Interactive prompts if still missing
    if not workspace:
        workspace = input("Enter Workspace Name: ").strip()
    if not project:
        project = input("Enter Project Name: ").strip()
    if not version:
        v_str = input("Enter Version Number (default: 1): ").strip()
        version = int(v_str) if v_str.isdigit() else 1

    print(f"\nPreparing to download {workspace}/{project} v{version}...")
    
    try:
        rf = Roboflow(api_key=api_key)
        p = rf.workspace(workspace).project(project)
        v = p.version(version)
        
        output_dir = Path(args.output)
        # Use a subdirectory for the specific dataset to avoid cluttering datasets root
        # if the user just passed 'datasets'
        if output_dir.name == "datasets":
             target_dir = output_dir / f"{project}-{version}"
        else:
             target_dir = output_dir

        print(f"Downloading to: {target_dir}")
        
        if target_dir.exists() and not args.force:
            print(f"Directory {target_dir} exists. Use --force to overwrite.")
            # We check if it looks like a dataset
            if (target_dir / "dataset.yaml").exists() or (target_dir / "data.yaml").exists():
                 print("Dataset appears to be present.")
                 # post process just in case
                 post_process_dataset(target_dir)
                 print(f"\nTo use for training:\n  python scripts/finetune_soccana.py --dataset {target_dir}")
                 return

        # Download
        # format="yolov8" is typically good for YOLOv8/11
        # It creates a cleaner structure than older formats
        dataset = v.download(model_format=args.format, location=str(target_dir), overwrite=True)
        
        post_process_dataset(target_dir)
        
        print("\n" + "="*60)
        print("Download Complete!")
        print("="*60)
        print(f"Dataset location: {target_dir}")
        print("\nYou can now run fine-tuning:")
        print(f"  python scripts/finetune_soccana.py --dataset {target_dir}")

    except Exception as e:
        print(f"\nError downloading dataset: {e}")
        print("Please check your API key, project details, and internet connection.")
        sys.exit(1)

if __name__ == "__main__":
    main()
