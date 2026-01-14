# 🎓 Training Guide

Learn how to train custom YOLO models for football detection with maximum accuracy.

## 📥 Getting Training Data

### Option 1: Roboflow Datasets (Recommended)

```bash
# Install Roboflow CLI
pip install roboflow

# Download football dataset
python download_dataset.py --api-key YOUR_ROBOFLOW_API_KEY
```

### Option 2: Manual Dataset Creation

```bash
# Create dataset structure
python download_dataset.py --create-structure

# Your data goes in:
# datasets/my_football_data/train/images/  (training images)
# datasets/my_football_data/train/labels/  (YOLO format labels)
# datasets/my_football_data/val/images/    (validation images)
# datasets/my_football_data/val/labels/    (validation labels)
```

### Dataset Format

**Images**: JPG/PNG files
**Labels**: YOLO format (one .txt file per image)

```
# YOLO label format: class_id x_center y_center width height
# Values normalized 0-1
# Example: 0 0.5 0.5 0.1 0.2
0 0.25 0.50 0.10 0.30  # player
1 0.50 0.60 0.02 0.02  # ball
```

**Class IDs:**
- `0`: player
- `1`: ball
- `2`: referee (optional)
- `3`: goalkeeper (optional)

## 🏋️ Training Commands

### Basic Training

```bash
# Train with default settings
python train_football_model.py train \
    --data datasets/football/data.yaml \
    --epochs 100
```

### Advanced Training Options

```bash
python train_football_model.py train \
    --data datasets/football/data.yaml \
    --model large \           # nano, small, medium, large, xlarge
    --epochs 100 \            # More = better (50-300)
    --batch 8 \               # GPU memory dependent
    --imgsz 640 \             # Image size (320-1280)
    --device cuda \           # cuda, mps, cpu
    --name custom_model \     # Experiment name
    --optimizer AdamW \       # AdamW, SGD, etc.
    --lr0 0.001               # Learning rate
```

### Hardware-Specific Commands

#### NVIDIA RTX 30/40 Series
```bash
python train_football_model.py train \
    --data datasets/football/data.yaml \
    --model xlarge \
    --epochs 100 \
    --batch 16 \
    --imgsz 640 \
    --device cuda
```

#### NVIDIA GTX 1650/1660
```bash
python train_football_model.py train \
    --data datasets/football/data.yaml \
    --model large \
    --epochs 100 \
    --batch 4 \
    --imgsz 480 \
    --device cuda
```

#### Apple Silicon (M1/M2/M3)
```bash
python train_football_model.py train \
    --data datasets/football/data.yaml \
    --model medium \
    --epochs 100 \
    --batch 8 \
    --imgsz 640 \
    --device mps
```

#### CPU Only
```bash
python train_football_model.py train \
    --data datasets/football/data.yaml \
    --model nano \
    --epochs 50 \
    --batch 4 \
    --imgsz 480 \
    --device cpu
```

## 📊 Training Parameters Explained

| Parameter | Description | Recommended |
|-----------|-------------|-------------|
| `--model` | Model size (larger = more accurate) | `large` for best accuracy |
| `--epochs` | Training iterations | `100-200` |
| `--batch` | Images per batch | GPU memory dependent |
| `--imgsz` | Input image size | `640` for accuracy, `480` for speed |
| `--device` | Compute device | `cuda` > `mps` > `cpu` |
| `--lr0` | Initial learning rate | `0.001` (AdamW), `0.01` (SGD) |

## 🔍 Model Validation

```bash
# Validate trained model
python train_football_model.py validate \
    --model football_models/your_model/weights/best.pt \
    --data datasets/football/data.yaml
```

## 📤 Model Export

```bash
# Export for faster inference
python train_football_model.py export \
    --model football_models/your_model/weights/best.pt \
    --format onnx          # onnx, coreml, tflite, openvino
```

## 📈 Training Monitoring

### Real-time Monitoring
```bash
# Watch training progress
tail -f football_models/your_model/results.csv

# View training curves
tensorboard --logdir football_models/your_model/
```

### Expected Results

| Model | mAP50 | Training Time | GPU Memory |
|-------|-------|---------------|------------|
| nano | 0.65 | 2-4 hours | 2GB |
| small | 0.75 | 4-6 hours | 4GB |
| medium | 0.80 | 6-10 hours | 6GB |
| large | 0.85 | 10-16 hours | 8GB |
| xlarge | 0.88 | 16-24 hours | 12GB |

## 🎯 Training Tips

### For Best Accuracy
1. Use `xlarge` model if possible
2. Train for 100+ epochs
3. Use image size 640+
4. Include diverse lighting/field conditions

### For Speed
1. Use `medium` model
2. Train for 50-100 epochs
3. Use image size 480-640
4. Smaller batch sizes

### Memory Issues
1. Reduce `--batch` size
2. Lower `--imgsz`
3. Use smaller `--model`
4. Reduce `--workers`

## 📁 Output Structure

```
football_models/your_model/
├── weights/
│   ├── best.pt          # Best model checkpoint
│   └── last.pt          # Latest checkpoint
├── results.csv          # Training metrics
├── labels.jpg           # Class distribution
├── confusion_matrix.png # Validation results
└── args.yaml           # Training configuration
```

## 🚀 Using Trained Model

```bash
# With analytics system
python run_analytics.py --video match.mp4 \
    --custom-model football_models/your_model/weights/best.pt

# With simple detector
python run_football.py --video match.mp4 \
    --custom-model football_models/your_model/weights/best.pt
```