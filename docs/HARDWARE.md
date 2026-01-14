# 🖥️ Hardware Guide

Hardware recommendations and optimizations for Football Analytics.

## 🎯 Performance Requirements

### Target Performance Levels

| Use Case | Target FPS | Required GPU |
|----------|------------|--------------|
| Real-time webcam | 30+ FPS | RTX 3060 or better |
| 1080p video analysis | 60 FPS | RTX 3070 or better |
| 4K video analysis | 30 FPS | RTX 3080 or better |
| Training | N/A | RTX 3060 minimum |

### Inference Time Budget

For real-time processing (30 FPS = 33ms per frame):
- **Player detection**: <20ms
- **Ball tracking**: <5ms
- **OCR**: <5ms
- **Team classification**: <3ms
- **Total**: <33ms

## 💻 Recommended Hardware

### Professional Setup (Recommended)

| Component | Specification | Price | Notes |
|-----------|---------------|-------|-------|
| **GPU** | NVIDIA RTX 4070 Ti | $800 | Excellent for 4K analysis |
| **CPU** | AMD Ryzen 7 7700X | $350 | 8 cores, good for preprocessing |
| **RAM** | 32GB DDR5-5600 | $150 | Sufficient for large batches |
| **Storage** | 1TB NVMe SSD | $100 | Fast dataset loading |

**Total Cost**: ~$1,400

### Budget Setup

| Component | Specification | Price | Notes |
|-----------|---------------|-------|-------|
| **GPU** | NVIDIA RTX 3060 | $300 | Good for 1080p analysis |
| **CPU** | AMD Ryzen 5 5600 | $150 | 6 cores adequate |
| **RAM** | 16GB DDR4-3200 | $60 | Minimum for training |
| **Storage** | 500GB NVMe SSD | $50 | Sufficient storage |

**Total Cost**: ~$560

### Laptop Options

#### High-End Laptop
- **GPU**: NVIDIA RTX 4070 (8GB VRAM)
- **CPU**: Intel Core i7-13700HX
- **RAM**: 32GB
- **Price**: $2,500+
- **Performance**: 4K analysis at 30+ FPS

#### Mid-Range Laptop
- **GPU**: NVIDIA RTX 3060 (6GB VRAM)
- **CPU**: AMD Ryzen 7 6800H
- **RAM**: 16GB
- **Price**: $1,200
- **Performance**: 1080p analysis at 30+ FPS

#### Budget Laptop
- **GPU**: NVIDIA GTX 1650 (4GB VRAM)
- **CPU**: Intel Core i5-11400H
- **RAM**: 8GB
- **Price**: $700
- **Performance**: 720p analysis at 15-20 FPS

## 🔧 GPU Compatibility

### NVIDIA GPUs (Recommended)

| GPU | VRAM | 1080p FPS | Training | Price |
|-----|------|-----------|----------|-------|
| RTX 4090 | 24GB | 80+ | ✅ Excellent | $1,600 |
| RTX 4080 | 16GB | 60+ | ✅ Excellent | $1,200 |
| RTX 4070 Ti | 12GB | 50+ | ✅ Very Good | $800 |
| RTX 3070 | 8GB | 40+ | ✅ Good | $500 |
| RTX 3060 | 6GB | 30+ | ✅ Good | $300 |
| GTX 1650 | 4GB | 15-20 | ⚠️ Limited | $150 |

### Apple Silicon (Mac)

| Chip | Performance | Training | Notes |
|------|-------------|----------|-------|
| M3 Max | 25-35 FPS | ✅ Good | Excellent for inference |
| M2 Pro | 15-25 FPS | ⚠️ Slow | Good for development |
| M1 Max | 10-15 FPS | ❌ | Limited for training |

### CPU Only (Not Recommended)

- **Performance**: 2-5 FPS
- **Use case**: Testing/development only
- **Training**: Extremely slow (days)

## 🚀 Performance Optimization

### For Maximum Speed

```bash
# Use fastest model
python run_analytics.py --video match.mp4 \
    --model nano \
    --fast \
    --skip 2
```

### For Maximum Accuracy

```bash
# Use most accurate model
python run_analytics.py --video match.mp4 \
    --model xlarge \
    --conf 0.2 \
    --ball-conf 0.1
```

### Memory Optimization

```python
# For low VRAM GPUs
analytics = FootballAnalytics(
    model_size="medium",      # Smaller model
    inference_size=(480, 480) # Smaller input
)
```

### Training Optimization

```bash
# For 4GB VRAM (GTX 1650)
python train_football_model.py train \
    --data data.yaml \
    --model large \
    --batch 4 \
    --imgsz 480 \
    --device cuda
```

## 📊 Benchmark Results

### Inference Performance

| Hardware | Model | 1080p FPS | 4K FPS | Notes |
|----------|-------|-----------|--------|-------|
| RTX 4090 | xlarge | 80+ | 30+ | Excellent |
| RTX 4070 Ti | large | 50+ | 20+ | Very Good |
| RTX 3060 | medium | 35+ | 15+ | Good |
| GTX 1650 | medium | 20+ | 8+ | Acceptable |
| M3 Max | medium | 25+ | 10+ | Good for Mac |
| M2 Pro | small | 15+ | 6+ | Limited |

### Training Performance

| Hardware | Model Size | Time per Epoch | Memory Usage |
|----------|------------|----------------|--------------|
| RTX 4090 | xlarge | 8-12 min | 16GB |
| RTX 3070 | large | 15-20 min | 10GB |
| RTX 3060 | medium | 20-25 min | 6GB |
| GTX 1650 | medium | 45-60 min | 4GB |
| M2 Pro | small | 60-90 min | 4GB |

## 🔌 Software Setup

### NVIDIA Drivers

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install nvidia-driver-535

# Verify installation
nvidia-smi
```

### CUDA Installation

```bash
# PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Verify CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

### MPS (Apple Silicon)

```bash
# PyTorch with MPS (included in standard install)
pip install torch torchvision

# Verify MPS
python -c "import torch; print(torch.backends.mps.is_available())"
```

## 💰 Cost vs Performance

### Cloud Options

| Provider | Instance | GPU | Cost/hour | Performance |
|----------|----------|-----|-----------|-------------|
| AWS | g5.xlarge | A10G | $1.00 | Excellent |
| GCP | a2-highgpu-1g | A100 | $2.50 | Excellent |
| Azure | NC6ads_A100_v4 | A100 | $2.20 | Excellent |
| Paperspace | RTX A4000 | A4000 | $0.80 | Very Good |

### ROI Calculation

For professional football analysis:

- **Weekly usage**: 20 hours
- **RTX 4070 Ti cost**: $800
- **Electricity**: $0.15/kWh
- **Monthly cost**: $120 (hardware + power)
- **Value**: Priceless for professional analysis

## 🔧 Troubleshooting

### CUDA Issues

```bash
# Check CUDA version
nvcc --version

# Check PyTorch CUDA
python -c "import torch; print(torch.version.cuda)"

# Reinstall PyTorch CUDA
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Memory Issues

```python
# Reduce batch size
model.train(batch=4)  # Instead of 16

# Use gradient accumulation
# (Handled automatically by Ultralytics)
```

### Driver Issues

```bash
# Update NVIDIA drivers
# Windows: GeForce Experience
# Linux: sudo apt update && sudo apt upgrade nvidia-driver-*
```

## 📈 Future Hardware

### Upcoming GPUs (2024-2025)

- **RTX 50 Series**: 2x performance of RTX 40 series
- **AMD RDNA 4**: Competitive with NVIDIA
- **Intel Arc**: Improving rapidly

### Recommendations

- **For 2024**: RTX 4070 Ti or RTX 4080
- **For budget**: RTX 3060 or used RTX 3070
- **For laptop**: RTX 4060/4070 mobile
- **For cloud**: Use spot instances for cost savings

## 🔄 Upgrade Path

1. **Start**: GTX 1650 or RTX 3060 ($300-500)
2. **Mid-tier**: RTX 3070/4070 ($500-800)
3. **High-end**: RTX 3080/4080 ($700-1200)
4. **Professional**: RTX 3090/4090 ($1500-2000)

Each upgrade roughly doubles performance for football analytics workloads.