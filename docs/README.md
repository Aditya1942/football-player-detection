# ⚽ Football Analytics Documentation

Professional-grade football/soccer match analysis system with player detection, jersey number recognition, team classification, and ball possession tracking.

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- PyTorch compatible GPU (CUDA, MPS, or CPU)
- 8GB+ RAM recommended

### Installation
```bash
cd /path/to/football
pip install -r requirements.txt
```

### Basic Usage
```bash
# Detect players and ball
python run_football.py --video match.mp4

# Full analytics with jersey numbers and possession
python run_analytics.py --video match.mp4 --roster sample_roster.json
```

## 📚 Documentation

- **[Training Guide](TRAINING.md)** - How to train custom models
- **[Usage Guide](USAGE.md)** - All commands and options
- **[API Reference](API.md)** - Python API documentation
- **[Hardware Guide](HARDWARE.md)** - Hardware recommendations

## 🏗️ Project Structure

```
football/
├── run_analytics.py       # 🎯 Main analytics script
├── football_analytics.py  # Core analytics engine
├── football_detector.py   # Fast YOLO detector
├── run_football.py        # Simple detection
├── train_football_model.py # Training script
├── sample_roster.json     # Example team roster
├── datasets/              # Training datasets
├── output/                # Processed videos
└── docs/                  # 📖 Documentation (this folder)
```

## 🎯 Features

| Feature | Description |
|---------|-------------|
| **Player Detection** | High-accuracy YOLO11 detection |
| **Ball Tracking** | Real-time ball position and velocity |
| **Team Classification** | Automatic team separation by jersey colors |
| **Jersey Numbers** | OCR-based number recognition |
| **Ball Possession** | Track which player/team has the ball |
| **Player Names** | Map numbers to player names via roster |

## 📊 Output

The system generates:
- Annotated videos with player tracking
- Ball possession statistics
- Player jersey number detection
- Team color classification
- Real-time FPS monitoring

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

## 📝 License

MIT License - see LICENSE file for details