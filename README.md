# ⚽ Football Analytics System

Professional-grade football/soccer match analysis with player detection, jersey number recognition, team classification, and ball possession tracking.

## 🎯 Features

| Feature | Description |
|---------|-------------|
| **Player Detection** | High-accuracy detection using YOLO11x |
| **Ball Tracking** | Real-time ball position and velocity |
| **Team Classification** | Automatic team separation by jersey colors |
| **Jersey Numbers** | OCR-based jersey number recognition |
| **Ball Possession** | Track which player/team has the ball |
| **Player Names** | Map jersey numbers to player names via roster |

## 🚀 Quick Start

### Installation

```bash
cd /Users/aditya/Documents/football
source venv/bin/activate

# Dependencies already installed, but if needed:
pip install -r requirements.txt
```

### Basic Usage

```bash
# Full analytics (best accuracy, slower)
python run_analytics.py --video match.mp4

# With team roster for player names
python run_analytics.py --video match.mp4 --roster sample_roster.json

# Fast mode (good accuracy, faster)
python run_analytics.py --video match.mp4 --fast

# Live preview
python run_analytics.py --video match.mp4 --preview
```

### Python API

```python
from football_analytics import FootballAnalytics

# Initialize with maximum accuracy
analytics = FootballAnalytics(
    model_size="xlarge",      # Best accuracy
    enable_ocr=True,          # Jersey number recognition
    enable_team_classification=True
)

# Process video
stats = analytics.process_video("match.mp4")

# Or analyze frame-by-frame
import cv2
cap = cv2.VideoCapture("match.mp4")
ret, frame = cap.read()

analysis = analytics.analyze_frame(frame)

# Access results
for player in analysis.players:
    print(f"Player #{player.jersey_number or player.track_id}")
    print(f"  Team: {player.team}")
    print(f"  Distance to ball: {player.distance_to_ball:.0f}px")
    print(f"  Has ball: {player.has_ball}")

if analysis.ball:
    print(f"Ball position: {analysis.ball.position}")
    print(f"Possession: {analysis.ball_possession}")
```

## 📁 Project Structure

```
football/
├── run_analytics.py       # 🎯 Main CLI for analytics
├── football_analytics.py  # Core analytics engine
├── football_detector.py   # Fast YOLO detector
├── run_football.py        # Simple detection CLI
├── sample_roster.json     # Example team roster
├── train_football_model.py # Fine-tuning script
└── output/                # Processed videos
```

## 🎛️ Model Options

| Model | Accuracy | Speed (MacBook Air) | Use Case |
|-------|----------|---------------------|----------|
| `medium` | Good | ~12 FPS | Fast preview |
| `large` | High | ~8 FPS | Balanced |
| `xlarge` | **Best** | ~5 FPS | Production analysis |

## 📋 Team Roster Format

Create a JSON file to map jersey numbers to player names:

```json
{
  "team_a": {
    "name": "Manchester United",
    "players": {
      "7": "Cristiano Ronaldo",
      "10": "Marcus Rashford"
    }
  },
  "team_b": {
    "name": "Liverpool", 
    "players": {
      "11": "Mohamed Salah",
      "9": "Darwin Núñez"
    }
  }
}
```

## 🖥️ Hardware Recommendations

### For Best Accuracy (your goal)

| Hardware | Expected FPS | Features |
|----------|--------------|----------|
| **NVIDIA RTX 4090** | 30-40 FPS | Full analytics, 4K |
| **NVIDIA RTX 4080** | 25-35 FPS | Full analytics, 2K |
| **NVIDIA A100/H100** | 40-60 FPS | Production workloads |
| **Mac M3 Max** | 10-15 FPS | Full analytics |
| **Mac M2 Pro** | 6-10 FPS | Full analytics |
| **MacBook Air M-series** | 3-5 FPS | Works, but slow |

### Cloud Options

- **AWS**: `p4d.24xlarge` (A100) or `g5.xlarge` (A10G)
- **GCP**: `a2-highgpu-1g` (A100) or `n1-standard-8` + T4
- **Azure**: `NC24ads_A100_v4`

## 🏋️ Training Custom Model

For **maximum accuracy on your specific football footage**:

```bash
# 1. Get dataset (Roboflow has great football datasets)
# https://universe.roboflow.com/search?q=soccer%20player%20detection

# 2. Train
python train_football_model.py train \
    --data your_dataset/data.yaml \
    --model xlarge \
    --epochs 100

# 3. Use your model
python run_analytics.py --video match.mp4 \
    --custom-model football_models/football/weights/best.pt
```

## 📊 Output

The system provides:

1. **Annotated Video** with:
   - Bounding boxes for all players
   - Team color coding
   - Jersey numbers (when visible)
   - Ball tracking with highlight
   - Possession indicator

2. **Statistics**:
   - Ball possession percentages
   - Players detected with jersey numbers
   - Processing FPS

## ⚡ Performance Tips

1. **Use GPU**: CUDA provides 5-10x speedup
2. **Lower resolution**: 720p is sufficient for most analysis
3. **Skip frames**: Process every 2nd frame for 2x speed
4. **Disable OCR**: `--no-ocr` for faster processing
5. **Fine-tune model**: Custom model = better accuracy + can be smaller

## 🔧 API Reference

### FootballAnalytics

```python
analytics = FootballAnalytics(
    model_size="xlarge",           # medium, large, xlarge
    device=None,                   # auto, cuda, mps, cpu
    enable_ocr=True,               # Jersey number recognition
    enable_team_classification=True,
    conf_threshold=0.25,           # Player detection threshold
    ball_conf_threshold=0.15,      # Ball detection threshold
    track_buffer=60                # Tracking buffer frames
)

# Analyze single frame
analysis = analytics.analyze_frame(frame, frame_number=0)

# Process full video
stats = analytics.process_video(
    video_path="match.mp4",
    output_path="output.mp4",
    show_preview=False,
    show_jersey_numbers=True,
    show_team_colors=True,
    show_ball_possession=True
)
```

### FrameAnalysis

```python
analysis.players          # List[Player] - All detected players
analysis.ball             # Ball or None
analysis.team_a_players   # List[Player] - Team A
analysis.team_b_players   # List[Player] - Team B
analysis.ball_possession  # Team enum
analysis.closest_player_to_ball  # Player or None
analysis.inference_time_ms  # Processing time
```

### Player

```python
player.track_id           # Persistent tracking ID
player.bbox               # (x1, y1, x2, y2)
player.team               # Team.TEAM_A, TEAM_B, etc.
player.jersey_number      # "7", "10", etc. or None
player.distance_to_ball   # Pixels
player.has_ball           # True if closest to ball
player.position           # (cx, cy) center
player.velocity           # (vx, vy) pixels/frame
```

## 📚 References

- [YOLO11 Documentation](https://docs.ultralytics.com/)
- [Supervision Library](https://supervision.roboflow.com/)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- [SoccerNet Dataset](https://www.soccer-net.org/)

## 📝 License

MIT License
