# 🚀 Usage Guide

Complete guide to using the Football Analytics system with all command options.

## ⚽ Quick Start

```bash
# Basic detection
python run_football.py --video match.mp4

# Full analytics
python run_analytics.py --video match.mp4 --roster sample_roster.json

# Webcam detection
python run_analytics.py --webcam
```

## 📹 Input Sources

### Video Files
```bash
python run_analytics.py --video /path/to/match.mp4
python run_analytics.py --video "C:\football\match.mp4"  # Windows
```

### Webcam
```bash
python run_analytics.py --webcam
python run_analytics.py --webcam --output recording.mp4
```

### RTSP Streams
```bash
python run_analytics.py --stream "rtsp://192.168.1.100:554/stream"
python run_analytics.py --stream "rtsp://username:password@ip:port/stream"
```

## 🎛️ Command Options

### run_analytics.py

```bash
python run_analytics.py [OPTIONS]
```

#### Input Options (Choose One)
```bash
--video PATH          # Video file path
--webcam              # Use default webcam
--stream URL          # RTSP/HTTP stream URL
```

#### Model Options
```bash
--model SIZE          # Model size: nano, small, medium, large, xlarge
                     # Default: xlarge (best accuracy)
--custom-model PATH   # Path to custom trained model
                     # Overrides --model
```

#### Detection Options
```bash
--conf FLOAT          # Detection confidence threshold (0.0-1.0)
                     # Default: 0.25, Lower = more detections
--ball-conf FLOAT     # Ball detection threshold (0.0-1.0)
                     # Default: 0.15, Lower = more ball detections
```

#### Feature Options
```bash
--fast                # Fast mode: medium model, no OCR
--accurate            # Accurate mode: large model, full features
--no-ocr              # Disable jersey number recognition
--no-teams            # Disable team color classification
```

#### Speed Options
```bash
--skip INT            # Detect every N frames (1=all, 2=every 2nd)
                     # Default: 1, Higher = faster but less smooth
```

#### Output Options
```bash
--output PATH         # Output video path
                     # Default: auto-generated in output/
--preview             # Show live preview window
--no-jersey           # Hide jersey numbers in output
--no-possession       # Hide ball possession info
```

#### Roster Options
```bash
--roster PATH         # Team roster JSON file
                     # Maps jersey numbers to player names
```

### run_football.py

```bash
python run_football.py [OPTIONS]
```

#### Input Options
```bash
--video PATH          # Video file path
--webcam              # Use webcam
--stream URL          # Stream URL
```

#### Model Options
```bash
--model SIZE          # Model size: nano, small, medium, large, xlarge
--custom-model PATH   # Custom model path
```

#### Detection Options
```bash
--conf FLOAT          # Confidence threshold (0.0-1.0)
                     # Default: 0.3
--classes LIST        # Classes to detect: "person", "sports ball"
--threshold FLOAT     # NMS threshold
```

#### Output Options
```bash
--output PATH         # Output video path
--show                # Show preview window
```

## 📊 Output Files

### Video Output
- **Location**: `output/` folder
- **Format**: MP4 with H.264 encoding
- **Annotations**: Bounding boxes, labels, tracking IDs

### Statistics (run_analytics.py only)
- **Ball Possession**: Team A vs Team B percentages
- **Player Detection**: Jersey numbers found
- **Performance**: FPS, processing time

## 🎯 Usage Examples

### Basic Video Analysis
```bash
# Simple player/ball detection
python run_football.py --video match.mp4
# Output: output/match_detected.mp4
```

### Full Analytics with Roster
```bash
# Complete analysis with player names
python run_analytics.py --video match.mp4 \
    --roster sample_roster.json \
    --output analysis.mp4
```

### Real-time Webcam Analysis
```bash
# Live analysis from webcam
python run_analytics.py --webcam \
    --preview \
    --output live_analysis.mp4
```

### High-Accuracy Mode
```bash
# Maximum accuracy (slower)
python run_analytics.py --video match.mp4 \
    --model xlarge \
    --conf 0.2 \
    --ball-conf 0.1 \
    --roster sample_roster.json
```

### Fast Processing Mode
```bash
# Speed optimized
python run_analytics.py --video match.mp4 \
    --fast \
    --skip 2
```

### Custom Model Usage
```bash
# Use your trained model
python run_analytics.py --video match.mp4 \
    --custom-model football_models/my_model/weights/best.pt \
    --roster sample_roster.json
```

### Stream Processing
```bash
# Process RTSP stream
python run_analytics.py --stream "rtsp://camera_ip/stream" \
    --output stream_analysis.mp4 \
    --fast
```

## 🔧 Advanced Configuration

### Model Size Selection

| Model | Accuracy | Speed | Use Case |
|-------|----------|-------|----------|
| nano | ⭐⭐ | ⭐⭐⭐⭐⭐ | Real-time, low-end hardware |
| small | ⭐⭐⭐ | ⭐⭐⭐⭐ | Fast processing |
| medium | ⭐⭐⭐⭐ | ⭐⭐⭐ | Balanced performance |
| large | ⭐⭐⭐⭐⭐ | ⭐⭐ | High accuracy |
| xlarge | ⭐⭐⭐⭐⭐⭐ | ⭐ | Maximum accuracy |

### Confidence Thresholds

```bash
# Conservative (fewer false positives)
--conf 0.5 --ball-conf 0.3

# Aggressive (more detections, more noise)
--conf 0.1 --ball-conf 0.05

# Balanced (recommended)
--conf 0.25 --ball-conf 0.15
```

### Frame Skipping

```bash
# Process all frames (smooth, slower)
--skip 1

# Process every 2nd frame (good balance)
--skip 2

# Process every 5th frame (fast, less smooth)
--skip 5
```

## 🎮 Real-time Controls

When using `--preview` or webcam/stream:

- **Q**: Quit
- **Space**: Pause/Resume
- **S**: Take screenshot

## 📋 Team Roster Format

```json
{
  "team_a": {
    "name": "Barcelona",
    "players": {
      "3": "Alejandro Balde",
      "5": "Pau Cubarsí",
      "8": "Pedri",
      "9": "Robert Lewandowski",
      "10": "Lamine Yamal"
    }
  },
  "team_b": {
    "name": "Real Madrid",
    "players": {
      "5": "Jude Bellingham",
      "7": "Vinícius Júnior",
      "8": "Federico Valverde",
      "11": "Rodrygo"
    }
  }
}
```

## 🚨 Troubleshooting

### Memory Issues
```bash
# Reduce batch size for training
--batch 4

# Use smaller model
--model medium

# Lower image size (inference only)
# Not applicable for inference
```

### Detection Issues
```bash
# Lower confidence threshold
--conf 0.1 --ball-conf 0.05

# Use more accurate model
--model xlarge

# Enable preview to debug
--preview
```

### Performance Issues
```bash
# Use faster model
--model nano --fast

# Skip frames
--skip 3

# Disable features
--no-ocr --no-teams
```

### GPU Issues
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Force CPU
--device cpu

# Check GPU memory
nvidia-smi
```