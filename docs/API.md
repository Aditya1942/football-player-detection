# 🔧 API Reference

Complete Python API documentation for the Football Analytics system.

## ⚽ FootballAnalytics

Main analytics class with full football detection capabilities.

```python
from football_analytics import FootballAnalytics

# Initialize
analytics = FootballAnalytics(
    model_size="xlarge",      # Model size
    device="cuda",           # Device
    enable_ocr=True,         # Jersey number OCR
    enable_team_classification=True,  # Team color detection
    conf_threshold=0.25,     # Detection confidence
    ball_conf_threshold=0.15, # Ball confidence
    track_buffer=60          # Tracking buffer
)
```

### Methods

#### analyze_frame(frame, frame_number=0)
Analyze a single frame.

**Parameters:**
- `frame`: numpy array (BGR format from OpenCV)
- `frame_number`: Optional frame index for tracking

**Returns:** `FrameAnalysis` object

```python
frame = cv2.imread("frame.jpg")
analysis = analytics.analyze_frame(frame, frame_number=0)

# Access results
for player in analysis.players:
    print(f"Player {player.track_id}: {player.jersey_number}")
```

#### process_video(video_path, **kwargs)
Process entire video file.

**Parameters:**
- `video_path`: Path to input video
- `output_path`: Optional output path
- `detect_every_n`: Process every N frames
- `show_tracks`: Show tracking trajectories
- `show_preview`: Show live preview
- `show_jersey_numbers`: Show jersey numbers
- `show_team_colors`: Color-code teams
- `show_ball_possession`: Show possession info

**Returns:** Dictionary with statistics

```python
stats = analytics.process_video(
    "match.mp4",
    output_path="output.mp4",
    show_preview=True
)
print(f"Processing FPS: {stats['avg_fps']}")
```

## 🏃‍♂️ Player

Player detection result.

**Attributes:**
```python
class Player:
    track_id: int                    # Unique tracking ID
    bbox: Tuple[int, int, int, int] # (x1, y1, x2, y2)
    confidence: float               # Detection confidence
    team: Team                      # Team enum
    jersey_number: Optional[str]    # "7", "10", etc.
    jersey_color: Optional[Tuple[int, int, int]]  # RGB color
    distance_to_ball: float         # Pixels to ball
    has_ball: bool                  # True if closest to ball
    position: Tuple[int, int]       # Center position (x, y)
    velocity: Tuple[float, float]   # Velocity (vx, vy)
```

## ⚽ Ball

Ball detection result.

**Attributes:**
```python
class Ball:
    bbox: Tuple[int, int, int, int] # Bounding box
    confidence: float               # Detection confidence
    position: Tuple[int, int]       # Center position
    velocity: Tuple[float, float]   # Velocity vector
    possessed_by: Optional[int]     # Player track_id possessing ball
```

## 📊 FrameAnalysis

Complete analysis result for a frame.

**Attributes:**
```python
class FrameAnalysis:
    frame_number: int              # Frame index
    players: List[Player]          # All detected players
    ball: Optional[Ball]           # Ball detection or None
    team_a_players: List[Player]   # Team A players
    team_b_players: List[Player]   # Team B players
    ball_possession: Optional[Team] # Current possession
    closest_player_to_ball: Optional[Player]  # Closest player
    inference_time_ms: float       # Processing time
```

## 🏷️ Team

Team classification enum.

```python
class Team(Enum):
    UNKNOWN = 0
    TEAM_A = 1
    TEAM_B = 2
    REFEREE = 3
    GOALKEEPER_A = 4
    GOALKEEPER_B = 5
```

## 🎨 annotate_frame()

Add annotations to frame.

```python
annotated = analytics.annotate_frame(
    frame=frame,
    analysis=analysis,
    show_jersey_numbers=True,
    show_team_colors=True,
    show_ball_possession=True,
    show_distances=False
)
```

## 🏗️ FootballDetector

Faster, simpler detector class.

```python
from football_detector import FootballDetector

detector = FootballDetector(
    model_size="medium",
    device="cuda"
)

# Process video
detector.process_video(
    "match.mp4",
    output_path="output.mp4"
)
```

## 📈 Benchmark Functions

### benchmark_detector()
Benchmark detection performance.

```python
from football_detector import benchmark_detector

results = benchmark_detector()
# Returns list of benchmark results for different resolutions
```

## 🔧 Training API

### train_model()
Train a custom model.

```python
from train_football_model import train_model

results = train_model(
    data_yaml="datasets/football/data.yaml",
    model_size="large",
    epochs=100,
    batch_size=8,
    imgsz=640,
    device="cuda",
    name="my_model"
)
```

### export_model()
Export trained model.

```python
from train_football_model import export_model

exported_path = export_model(
    model_path="weights/best.pt",
    format="onnx"  # onnx, coreml, tflite, openvino
)
```

### validate_model()
Validate model accuracy.

```python
from train_football_model import validate_model

results = validate_model(
    model_path="weights/best.pt",
    data_yaml="data.yaml"
)
print(f"mAP50: {results.box.map50:.3f}")
```

## 📋 Roster Management

### Loading Roster

```python
import json

# Load roster
with open("sample_roster.json", "r") as f:
    roster = json.load(f)

# Access players
barcelona = roster["team_a"]
print(f"Team: {barcelona['name']}")
print(f"Player 10: {barcelona['players']['10']}")
```

### Roster Format

```json
{
  "team_a": {
    "name": "Team Name",
    "color_hint": "red|blue|white",
    "players": {
      "1": "Player One",
      "10": "Player Ten",
      "11": "Player Eleven"
    }
  },
  "team_b": {
    "name": "Opponent",
    "color_hint": "blue",
    "players": {
      "7": "Opponent Player"
    }
  }
}
```

## 🚨 Error Handling

### Common Exceptions

```python
try:
    analytics = FootballAnalytics(model_size="invalid")
except ValueError as e:
    print(f"Invalid model size: {e}")

try:
    stats = analytics.process_video("nonexistent.mp4")
except FileNotFoundError as e:
    print(f"Video not found: {e}")
```

### GPU Memory Issues

```python
# Handle CUDA out of memory
try:
    analytics = FootballAnalytics(device="cuda")
except RuntimeError as e:
    if "out of memory" in str(e):
        print("CUDA out of memory, falling back to CPU")
        analytics = FootballAnalytics(device="cpu")
```

## 📊 Performance Metrics

### Inference Speed

```python
import time

start = time.time()
analysis = analytics.analyze_frame(frame)
end = time.time()

fps = 1.0 / (end - start)
print(f"Inference FPS: {fps:.1f}")
```

### Memory Usage

```python
import psutil
import os

process = psutil.Process(os.getpid())
memory_mb = process.memory_info().rss / 1024 / 1024
print(f"Memory usage: {memory_mb:.1f} MB")
```

## 🔄 Advanced Usage

### Custom Post-processing

```python
def custom_analyzer(frame, analysis):
    # Add custom logic
    for player in analysis.players:
        if player.has_ball:
            # Custom ball possession logic
            pass

    return analysis

# Use in processing loop
cap = cv2.VideoCapture("match.mp4")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    analysis = analytics.analyze_frame(frame)
    analysis = custom_analyzer(frame, analysis)

    annotated = analytics.annotate_frame(frame, analysis)
    # Save or display
```

### Multi-camera Setup

```python
# Process multiple streams
streams = [
    "rtsp://camera1/stream",
    "rtsp://camera2/stream"
]

analytics_instances = [
    FootballAnalytics(device="cuda:0") for _ in streams
]

# Process in parallel
# (Implementation depends on your parallel processing setup)
```