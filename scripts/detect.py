#!/usr/bin/env python3
"""
Football Player and Ball Detection Script

Supports both YOLO11 and Soccana models for detecting players and balls
in football/soccer videos, webcam feeds, or streams.

Usage:
    python detect.py --video match.mp4 --model-type yolo11 --model-size xlarge
    python detect.py --video match.mp4 --model-type soccana
    python detect.py --webcam --model-type yolo11 --preview
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple, TYPE_CHECKING

# Add parent directory to path for model imports
sys.path.insert(0, str(Path(__file__).parent.parent))

if TYPE_CHECKING:
    import cv2
    import numpy as np
    from models.yolo11.config import YOLO11Config, MODEL_DESCRIPTIONS
    from models.soccana.config import SoccanaConfig


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Football Player and Ball Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # YOLO11 detection on video
  python detect.py --video match.mp4 --model-type yolo11 --model-size xlarge
  
  # Soccana model detection
  python detect.py --video match.mp4 --model-type soccana
  
  # Webcam with preview
  python detect.py --webcam --model-type yolo11 --preview
  
  # RTSP stream
  python detect.py --stream "rtsp://192.168.1.100/stream" --model-type yolo11
        """
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--video", type=str,
        help="Path to input video file"
    )
    input_group.add_argument(
        "--webcam", action="store_true",
        help="Use default webcam as input"
    )
    input_group.add_argument(
        "--stream", type=str,
        help="RTSP/HTTP stream URL"
    )
    
    # Model options
    parser.add_argument(
        "--model-type", type=str, default="yolo11",
        choices=["yolo11", "soccana"],
        help="Model type to use (default: yolo11)"
    )
    parser.add_argument(
        "--model-size", type=str, default="xlarge",
        choices=["nano", "small", "medium", "large", "xlarge"],
        help="YOLO11 model size (default: xlarge for highest accuracy)"
    )
    parser.add_argument(
        "--custom-model", type=str,
        help="Path to custom trained model weights"
    )
    
    # Detection options
    parser.add_argument(
        "--conf", type=float, default=0.25,
        help="Detection confidence threshold (default: 0.25)"
    )
    parser.add_argument(
        "--ball-conf", type=float, default=0.15,
        help="Ball detection confidence threshold (default: 0.15)"
    )
    
    # Output options
    parser.add_argument(
        "--output", type=str,
        help="Output video path (default: auto-generated)"
    )
    parser.add_argument(
        "--preview", action="store_true",
        help="Show live preview window"
    )
    parser.add_argument(
        "--skip", type=int, default=1,
        help="Process every N frames (default: 1, all frames)"
    )
    
    # Device options
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device to use for inference (default: auto)"
    )
    
    return parser.parse_args()


def get_device(preference: str = "auto") -> str:
    """Determine the best available device."""
    import torch
    
    if preference != "auto":
        return preference
    
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_yolo11_model(config, device: str, model_descriptions: dict):
    """Load YOLO11 model."""
    from ultralytics import YOLO
    
    print(f"Loading YOLO11 model: {config.model_name}")
    print(f"  Size: {config.model_size} - {model_descriptions[config.model_size]}")
    print(f"  Device: {device}")
    
    model = YOLO(str(config.weights_path))
    model.to(device)
    
    return model


def load_soccana_model(config, device: str):
    """Load Soccana model from HuggingFace."""
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO
    
    print(f"Loading Soccana model: {config.model_id}")
    print(f"  Device: {device}")
    
    # Download model from HuggingFace
    if config.local_weights and config.local_weights.exists():
        model_path = config.local_weights
    else:
        print("  Downloading from HuggingFace...")
        # Soccana model is at Model/weights/best.pt in the repo
        model_path = hf_hub_download(
            repo_id=config.model_id,
            filename="Model/weights/best.pt",
            cache_dir=str(config.cache_dir) if config.cache_dir else None,
        )
    
    model = YOLO(model_path)
    model.to(device)
    
    return model


def get_input_source(args: argparse.Namespace):
    """Get video capture object and source name."""
    import cv2
    
    if args.video:
        source = args.video
        cap = cv2.VideoCapture(source)
        name = Path(source).stem
    elif args.webcam:
        source = 0
        cap = cv2.VideoCapture(source)
        name = "webcam"
    else:  # stream
        source = args.stream
        cap = cv2.VideoCapture(source)
        name = "stream"
    
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")
    
    return cap, name


def setup_output_writer(cap, output_path: Optional[str], source_name: str):
    """Setup video writer for output."""
    import cv2
    
    if output_path is None:
        # Auto-generate output path
        output_dir = Path(__file__).parent.parent / "output"
        output_dir.mkdir(exist_ok=True)
        output_path = str(output_dir / f"{source_name}_detected.mp4")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Output will be saved to: {output_path}")
    
    return writer


def draw_detections(frame, results, conf_threshold: float):
    """Draw detection boxes on frame."""
    import cv2
    import numpy as np
    
    annotated = frame.copy()
    
    if results and len(results) > 0:
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
                
            for box in boxes:
                conf = float(box.conf[0])
                if conf < conf_threshold:
                    continue
                
                # Get box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                
                # Color based on class (green for person, orange for ball)
                if cls == 0:  # person
                    color = (0, 255, 0)
                    label = f"Player {conf:.2f}"
                elif cls == 32:  # sports ball
                    color = (0, 165, 255)
                    label = f"Ball {conf:.2f}"
                else:
                    color = (255, 0, 0)
                    label = f"Class {cls} {conf:.2f}"
                
                # Draw box and label
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated, label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2
                )
    
    return annotated


def run_detection(args: argparse.Namespace):
    """Run object detection on input source."""
    import cv2
    
    from models.yolo11.config import YOLO11Config, MODEL_DESCRIPTIONS
    from models.soccana.config import SoccanaConfig
    
    device = get_device(args.device)
    
    # Load model based on type
    if args.model_type == "yolo11":
        config = YOLO11Config(
            model_size=args.model_size,
            custom_weights=Path(args.custom_model) if args.custom_model else None,
            confidence_threshold=args.conf,
            ball_confidence_threshold=args.ball_conf,
        )
        model = load_yolo11_model(config, device, MODEL_DESCRIPTIONS)
    else:  # soccana
        config = SoccanaConfig(
            local_weights=Path(args.custom_model) if args.custom_model else None,
            confidence_threshold=args.conf,
            ball_confidence_threshold=args.ball_conf,
        )
        model = load_soccana_model(config, device)
    
    # Setup input and output
    cap, source_name = get_input_source(args)
    writer = setup_output_writer(cap, args.output, source_name)
    
    # Detection classes
    if args.model_type == "yolo11":
        classes = [0, 32]  # person, sports ball
    else:
        classes = None  # Soccana uses its own classes
    
    # Processing loop
    frame_count = 0
    start_time = time.time()
    
    print("\nStarting detection...")
    print("Press 'q' to quit" if args.preview else "Processing...")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Skip frames if requested
            if frame_count % args.skip != 0:
                if writer:
                    writer.write(frame)
                continue
            
            # Run detection
            results = model(
                frame,
                conf=args.conf,
                classes=classes,
                verbose=False
            )
            
            # Draw detections
            annotated = draw_detections(frame, results, args.conf)
            
            # Write output
            if writer:
                writer.write(annotated)
            
            # Show preview
            if args.preview:
                # Add FPS overlay
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                cv2.putText(
                    annotated, f"FPS: {fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2
                )
                
                cv2.imshow("Football Detection", annotated)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\nStopped by user")
                    break
                elif key == ord(' '):
                    # Pause
                    cv2.waitKey(0)
            
            # Progress update
            if frame_count % 100 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed
                print(f"Processed {frame_count} frames ({fps:.1f} FPS)")
    
    finally:
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        # Final stats
        elapsed = time.time() - start_time
        print(f"\nCompleted: {frame_count} frames in {elapsed:.1f}s ({frame_count/elapsed:.1f} FPS)")


def main():
    """Main entry point."""
    args = parse_args()
    
    print("=" * 60)
    print("Football Player and Ball Detection")
    print("=" * 60)
    print(f"Model: {args.model_type}" + (f" ({args.model_size})" if args.model_type == "yolo11" else ""))
    print(f"Confidence: {args.conf} (ball: {args.ball_conf})")
    print()
    
    try:
        run_detection(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
