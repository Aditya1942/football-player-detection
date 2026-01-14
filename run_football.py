#!/usr/bin/env python3
"""
⚽ Football Player & Ball Detection
===================================

High-performance detection optimized for football/soccer matches.
Uses YOLO11 + ByteTrack for real-time tracking.

Usage:
    # Process video
    python run_football.py --video match.mp4
    
    # Webcam
    python run_football.py --webcam
    
    # Optimized for speed (60+ FPS on MacBook)
    python run_football.py --video match.mp4 --fast
    
    # Maximum accuracy
    python run_football.py --video match.mp4 --accurate
"""

import argparse
from football_detector import FootballDetector


def main():
    parser = argparse.ArgumentParser(
        description="⚽ Football Player & Ball Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Input source
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=str, help="Path to video file")
    source.add_argument("--webcam", action="store_true", help="Use webcam")
    source.add_argument("--stream", type=str, help="Stream URL")
    
    # Model options
    parser.add_argument("--model", type=str, default="nano",
                        choices=["nano", "small", "medium", "large", "xlarge"],
                        help="Model size (default: nano for speed)")
    parser.add_argument("--custom-model", type=str, default=None,
                        help="Path to custom fine-tuned model")
    
    # Speed presets
    parser.add_argument("--fast", action="store_true",
                        help="Optimize for speed (nano model, skip=2)")
    parser.add_argument("--balanced", action="store_true", 
                        help="Balance speed and accuracy (small model, skip=1)")
    parser.add_argument("--accurate", action="store_true",
                        help="Optimize for accuracy (medium model, no skip)")
    
    # Detection options
    parser.add_argument("--skip", type=int, default=1,
                        help="Detect every N frames (default: 1)")
    parser.add_argument("--conf", type=float, default=0.3,
                        help="Confidence threshold (default: 0.3)")
    parser.add_argument("--no-track", action="store_true",
                        help="Disable tracking (detection only)")
    parser.add_argument("--no-ball", action="store_true",
                        help="Disable ball detection")
    
    # Output options
    parser.add_argument("--output", type=str, default=None,
                        help="Output video path")
    parser.add_argument("--preview", action="store_true",
                        help="Show live preview")
    
    args = parser.parse_args()
    
    # Apply presets
    model_size = args.model
    skip = args.skip
    
    if args.fast:
        model_size = "nano"
        skip = 2
        print("⚡ Fast mode: YOLO11-nano with skip=2")
    elif args.balanced:
        model_size = "small"
        skip = 1
        print("⚖️ Balanced mode: YOLO11-small with skip=1")
    elif args.accurate:
        model_size = "medium"
        skip = 1
        print("🎯 Accurate mode: YOLO11-medium with no skip")
    
    # Initialize detector
    print("\n" + "="*50)
    print("⚽ FOOTBALL PLAYER & BALL DETECTION")
    print("="*50)
    
    detector = FootballDetector(
        model_size=model_size,
        custom_model_path=args.custom_model,
        conf_threshold=args.conf
    )
    
    try:
        if args.video:
            stats = detector.process_video(
                video_path=args.video,
                output_path=args.output,
                detect_every_n=skip,
                show_tracks=not args.no_track,
                show_preview=args.preview
            )
            
            print("\n📊 Performance Summary:")
            print(f"   Detection FPS: {stats['detection_fps']}")
            print(f"   Effective FPS: {stats['effective_fps']} (with skip={skip})")
            
        elif args.webcam:
            detector.process_stream(
                source=0,
                detect_every_n=skip,
                show_tracks=not args.no_track,
                output_path=args.output
            )
            
        elif args.stream:
            detector.process_stream(
                source=args.stream,
                detect_every_n=skip,
                show_tracks=not args.no_track,
                output_path=args.output
            )
            
    except KeyboardInterrupt:
        print("\n⚠️ Interrupted")


if __name__ == "__main__":
    main()
