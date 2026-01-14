#!/usr/bin/env python3
"""
Football Player Detection using RT-DETR v2
==========================================

This script demonstrates how to detect football players and balls
in video files or live streams using RT-DETR v2 object detection.

Usage:
    # Process a video file
    python main.py --video path/to/football_match.mp4
    
    # Process with webcam
    python main.py --webcam
    
    # Process a stream URL
    python main.py --stream "rtsp://your-stream-url"
"""

import argparse
from detector import FootballDetector, RT_DETR_v2_OBJ_DET_VIDEO
from coco_classes import COCO_CLASSES, FOOTBALL_CLASSES


def main():
    parser = argparse.ArgumentParser(
        description="Football Player Detection using RT-DETR v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --video match.mp4                    # Process video file
  python main.py --video match.mp4 --threshold 0.6   # Higher confidence threshold
  python main.py --webcam                             # Use webcam
  python main.py --stream "rtsp://url"                # Process RTSP stream
        """
    )
    
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--video", type=str, 
        help="Path to input video file"
    )
    source_group.add_argument(
        "--webcam", action="store_true",
        help="Use webcam for live detection"
    )
    source_group.add_argument(
        "--stream", type=str,
        help="URL for video stream (RTSP, HTTP, etc.)"
    )
    
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Detection confidence threshold (default: 0.5)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for processed video"
    )
    parser.add_argument(
        "--preview", action="store_true",
        help="Show live preview window during processing"
    )
    parser.add_argument(
        "--device", type=str, choices=["cuda", "mps", "cpu"], default=None,
        help="Device to use for inference (default: auto-detect)"
    )
    
    args = parser.parse_args()
    
    # Define colors for detection visualization
    # Red for players, Blue for ball (in RGB format)
    specific_colors = {
        'person': (255, 0, 0),        # Red for players
        'sports ball': (0, 0, 255)    # Blue for ball
    }
    
    # Initialize detector
    print("=" * 50)
    print("⚽ Football Player Detection with RT-DETR v2")
    print("=" * 50)
    
    detector = FootballDetector(device=args.device)
    
    try:
        if args.video:
            # Process video file
            print(f"\n📂 Processing video: {args.video}")
            output_path = detector.process_video(
                video_path=args.video,
                output_path=args.output,
                selected_classes=FOOTBALL_CLASSES,
                threshold=args.threshold,
                specific_class_color=specific_colors,
                show_preview=args.preview
            )
            print(f"\n🎉 Done! Output saved to: {output_path}")
            
        elif args.webcam:
            # Use webcam
            print("\n📹 Starting webcam detection...")
            detector.process_stream(
                source=0,
                selected_classes=FOOTBALL_CLASSES,
                threshold=args.threshold,
                specific_class_color=specific_colors,
                output_path=args.output
            )
            
        elif args.stream:
            # Process stream
            print(f"\n📡 Connecting to stream: {args.stream}")
            detector.process_stream(
                source=args.stream,
                selected_classes=FOOTBALL_CLASSES,
                threshold=args.threshold,
                specific_class_color=specific_colors,
                output_path=args.output
            )
            
    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


def run_example():
    """
    Run the example from the notebook.
    This demonstrates the RT_DETR_v2_OBJ_DET_VIDEO function.
    """
    # Example usage with a specific color for 'person' class (in RGB format)
    specific_colors = {
        'person': (255, 0, 0),        # Red
        'sports ball': (0, 0, 255)    # Blue
    }
    
    # Run detection with specific colors
    RT_DETR_v2_OBJ_DET_VIDEO(
        video_path='sample.mp4',           # Your input video
        selected_classes=['person', 'sports ball'],
        class_names=COCO_CLASSES,
        specific_class_color=specific_colors,
        threshold=0.5
    )


if __name__ == "__main__":
    main()
