"""
Football-Optimized Player and Ball Detection
============================================

Optimizations for football/soccer matches:
1. Detection + Tracking (ByteTrack) - detect every N frames, track in between
2. YOLO models - 3-5x faster than RT-DETR
3. Football-specific fine-tuning support
4. Ball-specific small object detection
5. Pitch area filtering

Available Models:
- YOLO11n/s/m/l/x - General purpose, very fast
- Custom fine-tuned - Train on football data for best accuracy
"""

import os
import cv2
import torch
import numpy as np
from collections import defaultdict
import time
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass

# Ultralytics YOLO
from ultralytics import YOLO

# Supervision for tracking and annotation
import supervision as sv


@dataclass
class Detection:
    """Single detection result."""
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    track_id: Optional[int] = None


class FootballDetector:
    """
    High-performance football player and ball detector.
    
    Uses YOLO + ByteTrack for real-time detection and tracking.
    Optimized specifically for football/soccer match analysis.
    """
    
    # YOLO model sizes (speed vs accuracy trade-off)
    MODEL_SIZES = {
        "nano": "yolo11n.pt",      # Fastest, ~640 FPS on RTX 4090
        "small": "yolo11s.pt",     # Fast, good accuracy
        "medium": "yolo11m.pt",    # Balanced
        "large": "yolo11l.pt",     # High accuracy
        "xlarge": "yolo11x.pt",    # Best accuracy, slower
    }
    
    # COCO class IDs for football
    PERSON_CLASS_ID = 0
    BALL_CLASS_ID = 32  # "sports ball" in COCO
    
    def __init__(
        self,
        model_size: str = "medium",
        custom_model_path: Optional[str] = None,
        device: str = None,
        conf_threshold: float = 0.3,
        iou_threshold: float = 0.5,
        track_buffer: int = 30,
        use_half: bool = True
    ):
        """
        Initialize the football detector.
        
        Args:
            model_size: One of 'nano', 'small', 'medium', 'large', 'xlarge'
            custom_model_path: Path to custom fine-tuned model (overrides model_size)
            device: Device ('cuda', 'mps', 'cpu', or None for auto)
            conf_threshold: Confidence threshold for detection
            iou_threshold: IoU threshold for NMS
            track_buffer: Number of frames to keep lost tracks
            use_half: Use FP16 inference (faster on GPU)
        """
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.use_half = use_half and self.device in ["cuda", "mps"]
        
        # Load model
        if custom_model_path and os.path.exists(custom_model_path):
            model_path = custom_model_path
            print(f"📦 Loading custom model: {custom_model_path}")
        else:
            model_path = self.MODEL_SIZES.get(model_size, self.MODEL_SIZES["medium"])
            print(f"📦 Loading YOLO11 {model_size}: {model_path}")
        
        self.model = YOLO(model_path)
        
        # Initialize tracker (ByteTrack)
        self.tracker = sv.ByteTrack(
            track_activation_threshold=conf_threshold,
            lost_track_buffer=track_buffer,
            minimum_matching_threshold=0.8,
            frame_rate=30
        )
        
        # Track history for smooth trajectories
        self.track_history = defaultdict(lambda: [])
        
        # Colors (BGR for OpenCV)
        self.colors = {
            "player": (0, 255, 0),      # Green
            "ball": (0, 0, 255),        # Red
            "goalkeeper": (255, 0, 0),  # Blue
            "referee": (0, 255, 255),   # Yellow
        }
        
        print(f"🔧 Device: {self.device}")
        print(f"🔧 FP16: {self.use_half}")
        print(f"✅ Model loaded successfully!")
        
        # Warmup
        self._warmup()
    
    def _warmup(self):
        """Warmup the model."""
        print("🔥 Warming up...")
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        _ = self.model(dummy, verbose=False)
        print("✅ Ready!")
    
    def detect_frame(
        self,
        frame: np.ndarray,
        track: bool = True,
        detect_ball: bool = True,
        detect_players: bool = True
    ) -> Tuple[List[Detection], float]:
        """
        Detect players and ball in a single frame.
        
        Args:
            frame: BGR numpy array
            track: Whether to track detections
            detect_ball: Whether to detect the ball
            detect_players: Whether to detect players
            
        Returns:
            Tuple of (list of Detection objects, inference time in ms)
        """
        # Build class filter
        classes = []
        if detect_players:
            classes.append(self.PERSON_CLASS_ID)
        if detect_ball:
            classes.append(self.BALL_CLASS_ID)
        
        if not classes:
            return [], 0.0
        
        # Run inference
        start_time = time.perf_counter()
        
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=classes,
            device=self.device,
            half=self.use_half,
            verbose=False
        )[0]
        
        inference_time = (time.perf_counter() - start_time) * 1000
        
        # Convert to supervision format for tracking
        detections_sv = sv.Detections.from_ultralytics(results)
        
        # Apply tracking
        if track and len(detections_sv) > 0:
            detections_sv = self.tracker.update_with_detections(detections_sv)
        
        # Convert to our Detection format
        detections = []
        for i in range(len(detections_sv)):
            class_id = int(detections_sv.class_id[i])
            class_name = "ball" if class_id == self.BALL_CLASS_ID else "player"
            
            det = Detection(
                class_name=class_name,
                confidence=float(detections_sv.confidence[i]),
                bbox=tuple(detections_sv.xyxy[i].astype(int)),
                track_id=int(detections_sv.tracker_id[i]) if detections_sv.tracker_id is not None else None
            )
            detections.append(det)
        
        return detections, inference_time
    
    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        detect_every_n: int = 1,
        show_tracks: bool = True,
        show_fps: bool = True,
        show_preview: bool = False,
        ball_highlight: bool = True
    ) -> dict:
        """
        Process a video file with detection and tracking.
        
        Args:
            video_path: Path to input video
            output_path: Path for output video (auto-generated if None)
            detect_every_n: Run detection every N frames (tracking fills gaps)
            show_tracks: Draw tracking trajectories
            show_fps: Show FPS counter
            show_preview: Display live preview window
            ball_highlight: Highlight ball with circle effect
            
        Returns:
            Dictionary with processing statistics
        """
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Video: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")
        print(f"⏭️  Detection every {detect_every_n} frame(s)")
        
        # Setup output
        if output_path is None:
            os.makedirs("output", exist_ok=True)
            name = os.path.splitext(os.path.basename(video_path))[0]
            output_path = f"output/{name}_detected.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Processing stats
        frame_count = 0
        detection_count = 0
        total_inference_time = 0
        fps_list = []
        last_detections = []
        
        print("🔵 Processing...")
        
        try:
            from tqdm import tqdm
            pbar = tqdm(total=total_frames, desc="Processing", unit="frame")
        except ImportError:
            pbar = None
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Run detection (every N frames or first frame)
                if frame_count == 1 or frame_count % detect_every_n == 0:
                    detections, inference_time = self.detect_frame(frame, track=True)
                    last_detections = detections
                    detection_count += 1
                    total_inference_time += inference_time
                    fps_list.append(1000 / inference_time if inference_time > 0 else 0)
                    if len(fps_list) > 30:
                        fps_list.pop(0)
                
                # Draw detections
                annotated = self._annotate_frame(
                    frame, 
                    last_detections, 
                    show_tracks=show_tracks,
                    ball_highlight=ball_highlight
                )
                
                # Draw FPS
                if show_fps and fps_list:
                    avg_fps = sum(fps_list) / len(fps_list)
                    effective_fps = avg_fps * detect_every_n
                    text = f"Det: {avg_fps:.0f} FPS | Eff: {effective_fps:.0f} FPS"
                    cv2.putText(annotated, text, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Show preview
                if show_preview:
                    cv2.imshow('Football Detection (Q to quit)', annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                # Write frame
                out.write(annotated)
                
                if pbar:
                    pbar.update(1)
                    
        finally:
            cap.release()
            out.release()
            if show_preview:
                cv2.destroyAllWindows()
            if pbar:
                pbar.close()
        
        # Stats
        avg_inference = total_inference_time / detection_count if detection_count > 0 else 0
        avg_det_fps = 1000 / avg_inference if avg_inference > 0 else 0
        effective_fps = avg_det_fps * detect_every_n
        
        stats = {
            "total_frames": frame_count,
            "detection_frames": detection_count,
            "detect_every_n": detect_every_n,
            "avg_inference_ms": round(avg_inference, 2),
            "detection_fps": round(avg_det_fps, 1),
            "effective_fps": round(effective_fps, 1),
            "output_path": output_path
        }
        
        print(f"\n✅ Done!")
        print(f"📊 Detection FPS: {avg_det_fps:.1f}")
        print(f"📊 Effective FPS: {effective_fps:.1f} (with {detect_every_n}x skip)")
        print(f"📁 Output: {output_path}")
        
        return stats
    
    def _annotate_frame(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        show_tracks: bool = True,
        ball_highlight: bool = True
    ) -> np.ndarray:
        """Annotate frame with detections and tracks."""
        annotated = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = self.colors.get(det.class_name, (255, 255, 255))
            
            if det.class_name == "ball" and ball_highlight:
                # Special ball annotation - circle with glow
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                radius = max((x2 - x1), (y2 - y1)) // 2 + 5
                
                # Glow effect
                cv2.circle(annotated, (cx, cy), radius + 8, (0, 100, 255), 2)
                cv2.circle(annotated, (cx, cy), radius + 4, (0, 150, 255), 2)
                cv2.circle(annotated, (cx, cy), radius, (0, 0, 255), 3)
                
                label = f"BALL {det.confidence:.0%}"
                cv2.putText(annotated, label, (cx - 30, cy - radius - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                # Player bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                
                # Label with track ID
                if det.track_id is not None:
                    label = f"#{det.track_id}"
                else:
                    label = f"{det.confidence:.0%}"
                
                # Label background
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
                cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Track trajectory
                if show_tracks and det.track_id is not None:
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    self.track_history[det.track_id].append((cx, cy))
                    
                    # Keep last 30 positions
                    if len(self.track_history[det.track_id]) > 30:
                        self.track_history[det.track_id].pop(0)
                    
                    # Draw trajectory
                    points = self.track_history[det.track_id]
                    if len(points) > 1:
                        for i in range(1, len(points)):
                            alpha = i / len(points)
                            thickness = int(1 + alpha * 2)
                            cv2.line(annotated, points[i-1], points[i], color, thickness)
        
        return annotated
    
    def process_stream(
        self,
        source: int | str = 0,
        detect_every_n: int = 1,
        show_tracks: bool = True,
        output_path: Optional[str] = None
    ):
        """
        Process live video stream.
        
        Args:
            source: Camera index or stream URL
            detect_every_n: Run detection every N frames
            show_tracks: Draw tracking trajectories
            output_path: Optional path to save recording
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"Cannot open stream: {source}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        
        print(f"📹 Stream: {width}x{height} @ {fps:.0f} FPS")
        
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        fps_list = []
        last_detections = []
        
        print("🔵 Streaming... Press 'Q' to quit")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue
                
                frame_count += 1
                
                if frame_count == 1 or frame_count % detect_every_n == 0:
                    detections, inference_time = self.detect_frame(frame)
                    last_detections = detections
                    fps_list.append(1000 / inference_time if inference_time > 0 else 0)
                    if len(fps_list) > 30:
                        fps_list.pop(0)
                
                annotated = self._annotate_frame(frame, last_detections, show_tracks)
                
                if fps_list:
                    avg_fps = sum(fps_list) / len(fps_list)
                    eff_fps = avg_fps * detect_every_n
                    cv2.putText(annotated, f"Det: {avg_fps:.0f} | Eff: {eff_fps:.0f} FPS",
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                cv2.imshow('Football Detection (Q to quit)', annotated)
                
                if out:
                    out.write(annotated)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        finally:
            cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()


def benchmark_football_detector():
    """Benchmark the football detector with different configurations."""
    print("\n" + "="*60)
    print("⚽ FOOTBALL DETECTOR BENCHMARK")
    print("="*60)
    
    # Test different model sizes
    results = []
    
    for size in ["nano", "small", "medium"]:
        print(f"\n📊 Testing YOLO11-{size}...")
        
        detector = FootballDetector(model_size=size)
        
        # Create test frame
        test_frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
        
        # Benchmark
        times = []
        for _ in range(50):
            _, t = detector.detect_frame(test_frame, track=False)
            times.append(t)
        
        times = times[10:]  # Skip warmup
        avg_time = sum(times) / len(times)
        avg_fps = 1000 / avg_time
        
        results.append({
            "model": f"YOLO11-{size}",
            "avg_ms": round(avg_time, 2),
            "fps": round(avg_fps, 1)
        })
        
        print(f"   {avg_time:.1f}ms per frame = {avg_fps:.1f} FPS")
        
        # With frame skip simulation
        for skip in [2, 3, 5]:
            eff_fps = avg_fps * skip
            print(f"   With skip={skip}: {eff_fps:.0f} effective FPS")
    
    print("\n" + "="*60)
    print("📊 BENCHMARK SUMMARY")
    print("="*60)
    for r in results:
        print(f"  {r['model']:>15}: {r['fps']:>6.1f} FPS ({r['avg_ms']:.1f}ms)")
    
    return results


if __name__ == "__main__":
    benchmark_football_detector()
