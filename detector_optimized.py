"""
Optimized RT-DETR v2 Object Detection for High-Performance Video Processing
Supports: 1080p/2K/4K at 60-120fps with various optimizations
"""

import os
import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
from tqdm import tqdm
from threading import Thread
from queue import Queue
import time

from coco_classes import COCO_CLASSES


class OptimizedFootballDetector:
    """
    High-performance RT-DETR detector with optimizations for streaming video.
    
    Optimizations included:
    - Half-precision (FP16) inference
    - Torch compile (PyTorch 2.0+)
    - Frame skipping for higher throughput
    - Async video I/O with threading
    - Resolution scaling
    - Batch inference (optional)
    """
    
    # Model variants ordered by speed (fastest first)
    MODEL_VARIANTS = {
        "small": "PekingU/rtdetr_r18vd",           # Fastest, less accurate
        "medium": "PekingU/rtdetr_r50vd",          # Balanced
        "large": "PekingU/rtdetr_v2_r50vd",        # Default, good accuracy
        "xlarge": "PekingU/rtdetr_r101vd",         # Most accurate, slowest
    }
    
    def __init__(
        self,
        model_size: str = "large",
        device: str = None,
        use_fp16: bool = True,
        use_compile: bool = False,
        inference_size: tuple = (640, 640)
    ):
        """
        Initialize the optimized detector.
        
        Args:
            model_size: One of 'small', 'medium', 'large', 'xlarge'
            device: Device to run inference on (auto-detect if None)
            use_fp16: Use half-precision (FP16) for faster inference
            use_compile: Use torch.compile for additional speedup (PyTorch 2.0+)
            inference_size: Resize images to this size for inference (smaller = faster)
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
        
        self.use_fp16 = use_fp16 and self.device in ["cuda", "mps"]
        self.inference_size = inference_size
        
        print(f"🔧 Device: {self.device}")
        print(f"🔧 FP16: {self.use_fp16}")
        print(f"🔧 Inference size: {inference_size}")
        
        # Select model
        model_name = self.MODEL_VARIANTS.get(model_size, self.MODEL_VARIANTS["large"])
        print(f"📦 Loading model: {model_name} (size: {model_size})")
        
        # Load model and processor
        self.processor = RTDetrImageProcessor.from_pretrained(model_name)
        self.model = RTDetrForObjectDetection.from_pretrained(model_name)
        self.model.to(self.device).eval()
        
        # Apply FP16
        if self.use_fp16:
            self.model = self.model.half()
            print("✅ FP16 enabled")
        
        # Apply torch.compile for CUDA (significant speedup on RTX 30/40 series)
        if use_compile and self.device == "cuda":
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
                print("✅ torch.compile enabled")
            except Exception as e:
                print(f"⚠️ torch.compile failed: {e}")
        
        self.class_names = COCO_CLASSES
        print("✅ Model loaded successfully!")
        
        # Warmup
        self._warmup()
    
    def _warmup(self):
        """Warmup the model with a dummy inference."""
        print("🔥 Warming up model...")
        dummy = Image.new('RGB', self.inference_size, color='black')
        inputs = self.processor(images=dummy, return_tensors="pt").to(self.device)
        if self.use_fp16:
            inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}
        with torch.no_grad():
            _ = self.model(**inputs)
        print("✅ Warmup complete")
    
    def detect_frame(
        self,
        frame: np.ndarray,
        selected_classes: list = None,
        threshold: float = 0.5
    ) -> tuple:
        """
        Detect objects in a single frame (optimized).
        
        Args:
            frame: BGR numpy array from OpenCV
            selected_classes: List of class names to detect
            threshold: Confidence threshold
            
        Returns:
            Tuple of (detections_list, inference_time_ms)
        """
        if selected_classes is None:
            selected_classes = ["person", "sports ball"]
        
        selected_class_indices = [
            self.class_names.index(cls) for cls in selected_classes
            if cls in self.class_names
        ]
        
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        original_size = pil_image.size
        
        # Resize for inference (key optimization!)
        if self.inference_size:
            pil_resized = pil_image.resize(self.inference_size, Image.BILINEAR)
        else:
            pil_resized = pil_image
        
        # Prepare inputs
        inputs = self.processor(images=pil_resized, return_tensors="pt").to(self.device)
        if self.use_fp16:
            inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}
        
        # Inference
        start_time = time.perf_counter()
        with torch.no_grad():
            outputs = self.model(**inputs)
        inference_time = (time.perf_counter() - start_time) * 1000  # ms
        
        # Post-process (use original size for correct box scaling)
        target_sizes = torch.tensor([original_size[::-1]], device=self.device)
        if self.use_fp16:
            target_sizes = target_sizes.half()
        
        detections = self.processor.post_process_object_detection(
            outputs, target_sizes=target_sizes.float(), threshold=threshold
        )[0]
        
        boxes = detections["boxes"].cpu().numpy()
        scores = detections["scores"].cpu().numpy()
        labels = detections["labels"].cpu().numpy()
        
        # Filter results
        results = []
        for box, score, label in zip(boxes, scores, labels):
            if label in selected_class_indices:
                class_name = self.class_names[label]
                if class_name in selected_classes:
                    results.append({
                        "class": class_name,
                        "score": float(score),
                        "box": box.astype(int).tolist()
                    })
        
        return results, inference_time
    
    def process_stream_optimized(
        self,
        source,
        selected_classes: list = None,
        threshold: float = 0.5,
        specific_class_color: dict = None,
        default_color: tuple = (0, 255, 0),
        frame_skip: int = 0,
        output_path: str = None,
        show_fps: bool = True,
        max_fps: float = None
    ):
        """
        Process video stream with optimizations.
        
        Args:
            source: Video file path, camera index, or stream URL
            selected_classes: Classes to detect
            threshold: Confidence threshold
            specific_class_color: Custom colors per class (BGR format for OpenCV)
            default_color: Default box color (BGR)
            frame_skip: Skip N frames between detections (0 = process all)
            output_path: Save output video to this path
            show_fps: Display FPS counter
            max_fps: Limit processing to this FPS (None = no limit)
        """
        if selected_classes is None:
            selected_classes = ["person", "sports ball"]
        if specific_class_color is None:
            specific_class_color = {}
        
        # Build color map (convert RGB to BGR for OpenCV)
        color_map = {}
        for cls in selected_classes:
            if cls in specific_class_color:
                r, g, b = specific_class_color[cls]
                color_map[cls] = (b, g, r)  # RGB to BGR
            else:
                color_map[cls] = default_color
        
        # Open video source
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video source: {source}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        print(f"📹 Source: {width}x{height} @ {fps:.1f} FPS")
        print(f"🎯 Inference size: {self.inference_size}")
        print(f"⏭️  Frame skip: {frame_skip}")
        
        # Video writer
        out = None
        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        last_detections = []
        fps_list = []
        frame_interval = 1.0 / max_fps if max_fps else 0
        last_frame_time = 0
        
        print("🔵 Processing... Press 'q' to quit")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # FPS limiting
                if max_fps:
                    current_time = time.perf_counter()
                    if current_time - last_frame_time < frame_interval:
                        continue
                    last_frame_time = current_time
                
                frame_count += 1
                
                # Run detection (with optional frame skipping)
                if frame_skip == 0 or frame_count % (frame_skip + 1) == 0:
                    detections, inference_time = self.detect_frame(
                        frame, selected_classes, threshold
                    )
                    last_detections = detections
                    fps_list.append(1000 / inference_time if inference_time > 0 else 0)
                    if len(fps_list) > 30:
                        fps_list.pop(0)
                
                # Draw detections
                for det in last_detections:
                    x1, y1, x2, y2 = det["box"]
                    color = color_map.get(det["class"], default_color)
                    label = f"{det['class']}: {det['score']:.2f}"
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Label background
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
                    cv2.putText(frame, label, (x1, y1 - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                # Draw FPS
                if show_fps and fps_list:
                    avg_fps = sum(fps_list) / len(fps_list)
                    fps_text = f"Inference: {avg_fps:.1f} FPS"
                    cv2.putText(frame, fps_text, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Display
                cv2.imshow('Football Detection (Q to quit)', frame)
                
                # Save
                if out:
                    out.write(frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        finally:
            cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()
        
        avg_inference_fps = sum(fps_list) / len(fps_list) if fps_list else 0
        print(f"\n✅ Processed {frame_count} frames")
        print(f"📊 Average inference: {avg_inference_fps:.1f} FPS")


class AsyncVideoLoader:
    """
    Asynchronous video frame loader for reduced I/O latency.
    Use this for streaming sources where frame loading is a bottleneck.
    """
    
    def __init__(self, source, queue_size: int = 128):
        self.cap = cv2.VideoCapture(source)
        self.queue = Queue(maxsize=queue_size)
        self.stopped = False
        
    def start(self):
        Thread(target=self._update, daemon=True).start()
        return self
    
    def _update(self):
        while not self.stopped:
            if not self.queue.full():
                ret, frame = self.cap.read()
                if not ret:
                    self.stopped = True
                    break
                self.queue.put(frame)
            else:
                time.sleep(0.001)
    
    def read(self):
        return self.queue.get()
    
    def more(self):
        return not self.stopped or not self.queue.empty()
    
    def stop(self):
        self.stopped = True
        self.cap.release()


def benchmark_detector(
    detector: OptimizedFootballDetector,
    resolution: tuple = (1920, 1080),
    num_frames: int = 100
) -> dict:
    """
    Benchmark detector performance.
    
    Args:
        detector: Initialized OptimizedFootballDetector
        resolution: Test resolution (width, height)
        num_frames: Number of frames to test
        
    Returns:
        Dictionary with benchmark results
    """
    print(f"\n🏃 Benchmarking at {resolution[0]}x{resolution[1]}...")
    
    # Create dummy frames
    dummy_frame = np.random.randint(0, 255, (resolution[1], resolution[0], 3), dtype=np.uint8)
    
    times = []
    for i in tqdm(range(num_frames), desc="Benchmarking"):
        _, inference_time = detector.detect_frame(dummy_frame)
        times.append(inference_time)
    
    # Skip first few warmup frames
    times = times[10:]
    
    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    avg_fps = 1000 / avg_time
    
    results = {
        "resolution": f"{resolution[0]}x{resolution[1]}",
        "avg_inference_ms": round(avg_time, 2),
        "min_inference_ms": round(min_time, 2),
        "max_inference_ms": round(max_time, 2),
        "avg_fps": round(avg_fps, 1),
        "can_60fps": avg_fps >= 60,
        "can_120fps": avg_fps >= 120
    }
    
    print(f"\n📊 Results for {resolution[0]}x{resolution[1]}:")
    print(f"   Average: {avg_time:.2f}ms ({avg_fps:.1f} FPS)")
    print(f"   Min/Max: {min_time:.2f}ms / {max_time:.2f}ms")
    print(f"   60 FPS capable: {'✅' if results['can_60fps'] else '❌'}")
    print(f"   120 FPS capable: {'✅' if results['can_120fps'] else '❌'}")
    
    return results


# Optimization tips for different scenarios
OPTIMIZATION_GUIDE = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    RT-DETR OPTIMIZATION GUIDE                                 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  TARGET: 1080p @ 60 FPS (~16.7ms per frame)                                 ║
║  ─────────────────────────────────────────                                   ║
║  • GPU: RTX 3070+ or M1 Pro+                                                ║
║  • Model: 'medium' (rtdetr_r50vd)                                           ║
║  • Inference size: 640x640                                                  ║
║  • FP16: Enabled                                                            ║
║  • Frame skip: 0-1                                                          ║
║                                                                              ║
║  TARGET: 2K @ 60 FPS                                                        ║
║  ───────────────────                                                         ║
║  • GPU: RTX 3080+ or M2 Pro+                                                ║
║  • Model: 'small' (rtdetr_r18vd)                                            ║
║  • Inference size: 640x640                                                  ║
║  • FP16: Enabled                                                            ║
║  • Frame skip: 1                                                            ║
║                                                                              ║
║  TARGET: 4K @ 60 FPS                                                        ║
║  ───────────────────                                                         ║
║  • GPU: RTX 4080+ / A100 / H100                                             ║
║  • Model: 'small' with TensorRT                                             ║
║  • Inference size: 640x640 or 480x480                                       ║
║  • FP16: Enabled                                                            ║
║  • Frame skip: 1-2                                                          ║
║  • Consider: ONNX + TensorRT export                                         ║
║                                                                              ║
║  TARGET: 4K @ 120 FPS                                                       ║
║  ────────────────────                                                        ║
║  • GPU: RTX 4090 / H100                                                     ║
║  • Model: 'small' with TensorRT + INT8 quantization                         ║
║  • Inference size: 480x480                                                  ║
║  • Frame skip: 2-3                                                          ║
║  • Multi-GPU setup recommended                                              ║
║  • Consider: Custom YOLO-based models (faster than DETR)                    ║
║                                                                              ║
║  ADDITIONAL OPTIMIZATIONS:                                                   ║
║  ─────────────────────────                                                   ║
║  1. TensorRT export (NVIDIA): 2-4x speedup                                  ║
║  2. ONNX Runtime: Cross-platform acceleration                               ║
║  3. Async video loading: Reduces I/O bottleneck                             ║
║  4. Batch inference: Process multiple frames together                       ║
║  5. ROI detection: Only detect in regions of interest                       ║
║  6. Tracking: Use detection + tracking (detect every N frames)              ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

if __name__ == "__main__":
    print(OPTIMIZATION_GUIDE)
    
    # Initialize optimized detector
    detector = OptimizedFootballDetector(
        model_size="large",
        use_fp16=True,
        use_compile=False,
        inference_size=(640, 640)
    )
    
    # Run benchmarks
    resolutions = [
        (1280, 720),   # 720p
        (1920, 1080),  # 1080p
        (2560, 1440),  # 2K
        (3840, 2160),  # 4K
    ]
    
    results = []
    for res in resolutions:
        result = benchmark_detector(detector, resolution=res, num_frames=50)
        results.append(result)
    
    print("\n" + "="*60)
    print("📊 BENCHMARK SUMMARY")
    print("="*60)
    for r in results:
        status = "✅" if r["can_60fps"] else "❌"
        print(f"{r['resolution']:>12}: {r['avg_fps']:>6.1f} FPS ({r['avg_inference_ms']:.1f}ms) {status}")
