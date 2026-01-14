"""
RT-DETR v2 Object Detection for Football Videos
Based on: https://github.com/Labellerr/Hands-On-Learning-in-Computer-Vision
"""

import os
import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
from tqdm import tqdm

from coco_classes import COCO_CLASSES


class FootballDetector:
    """RT-DETR v2 based detector for football players and ball detection."""
    
    def __init__(self, model_name: str = "PekingU/rtdetr_v2_r50vd", device: str = None):
        """
        Initialize the football detector.
        
        Args:
            model_name: HuggingFace model name for RT-DETR v2
            device: Device to run inference on ('cuda', 'mps', 'cpu', or None for auto)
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
            
        print(f"🔧 Using device: {self.device}")
        
        # Load model and processor
        print(f"📦 Loading RT-DETR v2 model: {model_name}")
        self.processor = RTDetrImageProcessor.from_pretrained(model_name)
        self.model = RTDetrForObjectDetection.from_pretrained(model_name)
        self.model.to(self.device).eval()
        print("✅ Model loaded successfully!")
        
        self.class_names = COCO_CLASSES
    
    def detect_image(
        self,
        image: Image.Image,
        selected_classes: list = None,
        threshold: float = 0.5,
        specific_class_color: dict = None,
        default_color: tuple = (0, 255, 0)
    ) -> tuple:
        """
        Run detection on a single image.
        
        Args:
            image: PIL Image to process
            selected_classes: List of class names to detect
            threshold: Confidence threshold
            specific_class_color: Dict mapping class names to RGB colors
            default_color: Default RGB color for bounding boxes
            
        Returns:
            Tuple of (annotated_image, detections_dict)
        """
        if selected_classes is None:
            selected_classes = ["person", "sports ball"]
        if specific_class_color is None:
            specific_class_color = {}
            
        # Get indices for selected classes
        selected_class_indices = [
            self.class_names.index(cls) for cls in selected_classes 
            if cls in self.class_names
        ]
        
        # Build color map
        color_map = {}
        for cls in selected_classes:
            if cls in specific_class_color:
                color_map[cls] = specific_class_color[cls]
            else:
                color_map[cls] = default_color
        
        # Run inference
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Post-process results
        target_sizes = torch.tensor([image.size[::-1]], device=self.device)
        detections = self.processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=threshold
        )[0]
        
        boxes = detections["boxes"].cpu().numpy()
        scores = detections["scores"].cpu().numpy()
        labels = detections["labels"].cpu().numpy()
        
        # Draw detections
        draw = ImageDraw.Draw(image)
        detection_results = []
        
        for box, score, label in zip(boxes, scores, labels):
            if label not in selected_class_indices:
                continue
                
            class_name = self.class_names[label]
            if class_name not in selected_classes:
                continue
            
            x1, y1, x2, y2 = box.astype(int)
            color = color_map[class_name]
            label_text = f"{class_name}: {score:.2f}"
            
            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # Draw label background
            text_bbox = draw.textbbox((0, 0), label_text)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            text_y = max(y1 - text_h - 4, 0)
            draw.rectangle([x1, text_y, x1 + text_w + 4, text_y + text_h + 4], fill=color)
            draw.text((x1 + 2, text_y + 2), label_text, fill="white")
            
            detection_results.append({
                "class": class_name,
                "score": float(score),
                "box": [int(x1), int(y1), int(x2), int(y2)]
            })
        
        return image, detection_results
    
    def process_video(
        self,
        video_path: str,
        output_path: str = None,
        selected_classes: list = None,
        threshold: float = 0.5,
        specific_class_color: dict = None,
        default_color: tuple = (0, 255, 0),
        show_preview: bool = False
    ) -> str:
        """
        Process a video file and detect objects frame by frame.
        
        Args:
            video_path: Path to input video file
            output_path: Path for output video (auto-generated if None)
            selected_classes: List of class names to detect
            threshold: Confidence threshold
            specific_class_color: Dict mapping class names to RGB colors
            default_color: Default RGB color for bounding boxes
            show_preview: Whether to show live preview window
            
        Returns:
            Path to the output video file
        """
        if selected_classes is None:
            selected_classes = ["person", "sports ball"]
        if specific_class_color is None:
            specific_class_color = {}
            
        # Prepare output path
        os.makedirs("output", exist_ok=True)
        if output_path is None:
            input_filename = os.path.splitext(os.path.basename(video_path))[0]
            output_path = f"output/{input_filename}_detected.mp4"
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"❌ Error: Cannot open video file: {video_path}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps == 0 or width == 0 or height == 0:
            raise ValueError("❌ Error: Failed to read video properties properly.")
        
        print(f"📹 Video info: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Get class indices
        selected_class_indices = [
            self.class_names.index(cls) for cls in selected_classes
            if cls in self.class_names
        ]
        
        # Build color map
        color_map = {}
        for cls in selected_classes:
            if cls in specific_class_color:
                color_map[cls] = specific_class_color[cls]
            else:
                color_map[cls] = default_color
        
        # Check display availability
        can_show = show_preview and "DISPLAY" in os.environ
        if show_preview and not can_show:
            print("⚠️ No DISPLAY environment found. Running in headless mode.")
        
        print("🔵 Processing video...")
        
        try:
            with tqdm(total=total_frames, desc="Processing", unit="frame") as pbar:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Convert frame to PIL Image
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(rgb_frame)
                    
                    # Run detection
                    inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
                    
                    with torch.no_grad():
                        outputs = self.model(**inputs)
                    
                    # Post-process
                    target_sizes = torch.tensor([pil_image.size[::-1]], device=self.device)
                    detections = self.processor.post_process_object_detection(
                        outputs, target_sizes=target_sizes, threshold=threshold
                    )[0]
                    
                    boxes = detections["boxes"].cpu().numpy()
                    scores = detections["scores"].cpu().numpy()
                    labels = detections["labels"].cpu().numpy()
                    
                    # Draw detections
                    draw = ImageDraw.Draw(pil_image)
                    
                    for box, score, label in zip(boxes, scores, labels):
                        if label not in selected_class_indices:
                            continue
                        
                        class_name = self.class_names[label]
                        if class_name not in selected_classes:
                            continue
                        
                        x1, y1, x2, y2 = box.astype(int)
                        color = color_map[class_name]
                        label_text = f"{class_name}: {score:.2f}"
                        
                        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                        text_bbox = draw.textbbox((0, 0), label_text)
                        text_w = text_bbox[2] - text_bbox[0]
                        text_h = text_bbox[3] - text_bbox[1]
                        text_y = max(y1 - text_h - 4, 0)
                        draw.rectangle([x1, text_y, x1 + text_w + 4, text_y + text_h + 4], fill=color)
                        draw.text((x1 + 2, text_y + 2), label_text, fill="white")
                    
                    # Convert back to OpenCV format
                    result_frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                    
                    # Show preview if available
                    if can_show:
                        cv2.imshow('RT-DETR Football Detection', result_frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            print("🛑 Stopped by user.")
                            break
                    
                    # Write frame
                    out.write(result_frame)
                    pbar.update(1)
                    
        finally:
            cap.release()
            out.release()
            if can_show:
                cv2.destroyAllWindows()
        
        print(f"✅ Detection video saved at: {output_path}")
        return output_path
    
    def process_stream(
        self,
        source: int | str = 0,
        selected_classes: list = None,
        threshold: float = 0.5,
        specific_class_color: dict = None,
        default_color: tuple = (0, 255, 0),
        output_path: str = None
    ):
        """
        Process a live video stream (webcam or URL).
        
        Args:
            source: Camera index (0, 1, ...) or stream URL
            selected_classes: List of class names to detect
            threshold: Confidence threshold
            specific_class_color: Dict mapping class names to RGB colors
            default_color: Default RGB color for bounding boxes
            output_path: Optional path to save the recording
        """
        if selected_classes is None:
            selected_classes = ["person", "sports ball"]
        if specific_class_color is None:
            specific_class_color = {}
        
        # Open stream
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"❌ Error: Cannot open video source: {source}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        print(f"📹 Stream info: {width}x{height} @ {fps:.1f} FPS")
        
        # Setup video writer if output path specified
        out = None
        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Get class indices
        selected_class_indices = [
            self.class_names.index(cls) for cls in selected_classes
            if cls in self.class_names
        ]
        
        # Build color map
        color_map = {}
        for cls in selected_classes:
            if cls in specific_class_color:
                color_map[cls] = specific_class_color[cls]
            else:
                color_map[cls] = default_color
        
        print("🔵 Starting live detection... Press 'q' to quit.")
        
        try:
            frame_count = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Failed to grab frame, retrying...")
                    continue
                
                # Convert frame to PIL Image
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                
                # Run detection
                inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                
                # Post-process
                target_sizes = torch.tensor([pil_image.size[::-1]], device=self.device)
                detections = self.processor.post_process_object_detection(
                    outputs, target_sizes=target_sizes, threshold=threshold
                )[0]
                
                boxes = detections["boxes"].cpu().numpy()
                scores = detections["scores"].cpu().numpy()
                labels = detections["labels"].cpu().numpy()
                
                # Draw detections
                draw = ImageDraw.Draw(pil_image)
                
                for box, score, label in zip(boxes, scores, labels):
                    if label not in selected_class_indices:
                        continue
                    
                    class_name = self.class_names[label]
                    if class_name not in selected_classes:
                        continue
                    
                    x1, y1, x2, y2 = box.astype(int)
                    color = color_map[class_name]
                    label_text = f"{class_name}: {score:.2f}"
                    
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                    text_bbox = draw.textbbox((0, 0), label_text)
                    text_w = text_bbox[2] - text_bbox[0]
                    text_h = text_bbox[3] - text_bbox[1]
                    text_y = max(y1 - text_h - 4, 0)
                    draw.rectangle([x1, text_y, x1 + text_w + 4, text_y + text_h + 4], fill=color)
                    draw.text((x1 + 2, text_y + 2), label_text, fill="white")
                
                # Convert back to OpenCV format
                result_frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                
                # Show preview
                cv2.imshow('RT-DETR Football Detection (Press Q to quit)', result_frame)
                
                # Save frame if recording
                if out:
                    out.write(result_frame)
                
                frame_count += 1
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("🛑 Stopped by user.")
                    break
                    
        finally:
            cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()
        
        print(f"✅ Processed {frame_count} frames")
        if output_path:
            print(f"📁 Recording saved to: {output_path}")


def RT_DETR_v2_OBJ_DET_VIDEO(
    video_path: str,
    selected_classes: list,
    class_names: list,
    specific_class_color: dict = None,
    default_color: tuple = (0, 255, 0),
    threshold: float = 0.5,
    show: bool = False
) -> str:
    """
    Legacy function matching the notebook API for backward compatibility.
    
    Args:
        video_path: Path to input video file
        selected_classes: List of class names to detect
        class_names: List of all class names (COCO classes)
        specific_class_color: Dict mapping class names to RGB colors
        default_color: Default RGB color for bounding boxes
        threshold: Confidence threshold
        show: Whether to show live preview window
        
    Returns:
        Path to the output video file
    """
    detector = FootballDetector()
    return detector.process_video(
        video_path=video_path,
        selected_classes=selected_classes,
        threshold=threshold,
        specific_class_color=specific_class_color,
        default_color=default_color,
        show_preview=show
    )
