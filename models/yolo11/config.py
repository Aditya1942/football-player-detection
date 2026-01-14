# YOLO11 Model Configuration
"""
Configuration for YOLO11 high-accuracy object detection model.
Supports multiple model sizes for football player and ball detection.
"""

from dataclasses import dataclass
from typing import Literal, Optional
from pathlib import Path


ModelSize = Literal["nano", "small", "medium", "large", "xlarge"]


@dataclass
class YOLO11Config:
    """YOLO11 model configuration."""
    
    # Model settings
    model_size: ModelSize = "xlarge"  # Default to highest accuracy
    custom_weights: Optional[Path] = None
    
    # Detection settings
    confidence_threshold: float = 0.25
    ball_confidence_threshold: float = 0.15
    nms_threshold: float = 0.45
    
    # Classes to detect
    classes: tuple = ("person", "sports ball")
    class_ids: tuple = (0, 32)  # COCO class IDs
    
    # Inference settings
    image_size: int = 640
    half_precision: bool = True  # Use FP16 for faster inference
    
    @property
    def model_name(self) -> str:
        """Get the model filename based on size."""
        size_map = {
            "nano": "yolo11n.pt",
            "small": "yolo11s.pt", 
            "medium": "yolo11m.pt",
            "large": "yolo11l.pt",
            "xlarge": "yolo11x.pt",
        }
        return size_map[self.model_size]
    
    @property
    def weights_path(self) -> Path:
        """Get the path to model weights."""
        if self.custom_weights:
            return self.custom_weights
        return Path(self.model_name)
    
    def get_model_params(self) -> dict:
        """Get parameters for model initialization."""
        return {
            "model": str(self.weights_path),
            "conf": self.confidence_threshold,
            "iou": self.nms_threshold,
            "classes": list(self.class_ids),
            "imgsz": self.image_size,
            "half": self.half_precision,
        }


# Model size descriptions for help text
MODEL_DESCRIPTIONS = {
    "nano": "Fastest, lowest accuracy - for real-time on low-end hardware",
    "small": "Fast with decent accuracy - good for real-time processing",
    "medium": "Balanced speed and accuracy - recommended for most use cases",
    "large": "High accuracy, slower - for quality-focused applications",
    "xlarge": "Highest accuracy, slowest - for maximum detection quality",
}


def get_default_config() -> YOLO11Config:
    """Get default YOLO11 configuration for high accuracy."""
    return YOLO11Config(
        model_size="xlarge",
        confidence_threshold=0.25,
        ball_confidence_threshold=0.15,
    )
