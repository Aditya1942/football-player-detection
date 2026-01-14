# Soccana Model Configuration
"""
Configuration for Soccana model from HuggingFace.
Model: Adit-jain/soccana
Specialized for football/soccer player and ball detection.
"""

from dataclasses import dataclass
from typing import Optional
from pathlib import Path


@dataclass
class SoccanaConfig:
    """Soccana model configuration."""
    
    # HuggingFace model settings
    model_id: str = "Adit-jain/soccana"
    revision: str = "main"
    
    # Local cache settings
    cache_dir: Optional[Path] = None
    local_weights: Optional[Path] = None
    
    # Detection settings
    confidence_threshold: float = 0.25
    ball_confidence_threshold: float = 0.15
    nms_threshold: float = 0.45
    
    # Classes (Soccana specific - Player, Ball, Referee)
    classes: tuple = ("player", "ball", "referee")
    class_ids: tuple = (0, 1, 2)
    
    # Model file in HuggingFace repo
    model_filename: str = "Model/weights/best.pt"
    
    # Inference settings
    image_size: int = 640
    device: str = "auto"  # auto, cuda, mps, cpu
    
    @property
    def weights_path(self) -> Optional[Path]:
        """Get path to local weights if available."""
        return self.local_weights
    
    def get_model_params(self) -> dict:
        """Get parameters for model initialization."""
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "cache_dir": str(self.cache_dir) if self.cache_dir else None,
            "conf": self.confidence_threshold,
            "iou": self.nms_threshold,
        }
    
    def get_device(self) -> str:
        """Determine the best device for inference."""
        if self.device != "auto":
            return self.device
        
        import torch
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"


def get_default_config() -> SoccanaConfig:
    """Get default Soccana configuration."""
    return SoccanaConfig(
        confidence_threshold=0.25,
        ball_confidence_threshold=0.15,
    )


def download_model(config: Optional[SoccanaConfig] = None) -> Path:
    """
    Download the Soccana model from HuggingFace.
    
    Args:
        config: Optional configuration, uses default if not provided
        
    Returns:
        Path to the downloaded model
    """
    from huggingface_hub import hf_hub_download
    
    if config is None:
        config = get_default_config()
    
    model_path = hf_hub_download(
        repo_id=config.model_id,
        filename=config.model_filename,
        revision=config.revision,
        cache_dir=str(config.cache_dir) if config.cache_dir else None,
    )
    
    return Path(model_path)
