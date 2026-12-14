import os
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, Field, PositiveInt

SERVICE_DIR = Path(__file__).resolve().parent
FALLBACK_WEIGHTS_DIR = Path(r"D:\AIProject\gemini_codex\cv_agent\cv_service\weights")
DEFAULT_WEIGHTS_DIR = (
    SERVICE_DIR / "weights"
    if (SERVICE_DIR / "weights").exists()
    else FALLBACK_WEIGHTS_DIR
)
BST_DEFAULT_CHECKPOINT = (
    Path("1shuttleset35权中BST划分")
    / "BST++PRE结构先验"
    / "bstplus1_JnB_bone_between_2_hits_with_max_limits_seq_100.pt"
)


class CVServiceConfig(BaseModel):
    port: int = Field(default=8100, ge=1, le=65535)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    weights_dir: Path = DEFAULT_WEIGHTS_DIR
    tracknet_weight_path: Path | None = None
    court_weight_path: Path | None = None
    rtmpose_mode: Literal["lightweight", "balanced", "performance"] = "balanced"
    tracknet_batch_size: PositiveInt = 8
    bst_plus_repo_dir: Path = Path(r"D:\CodeFile\BST+\BST-Badminton-Stroke-type-Transformer-main")
    bst_plus_weight_path: Path | None = None

    @classmethod
    def from_env(cls) -> "CVServiceConfig":
        variables = {
            "port": "CV_SERVICE_PORT",
            "device": "CV_DEVICE",
            "weights_dir": "CV_WEIGHTS_DIR",
            "tracknet_weight_path": "TRACKNET_WEIGHT_PATH",
            "court_weight_path": "COURT_WEIGHT_PATH",
            "rtmpose_mode": "RTMPOSE_MODE",
            "tracknet_batch_size": "TRACKNET_BATCH_SIZE",
            "bst_plus_repo_dir": "BST_PLUS_REPO_DIR",
            "bst_plus_weight_path": "BST_PLUS_WEIGHT_PATH",
        }
        return cls(**{
            field: value for field, name in variables.items() if (value := os.getenv(name))
        })

    @property
    def resolved_device(self) -> str:
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    @property
    def tracknet_checkpoint(self) -> Path:
        return (self.tracknet_weight_path or self.weights_dir / "TrackNet_best.pt").expanduser()

    @property
    def court_checkpoint(self) -> Path:
        return (self.court_weight_path or self.weights_dir / "court_kpRCNN.pth").expanduser()

    @property
    def bst_plus_checkpoint(self) -> Path:
        return (self.bst_plus_weight_path or self.bst_plus_repo_dir / BST_DEFAULT_CHECKPOINT).expanduser()
