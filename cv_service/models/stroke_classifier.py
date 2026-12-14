import importlib
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from shared.cv_contract.schemas import StrokeEvent, VideoMeta
from shared.cv_contract.sports import get_sport_profile

from ..config import CVServiceConfig
from .court_detector import SPORT_TYPE
from .hit_detector import ShotClip, closest_wrist
from .pose_estimator import KEYPOINT_THRESHOLD, PoseFrame

PLAYER_SLOT = {"far": 0, "near": 1}
STROKE_TYPES = frozenset(get_sport_profile(SPORT_TYPE).shot_types)


class StrokeClassifier:
    def __init__(self, config: CVServiceConfig, device: str) -> None:
        self.config = config
        self.device = device
        self.module: ModuleType | None = None
        self.predictor = None

    def load(self):
        if self.predictor is None:
            repo = self.config.bst_plus_repo_dir.expanduser().resolve()
            if not (repo / "bst_plus_inference" / "__init__.py").is_file():
                raise FileNotFoundError(f"Cannot find bst_plus_inference in {repo}")
            if str(repo) not in sys.path:
                sys.path.insert(0, str(repo))
            module = importlib.import_module("bst_plus_inference")
            if not Path(module.__file__).resolve().is_relative_to(repo):
                raise RuntimeError("bst_plus_inference was imported from a different BST+ repository")
            options = {"device": self.device}
            if self.config.bst_plus_weight_path is not None:
                options["weight_path"] = self.config.bst_plus_checkpoint
            self.predictor = module.BSTPlusPredictor(module.BSTPlusConfig(**options))
            self.module = module
        return self.predictor

    def _clip_input(self, clip: ShotClip, poses: dict[int, list[PoseFrame]],
                    shuttle_px: np.ndarray, video: VideoMeta):
        start = clip.hit.frame_idx
        count = clip.last_frame - start + 1
        joints = np.zeros((count, 2, 17, 2), dtype=np.float32)
        boxes = np.zeros((count, 2, 4), dtype=np.float32)
        positions = np.full((count, 2, 2), np.nan, dtype=np.float32)
        for offset in range(count):
            for pose in poses.get(start + offset, []):
                slot = PLAYER_SLOT[pose["player_id"]]
                keypoints = np.asarray(pose["keypoints"], dtype=np.float32)
                joints[offset, slot] = np.where(keypoints[:, 2:] >= KEYPOINT_THRESHOLD, keypoints[:, :2], 0)
                boxes[offset, slot] = pose["bbox_px"]
                positions[offset, slot] = pose["court_xy_norm"]

        bst_positions = self.module.convert_cv_agent_court_xy_to_bst(positions)
        # BST+ uses zeros for missing features, including after the y-axis flip.
        bst_positions = np.nan_to_num(bst_positions)
        return self.module.ClipInput(
            joints_px=joints,
            bboxes_px=boxes,
            pos_court_norm=bst_positions,
            shuttle_px=shuttle_px[start:clip.last_frame + 1],
            video_width=video.width,
            video_height=video.height,
        )

    def classify(self, rallies: list[list[ShotClip]], poses: dict[int, list[PoseFrame]],
                 shuttle_px: np.ndarray, video: VideoMeta) -> list[dict]:
        if not rallies:
            return []
        predictor = self.load()
        events = []
        for rally in rallies:
            inputs = [self._clip_input(clip, poses, shuttle_px, video) for clip in rally]
            for clip, prediction in zip(rally, predictor.predict_rally(inputs), strict=True):
                hit = clip.hit
                side = prediction.predicted_side or hit.player_id
                if side not in PLAYER_SLOT or prediction.stroke_type not in STROKE_TYPES:
                    raise ValueError("BST+ produced a side or stroke label outside the CV contract")
                hand = hit.hand_side
                if side != hit.player_id:
                    predicted_poses = [pose for pose in poses.get(hit.frame_idx, []) if pose["player_id"] == side]
                    _, _, hand = closest_wrist(shuttle_px[hit.frame_idx], predicted_poses)
                events.append(StrokeEvent(
                    event_id=f"stroke-{len(events) + 1:04d}",
                    frame_idx=hit.frame_idx,
                    timestamp_sec=hit.frame_idx / video.fps,
                    player_id=side,
                    stroke_type=prediction.stroke_type,
                    hand_side=hand,
                    confidence=prediction.confidence,
                ).model_dump())
        return events
