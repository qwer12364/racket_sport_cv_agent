from pathlib import Path
from typing import Callable, TypedDict
from urllib.parse import urlsplit

import numpy as np

from .court_detector import CourtProjector

KEYPOINT_THRESHOLD = 0.3
HALF_CENTERS = {"near": (0.5, 0.25), "far": (0.5, 0.75)}
PoseEstimatorFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


class PoseFrame(TypedDict):
    frame_idx: int
    timestamp_sec: float
    player_id: str
    keypoints: list[list[float]]
    foot_px: list[float]
    bbox_px: list[float]
    court_xy_norm: list[float]


class PoseEstimator:
    def __init__(self, mode: str, device: str, estimator: PoseEstimatorFn | None = None) -> None:
        self.mode = mode
        self.device = device
        self.estimator = estimator

    def weights_ready(self) -> bool:
        from rtmlib import Body
        from rtmlib.tools.file import _get_rtmhub_dir

        cache = Path(_get_rtmhub_dir()) / "checkpoints"
        for model_type in ("det", "pose"):
            filename = Path(urlsplit(Body.MODE[self.mode][model_type]).path).name
            candidates = (cache / filename, cache / f"{filename.split('.')[0]}.onnx")
            if not any(path.is_file() and path.stat().st_size > 0 for path in candidates):
                return False
        return True

    def load(self) -> PoseEstimatorFn:
        if self.estimator is None:
            from rtmlib import Body

            body = Body(mode=self.mode, to_openpose=False, backend="onnxruntime", device=self.device)
            if self.device == "cuda" and any(
                "CUDAExecutionProvider" not in model.session.get_providers()
                for model in (body.det_model, body.pose_model)
            ):
                raise RuntimeError("RTMPose could not initialize ONNX Runtime's CUDA provider")

            def estimate(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                boxes = body.det_model(frame_bgr)
                if len(boxes) == 0:
                    # RTMPose treats an empty bbox list as a full-image crop.
                    return np.empty((0, 17, 2)), np.empty((0, 17))
                return body.pose_model(frame_bgr, bboxes=boxes)

            self.estimator = estimate
        return self.estimator

    def estimate(self, frame_bgr: np.ndarray, project: CourtProjector,
                 frame_idx: int, fps: float) -> list[PoseFrame]:
        coordinates, scores = self.load()(frame_bgr)
        coordinates = np.asarray(coordinates)
        scores = np.asarray(scores)
        if coordinates.shape != (len(scores), 17, 2) or scores.shape != (len(scores), 17):
            raise ValueError("RTMPose must return one set of 17 COCO keypoints per person")

        players: dict[str, tuple[float, PoseFrame]] = {}
        for xy, confidence in zip(coordinates, scores):
            finite = np.isfinite(xy).all(axis=1) & np.isfinite(confidence)
            valid = finite & (confidence >= KEYPOINT_THRESHOLD)
            if not valid.any():
                continue
            points = xy[valid]
            lower, upper = points.min(axis=0), points.max(axis=0)
            if valid[15] and valid[16]:
                foot = xy[[15, 16]].mean(axis=0).tolist()
            else:
                foot = [float((lower[0] + upper[0]) / 2), float(upper[1])]
            court_xy = project(foot)
            if court_xy is None or not all(-0.18 <= value <= 1.18 for value in court_xy):
                continue
            side = "near" if court_xy[1] < 0.5 else "far"
            distance = float(np.linalg.norm(np.asarray(court_xy) - HALF_CENTERS[side]))
            if side in players and players[side][0] <= distance:
                continue

            keypoints = np.column_stack((xy, np.clip(confidence, 0, 1)))
            keypoints[~finite] = 0.0
            players[side] = (distance, {
                "frame_idx": frame_idx,
                "timestamp_sec": frame_idx / fps,
                "player_id": side,
                "keypoints": keypoints.tolist(),
                "foot_px": foot,
                "bbox_px": [*lower.tolist(), *upper.tolist()],
                "court_xy_norm": court_xy,
            })
        return [players[side][1] for side in HALF_CENTERS if side in players]
