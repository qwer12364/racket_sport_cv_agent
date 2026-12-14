from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import KeypointRCNN
from torchvision.ops import nms

from shared.cv_contract.schemas import CourtData

WIDTH_M = 5.18
LENGTH_M = 13.40
SPORT_TYPE = "badminton_singles"
COURT_POINTS_M = {
    "far_left": (0.0, LENGTH_M),
    "far_right": (WIDTH_M, LENGTH_M),
    "net_left": (0.0, LENGTH_M / 2),
    "net_right": (WIDTH_M, LENGTH_M / 2),
    "near_left": (0.0, 0.0),
    "near_right": (WIDTH_M, 0.0),
}
OUTER_CORNERS = ("near_left", "near_right", "far_right", "far_left")


class CourtNotFoundError(ValueError):
    """The video did not yield a usable global court homography."""


def calibrate_court(points: Mapping[str, Sequence[float]]) -> CourtData:
    """Solve the homography from pixel coordinates to the singles court in meters."""
    if any(name not in points for name in OUTER_CORNERS):
        raise CourtNotFoundError("Court calibration requires all four baseline corners")

    names = [name for name in COURT_POINTS_M if name in points]
    source = np.asarray([points[name] for name in names], dtype=np.float64)
    if source.shape != (len(names), 2) or not np.isfinite(source).all():
        raise CourtNotFoundError("Court keypoints must contain finite pixel coordinates")

    corners = np.asarray([points[name] for name in OUTER_CORNERS], dtype=np.float32)
    if not cv2.isContourConvex(corners) or cv2.contourArea(corners) <= 1:
        raise CourtNotFoundError("Court corners must describe a convex quadrilateral")

    destination = np.asarray([COURT_POINTS_M[name] for name in names], dtype=np.float64)
    matrix, _ = cv2.findHomography(source, destination)
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise CourtNotFoundError("Court calibration did not produce a usable homography")
    return CourtData(
        court_standard=SPORT_TYPE,
        width_m=WIDTH_M,
        length_m=LENGTH_M,
        homography_matrix=matrix.tolist(),
        keypoints_px=dict(zip(names, source.tolist())),
    )


class CourtProjector:
    def __init__(self, court: CourtData) -> None:
        matrix = np.asarray(court.homography_matrix, dtype=np.float64)
        self.normalized_matrix = matrix / np.asarray([[court.width_m], [court.length_m], [1.0]])

    def __call__(self, pixel_xy: Sequence[float]) -> list[float] | None:
        x, y, scale = self.normalized_matrix @ [*pixel_xy, 1.0]
        if not np.isfinite([x, y, scale]).all() or abs(scale) < 1e-12:
            return None
        return [float(x / scale), float(y / scale)]


class CourtDetector:
    def __init__(self, weight_path: Path, device: str) -> None:
        self.weight_path = weight_path
        self.device = device
        self.model: KeypointRCNN | None = None

    def load(self) -> KeypointRCNN:
        if self.model is None:
            model = torch.load(self.weight_path, map_location=self.device, weights_only=False)
            if not isinstance(model, KeypointRCNN):
                raise ValueError("Expected a KeypointRCNN court checkpoint")
            self.model = model.eval()
        return self.model

    @torch.inference_mode()
    def detect(self, frame_bgr: np.ndarray) -> CourtData:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(device=self.device, dtype=torch.float32).div_(255)
        prediction = self.load()(tensor)[0]
        scores = prediction["scores"]
        candidates = torch.where(scores > 0.7)[0]
        if candidates.numel() == 0:
            raise CourtNotFoundError("No court detection exceeded the confidence threshold")
        selected = nms(prediction["boxes"][candidates], scores[candidates], 0.3)[0]
        points = prediction["keypoints"][candidates[selected], :, :2].cpu().numpy().copy()
        if points.shape != (6, 2):
            raise CourtNotFoundError("Expected six court keypoints from KeypointRCNN")

        paired_y = points[:, 1].reshape(3, 2).mean(axis=1)
        points[:, 1] = np.repeat(paired_y, 2)
        return calibrate_court(dict(zip(COURT_POINTS_M, points.tolist())))
