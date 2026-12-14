import base64
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import islice
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from shared.cv_contract.schemas import (
    CVAnalyzeRequest, CVFourModalPayload, CourtData, ManualCourtCorners, VideoMeta,
)
from shared.cv_contract.sports import get_sport_profile

from .config import CVServiceConfig
from .models.court_detector import CourtDetector, CourtNotFoundError, CourtProjector, calibrate_court
from .models.ground_projection import project_ground_trajectory
from .models.hit_detector import detect_bounces_and_hits, split_rallies
from .models.pose_estimator import PoseEstimator, PoseFrame
from .models.stroke_classifier import StrokeClassifier
from .models.tracknet import TrackNetTracker, median_background
from .models.trajectory_repair import repair_trajectory

ProgressCallback = Callable[[int], None]


class InvalidVideoError(ValueError):
    """OpenCV could not decode the video or its required metadata."""


class AnalysisOptions(BaseModel):
    manual_court_corners: ManualCourtCorners | None = None
    court_fallback_frames: int = Field(default=0, ge=0, strict=True)


@contextmanager
def open_video(path: Path) -> Iterator[cv2.VideoCapture]:
    if not path.is_file():
        raise InvalidVideoError("Video path does not point to an existing file")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise InvalidVideoError("OpenCV could not open the video")
        yield capture
    finally:
        capture.release()


def _read_first_frame(path: Path) -> np.ndarray:
    with open_video(path) as capture:
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            raise InvalidVideoError("OpenCV could not decode the first video frame")
        return frame


def validate_video(path: Path) -> None:
    _read_first_frame(path)


def extract_first_frame(path: Path) -> dict[str, int | str]:
    frame = _read_first_frame(path)
    height, width = frame.shape[:2]
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise InvalidVideoError("OpenCV could not encode the first video frame")
    return {
        "width": int(width),
        "height": int(height),
        "mime_type": "image/jpeg",
        "image_base64": base64.b64encode(encoded.tobytes()).decode("ascii"),
    }


def video_frames(capture: cv2.VideoCapture) -> Iterator[np.ndarray]:
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


def background_samples(path: Path, total_frames: int) -> Iterator[np.ndarray]:
    indexes = np.linspace(0, total_frames - 1, num=min(100, total_frames), dtype=int)
    with open_video(path) as capture:
        previous = -1
        for index in indexes:
            for _ in range(index - previous):
                if not capture.grab():
                    raise InvalidVideoError("Video ended while sampling the TrackNet background")
            ok, frame = capture.retrieve()
            if not ok:
                raise InvalidVideoError("OpenCV could not decode a TrackNet background sample")
            yield frame
            previous = index


def _weight_exists(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


class RealCVPipeline:
    def __init__(self, config: CVServiceConfig) -> None:
        self.config = config
        self.device = config.resolved_device
        self.court = CourtDetector(config.court_checkpoint, self.device)
        self.pose = PoseEstimator(config.rtmpose_mode, self.device)
        self.tracknet = TrackNetTracker(config.tracknet_checkpoint, self.device, config.tracknet_batch_size)
        self.stroke = StrokeClassifier(config, self.device)

    def model_status(self) -> dict[str, dict[str, bool]]:
        bst_package = self.config.bst_plus_repo_dir.expanduser() / "bst_plus_inference" / "__init__.py"
        return {
            "court_kpRCNN": {
                "weights_ready": _weight_exists(self.court.weight_path),
                "loaded": self.court.model is not None,
            },
            "rtmpose": {
                "weights_ready": self.pose.weights_ready(),
                "loaded": self.pose.estimator is not None,
            },
            "tracknet_v3": {
                "weights_ready": _weight_exists(self.tracknet.weight_path),
                "loaded": self.tracknet.model is not None,
            },
            "bst_plus": {
                "weights_ready": bst_package.is_file() and _weight_exists(self.config.bst_plus_checkpoint),
                "loaded": self.stroke.predictor is not None,
            },
        }

    def _detect_court(self, path: Path, options: AnalysisOptions) -> CourtData:
        if options.manual_court_corners is not None:
            return calibrate_court(options.manual_court_corners.model_dump(exclude_none=True))

        with open_video(path) as capture:
            for frame in islice(video_frames(capture), options.court_fallback_frames + 1):
                try:
                    return self.court.detect(frame)
                except CourtNotFoundError:
                    continue
        raise CourtNotFoundError("No usable court found. Supply options.manual_court_corners or court_fallback_frames.")

    def _estimate_poses(self, path: Path, project: CourtProjector) -> tuple[VideoMeta, dict[int, list[PoseFrame]]]:
        poses: dict[int, list[PoseFrame]] = {}
        count, height, width = 0, 0, 0
        with open_video(path) as capture:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not isfinite(fps) or fps <= 0:
                raise InvalidVideoError("Video frame rate is unavailable or invalid")
            for frame_idx, frame in enumerate(video_frames(capture)):
                if frame_idx == 0:
                    height, width = frame.shape[:2]
                if frame.shape[:2] != (height, width):
                    raise InvalidVideoError("Video resolution changes between frames")
                detected = self.pose.estimate(frame, project, frame_idx, fps)
                if detected:
                    poses[frame_idx] = detected
                count += 1
        if count == 0:
            raise InvalidVideoError("Video does not contain decodable frames")
        return VideoMeta(fps=fps, total_frames=count, width=width, height=height), poses

    def analyze(self, request: CVAnalyzeRequest, on_progress: ProgressCallback) -> dict:
        try:
            options = AnalysisOptions.model_validate(request.options)
        except ValidationError as error:
            raise InvalidVideoError(f"Invalid CV analysis options: {error}") from error

        physics = get_sport_profile(request.sport_type, include_disabled=True).physics
        path = Path(request.video_path)
        court = self._detect_court(path, options)
        project = CourtProjector(court)
        on_progress(15)

        video, poses = self._estimate_poses(path, project)
        on_progress(50)

        background = median_background(background_samples(path, video.total_frames))
        with open_video(path) as capture:
            trajectory = self.tracknet.track(video_frames(capture), background, video, project)
        if len(trajectory) != video.total_frames:
            raise InvalidVideoError("Video frame count changed during inference")
        on_progress(80)

        shuttle_px, observed, occluded_hits = repair_trajectory(trajectory, video)
        for index, row in enumerate(trajectory):
            if not observed[index]:
                pixel = shuttle_px[index].tolist() if np.isfinite(shuttle_px[index]).all() else None
                row.update(
                    visible=False, pixel_xy=pixel, court_xy_norm=project(pixel) if pixel is not None else None,
                    confidence=0.0,
                )
        hits, bounces = detect_bounces_and_hits(
            trajectory, poses, video, shuttle_px, observed,
            occluded_hits=occluded_hits, allows_bounce=physics.allows_bounce,
        )
        rallies = split_rallies(hits, observed, video)
        trajectory = project_ground_trajectory(
            trajectory, poses, rallies, bounces=bounces,
            drag_alpha=physics.horizontal_drag_alpha, allows_bounce=physics.allows_bounce,
        )
        events = self.stroke.classify(rallies, poses, shuttle_px, video)
        on_progress(95)

        payload = CVFourModalPayload.model_validate({
            "status": "completed",
            "sport_type": request.sport_type,
            "video_meta": video,
            "court": court,
            "player_poses": [pose for frame_poses in poses.values() for pose in frame_poses],
            "ball_trajectory": trajectory,
            "stroke_events": events,
        })
        on_progress(100)
        return payload.model_dump(mode="json")
