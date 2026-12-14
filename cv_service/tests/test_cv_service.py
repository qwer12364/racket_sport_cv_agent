import asyncio
import base64
from pathlib import Path
from threading import Event

import cv2
import httpx
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from torchvision.models.detection import KeypointRCNN

from backend.review_agent.cv_providers.base import CVProviderError
from backend.review_agent.cv_providers.http_adapter import HTTPExternalCVAdapter
from shared.cv_contract.schemas import CVAnalyzeRequest, CVFourModalPayload, VideoMeta
from cv_service.app import create_app
from cv_service.config import CVServiceConfig
from cv_service.models.court_detector import (
    COURT_POINTS_M, CourtDetector, CourtNotFoundError, CourtProjector, calibrate_court,
)
from cv_service.models.ground_projection import project_ground_trajectory
from cv_service.models.hit_detector import (
    Bounce, Hit, ShotClip, detect_bounces_and_hits, detect_hits, interpolate_shuttle, split_rallies,
)
from cv_service.models.pose_estimator import PoseEstimator, PoseFrame
from cv_service.models.stroke_classifier import STROKE_TYPES, StrokeClassifier
from cv_service.models.tracknet import TrackNetTracker, _extract_candidates
from cv_service.models.trajectory_repair import repair_trajectory
from cv_service.pipeline import RealCVPipeline

CORNERS = {
    "near_left": [50, 300], "near_right": [350, 300],
    "far_left": [100, 100], "far_right": [300, 100],
}
SIX_POINTS = CORNERS | {"net_left": [80, 180], "net_right": [320, 180]}


@pytest.fixture(scope="module")
def cpu_config():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        yield CVServiceConfig.from_env().model_copy(update={"device": "cpu"})
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def video_path(tmp_path):
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (400, 360))
    assert writer.isOpened()
    try:
        for brightness in (20, 40, 60, 80):
            writer.write(np.full((360, 400, 3), brightness, dtype=np.uint8))
    finally:
        writer.release()
    return path


def test_first_frame_endpoint_returns_jpeg(cpu_config: CVServiceConfig, video_path: Path) -> None:
    with TestClient(create_app(cpu_config)) as client:
        response = client.post("/v1/first-frame", json={"video_path": str(video_path)})

    assert response.status_code == 200, response.text
    data = response.json()
    assert (data["width"], data["height"], data["mime_type"]) == (400, 360, "image/jpeg")
    jpeg = base64.b64decode(data["image_base64"], validate=True)
    assert jpeg.startswith(b"\xff\xd8")
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (360, 400, 3)
    assert image.mean() == pytest.approx(20, abs=5)


@pytest.mark.parametrize("exists", [False, True])
def test_first_frame_endpoint_rejects_missing_or_invalid_video(
    cpu_config: CVServiceConfig, tmp_path: Path, exists: bool,
) -> None:
    path = tmp_path / "invalid.avi"
    if exists:
        path.write_bytes(b"invalid video")
    with TestClient(create_app(cpu_config)) as client:
        response = client.post("/v1/first-frame", json={"video_path": str(path)})

    assert response.status_code == 422
    assert response.json()["error_code"] == "invalid_video"


def _request(path, **options):
    return CVAnalyzeRequest(
        task_id="task-1", match_id="match-1", sport_type="badminton_singles",
        video_path=str(path), options=options,
    )


def _pose(side: str, frame_idx: int, x: float, y: float) -> PoseFrame:
    keypoints = [[x + index / 2, y + index, 0.95] for index in range(17)]
    keypoints[9] = [x - 20, y, 0.95]
    keypoints[10] = [x, y, 0.95]
    return {
        "frame_idx": frame_idx, "timestamp_sec": frame_idx / 25, "player_id": side,
        "keypoints": keypoints, "foot_px": [x, y + 45], "bbox_px": [x - 20, y - 50, x + 20, y + 45],
        "court_xy_norm": [0.4, 0.8] if side == "far" else [0.6, 0.2],
    }


def _ball(index: int, x: float, y: float, *, visible: bool = True) -> dict:
    return {
        "frame_idx": index, "timestamp_sec": index / 25,
        "pixel_xy": [x, y] if visible else None, "visible": visible,
        "court_xy_norm": [x / 800, 1 - y / 600] if visible else None,
        "confidence": 0.95 if visible else 0.0,
    }


def test_real_tracknet_checkpoint_and_forward(cpu_config):
    tracker = TrackNetTracker(cpu_config.tracknet_checkpoint, "cpu")
    model = tracker.load()
    assert tracker.load() is model and not model.training
    with torch.inference_mode():
        heatmaps = model(torch.zeros(1, 27, 288, 512))
    assert heatmaps.shape == (1, 8, 288, 512)
    assert torch.isfinite(heatmaps).all()
    assert (heatmaps >= 0).all() and (heatmaps <= 1).all()


@pytest.mark.parametrize("frame_count", [3, 12])
def test_tracknet_background_order_window_edges_and_components(cpu_config, frame_count):
    class HeatmapStub(torch.nn.Module):
        def forward(self, batch):
            torch.testing.assert_close(batch[:, :3, 0, 0], torch.full((len(batch), 3), 0.25))
            expected = batch[:, 3::3, 0, 0] * 255
            heatmaps = torch.zeros((len(batch), 8, 288, 512))
            heatmaps[:, :, 150:152, 200:202] = 0.7 + expected[:, :, None, None] / 100
            heatmaps[:, :, 10, 10] = 0.99
            return heatmaps

    tracker = TrackNetTracker(cpu_config.tracknet_checkpoint, "cpu", batch_size=2)
    tracker.model = HeatmapStub()
    video = VideoMeta(fps=25, total_frames=frame_count, width=1024, height=576)
    frames = (np.full((video.height, video.width, 3), index, dtype=np.uint8) for index in range(frame_count))
    background = np.full((3, 288, 512), 0.25, dtype=np.float32)
    trajectory = tracker.track(frames, background, video, CourtProjector(calibrate_court(CORNERS)))
    assert [row["frame_idx"] for row in trajectory] == list(range(frame_count))
    for index, row in enumerate(trajectory):
        assert row["visible"] and row["pixel_xy"] == pytest.approx([401, 301])
        assert row["confidence"] == pytest.approx(0.7 + index / 100)


def test_tracknet_recovers_weak_peaks_only_near_motion(cpu_config):
    class HeatmapStub(torch.nn.Module):
        def forward(self, batch):
            frame_indexes = (batch[:, 3::3, 0, 0] * 255).round().int().tolist()
            heatmaps = torch.zeros((len(batch), 8, 288, 512))
            for row, indexes in zip(heatmaps, frame_indexes, strict=True):
                for heatmap, index in zip(row, indexes, strict=True):
                    x = 100 + 8 * index
                    if index in {1, 2, 5, 6}:
                        heatmap[150:152, x:x + 2] = 0.7
                        if index == 2:
                            heatmap[30:34, 400:404] = 0.9
                        continue
                    heatmap[30:34, 400:404] = 0.45
                    if index in {0, 3, 7, 9}:
                        heatmap[150:152, x:x + 2] = 0.35
            return heatmaps

    tracker = TrackNetTracker(cpu_config.tracknet_checkpoint, "cpu", batch_size=2)
    tracker.model = HeatmapStub()
    video = VideoMeta(fps=25, total_frames=10, width=1024, height=576)
    frames = (np.full((video.height, video.width, 3), i, dtype=np.uint8) for i in range(video.total_frames))
    background = np.zeros((3, 288, 512), dtype=np.float32)
    trajectory = tracker.track(frames, background, video, CourtProjector(calibrate_court(CORNERS)))
    for index, row in enumerate(trajectory):
        if index in {4, 8}:
            assert not row["visible"] and row["pixel_xy"] is None and row["confidence"] == 0
        else:
            assert row["visible"] and row["pixel_xy"] == pytest.approx([201 + 16 * index, 301])
            assert row["confidence"] == pytest.approx(0.35 if index in {0, 3, 7, 9} else 0.7)


def test_tracknet_hybrid_ensemble_rescues_partial_window_detections(cpu_config: CVServiceConfig) -> None:
    class HeatmapStub(torch.nn.Module):
        def forward(self, batch: torch.Tensor) -> torch.Tensor:
            indexes = batch[:, 3::3, 0, 0].mul(255).round().int()
            heatmaps = torch.zeros((len(batch), 8, 288, 512))
            heatmaps[:, 2:5, 150:152, 200:202] = (indexes[:, 2:5] == 7)[:, :, None, None] * 0.8
            return heatmaps

    tracker = TrackNetTracker(cpu_config.tracknet_checkpoint, "cpu", batch_size=3)
    tracker.model = HeatmapStub()
    video = VideoMeta(fps=25, total_frames=15, width=512, height=288)
    frames = (np.full((288, 512, 3), index, dtype=np.uint8) for index in range(video.total_frames))
    background = np.zeros((3, 288, 512), dtype=np.float32)
    trajectory = tracker.track(frames, background, video, CourtProjector(calibrate_court(CORNERS)))

    assert [row["frame_idx"] for row in trajectory if row["visible"]] == [7]
    assert trajectory[7]["confidence"] >= 0.5
    assert trajectory[7]["pixel_xy"] == pytest.approx([200.5, 150.5])


def test_tracknet_iterative_weak_peak_propagation(cpu_config: CVServiceConfig) -> None:
    class HeatmapStub(torch.nn.Module):
        def forward(self, batch: torch.Tensor) -> torch.Tensor:
            indexes = batch[:, 3::3, 0, 0].mul(255).round().int().tolist()
            heatmaps = torch.zeros((len(batch), 8, 288, 512))
            for row, frames in zip(heatmaps, indexes, strict=True):
                for heatmap, index in zip(row, frames, strict=True):
                    heatmap[30:32, 400:402] = 0.45
                    if index <= 6:
                        x = 100 + 8 * index
                        heatmap[150:152, x:x + 2] = 0.24 if index < 5 else 0.7
            return heatmaps

    tracker = TrackNetTracker(cpu_config.tracknet_checkpoint, "cpu", batch_size=2)
    tracker.model = HeatmapStub()
    video = VideoMeta(fps=25, total_frames=9, width=512, height=288)
    frames = (np.full((288, 512, 3), index, dtype=np.uint8) for index in range(video.total_frames))
    background = np.zeros((3, 288, 512), dtype=np.float32)
    trajectory = tracker.track(frames, background, video, CourtProjector(calibrate_court(CORNERS)))

    # The first pass cannot reach frames 0 and 1 from the two strong anchors at 5 and 6.
    assert [row["frame_idx"] for row in trajectory if row["visible"]] == list(range(7))
    for index, row in enumerate(trajectory[:5]):
        assert row["pixel_xy"] == pytest.approx([100.5 + 8 * index, 150.5])
        assert row["confidence"] == pytest.approx(0.24)


def test_tracknet_candidates_use_weighted_centroids_and_eight_connected_pixels():
    heatmap = np.zeros((4, 4), dtype=np.float32)
    heatmap[0, 1], heatmap[1, 2], heatmap[2, 3] = 0.3, 0.45, 0.20

    [(center, peak, area)] = _extract_candidates(heatmap)

    assert area == 2 and peak == pytest.approx(0.45)
    assert center == pytest.approx([1.6, 0.6])


def test_real_court_checkpoint_and_six_point_homography(cpu_config, monkeypatch):
    detector = CourtDetector(cpu_config.court_checkpoint, "cpu")
    model = detector.load()
    assert isinstance(model, KeypointRCNN) and not model.training
    assert model.roi_heads.keypoint_predictor.kps_score_lowres.out_channels == 6
    frame = np.zeros((360, 400, 3), dtype=np.uint8)
    with pytest.raises(CourtNotFoundError):
        detector.detect(frame)

    def predict(batch):
        assert batch.shape == (1, 3, 360, 400)
        points = torch.tensor([[*SIX_POINTS[name], 1] for name in COURT_POINTS_M], dtype=torch.float32)
        points[::2, 1] -= 2
        points[1::2, 1] += 2
        return [{
            "scores": torch.tensor([0.7, 0.85, 0.95]),
            "boxes": torch.tensor([[0, 0, 2, 2], [0, 0, 399, 359], [0, 0, 399, 359]], dtype=torch.float32),
            "keypoints": torch.stack((points - 5, points - 10, points)),
        }]

    monkeypatch.setattr(model, "forward", predict)
    court = detector.detect(frame)
    assert court.keypoints_px == SIX_POINTS
    project = CourtProjector(court)
    for name, (x, y) in COURT_POINTS_M.items():
        assert project(SIX_POINTS[name]) == pytest.approx([x / 5.18, y / 13.4], abs=1e-6)
    with pytest.raises(CourtNotFoundError):
        calibrate_court(dict.fromkeys(CORNERS, [100, 100]))


def test_pose_keeps_one_player_per_half_and_falls_back_to_bbox_bottom():
    feet = [[200, 238], [270, 238], [200, 136], [399, 350]]
    xy = np.asarray([[[x - 8 + index, y - 30 + index] for index in range(17)] for x, y in feet])
    scores = np.full((4, 17), 0.95)
    xy[:, 15:] = np.asarray([[[x - 4, y], [x + 4, y]] for x, y in feet])
    scores[2, 16] = 0.1
    pose = PoseEstimator("balanced", "cpu", estimator=lambda _: (xy, scores))
    project = CourtProjector(calibrate_court(SIX_POINTS))
    detected = pose.estimate(np.zeros((360, 400, 3), dtype=np.uint8), project, 3, 25)
    assert [row["player_id"] for row in detected] == ["near", "far"]
    assert detected[0]["foot_px"] == [200, 238]
    assert detected[1]["foot_px"] == [199, 136]
    assert all(len(row["keypoints"]) == 17 and row["timestamp_sec"] == 0.12 for row in detected)


def test_pipeline_manual_court_and_first_frame_fallback(cpu_config, video_path, monkeypatch):
    pipeline = RealCVPipeline(cpu_config)
    calls = []

    def detect(frame):
        calls.append(frame)
        if len(calls) == 1:
            raise CourtNotFoundError("First frame did not contain a court")
        return calibrate_court(SIX_POINTS)

    def track(frames, background, video, project):
        assert len(list(frames)) == video.total_frames == 4
        np.testing.assert_allclose(background[:, 0, 0], 50 / 255, atol=0.01)
        return [_ball(0, 200, 238), _ball(1, 380, 20), _ball(2, 204, 238), _ball(3, 0, 0, visible=False)]

    monkeypatch.setattr(pipeline.court, "detect", detect)
    monkeypatch.setattr(pipeline.pose, "estimate", lambda frame, project, index, fps: [_pose("near", index, 200, 193)])
    monkeypatch.setattr(pipeline.tracknet, "track", track)
    with pytest.raises(CourtNotFoundError, match="manual_court_corners"):
        pipeline.analyze(_request(video_path), lambda _: None)
    assert len(calls) == 1
    calls.clear()
    assert pipeline.analyze(_request(video_path, court_fallback_frames=1), lambda _: None)["court"]["keypoints_px"] == SIX_POINTS
    assert len(calls) == 2

    progress = []
    manual = pipeline.analyze(_request(video_path, manual_court_corners=CORNERS), progress.append)
    assert len(calls) == 2
    assert progress == [15, 50, 80, 95, 100]
    payload = CVFourModalPayload.model_validate(manual)
    assert payload.court.keypoints_px == CORNERS and payload.court.court_standard == "badminton_singles"
    assert CourtProjector(payload.court)(CORNERS["near_left"]) == pytest.approx([0, 0], abs=1e-6)
    assert CourtProjector(payload.court)(CORNERS["far_right"]) == pytest.approx([1, 1], abs=1e-6)
    assert len(payload.player_poses) == len(payload.ball_trajectory) == 4
    repaired, missing = payload.ball_trajectory[1::2]
    assert not repaired.visible and repaired.confidence == 0
    assert repaired.pixel_xy == pytest.approx([202, 238])
    assert repaired.court_xy_norm == pytest.approx(CourtProjector(payload.court)([202, 238]))
    assert not missing.visible and missing.pixel_xy is None and missing.court_xy_norm is None
    assert "bbox_px" not in manual["player_poses"][0]
    assert manual == payload.model_dump(mode="json")


@pytest.mark.parametrize("length,jump", [(1, (750, 40)), (2, (335, 230))])
def test_trajectory_rejects_isolated_jumps_and_reconstructs_them(length, jump):
    truth = np.column_stack((200 + 8 * np.arange(9), 260 - 4 * np.arange(9)))
    trajectory = [_ball(i, x, y) for i, (x, y) in enumerate(truth)]
    for index in range(3, 3 + length):
        trajectory[index] = _ball(index, *jump)

    points, observed, occluded_hits = repair_trajectory(trajectory)

    np.testing.assert_allclose(points, truth)
    assert np.flatnonzero(~observed).tolist() == list(range(3, 3 + length))
    assert not occluded_hits
    assert trajectory[3]["visible"] and trajectory[3]["pixel_xy"] == list(jump)


def test_trajectory_repairs_medium_parabolic_gap_and_leaves_long_dropout():
    video = VideoMeta(fps=25, total_frames=50, width=800, height=1400)
    steps = np.arange(video.total_frames)
    truth = np.column_stack((120 + 9 * steps, 100 + 2 * steps + 0.42 * steps**2))
    trajectory = [
        _ball(i, x, y, visible=not (5 <= i < 15 or 20 <= i < 45))
        for i, (x, y) in enumerate(truth)
    ]
    points, observed, occluded_hits = repair_trajectory(trajectory, video)

    np.testing.assert_allclose(points[5:15], truth[5:15])
    linear = np.linspace(truth[4], truth[15], 12)[1:-1]
    assert np.linalg.norm(points[5:15] - truth[5:15]) < np.linalg.norm(linear - truth[5:15])
    assert np.isnan(points[20:45]).all() and not observed[20:45].any()
    assert not observed[5:15].any() and not occluded_hits
    capped, _ = interpolate_shuttle(trajectory, video.model_copy(update={"fps": 10}))
    assert np.isnan(capped[5:15]).all()


@pytest.mark.parametrize("gap_start,gap_end", [(8, 14), (7, 15)])
def test_trajectory_reconstructs_occluded_hit_using_ray_intersection(gap_start, gap_end):
    video = VideoMeta(fps=25, total_frames=22, width=800, height=600)
    impact_frame = 11
    steps = np.arange(video.total_frames) - impact_frame
    truth = np.column_stack((350 + 12 * steps, 480 - 24 * np.abs(steps)))
    trajectory = [_ball(i, x, y, visible=not gap_start <= i < gap_end) for i, (x, y) in enumerate(truth)]
    poses = {impact_frame: [_pose("near", impact_frame, *truth[impact_frame])]}

    points, observed, occluded_hits = repair_trajectory(trajectory, video)

    np.testing.assert_allclose(points, truth)
    assert not observed[impact_frame] and occluded_hits == {impact_frame}
    assert detect_hits(trajectory, poses, video, points, observed, occluded_hits) == [Hit(impact_frame, "near", "right")]
    expected = [Hit(impact_frame, "near", "right")] if gap_end - gap_start <= 6 else []
    assert detect_hits(trajectory, poses, video, points, observed) == expected
    trajectory[impact_frame]["court_xy_norm"] = [0.4, 0.2]
    assert detect_hits(trajectory, {}, video, points, observed) == []
    assert detect_hits(trajectory, {}, video, points, observed, occluded_hits) == [Hit(impact_frame, "near", None)]


def test_hits_short_gaps_long_dropout_and_rally_windows():
    video = VideoMeta(fps=25, total_frames=311, width=800, height=600)
    indexes = [0, 12, 30, 66, 136, 285, 310]
    shuttle_y = np.interp(np.arange(video.total_frames), indexes, [305, 560, 60, 560, 60, 560, 360])
    trajectory = [
        _ball(i, 400, y, visible=not (20 <= i < 23 or 96 <= i < 121))
        for i, y in enumerate(shuttle_y.tolist())
    ]
    poses = {i: [_pose(side, i, 400, shuttle_y[i])] for i, side in ((12, "near"), (30, "far"), (66, "near"))}
    points, observed = interpolate_shuttle(trajectory)
    np.testing.assert_allclose(points[20:23, 1], shuttle_y[20:23])
    assert not observed[20:23].any() and np.isnan(points[96:121]).all()
    hits = detect_hits(trajectory, poses, video, points, observed)
    assert hits == [Hit(12, "near", "right"), Hit(30, "far", "right"), Hit(66, "near", "right"),
                    Hit(136, "far", None), Hit(285, "near", None)]
    rallies = split_rallies(hits, observed, video)
    assert [[(clip.hit.frame_idx, clip.last_frame) for clip in rally] for rally in rallies] == [
        [(12, 30), (30, 66), (66, 96)], [(136, 166)], [(285, 310)],
    ]
    long_clip = split_rallies([Hit(12, "near", None), Hit(136, "far", None)], np.ones(311, bool), video)
    assert long_clip[0][0].last_frame == 111


def test_ground_projection_fixes_parallax_and_bridges_mid_rally_missing_frames() -> None:
    video = VideoMeta(fps=25, total_frames=34, width=800, height=600)
    trajectory = [_ball(i, 780, 100, visible=4 <= i <= 24 and not 8 <= i < 20) for i in range(video.total_frames)]
    trajectory[26].update(pixel_xy=[-160, -180], court_xy_norm=[-0.2, 1.3])
    poses = {5: [_pose("near", 5, 200, 300)], 24: [_pose("far", 24, 700, 250)]}
    hits = [Hit(4, "near", "right"), Hit(24, "far", "right")]
    rallies = split_rallies(hits, np.asarray([row["visible"] for row in trajectory]), video)
    assert len(rallies) == 1

    projected = project_ground_trajectory(trajectory, poses, rallies)

    assert projected[4]["court_xy_norm"] == pytest.approx([0.64, 0.2])
    assert projected[24]["court_xy_norm"] == pytest.approx([0.36, 0.8])
    flight = np.asarray([row["court_xy_norm"] for row in projected[4:25]])
    steps = np.diff(flight, axis=0)
    assert (steps[:, 1] > 0).all() and (np.diff(np.linalg.norm(steps, axis=1)) < 0).all()
    assert all(row["court_xy_norm"] is not None for row in projected[8:20])
    assert all(row["court_xy_norm"] is None for row in trajectory[8:20])
    assert all(not row["visible"] and row["pixel_xy"] is None for row in projected[8:20])
    assert projected[25]["court_xy_norm"] is not None
    assert projected[26]["court_xy_norm"] == pytest.approx([-0.1, 1.1])
    assert projected[:4] == trajectory[:4] and projected[27:] == trajectory[27:]
    assert [row["visible"] for row in projected] == [row["visible"] for row in trajectory]
    assert [row["pixel_xy"] for row in projected] == [row["pixel_xy"] for row in trajectory]


def test_pickleball_bounce_vs_hit_discrimination_and_two_segment_projection() -> None:
    video = VideoMeta(fps=25, total_frames=39, width=800, height=600)
    frames = np.arange(video.total_frames)
    knots = [0, 6, 17, 28, 38]
    points = np.column_stack((
        np.interp(frames, knots, [250, 190, 322, 443, 333]),
        np.interp(frames, knots, [240, 140, 410, 190, 330]),
    ))
    trajectory = [_ball(i, *point) for i, point in enumerate(points.tolist())]
    poses = {6: [_pose("near", 6, 190, 140)], 28: [_pose("far", 28, 443, 190)]}
    observed = np.ones(video.total_frames, dtype=bool)

    hits, bounces = detect_bounces_and_hits(trajectory, poses, video, points, observed, allows_bounce=True)
    bounce_xy = tuple(trajectory[17]["court_xy_norm"])
    assert hits == [Hit(6, "near", "right"), Hit(28, "far", "right")]
    assert bounces == [Bounce(17, (322.0, 410.0), bounce_xy)]
    assert detect_hits(trajectory, poses, video, points, observed, allows_bounce=True) == hits
    badminton_hits, badminton_bounces = detect_bounces_and_hits(trajectory, poses, video, points, observed)
    assert [hit.frame_idx for hit in badminton_hits] == [6, 17, 28] and badminton_bounces == []

    projected = project_ground_trajectory(
        trajectory, poses, split_rallies(hits, observed, video), bounces=bounces, drag_alpha=0.35, allows_bounce=True,
    )
    assert projected[6]["court_xy_norm"] == pytest.approx([0.64, 0.2])
    assert projected[17]["court_xy_norm"] == list(bounce_xy)
    assert projected[28]["court_xy_norm"] == pytest.approx([0.36, 0.8])
    assert 0.2 < projected[16]["court_xy_norm"][1] < bounce_xy[1] < projected[18]["court_xy_norm"][1] < 0.8


def test_real_bst_plus_flips_court_xy_and_carries_rally_context(cpu_config, monkeypatch):
    monkeypatch.delenv("BST_PLUS_WEIGHT_PATH", raising=False)
    default_bst_config = cpu_config.model_copy(update={"bst_plus_weight_path": None})
    classifier = StrokeClassifier(default_bst_config, "cpu")
    predictor = classifier.load()
    assert classifier.load() is predictor and not predictor.model.training
    assert predictor.config.weight_path.resolve() == default_bst_config.bst_plus_checkpoint.resolve()
    predict_rally = predictor.predict_rally
    used_previous = []

    def inspect_rally(clips):
        assert clips[0].joints_px.shape[1:] == (2, 17, 2)
        assert clips[0].bboxes_px.shape[1:] == (2, 4)
        np.testing.assert_allclose(clips[0].pos_court_norm[0], [[0.4, 0.2], [0.6, 0.8]])
        np.testing.assert_array_equal(clips[0].pos_court_norm[1], np.zeros((2, 2)))
        np.testing.assert_allclose(clips[0].shuttle_px[0], [350, 300])
        predictions = predict_rally(clips)
        used_previous.append([prediction.used_prev_shot for prediction in predictions])
        return predictions

    monkeypatch.setattr(predictor, "predict_rally", inspect_rally)
    video = VideoMeta(fps=25, total_frames=90, width=800, height=600)
    poses = {i: [_pose("near", i, 300, 500), _pose("far", i, 400, 120)] for i in (0, 20, 60)}
    shuttle = np.tile([350, 300], (90, 1)).astype(float)
    rallies = [[ShotClip(Hit(0, "near", "right"), 20), ShotClip(Hit(20, "far", "left"), 50)],
               [ShotClip(Hit(60, "near", "right"), 89)]]
    events = classifier.classify(rallies, poses, shuttle, video)
    assert used_previous == [[False, True], [False]]
    assert [row["frame_idx"] for row in events] == [0, 20, 60]
    assert len({row["event_id"] for row in events}) == 3
    assert all(row["stroke_type"] in STROKE_TYPES for row in events)
    assert all(row["player_id"] in {"near", "far"} and 0 <= row["confidence"] <= 1 for row in events)


def test_http_job_protocol_and_backend_adapter(cpu_config, video_path):
    expected = CVFourModalPayload(
        status="completed", sport_type="badminton_singles",
        video_meta=VideoMeta(fps=25, total_frames=4, width=400, height=360),
        court=calibrate_court(SIX_POINTS), player_poses=[_pose("near", 0, 200, 190)],
        ball_trajectory=[_ball(i, 200, 200, visible=i != 2) for i in range(4)],
        stroke_events=[{
            "event_id": "stroke-1", "frame_idx": 0, "timestamp_sec": 0, "player_id": "near",
            "stroke_type": "serve", "hand_side": "right", "confidence": 0.99,
        }],
    )
    release = Event()
    calls = []

    class StubPipeline:
        device = "cpu"

        def model_status(self):
            return {name: {"weights_ready": True, "loaded": False} for name in (
                "court_kpRCNN", "rtmpose", "tracknet_v3", "bst_plus",
            )}

        def analyze(self, request, on_progress):
            calls.append(request.task_id)
            on_progress(15)
            if request.options.get("no_court"):
                raise CourtNotFoundError("No usable court found")
            assert release.wait(timeout=5)
            on_progress(95)
            return expected.model_dump(mode="json")

    async def exercise_http():
        app = create_app(cpu_config, pipeline=StubPipeline())
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://cv-test",
        ) as client:
            health = (await client.get("/health")).json()
            assert health["status"] == "ok" and health["service"] == "cv-inference-service"
            assert health["device"] == "cpu" and isinstance(health["cuda_available"], bool)
            assert health["models"] == StubPipeline().model_status()
            assert (await client.get("/v1/jobs/unknown")).status_code == 404
            request = _request(video_path)
            body = request.model_dump(mode="json")
            missing = await client.post("/v1/analyze", json=body | {"video_path": str(video_path.with_name("missing.avi"))})
            assert missing.status_code == 422 and missing.json()["error_code"] == "invalid_video"
            corrupt = video_path.with_name("corrupt.avi")
            corrupt.write_bytes(b"invalid video")
            unreadable = await client.post("/v1/analyze", json=body | {"video_path": str(corrupt)})
            assert unreadable.status_code == 422 and unreadable.json()["error_code"] == "invalid_video"
            unsupported = await client.post("/v1/analyze", json=body | {"sport_type": "pickleball_singles"})
            assert unsupported.status_code == 422 and unsupported.json()["error_code"] == "unsupported_sport"

            accepted = await client.post("/v1/analyze", json=body)
            assert accepted.status_code == 202 and set(accepted.json()) == {"job_id"}
            job_url = f"/v1/jobs/{accepted.json()['job_id']}"
            try:
                async with asyncio.timeout(3):
                    while (await client.get(job_url)).json() != {"status": "running", "progress": 15}:
                        await asyncio.sleep(0.01)
                queued = await client.post("/v1/analyze", json=body | {"task_id": "second"})
                assert queued.status_code == 202
                queued_url = f"/v1/jobs/{queued.json()['job_id']}"
                assert (await client.get(queued_url)).json() == {"status": "running", "progress": 0}
                assert calls == ["task-1"]
            finally:
                release.set()

            async with asyncio.timeout(3):
                for url in (job_url, queued_url):
                    while (job := (await client.get(url)).json())["status"] == "running":
                        await asyncio.sleep(0.01)
                    assert job == {"status": "completed", "result": expected.model_dump(mode="json")}

            adapter = HTTPExternalCVAdapter(str(client.base_url), client=client, poll_interval_seconds=0.01)
            assert await adapter.analyze(request) == expected
            with pytest.raises(CVProviderError) as error:
                await adapter.analyze(_request(video_path, no_court=True))
            assert error.value.error_code == "invalid_video" and not error.value.retryable

    asyncio.run(exercise_http())
