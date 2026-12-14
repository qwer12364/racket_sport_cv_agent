from bisect import bisect_left, insort
from collections import deque
from collections.abc import Iterable, Iterator
from itertools import batched
from math import hypot
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shared.cv_contract.schemas import BallTrajectoryFrame, VideoMeta

from .court_detector import CourtProjector

INPUT_WIDTH = 512
INPUT_HEIGHT = 288
SEQ_LEN = 8
HIGH_THRESHOLD = 0.5
LOW_THRESHOLD = 0.20

_WINDOW_WEIGHTS = np.asarray([0.65, 0.85, 1.0, 1.0, 1.0, 1.0, 0.85, 0.65], dtype=np.float32)

_Candidate = tuple[np.ndarray, float, int]


class Conv2DBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class Double2DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_2(self.conv_1(x))


class Triple2DConv(Double2DConv):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__(in_dim, out_dim)
        self.conv_3 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_3(super().forward(x))


class TrackNet(nn.Module):
    """TrackNetV3 with the layer names and channel order of the upstream checkpoint."""

    def __init__(self, in_dim: int = 27, out_dim: int = SEQ_LEN) -> None:
        super().__init__()
        self.down_block_1 = Double2DConv(in_dim, 64)
        self.down_block_2 = Double2DConv(64, 128)
        self.down_block_3 = Triple2DConv(128, 256)
        self.bottleneck = Triple2DConv(256, 512)
        self.up_block_1 = Triple2DConv(768, 256)
        self.up_block_2 = Double2DConv(384, 128)
        self.up_block_3 = Double2DConv(192, 64)
        self.predictor = nn.Conv2d(64, out_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first = self.down_block_1(x)
        second = self.down_block_2(F.max_pool2d(first, 2))
        third = self.down_block_3(F.max_pool2d(second, 2))
        encoded = self.bottleneck(F.max_pool2d(third, 2))
        decoded = self.up_block_1(torch.cat((F.interpolate(encoded, scale_factor=2), third), dim=1))
        decoded = self.up_block_2(torch.cat((F.interpolate(decoded, scale_factor=2), second), dim=1))
        decoded = self.up_block_3(torch.cat((F.interpolate(decoded, scale_factor=2), first), dim=1))
        return self.predictor(decoded).sigmoid()


def resize_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    frame = cv2.resize(frame_bgr, (INPUT_WIDTH, INPUT_HEIGHT))
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)


def median_background(sample_frames_bgr: Iterable[np.ndarray]) -> np.ndarray:
    samples = np.stack([resize_rgb(frame) for frame in sample_frames_bgr])
    return np.median(samples, axis=0).astype(np.float32) / 255


def _windows(frames: Iterable[np.ndarray]) -> Iterator[tuple[list[np.ndarray], int]]:
    window: deque[np.ndarray] = deque(maxlen=SEQ_LEN)
    for frame in frames:
        window.append(resize_rgb(frame))
        if len(window) == SEQ_LEN:
            yield list(window), SEQ_LEN
    if 0 < len(window) < SEQ_LEN:
        yield list(window) + [window[-1]] * (SEQ_LEN - len(window)), len(window)


def _extract_candidates(heatmap: np.ndarray, threshold: float = LOW_THRESHOLD) -> list[_Candidate]:
    mask = heatmap > threshold
    rows, cols = np.nonzero(mask)
    if not rows.size:
        return []

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    components, weights = labels[rows, cols], heatmap[rows, cols]
    totals = np.bincount(components, weights=weights, minlength=count)[1:]
    x = np.bincount(components, weights=weights * cols, minlength=count)[1:]
    y = np.bincount(components, weights=weights * rows, minlength=count)[1:]
    centers = centroids[1:]
    np.divide(np.column_stack((x, y)), totals[:, None], out=centers, where=totals[:, None] != 0)
    peaks = np.full(count, -np.inf)
    np.maximum.at(peaks, components, weights)
    return [
        (center, float(peaks[component]), int(stats[component, cv2.CC_STAT_AREA]))
        for component, center in enumerate(centers, start=1)
    ]


def _predict_weak_position(
    index: int, anchors: list[int], selected: dict[int, _Candidate],
) -> tuple[np.ndarray, int] | None:
    split = bisect_left(anchors, index)
    if 0 < split < len(anchors):
        left, right = anchors[split - 1], anchors[split]
        if right - left <= 10:
            start, end = selected[left][0], selected[right][0]
            return start + (end - start) * (index - left) / (right - left), min(index - left, right - index)

    for run in (anchors[max(0, split - 2):split][::-1], anchors[split:split + 2]):
        if len(run) == 2:
            near, far = run
            steps = abs(index - near)
            if steps <= 3 and abs(near - far) <= 3:
                start, end = selected[far][0], selected[near][0]
                return end + (end - start) * (index - near) / (near - far), steps
    return None


class TrackNetTracker:
    def __init__(self, weight_path: Path, device: str, batch_size: int = 8) -> None:
        self.weight_path = weight_path
        self.device = device
        self.batch_size = batch_size
        self.model: TrackNet | None = None

    def load(self) -> TrackNet:
        if self.model is None:
            checkpoint = torch.load(self.weight_path, map_location="cpu", weights_only=True)
            parameters = checkpoint["param_dict"]
            if (parameters["seq_len"], parameters["bg_mode"]) != (SEQ_LEN, "concat"):
                raise ValueError("TrackNet requires seq_len=8 and bg_mode=concat")
            model = TrackNet()
            model.load_state_dict(checkpoint["model"], strict=True)
            self.model = model.to(self.device).eval()
        return self.model

    @torch.inference_mode()
    def track(self, frames_bgr: Iterable[np.ndarray], background: np.ndarray,
              video: VideoMeta, project: CourtProjector) -> list[dict]:
        model = self.load()
        selected: dict[int, _Candidate] = {}
        weak: dict[int, list[_Candidate]] = {}
        anchors: list[int] = []
        total_frames = 0
        pending_sum: deque[np.ndarray] = deque()
        pending_weight: deque[float] = deque()
        pending_max: deque[np.ndarray] = deque()
        pixel_scale = np.asarray([video.width / INPUT_WIDTH, video.height / INPUT_HEIGHT])

        def collect_frame() -> None:
            nonlocal total_frames
            index = total_frames
            total_frames += 1
            mean = pending_sum.popleft() / pending_weight.popleft()
            heatmap = (0.5 * mean + 0.5 * pending_max.popleft()).astype(np.float32)
            candidates = [
                (center * pixel_scale, peak, area)
                for center, peak, area in _extract_candidates(heatmap)
            ]
            strong = [candidate for candidate in candidates if candidate[1] >= HIGH_THRESHOLD]
            if not strong:
                if candidates:
                    weak[index] = candidates
                return

            blobs = [candidate for candidate in strong if candidate[2] > 1]
            if len(blobs) > 1 and anchors:
                previous = anchors[-1]
                expected = selected[previous][0]
                if len(anchors) >= 2 and index - previous <= 3 and previous - anchors[-2] <= 3:
                    earlier = anchors[-2]
                    velocity = (expected - selected[earlier][0]) / (previous - earlier)
                    expected = expected + velocity * (index - previous)
                best = min(blobs, key=lambda c: (np.linalg.norm(c[0] - expected), -c[2], -c[1]))
            else:
                best = max(strong, key=lambda c: (c[2], c[1]))
            selected[index] = best
            anchors.append(index)

        for batch in batched(_windows(frames_bgr), self.batch_size):
            inputs = np.empty((len(batch), 27, INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float32)
            inputs[:, :3] = background
            for index, (window, _) in enumerate(batch):
                np.divide(np.concatenate(window, axis=0), 255, out=inputs[index, 3:])
            heatmaps = model(torch.from_numpy(inputs).to(self.device)).cpu().numpy()
            for prediction, (_, frame_count) in zip(heatmaps, batch, strict=True):
                while len(pending_sum) < frame_count:
                    pending_sum.append(np.zeros((INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float64))
                    pending_weight.append(0.0)
                    pending_max.append(np.zeros((INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float32))
                for offset in range(frame_count):
                    weight = float(_WINDOW_WEIGHTS[offset])
                    window_heatmap = prediction[offset]
                    pending_sum[offset] += np.multiply(window_heatmap, weight, dtype=np.float64)
                    pending_weight[offset] += weight
                    np.maximum(pending_max[offset], window_heatmap, out=pending_max[offset])
                collect_frame()
        while pending_sum:
            collect_frame()

        base_gate = max(30.0, 0.06 * hypot(video.width, video.height))
        for _ in range(4):
            unresolved = len(weak)
            for index in tuple(weak):
                prediction = _predict_weak_position(index, anchors, selected)
                if prediction is None:
                    continue
                expected, gap_steps = prediction
                gate_px = base_gate * min(3.0, 1.0 + 0.35 * (gap_steps - 1))
                candidates = weak[index]
                distance, _, best_index = min(
                    (float(np.linalg.norm(candidate[0] - expected)), -candidate[1], order)
                    for order, candidate in enumerate(candidates)
                )
                if distance <= gate_px:
                    selected[index] = candidates[best_index]
                    insort(anchors, index)
                    del weak[index]
            if len(weak) == unresolved:
                break

        trajectory = []
        for frame_idx in range(total_frames):
            candidate = selected.get(frame_idx)
            pixel_xy = candidate[0].tolist() if candidate is not None else None
            trajectory.append(BallTrajectoryFrame(
                frame_idx=frame_idx,
                timestamp_sec=frame_idx / video.fps,
                pixel_xy=pixel_xy,
                court_xy_norm=project(pixel_xy) if pixel_xy is not None else None,
                visible=pixel_xy is not None,
                confidence=candidate[1] if candidate is not None else 0.0,
            ).model_dump())
        return trajectory
