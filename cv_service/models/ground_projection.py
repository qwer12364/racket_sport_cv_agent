import math
from collections.abc import Sequence
from itertools import pairwise

import numpy as np

from .hit_detector import Bounce, Hit, ShotClip
from .pose_estimator import PoseFrame


def _drag_progress(u: float, alpha: float) -> float:
    u = min(max(u, 0.0), 1.0)
    if alpha <= 1e-4:
        return u
    return (1.0 - math.exp(-alpha * u)) / (1.0 - math.exp(-alpha))


def _court_point(xy: Sequence[float] | None) -> np.ndarray | None:
    if xy is None:
        return None
    point = np.asarray(xy, dtype=float)
    return point if point.shape == (2,) and np.isfinite(point).all() else None


def _hit_ground_anchor(hit: Hit, poses: dict[int, list[PoseFrame]], trajectory: list[dict]) -> np.ndarray | None:
    offsets = (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5)
    dx = {"left": -0.04, "right": 0.04}.get(hit.hand_side or "", 0.0)
    if hit.player_id == "far":
        dx = -dx
    for offset in offsets:
        for pose in poses.get(hit.frame_idx + offset, []):
            if pose["player_id"] == hit.player_id:
                point = _court_point(pose.get("court_xy_norm"))
                if point is not None:
                    return np.clip(point + [dx, 0.0], 0.02, 0.98)

    if 0 <= hit.frame_idx < len(trajectory):
        point = _court_point(trajectory[hit.frame_idx].get("court_xy_norm"))
        if point is not None:
            return np.clip(point, 0.0, 1.0)
    return None


def project_ground_trajectory(
    trajectory: list[dict], poses: dict[int, list[PoseFrame]], rallies: list[list[ShotClip]],
    *, bounces: Sequence[Bounce] = (), drag_alpha: float = 1.2, allows_bounce: bool = False,
) -> list[dict]:
    """Project rally flights onto the court while preserving image observations."""
    result = [row.copy() for row in trajectory]
    active_rallies = [rally for rally in rallies if rally]
    hit_anchors = {
        clip.hit: _hit_ground_anchor(clip.hit, poses, trajectory)
        for rally in active_rallies for clip in rally if 0 <= clip.hit.frame_idx < len(result)
    }
    bounce_anchors: dict[int, np.ndarray] = {}
    if allows_bounce:
        for bounce in bounces:
            point = _court_point(bounce.court_xy_norm)
            if point is not None:
                bounce_anchors[bounce.frame_idx] = np.clip(point, -0.1, 1.1)

    covered_frames: set[int] = set()

    def interpolate(start: int, start_xy: np.ndarray, end: int, end_xy: np.ndarray) -> None:
        waypoints = [(start, start_xy)]
        waypoints.extend((f, bounce_anchors[f]) for f in range(start + 1, end) if f in bounce_anchors)
        waypoints.append((end, end_xy))
        for (fa, pa), (fb, pb) in pairwise(waypoints):
            if fb <= fa:
                continue
            for frame in range(fa, fb + 1):
                progress = _drag_progress((frame - fa) / (fb - fa), drag_alpha)
                result[frame]["court_xy_norm"] = ((1.0 - progress) * pa + progress * pb).tolist()
                covered_frames.add(frame)

    for index, rally in enumerate(active_rallies):
        for clip, next_clip in pairwise(rally):
            start_xy, end_xy = hit_anchors.get(clip.hit), hit_anchors.get(next_clip.hit)
            if start_xy is not None and end_xy is not None:
                interpolate(clip.hit.frame_idx, start_xy, next_clip.hit.frame_idx, end_xy)

        last_clip = rally[-1]
        start = last_clip.hit.frame_idx
        start_xy = hit_anchors.get(last_clip.hit)
        if start_xy is None:
            continue
        last_frame = min(last_clip.last_frame, len(result) - 1)
        if index + 1 < len(active_rallies):
            last_frame = min(last_frame, active_rallies[index + 1][0].hit.frame_idx - 1)
        for end in range(last_frame, start, -1):
            end_xy = bounce_anchors.get(end)
            if end_xy is None:
                point = _court_point(trajectory[end].get("court_xy_norm"))
                if point is None:
                    continue
                end_xy = np.clip(point, -0.1, 1.1)
            interpolate(start, start_xy, end, end_xy)
            break

    for hit, point in hit_anchors.items():
        if point is not None and hit.frame_idx not in covered_frames:
            result[hit.frame_idx]["court_xy_norm"] = point.tolist()
    return result
