from itertools import pairwise
from math import hypot

import numpy as np

from shared.cv_contract.schemas import VideoMeta

MAX_INTERPOLATION_GAP = 5
MAX_REPAIR_GAP = 15


def reject_outliers(
    points: np.ndarray, observed: np.ndarray, *, diagonal: float = 1000.0, fps: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove isolated jumps bracketed by observations on a consistent path."""
    points = np.array(points, dtype=float, copy=True)
    observed = np.asarray(observed, dtype=bool) & np.isfinite(points).all(axis=1)
    max_step = max(45.0, diagonal * 0.085 * (25.0 / max(fps, 1.0)))

    for length in (1, 2):
        anchors = np.flatnonzero(observed)
        if len(anchors) < length + 2:
            continue
        left, right = anchors[:-(length + 1)], anchors[length + 1:]
        isolated = np.linalg.norm(points[right] - points[left], axis=1) <= max_step * (right - left) * 0.9
        first = anchors[1:1 + len(left)]
        last = anchors[length:length + len(left)]
        isolated &= last - first == length - 1
        isolated &= np.linalg.norm(points[first] - points[left], axis=1) > max_step * (first - left)
        isolated &= np.linalg.norm(points[right] - points[last], axis=1) > max_step * (right - last)
        rejected = first[isolated, None] + np.arange(length)
        points[rejected] = np.nan
        observed[rejected] = False

    return points, observed


def _sharp_turn(before: np.ndarray, after: np.ndarray, min_speed: float) -> bool:
    speed_before, speed_after = float(np.linalg.norm(before)), float(np.linalg.norm(after))
    if min(speed_before, speed_after) < min_speed:
        return False
    cosine = np.dot(before, after) / (speed_before * speed_after)
    vertical = min(abs(before[1]), abs(after[1]))
    return bool(cosine < 0.25 or (
        before[1] * after[1] < 0 and vertical >= max(min_speed, 0.35 * max(speed_before, speed_after))
    ))


def _flight_anchors(
    points: np.ndarray, observed: np.ndarray, endpoint: int, direction: int, min_speed: float,
) -> list[int]:
    anchors = [endpoint]
    previous_velocity = None
    for offset in range(1, 5):
        index = endpoint + direction * offset
        last = anchors[-1]
        if not 0 <= index < len(points) or abs(index - last) > 2:
            break
        if not observed[index]:
            continue
        velocity = (points[index] - points[last]) / (index - last)
        if previous_velocity is not None and _sharp_turn(velocity, previous_velocity, min_speed):
            break
        anchors.append(index)
        previous_velocity = velocity
    return anchors


def _endpoint_velocity(points: np.ndarray, anchors: list[int]) -> np.ndarray:
    endpoint = anchors[0]
    nearby = next(index for index in reversed(anchors) if abs(index - endpoint) <= 3)
    return (points[nearby] - points[endpoint]) / (nearby - endpoint) if nearby != endpoint else np.zeros(2)


def _estimate_impact(
    points: np.ndarray, left: int, right: int, v_in: np.ndarray, v_out: np.ndarray,
    diagonal: float, video: VideoMeta | None,
) -> tuple[int, np.ndarray] | None:
    start, end = points[left], points[right]
    span = right - left
    rays = np.column_stack((v_in, v_out))
    times, _, rank, _ = np.linalg.lstsq(rays, end - start, rcond=None)
    if rank < 2:
        # For collinear rays, use the elapsed time to resolve the contact along the shared line.
        scale = max(np.linalg.norm(v_in), np.linalg.norm(v_out))
        times = np.linalg.lstsq(np.vstack((rays, [scale, scale])), [*(end - start), scale * span], rcond=None)[0]
    t_in, t_out = times
    if not np.isfinite(times).all() or min(t_in, t_out) <= 0:
        return None
    apex = (start + t_in * v_in + end - t_out * v_out) / 2
    margin = 0.45 * diagonal
    if (not np.isfinite(apex).all()
            or np.any(apex < np.minimum(start, end) - margin)
            or np.any(apex > np.maximum(start, end) + margin)):
        return None
    if video is not None and (np.any(apex < 0) or np.any(apex >= [video.width, video.height])):
        return None
    index = max(left + 1, min(right - 1, round(left + span * (t_in / (t_in + t_out)))))
    return index, apex


def _reconstruct_flight(
    points: np.ndarray, left_anchors: list[int], right_anchors: list[int],
    diagonal: float, video: VideoMeta | None,
) -> np.ndarray:
    left, right = left_anchors[0], right_anchors[0]
    span = right - left
    start, end = points[left], points[right]
    line = np.linspace(start, end, span + 1)
    neighbors = left_anchors[1:] + right_anchors[1:]
    if not neighbors:
        return line

    offsets = np.asarray(neighbors) - left
    chord = start + offsets[:, None] / span * (end - start)
    # Fit only the deviation from the chord, with zero deviation at each endpoint.
    basis = offsets * (offsets - span)
    curvature = (basis @ (points[neighbors] - chord)) / (basis @ basis)
    midpoint_deviation = np.linalg.norm(curvature) * (span / 2) ** 2
    if midpoint_deviation > max(25.0, 0.25 * np.linalg.norm(end - start) + 0.08 * diagonal):
        return line
    steps = np.arange(span + 1)
    curve = line + (steps * (steps - span))[:, None] * curvature
    if not np.isfinite(curve).all():
        return line
    if video is not None:
        lower = [-0.2 * video.width, -0.35 * video.height]
        upper = [1.2 * video.width, 1.15 * video.height]
        if np.any(curve < lower) or np.any(curve > upper):
            return line
    return curve


def repair_trajectory(
    trajectory: list[dict], video: VideoMeta | None = None,
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    """Repair bounded gaps while retaining the cleaned observation mask."""
    points = np.asarray([
        row["pixel_xy"] if row["visible"] and row["pixel_xy"] is not None else (np.nan, np.nan)
        for row in trajectory
    ], dtype=float).reshape(-1, 2)
    observed = np.isfinite(points).all(axis=1)
    points[~observed] = np.nan
    diagonal, fps = (hypot(video.width, video.height), video.fps) if video is not None else (1000.0, 25.0)
    max_gap = min(MAX_REPAIR_GAP, max(MAX_INTERPOLATION_GAP, round(fps * 0.6)))
    points, observed = reject_outliers(points, observed, diagonal=diagonal, fps=fps)
    occluded_hits: set[int] = set()
    min_speed = max(2.0, 0.002 * diagonal * (25.0 / max(fps, 1.0)))

    for left, right in pairwise(np.flatnonzero(observed).tolist()):
        if not 1 < right - left <= max_gap + 1:
            continue
        incoming = _flight_anchors(points, observed, left, -1, min_speed)
        outgoing = _flight_anchors(points, observed, right, 1, min_speed)
        v_in, v_out = _endpoint_velocity(points, incoming), _endpoint_velocity(points, outgoing)
        if _sharp_turn(v_in, v_out, min_speed):
            impact = _estimate_impact(points, left, right, v_in, v_out, diagonal, video)
            if impact is not None:
                index, apex = impact
                points[left + 1:index + 1] = np.linspace(points[left], apex, index - left + 1)[1:]
                points[index + 1:right] = np.linspace(apex, points[right], right - index + 1)[1:-1]
                occluded_hits.add(index)
                continue
        points[left + 1:right] = _reconstruct_flight(points, incoming, outgoing, diagonal, video)[1:-1]

    return points, observed, occluded_hits
