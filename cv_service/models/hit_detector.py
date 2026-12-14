from dataclasses import dataclass
from itertools import pairwise
from math import hypot
from typing import TypeVar

import numpy as np

from shared.cv_contract.schemas import VideoMeta

from .pose_estimator import KEYPOINT_THRESHOLD, PoseFrame
from .trajectory_repair import MAX_INTERPOLATION_GAP as MAX_INTERPOLATION_GAP
from .trajectory_repair import repair_trajectory

_MAX_WRIST_GAP = 6


@dataclass(frozen=True)
class Hit:
    frame_idx: int
    player_id: str
    hand_side: str | None


@dataclass(frozen=True)
class Bounce:
    frame_idx: int
    pixel_xy: tuple[float, float]
    court_xy_norm: tuple[float, float] | None


@dataclass(frozen=True)
class ShotClip:
    hit: Hit
    last_frame: int  # Inclusive.


def interpolate_shuttle(trajectory: list[dict], video: VideoMeta | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return repaired positions and the cleaned visibility mask."""
    points, observed, _ = repair_trajectory(trajectory, video)
    return points, observed


def closest_wrist(ball_px: np.ndarray, poses: list[PoseFrame]) -> tuple[float, PoseFrame | None, str | None]:
    best_distance, best_pose, best_hand = float("inf"), None, None
    for pose in poses:
        for index, hand in ((9, "left"), (10, "right")):
            x, y, confidence = pose["keypoints"][index]
            if confidence < KEYPOINT_THRESHOLD:
                continue
            distance = hypot(ball_px[0] - x, ball_px[1] - y)
            if distance < best_distance:
                best_distance, best_pose, best_hand = distance, pose, hand
    return best_distance, best_pose, best_hand


def _motion_score(approach: np.ndarray, departure: np.ndarray, min_motion: float) -> float:
    speed_before = float(np.linalg.norm(approach))
    speed_after = float(np.linalg.norm(departure))
    peak_speed = max(speed_before, speed_after)
    if peak_speed < min_motion:
        return 0.0

    turn = 0.0
    if min(speed_before, speed_after) >= min_motion / 2:
        cosine = np.dot(approach, departure) / (speed_before * speed_after)
        turn = (1 - np.clip(cosine, -1, 1)) / 2
    acceleration = abs(speed_after - speed_before) / peak_speed
    y_reversal = approach[1] * departure[1] < 0
    vertical_turn = min(abs(approach[1]), abs(departure[1])) / peak_speed if y_reversal else 0.0
    return float(0.65 * turn + 0.40 * acceleration + 0.20 * vertical_turn)


def _is_ground_bounce(
    approach: np.ndarray, departure: np.ndarray, current_px: np.ndarray, distance: float,
    pose: PoseFrame | None, reach: float, min_motion: float,
) -> bool:
    if not (approach[1] > min_motion * 0.45 and departure[1] < -min_motion * 0.45):
        return False
    speed_before = float(np.linalg.norm(approach))
    speed_after = float(np.linalg.norm(departure))
    return bool(
        approach[0] * departure[0] >= -0.15 * speed_before * speed_after
        and speed_after <= 1.15 * speed_before
        and (pose is None or distance >= reach * 0.75 or current_px[1] >= pose["foot_px"][1]
             - 0.28 * max(1.0, pose["bbox_px"][3] - pose["bbox_px"][1]))
    )


_Contact = TypeVar("_Contact", Hit, Bounce)


def _select_contacts(candidates: list[tuple[float, _Contact]], spacing: int, frames: int) -> list[_Contact]:
    if not candidates:
        return []
    suppressed = np.zeros(frames, dtype=bool)
    selected: list[_Contact] = []
    for _, contact in sorted(candidates, key=lambda candidate: candidate[0], reverse=True):
        index = contact.frame_idx
        if not suppressed[index]:
            selected.append(contact)
            suppressed[max(0, index - spacing + 1):index + spacing] = True
    return sorted(selected, key=lambda contact: contact.frame_idx)


def detect_bounces_and_hits(
    trajectory: list[dict], poses: dict[int, list[PoseFrame]], video: VideoMeta,
    shuttle_px: np.ndarray, observed: np.ndarray, occluded_hits: set[int] | None = None,
    *, allows_bounce: bool = False,
) -> tuple[list[Hit], list[Bounce]]:
    """Identify racket contacts and, for bouncing sports, ground contacts."""
    diagonal = hypot(video.width, video.height)
    offset = max(1, round(video.fps * 0.06))
    min_motion = diagonal * 0.002 * offset
    observed_indexes = np.flatnonzero(observed).tolist()
    inferred_hits = occluded_hits or set()
    candidate_frames = set(observed_indexes) | inferred_hits
    for left, right in pairwise(observed_indexes):
        if 1 < right - left <= _MAX_WRIST_GAP + 1:
            candidate_frames.update(range(left + 1, right))

    hit_candidates: list[tuple[float, Hit]] = []
    bounce_candidates: list[tuple[float, Bounce]] = []
    for index in sorted(candidate_frames):
        if index < offset or index + offset >= len(shuttle_px):
            continue
        window = shuttle_px[[index - offset, index, index + offset]]
        if not np.isfinite(window).all():
            continue
        before, current, after = window
        distance, pose, hand = closest_wrist(current, poses.get(index, []))
        reach = diagonal * 0.045
        if pose is not None:
            reach = max(reach, 0.65 * (pose["bbox_px"][3] - pose["bbox_px"][1]))
        if not observed[index] and index not in inferred_hits and distance >= reach:
            continue
        approach, departure = current - before, after - current
        motion = _motion_score(approach, departure, min_motion)
        if allows_bounce and _is_ground_bounce(approach, departure, current, distance, pose, reach, min_motion):
            court_xy = trajectory[index]["court_xy_norm"]
            court_point = (float(court_xy[0]), float(court_xy[1])) if court_xy is not None else None
            bounce_candidates.append((motion, Bounce(index, (float(current[0]), float(current[1])), court_point)))
            continue
        proximity = max(0.0, 1 - distance / reach)
        score = motion + 0.35 * proximity
        if motion < 0.15 or score < 0.37:
            continue

        court_xy = trajectory[index]["court_xy_norm"]
        if pose is None and court_xy is None:
            continue
        side = pose["player_id"] if pose is not None else ("near" if court_xy[1] < 0.5 else "far")
        hit_candidates.append((score, Hit(index, side, hand)))

    bounces = _select_contacts(bounce_candidates, max(4, int(video.fps * 0.18)), len(trajectory))
    if bounces:
        # A neighboring candidate can measure the same reversal inside its motion window.
        bounce_windows = {
            index for bounce in bounces for index in range(bounce.frame_idx - offset + 1, bounce.frame_idx + offset)
        }
        hit_candidates = [(score, hit) for score, hit in hit_candidates if hit.frame_idx not in bounce_windows]
    hits = _select_contacts(hit_candidates, max(6, int(video.fps * 0.25)), len(trajectory))
    return hits, bounces


def detect_hits(
    trajectory: list[dict], poses: dict[int, list[PoseFrame]], video: VideoMeta,
    shuttle_px: np.ndarray, observed: np.ndarray, occluded_hits: set[int] | None = None,
    *, allows_bounce: bool = False,
) -> list[Hit]:
    return detect_bounces_and_hits(
        trajectory, poses, video, shuttle_px, observed, occluded_hits, allows_bounce=allows_bounce,
    )[0]


def _has_long_dropout(visibility: np.ndarray, limit: int) -> bool:
    missing = 0
    for seen in visibility:
        missing = 0 if seen else missing + 1
        if missing > limit:
            return True
    return False


def split_rallies(hits: list[Hit], observed: np.ndarray, video: VideoMeta) -> list[list[ShotClip]]:
    """Build inclusive between-hit clips and reset context after rally breaks."""
    rallies = []
    clips: list[ShotClip] = []
    dropout_limit = max(MAX_INTERPOLATION_GAP, int(video.fps * 0.75))
    for hit_index, hit in enumerate(hits):
        start = hit.frame_idx
        if hit_index + 1 < len(hits):
            next_frame = hits[hit_index + 1].frame_idx
            if next_frame - start <= 5.0 * video.fps and not _has_long_dropout(
                observed[start:next_frame + 1], dropout_limit,
            ):
                clips.append(ShotClip(hit, min(next_frame, start + 99)))
                continue

        last_frame = min(video.total_frames - 1, start + int(video.fps * 1.2))
        clips.append(ShotClip(hit, last_frame))
        rallies.append(clips)
        clips = []
    return rallies
