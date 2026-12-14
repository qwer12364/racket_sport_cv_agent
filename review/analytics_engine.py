from bisect import bisect_right
from collections import Counter
from itertools import pairwise
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, NonNegativeInt

from review.cv_providers import SUCCESS_STATUSES
from shared.cv_contract.schemas import (
    BallTrajectoryFrame,
    CourtData,
    CVFourModalPayload,
    PlayerPoseFrame,
    Point,
    StrokeEvent,
)
from shared.cv_contract.sports import SportProfile, get_sport_profile

Player = Literal["near", "far"]
Group = Literal["near", "far", "all"]
Direction = Literal["straight", "cross_court"]
Height = Literal["high", "mid", "low", "unknown"]
_PLAYERS = ("near", "far")
_HEIGHTS = ("high", "mid", "low", "unknown")
_GRID = (12, 24)
_RALLY_GAP_SECONDS = 5
_MAX_BALL_GAP = 5

Percentage = Annotated[FiniteFloat, Field(ge=0, le=100)]
Ratio = Annotated[FiniteFloat, Field(ge=0, le=1)]
MetricValue = Annotated[FiniteFloat, Field(ge=0)]
HeatmapRow = Annotated[list[Ratio], Field(min_length=24, max_length=24)]
Heatmap = Annotated[list[HeatmapRow], Field(min_length=12, max_length=12)]


class CountShare(BaseModel):
    count: NonNegativeInt
    pct: Percentage


class MovementSummary(BaseModel):
    total_distance_m: MetricValue
    avg_speed_mps: MetricValue
    peak_speed_mps: MetricValue


class ShotFlow(BaseModel):
    from_zone: str
    to_zone: str
    player_id: Player
    stroke_type: str
    count: NonNegativeInt
    direction: Direction


class ShotFlows(BaseModel):
    straight_ratio: Ratio
    cross_court_ratio: Ratio
    flows: list[ShotFlow]


class TacticalPattern(BaseModel):
    sequence: list[tuple[str, str]]
    count: NonNegativeInt


class TacticalPatterns(BaseModel):
    two_shot: list[TacticalPattern]
    three_shot: list[TacticalPattern]


class ReplayPlayer(BaseModel):
    player_id: Player
    foot_px: Point | None
    court_xy_norm: Point | None
    keypoints: list[list[float]]


class ReplayBall(BaseModel):
    pixel_xy: Point | None
    court_xy_norm: Point | None
    visible: bool
    interpolated: bool


class ReplayFrame(BaseModel):
    frame_idx: NonNegativeInt
    timestamp_sec: MetricValue
    players: list[ReplayPlayer]
    ball: ReplayBall | None
    stroke_event: StrokeEvent | None


class AnalyticsOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position_heatmaps: dict[Group, Heatmap]
    zone_occupancy: dict[Player, dict[str, Percentage]]
    movement_summary: dict[Player, MovementSummary]
    stroke_mix: dict[Group, dict[str, CountShare]]
    shot_flows: ShotFlows
    contact_height_distribution: dict[Player, dict[Height, CountShare]]
    tactical_patterns: TacticalPatterns
    replay_frames: list[ReplayFrame]


def _project(pixel: Point | None, homography: np.ndarray | None, court: CourtData) -> Point | None:
    if pixel is None or homography is None:
        return None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        x, y, w = homography @ [*pixel, 1]
        if w == 0:
            return None
        point = [x / w / court.width_m, y / w / court.length_m]
    return [float(value) for value in point] if np.isfinite(point).all() else None


def _prepare_poses(
    payload: CVFourModalPayload, homography: np.ndarray | None
) -> dict[Player, dict[int, PlayerPoseFrame]]:
    players: dict[Player, dict[int, PlayerPoseFrame]] = {player: {} for player in _PLAYERS}
    for pose in payload.player_poses:
        if pose.player_id not in players or pose.frame_idx >= payload.video_meta.total_frames:
            continue
        point = pose.court_xy_norm
        if point is None:
            point = _project(pose.foot_px, homography, payload.court)
        if point is not None and any(not -0.15 <= value <= 1.15 for value in point):
            continue
        players[pose.player_id][pose.frame_idx] = pose.model_copy(update={"court_xy_norm": point})

    for frames in players.values():
        points = {index: pose.court_xy_norm for index, pose in frames.items()}
        for index, pose in frames.items():
            if points[index] is None:
                continue
            neighbors = [
                points[frame] for frame in (index - 1, index, index + 1) if points.get(frame) is not None
            ]
            frames[index] = pose.model_copy(
                update={"court_xy_norm": np.mean(neighbors, axis=0).tolist()}
            )
    return players


def _interpolate(left: Point | None, right: Point | None, fraction: float) -> Point | None:
    if left is None or right is None:
        return None
    return [(1 - fraction) * start + fraction * end for start, end in zip(left, right)]


def _prepare_ball(
    payload: CVFourModalPayload, homography: np.ndarray | None
) -> tuple[dict[int, BallTrajectoryFrame], set[int]]:
    frames: dict[int, BallTrajectoryFrame] = {}
    for sample in payload.ball_trajectory:
        if sample.frame_idx >= payload.video_meta.total_frames:
            continue
        point = sample.court_xy_norm
        if point is None:
            point = _project(sample.pixel_xy, homography, payload.court)
        frames[sample.frame_idx] = sample.model_copy(update={"court_xy_norm": point})

    visible = sorted(index for index, frame in frames.items() if frame.visible)
    interpolated = {
        index
        for index, frame in frames.items()
        if not frame.visible and (frame.pixel_xy is not None or frame.court_xy_norm is not None)
    }
    for start, end in pairwise(visible):
        if not 1 < end - start <= _MAX_BALL_GAP + 1:
            continue
        left, right = frames[start], frames[end]
        for index in range(start + 1, end):
            if index in interpolated:
                continue
            fraction = (index - start) / (end - start)
            court_point = _interpolate(left.court_xy_norm, right.court_xy_norm, fraction)
            pixel = _interpolate(left.pixel_xy, right.pixel_xy, fraction)
            if court_point is None and pixel is None:
                continue
            timestamp = left.timestamp_sec + fraction * (right.timestamp_sec - left.timestamp_sec)
            frames[index] = BallTrajectoryFrame(
                frame_idx=index,
                timestamp_sec=timestamp,
                pixel_xy=pixel,
                court_xy_norm=court_point,
                visible=False,
                confidence=min(left.confidence, right.confidence),
            )
            interpolated.add(index)
    return frames, interpolated


def _heatmap(points: list[Point]) -> list[list[float]]:
    xy = np.asarray(points, dtype=float).reshape(-1, 2).clip(0, 1)
    grid, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=_GRID, range=((0, 1), (0, 1)))
    return (grid / max(len(xy), 1)).tolist()


def _zone(profile: SportProfile, point: Point | None, player: Player | None = None) -> str | None:
    if point is None:
        return None
    x, y = point
    if not (-0.15 <= x <= 1.15 and -0.15 <= y <= 1.15):
        return None
    if player is None:
        player = "near" if y < 0.5 else "far"
    depth = (1 - 2 * y) if player == "near" else (2 * y - 1)
    if depth < 0:
        return None
    x, depth = min(max(x, 0), 1), min(depth, 1)
    for zone in profile.zones:
        if (
            zone.half == player
            and zone.x_min <= x <= zone.x_max
            and zone.y_min <= depth <= zone.y_max
            and (x < zone.x_max or zone.x_max == 1)
            and (depth < zone.y_max or zone.y_max == 1)
        ):
            return zone.zone_id
    return None


def _movement(frames: dict[int, PlayerPoseFrame], court: CourtData) -> MovementSummary:
    indices = sorted(index for index, pose in frames.items() if pose.court_xy_norm is not None)
    distance, duration, peak = 0.0, 0.0, 0.0
    dimensions = [court.width_m, court.length_m]
    for start, end in pairwise(indices):
        elapsed = frames[end].timestamp_sec - frames[start].timestamp_sec
        if end != start + 1 or elapsed <= 0:
            continue
        step = np.subtract(frames[end].court_xy_norm, frames[start].court_xy_norm) * dimensions
        meters = float(np.hypot(*step))
        distance += meters
        duration += elapsed
        peak = max(peak, meters / elapsed)
    return MovementSummary(
        total_distance_m=distance,
        avg_speed_mps=distance / duration if duration else 0,
        peak_speed_mps=peak,
    )


def _shares(counts: Counter[str], keys: tuple[str, ...]) -> dict[str, CountShare]:
    total = sum(counts.values())
    return {
        key: CountShare(count=counts[key], pct=100 * counts[key] / total if total else 0)
        for key in keys
    }


def _contact_height(stroke: StrokeEvent, pose: PlayerPoseFrame | None) -> Height:
    joints = {"left": (9, 5, 11), "right": (10, 6, 12)}.get((stroke.hand_side or "").lower())
    if pose is None or joints is None or len(pose.keypoints) <= max(joints):
        return "unknown"
    wrist, shoulder, hip = [pose.keypoints[index] for index in joints]
    if any(len(joint) == 3 and joint[2] < 0.3 for joint in (wrist, shoulder, hip)):
        return "unknown"
    torso = hip[1] - shoulder[1]
    if torso <= 0:
        return "unknown"
    height = (hip[1] - wrist[1]) / torso
    if height >= 1:
        return "high"
    return "low" if height <= 0 else "mid"


def split_stroke_rallies(strokes: list[StrokeEvent]) -> list[list[StrokeEvent]]:
    rallies: list[list[StrokeEvent]] = []
    for stroke in strokes:
        if (
            not rallies
            or stroke.stroke_type == "serve"
            or stroke.timestamp_sec - rallies[-1][-1].timestamp_sec > _RALLY_GAP_SECONDS
        ):
            rallies.append([])
        rallies[-1].append(stroke)
    return rallies


def _stroke_zone(
    stroke: StrokeEvent, zones: dict[Player, dict[int, str | None]]
) -> str | None:
    frames = zones[stroke.player_id]
    for offset in (0, -1, 1, -2, 2):
        zone = frames.get(stroke.frame_idx + offset)
        if zone is not None:
            return zone
    return None


def _flows_and_patterns(
    rallies: list[list[StrokeEvent]],
    zones: dict[Player, dict[int, str | None]],
    ball: dict[int, BallTrajectoryFrame],
    profile: SportProfile,
    fps: float,
    top_n: int,
) -> tuple[ShotFlows, TacticalPatterns]:
    edges: Counter = Counter()
    two_shots: Counter = Counter()
    three_shots: Counter = Counter()
    ball_indices = sorted(index for index, frame in ball.items() if frame.court_xy_norm is not None)
    for rally_index, rally in enumerate(rallies):
        locations = [_stroke_zone(stroke, zones) for stroke in rally]
        last = rally[-1]
        end = last.frame_idx + int(fps * _RALLY_GAP_SECONDS)
        if rally_index + 1 < len(rallies):
            end = min(end, rallies[rally_index + 1][0].frame_idx - 1)
        landing = bisect_right(ball_indices, end) - 1
        landing_zone = None
        if landing >= 0 and ball_indices[landing] > last.frame_idx:
            landing_zone = _zone(profile, ball[ball_indices[landing]].court_xy_norm)
            if landing_zone and landing_zone.startswith(f"{last.player_id}_"):
                landing_zone = None

        for index, (stroke, origin) in enumerate(zip(rally, locations)):
            destination = landing_zone
            if index + 1 < len(rally):
                following = rally[index + 1]
                destination = locations[index + 1] if following.player_id != stroke.player_id else None
            if origin and destination:
                direction = (
                    "straight"
                    if origin.rsplit("_", 1)[1] == destination.rsplit("_", 1)[1]
                    else "cross_court"
                )
                edges[origin, destination, stroke.player_id, stroke.stroke_type, direction] += 1

        sequence = [(stroke.stroke_type, zone) for stroke, zone in zip(rally, locations)]
        for size, counter in ((2, two_shots), (3, three_shots)):
            for start in range(len(sequence) - size + 1):
                pattern = tuple(sequence[start : start + size])
                if all(zone is not None for _, zone in pattern):
                    counter[pattern] += 1

    flows = [
        ShotFlow(
            from_zone=origin,
            to_zone=destination,
            player_id=player,
            stroke_type=stroke,
            direction=direction,
            count=count,
        )
        for (origin, destination, player, stroke, direction), count in sorted(
            edges.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    straight = sum(flow.count for flow in flows if flow.direction == "straight")
    total = sum(edges.values())

    def ranked(counts: Counter) -> list[TacticalPattern]:
        return [
            TacticalPattern(sequence=list(pattern), count=count)
            for pattern, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top_n]
        ]

    return (
        ShotFlows(
            straight_ratio=straight / total if total else 0,
            cross_court_ratio=(total - straight) / total if total else 0,
            flows=flows,
        ),
        TacticalPatterns(two_shot=ranked(two_shots), three_shot=ranked(three_shots)),
    )


def _replay(
    players: dict[Player, dict[int, PlayerPoseFrame]],
    ball: dict[int, BallTrajectoryFrame],
    interpolated: set[int],
    strokes: list[StrokeEvent],
    fps: float,
    total_frames: int,
) -> list[ReplayFrame]:
    events = {}
    for stroke in strokes:
        events.setdefault(stroke.frame_idx, stroke)
    output = []
    for index in range(total_frames):
        poses = [frames[index] for frames in players.values() if index in frames]
        sample = ball.get(index)
        event = events.get(index)
        timestamp = index / fps
        if sample is not None:
            timestamp = sample.timestamp_sec
        elif poses:
            timestamp = poses[0].timestamp_sec
        elif event is not None:
            timestamp = event.timestamp_sec
        output.append(
            ReplayFrame(
                frame_idx=index,
                timestamp_sec=timestamp,
                players=[
                    ReplayPlayer(
                        player_id=pose.player_id,
                        court_xy_norm=pose.court_xy_norm,
                        foot_px=pose.foot_px,
                        keypoints=pose.keypoints,
                    )
                    for pose in poses
                ],
                ball=ReplayBall(
                    pixel_xy=sample.pixel_xy,
                    court_xy_norm=sample.court_xy_norm,
                    visible=sample.visible,
                    interpolated=index in interpolated,
                )
                if sample
                else None,
                stroke_event=event,
            )
        )
    return output


def analyze_payload(payload: CVFourModalPayload, *, top_n: int = 5) -> AnalyticsOutput:
    if payload.status not in SUCCESS_STATUSES:
        raise ValueError("CV payload is not completed")
    if top_n < 0:
        raise ValueError("top_n must be non-negative")
    profile = get_sport_profile(payload.sport_type)
    matrix = payload.court.homography_matrix
    homography = np.asarray(matrix, dtype=float) if matrix is not None else None
    players = _prepare_poses(payload, homography)
    ball, interpolated = _prepare_ball(payload, homography)
    strokes = sorted(
        (
            stroke
            for stroke in payload.stroke_events
            if stroke.player_id in players and stroke.frame_idx < payload.video_meta.total_frames
        ),
        key=lambda stroke: (stroke.frame_idx, stroke.timestamp_sec, stroke.event_id),
    )
    strokes = [
        stroke if stroke.stroke_type in profile.shot_types else stroke.model_copy(update={"stroke_type": "other"})
        for stroke in strokes
    ]

    points: dict[str, list[Point]] = {}
    occupancy: dict[Player, dict[str, float]] = {}
    movement: dict[Player, MovementSummary] = {}
    stroke_counts: dict[str, Counter[str]] = {}
    heights: dict[Player, dict[Height, CountShare]] = {}
    zones: dict[Player, dict[int, str | None]] = {}

    for player, frames in players.items():
        points[player] = [pose.court_xy_norm for pose in frames.values() if pose.court_xy_norm is not None]
        zones[player] = {index: _zone(profile, pose.court_xy_norm, player) for index, pose in frames.items()}
        counts = Counter(zone for zone in zones[player].values() if zone is not None)
        total = sum(counts.values())
        occupancy[player] = {
            zone.zone_id: 100 * counts[zone.zone_id] / total if total else 0
            for zone in profile.zones
            if zone.half == player
        }
        movement[player] = _movement(frames, payload.court)
        own_strokes = [stroke for stroke in strokes if stroke.player_id == player]
        stroke_counts[player] = Counter(stroke.stroke_type for stroke in own_strokes)
        heights[player] = _shares(
            Counter(_contact_height(stroke, frames.get(stroke.frame_idx)) for stroke in own_strokes),
            _HEIGHTS,
        )

    points["all"] = points["near"] + points["far"]
    stroke_counts["all"] = stroke_counts["near"] + stroke_counts["far"]
    flows, patterns = _flows_and_patterns(
        split_stroke_rallies(strokes), zones, ball, profile, payload.video_meta.fps, top_n
    )
    metrics = {
        "position_heatmaps": {group: _heatmap(samples) for group, samples in points.items()},
        "zone_occupancy": occupancy,
        "movement_summary": movement,
        "stroke_mix": {group: _shares(counts, profile.shot_types) for group, counts in stroke_counts.items()},
        "shot_flows": flows,
        "contact_height_distribution": heights,
        "tactical_patterns": patterns,
        "replay_frames": _replay(
            players, ball, interpolated, strokes, payload.video_meta.fps, payload.video_meta.total_frames
        ),
    }
    for key, value in (payload.precomputed_overrides or {}).items():
        if key in metrics:
            metrics[key] = value
    return AnalyticsOutput.model_validate(metrics)
