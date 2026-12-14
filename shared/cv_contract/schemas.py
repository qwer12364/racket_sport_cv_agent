from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    model_validator,
)

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PositiveFiniteFloat = Annotated[FiniteFloat, Field(gt=0)]
Timestamp = Annotated[FiniteFloat, Field(ge=0)]
Confidence = Annotated[FiniteFloat, Field(ge=0, le=1)]
Point = Annotated[list[FiniteFloat], Field(min_length=2, max_length=2)]
Keypoint = Annotated[list[FiniteFloat], Field(min_length=2, max_length=3)]
MatrixRow = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
Homography = Annotated[list[MatrixRow], Field(min_length=3, max_length=3)]


class ManualCourtCorners(BaseModel):
    model_config = ConfigDict(extra="forbid")

    near_left: Point
    near_right: Point
    far_left: Point
    far_right: Point
    net_left: Point | None = None
    net_right: Point | None = None

    @model_validator(mode="after")
    def validate_corners(self) -> Self:
        outer = (self.near_left, self.near_right, self.far_right, self.far_left)
        for point in (*outer, self.net_left, self.net_right):
            if point is not None and any(coordinate < 0 for coordinate in point):
                raise ValueError("Court coordinates must be non-negative")

        crosses: list[float] = []
        twice_area = 0.0
        for i, (x0, y0) in enumerate(outer):
            x1, y1 = outer[(i + 1) % 4]
            x2, y2 = outer[(i + 2) % 4]
            crosses.append((x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1))
            twice_area += x0 * y1 - y0 * x1
        same_sign = all(c > 1e-6 for c in crosses) or all(c < -1e-6 for c in crosses)
        if not (same_sign and abs(twice_area) / 2 > 1.0):
            raise ValueError("Court corners must form a convex quadrilateral with positive area")
        return self


class CVAnalyzeRequest(BaseModel):
    task_id: NonEmptyStr
    match_id: NonEmptyStr
    sport_type: NonEmptyStr = "badminton_singles"
    video_path: NonEmptyStr
    options: dict[str, Any] = Field(default_factory=dict)


class VideoMeta(BaseModel):
    fps: PositiveFiniteFloat
    total_frames: PositiveInt
    width: PositiveInt
    height: PositiveInt


class CourtData(BaseModel):
    court_standard: NonEmptyStr
    width_m: PositiveFiniteFloat
    length_m: PositiveFiniteFloat
    homography_matrix: Homography | None = None
    keypoints_px: dict[str, Point] = Field(default_factory=dict)


class PlayerPoseFrame(BaseModel):
    frame_idx: NonNegativeInt
    timestamp_sec: Timestamp
    player_id: NonEmptyStr
    keypoints: list[Keypoint] = Field(default_factory=list)
    foot_px: Point | None = None
    court_xy_norm: Point | None = None


class BallTrajectoryFrame(BaseModel):
    frame_idx: NonNegativeInt
    timestamp_sec: Timestamp
    pixel_xy: Point | None = None
    court_xy_norm: Point | None = None
    visible: bool
    confidence: Confidence


class StrokeEvent(BaseModel):
    event_id: NonEmptyStr
    frame_idx: NonNegativeInt
    timestamp_sec: Timestamp
    player_id: NonEmptyStr
    stroke_type: NonEmptyStr
    hand_side: str | None = None
    confidence: Confidence


class CVFourModalPayload(BaseModel):
    status: NonEmptyStr
    sport_type: NonEmptyStr
    video_meta: VideoMeta
    court: CourtData
    player_poses: list[PlayerPoseFrame]
    ball_trajectory: list[BallTrajectoryFrame]
    stroke_events: list[StrokeEvent]
    precomputed_overrides: dict[str, Any] | None = None
