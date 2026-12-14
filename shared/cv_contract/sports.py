from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat

NormalizedCoordinate = Annotated[float, Field(ge=0, le=1)]


class CourtDimensions(BaseModel):
    model_config = ConfigDict(frozen=True)

    singles_width_m: PositiveFloat
    length_m: PositiveFloat
    full_width_m: PositiveFloat
    nvz_depth_m: PositiveFloat | None = None


class ZoneDefinition(BaseModel):
    """Bounds within one half-court, with y measured from the net to the baseline."""

    model_config = ConfigDict(frozen=True)

    zone_id: str
    half: Literal["near", "far"]
    x_min: NormalizedCoordinate
    x_max: NormalizedCoordinate
    y_min: NormalizedCoordinate
    y_max: NormalizedCoordinate


class BallPhysicsProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    allows_bounce: bool = False
    horizontal_drag_alpha: float = Field(default=1.2, ge=0.0, le=5.0)


class SportProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    sport_type: str
    display_name: str
    enabled: bool
    court: CourtDimensions
    zones: tuple[ZoneDefinition, ...]
    shot_types: tuple[str, ...]
    physics: BallPhysicsProfile = Field(default_factory=BallPhysicsProfile)


_HALF_COURT_ZONES = tuple(
    ZoneDefinition(
        zone_id=f"{half}_{depth}_{lane}",
        half=half,
        x_min=column / 3,
        x_max=(column + 1) / 3,
        y_min=row / 3,
        y_max=(row + 1) / 3,
    )
    for half in ("near", "far")
    for row, depth in enumerate(("front", "mid", "back"))
    for column, lane in enumerate(("left", "center", "right"))
)

_PROFILES = {
    "badminton_singles": SportProfile(
        sport_type="badminton_singles",
        display_name="羽毛球单打",
        enabled=True,
        court=CourtDimensions(singles_width_m=5.18, length_m=13.40, full_width_m=6.10),
        zones=_HALF_COURT_ZONES,
        shot_types=("serve", "clear", "drop", "smash", "drive", "net_shot", "lift", "push", "other"),
        physics=BallPhysicsProfile(allows_bounce=False, horizontal_drag_alpha=1.2),
    ),
}


def get_sport_profile(sport_type: str, include_disabled: bool = False) -> SportProfile:
    profile = _PROFILES[sport_type]
    if not profile.enabled and not include_disabled:
        raise KeyError(sport_type)
    return profile


def list_sport_profiles(include_disabled: bool = False) -> list[SportProfile]:
    return [profile for profile in _PROFILES.values() if profile.enabled or include_disabled]
