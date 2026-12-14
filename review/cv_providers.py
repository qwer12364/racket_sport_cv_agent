import asyncio
from bisect import bisect_right
from collections.abc import Awaitable, Callable
from math import sin
from pathlib import Path
from typing import Protocol
from urllib.parse import quote

import httpx
from pydantic import ValidationError

from common import ErrorCode, is_error_retryable
from config import config_manager
from shared.cv_contract.schemas import (
    BallTrajectoryFrame,
    CourtData,
    CVAnalyzeRequest,
    CVFourModalPayload,
    ManualCourtCorners,
    PlayerPoseFrame,
    StrokeEvent,
    VideoMeta,
)
from shared.cv_contract.sports import get_sport_profile
from util.HttpClientUtil import httpx_client_kwargs

SUCCESS_STATUSES = frozenset({"completed", "ok", "success", "succeeded"})
_PENDING = frozenset({"accepted", "queued", "pending", "running", "processing", "in_progress"})
_REMOTE_CV_ERRORS = frozenset({
    ErrorCode.CV_UNAVAILABLE,
    ErrorCode.CV_RATE_LIMITED,
    ErrorCode.INVALID_VIDEO,
    ErrorCode.VIDEO_NOT_FOUND,
    ErrorCode.UNSUPPORTED_SPORT,
    ErrorCode.INVALID_CV_PAYLOAD,
})

ProgressCallback = Callable[[int], Awaitable[None]]


class CVProviderError(RuntimeError):
    def __init__(self, error_code: ErrorCode, message: str, retryable: bool = False):
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.retryable = retryable


class CVProvider(Protocol):
    async def analyze(
        self,
        request: CVAnalyzeRequest,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> CVFourModalPayload: ...


def _invalid(message: str) -> CVProviderError:
    return CVProviderError(ErrorCode.INVALID_CV_PAYLOAD, message, retryable=False)


class HTTPExternalCVAdapter:
    """对接真实四模型 cv_service (:8100) 的异步提交与轮询适配器。"""

    def __init__(
        self,
        base_url: str,
        *,
        poll_interval_seconds: float = 0.5,
        timeout_seconds: float = 600.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.poll_interval_seconds = poll_interval_seconds
        self.timeout_seconds = timeout_seconds
        self.client = client

    async def analyze(
        self,
        request: CVAnalyzeRequest,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> CVFourModalPayload:
        try:
            async with asyncio.timeout(self.timeout_seconds):
                if self.client is not None:
                    return await self._analyze(self.client, request, on_progress)
                async with httpx.AsyncClient(
                    **httpx_client_kwargs(self.base_url, timeout=self.timeout_seconds)
                ) as client:
                    return await self._analyze(client, request, on_progress)
        except (TimeoutError, httpx.TransportError) as error:
            raise CVProviderError(
                ErrorCode.CV_UNAVAILABLE, "CV 推理服务不可用或超时", True
            ) from error
        except httpx.InvalidURL as error:
            raise _invalid("CV 服务 URL 配置无效") from error

    async def _analyze(
        self,
        client: httpx.AsyncClient,
        request: CVAnalyzeRequest,
        on_progress: ProgressCallback | None,
    ) -> CVFourModalPayload:
        response = await client.post(
            f"{self.base_url}/v1/analyze", json=request.model_dump(mode="json")
        )
        data = self._read(response)
        if response.status_code != 202:
            return self._payload(data, request.sport_type)

        job_id = data.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip() or job_id in {".", ".."}:
            raise _invalid("CV 服务未返回有效的 job_id")
        job_url = f"{self.base_url}/v1/jobs/{quote(job_id, safe='')}"
        last_progress = 0
        while True:
            await asyncio.sleep(self.poll_interval_seconds)
            response = await client.get(job_url)
            data = self._read(response)
            status = data.get("status")
            if isinstance(status, str) and status in SUCCESS_STATUSES:
                return self._payload(data.get("result", data), request.sport_type)
            if not isinstance(status, str) or status not in _PENDING:
                raise _invalid(f"未知的 CV 任务状态: {status}")
            progress = data.get("progress")
            if on_progress and type(progress) is int and last_progress < progress <= 100:
                await on_progress(progress)
                last_progress = progress

    @staticmethod
    def _read(response: httpx.Response) -> dict:
        status = response.status_code
        if status == 429:
            raise CVProviderError(ErrorCode.CV_RATE_LIMITED, "CV 服务限流", True)
        if status >= 500:
            raise CVProviderError(ErrorCode.CV_UNAVAILABLE, f"CV 服务 HTTP {status}", True)
        if status in {400, 415, 422}:
            raise CVProviderError(ErrorCode.INVALID_VIDEO, f"视频校验失败 HTTP {status}", False)
        if status not in {200, 202}:
            raise _invalid(f"非预期的 CV HTTP 状态码 {status}")
        try:
            data = response.json()
        except ValueError as error:
            raise _invalid("CV 返回不是合法 JSON") from error
        if not isinstance(data, dict):
            raise _invalid("CV 返回体必须是 JSON 对象")
        if data.get("status") == "failed":
            HTTPExternalCVAdapter._raise_job_failure(data)
        return data

    @staticmethod
    def _raise_job_failure(data: dict) -> None:
        try:
            code = ErrorCode(data.get("error_code"))
        except ValueError:
            code = ErrorCode.INVALID_CV_PAYLOAD
        if code not in _REMOTE_CV_ERRORS:
            code = ErrorCode.INVALID_CV_PAYLOAD
        message = data.get("error_message")
        if not isinstance(message, str) or not message.strip():
            message = "CV 推理任务失败"
        raise CVProviderError(code, message, is_error_retryable(code))

    @staticmethod
    def _payload(data: object, sport_type: str) -> CVFourModalPayload:
        try:
            payload = CVFourModalPayload.model_validate(data)
        except ValidationError as error:
            raise _invalid("CV 返回数据不符合四模态 Schema") from error
        if payload.status not in SUCCESS_STATUSES or payload.sport_type != sport_type:
            raise _invalid("CV 返回的状态或运动类型不匹配")
        return payload


# ---------------- 丰富的单打模拟 CV 提供方 ----------------
_FPS = 24
_RALLY_GAP_FRAMES = 144  # 6 秒间隔，确保稳定切分为独立回合
_RALLY_PLAY_FRAMES = 96
_RALLY_STRIDE = _RALLY_PLAY_FRAMES + _RALLY_GAP_FRAMES

# 6 个典型单打回合：覆盖 致胜球（杀球/吊球/网前）、下网失误、出界失误，且遵循羽毛球单打发球权 & 奇偶站位规则
# 归一化坐标：x∈[0,1] 左→右；y=0 近端底线，y=0.5 球网，y=1 远端底线
# 偶数分在右发球区：near 右区 x>0.5，far 右区（远端球员右手侧即画面左侧）x<0.5
_MOCK_RALLIES = [
    # 回合 1 (0-0): near 发球(偶->右区 x=0.68)，4 拍后 near 杀球落在 far 界内 (0.76, 0.82) -> near 得分 (1-0)
    {
        "server": "near",
        "serve_x": 0.68,
        "shots": [
            (8, "near", "serve", (0.68, 0.30)),
            (28, "far", "clear", (0.28, 0.85)),
            (50, "near", "drop", (0.35, 0.22)),
            (68, "far", "lift", (0.72, 0.58)),
            (84, "near", "smash", (0.55, 0.18)),
        ],
        "landing": (0.78, 0.80),  # far 界内 -> near 得分
    },
    # 回合 2 (1-0): near 发球(奇->左区 x=0.32)，near 网前球下网落在本方 (0.42, 0.44) -> far 得分 (1-1)
    {
        "server": "near",
        "serve_x": 0.32,
        "shots": [
            (8, "near", "serve", (0.32, 0.30)),
            (28, "far", "drop", (0.68, 0.78)),
            (52, "near", "net_shot", (0.42, 0.42)),
        ],
        "landing": (0.42, 0.46),  # 未过网，落回 near 本方 -> near 下网失分
    },
    # 回合 3 (1-1): far 发球(奇->far左区即画面右 x=0.68)，far 杀球落在 near 界内 (0.22, 0.18) -> far 得分 (1-2)
    {
        "server": "far",
        "serve_x": 0.68,
        "shots": [
            (8, "far", "serve", (0.68, 0.70)),
            (30, "near", "clear", (0.34, 0.18)),
            (54, "far", "drop", (0.72, 0.82)),
            (72, "near", "lift", (0.30, 0.42)),
            (86, "far", "smash", (0.64, 0.78)),
        ],
        "landing": (0.22, 0.18),  # near 界内 -> far 得分
    },
    # 回合 4 (1-2): far 发球(偶->far右区即画面左 x=0.32)，far 高远球出底线 (0.52, -0.08) -> near 得分 (2-2)
    {
        "server": "far",
        "serve_x": 0.32,
        "shots": [
            (8, "far", "serve", (0.32, 0.70)),
            (30, "near", "net_shot", (0.65, 0.40)),
            (52, "far", "lift", (0.60, 0.56)),
            (74, "near", "clear", (0.45, 0.15)),
            (86, "far", "clear", (0.50, 0.88)),
        ],
        "landing": (0.52, -0.08),  # near 底线外 -> far 出界失分
    },
    # 回合 5 (2-2): near 发球(偶->右区 x=0.68)，near 吊球落在 far 前场界内 (0.24, 0.60) -> near 得分 (3-2)
    {
        "server": "near",
        "serve_x": 0.68,
        "shots": [
            (8, "near", "serve", (0.68, 0.30)),
            (28, "far", "clear", (0.30, 0.86)),
            (52, "near", "clear", (0.70, 0.18)),
            (72, "far", "clear", (0.75, 0.84)),
            (86, "near", "drop", (0.62, 0.20)),
        ],
        "landing": (0.24, 0.60),  # far 前场界内 -> near 吊球致胜
    },
    # 回合 6 (3-2): near 发球(奇->左区 x=0.32)，near 杀球出右侧边线 (1.09, 0.74) -> far 得分 (3-3)
    {
        "server": "near",
        "serve_x": 0.32,
        "shots": [
            (8, "near", "serve", (0.32, 0.30)),
            (30, "far", "drive", (0.66, 0.68)),
            (52, "near", "drive", (0.38, 0.34)),
            (70, "far", "lift", (0.60, 0.64)),
            (84, "near", "smash", (0.58, 0.22)),
        ],
        "landing": (1.09, 0.74),  # 右侧边线外 -> near 出界失分
    },
]


def _point_at(anchors: list[tuple[int, float, float]], frame: int) -> list[float]:
    index = bisect_right([a[0] for a in anchors], frame)
    if index == 0:
        return [anchors[0][1], anchors[0][2]]
    if index == len(anchors):
        return [anchors[-1][1], anchors[-1][2]]
    left, right = anchors[index - 1], anchors[index]
    frac = (frame - left[0]) / max(1, right[0] - left[0])
    return [left[1] + (right[1] - left[1]) * frac, left[2] + (right[2] - left[2]) * frac]


def _pixel(point: list[float]) -> list[float]:
    x, y = point
    return [(240 + 800 * x + 320 * y) / (1 + 0.5 * y), (630 - 285 * y) / (1 + 0.5 * y)]


def _skeleton(foot: list[float], depth: float, lift: float, frame: int) -> list[list[float]]:
    x, y = foot
    scale = 1 - 0.45 * max(0.0, min(1.0, depth))
    gait = 4 * sin(frame / 2)
    joints = (
        (0, -148), (-4, -152), (4, -152), (-9, -149), (9, -149),
        (-18, -124), (18, -124), (-24, -93), (32, -109 - lift / 2),
        (-28, -78), (44, -91 - lift), (-12, -75), (12, -75),
        (-14, -40 + gait), (14, -40 - gait), (-13, gait), (13, -gait),
    )
    return [[x + dx * scale, y + dy * scale, 0.98] for dx, dy in joints]


class MockCVProvider:
    """高拟真单打模拟 CV 提供方：支持进度推送、手动标角验证、6 回合含致胜/下网/出界场景。"""

    async def analyze(
        self,
        request: CVAnalyzeRequest,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> CVFourModalPayload:
        keypoints: dict[str, list[float]] | None = None
        if (corners := request.options.get("manual_court_corners")) is not None:
            try:
                keypoints = ManualCourtCorners.model_validate(corners).model_dump(exclude_none=True)
            except ValidationError as error:
                raise CVProviderError(
                    ErrorCode.INVALID_VIDEO, f"手动标角参数非法: {error}", False
                ) from error

        if request.sport_type != "badminton_singles":
            raise CVProviderError(ErrorCode.UNSUPPORTED_SPORT, "当前仅支持羽毛球单打(badminton_singles)", False)

        mode = str(request.options.get("simulate_mode", Path(request.video_path).stem.lower()))
        if mode == "retryable_error":
            raise CVProviderError(ErrorCode.CV_UNAVAILABLE, "模拟 CV 服务暂不可用", True)
        if mode == "non_retryable_error":
            raise CVProviderError(ErrorCode.INVALID_VIDEO, "模拟 CV 校验视频失败", False)

        for prog in (20, 45, 75, 95):
            await asyncio.sleep(0.08 if mode != "slow_progress" else 0.25)
            if on_progress is not None:
                await on_progress(prog)

        return self._build_payload(request.sport_type, keypoints)

    @staticmethod
    def _build_payload(sport_type: str, keypoints: dict[str, list[float]] | None = None) -> CVFourModalPayload:
        dims = get_sport_profile(sport_type).court
        width, length = dims.singles_width_m, dims.length_m
        homography = [
            [600 * width / 800, 200 * width / 800, -270000 * width / 800],
            [0.0, -length, 630 * length],
            [0.0, 0.5, 285.0],
        ]
        poses: list[PlayerPoseFrame] = []
        trajectory: list[BallTrajectoryFrame] = []
        events: list[StrokeEvent] = []

        for r_idx, spec in enumerate(_MOCK_RALLIES):
            offset = r_idx * _RALLY_STRIDE
            shots = spec["shots"]
            last_shot_frame = shots[-1][0]
            landing_frame = min(_RALLY_PLAY_FRAMES - 2, last_shot_frame + 10)
            landing = spec["landing"]

            near_anchors: list[tuple[int, float, float]] = [(0, spec["serve_x"] if spec["server"] == "near" else 0.50, 0.28)]
            far_anchors: list[tuple[int, float, float]] = [(0, spec["serve_x"] if spec["server"] == "far" else 0.50, 0.72)]
            ball_anchors: list[tuple[int, float, float]] = []
            shot_map: dict[int, tuple[str, str]] = {}

            for f_local, side, stype, pos in shots:
                shot_map[f_local] = (side, stype)
                ball_anchors.append((f_local, pos[0], pos[1]))
                if side == "near":
                    near_anchors.append((f_local, pos[0], pos[1]))
                else:
                    far_anchors.append((f_local, pos[0], pos[1]))

            ball_anchors.append((landing_frame, landing[0], landing[1]))
            near_anchors.append((_RALLY_PLAY_FRAMES - 1, 0.50, 0.26))
            far_anchors.append((_RALLY_PLAY_FRAMES - 1, 0.50, 0.74))

            for f_local in range(_RALLY_STRIDE):
                frame_idx = offset + f_local
                ts = frame_idx / _FPS

                if f_local < _RALLY_PLAY_FRAMES:
                    near_pt = _point_at(near_anchors, f_local)
                    far_pt = _point_at(far_anchors, f_local)
                    active_shot = shot_map.get(f_local)

                    for pid, pt in (("near", near_pt), ("far", far_pt)):
                        stroke = active_shot[1] if (active_shot and active_shot[0] == pid) else None
                        lift = {"serve": -8, "clear": 66, "drop": 44, "smash": 85, "drive": 18, "net_shot": -5, "lift": -10}.get(stroke, 0)
                        foot = _pixel(pt)
                        poses.append(
                            PlayerPoseFrame(
                                frame_idx=frame_idx,
                                timestamp_sec=ts,
                                player_id=pid,
                                keypoints=_skeleton(foot, pt[1], lift, frame_idx),
                                foot_px=foot,
                                court_xy_norm=pt,
                            )
                        )
                        if stroke is not None:
                            events.append(
                                StrokeEvent(
                                    event_id=f"stroke-{len(events) + 1}",
                                    frame_idx=frame_idx,
                                    timestamp_sec=ts,
                                    player_id=pid,
                                    stroke_type=stroke,
                                    hand_side="right",
                                    confidence=0.96,
                                )
                            )

                    visible = shots[0][0] <= f_local <= landing_frame
                    b_pt = _point_at(ball_anchors, f_local) if visible else None
                    trajectory.append(
                        BallTrajectoryFrame(
                            frame_idx=frame_idx,
                            timestamp_sec=ts,
                            visible=visible,
                            confidence=0.95 if visible else 0.0,
                            pixel_xy=_pixel(b_pt) if b_pt else None,
                            court_xy_norm=b_pt,
                        )
                    )
                else:
                    # 回合间歇帧（球不可见）
                    trajectory.append(
                        BallTrajectoryFrame(
                            frame_idx=frame_idx,
                            timestamp_sec=ts,
                            visible=False,
                            confidence=0.0,
                            pixel_xy=None,
                            court_xy_norm=None,
                        )
                    )

        total_frames = len(_MOCK_RALLIES) * _RALLY_STRIDE
        return CVFourModalPayload(
            status="completed",
            sport_type=sport_type,
            video_meta=VideoMeta(fps=_FPS, total_frames=total_frames, width=1280, height=720),
            court=CourtData(
                court_standard="badminton_singles",
                width_m=width,
                length_m=length,
                homography_matrix=homography,
                keypoints_px=keypoints
                if keypoints is not None
                else {
                    "near_left": _pixel([0.0, 0.0]),
                    "near_right": _pixel([1.0, 0.0]),
                    "far_left": _pixel([0.0, 1.0]),
                    "far_right": _pixel([1.0, 1.0]),
                },
            ),
            player_poses=poses,
            ball_trajectory=trajectory,
            stroke_events=events,
        )


def create_cv_provider(provider_name: str | None = None) -> CVProvider:
    mode = (provider_name or str(config_manager.get("cv.provider", "mock"))).strip().lower()
    if mode == "http":
        return HTTPExternalCVAdapter(
            base_url=str(config_manager.get("cv.base-url", "http://127.0.0.1:8100")),
            poll_interval_seconds=config_manager.get_float("cv.poll-interval-seconds", 0.5),
            timeout_seconds=config_manager.get_float("cv.timeout-seconds", 600.0),
        )
    return MockCVProvider()
