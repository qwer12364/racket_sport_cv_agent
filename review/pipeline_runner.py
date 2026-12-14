"""
羽毛球单打异步复盘流水线：
视频校验 -> CV 推理（Mock 或 HTTP :8100） -> 8 类指标统计 -> 得失分推断 + BWF 校验
-> 逐帧回放落本地 JSON -> DeepSeek 生成结构化报告 -> 事务写入 MySQL。
"""

import hashlib
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from common import ErrorCode, TaskStatusEnum, is_error_retryable
from config import config_manager, logger
from review.analytics_engine import analyze_payload
from review.cv_providers import CVProvider, CVProviderError, create_cv_provider
from review.rally_outcome import infer_rally_outcomes
from review.summarizer import MatchSummarizer
from shared.cv_contract.schemas import CVAnalyzeRequest
from shared.db.repository import BadmintonRepository
from shared.db.session import get_session_factory
from util import JsonUtil, get_project_root

StageCallback = Callable[[str, int, str], Awaitable[None]]

_ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def compute_file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_local_video(video_path: Path) -> None:
    if not video_path.exists() or not video_path.is_file():
        raise CVProviderError(ErrorCode.VIDEO_NOT_FOUND, f"视频文件不存在: {video_path}", False)
    if video_path.stat().st_size == 0:
        raise CVProviderError(ErrorCode.INVALID_VIDEO, "视频文件为空", False)
    if video_path.suffix.lower() not in _ALLOWED_EXTENSIONS:
        raise CVProviderError(
            ErrorCode.INVALID_VIDEO,
            f"不支持的视频格式 {video_path.suffix}，请上传 mp4/mov/avi/mkv/webm",
            False,
        )


class MatchReviewPipelineRunner:
    def __init__(
        self,
        *,
        cv_provider: CVProvider | None = None,
        summarizer: MatchSummarizer | None = None,
        session_factory=None,
    ):
        self.cv_provider = cv_provider or create_cv_provider()
        self.summarizer = summarizer or MatchSummarizer()
        self.session_factory = session_factory or get_session_factory()

    async def run(
        self,
        *,
        analysis_id: str,
        a2a_task_id: str,
        user_id: str,
        video_path: str,
        user_side: str = "near",
        sport_type: str = "badminton_singles",
        options: dict[str, Any] | None = None,
        on_stage: StageCallback | None = None,
    ) -> dict[str, Any]:
        async def emit(status: str, progress: int, msg: str) -> None:
            with self.session_factory() as session:
                BadmintonRepository(session).update_task_status(
                    analysis_id, status=status, progress=progress, stage_message=msg
                )
            if on_stage is not None:
                await on_stage(status, progress, msg)

        try:
            await emit(TaskStatusEnum.PREPROCESSING.value, 10, "校验视频文件与场地参数")
            vpath = Path(video_path)
            validate_local_video(vpath)

            await emit(TaskStatusEnum.ANALYZING.value, 20, "正在调用 CV 模型识别球场、姿态、轨迹与击球")

            async def on_cv_progress(p: int) -> None:
                mapped = 20 + int(p * 0.55)  # 20 -> 75
                await emit(TaskStatusEnum.ANALYZING.value, mapped, f"CV 四模态推理进行中 ({p}%)")

            cv_request = CVAnalyzeRequest(
                task_id=a2a_task_id,
                match_id=analysis_id,
                sport_type=sport_type,
                video_path=str(vpath),
                options=options or {},
            )
            payload = await self.cv_provider.analyze(cv_request, on_progress=on_cv_progress)

            await emit(TaskStatusEnum.SUMMARIZING.value, 80, "正在计算 8 类技战术统计与得失分推断")
            analytics = analyze_payload(payload)
            outcomes = infer_rally_outcomes(payload)

            # 将逐帧回放数据单独写入本地 JSON，不塞入 MySQL 主表和 LLM
            replays_dir = get_project_root() / str(config_manager.get("storage.replays-dir", "storage/replays"))
            replays_dir.mkdir(parents=True, exist_ok=True)
            replay_file = replays_dir / f"{analysis_id}.json"
            replay_payload = {
                "video_meta": payload.video_meta.model_dump(mode="json"),
                "court": payload.court.model_dump(mode="json"),
                "replay_frames": [f.model_dump(mode="json") for f in analytics.replay_frames],
            }
            replay_file.write_text(JsonUtil.to_str(replay_payload), encoding="utf-8")

            await emit(TaskStatusEnum.SUMMARIZING.value, 90, "正在结合单打统计与 B3 模板生成复盘报告")
            with self.session_factory() as session:
                profile = BadmintonRepository(session).get_or_create_profile(user_id)
                profile_dict = {
                    "skill_level": profile.skill_level,
                    "play_style": profile.play_style,
                    "training_goal": profile.training_goal,
                }

            report_bundle = await self.summarizer.generate_report(
                analytics, outcomes, user_side=user_side, user_profile=profile_dict
            )

            metrics_no_replay = analytics.model_dump(mode="json", exclude={"replay_frames"})
            with self.session_factory() as session:
                BadmintonRepository(session).save_analysis_bundle(
                    analysis_id=analysis_id,
                    user_side=user_side,
                    video_meta=payload.video_meta.model_dump(mode="json"),
                    court=payload.court.model_dump(mode="json"),
                    metrics=metrics_no_replay,
                    rally_outcomes=outcomes.model_dump(mode="json"),
                    replay_file_path=str(replay_file),
                    title=report_bundle["title"],
                    summary_markdown=report_bundle["summary_markdown"],
                    report_json=report_bundle["report_json"],
                    weakness_tags=report_bundle["weakness_tags"],
                    strength_tags=report_bundle["strength_tags"],
                )

            if on_stage is not None:
                await on_stage(TaskStatusEnum.COMPLETED.value, 100, "复盘报告生成完成")

            return {
                "analysis_id": analysis_id,
                "status": "completed",
                "title": report_bundle["title"],
                "summary_markdown": report_bundle["summary_markdown"],
                "report_json": report_bundle["report_json"],
                "strength_tags": report_bundle["strength_tags"],
                "weakness_tags": report_bundle["weakness_tags"],
                "rally_outcomes": outcomes.model_dump(mode="json"),
            }

        except CVProviderError as exc:
            logger.error(f"复盘流水线失败 [{analysis_id}]: {exc.error_code} - {exc.message}")
            with self.session_factory() as session:
                BadmintonRepository(session).update_task_status(
                    analysis_id,
                    status=TaskStatusEnum.FAILED.value,
                    stage_message=f"分析失败: {exc.message}",
                    error_code=exc.error_code.value,
                    error_message=exc.message,
                    retryable=exc.retryable,
                )
            raise
        except Exception as exc:
            logger.exception(f"复盘流水线异常 [{analysis_id}]")
            with self.session_factory() as session:
                BadmintonRepository(session).update_task_status(
                    analysis_id,
                    status=TaskStatusEnum.FAILED.value,
                    stage_message=f"系统异常: {exc}",
                    error_code=ErrorCode.INTERNAL_ERROR.value,
                    error_message=str(exc),
                    retryable=is_error_retryable(ErrorCode.INTERNAL_ERROR),
                )
            raise
