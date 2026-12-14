"""
专用于 BadmintonReviewAgent 的双 Skill A2A 执行器（适配 a2a-sdk 1.4.1）。
"""

from uuid import uuid4

from a2a.server.agent_execution import RequestContext
from a2a.server.events import EventQueue

from agent.ReviewAgent import BadmintonReviewAgent
from execute.MyExecutor import MyExecutor
from shared.a2a_utils import (
    TaskState,
    build_status_event,
    new_data_artifact_update_event,
    new_text_artifact_update_event,
    struct_to_dict,
)
from shared.db.repository import BadmintonRepository


class ReviewExecutor(MyExecutor):
    def __init__(self, agent: BadmintonReviewAgent):
        super().__init__(agent)
        self.review_agent = agent

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        if not context.message:
            raise ValueError("No message provided")

        meta = struct_to_dict(getattr(context.message, "metadata", None))
        if meta.get("skill") == "analyze_match_video" or meta.get("video_path"):
            await self._execute_video_analysis(context, event_queue, meta)
            return

        await super().execute(context, event_queue)

    async def _execute_video_analysis(
        self, context: RequestContext, event_queue: EventQueue, meta: dict
    ) -> None:
        task_id = context.task_id or str(uuid4())
        context_id = context.context_id or str(uuid4())
        analysis_id = str(meta.get("analysis_id") or uuid4().hex[:16])
        user_id = str(meta.get("user_id") or "default_user")
        user_side = str(meta.get("user_side") or "near")
        sport_type = str(meta.get("sport_type") or "badminton_singles")
        video_path = str(meta.get("video_path") or "")
        options = meta.get("options") if isinstance(meta.get("options"), dict) else {}

        with self.review_agent.session_factory() as session:
            repo = BadmintonRepository(session)
            if repo.get_task(analysis_id) is None:
                repo.create_match_task(
                    analysis_id=analysis_id,
                    a2a_task_id=task_id,
                    user_id=user_id,
                    video_path=video_path,
                    video_filename=str(meta.get("video_filename") or ""),
                    video_md5=str(meta.get("video_md5") or ""),
                    user_side=user_side,
                    sport_type=sport_type,
                    options=options,
                )

        async def on_stage(status_str: str, progress: int, stage_msg: str) -> None:
            if status_str == "completed":
                return
            await event_queue.enqueue_event(
                build_status_event(
                    task_id=task_id,
                    context_id=context_id,
                    state=TaskState.TASK_STATE_WORKING,
                    metadata={
                        "analysis_id": analysis_id,
                        "stage": status_str,
                        "progress": progress,
                        "message": stage_msg,
                    },
                )
            )

        try:
            result = await self.review_agent.run_video_analysis(
                analysis_id=analysis_id,
                a2a_task_id=task_id,
                user_id=user_id,
                video_path=video_path,
                user_side=user_side,
                sport_type=sport_type,
                options=options,
                on_stage=on_stage,
            )

            await event_queue.enqueue_event(
                new_text_artifact_update_event(
                    task_id=task_id,
                    context_id=context_id,
                    name="review_report_markdown",
                    text=result["summary_markdown"],
                    last_chunk=True,
                )
            )
            await event_queue.enqueue_event(
                new_data_artifact_update_event(
                    task_id=task_id,
                    context_id=context_id,
                    name="review_report_data",
                    data=result,
                    last_chunk=True,
                )
            )
            await event_queue.enqueue_event(
                build_status_event(
                    task_id=task_id,
                    context_id=context_id,
                    state=TaskState.TASK_STATE_COMPLETED,
                    metadata={"analysis_id": analysis_id, "progress": 100, "stage": "completed"},
                )
            )
        except Exception as exc:
            await event_queue.enqueue_event(
                build_status_event(
                    task_id=task_id,
                    context_id=context_id,
                    state=TaskState.TASK_STATE_FAILED,
                    metadata={"analysis_id": analysis_id, "error_message": str(exc)},
                )
            )
