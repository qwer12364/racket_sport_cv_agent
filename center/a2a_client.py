"""
AgentCenter 对下游 A2A 智能体的统一调用客户端（适配 a2a-sdk 1.4.1）。
"""

from collections.abc import AsyncIterable
from typing import Any

from a2a.client import ClientConfig, create_client
from a2a.types import SendMessageRequest
import httpx

from agent.CoordinatorAgent import BadmintonCoordinatorAgent
from agent.ReviewAgent import BadmintonReviewAgent
from center.registry import AgentCardRegistry
from config import logger
from shared.a2a_utils import build_user_message, parse_stream_response
from util.HttpClientUtil import httpx_client_kwargs


class CenterA2AClient:
    def __init__(
        self,
        registry: AgentCardRegistry,
        *,
        session_factory=None,
        prefer_inprocess: bool = False,
    ):
        self.registry = registry
        self.session_factory = session_factory
        self.prefer_inprocess = prefer_inprocess

    async def dispatch_video_review(
        self,
        *,
        analysis_id: str,
        a2a_task_id: str,
        user_id: str,
        video_path: str,
        video_filename: str,
        video_md5: str,
        user_side: str,
        sport_type: str,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        review_url = self.registry.get_url("review")
        if not self.prefer_inprocess:
            try:
                message = build_user_message(
                    f"请分析羽毛球单打视频 {video_filename} 并生成复盘报告",
                    metadata={
                        "skill": "analyze_match_video",
                        "analysis_id": analysis_id,
                        "a2a_task_id": a2a_task_id,
                        "user_id": user_id,
                        "video_path": video_path,
                        "video_filename": video_filename,
                        "video_md5": video_md5,
                        "user_side": user_side,
                        "sport_type": sport_type,
                        "options": options,
                    },
                )
                async with httpx.AsyncClient(**httpx_client_kwargs(review_url, timeout=660.0)) as http_client:
                    client = await create_client(
                        review_url,
                        client_config=ClientConfig(streaming=True, httpx_client=http_client),
                    )
                    report_data: dict[str, Any] = {}
                    async for ev in client.send_message(SendMessageRequest(message=message)):
                        parsed = parse_stream_response(ev)
                        if parsed.get("report_data"):
                            report_data = parsed["report_data"]
                    return report_data
            except Exception as exc:
                logger.warning(f"A2A 远程调用 ReviewAgent ({review_url}) 失败，切换本地执行器: {exc}")

        agent = BadmintonReviewAgent(session_factory=self.session_factory)
        return await agent.run_video_analysis(
            analysis_id=analysis_id,
            a2a_task_id=a2a_task_id,
            user_id=user_id,
            video_path=video_path,
            user_side=user_side,
            sport_type=sport_type,
            options=options,
        )

    async def stream_chat_via_coordinator(
        self,
        *,
        user_text: str,
        user_id: str,
        session_id: str,
        analysis_id: str | None,
        location: dict[str, Any],
        user_profile: dict[str, Any],
        history: list[dict[str, Any]],
        request_id: str,
    ) -> AsyncIterable[dict[str, Any]]:
        coord_url = self.registry.get_url("coordinator")
        message = build_user_message(
            user_text,
            metadata={
                "user_id": user_id,
                "session_id": session_id,
                "analysis_id": analysis_id,
                "location": location,
                "user_profile": user_profile,
                "history": history,
                "request_id": request_id,
            },
        )

        if not self.prefer_inprocess:
            try:
                async with httpx.AsyncClient(**httpx_client_kwargs(coord_url, timeout=90.0)) as http_client:
                    client = await create_client(
                        coord_url,
                        client_config=ClientConfig(streaming=True, httpx_client=http_client),
                    )
                    yielded_any = False
                    async for ev in client.send_message(SendMessageRequest(message=message)):
                        parsed = parse_stream_response(ev)
                        if parsed.get("text"):
                            yielded_any = True
                            yield {"type": "delta", "content": parsed["text"]}
                        if parsed.get("cards"):
                            yielded_any = True
                            yield {"type": "cards", "cards": parsed["cards"]}
                    if yielded_any:
                        yield {"type": "done"}
                        return
            except Exception as exc:
                logger.warning(f"A2A 远程调用 CoordinatorAgent ({coord_url}) 失败，切换本地执行器: {exc}")

        agent = BadmintonCoordinatorAgent(session_factory=self.session_factory)
        from execute.MyExecutor import _extract_cards_from_tool

        cards: list[dict[str, Any]] = []
        async for ev in agent.execute(message):
            if ev.get("tool"):
                cards.extend(_extract_cards_from_tool(str(ev.get("name") or ""), str(ev.get("content") or "")))
            elif ev.get("card"):
                cards.append(ev["card"])
            elif ev.get("content"):
                yield {"type": "delta", "content": str(ev["content"])}
            if ev.get("done"):
                break
        if cards:
            yield {"type": "cards", "cards": cards}
        yield {"type": "done"}
