"""
CoordinatorAgent → BadmintonReviewAgent (:3602) 标准 A2A 1.4.1 客户端委派。
"""

from uuid import uuid4

from a2a.client import ClientConfig, create_client
from a2a.types import SendMessageRequest
import httpx

from agent.ReviewAgent import BadmintonReviewAgent, get_review_agent
from config import config_manager, logger
from shared.a2a_utils import build_user_message, parse_stream_response
from util.HttpClientUtil import httpx_client_kwargs


async def call_review_agent_a2a(
    *,
    question: str,
    analysis_id: str | None,
    user_id: str = "default_user",
    session_id: str = "",
    request_id: str = "",
    review_agent_url: str | None = None,
    fallback_agent: BadmintonReviewAgent | None = None,
) -> str:
    host = str(config_manager.get("app.review.card.host", "127.0.0.1"))
    port = config_manager.get_int("app.review.port", 3602)
    base_url = (review_agent_url or f"http://{host}:{port}").rstrip("/")

    message = build_user_message(
        question,
        metadata={
            "skill": "answer_match_question",
            "analysis_id": analysis_id,
            "user_id": user_id,
            "session_id": session_id,
            "request_id": request_id or str(uuid4()),
        },
    )

    try:
        async with httpx.AsyncClient(**httpx_client_kwargs(base_url, timeout=60.0)) as http_client:
            client = await create_client(
                base_url,
                client_config=ClientConfig(streaming=True, httpx_client=http_client),
            )
            pieces: list[str] = []
            async for chunk in client.send_message(SendMessageRequest(message=message)):
                parsed = parse_stream_response(chunk)
                if parsed.get("text"):
                    pieces.append(parsed["text"])
            if pieces:
                return "".join(pieces)
    except Exception as exc:
        logger.debug(f"A2A 远程调用 ReviewAgent ({base_url}) 失败，使用本地回退: {exc}")

    agent = fallback_agent or get_review_agent()
    pieces = []
    async for ev in agent.execute(message):
        if not ev.get("tool") and ev.get("content"):
            pieces.append(str(ev["content"]))
        if ev.get("done"):
            break
    return "".join(pieces) or "未能获取到本场比赛的复盘解读。"
