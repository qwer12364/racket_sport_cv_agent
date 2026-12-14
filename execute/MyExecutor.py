"""
A2A 通用流式执行器（适配 a2a-sdk 1.4.1，升级自 agent_center_a2a/execute/MyExecutor.py）：
- 修复重复定义 cancel 与硬编码工具解析问题
- 流式推送 TextPart 增量，并通过 DataPart Artifact 输出 gear_cards / venue_cards / report_card
"""

from typing import Any

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue

from agent.BaseAgent import BaseAgent
from shared.a2a_utils import (
    TaskState,
    build_status_event,
    new_data_artifact_update_event,
    new_text_artifact_update_event,
    struct_to_dict,
)
from util import JsonUtil


def _extract_cards_from_tool(tool_name: str, raw_content: str) -> list[dict[str, Any]]:
    try:
        data = JsonUtil.to_obj(raw_content)
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    cards: list[dict[str, Any]] = []
    if data.get("card_type") in {"gear_cards", "venue_cards", "report_card"}:
        cards.append(data)
    elif tool_name == "query_badminton_gear" and isinstance(data.get("items"), list):
        cards.append({"card_type": "gear_cards", "title": "推荐羽毛球装备", "items": data["items"]})
    elif tool_name == "search_nearby_badminton_venues" and isinstance(data.get("items"), list):
        cards.append(
            {
                "card_type": "venue_cards",
                "title": "附近羽毛球馆",
                "provider": data.get("provider", "mock"),
                "items": data["items"],
            }
        )
    return cards


class MyExecutor(AgentExecutor):
    def __init__(self, agent: BaseAgent):
        self.agent = agent

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        if not context.message:
            raise ValueError("No message provided")

        task_id = context.task_id or ""
        context_id = context.context_id or ""
        cards: list[dict[str, Any]] = []

        async for event in self.agent.execute(context.message):
            if event.get("tool", False):
                raw_content = str(event.get("content") or "")
                cards.extend(_extract_cards_from_tool(str(event.get("name") or ""), raw_content))
            elif event.get("card"):
                cards.append(event["card"])
            else:
                text = event.get("content")
                if text:
                    await event_queue.enqueue_event(
                        new_text_artifact_update_event(
                            task_id=task_id,
                            context_id=context_id,
                            name="current_result",
                            text=str(text),
                            append=True,
                        )
                    )
            if event.get("done"):
                break

        if cards:
            await event_queue.enqueue_event(
                new_data_artifact_update_event(
                    task_id=task_id,
                    context_id=context_id,
                    name="structured_cards",
                    data={"cards": cards},
                    last_chunk=True,
                )
            )

        msg_meta = struct_to_dict(getattr(context.message, "metadata", None))
        metadata: dict[str, Any] = {"request_id": msg_meta.get("request_id", "")}
        if cards:
            metadata["cards"] = cards

        await event_queue.enqueue_event(
            build_status_event(
                task_id=task_id,
                context_id=context_id,
                state=TaskState.TASK_STATE_COMPLETED,
                metadata=metadata,
            )
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await event_queue.enqueue_event(
            build_status_event(
                task_id=context.task_id or "",
                context_id=context.context_id or "",
                state=TaskState.TASK_STATE_CANCELED,
            )
        )
