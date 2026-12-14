"""
A2A SDK 1.4.1 (Protobuf) 通用辅助函数，屏蔽 Protobuf Struct 与事件解析细节。
"""

from typing import Any
from uuid import uuid4

from a2a.helpers.proto_helpers import (
    MessageToDict,
    ParseDict,
    get_data_parts,
    get_message_text,
    new_data_artifact_update_event,
    new_text_artifact_update_event,
    new_text_part,
    struct_pb2,
)
from a2a.types import Message, Role, StreamResponse, TaskState, TaskStatus, TaskStatusUpdateEvent


def dict_to_struct(data: dict[str, Any] | None) -> struct_pb2.Struct:
    s = struct_pb2.Struct()
    if data:
        ParseDict(data, s)
    return s


def struct_to_dict(struct_obj: Any) -> dict[str, Any]:
    if struct_obj is None:
        return {}
    if isinstance(struct_obj, dict):
        return struct_obj
    try:
        return MessageToDict(struct_obj)
    except Exception:
        return {}


def build_user_message(text: str, metadata: dict[str, Any] | None = None) -> Message:
    msg = Message(
        message_id=str(uuid4()),
        role=Role.ROLE_USER,
        parts=[new_text_part(text)],
    )
    if metadata:
        msg.metadata.CopyFrom(dict_to_struct(metadata))
    return msg


def build_status_event(
    *,
    task_id: str,
    context_id: str,
    state: int,
    metadata: dict[str, Any] | None = None,
) -> TaskStatusUpdateEvent:
    ev = TaskStatusUpdateEvent(
        task_id=task_id,
        context_id=context_id,
        status=TaskStatus(state=state),
    )
    if metadata:
        ev.metadata.CopyFrom(dict_to_struct(metadata))
    return ev


def parse_stream_response(resp: StreamResponse) -> dict[str, Any]:
    """统一提取 A2A v1.0 StreamResponse 中的文本增量、DataPart 卡片与任务状态。"""
    out: dict[str, Any] = {}
    which = resp.WhichOneof("payload")
    if which == "artifact_update":
        art = resp.artifact_update.artifact
        texts = [p.text for p in art.parts if p.HasField("text") and p.text]
        if texts:
            out["text"] = "".join(texts)
        data_items = get_data_parts(list(art.parts))
        cards: list[dict[str, Any]] = []
        for item in data_items:
            if isinstance(item, dict):
                if isinstance(item.get("cards"), list):
                    cards.extend(item["cards"])
                elif item.get("analysis_id"):
                    out["report_data"] = item
        if cards:
            out["cards"] = cards
    elif which == "status_update":
        su = resp.status_update
        out["state"] = su.status.state
        out["metadata"] = struct_to_dict(su.metadata)
    elif which == "message":
        text = get_message_text(resp.message)
        if text:
            out["text"] = text
    elif which == "task":
        out["state"] = resp.task.status.state
    return out


__all__ = [
    "TaskState",
    "Role",
    "get_message_text",
    "new_text_artifact_update_event",
    "new_data_artifact_update_event",
    "dict_to_struct",
    "struct_to_dict",
    "build_user_message",
    "build_status_event",
    "parse_stream_response",
]
