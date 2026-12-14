from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolContext:
    """跨工具传递的统一运行时上下文（升级自 agent_center_a2a）。"""

    user_id: str = "default_user"
    session_id: str = ""
    analysis_id: str | None = None
    request_id: str = ""
    location: dict[str, Any] = field(default_factory=dict)
    user_profile: dict[str, Any] = field(default_factory=dict)
