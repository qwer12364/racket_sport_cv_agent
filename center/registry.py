"""
A2A AgentCard 注册表：
负责维护已注册的 A2A 智能体端点（CoordinatorAgent :3601, BadmintonReviewAgent :3602，未来可无缝注册 Training/Gear/VenueAgent），
支持动态拉取 /.well-known/agent.json 展示在线状态与技能清单。
"""

from typing import Any

from a2a.client import A2ACardResolver
import httpx

from config import config_manager
from util.HttpClientUtil import httpx_client_kwargs


class AgentCardRegistry:
    def __init__(self) -> None:
        self._endpoints: dict[str, dict[str, Any]] = {}
        self._load_defaults()

    def _load_defaults(self) -> None:
        for app_key in ("coordinator", "review"):
            host = str(config_manager.get(f"app.{app_key}.card.host", "127.0.0.1"))
            port = config_manager.get_int(f"app.{app_key}.port", 3601 if app_key == "coordinator" else 3602)
            self._endpoints[app_key] = {
                "key": app_key,
                "name": str(config_manager.get(f"app.{app_key}.card.name", app_key)),
                "description": str(config_manager.get(f"app.{app_key}.card.description", "")),
                "url": f"http://{host}:{port}",
                "skills": config_manager.get(f"app.{app_key}.skills", []) or [],
            }

    def get_url(self, key: str) -> str:
        return self._endpoints[key]["url"]

    async def discover_all(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for key, info in self._endpoints.items():
            url = info["url"]
            entry = {
                "key": key,
                "name": info["name"],
                "description": info["description"],
                "url": url,
                "online": False,
                "skills": info["skills"],
            }
            try:
                async with httpx.AsyncClient(**httpx_client_kwargs(url, timeout=3.0)) as client:
                    resolver = A2ACardResolver(httpx_client=client, base_url=url)
                    card = await resolver.get_agent_card()
                    entry["online"] = True
                    entry["name"] = card.name
                    entry["description"] = card.description
                    entry["version"] = card.version
                    entry["skills"] = [
                        {
                            "id": s.id,
                            "name": s.name,
                            "description": s.description,
                            "tags": list(s.tags),
                        }
                        for s in card.skills
                    ]
            except Exception:
                entry["online"] = False
            results.append(entry)
        return results
