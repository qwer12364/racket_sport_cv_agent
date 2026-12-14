"""
A2A FastAPI 应用基类（适配 a2a-sdk 1.4.1，延续 agent_center_a2a/app/BaseApp.py 分层风格）：
- 修复原模板 port() 拼写错误与 server() 漏 return 问题
- 同时挂载 /.well-known/agent-card.json 与 /.well-known/agent.json（兼容旧客户端）
"""

from abc import ABC, abstractmethod

from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from fastapi import FastAPI

from config import config_manager


class _A2AAppWrapper:
    """兼容 main.py 的 app.server().build() 调用约定。"""

    def __init__(self, fastapi_app: FastAPI):
        self._app = fastapi_app

    def build(self) -> FastAPI:
        return self._app


class BaseApp(ABC):
    @abstractmethod
    def app_type(self) -> str:
        pass

    @abstractmethod
    def agent_executor(self) -> AgentExecutor:
        pass

    def host(self) -> str:
        return str(config_manager.get(f"app.{self.app_type()}.card.host", "127.0.0.1"))

    def port(self) -> int:
        return config_manager.get_int(f"app.{self.app_type()}.port", 3601)

    def endpoint_url(self) -> str:
        return f"http://{self.host()}:{self.port()}/"

    def agent_card(self) -> AgentCard:
        app_type = self.app_type()
        skills_cfg = config_manager.get(f"app.{app_type}.skills", []) or []
        skills = [
            AgentSkill(
                id=str(s["id"]),
                name=str(s["name"]),
                description=str(s["description"]),
                tags=list(s.get("tags") or []),
                examples=list(s.get("examples") or []),
            )
            for s in skills_cfg
        ]
        return AgentCard(
            name=str(config_manager.get(f"app.{app_type}.card.name", app_type)),
            description=str(config_manager.get(f"app.{app_type}.card.description", "")),
            version=str(config_manager.get(f"app.{app_type}.card.version", "1.0.0")),
            supported_interfaces=[
                AgentInterface(
                    url=self.endpoint_url(),
                    protocol_binding="JSONRPC",
                    protocol_version="1.0",
                )
            ],
            default_input_modes=["text/plain"],
            default_output_modes=["text/plain", "application/json"],
            capabilities=AgentCapabilities(streaming=True),
            skills=skills,
        )

    def http_handler(self, card: AgentCard | None = None) -> DefaultRequestHandler:
        return DefaultRequestHandler(
            agent_executor=self.agent_executor(),
            task_store=InMemoryTaskStore(),
            agent_card=card or self.agent_card(),
        )

    def server(self) -> _A2AAppWrapper:
        card = self.agent_card()
        handler = self.http_handler(card)
        fastapi_app = FastAPI(title=card.name, version=card.version)
        card_routes = create_agent_card_routes(card, card_url="/.well-known/agent-card.json") + create_agent_card_routes(
            card, card_url="/.well-known/agent.json"
        )
        rpc_routes = create_jsonrpc_routes(handler, rpc_url="/", enable_v0_3_compat=True)
        add_a2a_routes_to_fastapi(fastapi_app, agent_card_routes=card_routes, jsonrpc_routes=rpc_routes)

        @fastapi_app.get("/health")
        async def health() -> dict[str, str]:
            return {"status": "ok", "agent": card.name, "url": self.endpoint_url()}

        return _A2AAppWrapper(fastapi_app)
