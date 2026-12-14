"""
羽毛球装备商品查询 MCP Server（端口 3612，适配 mcp 2.3.0 Streamable HTTP /mcp）。
查询本地 MySQL gear_product 表，返回面向前端「装备数据卡」渲染的结构化 JSON。
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from mcp.server import MCPServer
from starlette.routing import Route
from starlette.types import Receive, Scope, Send
import uvicorn

from config import config_manager, logger
from shared.db.repository import BadmintonRepository
from shared.db.session import get_session_factory
from util import JsonUtil


def query_gear_cards(
    *,
    category: str | None = None,
    skill_level: str | None = None,
    play_style: str | None = None,
    brand: str | None = None,
    max_price: float | None = None,
    min_price: float | None = None,
    keyword: str | None = None,
    limit: int = 4,
    session_factory=None,
) -> dict[str, Any]:
    factory = session_factory or get_session_factory()
    with factory() as session:
        items = BadmintonRepository(session).search_gear(
            category=category,
            skill_level=skill_level,
            play_style=play_style,
            brand=brand,
            max_price=max_price,
            min_price=min_price,
            keyword=keyword,
            limit=max(1, min(8, limit)),
        )
    return {
        "card_type": "gear_cards",
        "title": f"推荐羽毛球{category or '装备'}",
        "count": len(items),
        "items": items,
    }


class _MCPTransport:
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await scope["app"].state.mcp_transport(scope, receive, send)


def create_gear_mcp_app() -> FastAPI:
    def _build() -> tuple[MCPServer, Any]:
        server = MCPServer("badminton-gear-mcp")

        @server.tool()
        def query_badminton_gear(
            category: str | None = None,
            skill_level: str | None = None,
            play_style: str | None = None,
            brand: str | None = None,
            max_price: float | None = None,
            min_price: float | None = None,
            keyword: str | None = None,
            limit: int = 4,
        ) -> str:
            """从后台 MySQL 商品库检索羽毛球装备并返回结构化数据卡 JSON。"""
            payload = query_gear_cards(
                category=category,
                skill_level=skill_level,
                play_style=play_style,
                brand=brand,
                max_price=max_price,
                min_price=min_price,
                keyword=keyword,
                limit=limit,
            )
            return JsonUtil.to_str(payload)

        transport = server.streamable_http_app(
            streamable_http_path="/mcp", stateless_http=True, json_response=True
        )
        return server, transport

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        mcp_server, transport = _build()
        async with mcp_server.session_manager.run():
            app.state.mcp_transport = transport
            yield

    app = FastAPI(title="badminton-gear-mcp", version="1.0.0", lifespan=lifespan)
    app.router.routes.append(Route("/mcp", endpoint=_MCPTransport()))

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "badminton-gear-mcp", "mcp_endpoint": "/mcp"}

    return app


def run_gear_mcp_server() -> None:
    from shared.db.init_db import init_database

    init_database()
    host = str(config_manager.get("mcp.gear.host", "127.0.0.1"))
    port = config_manager.get_int("mcp.gear.port", 3612)
    logger.info(f"启动服务【Gear MCP Server】，监听地址：http://{host}:{port}/mcp")
    uvicorn.run(create_gear_mcp_app(), host=host, port=port, access_log=False)


if __name__ == "__main__":
    run_gear_mcp_server()
