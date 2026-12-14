"""
羽毛球知识库 RAG MCP Server（端口 3611，适配 mcp 2.3.0 Streamable HTTP /mcp）。
只负责检索并返回知识片段与来源元数据，不在 RAG 内部生成最终回答。
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from mcp.server import MCPServer
from starlette.routing import Route
from starlette.types import Receive, Scope, Send
import uvicorn

from common import VALID_RAG_SOURCES
from config import config_manager, logger
from rag.strategy_selector import get_strategy_selector
from util import JsonUtil


def retrieve_knowledge_items(
    query: str,
    sources: list[str] | None = None,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    valid = [s for s in (sources or []) if s in VALID_RAG_SOURCES] or None
    selector = get_strategy_selector()
    docs = selector.retrieve(query=query, sources=valid, top_k=max(1, min(10, top_k)))
    return [
        {
            "source": doc.metadata.get("source", ""),
            "filename": doc.metadata.get("filename", ""),
            "heading_path": doc.metadata.get("heading_path", ""),
            "content": doc.page_content,
        }
        for doc in docs
    ]


class _MCPTransport:
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await scope["app"].state.mcp_transport(scope, receive, send)


def create_rag_mcp_app() -> FastAPI:
    def _build() -> tuple[MCPServer, Any]:
        server = MCPServer("badminton-rag-mcp")

        @server.tool()
        def search_badminton_knowledge(
            query: str,
            sources: list[str] | None = None,
            top_k: int = 4,
        ) -> str:
            """检索羽毛球专业知识库（Milvus 混合检索 + BGE 重排），仅返回片段与来源。"""
            items = retrieve_knowledge_items(query=query, sources=sources, top_k=top_k)
            return JsonUtil.to_str(
                {"query": query, "sources": sources or list(VALID_RAG_SOURCES), "items": items}
            )

        @server.tool()
        def search_badminton_rules_and_tactics(query: str, top_k: int = 4) -> str:
            """检索羽毛球规则、单打战术与比赛阅读知识。"""
            items = retrieve_knowledge_items(query=query, sources=["tactics", "technique"], top_k=top_k)
            return JsonUtil.to_str({"query": query, "sources": ["tactics", "technique"], "items": items})

        @server.tool()
        def search_training_and_rehab(query: str, top_k: int = 4) -> str:
            """检索羽毛球训练计划、专项技术、体能及运动康复知识。"""
            items = retrieve_knowledge_items(
                query=query, sources=["training_plan", "technique", "rehab"], top_k=top_k
            )
            return JsonUtil.to_str(
                {"query": query, "sources": ["training_plan", "technique", "rehab"], "items": items}
            )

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

    app = FastAPI(title="badminton-rag-mcp", version="1.0.0", lifespan=lifespan)
    app.router.routes.append(Route("/mcp", endpoint=_MCPTransport()))

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "badminton-rag-mcp", "mcp_endpoint": "/mcp"}

    return app


def run_rag_mcp_server() -> None:
    host = str(config_manager.get("mcp.rag.host", "127.0.0.1"))
    port = config_manager.get_int("mcp.rag.port", 3611)
    logger.info(f"启动服务【RAG MCP Server】，监听地址：http://{host}:{port}/mcp")
    uvicorn.run(create_rag_mcp_app(), host=host, port=port, access_log=False)


if __name__ == "__main__":
    run_rag_mcp_server()
