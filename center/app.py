from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from center.a2a_client import CenterA2AClient
from center.registry import AgentCardRegistry
from center.routes import router
from shared.db.init_db import init_database
from shared.db.session import get_session_factory


def create_center_app(*, session_factory=None, prefer_inprocess: bool = False) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if session_factory is None:
            init_database()
        yield

    app = FastAPI(
        title="Badminton AI AgentCenter",
        version="1.0.0",
        description="羽毛球单打 AI 复盘与多智能体编排网关（A2A + MCP）",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    sf = session_factory or get_session_factory()
    registry = AgentCardRegistry()
    app.state.session_factory = sf
    app.state.registry = registry
    app.state.a2a_client = CenterA2AClient(
        registry, session_factory=sf, prefer_inprocess=prefer_inprocess
    )
    app.state.bg_tasks = set()

    app.include_router(router)
    return app


app = create_center_app()
