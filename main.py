"""
羽毛球单打 AI 复盘多智能体系统 · 单仓库多进程统一启动入口（延续 agent_center_a2a 风格）。

默认拉起 6 个子进程：
  - :3600  AgentCenter          统一 HTTP/SSE 网关 + AgentCard 注册表
  - :3601  CoordinatorAgent     意图识别与总控编排智能体 (A2A)
  - :3602  BadmintonReviewAgent 羽毛球单打比赛复盘智能体 (A2A)
  - :3611  RAG MCP Server       羽毛球知识库混合检索 MCP
  - :3612  Gear MCP Server      MySQL 羽毛球装备数据卡 MCP
  - :3613  Venue MCP Server     高德 / Mock 附近球馆 MCP

注：cv_service (:8100) 依赖独立 GPU Python 3.12 环境，请按 README 说明单独启动。
"""

import argparse
import multiprocessing
import time

import uvicorn

from config import config_manager, logger


def _start_center() -> None:
    from center.app import create_center_app

    host = str(config_manager.get("center.host", "127.0.0.1"))
    port = config_manager.get_int("center.port", 3600)
    logger.info(f"启动服务【AgentCenter 网关】，监听 http://{host}:{port}")
    uvicorn.run(create_center_app(), host=host, port=port, access_log=False)


def _start_a2a_app(app_key: str) -> None:
    from shared.db.init_db import init_database

    init_database()
    if app_key == "coordinator":
        from app.CoordinatorApp import coordinator_app as target_app
    elif app_key == "review":
        from app.ReviewApp import review_app as target_app
    else:
        raise ValueError(f"未知的 A2A 应用类型: {app_key}")

    logger.info(
        f"启动服务【A2A:{target_app.app_type()}】，监听 http://{target_app.host()}:{target_app.port()}"
    )
    uvicorn.run(
        target_app.server().build(),
        host=target_app.host(),
        port=target_app.port(),
        access_log=False,
    )


def _start_mcp(mcp_key: str) -> None:
    if mcp_key == "rag":
        from mcp_servers.rag_mcp_server import run_rag_mcp_server

        run_rag_mcp_server()
    elif mcp_key == "gear":
        from mcp_servers.gear_mcp_server import run_gear_mcp_server

        run_gear_mcp_server()
    elif mcp_key == "venue":
        from mcp_servers.venue_mcp_server import run_venue_mcp_server

        run_venue_mcp_server()
    else:
        raise ValueError(f"未知的 MCP 服务: {mcp_key}")


def main() -> None:
    parser = argparse.ArgumentParser(description="羽毛球 AI 复盘助手多进程启动器")
    parser.add_argument(
        "--only",
        choices=["all", "center", "coordinator", "review", "rag_mcp", "gear_mcp", "venue_mcp"],
        default="all",
        help="只启动单个服务（默认 all 启动全部 6 个进程）",
    )
    args = parser.parse_args()

    from shared.db.init_db import init_database

    try:
        init_database()
    except Exception as exc:
        logger.warning(f"启动前数据库初始化提示（若尚未启动 Docker MySQL 请先 docker-compose up -d）: {exc}")

    targets = {
        "rag_mcp": (_start_mcp, ("rag",)),
        "gear_mcp": (_start_mcp, ("gear",)),
        "venue_mcp": (_start_mcp, ("venue",)),
        "review": (_start_a2a_app, ("review",)),
        "coordinator": (_start_a2a_app, ("coordinator",)),
        "center": (_start_center, ()),
    }

    if args.only != "all":
        fn, fn_args = targets[args.only]
        fn(*fn_args)
        return

    processes: list[multiprocessing.Process] = []
    for name, (fn, fn_args) in targets.items():
        proc = multiprocessing.Process(target=fn, args=fn_args, name=f"svc-{name}")
        proc.start()
        processes.append(proc)
        time.sleep(0.4)

    logger.info("全部 6 个后端服务已启动完毕！访问网关健康检查: http://127.0.0.1:3600/api/health")
    try:
        for proc in processes:
            proc.join()
    except KeyboardInterrupt:
        logger.info("收到退出信号，正在优雅关闭全部子进程...")
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
        for proc in processes:
            proc.join(timeout=5)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
