"""
AgentCenter 统一 HTTP & SSE 业务接口（端口 3600）：
- 视频上传 & 首帧提取（支持用户点选近端/远端与手动标 4 角）
- 异步提交复盘分析（确定性 A2A 委派 ReviewAgent，含 MD5 秒传缓存）
- 任务进度查询 & SSE 实时流
- 复盘报告查询 & 人工比分校正重算
- 在线流式对话 SSE（支持报告追问与直接聊天，含装备/球馆数据卡推送）
- 会话历史 & 用户档案 & 装备目录接口
"""

import asyncio
import base64
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
import httpx
from pydantic import BaseModel, Field

from config import config_manager, logger
from review.analytics_engine import AnalyticsOutput
from review.pipeline_runner import compute_file_md5
from review.rally_outcome import apply_manual_corrections
from review.summarizer import MatchSummarizer
from shared.db.repository import BadmintonRepository
from util import JsonUtil, get_project_root
from util.HttpClientUtil import httpx_client_kwargs

router = APIRouter(prefix="/api", tags=["AgentCenter"])


class SubmitReviewRequest(BaseModel):
    video_path: str
    video_filename: str = ""
    video_md5: str = ""
    user_id: str = "default_user"
    user_side: str = Field(default="near", pattern="^(near|far)$")
    sport_type: str = "badminton_singles"
    manual_court_corners: dict[str, list[float]] | None = None
    court_fallback_frames: int = 0
    force_reanalyze: bool = False


class ScoreCorrectionItem(BaseModel):
    rally_index: int
    winner: str | None = Field(default=None, pattern="^(near|far)$")
    reason: str | None = Field(default=None, pattern="^(winner|net_error|out_of_bounds|uncertain)$")


class ScoreCorrectionRequest(BaseModel):
    corrections: list[ScoreCorrectionItem]


class ChatStreamRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    user_id: str = "default_user"
    analysis_id: str | None = None
    location: dict[str, Any] = Field(default_factory=dict)


class UpdateProfileRequest(BaseModel):
    nickname: str | None = None
    skill_level: str | None = None
    dominant_hand: str | None = None
    play_style: str | None = None
    training_goal: str | None = None
    city: str | None = None
    budget_range: str | None = None


def _build_mock_first_frame_svg() -> dict[str, Any]:
    """当未启用 cv_service 或本地无 OpenCV 时，返回标准羽毛球单打俯视示意首帧，供用户选边或标角。"""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="540" viewBox="0 0 960 540">'
        '<defs><linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#1b3a4b"/><stop offset="100%" stop-color="#134e4a"/></linearGradient></defs>'
        '<rect width="960" height="540" fill="url(#bg)"/>'
        '<polygon points="270,80 690,80 820,470 140,470" fill="#1e6f5c" stroke="#e2f1e7" stroke-width="3"/>'
        '<line x1="205" y1="275" x2="755" y2="275" stroke="#f6d365" stroke-width="4" stroke-dasharray="10,6"/>'
        '<line x1="480" y1="80" x2="480" y2="470" stroke="#e2f1e7" stroke-width="2" stroke-opacity="0.7"/>'
        '<circle cx="480" cy="170" r="22" fill="#f59e0b" fill-opacity="0.85"/>'
        '<text x="480" y="176" text-anchor="middle" fill="#fff" font-size="14" font-family="sans-serif">远端 Far</text>'
        '<circle cx="480" cy="385" r="26" fill="#3b82f6" fill-opacity="0.9"/>'
        '<text x="480" y="391" text-anchor="middle" fill="#fff" font-size="15" font-family="sans-serif">近端 Near</text>'
        '<text x="480" y="42" text-anchor="middle" fill="#e2e8f0" font-size="16" font-family="sans-serif">'
        '单打场地首帧预览（请点击画面上半区选择远端，或下半区选择近端）</text>'
        "</svg>"
    )
    return {
        "width": 960,
        "height": 540,
        "mime_type": "image/svg+xml",
        "image_base64": base64.b64encode(svg.encode("utf-8")).decode("ascii"),
        "source": "preview_placeholder",
    }


async def _extract_first_frame_best_effort(video_path: Path) -> dict[str, Any]:
    cv_mode = str(config_manager.get("cv.provider", "mock")).strip().lower()
    if cv_mode == "http":
        cv_base = str(config_manager.get("cv.base-url", "http://127.0.0.1:8100")).rstrip("/")
        try:
            async with httpx.AsyncClient(**httpx_client_kwargs(cv_base, timeout=15.0)) as client:
                resp = await client.post(f"{cv_base}/v1/first-frame", json={"video_path": str(video_path)})
                if resp.status_code == 200:
                    data = resp.json()
                    data["source"] = "cv_service"
                    return data
        except Exception as exc:
            logger.warning(f"调用 cv_service 首帧接口失败，尝试本地回退: {exc}")

    # 尝试使用本地 cv2 抽取真实首帧
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None and frame.size > 0:
            h, w = frame.shape[:2]
            enc_ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if enc_ok:
                return {
                    "width": int(w),
                    "height": int(h),
                    "mime_type": "image/jpeg",
                    "image_base64": base64.b64encode(buf.tobytes()).decode("ascii"),
                    "source": "local_opencv",
                }
    except Exception:
        pass

    return _build_mock_first_frame_svg()


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "badminton-agent-center",
        "cv_provider": config_manager.get("cv.provider", "mock"),
        "llm_provider": config_manager.get("ai.provider", "deepseek"),
        "llm_model": config_manager.get("ai.deepseek.model", "deepseek-v4-flash"),
        "amap_configured": bool(config_manager.get("amap.api-key", "")),
    }


@router.get("/agents")
async def list_registered_agents(request: Request) -> dict[str, Any]:
    agents = await request.app.state.registry.discover_all()
    return {"agents": agents}


# ---------- 视频上传与首帧提取 ----------
@router.post("/videos/upload")
async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = file.filename or "match.mp4"
    ext = Path(filename).suffix.lower() or ".mp4"
    if ext not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(status_code=422, detail=f"不支持的视频格式: {ext}")

    videos_dir = get_project_root() / str(config_manager.get("storage.videos-dir", "storage/videos"))
    videos_dir.mkdir(parents=True, exist_ok=True)
    upload_id = uuid4().hex[:12]
    saved_path = videos_dir / f"{upload_id}{ext}"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=422, detail="上传的视频文件为空")
    saved_path.write_bytes(content)

    file_md5 = compute_file_md5(saved_path)
    first_frame = await _extract_first_frame_best_effort(saved_path)
    return {
        "upload_id": upload_id,
        "video_filename": filename,
        "video_path": str(saved_path),
        "video_md5": file_md5,
        "size_bytes": len(content),
        "first_frame": first_frame,
    }


# ---------- 提交复盘分析 & 进度查询 & 报告 ----------
@router.post("/reviews/submit")
async def submit_review(body: SubmitReviewRequest, request: Request) -> dict[str, Any]:
    session_factory = request.app.state.session_factory
    vpath = Path(body.video_path)
    if not vpath.exists():
        raise HTTPException(status_code=422, detail="视频文件不存在，请重新上传")

    video_md5 = body.video_md5 or compute_file_md5(vpath)

    # 同视频同半场 MD5 命中缓存，直接秒出报告
    if not body.force_reanalyze and video_md5:
        with session_factory() as session:
            cached = BadmintonRepository(session).find_completed_by_md5(video_md5, body.user_side)
            if cached is not None:
                return {
                    "analysis_id": cached.analysis_id,
                    "a2a_task_id": cached.a2a_task_id,
                    "status": "completed",
                    "progress": 100,
                    "cached": True,
                    "stage_message": "命中同视频分析缓存，已直接返回复盘报告",
                }

    analysis_id = uuid4().hex[:16]
    a2a_task_id = f"a2a-review-{analysis_id}"
    options: dict[str, Any] = {"court_fallback_frames": body.court_fallback_frames}
    if body.manual_court_corners:
        options["manual_court_corners"] = body.manual_court_corners

    with session_factory() as session:
        BadmintonRepository(session).create_match_task(
            analysis_id=analysis_id,
            a2a_task_id=a2a_task_id,
            user_id=body.user_id,
            video_path=str(vpath),
            video_filename=body.video_filename or vpath.name,
            video_md5=video_md5,
            user_side=body.user_side,
            sport_type=body.sport_type,
            options=options,
        )

    # 后台异步通过 A2A 委派 BadmintonReviewAgent，不阻塞 HTTP 响应
    async def _run_bg() -> None:
        try:
            await request.app.state.a2a_client.dispatch_video_review(
                analysis_id=analysis_id,
                a2a_task_id=a2a_task_id,
                user_id=body.user_id,
                video_path=str(vpath),
                video_filename=body.video_filename or vpath.name,
                video_md5=video_md5,
                user_side=body.user_side,
                sport_type=body.sport_type,
                options=options,
            )
        except Exception as exc:
            logger.error(f"后台复盘任务异常 [{analysis_id}]: {exc}")

    task = asyncio.create_task(_run_bg())
    request.app.state.bg_tasks.add(task)
    task.add_done_callback(request.app.state.bg_tasks.discard)

    return {
        "analysis_id": analysis_id,
        "a2a_task_id": a2a_task_id,
        "status": "queued",
        "progress": 0,
        "cached": False,
        "stage_message": "已通过 A2A 委托给羽毛球复盘 Agent 异步分析",
    }


@router.get("/reviews")
async def list_reviews(request: Request, user_id: str = Query(default="default_user")) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        repo = BadmintonRepository(session)
        tasks = repo.list_tasks(user_id=user_id, limit=30)
        items = []
        for t in tasks:
            rep = repo.get_report(t.analysis_id)
            items.append(
                {
                    "analysis_id": t.analysis_id,
                    "a2a_task_id": t.a2a_task_id,
                    "video_filename": t.video_filename,
                    "user_side": t.user_side,
                    "status": t.status,
                    "progress": t.progress,
                    "stage_message": t.stage_message,
                    "title": rep.title if rep else (t.video_filename or "羽毛球单打复盘"),
                    "created_at": t.created_at.isoformat() if t.created_at else "",
                }
            )
    return {"items": items}


@router.get("/reviews/{analysis_id}/status")
async def get_review_status(analysis_id: str, request: Request) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        task = BadmintonRepository(session).get_task(analysis_id)
        if task is None:
            raise HTTPException(status_code=404, detail="未找到该复盘任务")
        return {
            "analysis_id": task.analysis_id,
            "a2a_task_id": task.a2a_task_id,
            "status": task.status,
            "progress": task.progress,
            "stage_message": task.stage_message,
            "error_code": task.error_code,
            "error_message": task.error_message,
            "retryable": task.retryable,
        }


@router.get("/reviews/{analysis_id}/stream")
async def stream_review_progress(analysis_id: str, request: Request) -> StreamingResponse:
    session_factory = request.app.state.session_factory

    async def event_gen():
        last_key = None
        for _ in range(1200):  # 最长 10 分钟
            with session_factory() as session:
                task = BadmintonRepository(session).get_task(analysis_id)
                if task is None:
                    yield f"data: {JsonUtil.to_str({'status': 'failed', 'error_message': '任务不存在'})}\n\n"
                    return
                payload = {
                    "analysis_id": task.analysis_id,
                    "status": task.status,
                    "progress": task.progress,
                    "stage_message": task.stage_message,
                    "error_code": task.error_code,
                    "error_message": task.error_message,
                }
            cur_key = (payload["status"], payload["progress"], payload["stage_message"])
            if cur_key != last_key:
                yield f"data: {JsonUtil.to_str(payload)}\n\n"
                last_key = cur_key
            if payload["status"] in {"completed", "failed", "cancelled"}:
                return
            await asyncio.sleep(0.35)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.get("/reviews/{analysis_id}/report")
async def get_review_report(analysis_id: str, request: Request) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        repo = BadmintonRepository(session)
        task = repo.get_task(analysis_id)
        if task is None:
            raise HTTPException(status_code=404, detail="未找到该复盘任务")
        if task.status != "completed":
            raise HTTPException(status_code=409, detail=f"任务尚未完成（当前状态：{task.status}）")
        stats = repo.get_stats(analysis_id)
        report = repo.get_report(analysis_id)
        if stats is None or report is None:
            raise HTTPException(status_code=404, detail="复盘报告数据缺失")
        return {
            "analysis_id": analysis_id,
            "video_filename": task.video_filename,
            "user_side": report.user_side,
            "title": report.title,
            "summary_markdown": report.summary_markdown,
            "report_json": report.report_json,
            "strength_tags": report.strength_tags,
            "weakness_tags": report.weakness_tags,
            "video_meta": stats.video_meta_json,
            "court": stats.court_json,
            "metrics": stats.metrics_json,
            "rally_outcomes": stats.rally_outcomes_json,
            "created_at": report.created_at.isoformat() if report.created_at else "",
        }


@router.patch("/reviews/{analysis_id}/scores")
async def correct_review_scores(
    analysis_id: str, body: ScoreCorrectionRequest, request: Request
) -> dict[str, Any]:
    session_factory = request.app.state.session_factory
    with session_factory() as session:
        repo = BadmintonRepository(session)
        stats = repo.get_stats(analysis_id)
        report = repo.get_report(analysis_id)
        if stats is None or report is None:
            raise HTTPException(status_code=404, detail="未找到可校正的复盘报告")
        updated_outcomes = apply_manual_corrections(
            stats.rally_outcomes_json,
            [c.model_dump() for c in body.corrections],
        )
        metrics_with_empty_replay = {**stats.metrics_json, "replay_frames": []}
        analytics = AnalyticsOutput.model_validate(metrics_with_empty_replay)
        user_side = report.user_side

    # 重新刷新报告摘要（校正后快速确定性重算或调用 LLM）
    summarizer = MatchSummarizer(provider="mock")
    refreshed = await summarizer.generate_report(analytics, updated_outcomes, user_side=user_side)

    with session_factory() as session:
        BadmintonRepository(session).update_rally_outcomes(
            analysis_id,
            updated_outcomes.model_dump(mode="json"),
            summary_markdown=refreshed["summary_markdown"],
            report_json=refreshed["report_json"],
        )

    return {
        "analysis_id": analysis_id,
        "rally_outcomes": updated_outcomes.model_dump(mode="json"),
        "title": refreshed["title"],
        "summary_markdown": refreshed["summary_markdown"],
        "report_json": refreshed["report_json"],
    }


# ---------- 在线流式对话 & 会话管理 ----------
@router.post("/chat/stream")
async def chat_stream(body: ChatStreamRequest, request: Request) -> StreamingResponse:
    session_factory = request.app.state.session_factory
    session_id = body.session_id or f"sess-{uuid4().hex[:12]}"
    request_id = f"req-{uuid4().hex[:10]}"

    with session_factory() as session:
        repo = BadmintonRepository(session)
        profile = repo.get_or_create_profile(body.user_id)
        chat_sess = repo.get_or_create_session(
            session_id, user_id=body.user_id, analysis_id=body.analysis_id
        )
        effective_analysis_id = body.analysis_id or chat_sess.analysis_id
        past_msgs = repo.list_messages(session_id, limit=12)
        history = [{"role": m.role, "content": m.content} for m in past_msgs]
        repo.add_message(session_id=session_id, role="user", content=body.message)
        profile_dict = {
            "nickname": profile.nickname,
            "skill_level": profile.skill_level,
            "dominant_hand": profile.dominant_hand,
            "play_style": profile.play_style,
            "training_goal": profile.training_goal,
            "city": profile.city,
            "budget_range": profile.budget_range,
        }

    async def sse_gen():
        yield f"data: {JsonUtil.to_str({'type': 'meta', 'session_id': session_id, 'analysis_id': effective_analysis_id})}\n\n"
        full_text = ""
        collected_cards: list[dict[str, Any]] = []

        async for chunk in request.app.state.a2a_client.stream_chat_via_coordinator(
            user_text=body.message,
            user_id=body.user_id,
            session_id=session_id,
            analysis_id=effective_analysis_id,
            location=body.location,
            user_profile=profile_dict,
            history=history,
            request_id=request_id,
        ):
            ev_type = chunk.get("type")
            if ev_type == "delta":
                piece = str(chunk.get("content") or "")
                full_text += piece
                yield f"data: {JsonUtil.to_str({'type': 'delta', 'content': piece})}\n\n"
            elif ev_type == "cards":
                new_cards = chunk.get("cards") or []
                collected_cards.extend(new_cards)
                yield f"data: {JsonUtil.to_str({'type': 'cards', 'cards': new_cards})}\n\n"
            elif ev_type == "done":
                break

        with session_factory() as session:
            BadmintonRepository(session).add_message(
                session_id=session_id,
                role="assistant",
                content=full_text,
                cards=collected_cards,
                metadata={"request_id": request_id, "analysis_id": effective_analysis_id},
            )
        yield f"data: {JsonUtil.to_str({'type': 'done', 'session_id': session_id})}\n\n"

    return StreamingResponse(sse_gen(), media_type="text/event-stream")


@router.get("/sessions")
async def list_sessions(request: Request, user_id: str = Query(default="default_user")) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        rows = BadmintonRepository(session).list_sessions(user_id=user_id)
        return {
            "items": [
                {
                    "session_id": s.session_id,
                    "title": s.title,
                    "analysis_id": s.analysis_id,
                    "updated_at": s.updated_at.isoformat() if s.updated_at else "",
                }
                for s in rows
            ]
        }


@router.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: str, request: Request) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        repo = BadmintonRepository(session)
        sess = repo.get_or_create_session(session_id)
        msgs = repo.list_messages(session_id, limit=100)
        return {
            "session_id": sess.session_id,
            "title": sess.title,
            "analysis_id": sess.analysis_id,
            "messages": [
                {
                    "id": m.id,
                    "role": m.role,
                    "content": m.content,
                    "cards": m.cards_json or [],
                    "created_at": m.created_at.isoformat() if m.created_at else "",
                }
                for m in msgs
            ],
        }


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str, request: Request) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        ok = BadmintonRepository(session).delete_session(session_id)
    return {"deleted": ok, "session_id": session_id}


# ---------- 用户档案 & 装备目录 ----------
@router.get("/profile")
async def get_profile(request: Request, user_id: str = Query(default="default_user")) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        p = BadmintonRepository(session).get_or_create_profile(user_id)
        return {
            "user_id": p.user_id,
            "nickname": p.nickname,
            "skill_level": p.skill_level,
            "dominant_hand": p.dominant_hand,
            "play_style": p.play_style,
            "training_goal": p.training_goal,
            "city": p.city,
            "budget_range": p.budget_range,
        }


@router.put("/profile")
async def update_profile(
    body: UpdateProfileRequest, request: Request, user_id: str = Query(default="default_user")
) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        p = BadmintonRepository(session).update_profile(user_id, body.model_dump(exclude_none=True))
        return {
            "user_id": p.user_id,
            "nickname": p.nickname,
            "skill_level": p.skill_level,
            "dominant_hand": p.dominant_hand,
            "play_style": p.play_style,
            "training_goal": p.training_goal,
            "city": p.city,
            "budget_range": p.budget_range,
        }


@router.get("/gear")
async def browse_gear(
    request: Request,
    category: str | None = None,
    max_price: float | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        items = BadmintonRepository(session).search_gear(
            category=category, max_price=max_price, limit=limit
        )
    return {"items": items}
