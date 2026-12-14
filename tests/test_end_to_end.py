import asyncio
import json
from pathlib import Path
import time

import httpx
import pytest

from agent.CoordinatorAgent import BadmintonCoordinatorAgent
from app.CoordinatorApp import coordinator_app
from app.ReviewApp import review_app
from center.app import create_center_app
from mcp_servers.gear_mcp_server import query_gear_cards
from mcp_servers.venue_mcp_server import search_venue_cards
from rag.document_processor import process_knowledge_directory
from rag.strategy_selector import StrategySelector
from rag.vector_store import BadmintonVectorStore
from review.analytics_engine import analyze_payload
from review.cv_providers import MockCVProvider
from review.rally_outcome import apply_manual_corrections, infer_rally_outcomes
from shared.cv_contract.schemas import CVAnalyzeRequest
from shared.db.init_db import init_database
from shared.db.session import get_session_factory


@pytest.fixture()
def sqlite_sf(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'test_badminton.db'}"
    init_database(db_url)
    return get_session_factory(db_url)


@pytest.mark.asyncio
async def test_analytics_and_bwf_rally_scoring():
    provider = MockCVProvider()
    req = CVAnalyzeRequest(
        task_id="t-1",
        match_id="m-1",
        sport_type="badminton_singles",
        video_path="dummy.mp4",
    )
    payload = await provider.analyze(req)
    metrics = analyze_payload(payload)
    outcomes = infer_rally_outcomes(payload)

    assert metrics.movement_summary["near"].total_distance_m > 0
    assert metrics.movement_summary["far"].total_distance_m > 0
    assert len(metrics.position_heatmaps["near"]) == 12
    assert len(metrics.position_heatmaps["near"][0]) == 24

    # MockCVProvider 设计了 6 个单打回合，遵循发球权与奇偶站位，最终估算比分 3:3
    assert outcomes.total_rallies == 6
    assert outcomes.final_score == {"near": 3, "far": 3}
    assert outcomes.error_breakdown["near"]["net_error"] == 1
    assert outcomes.error_breakdown["near"]["out_of_bounds"] == 1
    assert outcomes.error_breakdown["far"]["out_of_bounds"] == 1
    assert outcomes.winner_stroke_breakdown["near"]["smash"] == 1
    assert outcomes.winner_stroke_breakdown["near"]["drop"] == 1
    assert outcomes.avg_confidence >= 0.85

    # 验证人工比分校正与重算
    corrected = apply_manual_corrections(
        outcomes.model_dump(mode="json"),
        [{"rally_index": 2, "winner": "near", "reason": "winner"}],
    )
    assert corrected.final_score == {"near": 4, "far": 2}
    assert corrected.rallies[1].manually_corrected is True
    assert corrected.rallies[1].confidence == 1.0


def test_rag_processor_and_fixed_strategy_selector(tmp_path: Path):
    tactics_dir = tmp_path / "02_tactics_战术与比赛阅读"
    train_dir = tmp_path / "03_training_plan_训练计划与体能"
    en_dir = tmp_path / "07_en_英文对照库"
    tactics_dir.mkdir()
    train_dir.mkdir()
    en_dir.mkdir()

    (tactics_dir / "14-match-strategy.md").write_text(
        "# 单打战术\n## 拉吊突击\n羽毛球单打通过四角拉吊调动对手重心，压迫反手底线再突击斜线杀球。",
        encoding="utf-8",
    )
    (train_dir / "06-four-week-plan.md").write_text(
        "# 四周训练计划\n## 步法训练\n每天坚持米字步启动步练习 4 组，每组 60 秒。",
        encoding="utf-8",
    )
    (en_dir / "skip.md").write_text("# English\nShould be skipped.", encoding="utf-8")

    chunks = process_knowledge_directory(tmp_path)
    sources = {c.metadata["source"] for c in chunks}
    assert sources == {"tactics", "training_plan"}
    assert all("skip.md" not in c.metadata["filename"] for c in chunks)

    # 验证 _parse_subqueries 修复了逐字符遍历 Bug
    parsed = StrategySelector._parse_subqueries("1. 单打拉吊战术\n2. 反手底线处理", "fallback")
    assert parsed == ["单打拉吊战术", "反手底线处理"]

    store = BadmintonVectorStore(force_fallback=True)
    store.add_documents(chunks)
    selector = StrategySelector(vector_store=store)
    hits = selector.retrieve("四角拉吊怎么打", sources=["tactics"], top_k=2, enable_llm_strategy=False)
    assert len(hits) >= 1
    assert all(h.metadata["source"] == "tactics" for h in hits)


def test_gear_and_venue_mcp_cards(sqlite_sf):
    gear = query_gear_cards(category="球拍", max_price=1200, limit=4, session_factory=sqlite_sf)
    assert gear["card_type"] == "gear_cards"
    assert gear["count"] >= 2
    assert all(item["category"] == "球拍" and item["price"] <= 1200 for item in gear["items"])

    venue = search_venue_cards(city="北京", district="朝阳区", limit=3)
    assert venue["card_type"] == "venue_cards"
    assert venue["count"] >= 1
    assert venue["items"][0]["city"] == "北京"


def test_a2a_agent_cards_build_cleanly():
    c_card = coordinator_app.agent_card()
    r_card = review_app.agent_card()
    assert c_card.name == "BadmintonCoordinatorAgent"
    assert ":3601/" in c_card.supported_interfaces[0].url
    assert r_card.name == "BadmintonReviewAgent"
    assert ":3602/" in r_card.supported_interfaces[0].url
    assert {s.id for s in r_card.skills} == {"analyze_match_video", "answer_match_question"}
    # 验证 A2A FastAPI 服务均可正常构建
    assert coordinator_app.server().build() is not None
    assert review_app.server().build() is not None


@pytest.mark.asyncio
async def test_agent_center_full_end_to_end_flow(sqlite_sf, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("CV_PROVIDER", "mock")

    app = create_center_app(session_factory=sqlite_sf, prefer_inprocess=True)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 健康检查与个人档案
        h = await client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        prof = await client.put(
            "/api/profile",
            json={"nickname": "林丹粉丝", "skill_level": "业余中级", "city": "上海"},
        )
        assert prof.status_code == 200
        assert prof.json()["city"] == "上海"

        # 2. 上传模拟视频 + 提取首帧
        up = await client.post(
            "/api/videos/upload",
            files={"file": ("singles_demo.mp4", b"\x00\x00\x00\x18ftypmp42demo_bytes", "video/mp4")},
        )
        assert up.status_code == 200
        up_data = up.json()
        assert up_data["first_frame"]["image_base64"]

        # 3. 提交异步复盘分析
        sub = await client.post(
            "/api/reviews/submit",
            json={
                "video_path": up_data["video_path"],
                "video_filename": up_data["video_filename"],
                "video_md5": up_data["video_md5"],
                "user_side": "near",
            },
        )
        assert sub.status_code == 200
        analysis_id = sub.json()["analysis_id"]

        # 轮询等待异步任务完成
        status_data = {}
        for _ in range(40):
            st = await client.get(f"/api/reviews/{analysis_id}/status")
            status_data = st.json()
            if status_data["status"] == "completed":
                break
            await asyncio.sleep(0.1)
        assert status_data["status"] == "completed"
        assert status_data["progress"] == 100

        # 4. 验证同视频 MD5 命中秒出缓存
        sub2 = await client.post(
            "/api/reviews/submit",
            json={
                "video_path": up_data["video_path"],
                "video_filename": up_data["video_filename"],
                "video_md5": up_data["video_md5"],
                "user_side": "near",
            },
        )
        assert sub2.json()["cached"] is True
        assert sub2.json()["analysis_id"] == analysis_id

        # 5. 获取完整复盘报告并验证比分校正
        rep = await client.get(f"/api/reviews/{analysis_id}/report")
        assert rep.status_code == 200
        rep_data = rep.json()
        assert rep_data["rally_outcomes"]["final_score"] == {"near": 3, "far": 3}

        corr = await client.patch(
            f"/api/reviews/{analysis_id}/scores",
            json={"corrections": [{"rally_index": 2, "winner": "near", "reason": "winner"}]},
        )
        assert corr.status_code == 200
        assert corr.json()["rally_outcomes"]["final_score"] == {"near": 4, "far": 2}

        # 6. 复合意图流式对话（复盘追问 + 训练建议 + 装备数据卡 + 球馆数据卡）
        chat_resp = await client.post(
            "/api/chat/stream",
            json={
                "message": "帮我复盘这场失误，给个训练计划，顺便推荐1000元以内的球拍，再找一下上海附近的羽毛球馆",
                "analysis_id": analysis_id,
            },
        )
        assert chat_resp.status_code == 200
        events = []
        for block in chat_resp.text.split("\n\n"):
            line = block.strip()
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))

        ev_types = [e["type"] for e in events]
        assert "meta" in ev_types
        assert "delta" in ev_types
        assert "cards" in ev_types
        assert "done" in ev_types

        all_cards = [c for e in events if e["type"] == "cards" for c in e["cards"]]
        card_types = {c["card_type"] for c in all_cards}
        assert "gear_cards" in card_types
        assert "venue_cards" in card_types

        # 7. 验证会话与卡片持久化
        sess_id = next(e["session_id"] for e in events if e["type"] == "meta")
        msgs = await client.get(f"/api/sessions/{sess_id}/messages")
        assert msgs.status_code == 200
        assert len(msgs.json()["messages"]) == 2
        assert len(msgs.json()["messages"][1]["cards"]) >= 2
