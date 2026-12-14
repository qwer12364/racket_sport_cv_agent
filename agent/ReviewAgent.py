"""
羽毛球单打比赛复盘智能体（BadmintonReviewAgent，端口 3602）：
- Skill 1 (analyze_match_video): 编排异步 CV 流水线、计算 8 类指标与得失分推断、产出结构化报告 Artifact
- Skill 2 (answer_match_question): 基于 analysis_id 查库并结合 RAG 战术/规则知识回答本场比赛追问
"""

from collections.abc import AsyncIterable
from typing import Any

from langchain_core.tools import tool

from agent.BaseAgent import BaseAgent
from agent.prompt import system_prompt_config
from agent.result.ToolContext import ToolContext
from mcp_servers.rag_mcp_server import retrieve_knowledge_items
from review.pipeline_runner import MatchReviewPipelineRunner, StageCallback
from review.summarizer import SHOTS_ZH
from shared.db.repository import BadmintonRepository
from shared.db.session import get_session_factory
from util import JsonUtil


class BadmintonReviewAgent(BaseAgent):
    def __init__(self, *, session_factory=None, pipeline_runner: MatchReviewPipelineRunner | None = None):
        super().__init__()
        self.session_factory = session_factory or get_session_factory()
        self.pipeline_runner = pipeline_runner or MatchReviewPipelineRunner(session_factory=self.session_factory)

    def system_prompt(self) -> str:
        return system_prompt_config.review_system_prompt

    async def run_video_analysis(
        self,
        *,
        analysis_id: str,
        a2a_task_id: str,
        user_id: str,
        video_path: str,
        user_side: str = "near",
        sport_type: str = "badminton_singles",
        options: dict[str, Any] | None = None,
        on_stage: StageCallback | None = None,
    ) -> dict[str, Any]:
        return await self.pipeline_runner.run(
            analysis_id=analysis_id,
            a2a_task_id=a2a_task_id,
            user_id=user_id,
            video_path=video_path,
            user_side=user_side,
            sport_type=sport_type,
            options=options,
            on_stage=on_stage,
        )

    def load_match_context(self, analysis_id: str | None) -> dict[str, Any] | None:
        if not analysis_id:
            return None
        with self.session_factory() as session:
            repo = BadmintonRepository(session)
            task = repo.get_task(analysis_id)
            stats = repo.get_stats(analysis_id)
            report = repo.get_report(analysis_id)
            if task is None or stats is None or report is None:
                return None
            return {
                "analysis_id": analysis_id,
                "user_side": task.user_side,
                "title": report.title,
                "summary_markdown": report.summary_markdown,
                "report_json": report.report_json,
                "strength_tags": report.strength_tags,
                "weakness_tags": report.weakness_tags,
                "metrics": stats.metrics_json,
                "rally_outcomes": stats.rally_outcomes_json,
            }

    def tools(self, tool_ctx: ToolContext) -> list[Any]:
        session_factory = self.session_factory
        default_analysis_id = tool_ctx.analysis_id

        @tool
        def query_match_detail(analysis_id: str = "", focus: str = "overview") -> str:
            """
            查询本场比赛的结构化统计明细或逐回合得失分记录。
            参数:
                analysis_id: 比赛分析 ID（留空默认取当前绑定比赛）
                focus: overview（概览）/ rallies（逐回合明细）/ strokes（球种与击球高度）/ movement（跑动与站位）
            """
            target_id = analysis_id or default_analysis_id
            if not target_id:
                return JsonUtil.to_str({"error": "当前未绑定比赛 analysis_id，请先上传视频分析或指定比赛。"})
            with session_factory() as session:
                repo = BadmintonRepository(session)
                stats = repo.get_stats(target_id)
                report = repo.get_report(target_id)
                if not stats or not report:
                    return JsonUtil.to_str({"error": f"未找到 analysis_id={target_id} 的分析结果"})
                if focus == "rallies":
                    return JsonUtil.to_str({"user_side": report.user_side, "rally_outcomes": stats.rally_outcomes_json})
                if focus == "strokes":
                    return JsonUtil.to_str({
                        "user_side": report.user_side,
                        "stroke_mix": stats.metrics_json.get("stroke_mix", {}),
                        "contact_height": stats.metrics_json.get("contact_height_distribution", {}),
                        "tactical_patterns": stats.metrics_json.get("tactical_patterns", {}),
                    })
                if focus == "movement":
                    return JsonUtil.to_str({
                        "user_side": report.user_side,
                        "movement_summary": stats.metrics_json.get("movement_summary", {}),
                        "zone_occupancy": stats.metrics_json.get("zone_occupancy", {}),
                        "shot_flows": stats.metrics_json.get("shot_flows", {}),
                    })
                return JsonUtil.to_str({
                    "user_side": report.user_side,
                    "report_json": report.report_json,
                    "strength_tags": report.strength_tags,
                    "weakness_tags": report.weakness_tags,
                    "final_score": stats.rally_outcomes_json.get("final_score", {}),
                    "error_breakdown": stats.rally_outcomes_json.get("error_breakdown", {}),
                    "winner_stroke_breakdown": stats.rally_outcomes_json.get("winner_stroke_breakdown", {}),
                })

        @tool
        def search_badminton_rules_tactics(query: str, top_k: int = 3) -> str:
            """检索羽毛球规则、单打战术与比赛阅读权威知识（用于解释本场技战术与规则依据）。"""
            items = retrieve_knowledge_items(query=query, sources=["tactics", "technique"], top_k=top_k)
            return JsonUtil.to_str({"items": items})

        return [query_match_detail, search_badminton_rules_tactics]

    async def fallback_execute(
        self, user_text: str, tool_ctx: ToolContext
    ) -> AsyncIterable[dict[str, Any]]:
        ctx = self.load_match_context(tool_ctx.analysis_id)
        if ctx is None:
            yield {
                "content": "目前未关联到已完成的比赛分析记录。请先前往「上传复盘」页面上传一段单打比赛视频并选择我方半场，完成后即可基于本场数据追问。",
                "done": False,
            }
            yield {"content": "", "done": True}
            return

        my_side = ctx["user_side"]
        opp_side = "far" if my_side == "near" else "near"
        outcomes = ctx["rally_outcomes"] or {}
        metrics = ctx["metrics"] or {}
        score = outcomes.get("final_score", {"near": 0, "far": 0})
        errs = outcomes.get("error_breakdown", {}).get(my_side, {})
        wins = outcomes.get("winner_stroke_breakdown", {}).get(my_side, {})
        mv = metrics.get("movement_summary", {}).get(my_side, {})
        flows = metrics.get("shot_flows", {})

        win_text = "、".join(f"{SHOTS_ZH.get(k, k)} {v} 分" for k, v in wins.items()) or "暂无明显单一制胜球"
        reply = (
            f"### 本场单打复盘解答（我方视角：{my_side}）\n"
            f"- **估算比分**：我方 **{score.get(my_side, 0)} : {score.get(opp_side, 0)}** 对手"
            f"（平均置信度 {outcomes.get('avg_confidence', 0):.0%}）\n"
            f"- **得分与失误**：我方致胜球主要来自 {win_text}；"
            f"主要失分为下网 **{errs.get('net_error', 0)} 次**、出界 **{errs.get('out_of_bounds', 0)} 次**。\n"
            f"- **跑动与线路**：我方累计跑动 **{mv.get('total_distance_m', 0):.1f} 米**（均速 {mv.get('avg_speed_mps', 0):.2f} m/s），"
            f"全场直线占 **{flows.get('straight_ratio', 0):.0%}**、斜线占 **{flows.get('cross_court_ratio', 0):.0%}**。\n"
            f"- **核心优势**：{'、'.join(ctx.get('strength_tags') or ['基础相持稳定'])}\n"
            f"- **核心短板**：{'、'.join(ctx.get('weakness_tags') or ['关键分控线可继续强化'])}\n\n"
            f"针对你的问题「{user_text}」，建议优先减少上述失误球种的盲目发力，在高位击球时多结合斜线劈吊调动对手。"
        )
        yield {"content": reply, "done": False}
        yield {"content": "", "done": True}


_review_agent: BadmintonReviewAgent | None = None


def get_review_agent() -> BadmintonReviewAgent:
    global _review_agent
    if _review_agent is None:
        _review_agent = BadmintonReviewAgent()
    return _review_agent
