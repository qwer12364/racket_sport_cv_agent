"""
基于 CV 统计指标 + 得失分推断 + 用户视角(near/far) + B3 赛后复盘模板生成结构化复盘报告。
支持 DeepSeek (deepseek-v4-flash) 与离线 Mock 确定性回退。
"""

import asyncio
from typing import Any

from langchain_openai import ChatOpenAI

from config import config_manager, logger
from review.analytics_engine import AnalyticsOutput
from review.rally_outcome import RallyOutcomeSummary
from util.HttpClientUtil import httpx_client_kwargs

SHOTS_ZH = {
    "serve": "发球",
    "clear": "高远球",
    "drop": "吊球",
    "smash": "杀球",
    "drive": "平抽",
    "net_shot": "网前球",
    "lift": "挑球",
    "push": "推球",
    "other": "其他击球",
}
HEIGHTS_ZH = {"high": "高位", "mid": "中位", "low": "低位", "unknown": "未知"}


def format_statistics(
    metrics: AnalyticsOutput,
    outcomes: RallyOutcomeSummary,
    user_side: str = "near",
) -> str:
    my_side = "near" if user_side == "near" else "far"
    opp_side = "far" if my_side == "near" else "near"
    side_labels = {my_side: "我方", opp_side: "对手"}

    lines = [
        f"【比分估算】我方 {outcomes.final_score[my_side]} : {outcomes.final_score[opp_side]} 对手"
        f"（共 {outcomes.total_rallies} 个回合，平均置信度 {outcomes.avg_confidence:.0%}，待确认 {outcomes.uncertain_count} 分）"
    ]

    for side in (my_side, opp_side):
        label = side_labels[side]
        mv = metrics.movement_summary.get(side)
        if mv:
            lines.append(
                f"{label}跑动｜总距离 {mv.total_distance_m:.1f} 米，平均速度 {mv.avg_speed_mps:.2f} 米/秒，峰值速度 {mv.peak_speed_mps:.2f} 米/秒"
            )
        shots = sorted(metrics.stroke_mix.get(side, {}).items(), key=lambda kv: -kv[1].count)
        mix = "、".join(f"{SHOTS_ZH.get(k, k)} {v.count} 次({v.pct:.0f}%)" for k, v in shots if v.count)
        lines.append(f"{label}球种构成｜{mix or '暂无样本'}")

        heights = metrics.contact_height_distribution.get(side, {})
        h_str = "、".join(
            f"{HEIGHTS_ZH[k]} {heights[k].count} 次({heights[k].pct:.0f}%)"
            for k in ("high", "mid", "low")
            if k in heights and heights[k].count > 0
        )
        lines.append(f"{label}击球点高度｜{h_str or '暂无样本'}")

        win_shots = outcomes.winner_stroke_breakdown.get(side, {})
        win_str = "、".join(f"{SHOTS_ZH.get(k, k)} {v} 分" for k, v in sorted(win_shots.items(), key=lambda x: -x[1]))
        err = outcomes.error_breakdown.get(side, {})
        lines.append(
            f"{label}得失分拆解｜致胜球({win_str or '无'})；失误：下网 {err.get('net_error', 0)} 次、出界 {err.get('out_of_bounds', 0)} 次"
        )

    flows = metrics.shot_flows
    if flows.flows:
        lines.append(f"线路分布｜直线 {flows.straight_ratio:.0%}，斜线 {flows.cross_court_ratio:.0%}")

    for size, pats in ((2, metrics.tactical_patterns.two_shot), (3, metrics.tactical_patterns.three_shot)):
        if pats:
            combo = "、".join(
                f"{' → '.join(SHOTS_ZH.get(s, s) for s, _ in p.sequence)}({p.count}次)" for p in pats[:3]
            )
            lines.append(f"常见 {size} 拍套路｜{combo}")

    return "\n".join(lines)


def extract_strength_and_weakness_tags(
    metrics: AnalyticsOutput,
    outcomes: RallyOutcomeSummary,
    user_side: str = "near",
) -> tuple[list[str], list[str]]:
    my_side = "near" if user_side == "near" else "far"
    opp_side = "far" if my_side == "near" else "near"
    strengths: list[str] = []
    weaknesses: list[str] = []

    my_err = outcomes.error_breakdown.get(my_side, {})
    if my_err.get("net_error", 0) >= 1:
        weaknesses.append("网前下网失误偏多")
    if my_err.get("out_of_bounds", 0) >= 1:
        weaknesses.append("击球出界控线不稳")

    my_wins = outcomes.winner_stroke_breakdown.get(my_side, {})
    if my_wins:
        top_win = max(my_wins.items(), key=lambda kv: kv[1])[0]
        strengths.append(f"{SHOTS_ZH.get(top_win, top_win)}得分效率突出")

    my_heights = metrics.contact_height_distribution.get(my_side, {})
    high_pct = my_heights["high"].pct if "high" in my_heights else 0.0
    low_pct = my_heights["low"].pct if "low" in my_heights else 0.0
    if high_pct >= 45:
        strengths.append("高位主动抢点击球意识好")
    elif low_pct >= 35:
        weaknesses.append("低位被动击球占比偏高")

    my_mv = metrics.movement_summary.get(my_side)
    opp_mv = metrics.movement_summary.get(opp_side)
    if my_mv and opp_mv and my_mv.avg_speed_mps >= opp_mv.avg_speed_mps:
        strengths.append("全场步法移动积极")
    elif my_mv and opp_mv and my_mv.avg_speed_mps < opp_mv.avg_speed_mps * 0.9:
        weaknesses.append("启动与回动速度偏慢")

    if metrics.shot_flows.flows and metrics.shot_flows.straight_ratio > 0.78:
        weaknesses.append("线路偏单一（直线过多）")

    if not strengths:
        strengths.append("多拍相持基础稳定")
    if not weaknesses:
        weaknesses.append("关键分主动变线能力可进一步提升")
    return strengths[:4], weaknesses[:4]


class MatchSummarizer:
    """支持 DeepSeek (deepseek-v4-flash) 与离线 Mock 的结构化复盘报告生成器。"""

    def __init__(self, provider: str | None = None):
        self.provider = (provider or str(config_manager.get("ai.provider", "deepseek"))).strip().lower()
        self.model_name = str(config_manager.get("ai.deepseek.model", "deepseek-v4-flash"))
        self.api_key = str(config_manager.get("ai.deepseek.api-key", "") or "")
        self.base_url = str(config_manager.get("ai.deepseek.base-url", "https://api.deepseek.com/v1"))
        self.timeout = config_manager.get_float("ai.deepseek.timeout", 60.0)

    def _use_real_llm(self) -> bool:
        return (
            self.provider != "mock"
            and bool(self.api_key)
            and self.api_key != "your_deepseek_api_key_here"
        )

    async def generate_report(
        self,
        metrics: AnalyticsOutput,
        outcomes: RallyOutcomeSummary,
        *,
        user_side: str = "near",
        user_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        stats_text = format_statistics(metrics, outcomes, user_side=user_side)
        strengths, weaknesses = extract_strength_and_weakness_tags(metrics, outcomes, user_side=user_side)
        my_side = "near" if user_side == "near" else "far"
        opp_side = "far" if my_side == "near" else "near"

        if self._use_real_llm():
            try:
                summary_md = await self._call_deepseek(stats_text, user_profile or {})
            except Exception as exc:
                logger.warning(f"DeepSeek 报告生成失败，自动降级为结构化模板报告: {exc}")
                summary_md = self._deterministic_markdown(metrics, outcomes, my_side, opp_side, strengths, weaknesses)
        else:
            summary_md = self._deterministic_markdown(metrics, outcomes, my_side, opp_side, strengths, weaknesses)

        title = f"羽毛球单打复盘报告（估算比分 {outcomes.final_score[my_side]}:{outcomes.final_score[opp_side]}）"
        report_json = {
            "title": title,
            "user_side": my_side,
            "estimated_score": {
                "me": outcomes.final_score[my_side],
                "opponent": outcomes.final_score[opp_side],
                "total_rallies": outcomes.total_rallies,
                "avg_confidence": outcomes.avg_confidence,
            },
            "stats_brief": stats_text,
            "strength_tags": strengths,
            "weakness_tags": weaknesses,
            "action_items": [
                f"针对「{w}」安排 2-3 次专项多球或半场限制练习" for w in weaknesses[:3]
            ],
        }
        return {
            "title": title,
            "summary_markdown": summary_md,
            "report_json": report_json,
            "strength_tags": strengths,
            "weakness_tags": weaknesses,
        }

    async def _call_deepseek(self, stats_text: str, user_profile: dict[str, Any]) -> str:
        llm = ChatOpenAI(
            model=self.model_name,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=0.3,
            timeout=self.timeout,
            max_retries=1,
            **({"openai_proxy": None} if "127.0.0.1" in self.base_url else {}),
        )
        profile_line = (
            f"球员档案：水平={user_profile.get('skill_level', '业余中级')}，"
            f"打法={user_profile.get('play_style', '拉吊突击')}，"
            f"目标={user_profile.get('training_goal', '提升综合单打能力')}"
        )
        system_prompt = (
            "你是一位资深羽毛球单打教练。请严格基于输入数据，参考 B3 赛后复盘卡结构输出中文 Markdown 复盘报告，"
            "包含：1) 比赛概览与比分估算说明（注明为基于CV落点与发球规则的估算值）；2) 核心优势；3) 关键失分与短板诊断；"
            "4) 跑动与线路节奏评价；5) 下阶段 3 条可执行训练建议。禁止编造输入中没有出现的数据。"
        )
        async with asyncio.timeout(self.timeout):
            resp = await llm.ainvoke([("system", system_prompt), ("human", f"{profile_line}\n\n{stats_text}")])
        text = str(resp.content).strip()
        if not text:
            raise ValueError("DeepSeek 返回空摘要")
        return text

    @staticmethod
    def _deterministic_markdown(
        metrics: AnalyticsOutput,
        outcomes: RallyOutcomeSummary,
        my_side: str,
        opp_side: str,
        strengths: list[str],
        weaknesses: list[str],
    ) -> str:
        my_score = outcomes.final_score[my_side]
        opp_score = outcomes.final_score[opp_side]
        my_mv = metrics.movement_summary[my_side]
        opp_mv = metrics.movement_summary[opp_side]
        my_err = outcomes.error_breakdown[my_side]
        my_wins = outcomes.winner_stroke_breakdown[my_side]
        win_desc = "、".join(f"{SHOTS_ZH.get(k, k)}({v}分)" for k, v in my_wins.items()) or "暂未统计到明显单一杀手锏"

        return (
            f"## 1. 比赛概览（B3 赛后复盘卡）\n"
            f"- **估算比分**：我方 **{my_score} : {opp_score}** 对手（共 {outcomes.total_rallies} 个回合，规则校验后平均置信度 **{outcomes.avg_confidence:.0%}**；如有压线球误差可在下方回合表手动校正）。\n"
            f"- **主要得分手段**：{win_desc}。\n"
            f"- **主要失分构成**：下网失误 **{my_err.get('net_error', 0)} 次**，出界失误 **{my_err.get('out_of_bounds', 0)} 次**。\n\n"
            f"## 2. 技术与跑动亮点\n"
            + "\n".join(f"- {s}" for s in strengths)
            + f"\n- 跑动对比：我方累计跑动 **{my_mv.total_distance_m:.1f} 米**（均速 {my_mv.avg_speed_mps:.2f} m/s），对手 **{opp_mv.total_distance_m:.1f} 米**（均速 {opp_mv.avg_speed_mps:.2f} m/s）。\n\n"
            f"## 3. 核心短板诊断\n"
            + "\n".join(f"- {w}" for w in weaknesses)
            + f"\n- 线路倾向：本场直线球占 **{metrics.shot_flows.straight_ratio:.0%}**，斜线球占 **{metrics.shot_flows.cross_court_ratio:.0%}**。\n\n"
            f"## 4. 下阶段训练建议\n"
            f"1. **针对失误控线**：进行半场底线/边线定点多球练习，强调击球瞬间收拍稳定与落点留余量。\n"
            f"2. **针对网前质量**：安排网前搓放结合勾对角练习，保持拍头高于网口减少下网。\n"
            f"3. **衔接与启动步**：结合本场高频拍序组合，做 3 拍连贯对抗（如高远/拉吊 → 突击杀球 → 跟进封网）。\n"
        )
