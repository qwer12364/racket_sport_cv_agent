"""
羽毛球总控编排智能体（BadmintonCoordinatorAgent，端口 3601）：
- 负责自然语言意图识别与多意图编排（本场复盘追问 / 规则与战术 / 训练计划与康复 / 装备推荐 / 附近球馆）
- 涉及本场比赛复盘与短板查询 → 通过 A2A 协议委派给 BadmintonReviewAgent (:3602)
- 涉及知识库/装备/球馆 → 通过 MCP 协议调用 RAG(:3611) / Gear(:3612) / Venue(:3613) MCP Server
- 装备与球馆结果同时以结构化 DataPart 卡片返回，供前端渲染数据卡
"""

from collections.abc import AsyncIterable
import re
from typing import Any

from langchain_core.tools import tool

from agent.BaseAgent import BaseAgent
from agent.ReviewAgent import BadmintonReviewAgent
from agent.prompt import system_prompt_config
from agent.result.ToolContext import ToolContext
from agent.tool.a2a_delegate_tools import call_review_agent_a2a
from agent.tool.mcp_bridge import call_gear_mcp, call_rag_mcp, call_venue_mcp
from shared.db.repository import BadmintonRepository
from shared.db.session import get_session_factory
from util import JsonUtil


def _extract_budget(text: str) -> float | None:
    m = re.search(r"(\d{2,5})\s*(?:元|块|以内|左右|以下|预算)", text)
    if m:
        return float(m.group(1))
    m2 = re.search(r"预算\s*(\d{2,5})", text)
    if m2:
        return float(m2.group(1))
    return None


def _detect_gear_category(text: str) -> str | None:
    if any(k in text for k in ("球拍", "拍子", "拍", "天斧", "弓箭", "龙牙", "神速", "战戟", "雷霆")):
        return "球拍"
    if any(k in text for k in ("球鞋", "鞋", "护踝")):
        return "球鞋"
    if any(k in text for k in ("球线", "拉线", "磅数", "BG66", "BG80", "BG65")):
        return "球线"
    if any(k in text for k in ("羽毛球", "鹅毛", "鸭毛", "训练球", "比赛球")):
        return "羽毛球"
    return None


def _detect_play_style(text: str) -> str | None:
    if any(k in text for k in ("进攻", "重杀", "杀球", "下压")):
        return "进攻杀球"
    if any(k in text for k in ("控球", "拉吊", "网前", "细腻")):
        return "控球拉吊"
    if any(k in text for k in ("速度", "平抽", "连贯", "快")):
        return "速度连贯"
    return None


def _detect_city_district(text: str, default_city: str = "北京") -> tuple[str, str | None]:
    city = default_city or "北京"
    for c in ("北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "南京", "西安", "苏州", "天津", "重庆"):
        if c in text:
            city = c
            break
    m = re.search(r"([\u4e00-\u9fff]{2,4}(?:区|县))", text)
    district = m.group(1) if m else None
    return city, district


class BadmintonCoordinatorAgent(BaseAgent):
    def __init__(self, *, session_factory=None):
        super().__init__()
        self.session_factory = session_factory or get_session_factory()

    def system_prompt(self) -> str:
        return system_prompt_config.coordinator_system_prompt

    def tools(self, tool_ctx: ToolContext) -> list[Any]:
        session_factory = self.session_factory

        @tool
        async def delegate_match_review_qa(question: str, analysis_id: str = "") -> str:
            """
            【A2A 委派】将用户针对本场比赛的数据、失误原因、跑动或击球细节问题，通过 A2A 协议委派给 BadmintonReviewAgent。
            """
            target_id = analysis_id or tool_ctx.analysis_id
            if not target_id:
                return "当前会话尚未绑定任何已分析的比赛视频，请先提示用户前往「上传复盘」或选择一场历史比赛。"
            return await call_review_agent_a2a(
                question=question,
                analysis_id=target_id,
                user_id=tool_ctx.user_id,
                session_id=tool_ctx.session_id,
                request_id=tool_ctx.request_id,
                fallback_agent=BadmintonReviewAgent(session_factory=session_factory),
            )

        @tool
        def get_match_summary_brief(analysis_id: str = "") -> str:
            """获取已绑定比赛的轻量复盘摘要（估算比分、优势标签、短板标签），用于辅助制定训练计划或选配装备。"""
            target_id = analysis_id or tool_ctx.analysis_id
            if not target_id:
                return JsonUtil.to_str({"bound": False, "message": "未绑定比赛分析"})
            with session_factory() as session:
                report = BadmintonRepository(session).get_report(target_id)
                if not report:
                    return JsonUtil.to_str({"bound": False, "message": "比赛报告尚未生成"})
                return JsonUtil.to_str({
                    "bound": True,
                    "analysis_id": target_id,
                    "title": report.title,
                    "strength_tags": report.strength_tags,
                    "weakness_tags": report.weakness_tags,
                    "report_json": report.report_json,
                })

        @tool
        async def search_badminton_knowledge(
            query: str,
            sources: list[str] | None = None,
            top_k: int = 4,
        ) -> str:
            """
            【RAG MCP】检索羽毛球权威知识库（规则、技术、单打战术、训练计划、康复安全、装备知识）。
            sources 可选: technique, tactics, training_plan, rehab, equipment, template。
            """
            res = await call_rag_mcp(query=query, sources=sources, top_k=top_k)
            return JsonUtil.to_str(res)

        @tool
        async def query_badminton_gear(
            category: str | None = None,
            skill_level: str | None = None,
            play_style: str | None = None,
            brand: str | None = None,
            max_price: float | None = None,
            keyword: str | None = None,
            limit: int = 4,
        ) -> str:
            """
            【Gear MCP】查询后台 MySQL 羽毛球商品库，返回结构化装备数据卡（自动在前端以商品卡渲染）。
            category 可选：球拍 / 球鞋 / 羽毛球 / 球线。
            """
            res = await call_gear_mcp(
                category=category,
                skill_level=skill_level,
                play_style=play_style,
                brand=brand,
                max_price=max_price,
                keyword=keyword,
                limit=limit,
                session_factory=session_factory,
            )
            return JsonUtil.to_str(res)

        @tool
        async def search_nearby_badminton_venues(
            city: str = "",
            district: str | None = None,
            keyword: str = "羽毛球馆",
            limit: int = 4,
        ) -> str:
            """
            【Venue MCP】搜索附近羽毛球馆（配置高德 Key 走高德实时接口，未配置返回示例球馆卡片）。
            """
            loc = tool_ctx.location or {}
            eff_city = city or str(loc.get("city") or tool_ctx.user_profile.get("city") or "北京")
            res = await call_venue_mcp(
                city=eff_city,
                district=district or loc.get("district"),
                keyword=keyword,
                longitude=loc.get("longitude"),
                latitude=loc.get("latitude"),
                limit=limit,
            )
            return JsonUtil.to_str(res)

        return [
            delegate_match_review_qa,
            get_match_summary_brief,
            search_badminton_knowledge,
            query_badminton_gear,
            search_nearby_badminton_venues,
        ]

    @staticmethod
    def detect_intents(text: str, has_analysis: bool) -> list[str]:
        intents: list[str] = []
        if has_analysis and any(
            k in text
            for k in ("这场", "本场", "刚才", "复盘", "失分", "丢分", "比分", "失误", "跑动", "球种", "杀球", "下网", "出界")
        ):
            intents.append("match_review")
        if any(k in text for k in ("训练", "计划", "课表", "体能", "提升", "怎么练", "练习", "热身", "康复", "膝盖", "手腕", "受伤")):
            intents.append("training")
        if any(k in text for k in ("球拍", "拍子", "球鞋", "装备", "羽毛球", "球线", "推荐", "买", "预算", "拉线", "磅数")):
            if not ("球馆" in text and "拍" not in text and "鞋" not in text and "装备" not in text):
                intents.append("gear")
        if any(k in text for k in ("球馆", "场地", "附近", "球场", "订场", "哪打球", "打球的地方")):
            intents.append("venue")
        if any(k in text for k in ("规则", "发球", "压线", "战术", "拉吊", "步伐", "步法", "反手", "高远", "吊球", "网前")):
            if "match_review" not in intents and "training" not in intents:
                intents.append("knowledge")
        if not intents:
            intents.append("match_review" if has_analysis else "knowledge")
        return intents

    async def fallback_execute(
        self, user_text: str, tool_ctx: ToolContext
    ) -> AsyncIterable[dict[str, Any]]:
        """
        离线/无 DeepSeek Key 时的完整多意图编排兜底：
        同样走真实 A2A 委派（ReviewAgent）与真实 MCP 调用（RAG/Gear/Venue），确保卡片与数据闭环可演示、可测试。
        """
        intents = self.detect_intents(user_text, bool(tool_ctx.analysis_id))
        sections: list[str] = []

        if "match_review" in intents and tool_ctx.analysis_id:
            review_ans = await call_review_agent_a2a(
                question=user_text,
                analysis_id=tool_ctx.analysis_id,
                user_id=tool_ctx.user_id,
                session_id=tool_ctx.session_id,
                request_id=tool_ctx.request_id,
                fallback_agent=BadmintonReviewAgent(session_factory=self.session_factory),
            )
            sections.append(review_ans)

        if "training" in intents:
            sources = ["rehab"] if any(k in user_text for k in ("伤", "痛", "康复", "热身")) else ["training_plan", "technique"]
            rag_res = await call_rag_mcp(query=user_text, sources=sources, top_k=2)
            snippets = rag_res.get("items") or []
            profile = tool_ctx.user_profile or {}
            brief_weaknesses = []
            if tool_ctx.analysis_id:
                with self.session_factory() as session:
                    rep = BadmintonRepository(session).get_report(tool_ctx.analysis_id)
                    if rep:
                        brief_weaknesses = rep.weakness_tags or []
            ref_text = "\n".join(
                f"- **[{s.get('heading_path') or s.get('source')}]**：{s.get('content', '')[:220]}"
                for s in snippets
            )
            weak_line = f"结合本场诊断短板（{'、'.join(brief_weaknesses)}）与" if brief_weaknesses else "结合"
            sections.append(
                f"### 个性化训练与提升建议\n"
                f"{weak_line}你的档案（水平：{profile.get('skill_level', '业余中级')}，打法：{profile.get('play_style', '拉吊突击')}），参考羽毛球知识库建议如下：\n"
                f"{ref_text or '- 建议安排每周 2-3 次专项多球与步法训练，循序渐进。'}"
            )

        if "knowledge" in intents:
            rag_res = await call_rag_mcp(query=user_text, sources=["tactics", "technique"], top_k=3)
            snippets = rag_res.get("items") or []
            ref_text = "\n".join(
                f"- **[{s.get('heading_path') or s.get('source')}]**：{s.get('content', '')[:260]}"
                for s in snippets
            )
            sections.append(f"### 羽毛球知识库解答\n{ref_text or '未检索到直接匹配条目，你可以尝试补充更具体的单打技术或规则关键词。'}")

        if "gear" in intents:
            category = _detect_gear_category(user_text) or "球拍"
            play_style = _detect_play_style(user_text)
            max_price = _extract_budget(user_text)
            gear_res = await call_gear_mcp(
                category=category,
                play_style=play_style,
                max_price=max_price,
                limit=4,
                session_factory=self.session_factory,
            )
            yield {"content": "", "done": False, "card": gear_res}
            items = gear_res.get("items") or []
            names = "、".join(f"{it['brand']} {it['model_name']}(¥{it['price']:.0f})" for it in items[:3])
            sections.append(
                f"### 装备选型建议\n"
                f"已为你从后台商品库筛选出 **{len(items)} 款**高匹配度{category}（详见下方数据卡）：{names}。\n"
                f"建议结合自身发力基础选择合适的重量规格与拉线磅数（业余中级推荐 24-26 lbs）。"
            )

        if "venue" in intents:
            loc = tool_ctx.location or {}
            default_city = str(loc.get("city") or tool_ctx.user_profile.get("city") or "北京")
            city, district = _detect_city_district(user_text, default_city)
            venue_res = await call_venue_mcp(
                city=city,
                district=district or loc.get("district"),
                longitude=loc.get("longitude"),
                latitude=loc.get("latitude"),
                limit=4,
            )
            yield {"content": "", "done": False, "card": venue_res}
            sections.append(
                f"### {city}{district or ''}附近羽毛球馆推荐\n"
                f"已为你找到 **{venue_res.get('count', 0)} 家**球馆（详见下方球馆卡片），优先推荐层高充足、侧灯无眩光且采用专业地胶的场馆。"
            )

        final_text = "\n\n".join(s for s in sections if s.strip()) or "你好！我是你的羽毛球单打 AI 助手，可以帮你做比赛视频复盘、解答规则战术、定制训练计划、推荐装备卡片和查询附近球馆。"
        yield {"content": final_text, "done": False}
        yield {"content": "", "done": True}


_coordinator_agent: BadmintonCoordinatorAgent | None = None


def get_coordinator_agent() -> BadmintonCoordinatorAgent:
    global _coordinator_agent
    if _coordinator_agent is None:
        _coordinator_agent = BadmintonCoordinatorAgent()
    return _coordinator_agent
