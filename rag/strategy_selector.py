"""
迁移并修复自 EduRag/rag_qa/core/strategy_selector.py：
1. 修复 _sub_search 把 LLM 返回字符串逐字符遍历的严重 Bug（改为按行/编号列表解析）
2. 全部三种策略（直接检索 / 子查询拆分 / HyDE）均透传 sources 领域过滤参数
3. 复用单例 BadmintonVectorStore，不重复实例化 2.2GB 模型
"""

import re
import threading

from langchain_openai import ChatOpenAI

from config import config_manager, logger
from rag.document_processor import ChunkDocument
from rag.vector_store import BadmintonVectorStore, get_vector_store


class StrategySelector:
    def __init__(self, vector_store: BadmintonVectorStore | None = None):
        self.vector_store = vector_store or get_vector_store()
        self.provider = str(config_manager.get("ai.provider", "deepseek")).strip().lower()
        self.api_key = str(config_manager.get("ai.deepseek.api-key", "") or "")
        self.base_url = str(config_manager.get("ai.deepseek.base-url", "https://api.deepseek.com/v1"))
        self.model_name = str(config_manager.get("ai.deepseek.model", "deepseek-v4-flash"))
        self._llm: ChatOpenAI | None = None

    def _has_llm(self) -> bool:
        return self.provider != "mock" and bool(self.api_key) and self.api_key != "your_deepseek_api_key_here"

    def _get_llm(self) -> ChatOpenAI | None:
        if not self._has_llm():
            return None
        if self._llm is None:
            self._llm = ChatOpenAI(
                model=self.model_name,
                api_key=self.api_key,
                base_url=self.base_url,
                temperature=0.2,
                timeout=30,
                max_retries=1,
            )
        return self._llm

    def _call_llm(self, prompt: str) -> str:
        llm = self._get_llm()
        if llm is None:
            return "直接检索"
        try:
            resp = llm.invoke(prompt)
            return str(resp.content).strip()
        except Exception as exc:
            logger.warning(f"RAG 策略选择 LLM 调用失败，回退直接检索: {exc}")
            return "直接检索"

    @staticmethod
    def _parse_subqueries(raw: str, fallback_query: str) -> list[str]:
        """正确解析多行或编号子查询列表，避免 EduRag 逐字符遍历 Bug。"""
        lines = []
        for line in raw.splitlines():
            cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.、)])\s*", "", line).strip()
            if len(cleaned) >= 2:
                lines.append(cleaned)
        return lines[:4] if lines else [fallback_query]

    def retrieve(
        self,
        query: str,
        *,
        sources: list[str] | None = None,
        top_k: int = 4,
        enable_llm_strategy: bool = True,
    ) -> list[ChunkDocument]:
        if not query or not query.strip():
            return []

        strategy = "直接检索"
        if enable_llm_strategy and self._has_llm() and len(query.strip()) > 12:
            select_prompt = (
                "请判断以下羽毛球相关问题最适合哪种检索策略，只输出以下三个词之一："
                "直接检索、子查询检索、假设问题检索。\n"
                "- 问题包含多个子问题或对比时选「子查询检索」\n"
                "- 问题描述抽象/偏经验或原理时选「假设问题检索」\n"
                "- 其余情况选「直接检索」\n"
                f"用户问题：{query}"
            )
            strategy = self._call_llm(select_prompt)

        if "子查询" in strategy:
            docs = self._sub_search(query, sources=sources, top_k=top_k)
        elif "假设" in strategy:
            docs = self._hyde_search(query, sources=sources, top_k=top_k)
        else:
            docs = self.vector_store.hybrid_search_with_reranker(
                query=query, top_m=top_k, sources=sources
            )
        return docs[:top_k]

    def _sub_search(
        self, query: str, *, sources: list[str] | None, top_k: int
    ) -> list[ChunkDocument]:
        prompt = f"请将下面的羽毛球问题拆分为 2-3 个简洁的独立检索子问题，每行输出一条，不要解释：\n{query}"
        raw = self._call_llm(prompt)
        sub_queries = self._parse_subqueries(raw, query)

        seen: dict[str, ChunkDocument] = {}
        for sq in sub_queries:
            hits = self.vector_store.hybrid_search_with_reranker(
                query=sq, top_m=top_k, sources=sources
            )
            for doc in hits:
                seen.setdefault(doc.page_content, doc)
        return list(seen.values())[:top_k]

    def _hyde_search(
        self, query: str, *, sources: list[str] | None, top_k: int
    ) -> list[ChunkDocument]:
        prompt = f"作为羽毛球教练，请用 100 字左右简明写出下面问题的参考答案要点（用于向量检索）：\n{query}"
        hypo = self._call_llm(prompt)
        effective_query = hypo if len(hypo) >= 10 else query
        return self.vector_store.hybrid_search_with_reranker(
            query=effective_query, top_m=top_k, sources=sources
        )


_selector_lock = threading.Lock()
_selector_instance: StrategySelector | None = None


def get_strategy_selector() -> StrategySelector:
    global _selector_instance
    if _selector_instance is None:
        with _selector_lock:
            if _selector_instance is None:
                _selector_instance = StrategySelector()
    return _selector_instance
