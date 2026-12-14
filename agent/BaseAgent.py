"""
基础智能体抽象基类（复用并修复自 agent_center_a2a/agent/BaseAgent.py）：
- 修复 message.meta -> message.metadata
- 修复 system_prompt().format(**params)
- 默认接入 DeepSeek (deepseek-v4-flash) OpenAI 兼容接口
- 兼容 LangChain tool-calling loop（支持多轮历史消息与 ToolContext 透传）
- 若未配置有效 DEEPSEEK_API_KEY 或 LLM_PROVIDER=mock，子类可提供确定性 fallback_execute，保证离线可测试、可演示
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterable
from typing import Any

from a2a.types import Message
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from agent.result.ToolContext import ToolContext
from config import config_manager, logger
from shared.a2a_utils import get_message_text, struct_to_dict


class BaseAgent(ABC):
    def __init__(self, provider: str | None = None):
        cfg = config_manager
        self.provider = (provider or str(cfg.get("ai.provider", "deepseek"))).strip().lower()
        self.model_name = str(cfg.get("ai.deepseek.model", "deepseek-v4-flash"))
        self.api_key = str(cfg.get("ai.deepseek.api-key", "") or "")
        self.base_url = str(cfg.get("ai.deepseek.base-url", "https://api.deepseek.com/v1"))
        self.temperature = cfg.get_float("ai.deepseek.temperature", 0.4)
        self.timeout = cfg.get_int("ai.deepseek.timeout", 60)

        self._llm: ChatOpenAI | None = None

    def is_llm_ready(self) -> bool:
        import os

        eff_provider = (os.getenv("LLM_PROVIDER") or self.provider).strip().lower()
        return (
            eff_provider != "mock"
            and bool(self.api_key)
            and self.api_key != "your_deepseek_api_key_here"
        )

    def get_llm(self) -> ChatOpenAI:
        if self._llm is None:
            self._llm = ChatOpenAI(
                model=self.model_name,
                api_key=self.api_key,
                base_url=self.base_url,
                temperature=self.temperature,
                timeout=self.timeout,
                max_retries=1,
            )
        return self._llm

    @abstractmethod
    def system_prompt(self) -> str:
        pass

    def tools(self, tool_ctx: ToolContext) -> list[Any]:
        """返回绑定了运行时上下文的工具列表（子类覆盖）。"""
        return []

    def system_prompt_params(self, tool_ctx: ToolContext) -> dict[str, Any]:
        return {}

    async def fallback_execute(
        self, user_text: str, tool_ctx: ToolContext
    ) -> AsyncIterable[dict[str, Any]]:
        """当 DeepSeek 未配置或调用异常时的降级实现（子类可覆写）。"""
        yield {
            "content": "当前处于离线演示模式（未配置 DEEPSEEK_API_KEY），请在 `.env` 中填入密钥以启用完整大模型推理。",
            "done": False,
        }
        yield {"content": "", "done": True}

    @staticmethod
    def _extract_context(message: Message) -> ToolContext:
        meta = struct_to_dict(getattr(message, "metadata", None))
        return ToolContext(
            user_id=str(meta.get("user_id") or "default_user"),
            session_id=str(meta.get("session_id") or ""),
            analysis_id=meta.get("analysis_id"),
            request_id=str(meta.get("request_id") or ""),
            location=meta.get("location") if isinstance(meta.get("location"), dict) else {},
            user_profile=meta.get("user_profile") if isinstance(meta.get("user_profile"), dict) else {},
        )

    @staticmethod
    def _build_history_messages(message: Message) -> list[BaseMessage]:
        meta = struct_to_dict(getattr(message, "metadata", None))
        history = meta.get("history") or []
        msgs: list[BaseMessage] = []
        for item in history[-10:]:
            role = item.get("role")
            content = str(item.get("content") or "")
            if not content:
                continue
            if role == "user":
                msgs.append(HumanMessage(content=content))
            elif role == "assistant":
                msgs.append(AIMessage(content=content))
        return msgs

    def _render_system_prompt(self, tool_ctx: ToolContext) -> str:
        raw = self.system_prompt()
        params = self.system_prompt_params(tool_ctx)
        if params:
            try:
                return raw.format(**params)
            except Exception:
                return raw
        return raw

    async def execute(self, message: Message) -> AsyncIterable[dict[str, Any]]:
        """流式执行 Agent（支持多步 ReAct Tool Calling + 结构化工具事件透传）。"""
        user_text = get_message_text(message)
        tool_ctx = self._extract_context(message)

        if not self.is_llm_ready():
            async for ev in self.fallback_execute(user_text, tool_ctx):
                yield ev
            return

        tools = self.tools(tool_ctx)
        tool_map = {t.name: t for t in tools}
        llm = self.get_llm()
        bound_llm = llm.bind_tools(tools) if tools else llm

        messages: list[BaseMessage] = [
            SystemMessage(content=self._render_system_prompt(tool_ctx)),
            *self._build_history_messages(message),
            HumanMessage(content=user_text),
        ]

        try:
            max_rounds = 5
            for _ in range(max_rounds):
                # 若本轮可能调工具，先调用 ainvoke 判断是否产生 tool_calls；无 tool_calls 则直接输出文本
                # 为保持流式体验，先流式收集 chunk 与 tool_call_chunks
                collected_content = ""
                gathered_msg = None
                async for chunk in bound_llm.astream(messages):
                    gathered_msg = chunk if gathered_msg is None else (gathered_msg + chunk)
                    if chunk.content:
                        text_piece = chunk.content if isinstance(chunk.content, str) else str(chunk.content)
                        if text_piece:
                            collected_content += text_piece
                            yield {"content": text_piece, "done": False}

                if gathered_msg is None:
                    break

                tool_calls = getattr(gathered_msg, "tool_calls", None) or []
                if not tool_calls:
                    break

                messages.append(
                    AIMessage(content=collected_content, tool_calls=tool_calls)
                )

                for tc in tool_calls:
                    name = tc.get("name", "")
                    args = tc.get("args", {})
                    call_id = tc.get("id", name)
                    tool_obj = tool_map.get(name)
                    if tool_obj is None:
                        tool_output = f'{{"error": "Unknown tool: {name}"}}'
                    else:
                        try:
                            tool_output = await tool_obj.ainvoke(args)
                        except Exception as exc:
                            logger.warning(f"工具 {name} 执行失败: {exc}")
                            tool_output = f'{{"error": "{exc}"}}'
                    out_str = tool_output if isinstance(tool_output, str) else str(tool_output)
                    yield {"content": out_str, "done": False, "tool": True, "name": name}
                    messages.append(ToolMessage(content=out_str, tool_call_id=call_id, name=name))

            yield {"content": "", "done": True}
        except Exception as exc:
            logger.error(f"DeepSeek 执行异常，切换本地兜底: {exc}", exc_info=True)
            async for ev in self.fallback_execute(user_text, tool_ctx):
                yield ev
