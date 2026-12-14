from pathlib import Path

from config import logger

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


class SystemPromptConfig:
    """本地 Prompt 配置管理器（已移除 Nacos 强依赖，支持按文件名加载 Markdown 提示词）。"""

    def __init__(self, prompts_dir: Path = _PROMPTS_DIR):
        self.prompts_dir = prompts_dir
        self._cache: dict[str, str] = {}

    def get(self, name: str, default: str = "") -> str:
        path = self.prompts_dir / f"{name}.md"
        if path.exists():
            content = path.read_text(encoding="utf-8").strip()
            self._cache[name] = content
            return content
        if name in self._cache:
            return self._cache[name]
        logger.warning(f"未找到本地提示词文件: {path}，使用默认提示词")
        return default

    @property
    def review_system_prompt(self) -> str:
        return self.get("review_system")

    @property
    def coordinator_system_prompt(self) -> str:
        return self.get("coordinator_system")


system_prompt_config = SystemPromptConfig()
