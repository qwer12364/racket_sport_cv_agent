import os
import re
from typing import Any, Dict

from dotenv import load_dotenv

from util import YamlLoader, get_project_root

_ENV_PATTERN = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)(?::(.*))?\}$")


class ConfigManager:
    """
    单例配置管理器（复用并升级自 agent_center_a2a）：
    - 自动加载项目根目录 .env 与 application.yml
    - 支持点分路径访问，如 'ai.deepseek.model'
    - 支持 ${ENV_VAR} 与 ${ENV_VAR:default_val} 占位符解析
    """

    _instance = None
    _config: Dict[str, Any] | None = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load_config(self, file_path: str = "application.yml", default=None, required_keys=None):
        if self._config is None:
            root = get_project_root()
            load_dotenv(root / ".env", override=False)
            self._config = YamlLoader.load(
                file_path=root / file_path,
                default=default,
                required_keys=required_keys,
            )
        return self._config

    def reload(self, file_path: str = "application.yml"):
        self._config = None
        return self.load_config(file_path=file_path)

    def get_config(self) -> Dict[str, Any]:
        if self._config is None:
            raise RuntimeError("配置尚未加载，请先调用 load_config 方法")
        return self._config

    @staticmethod
    def _resolve_value(val: Any, fallback: Any = None) -> Any:
        if isinstance(val, str):
            match = _ENV_PATTERN.match(val.strip())
            if match:
                env_name, env_default = match.group(1), match.group(2)
                resolved = os.getenv(env_name)
                if resolved is not None and resolved != "":
                    return resolved
                if env_default is not None:
                    return env_default
                return fallback
        return val

    def get(self, key_path: str, default: Any = None) -> Any:
        if self._config is None:
            raise RuntimeError("配置尚未加载，请先调用 load_config 方法")

        current: Any = self._config
        try:
            for key in key_path.split("."):
                current = current[key]
            return self._resolve_value(current, default)
        except (KeyError, TypeError):
            return default

    def get_int(self, key_path: str, default: int = 0) -> int:
        val = self.get(key_path, default)
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    def get_float(self, key_path: str, default: float = 0.0) -> float:
        val = self.get(key_path, default)
        try:
            return float(val)
        except (TypeError, ValueError):
            return default


config_manager = ConfigManager()
config_manager.load_config()
