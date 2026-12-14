from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class YamlLoader:
    """YAML 配置文件加载器。"""

    @staticmethod
    def load(
        file_path: str | Path,
        default: Optional[Dict[str, Any]] = None,
        required_keys: Optional[list[str]] = None,
    ) -> Dict[str, Any]:
        path = Path(file_path)
        data = default.copy() if default else {}

        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            except yaml.YAMLError as e:
                raise ValueError(f"YAML 语法错误 ({path}): {e}") from e
        elif default is None:
            raise FileNotFoundError(f"配置文件缺失: {path}")

        if required_keys:
            missing = []
            for key_path in required_keys:
                current = data
                for key in key_path.split("."):
                    if isinstance(current, dict) and key in current:
                        current = current[key]
                    else:
                        missing.append(key_path)
                        break
            if missing:
                raise KeyError(f"缺少必要配置项: {', '.join(missing)}")

        return data
