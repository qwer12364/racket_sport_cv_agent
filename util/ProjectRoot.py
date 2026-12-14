import sys
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def get_project_root(
    start: Path | None = None,
    markers: tuple[str, ...] = ("application.yml", "pyproject.toml", ".git", "main.py"),
) -> Path:
    """自动查找项目根目录。"""
    if start is None:
        start = Path(__file__).resolve()
    elif not isinstance(start, Path):
        start = Path(start).resolve()

    for parent in [start, *start.parents]:
        if any((parent / marker).exists() for marker in markers):
            return parent
    return start.parent


def add_project_root_to_sys_path() -> Path:
    root = get_project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
