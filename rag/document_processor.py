"""
补全 EduRag 缺失的文档处理器：
- 扫描知识目录，根据一级子目录自动打上 source 分类标签（跳过 07_en 英文对照库）
- Markdown 按标题层级切分父块（保留完整章节上下文与标题路径）
- 父块再按中文句末/换行递归切分为约 300 字子块（带 50 字重叠），关联 parent_id 与 parent_content
"""

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
from pathlib import Path
import re
from typing import Any

from common import RAG_SOURCE_MAP
from config import config_manager, logger

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_SKIP_DIR_PREFIXES = ("07_en",)


@dataclass
class ChunkDocument:
    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def infer_source_from_path(root: Path, file_path: Path) -> str | None:
    try:
        rel = file_path.relative_to(root)
    except ValueError:
        return "technique"
    parts = rel.parts
    if not parts:
        return "technique"
    top_dir = parts[0]
    if any(top_dir.startswith(prefix) for prefix in _SKIP_DIR_PREFIXES):
        return None
    if top_dir in RAG_SOURCE_MAP:
        return RAG_SOURCE_MAP[top_dir]
    # 兼容直接按简短目录名存放
    for folder_name, source_tag in RAG_SOURCE_MAP.items():
        if top_dir == source_tag or top_dir.startswith(folder_name[:12]):
            return source_tag
    if "rule" in file_path.stem.lower() or "bwf" in file_path.stem.lower():
        return "tactics"
    return "technique"


def _split_markdown_sections(text: str, doc_title: str) -> list[tuple[str, str]]:
    """按 Markdown 标题切分为 (heading_path, section_text) 列表。"""
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        content = "\n".join(buf).strip()
        if content:
            path = " > ".join([doc_title, *(h for _, h in heading_stack)])
            sections.append((path, content))
        buf.clear()

    for line in text.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            buf.append(line)
        else:
            buf.append(line)
    flush()
    return sections or [(doc_title, text.strip())]


def _recursive_chinese_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", "。", "！", "？", "；", "，", " "]
    pieces: list[str] = [text]
    for sep in separators:
        next_pieces: list[str] = []
        for piece in pieces:
            if len(piece) <= chunk_size:
                next_pieces.append(piece)
            else:
                parts = [p.strip() for p in piece.split(sep) if p.strip()]
                if len(parts) <= 1:
                    next_pieces.append(piece)
                else:
                    next_pieces.extend(p + (sep if sep in "。！？；" else "") for p in parts)
        pieces = next_pieces
        if all(len(p) <= chunk_size for p in pieces):
            break

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if len(piece) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            step = max(1, chunk_size - overlap)
            for i in range(0, len(piece), step):
                chunks.append(piece[i : i + chunk_size].strip())
            continue
        if len(current) + len(piece) + 1 <= chunk_size:
            current = f"{current}\n{piece}".strip() if current else piece
        else:
            if current:
                chunks.append(current.strip())
            tail = current[-overlap:] if overlap > 0 and len(current) > overlap else ""
            current = f"{tail}\n{piece}".strip() if tail else piece
    if current:
        chunks.append(current.strip())
    return [c for c in chunks if c]


def process_markdown_file(
    file_path: Path,
    *,
    source: str,
    parent_chunk_size: int = 1200,
    child_chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[ChunkDocument]:
    raw = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return []

    timestamp = datetime.now().isoformat(timespec="seconds")
    sections = _split_markdown_sections(raw, file_path.stem)
    results: list[ChunkDocument] = []

    for sec_idx, (heading_path, sec_text) in enumerate(sections):
        parent_blocks = _recursive_chinese_split(sec_text, parent_chunk_size, overlap=min(100, chunk_overlap * 2))
        for p_idx, parent_text in enumerate(parent_blocks):
            parent_id = hashlib.md5(f"{file_path.name}:{sec_idx}:{p_idx}:{parent_text[:64]}".encode("utf-8")).hexdigest()
            child_blocks = _recursive_chinese_split(parent_text, child_chunk_size, overlap=chunk_overlap)
            for child_text in child_blocks:
                results.append(
                    ChunkDocument(
                        page_content=child_text,
                        metadata={
                            "parent_id": parent_id,
                            "parent_content": parent_text,
                            "source": source,
                            "filename": file_path.name,
                            "heading_path": heading_path,
                            "timestamp": timestamp,
                        },
                    )
                )
    return results


def process_knowledge_directory(
    dir_path: str | Path,
    *,
    parent_chunk_size: int | None = None,
    child_chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[ChunkDocument]:
    root = Path(dir_path)
    if not root.exists():
        logger.warning(f"知识库目录不存在: {root}")
        return []

    p_size = parent_chunk_size or config_manager.get_int("rag.parent-chunk-size", 1200)
    c_size = child_chunk_size or config_manager.get_int("rag.child-chunk-size", 300)
    overlap = chunk_overlap or config_manager.get_int("rag.chunk-overlap", 50)

    all_chunks: list[ChunkDocument] = []
    for file_path in sorted(root.rglob("*.md")):
        if file_path.name.lower() == "readme.md":
            continue
        source = infer_source_from_path(root, file_path)
        if source is None:
            continue
        chunks = process_markdown_file(
            file_path,
            source=source,
            parent_chunk_size=p_size,
            child_chunk_size=c_size,
            chunk_overlap=overlap,
        )
        all_chunks.extend(chunks)

    logger.info(f"知识目录 {root} 解析完成，共生成 {len(all_chunks)} 个父子检索切块")
    return all_chunks
