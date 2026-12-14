"""
羽毛球知识库一键入库脚本：
用法:
    python -m rag.ingest
    python -m rag.ingest --source-dir "G:\\数据集\\Rag"
"""

import argparse
from pathlib import Path

from config import config_manager, logger
from rag.document_processor import process_knowledge_directory
from rag.vector_store import BadmintonVectorStore
from util import get_project_root


def main() -> None:
    parser = argparse.ArgumentParser(description="将羽毛球知识库 Markdown 文档切分并入库 Milvus")
    parser.add_argument(
        "--source-dir",
        type=str,
        default=str(get_project_root() / str(config_manager.get("rag.knowledge-dir", "data/knowledge"))),
        help="知识库目录路径（默认 data/knowledge）",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="向量化与 upsert 批大小")
    args = parser.parse_args()

    chunks = process_knowledge_directory(Path(args.source_dir))
    if not chunks:
        logger.warning(f"在 {args.source_dir} 未找到可入库的 Markdown 文档")
        return

    store = BadmintonVectorStore(allow_fallback=False)
    count = store.add_documents(chunks, batch_size=args.batch_size)
    logger.info(f"羽毛球知识库入库完成，共写入 {count} 条切块到 {store.db_name}.{store.collection_name}")


if __name__ == "__main__":
    main()
