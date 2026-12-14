"""
迁移并修复自 EduRag/rag_qa/core/vector_store.py：
1. 单例模式（get_vector_store），避免 2.2GB BGE-M3 与 BGE-Reranker 重复加载
2. 支持多 source 标签过滤（sources: list[str] -> Milvus expr: source in [...]）
3. 去除无用依赖（fontTools）并保留父子块去重 + WeightedRanker(0.7, 1.0) + Reranker
4. 优雅降级：当 Milvus 或本地 BGE 模型未启动/不可用时，自动切换为基于本地知识目录的关键词+章节检索，
   确保离线单测与本地演示随时可用。
"""

import hashlib
from pathlib import Path
import re
import threading
from typing import Any

from config import config_manager, logger
from rag.document_processor import ChunkDocument, process_knowledge_directory
from util import get_project_root

_BUILTIN_FALLBACK_DOCS: list[dict[str, str]] = [
    {
        "source": "tactics",
        "filename": "builtin_bwf_singles_rules.md",
        "heading_path": "BWF 单打规则 > 计分与发球站位",
        "content": (
            "羽毛球单打采用21分每球得分制，三局两胜。20平后需领先2分获胜，29平后先得30分者胜。"
            "发球方得分为偶数（0、2、4...）时在右发球区发球；得分为奇数（1、3、5...）时在左发球区发球。"
            "单打有效场地为内侧边线（宽5.18米）至后底线（长13.40米），压线球判定为界内。"
        ),
    },
    {
        "source": "tactics",
        "filename": "builtin_singles_tactics.md",
        "heading_path": "单打战术 > 拉吊突击与线路变化",
        "content": (
            "单打控球核心是四角拉吊调动对手重心，先以高质量高远球压迫对手反手底线，配合网前搓放逼迫对手挑高球，"
            "再抓半场机会突击直线或斜线杀球。若直线比例过高（>75%），易被对手预判守株待兔，应适时增加对角劈吊与平高球变化。"
        ),
    },
    {
        "source": "technique",
        "filename": "builtin_technique_essentials.md",
        "heading_path": "专项技术 > 高点击球与减少失误",
        "content": (
            "减少出界失误的关键在于后场击球点保持在右肩前上方（高位击球），发力后注重小臂内旋与收拍制动；"
            "减少网前下网失误的关键在于尽早启动抢高点，拍面略高于网口，搓放球依靠手指捻动而非大臂甩动。"
        ),
    },
    {
        "source": "training_plan",
        "filename": "builtin_training_plan.md",
        "heading_path": "训练计划 > 四周单打专项提升方案",
        "content": (
            "业余中级单打四周提升计划：每周3次场馆训练+2次体能。\n"
            "周1/周4（技术与控线）：高远球定点压线多球 3组×30球、网前搓放+勾对角 3组×25球、杀上网3拍连贯 4组×15拍。\n"
            "周6（半场与实战）：半场单打限制练习（只准拉吊与网前）3局 + 全场21分对抗2局。\n"
            "体能日：米字步启动步法 4组×60秒、深蹲跳与核心抗旋训练 20分钟。"
        ),
    },
    {
        "source": "rehab",
        "filename": "builtin_rehab_safety.md",
        "heading_path": "康复与安全 > 常见伤病预防",
        "content": (
            "羽毛球单打高频急停上网易造成膝关节髌腱炎、踝关节内翻扭伤及肩袖劳损。"
            "赛前必须进行10分钟动态热身（肩绕环、弹力带外旋、弓箭步转体、小步频启动）；"
            "上网弓箭步时膝盖切勿超过脚尖且脚尖朝向与膝盖一致，赛后静态拉伸股四头肌、小腿三头肌与背阔肌。"
        ),
    },
    {
        "source": "equipment",
        "filename": "builtin_equipment_guide.md",
        "heading_path": "装备选购 > 球拍重量平衡点与拉线指南",
        "content": (
            "球拍规格：3U(85-89g)偏重适合发力扎实的高手，4U(80-84g)最通用适合大多数业余单打，5U(75-79g)轻盈易挥动适合新手和控球。"
            "头重拍利于后场杀球下压，平衡拍利于拉吊控球与网前细腻手感。业余中级建议拉线磅数 24-26 lbs，新手 22-24 lbs。"
        ),
    },
]

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]")


def _tokenize(text: str) -> set[str]:
    lowered = text.lower()
    tokens = set(_TOKEN_RE.findall(lowered))
    # 加入中文 2-gram 提升中文关键词匹配精度
    zh_chars = [c for c in lowered if "\u4e00" <= c <= "\u9fff"]
    for i in range(len(zh_chars) - 1):
        tokens.add(zh_chars[i] + zh_chars[i + 1])
    return tokens


class BadmintonVectorStore:
    """Milvus + BGE-M3 + BGE-Reranker 混合检索引擎（带本地回退模式）。"""

    def __init__(self, *, allow_fallback: bool = True, force_fallback: bool = False):
        self.milvus_uri = str(config_manager.get("milvus.uri", "http://127.0.0.1:19531"))
        self.db_name = str(config_manager.get("milvus.database", "badminton_rag"))
        self.collection_name = str(config_manager.get("milvus.collection", "badminton_knowledge"))
        self.bge_m3_path = Path(str(config_manager.get("rag.bge-m3-path", r"D:\CodeFile\EduRag\bge-m3")))
        self.reranker_path = Path(
            str(config_manager.get("rag.bge-reranker-path", r"D:\CodeFile\EduRag\bge-reranker-large"))
        )
        self.retrieval_k = config_manager.get_int("rag.retrieval-k", 8)
        self.candidate_m = config_manager.get_int("rag.candidate-m", 4)

        self.mode: str = "fallback"
        self.client: Any = None
        self.embedding: Any = None
        self.reranker: Any = None
        self._local_docs: list[ChunkDocument] = []

        if not force_fallback:
            try:
                self._init_milvus_stack()
                self.mode = "milvus"
                logger.info(f"RAG 向量引擎已连接 Milvus ({self.milvus_uri}) 并加载 BGE-M3 + Reranker")
            except Exception as exc:
                if not allow_fallback:
                    raise
                logger.warning(f"Milvus/BGE 初始化失败，自动切换为本地知识检索兜底模式: {exc}")
                self._load_local_fallback_docs()
        else:
            self._load_local_fallback_docs()

    def _init_milvus_stack(self) -> None:
        from milvus_model.hybrid import BGEM3EmbeddingFunction
        from pymilvus import DataType, MilvusClient
        from sentence_transformers import CrossEncoder

        if not self.bge_m3_path.exists():
            raise FileNotFoundError(f"BGE-M3 模型目录不存在: {self.bge_m3_path}")

        self.client = MilvusClient(uri=self.milvus_uri, timeout=5)
        if self.db_name not in self.client.list_databases():
            self.client.create_database(self.db_name)
        self.client.using_database(self.db_name)

        self.embedding = BGEM3EmbeddingFunction(model_name_or_path=str(self.bge_m3_path))
        self._ensure_collection(DataType)

        if self.reranker_path.exists():
            self.reranker = CrossEncoder(str(self.reranker_path))

    def _ensure_collection(self, DataType: Any) -> None:
        if self.client.has_collection(self.collection_name):
            return
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=100)
        schema.add_field("text", DataType.VARCHAR, max_length=65535)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.embedding.dim["dense"])
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field("parent_id", DataType.VARCHAR, max_length=100)
        schema.add_field("parent_content", DataType.VARCHAR, max_length=65535)
        schema.add_field("source", DataType.VARCHAR, max_length=64)
        schema.add_field("filename", DataType.VARCHAR, max_length=255)
        schema.add_field("heading_path", DataType.VARCHAR, max_length=512)
        schema.add_field("timestamp", DataType.VARCHAR, max_length=64)

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_index",
            index_type="IVF_FLAT",
            metric_type="IP",
            params={"nlist": 128},
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"drop_ratio_build": 0.2},
        )
        self.client.create_collection(
            collection_name=self.collection_name, schema=schema, index_params=index_params
        )

    def _load_local_fallback_docs(self) -> None:
        knowledge_dir = get_project_root() / str(config_manager.get("rag.knowledge-dir", "data/knowledge"))
        docs = process_knowledge_directory(knowledge_dir)
        if docs:
            self._local_docs = docs
            logger.info(f"本地兜底知识索引已加载 {len(docs)} 个切块 (来自 {knowledge_dir})")
        else:
            self._local_docs = [
                ChunkDocument(
                    page_content=d["content"],
                    metadata={
                        "parent_id": f"builtin-{i}",
                        "parent_content": d["content"],
                        "source": d["source"],
                        "filename": d["filename"],
                        "heading_path": d["heading_path"],
                        "timestamp": "builtin",
                    },
                )
                for i, d in enumerate(_BUILTIN_FALLBACK_DOCS)
            ]
            logger.info(f"知识目录为空，已加载 {len(self._local_docs)} 条内置羽毛球核心知识兜底")

    @staticmethod
    def _sparse_handler(sparse_emb: Any) -> dict[int, float]:
        coo = sparse_emb.tocoo()
        return {int(idx): float(val) for idx, val in zip(coo.col, coo.data)}

    def add_documents(self, documents: list[ChunkDocument], batch_size: int = 32) -> int:
        if self.mode != "milvus":
            self._local_docs.extend(documents)
            return len(documents)

        total = 0
        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            texts = [doc.page_content for doc in batch]
            embs = self.embedding(texts)
            rows = []
            for j, doc in enumerate(batch):
                sparse = self._sparse_handler(embs["sparse"][j])
                doc_id = hashlib.md5(
                    f"{doc.metadata.get('filename','')}:{doc.metadata.get('parent_id','')}:{doc.page_content}".encode("utf-8")
                ).hexdigest()
                rows.append(
                    {
                        "id": doc_id,
                        "text": doc.page_content,
                        "dense_vector": embs["dense"][j],
                        "sparse_vector": sparse,
                        "parent_id": str(doc.metadata.get("parent_id", "")),
                        "parent_content": str(doc.metadata.get("parent_content", doc.page_content)),
                        "source": str(doc.metadata.get("source", "technique")),
                        "filename": str(doc.metadata.get("filename", "")),
                        "heading_path": str(doc.metadata.get("heading_path", "")),
                        "timestamp": str(doc.metadata.get("timestamp", "")),
                    }
                )
            if rows:
                self.client.upsert(collection_name=self.collection_name, data=rows)
                total += len(rows)
        logger.info(f"已向 Milvus 写入 {total} 条羽毛球知识切块")
        return total

    def hybrid_search_with_reranker(
        self,
        query: str,
        *,
        k: int | None = None,
        top_m: int | None = None,
        sources: list[str] | None = None,
    ) -> list[ChunkDocument]:
        if not query or not query.strip():
            return []
        recall_k = k or self.retrieval_k
        final_m = top_m or self.candidate_m

        if self.mode == "milvus":
            return self._milvus_search(query, recall_k, final_m, sources)
        return self._local_keyword_search(query, final_m, sources)

    def _milvus_search(
        self, query: str, recall_k: int, final_m: int, sources: list[str] | None
    ) -> list[ChunkDocument]:
        from pymilvus import AnnSearchRequest, WeightedRanker

        emb = self.embedding([query])
        dense_q = emb["dense"][0]
        sparse_q = self._sparse_handler(emb["sparse"][[0]])

        filter_expr = ""
        if sources:
            quoted = ", ".join(f"'{s}'" for s in sources)
            filter_expr = f"source in [{quoted}]"

        dense_req = AnnSearchRequest(
            data=[dense_q],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=recall_k,
            expr=filter_expr,
        )
        sparse_req = AnnSearchRequest(
            data=[sparse_q],
            anns_field="sparse_vector",
            param={"metric_type": "IP"},
            limit=recall_k,
            expr=filter_expr,
        )
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_req, sparse_req],
            ranker=WeightedRanker(0.7, 1.0),
            limit=recall_k,
            output_fields=["text", "parent_id", "parent_content", "source", "filename", "heading_path", "timestamp"],
        )[0]

        seen: set[str] = set()
        parent_docs: list[ChunkDocument] = []
        for hit in results:
            entity = hit["entity"]
            parent_text = entity.get("parent_content") or entity.get("text") or ""
            if parent_text and parent_text not in seen:
                seen.add(parent_text)
                parent_docs.append(
                    ChunkDocument(
                        page_content=parent_text,
                        metadata={
                            "parent_id": entity.get("parent_id", ""),
                            "source": entity.get("source", ""),
                            "filename": entity.get("filename", ""),
                            "heading_path": entity.get("heading_path", ""),
                            "timestamp": entity.get("timestamp", ""),
                        },
                    )
                )

        if self.reranker is not None and len(parent_docs) >= 2:
            pairs = [[query, doc.page_content] for doc in parent_docs]
            scores = self.reranker.predict(pairs)
            parent_docs = [doc for _, doc in sorted(zip(scores, parent_docs), key=lambda x: x[0], reverse=True)]

        return parent_docs[:final_m]

    def _local_keyword_search(
        self, query: str, final_m: int, sources: list[str] | None
    ) -> list[ChunkDocument]:
        q_tokens = _tokenize(query)
        scored: list[tuple[float, ChunkDocument]] = []
        seen_parents: set[str] = set()
        source_set = set(sources) if sources else None

        for doc in self._local_docs:
            src = doc.metadata.get("source", "")
            if source_set and src not in source_set:
                continue
            parent_text = doc.metadata.get("parent_content") or doc.page_content
            heading = doc.metadata.get("heading_path", "")
            doc_tokens = _tokenize(f"{heading} {doc.page_content}")
            overlap = len(q_tokens & doc_tokens)
            if overlap == 0:
                continue
            # 标题命中额外加权
            heading_bonus = 1.5 * len(q_tokens & _tokenize(heading))
            score = overlap + heading_bonus
            if parent_text not in seen_parents:
                seen_parents.add(parent_text)
                scored.append(
                    (
                        score,
                        ChunkDocument(
                            page_content=parent_text,
                            metadata={**doc.metadata, "score": round(score, 2)},
                        ),
                    )
                )

        scored.sort(key=lambda item: item[0], reverse=True)
        # 若过滤后无匹配且存在文档，返回同域前 N 条兜底
        if not scored and self._local_docs:
            for doc in self._local_docs:
                if source_set and doc.metadata.get("source") not in source_set:
                    continue
                parent_text = doc.metadata.get("parent_content") or doc.page_content
                if parent_text not in seen_parents:
                    seen_parents.add(parent_text)
                    scored.append((0.1, ChunkDocument(page_content=parent_text, metadata=doc.metadata)))
                if len(scored) >= final_m:
                    break
        return [doc for _, doc in scored[:final_m]]


_store_lock = threading.Lock()
_store_instance: BadmintonVectorStore | None = None


def get_vector_store(*, force_fallback: bool = False) -> BadmintonVectorStore:
    global _store_instance
    if _store_instance is None:
        with _store_lock:
            if _store_instance is None:
                _store_instance = BadmintonVectorStore(force_fallback=force_fallback)
    return _store_instance
