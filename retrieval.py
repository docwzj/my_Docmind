import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from abc import ABC, abstractmethod
from typing import Optional

from chromadb.api.types import EmbeddingFunction

from config import (
    CHROMA_DIR,
    EMBEDDING_MODEL,
    MILVUS_DB_PATH,
    MILVUS_MODE,
    MILVUS_TOKEN,
    MILVUS_URI,
    TOP_K,
    VECTOR_DB,
)

COLLECTION_NAME = "docmind"


class LocalEmbedding(EmbeddingFunction):
    def __init__(self, model_name: str):
        self._model = None
        self._model_name = model_name

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self._model_name,
                local_files_only=True,
            )
        return self._model

    def __call__(self, docs):
        model = self._load()
        return model.encode(docs, normalize_embeddings=True).tolist()


_embedding_fn: Optional[LocalEmbedding] = None


def get_embedding_fn() -> LocalEmbedding:
    global _embedding_fn
    if _embedding_fn is None:
        print(f"正在加载本地 Embedding 模型: {EMBEDDING_MODEL}")
        _embedding_fn = LocalEmbedding(EMBEDDING_MODEL)
        _embedding_fn._load()
        print("Embedding 模型加载完成")
    return _embedding_fn


def _build_metadata(chunk: dict, source_name: str, chunk_index: int) -> dict:
    return {
        "source": source_name,
        "chunk_index": chunk_index,
        "page": chunk.get("page", 0),
        "section": chunk.get("section", ""),
    }


def _build_result(text: str, metadata: dict) -> dict:
    return {
        "text": text,
        "page": metadata.get("page", 0),
        "section": metadata.get("section", ""),
        "source": metadata.get("source", ""),
    }


class BaseBackend(ABC):
    @abstractmethod
    def add_chunks(self, chunks: list, source_name: str):
        ...

    @abstractmethod
    def search(self, query: str, top_k: int) -> list:
        ...

    @abstractmethod
    def list_sources(self) -> list:
        ...

    @abstractmethod
    def clear_all(self):
        ...


class ChromaBackend(BaseBackend):
    def __init__(self):
        import chromadb

        self._client = chromadb.PersistentClient(path=CHROMA_DIR)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=get_embedding_fn(),
        )

    def add_chunks(self, chunks: list, source_name: str):
        texts = [c["text"] for c in chunks]

        existing = self._collection.get(where={"source": source_name})
        if existing["ids"]:
            self._collection.delete(ids=existing["ids"])
            print(f"已删除 {source_name} 的旧数据 {len(existing['ids'])} 条")

        ids = [f"{source_name}_{i}" for i in range(len(chunks))]
        metadatas = [
            _build_metadata(c, source_name, i) for i, c in enumerate(chunks)
        ]

        self._collection.add(documents=texts, ids=ids, metadatas=metadatas)
        print(f"已入库 {len(chunks)} 个文本块 -> 来源: {source_name}")

    def search(self, query: str, top_k: int = TOP_K) -> list:
        count = self._collection.count()
        if count == 0:
            print("知识库为空，请先上传文档")
            return []

        results = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, count),
        )
        doc_lists = results.get("documents", [[]])
        meta_lists = results.get("metadatas", [[]])

        if not doc_lists[0]:
            return []

        return [
            _build_result(doc, meta)
            for doc, meta in zip(doc_lists[0], meta_lists[0])
        ]

    def list_sources(self) -> list:
        data = self._collection.get()
        sources = set()
        for meta in data.get("metadatas", []):
            if meta and "source" in meta:
                sources.add(meta["source"])
        return sorted(sources)

    def clear_all(self):
        try:
            self._client.delete_collection(COLLECTION_NAME)
            print("已清空全部知识库 (ChromaDB)")
        except Exception:
            pass


class MilvusBackend(BaseBackend):
    def __init__(self):
        try:
            from pymilvus import MilvusClient
        except ImportError:
            raise ImportError(
                "请安装 pymilvus: pip install pymilvus>=2.5.0"
            )

        if MILVUS_MODE == "lite":
            self._client = MilvusClient(MILVUS_DB_PATH)
        else:
            self._client = MilvusClient(uri=MILVUS_URI, token=MILVUS_TOKEN)
        self._ensure_collection()

    def _ensure_collection(self):
        if self._client.has_collection(COLLECTION_NAME):
            desc = self._client.describe_collection(COLLECTION_NAME)
            field_names = {f["name"] for f in desc.get("fields", [])}
            if "page" in field_names and "section" in field_names:
                return
            print("检测到旧版 schema，正在重建集合...")
            self._client.drop_collection(COLLECTION_NAME)

        embed_fn = get_embedding_fn()
        dim = len(embed_fn(["test"])[0])

        from pymilvus import DataType

        schema = self._client.create_schema(
            auto_id=False,
            enable_dynamic_field=False,
        )
        schema.add_field(
            field_name="id", datatype=DataType.VARCHAR,
            max_length=512, is_primary=True,
        )
        schema.add_field(
            field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dim,
        )
        schema.add_field(
            field_name="text", datatype=DataType.VARCHAR, max_length=65535,
        )
        schema.add_field(
            field_name="source", datatype=DataType.VARCHAR, max_length=512,
        )
        schema.add_field(
            field_name="chunk_index", datatype=DataType.INT64,
        )
        schema.add_field(
            field_name="page", datatype=DataType.INT64,
        )
        schema.add_field(
            field_name="section", datatype=DataType.VARCHAR, max_length=256,
        )

        self._client.create_collection(
            collection_name=COLLECTION_NAME,
            schema=schema,
            metric_type="COSINE",
        )

        if MILVUS_MODE == "standalone":
            index_params = self._client.prepare_index_params()
            index_params.add_index(
                field_name="vector",
                index_type="IVF_FLAT",
                metric_type="COSINE",
                params={"nlist": 128},
            )
            self._client.create_index(COLLECTION_NAME, index_params, timeout=30)
            self._client.load_collection(COLLECTION_NAME)

        print(
            f"已创建 Milvus 集合: {COLLECTION_NAME} "
            f"(维度={dim}, 模式={MILVUS_MODE})"
        )

    def add_chunks(self, chunks: list, source_name: str):
        self._ensure_collection()
        self._client.delete(
            collection_name=COLLECTION_NAME,
            filter=f'source == "{source_name}"',
        )

        texts = [c["text"] for c in chunks]
        embed_fn = get_embedding_fn()
        vectors = embed_fn(texts)

        data = []
        for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
            data.append({
                "id": f"{source_name}_{i}",
                "vector": vec,
                "text": chunk["text"],
                "source": source_name,
                "chunk_index": i,
                "page": chunk.get("page", 0),
                "section": chunk.get("section", ""),
            })

        self._client.insert(collection_name=COLLECTION_NAME, data=data)
        if MILVUS_MODE == "standalone":
            self._client.flush(COLLECTION_NAME)
        print(f"已入库 {len(chunks)} 个文本块 -> 来源: {source_name}")

    def search(self, query: str, top_k: int = TOP_K) -> list:
        self._ensure_collection()
        stats = self._client.get_collection_stats(COLLECTION_NAME)
        if stats["row_count"] == 0:
            print("知识库为空，请先上传文档")
            return []

        embed_fn = get_embedding_fn()
        query_vec = embed_fn([query])[0]

        results = self._client.search(
            collection_name=COLLECTION_NAME,
            data=[query_vec],
            limit=min(top_k, stats["row_count"]),
            output_fields=["text", "source", "page", "section"],
        )
        if not results or not results[0]:
            return []

        return [
            {
                "text": hit["entity"].get("text", ""),
                "page": hit["entity"].get("page", 0),
                "section": hit["entity"].get("section", ""),
                "source": hit["entity"].get("source", ""),
            }
            for hit in results[0]
        ]

    def list_sources(self) -> list:
        self._ensure_collection()
        stats = self._client.get_collection_stats(COLLECTION_NAME)
        if stats["row_count"] == 0:
            return []

        rows = self._client.query(
            collection_name=COLLECTION_NAME,
            filter="source != ''",
            output_fields=["source"],
            limit=10000,
        )
        sources = set(r["source"] for r in rows)
        return sorted(sources)

    def clear_all(self):
        try:
            self._client.drop_collection(COLLECTION_NAME)
            print("已清空全部知识库 (Milvus)")
        except Exception:
            pass


_backend: Optional[BaseBackend] = None


def get_backend() -> BaseBackend:
    global _backend
    if _backend is None:
        if VECTOR_DB == "milvus":
            print("使用 Milvus 向量数据库")
            _backend = MilvusBackend()
        else:
            print("使用 ChromaDB 向量数据库")
            _backend = ChromaBackend()
    return _backend


def add_chunks(chunks: list, source_name: str):
    get_backend().add_chunks(chunks, source_name)


def search(query: str, top_k: int = TOP_K) -> list:
    return get_backend().search(query, top_k)


def list_sources() -> list:
    return get_backend().list_sources()


def clear_all():
    get_backend().clear_all()
