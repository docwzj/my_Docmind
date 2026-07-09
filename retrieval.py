import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from typing import Optional

import chromadb
from chromadb.api.types import EmbeddingFunction

from config import CHROMA_DIR, EMBEDDING_MODEL, TOP_K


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
_client: Optional[chromadb.PersistentClient] = None


def get_embedding_fn() -> LocalEmbedding:
    global _embedding_fn
    if _embedding_fn is None:
        print(f"正在加载本地 Embedding 模型: {EMBEDDING_MODEL}")
        _embedding_fn = LocalEmbedding(EMBEDDING_MODEL)
        _embedding_fn._load()
        print("Embedding 模型加载完成")
    return _embedding_fn


def get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _client


def get_collection(name: str = "docmind"):
    client = get_client()
    return client.get_or_create_collection(
        name=name,
        embedding_function=get_embedding_fn(),
    )


def add_chunks(chunks: list[str], source_name: str):
    collection = get_collection()

    existing = collection.get(where={"source": source_name})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
        print(f"已删除 {source_name} 的旧数据 {len(existing['ids'])} 条")

    ids = [f"{source_name}_{i}" for i in range(len(chunks))]
    metadatas = [{"source": source_name, "chunk_index": i} for i in range(len(chunks))]

    collection.add(
        documents=chunks,
        ids=ids,
        metadatas=metadatas,
    )
    print(f"已入库 {len(chunks)} 个文本块 -> 来源: {source_name}")


def search(query: str, top_k: int = TOP_K) -> list[str]:
    collection = get_collection()

    count = collection.count()
    if count == 0:
        print("知识库为空，请先上传文档")
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, count),
    )

    doc_lists = results.get("documents", [[]])
    return doc_lists[0] if doc_lists else []


def list_sources() -> list[str]:
    collection = get_collection()
    data = collection.get()
    sources = set()
    for meta in data.get("metadatas", []):
        if meta and "source" in meta:
            sources.add(meta["source"])
    return sorted(sources)


def clear_all():
    client = get_client()
    try:
        client.delete_collection("docmind")
        print("已清空全部知识库")
    except Exception:
        pass
