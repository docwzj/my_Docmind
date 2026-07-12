import re

from openai import OpenAI
from rank_bm25 import BM25Okapi

from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    SELF_RAG_BM25_TOP_K,
    SELF_RAG_ENABLE_BM25,
    SELF_RAG_MIN_SCORE,
    SELF_RAG_MODE,
    TOP_K,
)
from retrieval import search

client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

BINARY_PROMPT = """判断以下文档片段是否与用户问题相关。只回复 YES 或 NO，不要解释。

用户问题: {query}
文档片段: {text}"""

SCORING_PROMPT = """评估以下文档片段与用户问题的相关性，从1到5打分。
1=完全无关  2=弱相关  3=部分相关  4=高度相关  5=完美匹配
只回复一个数字（1-5），不要解释。

用户问题: {query}
文档片段: {text}"""

REWRITE_PROMPT = """用户提问: {query}

检索没有找到足够相关的文档。请将这个问题改写为更通用的表述以扩大检索范围。
只返回改写后的问题，不要解释。"""


def _tokenize(text: str) -> list[str]:
    tokens = []
    for chunk in re.split(r"([a-zA-Z0-9]+)", text.lower()):
        if re.match(r"[a-zA-Z0-9]+", chunk):
            tokens.extend(chunk.split())
        else:
            tokens.extend(list(chunk))
    return [t for t in tokens if t.strip()]


def _bm25_rerank(query: str, docs: list) -> list:
    if len(docs) <= 1:
        return docs

    try:
        tokenized_docs = [_tokenize(d["text"]) for d in docs]
        tokenized_query = _tokenize(query)

        bm25 = BM25Okapi(tokenized_docs)
        scores = bm25.get_scores(tokenized_query)

        ranked = sorted(
            zip(docs, scores), key=lambda x: x[1], reverse=True
        )
        top_n = min(SELF_RAG_BM25_TOP_K, len(ranked))
        result = [d for d, _ in ranked[:top_n]]

        print(
            f"BM25 重排序: {len(docs)} -> {len(result)} 个候选, "
            f"top score={scores[0]:.2f}"
        )
        return result
    except Exception as e:
        print(f"BM25 失败: {e}，跳过")
        return docs


def _judge_binary(query: str, text: str) -> bool:
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{
                "role": "user",
                "content": BINARY_PROMPT.format(query=query, text=text[:1000]),
            }],
            temperature=0,
            max_tokens=5,
        )
        result = response.choices[0].message.content.strip().upper()
        return result == "YES"
    except Exception as e:
        print(f"Self-RAG 判断失败: {e}，默认保留")
        return True


def _judge_score(query: str, text: str) -> int:
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{
                "role": "user",
                "content": SCORING_PROMPT.format(query=query, text=text[:1000]),
            }],
            temperature=0,
            max_tokens=5,
        )
        raw = response.choices[0].message.content.strip()
        return int(raw)
    except Exception as e:
        print(f"Self-RAG 打分失败: {e}，默认保留")
        return SELF_RAG_MIN_SCORE


def _rewrite_query(query: str) -> str:
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{
                "role": "user",
                "content": REWRITE_PROMPT.format(query=query),
            }],
            temperature=0.3,
            max_tokens=100,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Self-RAG 查询改写失败: {e}")
        return query


def smart_search(query: str, max_retries: int = 2, min_relevant: int = 2) -> list:
    docs = search(query)

    for attempt in range(max_retries + 1):
        if not docs:
            return []

        if SELF_RAG_ENABLE_BM25:
            docs = _bm25_rerank(query, docs)

        if SELF_RAG_MODE == "scoring":
            docs = _filter_by_scoring(query, docs)
        else:
            docs = _filter_by_binary(query, docs)

        if len(docs) >= min_relevant:
            return docs

        if attempt < max_retries:
            new_query = _rewrite_query(query)
            if new_query != query:
                print(f"Self-RAG 改写查询: \"{query}\" -> \"{new_query}\"")
                query = new_query
            docs = search(query)

    if not docs:
        docs = search(query)
    return docs[:min_relevant] if docs else docs


def _filter_by_scoring(query: str, docs: list) -> list:
    scored = []
    for doc in docs:
        score = _judge_score(query, doc["text"])
        doc["_score"] = score

    scored = sorted(docs, key=lambda d: d.get("_score", 0), reverse=True)
    filtered = [d for d in scored if d.get("_score", 0) >= SELF_RAG_MIN_SCORE]

    avg = sum(d.get("_score", 0) for d in docs) / len(docs) if docs else 0
    print(
        f"Self-RAG [scoring]: {len(docs)}个文档, "
        f"保留{len(filtered)}个 (min={SELF_RAG_MIN_SCORE}), "
        f"均分={avg:.1f}"
    )

    for d in docs:
        d.pop("_score", None)

    return filtered


def _filter_by_binary(query: str, docs: list) -> list:
    filtered = []
    discarded = 0
    for doc in docs:
        if _judge_binary(query, doc["text"]):
            filtered.append(doc)
        else:
            discarded += 1

    print(
        f"Self-RAG [binary]: 共{len(docs)}个文档, "
        f"相关{len(filtered)}个, 丢弃{discarded}个"
    )
    return filtered
