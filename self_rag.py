from openai import OpenAI

from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, TOP_K
from retrieval import search

client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

RELEVANCE_PROMPT = """判断以下文档片段是否与用户问题相关。只回复 YES 或 NO，不要解释。

用户问题: {query}
文档片段: {text}"""

REWRITE_PROMPT = """用户提问: {query}

检索没有找到足够相关的文档。请将这个问题改写为更通用的表述以扩大检索范围。
只返回改写后的问题，不要解释。"""


def _is_relevant(query: str, text: str) -> bool:
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{
                "role": "user",
                "content": RELEVANCE_PROMPT.format(query=query, text=text[:1000]),
            }],
            temperature=0,
            max_tokens=5,
        )
        result = response.choices[0].message.content.strip().upper()
        return result == "YES"
    except Exception as e:
        print(f"Self-RAG 相关性判断失败: {e}，默认保留")
        return True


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

        filtered = []
        discarded = 0
        for doc in docs:
            if _is_relevant(query, doc["text"]):
                filtered.append(doc)
            else:
                discarded += 1

        print(
            f"Self-RAG [第{attempt + 1}轮]: "
            f"共{len(docs)}个文档, 相关{len(filtered)}个, 丢弃{discarded}个"
        )

        if len(filtered) >= min_relevant:
            return filtered

        if attempt < max_retries and discarded > 0:
            new_query = _rewrite_query(query)
            if new_query != query:
                print(f"Self-RAG 改写查询: \"{query}\" -> \"{new_query}\"")
                query = new_query
            docs = search(query)

    if not filtered and docs:
        return docs[:min_relevant]

    return filtered
