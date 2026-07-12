from typing import Optional

from openai import OpenAI

from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

SYSTEM_PROMPT = """你是一个专业的文档问答助手。请严格根据下面提供的文档内容回答问题。

规则：
1. 如果文档中有明确答案，直接引用文档内容回答
2. 如果文档中部分相关，请说明目前找到的相关信息，并诚实指出哪些还没找到
3. 如果文档中没有相关信息，直接说"文档中没有找到相关信息"，不要编造

文档内容：
{context}"""


def _format_context(contexts: list) -> str:
    parts = []
    for i, ctx in enumerate(contexts):
        if isinstance(ctx, dict):
            text = ctx.get("text", "")
            page = ctx.get("page", 0)
            section = ctx.get("section", "")
            source = ctx.get("source", "")

            meta_parts = []
            if source:
                meta_parts.append(source)
            if page:
                meta_parts.append(f"第{page}页")
            if section:
                meta_parts.append(section)
            meta_str = " · ".join(meta_parts) if meta_parts else ""

            if meta_str:
                parts.append(f"[片段 {i + 1}] ({meta_str})\n{text}")
            else:
                parts.append(f"[片段 {i + 1}]\n{text}")
        else:
            parts.append(f"[片段 {i + 1}]\n{ctx}")
    return "\n\n---\n\n".join(parts)


def generate_answer(
    query: str,
    contexts: list,
    history: Optional[list] = None,
):
    if not contexts:
        yield "知识库中没有找到相关内容。请先上传文档或尝试换一种问法。"
        return

    context_text = _format_context(contexts)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=context_text)},
    ]

    if history:
        recent = history[-6:]
        for msg in recent:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role in ("user", "assistant"):
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": query})

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            stream=True,
            temperature=0.3,
            max_tokens=1024,
        )
        for chunk in response:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content
    except Exception as e:
        yield f"调用 LLM 失败: {e}"
