import re
from pathlib import Path

import pypdf

from config import CHUNK_SIZE, CHUNK_OVERLAP


_encoding = None


def _get_encoding():
    global _encoding
    if _encoding is None:
        import tiktoken

        _encoding = tiktoken.get_encoding("cl100k_base")
    return _encoding


def _token_count(text: str) -> int:
    return len(_get_encoding().encode(text))


_ocr_reader = None


def _get_ocr():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr

        print("正在初始化 OCR 引擎 (EasyOCR) ...")
        _ocr_reader = easyocr.Reader(["ch_sim", "en"], gpu=False, verbose=False)
        print("OCR 引擎就绪")
    return _ocr_reader


def _render_page_to_image(file_path: str, page_idx: int):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(file_path)
    page = pdf[page_idx]
    bitmap = page.render(scale=2)
    return bitmap.to_pil()


def _ocr_page(file_path: str, page_idx: int) -> str:
    import numpy as np

    image = _render_page_to_image(file_path, page_idx)
    reader = _get_ocr()
    results = reader.readtext(np.array(image))
    return "\n".join([r[1] for r in results])


def _extract_pdf_sections(file_path: str, total_pages: int) -> dict[int, str]:
    sections: dict[int, str] = {}
    try:
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            outline = reader.outline
            if outline:
                for item in outline:
                    if isinstance(item, list):
                        for sub in item:
                            _collect_outline_pages(sub, sections)
                    else:
                        _collect_outline_pages(item, sections)
    except Exception:
        pass
    return sections


def _collect_outline_pages(item, sections: dict[int, str]):
    try:
        title = item.title.strip()
        page_num = reader.get_destination_page_number(item) + 1  # noqa: F821
    except Exception:
        return
    sections[page_num] = title


def load_pdf(file_path: str) -> list[dict]:
    pages = []
    with open(file_path, "rb") as f:
        reader = pypdf.PdfReader(f)
        total = len(reader.pages)
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            scanned = False

            if len(page_text.strip()) < 20:
                try:
                    page_text = _ocr_page(file_path, i)
                    scanned = True
                except Exception as e:
                    print(f"OCR 第 {i + 1} 页失败: {e}")

            pages.append({
                "text": page_text.strip(),
                "page": i + 1,
                "section": "",
                "scanned": scanned,
            })

    sections = _extract_pdf_sections(file_path, total)
    if sections:
        for p in pages:
            for page_num in sorted(sections, reverse=True):
                if p["page"] >= page_num:
                    p["section"] = sections[page_num]
                    break

    return pages


def load_markdown(file_path: str) -> list[dict]:
    blocks = []
    current_section = ""
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            heading_match = re.match(r"^#{1,6}\s+(.+)", line)
            if heading_match:
                current_section = heading_match.group(1).strip()
                blocks.append({
                    "text": line.rstrip(),
                    "page": 0,
                    "section": current_section,
                })
            else:
                blocks.append({
                    "text": line.rstrip(),
                    "page": 0,
                    "section": current_section,
                })
    return blocks


def load_text(file_path: str) -> list[dict]:
    blocks = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            blocks.append({
                "text": line.rstrip(),
                "page": 0,
                "section": "",
            })
    return blocks


LOADERS = {
    ".pdf": load_pdf,
    ".md": load_markdown,
    ".txt": load_text,
}


def load_file(file_path: str) -> list[dict]:
    suffix = Path(file_path).suffix.lower()
    loader = LOADERS.get(suffix)
    if loader is None:
        raise ValueError(f"不支持的文件类型: {suffix}，目前支持: {list(LOADERS.keys())}")
    return loader(file_path)


def _simple_split(
    text: str, chunk_size: int, chunk_overlap: int
) -> list[str]:
    separators = [
        "\n## ", "\n### ", "\n#### ",
        "\n\n", "\n", "。", ".", "！", "？", "；", ";", "，", ",", " ", "",
    ]

    if _token_count(text) <= chunk_size:
        return [text] if text.strip() else []

    def _split_once(t: str) -> list[str]:
        for sep in separators:
            result = t.split(sep)
            if len(result) > 1:
                parts = []
                for j, p in enumerate(result):
                    if j > 0:
                        parts.append(sep + p)
                    else:
                        parts.append(p)
                return [x for x in parts if x]
        pieces = []
        pos = 0
        while pos < len(t):
            end = min(pos + chunk_size * 2, len(t))
            candidate = t[pos:end]
            tokens = _get_encoding().encode(candidate)
            if len(tokens) > chunk_size:
                cut = _get_encoding().decode(tokens[:chunk_size])
                pieces.append(cut)
                pos += len(cut)
            else:
                pieces.append(candidate)
                pos = end
        return pieces

    results: list[str] = []
    remaining = [text]
    while remaining:
        piece = remaining.pop(0)
        if _token_count(piece) <= chunk_size:
            if piece.strip():
                results.append(piece)
        else:
            sub = _split_once(piece)
            remaining = sub + remaining

    if chunk_overlap <= 0 or len(results) <= 1:
        return results

    overlapped = []
    enc = _get_encoding()
    for i, r in enumerate(results):
        if i > 0:
            prev_tokens = enc.encode(results[i - 1])
            overlap_tokens = prev_tokens[-chunk_overlap:]
            overlap_text = enc.decode(overlap_tokens)
            r = overlap_text + r
        overlapped.append(r)
    return overlapped


def split_text(
    blocks: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:

    chunks = []
    for block in blocks:
        block_text = block["text"]
        if not block_text.strip():
            continue
        sub_texts = _simple_split(block_text, chunk_size, chunk_overlap)
        for sub in sub_texts:
            if not sub.strip():
                continue
            chunks.append({
                "text": sub,
                "page": block.get("page", 0),
                "section": block.get("section", ""),
            })
    return chunks


def ingest_file(file_path: str) -> list[dict]:
    blocks = load_file(file_path)
    chunks = split_text(blocks)
    total_text = sum(len(c["text"]) for c in chunks)
    total_tokens = sum(_token_count(c["text"]) for c in chunks)
    print(
        f"已加载文件: {file_path}, "
        f"字符数: {total_text}, token数: {total_tokens}, 分块数: {len(chunks)}"
    )
    return chunks


SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}


def list_files_in_dir(dir_path: str) -> list[str]:
    dir_p = Path(dir_path)
    if not dir_p.is_dir():
        raise ValueError(f"不是有效目录: {dir_path}")

    files = []
    for f in sorted(dir_p.rglob("*")):
        if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(str(f))
    return files
