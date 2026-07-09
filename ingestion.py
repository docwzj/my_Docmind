from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
import pypdf

from config import CHUNK_SIZE, CHUNK_OVERLAP


def load_pdf(file_path: str) -> str:
    text_parts = []
    with open(file_path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def load_markdown(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_text(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


LOADERS = {
    ".pdf": load_pdf,
    ".md": load_markdown,
    ".txt": load_text,
}


def load_file(file_path: str) -> str:
    suffix = Path(file_path).suffix.lower()
    loader = LOADERS.get(suffix)
    if loader is None:
        raise ValueError(f"不支持的文件类型: {suffix}，目前支持: {list(LOADERS.keys())}")
    return loader(file_path)


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", "！", "？", "，", ",", " ", ""],
    )
    return splitter.split_text(text)


SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}


def ingest_file(file_path: str) -> list[str]:
    text = load_file(file_path)
    chunks = split_text(text)
    print(f"已加载文件: {file_path}, 文本长度: {len(text)}, 分块数: {len(chunks)}")
    return chunks


def list_files_in_dir(dir_path: str) -> list[str]:
    dir_p = Path(dir_path)
    if not dir_p.is_dir():
        raise ValueError(f"不是有效目录: {dir_path}")

    files = []
    for f in sorted(dir_p.rglob("*")):
        if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(str(f))
    return files
