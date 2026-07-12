import os

import gradio as gr

from ingestion import ingest_file, list_files_in_dir
from retrieval import add_chunks, list_sources, clear_all
from generation import generate_answer
from self_rag import smart_search


def ingest_and_index(files):
    if files is None:
        return "请先选择文件"

    if not isinstance(files, list):
        files = [files]

    lines = []
    total_ok, total_fail, total_chunks = 0, 0, 0

    for f in files:
        file_path = f.name if hasattr(f, "name") else f
        file_name = os.path.basename(file_path)
        try:
            chunks = ingest_file(file_path)
            add_chunks(chunks, file_name)
            lines.append(f"✅ {file_name} — {len(chunks)} 块")
            total_ok += 1
            total_chunks += len(chunks)
        except Exception as e:
            lines.append(f"❌ {file_name} — {e}")
            total_fail += 1

    lines.append("─" * 30)
    lines.append(f"合计: {total_ok} 成功 / {total_fail} 失败，共 {total_chunks} 块")
    return "\n".join(lines)


def ingest_directory(dir_path):
    if not dir_path or not dir_path.strip():
        return "请输入目录路径"

    try:
        file_paths = list_files_in_dir(dir_path.strip())
    except Exception as e:
        return f"❌ {e}"

    if not file_paths:
        return f"❌ 目录中未找到支持的文件 (PDF/MD/TXT)"

    lines = []
    total_ok, total_fail, total_chunks = 0, 0, 0

    for file_path in file_paths:
        file_name = os.path.basename(file_path)
        try:
            chunks = ingest_file(file_path)
            add_chunks(chunks, file_name)
            lines.append(f"✅ {file_name} — {len(chunks)} 块")
            total_ok += 1
            total_chunks += len(chunks)
        except Exception as e:
            lines.append(f"❌ {file_name} — {e}")
            total_fail += 1

    lines.append("─" * 30)
    lines.append(f"合计: {total_ok} 成功 / {total_fail} 失败，共 {total_chunks} 块")
    return "\n".join(lines)


def chat_fn(message, history):
    contexts = smart_search(message)
    full_response = ""
    for token in generate_answer(message, contexts, history):
        full_response += token
        yield full_response


def refresh_sources():
    sources = list_sources()
    if not sources:
        return "当前知识库为空"
    return "\n".join(f"📄 {s}" for s in sources)


def handle_clear():
    clear_all()
    return "知识库已清空"


def build_ui():
    with gr.Blocks(title="DocMind — 智能文档问答") as demo:
        gr.Markdown("# 📚 DocMind — 智能文档问答")

        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=280):
                gr.Markdown("### 📤 上传文档")
                file_input = gr.File(
                    label="选择文件（支持多选）",
                    file_types=[".pdf", ".md", ".txt"],
                    file_count="multiple",
                )
                ingest_btn = gr.Button("⚡ 入库", variant="primary")

                gr.Markdown("### 📂 导入目录")
                dir_input = gr.Textbox(
                    label="输入文件夹路径",
                    placeholder=r"例如: D:\docs\papers",
                )
                dir_btn = gr.Button("📂 导入目录")

                ingest_status = gr.Textbox(
                    label="入库状态",
                    interactive=False,
                    lines=10,
                )

                gr.Markdown("### 📄 已入库文档")
                sources_display = gr.Textbox(
                    label="文档列表",
                    interactive=False,
                    lines=5,
                    value="当前知识库为空",
                )
                with gr.Row():
                    refresh_btn = gr.Button("🔄 刷新")
                    clear_btn = gr.Button("🗑 清空", variant="stop")

            with gr.Column(scale=2):
                chatbot = gr.ChatInterface(
                    fn=chat_fn,
                    title="💬 文档问答",
                )

        ingest_btn.click(
            ingest_and_index,
            inputs=[file_input],
            outputs=[ingest_status],
        ).then(refresh_sources, outputs=[sources_display])

        dir_btn.click(
            ingest_directory,
            inputs=[dir_input],
            outputs=[ingest_status],
        ).then(refresh_sources, outputs=[sources_display])

        refresh_btn.click(refresh_sources, outputs=[sources_display])
        clear_btn.click(handle_clear, outputs=[ingest_status]).then(
            refresh_sources, outputs=[sources_display]
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,
        share=False,
    )
