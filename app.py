from __future__ import annotations

import json
import html
import os
import time
from collections import Counter
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from rag_core import (
    ANSWER_MODES,
    DocumentChunk,
    RagIndex,
    SearchResult,
    answer_question,
    build_chunks,
    build_rag_index,
    get_chat_client,
    get_embedding_client,
    get_embedding_model,
    load_rag_index,
    shorten_text,
)


PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_TMP_DIR = PROJECT_DIR / ".tmp"
LOCAL_CACHE_DIR = PROJECT_DIR / ".cache"
LOCAL_INDEX_DIR = PROJECT_DIR / "local_index"
CHAT_HISTORY_DIR = PROJECT_DIR / "chat_history"
EXAMPLE_QUESTIONS = [
    "这份资料主要讲了什么？请用 5 条要点总结。",
    "资料中最重要的冲突或问题是什么？",
    "请分析主角/核心对象的特点，并给出依据。",
    "资料里有哪些前后呼应或值得注意的线索？",
]
EXAMPLE_QUESTION_LABELS = {
    ":material/summarize: 总结资料": EXAMPLE_QUESTIONS[0],
    ":material/graph_1: 分析冲突": EXAMPLE_QUESTIONS[1],
    ":material/person_search: 分析人物": EXAMPLE_QUESTIONS[2],
    ":material/travel_explore: 查找线索": EXAMPLE_QUESTIONS[3],
}


def apply_design_system() -> None:
    st.markdown(
        """
        <style>
        :root {
            --kb-bg: oklch(0.97 0.012 235);
            --kb-panel: oklch(0.995 0.004 235);
            --kb-panel-soft: oklch(0.985 0.010 235);
            --kb-border: oklch(0.88 0.020 235);
            --kb-border-strong: oklch(0.78 0.045 235);
            --kb-text: oklch(0.24 0.025 245);
            --kb-muted: oklch(0.48 0.030 245);
            --kb-accent: oklch(0.50 0.145 235);
            --kb-accent-hover: oklch(0.44 0.155 235);
            --kb-accent-soft: oklch(0.94 0.040 235);
            --kb-radius: 8px;
        }

        html, body, [class*="css"] {
            font-family: "Microsoft YaHei", "Segoe UI", system-ui, sans-serif;
            color: var(--kb-text);
            letter-spacing: 0;
        }

        .stApp {
            background: var(--kb-bg);
        }

        .block-container {
            max-width: 1240px;
            padding-top: 28px;
            padding-bottom: 56px;
        }

        [data-testid="stSidebar"] {
            background: var(--kb-panel);
            border-right: 1px solid var(--kb-border);
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span {
            color: var(--kb-text);
        }

        h1, h2, h3 {
            color: var(--kb-text);
            letter-spacing: 0;
        }

        h1 {
            font-size: 34px;
            line-height: 1.16;
            margin-bottom: 4px;
        }

        h2, h3 {
            line-height: 1.2;
        }

        div[data-testid="stCaptionContainer"] {
            color: var(--kb-muted);
        }

        .kb-topline {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 10px 0 18px;
        }

        .kb-chip {
            display: inline-flex;
            align-items: center;
            min-height: 30px;
            padding: 5px 11px;
            border: 1px solid var(--kb-border);
            border-radius: 999px;
            background: var(--kb-panel);
            color: var(--kb-muted);
            font-size: 13px;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }

        .kb-chip-strong {
            border-color: var(--kb-border-strong);
            background: var(--kb-accent-soft);
            color: var(--kb-accent-hover);
        }

        .kb-metric-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(168px, 1fr));
            gap: 10px;
            margin: 16px 0 20px;
        }

        .kb-metric {
            min-height: 76px;
            padding: 14px 16px;
            border: 1px solid var(--kb-border);
            border-radius: var(--kb-radius);
            background: var(--kb-panel);
        }

        .kb-metric-label {
            margin-bottom: 8px;
            color: var(--kb-muted);
            font-size: 13px;
            font-weight: 600;
        }

        .kb-metric-value {
            color: var(--kb-text);
            font-size: 22px;
            line-height: 1.1;
            font-weight: 750;
            font-variant-numeric: tabular-nums;
        }

        .kb-section-label {
            margin: 18px 0 8px;
            color: var(--kb-muted);
            font-size: 13px;
            font-weight: 700;
        }

        .kb-answer-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 8px 0 12px;
        }

        .kb-answer-meta span {
            display: inline-flex;
            align-items: center;
            min-height: 28px;
            padding: 4px 10px;
            border-radius: 999px;
            background: var(--kb-panel-soft);
            color: var(--kb-muted);
            font-size: 13px;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }

        .stButton > button {
            min-height: 44px;
            border-radius: var(--kb-radius);
            border: 1px solid var(--kb-border);
            background: var(--kb-panel);
            color: var(--kb-text);
            font-weight: 700;
            transition: border-color 140ms cubic-bezier(0.22, 1, 0.36, 1),
                background 140ms cubic-bezier(0.22, 1, 0.36, 1),
                transform 140ms cubic-bezier(0.22, 1, 0.36, 1);
        }

        .stButton > button:hover {
            border-color: var(--kb-border-strong);
            background: var(--kb-accent-soft);
            color: var(--kb-accent-hover);
        }

        .stButton > button:focus-visible {
            outline: 2px solid var(--kb-accent);
            outline-offset: 2px;
        }

        .stButton > button:active {
            transform: translateY(1px);
        }

        .stButton > button[kind="primary"] {
            border-color: var(--kb-accent);
            background: var(--kb-accent);
            color: oklch(0.98 0.010 235);
        }

        .stButton > button[kind="primary"]:hover {
            border-color: var(--kb-accent-hover);
            background: var(--kb-accent-hover);
            color: oklch(0.98 0.010 235);
        }

        [data-testid="stFileUploader"] section {
            border-color: var(--kb-border);
            border-radius: var(--kb-radius);
            background: var(--kb-panel-soft);
        }

        [data-testid="stChatMessage"] {
            border-radius: var(--kb-radius);
        }

        [data-testid="stChatInput"] textarea {
            border-radius: var(--kb-radius);
            border-color: var(--kb-border);
            background: var(--kb-panel);
        }

        div[data-testid="stExpander"] {
            border-color: var(--kb-border);
            border-radius: var(--kb-radius);
            background: var(--kb-panel);
        }

        code {
            border-radius: 6px;
            color: var(--kb-accent-hover);
            background: var(--kb-accent-soft);
        }

        @media (max-width: 760px) {
            .block-container {
                padding-left: 18px;
                padding-right: 18px;
                padding-top: 20px;
            }

            h1 {
                font-size: 27px;
            }

            .kb-metric-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def configure_local_paths() -> None:
    LOCAL_TMP_DIR.mkdir(exist_ok=True)
    LOCAL_CACHE_DIR.mkdir(exist_ok=True)
    (LOCAL_CACHE_DIR / "pip").mkdir(exist_ok=True)
    (LOCAL_CACHE_DIR / "streamlit").mkdir(exist_ok=True)
    os.environ.setdefault("TMP", str(LOCAL_TMP_DIR))
    os.environ.setdefault("TEMP", str(LOCAL_TMP_DIR))
    os.environ.setdefault("PIP_CACHE_DIR", str(LOCAL_CACHE_DIR / "pip"))
    os.environ.setdefault("STREAMLIT_CONFIG_DIR", str(LOCAL_CACHE_DIR / "streamlit"))


def init_state() -> None:
    st.session_state.setdefault("chunks", [])
    st.session_state.setdefault("rag_index", None)
    st.session_state.setdefault("file_summaries", [])
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("warnings", [])
    st.session_state.setdefault("answer_mode", "strict")
    st.session_state.setdefault("pending_question", "")


def reset_index() -> None:
    st.session_state["chunks"] = []
    st.session_state["rag_index"] = None
    st.session_state["file_summaries"] = []
    st.session_state["messages"] = []
    st.session_state["warnings"] = []


def show_api_key_notice() -> None:
    has_chat_key = os.getenv("CHAT_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
    has_embedding_key = (
        os.getenv("EMBEDDING_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
    )
    if not has_chat_key or not has_embedding_key:
        st.warning(
            "还没有配置完整 API key。请复制 .env.example 为 .env，填入 CHAT_API_KEY 和 EMBEDDING_API_KEY 后重启应用。",
            icon=":material/key:",
        )


def render_sidebar() -> None:
    with st.sidebar:
        st.header("知识库")
        st.session_state["answer_mode"] = st.radio(
            "回答模式",
            options=list(ANSWER_MODES.keys()),
            format_func=lambda key: ANSWER_MODES[key],
            horizontal=False,
        )
        st.caption("分析/自由模式会检索更多片段，回答更开放，但速度会稍慢。")
        if st.session_state["answer_mode"] == "deep":
            st.caption("全库深搜会扫描全部片段后精选证据，最慢，但适合问伏笔、来源、人物设定。")

        if LOCAL_INDEX_DIR.exists():
            if st.button(
                "加载本地大索引",
                width="stretch",
                type="primary",
                icon=":material/database:",
            ):
                load_saved_index()

        render_index_status()
        render_chat_controls()

        uploaded_files = st.file_uploader(
            "上传 txt 或 pdf 文件",
            type=["txt", "pdf"],
            accept_multiple_files=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            build_clicked = st.button(
                "建立索引",
                width="stretch",
                type="primary",
                icon=":material/build:",
            )
        with col_b:
            clear_clicked = st.button("清空", width="stretch", icon=":material/refresh:")

        if clear_clicked:
            reset_index()
            st.rerun()

        if build_clicked:
            if not uploaded_files:
                st.error("请先上传至少一个文件。", icon=":material/upload_file:")
            else:
                build_index_from_uploads(uploaded_files)

        summaries = st.session_state["file_summaries"]
        if summaries:
            st.subheader("已上传文件")
            for item in summaries:
                st.write(f"- {item['name']}：{item['chunks']} 个片段")

        warnings = st.session_state["warnings"]
        if warnings:
            st.subheader("提示")
            for warning in warnings:
                st.caption(warning)


def render_chat_controls() -> None:
    st.subheader("聊天记录")
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("保存", width="stretch", icon=":material/save:"):
            save_chat_history()
    with col_b:
        if st.button("清空聊天", width="stretch", icon=":material/delete:"):
            st.session_state["messages"] = []
            st.toast("聊天记录已清空。", icon=":material/check_circle:")
            st.rerun()

    history_files = get_chat_history_files()
    if history_files:
        selected_history = st.selectbox(
            "已保存记录",
            options=history_files,
            format_func=lambda path: path.stem.replace("chat_", ""),
        )
        if st.button("加载记录", width="stretch", icon=":material/history:"):
            load_chat_history(selected_history)


def save_chat_history() -> None:
    messages = st.session_state.get("messages", [])
    if not messages:
        st.warning("当前没有可保存的聊天记录。", icon=":material/info:")
        return

    CHAT_HISTORY_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = CHAT_HISTORY_DIR / f"chat_{timestamp}.md"
    json_path = CHAT_HISTORY_DIR / f"chat_{timestamp}.json"
    md_path.write_text(format_chat_history_markdown(messages), encoding="utf-8")
    json_path.write_text(
        json.dumps(serialize_chat_history(messages), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    st.toast(f"已保存到 {md_path.name}", icon=":material/save:")


def get_chat_history_files() -> list[Path]:
    if not CHAT_HISTORY_DIR.exists():
        return []
    return sorted(CHAT_HISTORY_DIR.glob("chat_*.json"), reverse=True)


def load_chat_history(path: Path) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        st.session_state["messages"] = deserialize_chat_history(payload.get("messages", []))
        st.toast(f"已加载 {path.stem}", icon=":material/history:")
        st.rerun()
    except Exception as exc:  # noqa: BLE001 - friendly app-level message
        st.error(f"加载聊天记录失败：{exc}", icon=":material/error:")


def serialize_chat_history(messages) -> dict:
    return {
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "answer_mode": st.session_state["answer_mode"],
        "messages": [
            {
                "question": message["question"],
                "answer": message["answer"],
                "answer_mode": message.get("answer_mode", st.session_state["answer_mode"]),
                "elapsed_seconds": message.get("elapsed_seconds"),
                "references": [
                    {
                        "file_name": result.chunk.file_name,
                        "chunk_id": result.chunk.chunk_id,
                        "text": result.chunk.text,
                        "score": result.score,
                    }
                    for result in message.get("references", [])
                ],
            }
            for message in messages
        ],
    }


def deserialize_chat_history(messages_payload) -> list[dict]:
    messages = []
    for message in messages_payload:
        references = []
        for item in message.get("references", []):
            references.append(
                SearchResult(
                    chunk=DocumentChunk(
                        file_name=item["file_name"],
                        chunk_id=int(item["chunk_id"]),
                        text=item["text"],
                    ),
                    score=float(item.get("score", 0)),
                )
            )
        messages.append(
            {
                "question": message.get("question", ""),
                "answer": message.get("answer", ""),
                "answer_mode": message.get("answer_mode", "strict"),
                "elapsed_seconds": message.get("elapsed_seconds"),
                "references": references,
            }
        )
    return messages


def format_chat_history_markdown(messages) -> str:
    lines = [
        "# AI 个人知识库问答助手聊天记录",
        "",
        f"- 保存时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 回答模式：{ANSWER_MODES[st.session_state['answer_mode']]}",
        "",
    ]

    for index, message in enumerate(messages, start=1):
        lines.extend(
            [
                f"## {index}. 用户问题",
                "",
                str(message["question"]),
                "",
                "### AI 回答",
                "",
                str(message["answer"]),
                "",
                f"- 回答模式：{ANSWER_MODES.get(message.get('answer_mode', 'strict'), message.get('answer_mode', 'strict'))}",
                f"- 引用数量：{len(message.get('references', []))} 条",
            ]
        )
        elapsed_seconds = message.get("elapsed_seconds")
        if isinstance(elapsed_seconds, (int, float)):
            lines.append(f"- 回答耗时：{elapsed_seconds:.1f} 秒")
        lines.append("")

        references = message.get("references", [])
        if references:
            lines.extend(["### 引用片段", ""])
            for ref_index, result in enumerate(references, start=1):
                chunk = result.chunk
                lines.extend(
                    [
                        f"{ref_index}. `{chunk.file_name}` · 片段 {chunk.chunk_id} · 相关度 {result.score:.3f}",
                        "",
                        f"> {shorten_text(chunk.text, max_chars=260)}",
                        "",
                    ]
                )

    return "\n".join(lines)


def format_file_size(size_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    size = float(size_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size_bytes} B"


def get_directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.iterdir():
        if item.is_file():
            total += item.stat().st_size
    return total


def load_index_metadata(index_dir: Path) -> dict:
    metadata_path = index_dir / "metadata.json"
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_index_updated_at(index_dir: Path) -> str:
    files = [item for item in index_dir.iterdir() if item.is_file()] if index_dir.exists() else []
    if not files:
        return "未知"
    latest = max(item.stat().st_mtime for item in files)
    return datetime.fromtimestamp(latest).strftime("%Y-%m-%d %H:%M")


def get_source_summary(chunks: list[DocumentChunk]) -> list[dict]:
    counts = Counter(chunk.file_name for chunk in chunks)
    return [
        {"文件名": file_name, "片段数": count}
        for file_name, count in sorted(counts.items(), key=lambda item: item[0])
    ]


def render_index_status() -> None:
    index: RagIndex | None = st.session_state.get("rag_index")
    st.subheader("当前状态")
    if index is None:
        st.write("索引：未加载")
        st.write(f"回答模式：{ANSWER_MODES[st.session_state['answer_mode']]}")
        return

    dimension = index.embeddings.shape[1] if index.embeddings.size else 0
    st.write("索引：已加载")
    st.write(f"片段数：{len(index.chunks)}")
    st.write(f"向量维度：{dimension}")
    if LOCAL_INDEX_DIR.exists():
        st.write(f"索引大小：{format_file_size(get_directory_size(LOCAL_INDEX_DIR))}")
        st.write(f"更新时间：{get_index_updated_at(LOCAL_INDEX_DIR)}")
    st.write(f"回答模式：{ANSWER_MODES[st.session_state['answer_mode']]}")


def load_saved_index() -> None:
    try:
        rag_index = load_rag_index(LOCAL_INDEX_DIR)
    except Exception as exc:  # noqa: BLE001 - friendly app-level message
        st.error(f"加载本地索引失败：{exc}", icon=":material/error:")
        return

    summaries = []
    for file_name in sorted({chunk.file_name for chunk in rag_index.chunks}):
        count = sum(1 for chunk in rag_index.chunks if chunk.file_name == file_name)
        summaries.append({"name": file_name, "chunks": count})

    st.session_state["chunks"] = rag_index.chunks
    st.session_state["rag_index"] = rag_index
    st.session_state["file_summaries"] = summaries
    st.session_state["messages"] = []
    st.session_state["warnings"] = []
    st.toast(f"已加载本地索引，共 {len(rag_index.chunks)} 个文本片段。", icon=":material/check_circle:")


def build_index_from_uploads(uploaded_files) -> None:
    if not (os.getenv("EMBEDDING_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()):
        st.error("请先配置 EMBEDDING_API_KEY，再建立向量索引。", icon=":material/key:")
        return

    files = [(file.name, file.getvalue()) for file in uploaded_files]
    with st.spinner("正在读取文件并建立向量索引..."):
        chunks, warnings = build_chunks(files)
        if not chunks:
            st.session_state["warnings"] = warnings
            st.error("没有可索引的文本内容。", icon=":material/description:")
            return

        try:
            embedding_client = get_embedding_client()
            rag_index = build_rag_index(chunks, client=embedding_client)
        except Exception as exc:  # noqa: BLE001 - friendly app-level message
            st.error(f"建立索引失败：{exc}", icon=":material/error:")
            return

    summaries = []
    for file_name in sorted({chunk.file_name for chunk in chunks}):
        count = sum(1 for chunk in chunks if chunk.file_name == file_name)
        summaries.append({"name": file_name, "chunks": count})

    st.session_state["chunks"] = chunks
    st.session_state["rag_index"] = rag_index
    st.session_state["file_summaries"] = summaries
    st.session_state["messages"] = []
    st.session_state["warnings"] = warnings
    st.toast(f"索引建立完成，共 {len(chunks)} 个文本片段。", icon=":material/check_circle:")


def render_index_overview(index: RagIndex) -> None:
    dimension = index.embeddings.shape[1] if index.embeddings.size else 0
    file_count = len({chunk.file_name for chunk in index.chunks})
    metadata = load_index_metadata(LOCAL_INDEX_DIR)
    embedding_model = metadata.get("embedding_model", get_embedding_model())
    index_size = format_file_size(get_directory_size(LOCAL_INDEX_DIR))
    updated_at = get_index_updated_at(LOCAL_INDEX_DIR)
    metrics = [
        ("文本片段", f"{len(index.chunks)}"),
        ("文件数量", f"{file_count}"),
        ("向量维度", f"{dimension}"),
        ("当前模式", ANSWER_MODES[st.session_state["answer_mode"]]),
        ("向量模型", str(embedding_model)),
        ("索引大小", index_size),
        ("更新时间", updated_at),
    ]
    metric_html = "".join(
        (
            '<div class="kb-metric">'
            f'<div class="kb-metric-label">{html.escape(label)}</div>'
            f'<div class="kb-metric-value">{html.escape(value)}</div>'
            "</div>"
        )
        for label, value in metrics
    )
    st.markdown(f'<div class="kb-metric-grid">{metric_html}</div>', unsafe_allow_html=True)


def render_example_questions() -> None:
    if st.session_state["messages"]:
        return
    st.markdown('<div class="kb-section-label">示例问题</div>', unsafe_allow_html=True)
    selected = st.pills(
        "示例问题",
        options=list(EXAMPLE_QUESTION_LABELS.keys()),
        label_visibility="collapsed",
        width="stretch",
    )
    if selected:
        st.session_state["pending_question"] = EXAMPLE_QUESTION_LABELS[selected]
        st.rerun()


def render_source_overview(index: RagIndex) -> None:
    rows = get_source_summary(index.chunks)
    if not rows:
        return
    with st.expander("资料来源概览", expanded=False, icon=":material/folder:"):
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            column_config={
                "文件名": st.column_config.TextColumn("文件名", width="large"),
                "片段数": st.column_config.NumberColumn("片段数", format="%d"),
            },
        )


def render_answer_meta(message: dict) -> None:
    answer_mode = message.get("answer_mode", "strict")
    mode_label = ANSWER_MODES.get(answer_mode, answer_mode)
    reference_count = len(message.get("references", []))
    elapsed_seconds = message.get("elapsed_seconds")

    parts = [f"模式：{mode_label}", f"引用：{reference_count} 条"]
    if isinstance(elapsed_seconds, (int, float)):
        parts.append(f"耗时：{elapsed_seconds:.1f} 秒")
    chips = "".join(f"<span>{html.escape(part)}</span>" for part in parts)
    st.markdown(f'<div class="kb-answer-meta">{chips}</div>', unsafe_allow_html=True)


def render_chat() -> None:
    st.title("AI 个人知识库问答助手")
    st.caption("上传资料后提问，可选择严谨问答、分析解读、全库深搜或自由讨论，并显示引用片段。")
    st.markdown(
        (
            '<div class="kb-topline">'
            '<span class="kb-chip kb-chip-strong">DeepSeek 回答</span>'
            '<span class="kb-chip">通义千问 Embedding</span>'
            '<span class="kb-chip">FAISS 本地索引</span>'
            '<span class="kb-chip">引用可追溯</span>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    show_api_key_notice()

    index: RagIndex | None = st.session_state["rag_index"]
    if index is None:
        st.info("先在左侧上传 txt/pdf 文件，然后点击“建立索引”。", icon=":material/upload_file:")
    else:
        render_index_overview(index)
        render_source_overview(index)

    render_example_questions()

    for message in st.session_state["messages"]:
        with st.chat_message("user", avatar=":material/person:"):
            st.write(message["question"])
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            st.write(message["answer"])
            render_answer_meta(message)
            render_references(message["references"])

    pending_question = st.session_state.get("pending_question", "")
    if pending_question:
        st.session_state["pending_question"] = ""
        question = pending_question
    else:
        question = st.chat_input("输入你想问资料的问题")
    if question:
        if index is None:
            st.error("请先上传文件并建立索引。", icon=":material/database:")
            return
        if not (os.getenv("CHAT_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()):
            st.error("请先配置 CHAT_API_KEY。", icon=":material/key:")
            return

        with st.chat_message("user", avatar=":material/person:"):
            st.write(question)

        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            with st.spinner("正在检索资料并生成回答..."):
                try:
                    started_at = time.perf_counter()
                    chat_client = get_chat_client()
                    embedding_client = get_embedding_client()
                    answer, references = answer_question(
                        question,
                        index,
                        chat_client=chat_client,
                        embedding_client=embedding_client,
                        answer_mode=st.session_state["answer_mode"],
                    )
                    elapsed_seconds = time.perf_counter() - started_at
                except Exception as exc:  # noqa: BLE001 - friendly app-level message
                    st.error(f"回答失败：{exc}", icon=":material/error:")
                    return
            st.write(answer)
            render_answer_meta(
                {
                    "answer_mode": st.session_state["answer_mode"],
                    "references": references,
                    "elapsed_seconds": elapsed_seconds,
                }
            )
            render_references(references)

        st.session_state["messages"].append(
            {
                "question": question,
                "answer": answer,
                "references": references,
                "answer_mode": st.session_state["answer_mode"],
                "elapsed_seconds": elapsed_seconds,
            }
        )


def render_references(references) -> None:
    if not references:
        st.caption("没有检索到引用片段。")
        return

    with st.expander(
        f"引用来源 / 参考片段（{len(references)} 条）",
        expanded=False,
        icon=":material/article:",
    ):
        for idx, result in enumerate(references, start=1):
            chunk = result.chunk
            st.markdown(
                f"**{idx}. {chunk.file_name} · 片段 {chunk.chunk_id}** "
                f"`相关度 {result.score:.3f}`"
            )
            st.write(shorten_text(chunk.text, max_chars=180))
            with st.expander("展开全文", expanded=False, icon=":material/visibility:"):
                st.write(chunk.text)


def main() -> None:
    configure_local_paths()
    load_dotenv(PROJECT_DIR / ".env")
    st.set_page_config(page_title="AI 个人知识库问答助手", layout="wide")
    apply_design_system()
    init_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
