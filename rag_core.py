from __future__ import annotations

import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from openai import OpenAI
from pypdf import PdfReader

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - depends on local install
    faiss = None


DEFAULT_CHAT_MODEL = "gpt-5-nano"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_API_MODE = "auto"
NO_ANSWER_TEXT = "资料中没有找到明确答案"
ANSWER_MODES = {
    "strict": "严谨问答",
    "analysis": "分析解读",
    "deep": "全库深搜",
    "free": "自由讨论",
}


@dataclass
class DocumentChunk:
    file_name: str
    chunk_id: int
    text: str


@dataclass
class SearchResult:
    chunk: DocumentChunk
    score: float


class RagIndex:
    def __init__(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")
        self.chunks = chunks
        self.embeddings = normalize_vectors(embeddings.astype("float32"))
        self._faiss_index = None

        if faiss is not None and len(self.embeddings) > 0:
            self._faiss_index = build_faiss_index(self.embeddings)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[SearchResult]:
        if not self.chunks:
            return []

        top_k = max(1, min(top_k, len(self.chunks)))
        query = normalize_vectors(query_embedding.reshape(1, -1).astype("float32"))

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query, top_k)
            return [
                SearchResult(chunk=self.chunks[int(index)], score=float(score))
                for index, score in zip(indices[0], scores[0])
                if int(index) >= 0
            ]

        scores = np.dot(self.embeddings, query[0])
        indices = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(chunk=self.chunks[int(index)], score=float(scores[int(index)]))
            for index in indices
        ]

    def search_all(self, query_embedding: np.ndarray) -> list[SearchResult]:
        if not self.chunks:
            return []
        query = normalize_vectors(query_embedding.reshape(1, -1).astype("float32"))
        scores = np.dot(self.embeddings, query[0])
        indices = np.argsort(scores)[::-1]
        return [
            SearchResult(chunk=self.chunks[int(index)], score=float(scores[int(index)]))
            for index in indices
        ]

    def expand_results(
        self,
        results: list[SearchResult],
        window: int = 1,
        max_results: int = 18,
    ) -> list[SearchResult]:
        if window <= 0:
            return results[:max_results]

        chunk_lookup = {(chunk.file_name, chunk.chunk_id): chunk for chunk in self.chunks}
        expanded: list[SearchResult] = []
        seen: set[tuple[str, int]] = set()

        for result in results:
            base = result.chunk
            for offset in range(-window, window + 1):
                key = (base.file_name, base.chunk_id + offset)
                if key in seen or key not in chunk_lookup:
                    continue
                seen.add(key)
                chunk = chunk_lookup[key]
                score = result.score if offset == 0 else result.score * 0.92
                expanded.append(SearchResult(chunk=chunk, score=score))
                if len(expanded) >= max_results:
                    return expanded

        return expanded


def get_env_value(name: str, fallback_name: str | None = None, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    if fallback_name:
        return os.getenv(fallback_name, "").strip() or default
    return default


def make_openai_client(
    api_key: str,
    base_url: str = "",
    timeout_seconds: float | None = None,
) -> OpenAI:
    if not api_key:
        raise RuntimeError("未找到 API key，请先在 .env 或系统环境变量中配置。")
    kwargs = {}
    if timeout_seconds is not None:
        kwargs["timeout"] = timeout_seconds
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url, **kwargs)
    return OpenAI(api_key=api_key, **kwargs)


def get_chat_client() -> OpenAI:
    api_key = get_env_value("CHAT_API_KEY", "OPENAI_API_KEY")
    base_url = get_env_value("CHAT_BASE_URL", "OPENAI_BASE_URL")
    timeout_seconds = float(get_env_value("CHAT_TIMEOUT_SECONDS", "OPENAI_TIMEOUT_SECONDS", "120"))
    return make_openai_client(
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
    )


def get_embedding_client() -> OpenAI:
    api_key = get_env_value("EMBEDDING_API_KEY", "OPENAI_API_KEY")
    base_url = get_env_value("EMBEDDING_BASE_URL", "OPENAI_BASE_URL")
    timeout_seconds = float(
        get_env_value("EMBEDDING_TIMEOUT_SECONDS", "OPENAI_TIMEOUT_SECONDS", "180")
    )
    return make_openai_client(
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
    )


def get_openai_client() -> OpenAI:
    return get_chat_client()


def get_chat_model() -> str:
    return get_env_value("CHAT_MODEL", "OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)


def get_embedding_model() -> str:
    return get_env_value("EMBEDDING_MODEL", "OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def get_api_mode() -> str:
    mode = get_env_value("CHAT_API_MODE", "OPENAI_API_MODE", DEFAULT_API_MODE).lower()
    if mode not in {"auto", "responses", "chat_completions"}:
        return DEFAULT_API_MODE
    return mode


def read_uploaded_file(file_name: str, file_bytes: bytes) -> str:
    suffix = os.path.splitext(file_name)[1].lower()
    if suffix == ".txt":
        return read_txt(file_bytes)
    if suffix == ".pdf":
        return read_pdf(file_bytes)
    raise ValueError(f"暂不支持 {suffix or '未知'} 文件类型。")


def read_txt(file_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="ignore")


def read_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages: list[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {page_number}]\n{text}")
    return "\n\n".join(pages)


def chunk_text(
    text: str,
    file_name: str,
    chunk_size: int = 900,
    overlap: int = 120,
) -> list[DocumentChunk]:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be larger than overlap.")

    chunks: list[DocumentChunk] = []
    start = 0
    chunk_id = 1

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(DocumentChunk(file_name=file_name, chunk_id=chunk_id, text=chunk))
            chunk_id += 1
        if end >= len(cleaned):
            break
        start = end - overlap

    return chunks


def normalize_whitespace(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n")]
    return "\n".join(line for line in lines if line)


def build_chunks(files: Iterable[tuple[str, bytes]]) -> tuple[list[DocumentChunk], list[str]]:
    chunks: list[DocumentChunk] = []
    warnings: list[str] = []

    for file_name, file_bytes in files:
        try:
            text = read_uploaded_file(file_name, file_bytes)
        except Exception as exc:  # noqa: BLE001 - show friendly file-level error
            warnings.append(f"{file_name}: 读取失败，{exc}")
            continue

        file_chunks = chunk_text(text, file_name)
        if not file_chunks:
            warnings.append(f"{file_name}: 没有提取到可用文字。")
            continue
        chunks.extend(file_chunks)

    return chunks, warnings


def create_embeddings(
    texts: list[str],
    client: OpenAI | None = None,
    batch_size: int = 64,
) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype="float32")

    client = client or get_embedding_client()
    model = get_embedding_model()
    vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.embeddings.create(model=model, input=batch)
        vectors.extend(item.embedding for item in response.data)

    return np.array(vectors, dtype="float32")


def build_rag_index(chunks: list[DocumentChunk], client: OpenAI | None = None) -> RagIndex:
    embeddings = create_embeddings([chunk.text for chunk in chunks], client=client)
    return RagIndex(chunks=chunks, embeddings=embeddings)


def build_faiss_index(embeddings: np.ndarray):
    if faiss is None:
        return None
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def save_rag_index(index: RagIndex, index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "embeddings.npy", index.embeddings.astype("float32"))

    chunks_payload = [
        {"file_name": chunk.file_name, "chunk_id": chunk.chunk_id, "text": chunk.text}
        for chunk in index.chunks
    ]
    (index_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in chunks_payload),
        encoding="utf-8",
    )

    metadata = {
        "chunk_count": len(index.chunks),
        "embedding_model": get_embedding_model(),
        "embedding_dimension": int(index.embeddings.shape[1]) if index.embeddings.size else 0,
    }
    (index_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if faiss is not None and index._faiss_index is not None:
        faiss.write_index(index._faiss_index, str(index_dir / "faiss.index"))


def load_rag_index(index_dir: Path) -> RagIndex:
    embeddings_path = index_dir / "embeddings.npy"
    chunks_path = index_dir / "chunks.jsonl"
    if not embeddings_path.exists() or not chunks_path.exists():
        raise FileNotFoundError("没有找到已保存的索引文件。")

    embeddings = np.load(embeddings_path).astype("float32")
    chunks: list[DocumentChunk] = []
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        chunks.append(
            DocumentChunk(
                file_name=item["file_name"],
                chunk_id=int(item["chunk_id"]),
                text=item["text"],
            )
        )

    index = RagIndex(chunks=chunks, embeddings=embeddings)
    faiss_path = index_dir / "faiss.index"
    if faiss is not None and faiss_path.exists():
        index._faiss_index = faiss.read_index(str(faiss_path))
    return index


def answer_question(
    question: str,
    index: RagIndex,
    chat_client: OpenAI | None = None,
    embedding_client: OpenAI | None = None,
    top_k: int | None = None,
    answer_mode: str = "strict",
) -> tuple[str, list[SearchResult]]:
    question = question.strip()
    if not question:
        raise ValueError("问题不能为空。")
    if not index.chunks:
        raise ValueError("请先上传并解析文件。")

    chat_client = chat_client or get_chat_client()
    embedding_client = embedding_client or get_embedding_client()
    retrieval_k = top_k or get_candidate_top_k(answer_mode)
    context_k = get_context_top_k(answer_mode)
    question_embedding = create_embeddings([question], client=embedding_client)[0]
    if answer_mode == "deep":
        candidates = index.search_all(question_embedding)
    else:
        candidates = index.search(question_embedding, top_k=retrieval_k)
    results = select_context_results(question, candidates, max_results=context_k)
    if answer_mode in {"analysis", "free", "deep"}:
        results = index.expand_results(
            results,
            window=get_context_window(answer_mode),
            max_results=get_expanded_context_limit(answer_mode),
        )
    context = format_context(results)

    prompt = build_answer_prompt(
        question=question,
        context=context,
        answer_mode=answer_mode,
    )

    return generate_answer(chat_client, prompt), results


def get_candidate_top_k(answer_mode: str) -> int:
    if answer_mode == "strict":
        return int(get_env_value("STRICT_CANDIDATE_K", "STRICT_TOP_K", "20"))
    if answer_mode == "analysis":
        return int(get_env_value("ANALYSIS_CANDIDATE_K", "ANALYSIS_TOP_K", "300"))
    if answer_mode == "deep":
        return int(get_env_value("DEEP_CANDIDATE_K", default="0"))
    return int(get_env_value("FREE_CANDIDATE_K", "FREE_TOP_K", "200"))


def get_context_top_k(answer_mode: str) -> int:
    if answer_mode == "strict":
        return int(get_env_value("STRICT_CONTEXT_K", default="5"))
    if answer_mode == "analysis":
        return int(get_env_value("ANALYSIS_CONTEXT_K", default="30"))
    if answer_mode == "deep":
        return int(get_env_value("DEEP_CONTEXT_K", default="40"))
    return int(get_env_value("FREE_CONTEXT_K", default="24"))


def get_expanded_context_limit(answer_mode: str) -> int:
    if answer_mode == "analysis":
        return int(get_env_value("ANALYSIS_EXPANDED_CONTEXT_K", default="48"))
    if answer_mode == "deep":
        return int(get_env_value("DEEP_EXPANDED_CONTEXT_K", default="60"))
    if answer_mode == "free":
        return int(get_env_value("FREE_EXPANDED_CONTEXT_K", default="40"))
    return int(get_env_value("STRICT_EXPANDED_CONTEXT_K", default="8"))


def get_context_window(answer_mode: str) -> int:
    if answer_mode == "deep":
        return int(get_env_value("DEEP_CONTEXT_WINDOW", default="2"))
    return int(get_env_value("CONTEXT_WINDOW", default="1"))


def select_context_results(
    question: str,
    candidates: list[SearchResult],
    max_results: int,
) -> list[SearchResult]:
    if len(candidates) <= max_results:
        return candidates

    query_terms = extract_query_terms(question)
    ranked = []
    for position, result in enumerate(candidates):
        keyword_bonus = keyword_overlap_score(query_terms, result.chunk.text)
        position_bonus = 1 / (position + 1)
        combined_score = result.score + keyword_bonus * 0.08 + position_bonus * 0.02
        ranked.append((combined_score, position, result))

    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = sorted(ranked[:max_results], key=lambda item: item[1])
    return [item[2] for item in selected]


def extract_query_terms(question: str) -> set[str]:
    terms = set(re.findall(r"[A-Za-z0-9_]{2,}", question))
    chinese_parts = re.findall(r"[\u4e00-\u9fff]+", question)
    stop_words = {
        "什么",
        "怎么",
        "如何",
        "为什么",
        "有没有",
        "是不是",
        "来源",
        "来历",
        "分析",
        "一下",
        "的",
        "了",
        "是",
        "吗",
        "呢",
    }
    for part in chinese_parts:
        cleaned = part
        for stop_word in stop_words:
            cleaned = cleaned.replace(stop_word, "")
        if len(cleaned) >= 2:
            terms.add(cleaned)
        for size in (2, 3, 4):
            for start in range(0, max(0, len(cleaned) - size + 1)):
                terms.add(cleaned[start : start + size])
    return {term for term in terms if term and term not in stop_words}


def keyword_overlap_score(query_terms: set[str], text: str) -> float:
    if not query_terms:
        return 0.0
    hits = sum(1 for term in query_terms if term in text)
    return hits / len(query_terms)


def build_answer_prompt(question: str, context: str, answer_mode: str) -> str:
    if answer_mode == "analysis":
        instruction = f"""你是一个擅长文本分析的知识库助手。

请优先根据【参考资料】回答【用户问题】，并允许在资料基础上做合理分析、归纳、推理和评价。
如果你做了推理，请明确区分“资料中直接写到的内容”和“基于资料的分析”。
如果资料不足以支撑结论，请说明不确定之处，不要把猜测说成事实。
当参考资料出现多个相关片段时，请综合它们，不要只看第一段。
回答要有条理，适合中文用户阅读。"""
    elif answer_mode == "free":
        instruction = f"""你是一个自由但负责任的 AI 助手。

请结合【参考资料】回答【用户问题】，可以使用常识、背景知识和合理推理扩展回答。
当回答涉及资料内容时，请尽量说明依据来自参考资料；当回答超出资料时，请明确说这是你的延伸分析或一般知识。
如果资料完全无关，也可以直接按一般问题回答，但不要伪造资料来源。
当参考资料出现多个相关片段时，请综合它们，不要只看第一段。
回答要自然、有帮助，适合中文用户阅读。"""
    elif answer_mode == "deep":
        instruction = f"""你是一个擅长长篇文本深度检索和综合分析的知识库助手。

系统已经先对整份资料的全部片段做了本地检索和筛选，因此【参考资料】是从全库中挑出的高相关证据。
请综合所有参考片段回答【用户问题】，尤其注意跨章节、前后文、设定伏笔、人物经历和因果关系。
如果答案需要推理，请分清：
1. 资料中直接写到的事实
2. 基于多个片段推导出的分析
3. 仍然不确定或资料没有明确交代的部分
不要因为某个片段没有直接说就立刻否定，要先综合全部片段。
回答要尽量具体，适合中文长篇小说/长文档阅读分析。"""
    else:
        instruction = f"""你是一个严谨的个人知识库问答助手。

请只根据【参考资料】回答【用户问题】。
如果参考资料中没有明确答案，直接回答：{NO_ANSWER_TEXT}
不要编造资料外的信息。
回答要简洁、清楚，适合中文用户阅读。"""

    return f"""{instruction}

【参考资料】
{context}

【用户问题】
{question}
"""


def generate_answer(client: OpenAI, prompt: str) -> str:
    mode = get_api_mode()

    if mode in {"auto", "responses"}:
        try:
            response = client.responses.create(
                model=get_chat_model(),
                input=prompt,
            )
            return response.output_text.strip()
        except Exception:
            if mode == "responses":
                raise

    response = client.chat.completions.create(
        model=get_chat_model(),
        messages=[
            {"role": "system", "content": "你是一个严谨的个人知识库问答助手。"},
            {"role": "user", "content": prompt},
        ],
    )
    content = response.choices[0].message.content or ""
    return content.strip()


def format_context(results: list[SearchResult]) -> str:
    if not results:
        return "无相关片段。"
    blocks = []
    for index, result in enumerate(results, start=1):
        chunk = result.chunk
        blocks.append(
            f"[{index}] 文件: {chunk.file_name} | 片段: {chunk.chunk_id}\n{chunk.text}"
        )
    return "\n\n".join(blocks)


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


def shorten_text(text: str, max_chars: int = 500) -> str:
    text = normalize_whitespace(text)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."
