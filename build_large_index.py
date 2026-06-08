from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from rag_core import (
    RagIndex,
    build_chunks,
    get_embedding_client,
    get_embedding_model,
    save_rag_index,
)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE_DIR = PROJECT_DIR / "knowledge_sources"
DEFAULT_INDEX_DIR = PROJECT_DIR / "local_index"
DEFAULT_TMP_DIR = PROJECT_DIR / ".tmp"
DEFAULT_CACHE_DIR = PROJECT_DIR / ".cache"
DEFAULT_BATCH_DIR = DEFAULT_TMP_DIR / "embedding_batches"


def configure_local_paths() -> None:
    DEFAULT_TMP_DIR.mkdir(exist_ok=True)
    DEFAULT_CACHE_DIR.mkdir(exist_ok=True)
    (DEFAULT_CACHE_DIR / "pip").mkdir(exist_ok=True)
    os.environ.setdefault("TMP", str(DEFAULT_TMP_DIR))
    os.environ.setdefault("TEMP", str(DEFAULT_TMP_DIR))
    os.environ.setdefault("PIP_CACHE_DIR", str(DEFAULT_CACHE_DIR / "pip"))


def iter_source_files(source_dir: Path) -> list[tuple[str, bytes]]:
    files: list[tuple[str, bytes]] = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".txt", ".pdf"}:
            continue
        relative_name = str(path.relative_to(source_dir))
        files.append((relative_name, path.read_bytes()))
    return files


def safe_path_part(value: str) -> str:
    safe = []
    for char in value:
        if char.isalnum() or char in {"-", "_"}:
            safe.append(char)
        else:
            safe.append("_")
    return "".join(safe).strip("_") or "default"


def get_effective_batch_dir(
    batch_dir: Path,
    texts: list[str],
    batch_size: int,
) -> Path:
    sample = "\n".join(texts[:3] + texts[-3:])
    digest = hashlib.sha1(f"{len(texts)}\n{sample}".encode("utf-8")).hexdigest()[:12]
    return (
        batch_dir
        / safe_path_part(get_embedding_model())
        / f"batch_size_{batch_size}"
        / f"chunks_{len(texts)}_{digest}"
    )


def fetch_embedding_batch(
    batch_index: int,
    total_batches: int,
    batch: list[str],
    batch_path: Path,
    max_retries: int,
    retry_wait_seconds: int,
) -> tuple[int, np.ndarray]:
    if batch_path.exists():
        print(f"[{batch_index}/{total_batches}] 已存在，跳过。")
        return batch_index, np.load(batch_path).astype("float32")

    print(f"[{batch_index}/{total_batches}] 正在生成 {len(batch)} 个片段的 embedding...")
    response = None
    for attempt in range(1, max_retries + 1):
        try:
            client = get_embedding_client()
            response = client.embeddings.create(model=get_embedding_model(), input=batch)
            break
        except Exception as exc:  # noqa: BLE001 - show clear retry progress
            if attempt >= max_retries:
                print(f"[{batch_index}/{total_batches}] 失败：{exc}")
                print("已完成的批次会保存在 batch-dir，下次运行同一命令会自动跳过。")
                raise
            wait_seconds = retry_wait_seconds * attempt
            print(
                f"[{batch_index}/{total_batches}] 第 {attempt} 次失败：{exc}；"
                f"{wait_seconds} 秒后重试..."
            )
            time.sleep(wait_seconds)

    if response is None:
        raise RuntimeError("embedding API 没有返回结果。")

    batch_vectors = np.array([item.embedding for item in response.data], dtype="float32")
    np.save(batch_path, batch_vectors)
    return batch_index, batch_vectors


def build_embeddings_resumable(
    texts: list[str],
    batch_size: int,
    batch_dir: Path,
    max_retries: int,
    retry_wait_seconds: int,
    workers: int,
) -> np.ndarray:
    batch_dir = get_effective_batch_dir(batch_dir, texts, batch_size)
    batch_dir.mkdir(parents=True, exist_ok=True)
    total_batches = (len(texts) + batch_size - 1) // batch_size
    print(f"中间批次目录：{batch_dir}")
    print(f"并发数：{workers}")

    tasks = []
    for batch_index, start in enumerate(range(0, len(texts), batch_size), start=1):
        tasks.append(
            (
                batch_index,
                texts[start : start + batch_size],
                batch_dir / f"batch_{batch_index:06d}.npy",
            )
        )

    completed: dict[int, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(
                fetch_embedding_batch,
                batch_index,
                total_batches,
                batch,
                batch_path,
                max_retries,
                retry_wait_seconds,
            ): batch_index
            for batch_index, batch, batch_path in tasks
        }

        for future in as_completed(future_map):
            batch_index, batch_vectors = future.result()
            completed[batch_index] = batch_vectors

    vectors = [completed[index] for index in range(1, total_batches + 1)]
    return np.vstack(vectors).astype("float32")


def save_chunks_snapshot(chunks, batch_dir: Path) -> None:
    batch_dir.mkdir(parents=True, exist_ok=True)
    payload = [
        {"file_name": chunk.file_name, "chunk_id": chunk.chunk_id, "text": chunk.text}
        for chunk in chunks
    ]
    (batch_dir / "chunks_snapshot.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )


def build_large_index(
    source_dir: Path,
    index_dir: Path,
    batch_size: int,
    batch_dir: Path,
    max_retries: int,
    retry_wait_seconds: int,
    workers: int,
) -> None:
    files = iter_source_files(source_dir)
    if not files:
        raise RuntimeError(f"没有在 {source_dir} 找到 txt 或 pdf 文件。")

    chunks, warnings = build_chunks(files)
    for warning in warnings:
        print(f"[warning] {warning}")
    if not chunks:
        raise RuntimeError("没有提取到可索引的文本。")

    print(f"读取完成：{len(files)} 个文件，{len(chunks)} 个文本片段。")
    print("正在生成 embedding，这一步会消耗 API 额度，请耐心等待。")

    save_chunks_snapshot(chunks, batch_dir)
    embeddings = build_embeddings_resumable(
        [chunk.text for chunk in chunks],
        batch_size=batch_size,
        batch_dir=batch_dir,
        max_retries=max_retries,
        retry_wait_seconds=retry_wait_seconds,
        workers=workers,
    )
    index = RagIndex(chunks=chunks, embeddings=embeddings)
    save_rag_index(index, index_dir)

    print(f"索引已保存到：{index_dir}")
    print(f"片段数：{len(chunks)}")
    print(f"向量维度：{embeddings.shape[1]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量构建大规模本地知识库索引。")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="放置 txt/pdf 原始资料的目录。",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="保存 FAISS 索引和片段元数据的目录。",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="每次提交给 embedding API 的片段数量。",
    )
    parser.add_argument(
        "--batch-dir",
        type=Path,
        default=DEFAULT_BATCH_DIR,
        help="保存中间 embedding 批次的目录，用于失败后续跑。",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="每个 embedding 批次失败后的最大重试次数。",
    )
    parser.add_argument(
        "--retry-wait-seconds",
        type=int,
        default=8,
        help="重试等待基数，实际等待会随重试次数递增。",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="并发请求数。建议 2-4，过高可能触发限流或超时。",
    )
    return parser.parse_args()


def main() -> None:
    configure_local_paths()
    load_dotenv(PROJECT_DIR / ".env")
    args = parse_args()
    build_large_index(
        source_dir=args.source_dir,
        index_dir=args.index_dir,
        batch_size=max(1, args.batch_size),
        batch_dir=args.batch_dir,
        max_retries=max(1, args.max_retries),
        retry_wait_seconds=max(1, args.retry_wait_seconds),
        workers=max(1, args.workers),
    )


if __name__ == "__main__":
    main()
