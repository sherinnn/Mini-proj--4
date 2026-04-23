from __future__ import annotations

import hashlib
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import AppConfig

def load_text_documents(folder: Path) -> list[Document]:
    if not folder.exists():
        raise FileNotFoundError(f"Data file not found: {folder.resolve()}")
    docs: list[Document] = []

    for file_path in sorted(folder.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8").strip()
        if not text:
            continue

        docs.append(
            Document(
                page_content = text,
                metadata = {
                    "source": file_path.name,
                    "file_path": str(file_path),
                },
            )
        )

    if not docs:
        raise ValueError("No .txt documents found in the folder")
    return docs

def _stable_chunk_id(source: str, start_index: int | None, content: str) -> str:
    digest = hashlib.sha1(content.encode("utf-8")).hexdigest()[:10]
    start = start_index if start_index is not None else -1
    return f"{source}:{start}:{digest}"

def split_documents(documents: list[Document], config: AppConfig) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = config.chunk_size,
        chunk_overlap = config.chunk_overlap,
        add_start_index = True, 
    )
    chunks = splitter.split_documents(documents)

    for chunk in chunks:
        source = str(chunk.metadata.get("source","unknown"))
        start_index = str(chunk.metadata.get("start_index"))
        chunk.metadata["chunk_id"] = _stable_chunk_id(
            source = source,
            start_index=start_index,
            content = chunk.page_content,
        )
        chunk.metadata["index_version"] = config.index_version
        chunk.metadata["embedding_model"] = config.embed_model
    return chunks
    