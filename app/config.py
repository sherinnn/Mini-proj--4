from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class AppConfig:
    data_dir = Path("data")
    chroma_dir = Path("chroma_db")
    collection_name:str = "local_rag_demo"

    llm_model: str = "qwen2.5:7b"
    embed_model: str = "nomic-embed-text"

    chunk_size: int = 500
    chunk_overlap: int = 100

    top_k: int = 3
    relevance_threshold: float = 0.45

    #added now so futute upgrades can have a place to live
    retrieval_candidate_k: int = 10
    index_version: str = "v1"
    
