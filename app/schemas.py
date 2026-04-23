# replace loose dict outputs with typed schemas. current answer_question() returns a raw dict. 
# That will get messy once we add:
# rewritten queries
# multiple retrieval sources
# reranking diagnostics
# latency metadata

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from langchain_core.documents import Document

@dataclass(frozen=True)
class ChunkMetadata:
    source: str
    file_path: str
    chunk_id: str
    start_index: int | None = None

@dataclass(frozen=True)
class ScoredChunk:
    document: Document
    score: float
    retrieval_source: str
    raw_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class RetrievalResult:
    query: str
    candidates: list[ScoredChunk]
    selected_docs: list[Document]
    best_score: float | None
    passed_threshold: bool
    retrieval_strategy: str

@dataclass(frozen=True)
class AnswerResult:
    question: str
    answer: str
    citations: list[str]
    retrieval: RetrievalResult
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)