from __future__ import annotations

import logging
from langchain_chroma import Chroma

from app.schemas import RetrievalResult, ScoredChunk
from app.retrieval.base import Retriever

logger = logging.getLogger(__name__)

class DenseRetriever(Retriever):
    def __init__(self, vector_store: Chroma, relevance_threshold: float) -> None:
        self.vector_store = vector_store
        self.relevance_threshold = relevance_threshold

    def retrieve(self, query: str, *, k: int) -> RetrievalResult:
        try:
            scored_docs = self.vector_store.similarity_search_with_relevance_scores(query, k=k)
        except Exception as exc:
            logger.exception("Dense retrieval failed")
            return RetrievalResult(
                query=query,
                candidates=[],
                selected_docs=[],
                best_score=None,
                passed_threshold=False,
                retrieval_strategy="dense",
            )

        candidates = [
            ScoredChunk(
                document=doc,
                score=score,
                raw_score=score,
                retrieval_source="dense",
            )
            for doc, score in scored_docs
        ]

        best_score = candidates[0].score if candidates else None
        passed_threshold = best_score is not None and best_score >= self.relevance_threshold

        return RetrievalResult(
            query=query,
            candidates=candidates,
            selected_docs=[item.document for item in candidates],
            best_score=best_score,
            passed_threshold=passed_threshold,
            retrieval_strategy="dense",
        )