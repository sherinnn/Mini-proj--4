from __future__ import annotations

import logging
import time

from app.config import AppConfig
from app.generation import generate_answer
from app.retrieval.base import Retriever
from app.schemas import AnswerResult

logger = logging.getLogger(__name__)


def format_retrieval_debug(candidates) -> list[str]:
    results: list[str] = []
    for item in candidates:
        source = item.document.metadata.get("source", "unknown")
        chunk_id = item.document.metadata.get("chunk_id", "unknown")
        results.append(
            f"{source} (chunk {chunk_id}, source={item.retrieval_source}, score={item.score:.3f})"
        )
    return results


class RagPipeline:
    def __init__(self, config: AppConfig, retriever: Retriever, llm, prompt) -> None:
        self.config = config
        self.retriever = retriever
        self.llm = llm
        self.prompt = prompt

    def answer_question(self, question: str, *, k: int | None = None) -> AnswerResult:
        k = k or self.config.top_k

        started = time.perf_counter()
        retrieval = self.retriever.retrieve(question, k=k)
        retrieval_ms = (time.perf_counter() - started) * 1000

        if not retrieval.selected_docs:
            return AnswerResult(
                question=question,
                answer="I dont know based on the retrieved documents",
                citations=[],
                retrieval=retrieval,
                reason="No documents were retrieved",
                metadata={"retrieval_ms": retrieval_ms},
            )

        if not retrieval.passed_threshold:
            return AnswerResult(
                question=question,
                answer="I dont know based on the retrieved documents",
                citations=format_retrieval_debug(retrieval.candidates),
                retrieval=retrieval,
                reason=(
                    f"Top score {retrieval.best_score:.3f} is below "
                    f"threshold {self.config.relevance_threshold:.3f}."
                ),
                metadata={"retrieval_ms": retrieval_ms},
            )

        gen_started = time.perf_counter()
        answer = generate_answer(
            llm=self.llm,
            prompt=self.prompt,
            question=question,
            docs=retrieval.selected_docs,
        )
        generation_ms = (time.perf_counter() - gen_started) * 1000

        return AnswerResult(
            question=question,
            answer=answer,
            citations=format_retrieval_debug(retrieval.candidates),
            retrieval=retrieval,
            reason="Generated from retrieved context",
            metadata={
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "retrieval_strategy": retrieval.retrieval_strategy,
            },
        )