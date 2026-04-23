from __future__ import annotations

from abc import ABC, abstractmethod

from app.schemas import RetrievalResult


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, *, k: int) -> RetrievalResult:
        raise NotImplementedError