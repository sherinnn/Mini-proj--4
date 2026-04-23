# what is indexing, whats Sequence?
# why are we rebuilding the vector store?

from __future__ import annotations

import logging
from typing import Sequence

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from app.config import AppConfig

logger = logging.getLogger(__name__)

def build_embedding(config: AppConfig) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=config.embed_model)

def load_vector_store(config: AppConfig, embeddings: OllamaEmbeddings) -> Chroma:
    return Chroma(
    collection_name=config.collection_name,
    embedding_function=embeddings,
    persist_directory=str(config.chroma_dir),
    )

def rebuild_vector_store(
        config: AppConfig,
        embeddings: OllamaEmbeddings,
        chunks: Sequence[Document] #????
) -> Chroma: 
    vector_store = load_vector_store(config, embeddings)
     # Mini-project acceptable shortcut:
    # delete collection and rebuild from scratch when indexing changes.
    # Better than silent duplicate accumulation.

    try:
        vector_store.delete_collection()
    except Exception:
        logger.warning("Collection delete skipped; collection may not exist yet")
    
    vector_store = load_vector_store(config, embeddings)

    ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]
    vector_store.add_documents(list(chunks), ids=ids)

    logger.info(
        "vector store rebuilt",
        extra = {
            "collection_name": config.collection_name,
            "index_version": config.index_version,
            "num_chunks": len(chunks),
            "embedding_model": config.embed_model,
        },
    )
    return vector_store

