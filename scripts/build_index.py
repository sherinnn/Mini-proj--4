from app.config import AppConfig
from app.ingestion import load_text_documents, split_documents
from app.indexing import build_embedding, rebuild_vector_store


def main() -> None:
    config = AppConfig()
    docs = load_text_documents(config.data_dir)
    chunks = split_documents(docs, config)
    embeddings = build_embedding(config)
    rebuild_vector_store(config, embeddings, chunks)


if __name__ == "__main__":
    main()