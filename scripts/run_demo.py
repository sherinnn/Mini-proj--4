from app.config import AppConfig
from app.generation import build_llm, build_prompt
from app.indexing import build_embedding, load_vector_store
from app.pipeline import RagPipeline
from app.retrieval.dense import DenseRetriever


def main() -> None:
    config = AppConfig()

    embeddings = build_embedding(config)
    vector_store = load_vector_store(config, embeddings)

    retriever = DenseRetriever(
        vector_store=vector_store,
        relevance_threshold=config.relevance_threshold,
    )

    llm = build_llm(config.llm_model)
    prompt = build_prompt()

    pipeline = RagPipeline(config=config, retriever=retriever, llm=llm, prompt=prompt)

    for query in [
        "Can I return a damaged product after 20 days?",
        "What is the warranty period for laptops?",
    ]:
        result = pipeline.answer_question(query)

        print("\n" + "=" * 80)
        print(f"Question: {result.question}")
        print(f"Answer: {result.answer}")
        print(f"Reason: {result.reason}")
        print(f"Metadata: {result.metadata}")
        print("Retrieved sources:")
        for item in result.citations:
            print(" -", item)


if __name__ == "__main__":
    main()