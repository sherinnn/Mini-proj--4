from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma


# ============================================================
# CONFIG
# ============================================================


DATA_DIR = Path("data")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "local_rag_demo"

LLM_MODEL = "qwen2.5:7b"
EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

TOP_K = 3
RELEVANCE_THRESHOLD = 0.45

# Note:
# similarity_search_with_relevance_scores may require tuning depending
# on your data and setup. Start here, then adjust after testing.

# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class RetrievalResult:
    docs: list[Document]
    scored_docs: list[tuple[Document, float]]
    best_score: float | None
    passed_threshold: bool

# ============================================================
# 1) DOCUMENT INGESTION
# ============================================================

def load_text_documents(folder: Path) -> list[Document]:
    """
    Load all .txt files from the data folder into Langchain document objects
    """

    if not folder.exists():
        raise FileNotFoundError(f"Data folder not found: {folder.resolve()}")
    
    docs: list[Document] = []

    for file_path in sorted(folder.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8").strip()

        if not text:
            continue

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "file_path": str(file_path)
                }
            )
        )
    
    if not docs:
        raise ValueError("No .txt documents found in the data folder")
    return docs


# ============================================================
# 2) TEXT SPLITTING / CHUNKING
# ============================================================

def split_documents(
    documents: list[Document],
    chunk_size = CHUNK_SIZE,
    chunk_overlap = CHUNK_OVERLAP,
) -> list[Document]:
    """
    Split documents into overlapping chunks
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        add_start_index = True,
    )

    chunks = splitter.split_documents(documents)

    # add chunk ids for cleaner citations
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx

    return chunks


# ============================================================
# 3) EMBEDDINGS
# ============================================================

def build_embeddings() -> OllamaEmbeddings:
    """
    Create the Ollama embedding model
    """
    return OllamaEmbeddings(model=EMBED_MODEL)

# ============================================================
# 4) VECTOR DATABASE SETUP
# ============================================================

def build_vector_store(
        chunks: list[Document],
        embeddings: OllamaEmbeddings,
        persist_directory: str = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """
    Build a persistent Chroma vector store and add chunked documents
    """
    vector_store = Chroma(
        collection_name = collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )

    # Simple demo behavior:
    # clear old contents by recreating the collection name or reusing the DB.
    # For a real app, you'd want document IDs + upserts or deduplication.
    vector_store.add_documents(chunks)

    return vector_store

# ============================================================
# 5) RETRIEVAL
# ============================================================

def retrieve_top_k(
        vector_store: Chroma,
        query: str,
        k:int = TOP_K,
        relevance_threshold: float = RELEVANCE_THRESHOLD,
) -> RetrievalResult:
    """
    Retrieve top k documents with relevance scores,

    Scores are useful for a basic fallback rule. Thresholds are data dependent and should be tuned
    """
    scored_docs = vector_store.similarity_search_with_relevance_scores(query, k=k)

    if not scored_docs:
        return RetrievalResult(
            docs = [],
            scored_docs=[],
            best_score=None,
            passed_threshold=False,
        )
    docs = [doc for doc, _score in scored_docs]
    best_score = scored_docs[0][1]
    passed_threshold = best_score >= relevance_threshold

    return RetrievalResult(
        docs=docs,
        scored_docs=scored_docs,
        best_score=best_score,
        passed_threshold=passed_threshold,
    )

# ============================================================
# 6) PROMPT TEMPLATE
# ============================================================

def build_prompt() -> ChatPromptTemplate:
    """
    Prompt that forces grounded answering, citations and fallback
    """
    template = """
You are a careful retrieval augmented question answering assistant.

Answer ONLY using the provided context.
Do NOT use outside knowledge.
If the answer is not explicitly supported by the context, say exactly:
"I dont know based on the retrieved documents"

Rules:
1. Use only the context below
2. Be concise and clear
3. Cite supporting sources inline using this format:
[source=<filename>, chunk_id=<id>]
4. If multiple chunks support the answer, cite all relevant ones
5. Do not invent facts, rules, dates or policy details.

Context: {context}

Question: {question}

"""
    return ChatPromptTemplate.from_template(template)

# ============================================================
# 7) LLM SETUP
# ============================================================

def build_llm() -> ChatOllama:
    """
    Create the local Ollama chat model
    """
    return ChatOllama(
        model=LLM_MODEL,
        temperature=0,
    )


# ============================================================
# 8) CONTEXT FORMATTING
# ============================================================

def format_context(docs: list[Document]) -> str:
    """
    Convert retrieved docs into a prompt ready context block 
    """
    blocks: list[str] = []

    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        chunk_id = doc.metadata.get("chunk_id", "unknown")
        start_index = doc.metadata.get("start_index", "unknown")

        block = (
            f"[source={source}, chunk_id = {chunk_id}, start_index={start_index}]\n"
            f"{doc.page_content}"
        ) # Why parentheses are used here They’re just for readability and line-breaking, not for creating a tuple.
        blocks.append(block)
    return "\n\n".join(blocks)

# ============================================================
# 9) GENERATION
# ============================================================
def generate_answer(
        llm: ChatOllama,
        prompt: ChatPromptTemplate,
        question: str,
        docs: list[Document],
) -> str:
    """
    Generate answer using only the retrieved context
    """
    context = format_context(docs)
    messages = prompt.format_messages(context=context, question=question)
    response = llm.invoke(messages)
    return response.content.strip()

# ============================================================
# 10) CITATIONS / DEBUG INFO
# ============================================================
def format_retrieval_debug(scored_docs: list[tuple[Document, float]]) -> list[str]:
    """
    Build a readable list of retrieved sources and scores
    """
    results: list[str] =[]

    for doc, score in scored_docs:
        source = doc.metadata.get("source", "unknown")
        chunk_id = doc.metadata.get("chunk_id", "unknown")
        results.append(f"{source} (chunk {chunk_id}, score={score:.3f})")

    return results

# ============================================================
# 11) FULL RAG PIPELINE
# ============================================================

def answer_question(
        vector_store: Chroma,
        llm: ChatOllama,
        prompt: ChatPromptTemplate,
        question: str,
        k: int = TOP_K,
        relevance_threshold: float = RELEVANCE_THRESHOLD,
)-> dict[str, Any]:
    """
    End to end RAG flow
    - retrieve top k
    - check threshold
    - generate grounded answer
    - attach citations/debug info,
    - fallback safely when evidence is weak
    """

    retrieval = retrieve_top_k(
        vector_store=vector_store,
        query = question,
        k=k,
        relevance_threshold=relevance_threshold
    )

    # fallback #1 : no retrieved docs
    if not retrieval.docs:
        return{
            "question": question,
            "answer": "I dont know based on the retrieved documents",
            "citations": [],
            "best_score": retrieval.best_score,
            "reason": "No documents were retrieved",
        }
    
     # fallback #2 : retrieved docs below threshold

    if not retrieval.passed_threshold:
        return{
            "question": question,
            "answer": "I dont know based on the retrieved documents",
            "citations": format_retrieval_debug(retrieval.scored_docs),
            "best_score": retrieval.best_score,
            "reason": (
                f"Top score {retrieval.best_score:.3f} is below "
                f"threshold {relevance_threshold:.3f}."
            ),
        }
    
    answer = generate_answer(
        llm=llm,
        prompt=prompt,
        question=question,
        docs=retrieval.docs,
    )

    return{
        "question": question,
        "answer": answer,
        "citations": format_retrieval_debug(retrieval.scored_docs),
        "best_score": retrieval.best_score,
        "reason": "Generated from retrieved context"
    }

# ============================================================
# 12) MAIN
# ============================================================

def main() -> None:
    print("Loading documents..")
    docs = load_text_documents(DATA_DIR)

    print("splitting documents into chunks...")
    chunks = split_documents(docs)

    print("creating embeddings model...")
    embeddings = build_embeddings()

    print("Building chroma vectorstore...")
    vector_store = build_vector_store(chunks, embeddings)

    print("loading local chat model...")
    llm = build_llm()

    print("Building prompt...")
    prompt = build_prompt()

    #sample query
    query_1="Can I return a damaged product after 20 days?"
    result_1 = answer_question(
        vector_store=vector_store,
        llm = llm,
        prompt = prompt,
        question=query_1,
        k=3,
        relevance_threshold=RELEVANCE_THRESHOLD,   
    )

    print("\n" + "=" * 60)
    print("SAMPLE QUERY 1")
    print("=" * 60)
    print("Question: ", result_1["question"])
    print("Answer: ", result_1["answer"])
    print("Best score:", result_1["best_score"])
    print("Reason:", result_1["reason"])
    print("Retrieved sources:")
    for item in result_1["citations"]:
        print(" -", item)
    
    #sample query that triggers fallback
    query_2="What is the warranty period for laptops?"
    result_2 = answer_question(
        vector_store=vector_store,
        llm = llm,
        prompt = prompt,
        question=query_2,
        k=3,
        relevance_threshold=RELEVANCE_THRESHOLD,   
    )

    print("\n" + "=" * 60)
    print("SAMPLE QUERY 2")
    print("=" * 60)
    print("Question: ", result_2["question"])
    print("Answer: ", result_2["answer"])
    print("Best score:", result_2["best_score"])
    print("Reason:", result_2["reason"])
    print("Retrieved sources:")
    for item in result_2["citations"]:
        print(" -", item)

if __name__ == "__main__":
    main()