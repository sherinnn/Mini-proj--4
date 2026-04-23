from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


def build_prompt() -> ChatPromptTemplate:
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


def build_llm(model_name: str) -> ChatOllama:
    return ChatOllama(model=model_name, temperature=0)


def format_context(docs: list[Document]) -> str:
    blocks: list[str] = []

    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        chunk_id = doc.metadata.get("chunk_id", "unknown")
        start_index = doc.metadata.get("start_index", "unknown")

        block = (
            f"[source={source}, chunk_id={chunk_id}, start_index={start_index}]\n"
            f"{doc.page_content}"
        )
        blocks.append(block)

    return "\n\n".join(blocks)


def generate_answer(
    llm: ChatOllama,
    prompt: ChatPromptTemplate,
    question: str,
    docs: list[Document],
) -> str:
    context = format_context(docs)
    messages = prompt.format_messages(context=context, question=question)
    response = llm.invoke(messages)
    return str(response.content).strip()