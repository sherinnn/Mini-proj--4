## Advanced retrieval techniques - hybrid search, reranking, query rewriting, multi query retrieval

- improving the existing baseline (proj 3)
- current code works as a single-process script
- will become painful as soon as you add more retrieval strategies (bm25, hybrid search)

Step 1: Refactor the current retrieval code into a production-ready baseline

The goal is to make your existing baseline safe to extend with:

BM25 retrieval
hybrid retrieval
reranking
query rewriting
multi-query retrieval

without turning the codebase into one giant app.py.

- production systems usually introduce a few architectural patterns:
    - A. Separate indexing from serving
    - B. Use explicit interfaces for retrieval stages