# Architecture

```
question ──▶ rewrite_query ──▶ retrieve ──▶ generate ──▶ answer
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                              ▼
              BM25 (sparse)                 Qdrant (dense)
                    └──────────────┬──────────────┘
                              RRF fusion
```

## Ingestion — `src/llm_universal/ingestion/`

- `loaders.py` reads source documents into a flat `Document` record
  (`id`, `text`, `source`, `metadata`). Markdown (`load_markdown_dir`) and
  PDF (`load_pdf`, `load_pdf_dir`, via `pypdf`) are both supported;
  `load_documents_dir` loads a directory of either.
- `chunking.py` (`split_into_chunks`) splits a `Document` into overlapping
  `Chunk`s using a character window, snapping to the nearest paragraph
  break (`\n\n`) in the back half of the window when one exists — so a
  break close to the start of the window can't shrink a chunk down to a
  handful of characters. See [Demo Walkthrough](Demo-Walkthrough) for the
  bug this fixed.

## Retrieval — `src/llm_universal/retrieval/`

- `sparse.py` — `BM25Retriever`, an in-memory BM25 index (`rank_bm25`)
  built from the same chunk set the dense index is built from, so both
  retrievers stay aligned by chunk id.
- `dense.py` — `DenseRetriever`, backed by a Qdrant collection and
  `sentence-transformers` embeddings (default model: `BAAI/bge-m3`).
- `hybrid.py` — `HybridRetriever` combines both via **reciprocal rank
  fusion (RRF)**: each retriever's top-`k*2` results are ranked, and a
  chunk's fused score is the sum of `1 / (rrf_k + rank + 1)` across the
  lists it appears in. RRF sidesteps the need to normalize BM25 scores
  and cosine similarities onto a shared scale — only rank position
  matters, so a chunk ranked highly by both signals is promoted without
  either score dominating.

## Graph — `src/llm_universal/graph/`

A 3-node [LangGraph](https://github.com/langchain-ai/langgraph) pipeline
(`build.py`), state shape in `state.py` (`RagState`):

1. **`rewrite_query`** — asks the LLM to turn the raw question into a
   short, keyword-rich search query (temperature 0).
2. **`retrieve`** — runs the hybrid retriever against the rewritten query.
3. **`generate`** — answers the original question, grounded only in the
   retrieved chunks; instructed to say "I don't know" if the context
   doesn't contain the answer.

## Serving — `src/llm_universal/serving/`

`LLMClient` is a thin wrapper around any OpenAI-compatible
`/v1/chat/completions` endpoint (the `openai` Python SDK, pointed at a
custom `base_url`). In production this points at a self-hosted
[vLLM](https://github.com/vllm-project/vllm) server
(`docker/docker-compose.yml`); any other OpenAI-compatible backend works
the same way, since `graph/nodes.py` only depends on
`LLMClient.complete(messages, temperature) -> str`.

## API — `src/llm_universal/api/`

A FastAPI app (`app.py`) that, on startup, loads `data/sample/`, builds
the hybrid retriever and the LLM client from `config.py` settings, and
compiles the graph once. `POST /chat` invokes the graph and returns the
answer plus the distinct source files it drew from.
