# llm-universal

A hybrid RAG (retrieval-augmented generation) pipeline orchestrated with
[LangGraph](https://github.com/langchain-ai/langgraph) and served over a
self-hosted [vLLM](https://github.com/vllm-project/vllm) OpenAI-compatible
endpoint.

## Pages

- **[Architecture](Architecture)** — how the pieces fit together: hybrid
  retrieval (BM25 + Qdrant dense, fused with RRF), the LangGraph pipeline,
  and the serving layer.
- **[Setup](Setup)** — install dependencies, bring up Qdrant + vLLM, run the
  API.
- **[Configuration](Configuration)** — every environment variable the app
  reads, and what it controls.
- **[Demo Walkthrough](Demo-Walkthrough)** — a real end-to-end run against a
  sample PDF, including a chunking bug found and fixed along the way.
- **[Testing](Testing)** — running the test suite.

## At a glance

```
question ──▶ rewrite_query ──▶ retrieve ──▶ generate ──▶ answer
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                              ▼
              BM25 (sparse)                 Qdrant (dense)
                    └──────────────┬──────────────┘
                              RRF fusion
```

All sample data under `data/sample/` is invented for demonstration
purposes; it is not derived from any real company or dataset.
