# Configuration

Settings are defined in `src/llm_universal/config.py` (a
`pydantic-settings` `Settings` model) and read from a `.env` file at the
project root (copy `.env.example` to `.env` and adjust). Every field has a
sane default for local development.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:8001/v1` | OpenAI-compatible chat completions endpoint (vLLM, Ollama, llama.cpp server, ...) |
| `LLM_API_KEY` | `not-needed` | Sent as the API key; most self-hosted servers ignore it |
| `LLM_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Model name passed to the endpoint |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL |
| `QDRANT_COLLECTION` | `documents` | Collection name for the dense index |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | `sentence-transformers` model used by `DenseRetriever` |
| `RETRIEVER_TOP_K` | `5` | Chunks returned per query after RRF fusion |
| `RRF_K` | `60` | The `k` constant in reciprocal rank fusion (`1 / (k + rank + 1)`); higher values flatten the influence of rank position |

## Notes

- `docker/docker-compose.yml` maps vLLM to host port `8001` (not `8000`)
  so it doesn't collide with the FastAPI app itself — `LLM_BASE_URL`'s
  default reflects that.
- `EMBEDDING_MODEL` must match whatever a collection was originally
  indexed with; switching models requires re-indexing (different vector
  dimensions/semantics).
