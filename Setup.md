# Setup

## Requirements

- Python 3.11+
- Docker (for Qdrant + vLLM), or see [Demo Walkthrough](Demo-Walkthrough)
  for a no-Docker/no-GPU alternative used to smoke-test the pipeline.
- A GPU for vLLM in the default docker-compose setup (CPU-only vLLM
  builds exist but aren't wired up here).

## Standard setup (Docker + GPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env   # adjust as needed

docker compose -f docker/docker-compose.yml up -d   # Qdrant + vLLM

python scripts/ingest.py              # index data/sample/ into Qdrant
# or: python scripts/ingest.py path/to/your/docs   # any dir of .md/.pdf files

uvicorn llm_universal.api.app:app --reload
```

```bash
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question": "How long do I have to return an item?"}'
```

vLLM listens on host port `8001` (see `docker/docker-compose.yml`) so it
doesn't collide with the FastAPI app's own port `8000`; `.env.example`'s
`LLM_BASE_URL` is set accordingly.

## Ingesting your own documents

`scripts/ingest.py [source_dir]` accepts any directory of `.md`/`.pdf`
files (default: `data/sample`) and indexes it into the Qdrant collection
named by `QDRANT_COLLECTION`.

See [Configuration](Configuration) for every setting, and
[Testing](Testing) for running the test suite.
