# Testing

```bash
pip install -e ".[dev]"
pytest
```

## What's covered

- `tests/test_hybrid_retriever.py` — reciprocal rank fusion: a chunk
  ranked highly by both the sparse and dense retriever should outrank one
  found by only one of them, and a chunk found by only one retriever
  should still show up in the fused results.
- `tests/test_chunking.py` — the paragraph-boundary snapping fix
  described in [Demo Walkthrough](Demo-Walkthrough): a document with
  frequent paragraph breaks should still produce chunks close to the
  target `chunk_size`, not a flood of near-empty ones; a document shorter
  than `chunk_size` should come back as a single chunk.

Both test modules run against pure-Python logic with no external
services (no Qdrant, no LLM), so they're fast and hermetic —
`pytest` finishes in well under a second.
