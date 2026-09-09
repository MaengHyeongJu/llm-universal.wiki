# Demo Walkthrough

An end-to-end run of the pipeline against a real, multi-page PDF —
["Attention Is All You Need"](https://arxiv.org/abs/1706.03762)
(`data/pdf_sample/attention-is-all-you-need.pdf`), freely redistributable
from arXiv.

The environment this was first run in had no GPU and no Docker access, so
two backends were swapped for equivalent local alternatives **through the
same interfaces** the production code expects — `graph/build.py`,
`graph/nodes.py`, `retrieval/hybrid.py`, and `retrieval/sparse.py` ran
completely unmodified:

| Component | Production | Swapped in for this run |
|---|---|---|
| Dense retrieval | Qdrant server + `sentence-transformers` | Qdrant **embedded mode** (`QdrantClient(path=...)`, no server process) + `fastembed` (ONNX, no PyTorch) |
| Generation | Self-hosted vLLM | A local `Qwen2.5-0.5B-Instruct` GGUF model via `llama-cpp-python`, exposed through a class implementing the same `LLMClient.complete(messages, temperature)` interface |

Scripts: `scripts/demo_pdf_retrieval.py` (retrieval only) and
`scripts/demo_pdf_chat.py` (full graph, including generation).

## A real bug found along the way

The first run chunked a 39,524-character document into **1,745 chunks
averaging 84 characters each** — clearly wrong for a `chunk_size=800`
splitter.

`split_into_chunks` searched for a paragraph break (`\n\n`) anywhere in
`[start, start+chunk_size)`. On text with frequent blank lines (this PDF's
extracted text has many), that break could land just a few characters
after `start`, shrinking `end` down to almost nothing. The next iteration
then computed `start = max(end - overlap, start + 1)` — since `end` was
already small, this fell back to `start + 1`, advancing the window by a
single character per iteration for long stretches.

**Fix:** only search for a paragraph break in the *back half* of the
window (`start + chunk_size // 2` onward), so a snap only ever shrinks a
chunk down to roughly its target size, never to a sliver. After the fix,
the same document produced 60 chunks averaging 776 characters — matching
expectations for `chunk_size=800`.

A regression test (`tests/test_chunking.py`) reproduces the failure mode
with a document that has a paragraph break every ~20 characters and
asserts the splitter still produces reasonably-sized chunks.

## Sample output

```
Q: What is the main idea of the Transformer architecture?
   rewritten query: 'What is the primary concept of the Transformer architecture?'
A: The main idea of the Transformer architecture is eschewing recurrence
   and instead relying entirely on an attention mechanism to draw global
   dependencies between input and output.
   sources: ['data/pdf_sample/attention-is-all-you-need.pdf']

Q: How is multi-head attention computed?
   rewritten query: 'Multi-head attention computation: How?'
A: Multi-head attention is computed by several attention layers running
   in parallel.
   sources: ['data/pdf_sample/attention-is-all-you-need.pdf']

Q: What optimizer did the authors use for training?
   rewritten query: 'What optimizer was used by the authors for training?'
A: The authors used the Adam optimizer for training.
   sources: ['data/pdf_sample/attention-is-all-you-need.pdf']
```

All three answers are grounded correctly in the source PDF.

## Running it yourself

Requires Python 3.11+ (a `conda create -n ragdemo python=3.11` env works
well if your system Python is older):

```bash
pip install pypdf rank-bm25 "qdrant-client[fastembed]" langgraph langchain-core openai llama-cpp-python

# download a small instruct GGUF, e.g.:
curl -L -o /tmp/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf

PYTHONPATH=src python scripts/demo_pdf_chat.py
```

If `llama_cpp` fails to import with a `libstdc++`/`CXXABI` error (common
in conda environments where the system's older `libstdc++.so.6` shadows
the newer one bundled in the env), set:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
```
