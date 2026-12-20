# DocTrace — Evidence-Grounded NLP Search

DocTrace is an AI-assisted portfolio project implementing an offline-capable retrieval system for an original, fictional engineering knowledge base. It combines keyword search and latent semantic vector retrieval, returns verbatim evidence with passage IDs, and abstains when the query has insufficient indexed terms. No hosted LLM, API key or paid vector database is required.

**[Live interactive demo](https://varshith-258.github.io/DocTrace/)** · **[Source code](https://github.com/Varshith-258/DocTrace)**

## Architecture

```text
Original fictional corpus → tokenize → BM25 term counts / IDF
                                    └→ TF-IDF matrix → truncated SVD → vectors
                                                           │
Query → lexical + vector similarity → lexical gate → rank fusion
                                                    └→ cited verbatim evidence
                                                           │
                                     Python REST API / exported browser index
```

- **BM25:** frequency saturation and document-length normalization (k1 = 1.5, b = 0.75).
- **Dense retrieval:** TF-IDF vectors projected through a seeded 12-dimensional truncated SVD (latent semantic analysis), normalized for cosine similarity.
- **Hybrid ranking:** 0.65 × normalized BM25 + 0.35 × nonnegative cosine. The weights are a transparent design choice, not optimized on the evaluation queries.
- **Evidence:** candidates must have at least one indexed term in common with the query. The top candidate is shown verbatim with its passage ID and title; the original passage is preserved. Queries with less than 25% indexed term coverage or no matching candidate abstain.
- **Deployment:** Python builds and exports the index. JavaScript executes the same derived scoring model in the user's browser, so GitHub Pages can support arbitrary queries without a hosted backend. A local FastAPI REST endpoint uses Python scoring.
- **Tests:** deterministic index, no fabricated quotations, filters, ranking methods, evaluation, API, and Python/JavaScript rank parity.

## Measured retrieval evaluation

The original corpus contains 24 short fictional engineering passages. The 20 manually authored evaluation queries include direct questions, paraphrases and multiple-relevance judgments. Labels are not used to fit TF-IDF/SVD or tune fusion weights.

| Method | Recall@5 | MRR@5 | Precision@5 |
|---|---:|---:|---:|
| BM25 | 0.850 | 0.8167 | 0.190 |
| LSA | 0.850 | 0.8250 | 0.190 |
| Hybrid | 0.850 | 0.8250 | 0.190 |

Recall@5 is the mean fraction of judged-relevant passages returned in the top five; MRR@5 is the mean reciprocal rank of the first relevant passage; precision@5 uses a fixed denominator of five. These are reproducible measurements on a tiny handcrafted synthetic corpus and are **not** evidence of general production search quality. Hybrid is marginally better than the lexical baseline by MRR on this set, not universally better.

## Run locally

Tested with Python 3.12 and Node.js for the cross-language parity test.

```bash
git clone https://github.com/Varshith-258/DocTrace.git
cd DocTrace
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python retrieval.py
python -m unittest -v
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ for the dashboard and http://127.0.0.1:8000/docs for Swagger UI. For the static-only dashboard (no Python dependencies), run `python -m http.server 8080` and use http://127.0.0.1:8080/.

Example API query:

```bash
curl "http://127.0.0.1:8000/api/search?q=expired%20worker%20lease&category=Backend&mode=hybrid&k=5"
```

| Endpoint | Description |
|---|---|
| GET /api/health | Index readiness and indexed passage count |
| GET /api/search?q=...&category=All&mode=hybrid&k=5 | Ranked passages, coverage, citation and abstention reason |
| GET /api/evaluation | Measured retrieval metrics for all ranking methods |
| GET /docs | Interactive API documentation |

The lexical and latent models are precomputed in `index.json`. To add original, public-safe passages, extend `corpus.json` using unique IDs, titles, categories and text, then rerun `python retrieval.py`. Update or create independent relevance judgments for the changed corpus. Never place private documents in a public repository.

## Source map

| File | Purpose |
|---|---|
| corpus.json | 24 original fictional passages |
| eval_queries.json | 20 judged evaluation queries |
| retrieval.py | BM25, SVD index, ranking, evaluation CLI |
| index.json | Reproducibly exported model and metrics |
| search.js | Matching browser/Node scoring implementation |
| api.py | Local read-only REST API |
| index.html / style.css | Responsive interactive search workbench |
| test_retrieval.py | Nine automated test cases |
| requirements.txt | Tested dependency versions |

## Engineering trade-offs

- This is retrieval and extractive evidence, **not an LLM chatbot or full generative RAG system**. A high rank is not factual verification. The abstention gate is heuristic and can still surface unrelated evidence when words overlap.
- Full-corpus scoring is appropriate for this tiny demo; a large corpus would use an inverted index and an approximate nearest-neighbor vector store such as FAISS, with proper chunking and storage.
- SVD captures latent co-occurrence patterns, not a pretrained language model's semantics. Lexical gating misses some paraphrases with no common terms.
- Queries and relevance labels are handcrafted. A stronger evaluation needs independently judged diverse queries, adversarial no-answer tests, and uncertainty analysis.
- No authentication or fine-grained document access controls; local API is bound to localhost. The public site contains only fictional source material.

## Learn and extend

Try a paraphrase in all three ranking modes, then inspect why the results change. Add genuinely new judgment queries and compare the methods rather than tuning against the final set. For a larger implementation, create chunk metadata, versioned indexing, per-document permission filtering and an optional source-grounded generation layer. Measure retrieval improvements before introducing additional infrastructure.

Built as an AI-assisted learning project. Review and run the implementation before representing it as personal engineering experience.
