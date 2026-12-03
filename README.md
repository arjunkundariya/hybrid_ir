# Improving Search Engines Using Hybrid Retrieval

A small, fully reproducible information-retrieval (IR) project. It combines two search methods:

- **BM25** – a keyword-matching method (lexical retrieval).
- **Dense retrieval** – a meaning-matching method using sentence embeddings (semantic retrieval).

It then **fuses** both rankings (linear fusion and Reciprocal Rank Fusion) and optionally **reranks** the top results with a cross-encoder. Everything is evaluated on the public **BEIR SciFact** benchmark with standard IR metrics (nDCG@10, Recall@100, MRR@10).

**Example:** a query such as *"how electric cars work"* should find useful documents even when they use different words such as *"battery"*, *"motor"* or *"charging"*. BM25 finds exact word matches, dense retrieval finds similar meaning, and the hybrid combines both.

## Main result (SciFact test set, 300 queries)

| Method | nDCG@10 | Recall@100 | MRR@10 |
|---|---|---|---|
| BM25 (baseline) | 0.6637 | 0.8859 | 0.6316 |
| Dense (baseline) | 0.6451 | 0.9250 | 0.6047 |
| **Hybrid linear (α = 0.5)** | **0.7092** | 0.9583 | 0.6747 |
| Hybrid RRF (k = 10) | 0.7059 | 0.9610 | 0.6689 |

The hybrid improves nDCG@10 by **+4.6 points** over BM25 and **+6.4 points** over dense retrieval alone. Full details are in `results/RESULTS.md` and the project report.

## Repository structure

```
hybrid-ir-scifact/
├── hybrid_ir/                 # the library
│   ├── data.py                # download + load SciFact (BEIR format)
│   ├── retrievers.py          # BM25 and dense (sentence-transformers) retrievers
│   ├── fusion.py              # linear fusion and Reciprocal Rank Fusion (RRF)
│   ├── rerank.py              # optional cross-encoder reranker
│   └── metrics.py             # nDCG@k, Recall@k, MRR@k
├── tests/
│   └── test_core.py           # unit tests for metrics, fusion, BM25
├── results/
│   ├── RESULTS.md             # results table and discussion of the run
│   └── per_query_summary.txt  # how often hybrid beats each single method
├── run_experiments.py         # runs the full experiment end to end
├── hybrid_ir_scifact_colab.ipynb  # Google Colab notebook (step-by-step)
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/<your-username>/hybrid-ir-scifact.git
cd hybrid-ir-scifact
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
python -m pytest tests -q           # 1. unit tests (should print "8 passed")
python run_experiments.py           # 2. BM25 vs dense vs hybrid
python run_experiments.py --rerank  # 3. also add the cross-encoder reranker
```

The first run downloads SciFact (≈ a few MB) into `data/` and the `all-MiniLM-L6-v2` model (≈ 90 MB). Document embeddings are cached in `cache/`, so later runs are much faster. The reranker downloads `cross-encoder/ms-marco-MiniLM-L-6-v2` the first time it is used.

Outputs are written to `results/`:

- `main_results.csv` – the final test-set table.
- `alpha_sweep.csv`, `alpha_sweep.png` – effect of the fusion weight α.
- `rrf_sweep.csv` – effect of the RRF constant k.
- `per_query_ndcg.csv` – nDCG@10 for every test query and method.
- `per_query_summary.txt` – win/loss counts per query.

### Google Colab

Open `hybrid_ir_scifact_colab.ipynb` in Google Colab (**Runtime → Change runtime type → T4 GPU** is optional but speeds things up), upload the project folder or clone it from GitHub, and run the cells in order.

## Method summary

1. **BM25 (`retrievers.BM25Retriever`).** Scores each document by keyword overlap with the query, with term-frequency saturation (`k1 = 1.5`) and document-length normalisation (`b = 0.75`).
2. **Dense retrieval (`retrievers.DenseRetriever`).** Encodes each document and query into a 384-dimensional vector with `all-MiniLM-L6-v2`, then ranks by cosine similarity.
3. **Linear fusion (`fusion.linear_fusion`).** Min-max normalises each method's scores per query and computes `α · BM25 + (1 − α) · dense`. The value of α is chosen on the **train** queries.
4. **Reciprocal Rank Fusion (`fusion.rrf_fusion`).** Ignores raw scores and sums `1 / (k + rank)` for each method. This is robust when score scales differ. k is chosen on the train queries.
5. **Cross-encoder reranking (`rerank.rerank`, optional).** Re-scores the top 30 hybrid results by reading each query and document together.

**Evaluation protocol.** Fusion settings are tuned on the SciFact train queries and then evaluated once on the test queries, so the test scores are not inflated by tuning.

## Known limitations

- `rank_bm25` does not stem words (for example, "batteries" and "battery" are different tokens). The published BM25 score on SciFact (≈ 0.665) comes from Elasticsearch, which does stem, so this implementation is close but not identical.
- The dense model is small (MiniLM) and general-purpose. A domain model for biomedical text would likely score higher.
- Dense embeddings are computed once with no fine-tuning on SciFact.

## Data and credits

- **SciFact:** Wadden et al., *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020.
- **BEIR:** Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, 2021.
- **Models:** `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` from the sentence-transformers project.

## License

MIT – see `LICENSE`.
