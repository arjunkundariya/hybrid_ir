"""Run the full experiment: BM25 vs Dense vs Hybrid (linear, RRF) on BEIR SciFact.

Protocol: fusion hyper-parameters (alpha, RRF k) are tuned on the TRAIN queries and the chosen
values are evaluated once on the TEST queries.

Usage:  python run_experiments.py [--rerank]
"""
import argparse
import csv
import os

import numpy as np

from hybrid_ir.data import download, load_corpus, load_split
from hybrid_ir.fusion import fuse_run_linear, fuse_run_rrf
from hybrid_ir.metrics import evaluate
from hybrid_ir.retrievers import BM25Retriever, DenseRetriever

ALPHAS = [round(a, 2) for a in np.arange(0.0, 1.0001, 0.1)]
RRF_KS = [10, 20, 40, 60, 100]
MAIN = "nDCG@10"


def save_csv(path, rows, header):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="scifact")
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--rerank", action="store_true", help="add cross-encoder reranking of hybrid")
    p.add_argument("--rerank-depth", type=int, default=30)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- data ----
    path = download(args.dataset)
    doc_ids, texts = load_corpus(path)
    train_q, train_rel = load_split(path, "train")
    test_q, test_rel = load_split(path, "test")
    print(f"{len(doc_ids)} docs | {len(train_q)} train queries | {len(test_q)} test queries")

    # ---- first-stage retrieval (run once for all queries) ----
    all_q = {**train_q, **test_q}
    print("BM25 ...")
    bm25_run = BM25Retriever(doc_ids, texts).search(all_q, args.top_k)
    print("Dense ...")
    dense_run = DenseRetriever(doc_ids, texts, args.model).search(all_q, args.top_k)

    def split(run, qs):
        return {q: run[q] for q in qs}

    def ev(run, split_name):
        q, rel = (train_q, train_rel) if split_name == "train" else (test_q, test_rel)
        return evaluate(split(run, q), rel)

    # ---- tune on TRAIN ----
    alpha_rows, best_alpha, best_train = [], None, -1.0
    for a in ALPHAS:
        run = fuse_run_linear(bm25_run, dense_run, a, args.top_k)
        tr, _ = ev(run, "train")
        te, _ = ev(run, "test")
        alpha_rows.append([a, tr[MAIN], te[MAIN]])
        if tr[MAIN] > best_train:
            best_alpha, best_train = a, tr[MAIN]
    save_csv(os.path.join(args.out, "alpha_sweep.csv"), alpha_rows, ["alpha", "train_nDCG@10", "test_nDCG@10"])

    rrf_rows, best_k, best_train_k = [], None, -1.0
    for k in RRF_KS:
        run = fuse_run_rrf(bm25_run, dense_run, k, args.top_k)
        tr, _ = ev(run, "train")
        te, _ = ev(run, "test")
        rrf_rows.append([k, tr[MAIN], te[MAIN]])
        if tr[MAIN] > best_train_k:
            best_k, best_train_k = k, tr[MAIN]
    save_csv(os.path.join(args.out, "rrf_sweep.csv"), rrf_rows, ["k", "train_nDCG@10", "test_nDCG@10"])
    print(f"Chosen on train: alpha={best_alpha}, RRF k={best_k}")

    # ---- final TEST evaluation ----
    runs = {
        "BM25 (baseline)": bm25_run,
        "Dense (baseline)": dense_run,
        f"Hybrid linear (alpha={best_alpha})": fuse_run_linear(bm25_run, dense_run, best_alpha, args.top_k),
        f"Hybrid RRF (k={best_k})": fuse_run_rrf(bm25_run, dense_run, best_k, args.top_k),
    }
    if args.rerank:
        from hybrid_ir.rerank import rerank
        doc_text = dict(zip(doc_ids, texts))
        base = runs[f"Hybrid linear (alpha={best_alpha})"]
        runs[f"Hybrid linear + cross-encoder (top {args.rerank_depth})"] = rerank(
            split(base, test_q), test_q, doc_text, depth=args.rerank_depth, top_k=args.top_k)

    table, per_query = [], {}
    for name, run in runs.items():
        m, pq = ev(run, "test")
        table.append([name] + [round(v, 4) for v in m.values()])
        per_query[name] = pq
    header = ["Method"] + list(m.keys())
    save_csv(os.path.join(args.out, "main_results.csv"), table, header)

    print("\nTEST RESULTS")
    print(" | ".join(header))
    for r in table:
        print(" | ".join(str(x) for x in r))

    # ---- per-query analysis ----
    names = list(per_query)
    hyb = names[2]
    rows = [[qid, test_q[qid]] + [round(per_query[n][qid], 4) for n in names] for qid in test_q]
    save_csv(os.path.join(args.out, "per_query_ndcg.csv"), rows, ["qid", "query"] + names)

    b, d, h = (np.array([per_query[n][q] for q in test_q]) for n in (names[0], names[1], hyb))
    summary = {
        "queries": len(test_q),
        "dense better than BM25": int((d > b).sum()),
        "BM25 better than dense": int((b > d).sum()),
        "tie": int((b == d).sum()),
        "hybrid >= both": int(((h >= b) & (h >= d)).sum()),
        "hybrid better than both": int(((h > b) & (h > d)).sum()),
        "hybrid worse than both": int(((h < b) & (h < d)).sum()),
    }
    print("\nPer-query summary:", summary)
    with open(os.path.join(args.out, "per_query_summary.txt"), "w") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    # ---- plot alpha sweep ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = [r[0] for r in alpha_rows]
    plt.figure(figsize=(6, 4))
    plt.plot(a, [r[1] for r in alpha_rows], "o-", label="train queries")
    plt.plot(a, [r[2] for r in alpha_rows], "s-", label="test queries")
    plt.axvline(best_alpha, ls="--", c="gray", label=f"alpha chosen on train = {best_alpha}")
    plt.xlabel(r"$\alpha$ (weight on BM25; 0 = dense only, 1 = BM25 only)")
    plt.ylabel("nDCG@10")
    plt.title("Linear fusion: effect of $\\alpha$ (SciFact)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "alpha_sweep.png"), dpi=200)
    print(f"\nSaved tables and plot to {args.out}/")


if __name__ == "__main__":
    main()
