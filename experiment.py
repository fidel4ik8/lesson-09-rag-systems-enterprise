"""
Scaling experiment: dense and hybrid retrieval over 1K..300K corpus sizes.

For each size and retriever:
  build subset -> index -> search 100 queries
  -> compute recall@{1,5,10}, mrr@10, latency p50/p95/p99, RAM delta
  -> append row to results/metrics.csv
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "homework" / "template"))

import config
import embed
from data_loader import build_subset
from metrics import evaluate
from retriever import BM25Retriever, DenseRetriever, HybridRerankRetriever, HybridRetriever


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1_000_000


def _metrics_row(name: str, size: int, m: dict, latencies: list[float], ram: float) -> dict:
    return {
        "size": size,
        "retriever": name,
        "recall@1": m["recall@1"],
        "recall@5": m["recall@5"],
        "recall@10": m["recall@10"],
        "mrr@10": m["mrr@10"],
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "latency_p99_ms": round(float(np.percentile(latencies, 99)), 3),
        "ram_index_mb": round(ram, 1),
    }


def _print_row(row: dict) -> None:
    print(f"  recall@1={row['recall@1']:.3f}  recall@5={row['recall@5']:.3f}  "
          f"recall@10={row['recall@10']:.3f}  mrr@10={row['mrr@10']:.3f}")
    print(f"  latency p50={row['latency_p50_ms']}ms p95={row['latency_p95_ms']}ms "
          f"p99={row['latency_p99_ms']}ms  RAM Δ={row['ram_index_mb']}MB")


def run_dense(size: int, subset, subset_emb, eval_set, q_embs) -> dict:
    print(f"\n=== size={size:,} retriever=dense ===")
    subset_ids = [d["id"] for d in subset]

    gc.collect()
    rss_before = rss_mb()
    retr = DenseRetriever()
    retr.index(subset_ids, subset_emb)
    ram_delta = rss_mb() - rss_before

    latencies, retrieved = [], []
    for q_emb in q_embs:
        t0 = time.perf_counter()
        top = retr.search(q_emb, top_k=config.TOP_K)
        latencies.append((time.perf_counter() - t0) * 1000)
        retrieved.append(top)

    m = evaluate(eval_set, retrieved, ks=(1, 5, 10))
    row = _metrics_row("dense", size, m, latencies, ram_delta)
    _print_row(row)

    del retr
    gc.collect()
    return row


def run_bm25(size: int, subset, eval_set) -> dict:
    print(f"\n=== size={size:,} retriever=bm25 ===")
    subset_ids = [d["id"] for d in subset]
    subset_texts = [d["text"] for d in subset]

    gc.collect()
    rss_before = rss_mb()
    bm25 = BM25Retriever()
    bm25.index(subset_ids, subset_texts)
    ram_delta = rss_mb() - rss_before

    queries = [e["query"] for e in eval_set]
    latencies, retrieved = [], []
    for query in queries:
        t0 = time.perf_counter()
        top = bm25.search(query, top_k=config.TOP_K)
        latencies.append((time.perf_counter() - t0) * 1000)
        retrieved.append(top)

    m = evaluate(eval_set, retrieved, ks=(1, 5, 10))
    row = _metrics_row("bm25", size, m, latencies, ram_delta)
    _print_row(row)
    del bm25
    gc.collect()
    return row


def _run_hybrid_inner(name: str, size: int, subset, subset_emb, eval_set, q_embs,
                      dense_weight: float, bm25_weight: float) -> dict:
    print(f"\n=== size={size:,} retriever={name} (w_d={dense_weight}, w_b={bm25_weight}) ===")
    subset_ids = [d["id"] for d in subset]
    subset_texts = [d["text"] for d in subset]

    gc.collect()
    rss_before = rss_mb()

    dense = DenseRetriever()
    dense.index(subset_ids, subset_emb)

    print(f"  building BM25 index over {len(subset_texts)} docs...")
    t_idx = time.perf_counter()
    bm25 = BM25Retriever()
    bm25.index(subset_ids, subset_texts)
    print(f"  BM25 index built in {time.perf_counter() - t_idx:.1f}s")

    ram_delta = rss_mb() - rss_before

    hybrid = HybridRetriever(dense, bm25,
                             dense_weight=dense_weight, bm25_weight=bm25_weight)

    queries = [e["query"] for e in eval_set]
    latencies, retrieved = [], []
    for query, q_emb in zip(queries, q_embs):
        t0 = time.perf_counter()
        top = hybrid.search(query, q_emb, top_k=config.TOP_K)
        latencies.append((time.perf_counter() - t0) * 1000)
        retrieved.append(top)

    m = evaluate(eval_set, retrieved, ks=(1, 5, 10))
    row = _metrics_row(name, size, m, latencies, ram_delta)
    _print_row(row)

    del dense, bm25, hybrid
    gc.collect()
    return row


def run_hybrid(size: int, subset, subset_emb, eval_set, q_embs) -> dict:
    return _run_hybrid_inner("hybrid", size, subset, subset_emb, eval_set, q_embs,
                             dense_weight=1.0, bm25_weight=1.0)


def run_hybrid_weighted(size: int, subset, subset_emb, eval_set, q_embs) -> dict:
    return _run_hybrid_inner("hybrid_weighted", size, subset, subset_emb, eval_set, q_embs,
                             dense_weight=config.DENSE_WEIGHT,
                             bm25_weight=config.BM25_WEIGHT)


def run_rerank(size: int, subset, subset_emb, eval_set, q_embs,
               dense_weight: float = 1.0, bm25_weight: float = 1.0,
               name: str = "rerank") -> dict:
    print(f"\n=== size={size:,} retriever={name} (dense pool={config.DENSE_K}, w_d={dense_weight}, w_b={bm25_weight}) ===")
    subset_ids = [d["id"] for d in subset]
    subset_texts = [d["text"] for d in subset]

    gc.collect()
    rss_before = rss_mb()

    dense = DenseRetriever()
    dense.index(subset_ids, subset_emb)

    print(f"  building BM25 index over {len(subset_texts)} docs...")
    t_idx = time.perf_counter()
    bm25 = BM25Retriever()
    bm25.index(subset_ids, subset_texts)
    print(f"  BM25 index built in {time.perf_counter() - t_idx:.1f}s")

    ram_delta = rss_mb() - rss_before

    rerank = HybridRerankRetriever(dense, bm25, pool_size=config.DENSE_K,
                                   dense_weight=dense_weight, bm25_weight=bm25_weight)

    queries = [e["query"] for e in eval_set]
    latencies, retrieved = [], []
    for query, q_emb in zip(queries, q_embs):
        t0 = time.perf_counter()
        top = rerank.search(query, q_emb, top_k=config.TOP_K)
        latencies.append((time.perf_counter() - t0) * 1000)
        retrieved.append(top)

    m = evaluate(eval_set, retrieved, ks=(1, 5, 10))
    row = _metrics_row(name, size, m, latencies, ram_delta)
    _print_row(row)

    del dense, bm25, rerank
    gc.collect()
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrievers", default="dense,hybrid",
                        help="comma-separated: dense,hybrid")
    parser.add_argument("--sizes", default=",".join(str(s) for s in config.SIZES),
                        help="comma-separated sizes")
    args = parser.parse_args()

    retrievers = [r.strip() for r in args.retrievers.split(",")]
    sizes = [int(s) for s in args.sizes.split(",")]

    print(f"Loading corpus pool from {config.CORPUS_CACHE}...")
    data = json.load(open(config.CORPUS_CACHE))
    corpus_pool = data["corpus"]
    eval_set = data["eval_set"]
    print(f"  pool: {len(corpus_pool)}, eval: {len(eval_set)}")

    print(f"\nLoading embeddings from {config.EMBED_CACHE_DIR}...")
    all_emb, all_ids = embed.load_cached_embeddings(config.EMBED_CACHE_DIR)
    id_to_idx = {did: i for i, did in enumerate(all_ids)}
    print(f"  embeddings: {all_emb.shape}")

    print("\nEmbedding 100 eval queries (one-time)...")
    queries = [e["query"] for e in eval_set]
    q_embs = embed.embed_texts(queries, show_progress=False)
    print(f"  query embeddings: {q_embs.shape}")

    rows = []
    for size in sizes:
        subset = build_subset(corpus_pool, eval_set, size=size, seed=config.SEED)
        subset_ids = [d["id"] for d in subset]
        subset_emb = np.ascontiguousarray(all_emb[[id_to_idx[did] for did in subset_ids]])
        print(f"\n--- subset built: {len(subset)} docs, emb {subset_emb.shape} ---")

        if "dense" in retrievers:
            rows.append(run_dense(size, subset, subset_emb, eval_set, q_embs))
        if "bm25" in retrievers:
            rows.append(run_bm25(size, subset, eval_set))
        if "hybrid" in retrievers:
            rows.append(run_hybrid(size, subset, subset_emb, eval_set, q_embs))
        if "hybrid_weighted" in retrievers:
            rows.append(run_hybrid_weighted(size, subset, subset_emb, eval_set, q_embs))
        if "rerank" in retrievers:
            rows.append(run_rerank(size, subset, subset_emb, eval_set, q_embs))
        if "rerank_weighted" in retrievers:
            rows.append(run_rerank(size, subset, subset_emb, eval_set, q_embs,
                                   dense_weight=4.0, bm25_weight=1.0,
                                   name="rerank_weighted"))

        del subset, subset_emb
        gc.collect()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.RESULTS_DIR / "metrics.csv"

    existing = []
    if out_path.exists():
        with open(out_path) as f:
            existing = list(csv.DictReader(f))

    new_keys = {(r["size"], r["retriever"]) for r in rows}
    merged = [r for r in existing if (int(r["size"]), r["retriever"]) not in
              {(s, n) for s, n in new_keys}] + [
        {**r, "size": str(r["size"])} for r in rows
    ]
    merged.sort(key=lambda r: (int(r["size"]), r["retriever"]))

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(merged)
    print(f"\nSaved {len(merged)} rows to {out_path}")


if __name__ == "__main__":
    main()
