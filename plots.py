"""
Plot scaling curves from results/metrics.csv.

Usage: python plots.py
Outputs: results/scaling_recall.png, results/scaling_latency.png
        (results/baseline_vs_hybrid.png if hybrid rows exist)
"""
from __future__ import annotations

import csv

import matplotlib.pyplot as plt

import config


def load_rows() -> list[dict]:
    with open(config.RESULTS_DIR / "metrics.csv") as f:
        return list(csv.DictReader(f))


def plot_recall(rows: list[dict]) -> None:
    dense = [r for r in rows if r["retriever"] == "dense"]
    dense.sort(key=lambda r: int(r["size"]))
    sizes = [int(r["size"]) for r in dense]

    fig, ax = plt.subplots(figsize=(8, 5))
    for metric in ("recall@1", "recall@5", "recall@10", "mrr@10"):
        ys = [float(r[metric]) for r in dense]
        ax.plot(sizes, ys, marker="o", label=metric)

    ax.set_xscale("log")
    ax.set_xlabel("corpus size (passages)")
    ax.set_ylabel("metric value")
    ax.set_title("Dense retrieval — recall vs corpus size")
    ax.set_ylim(0, 1.05)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out = config.RESULTS_DIR / "scaling_recall.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


def plot_latency(rows: list[dict]) -> None:
    dense = [r for r in rows if r["retriever"] == "dense"]
    dense.sort(key=lambda r: int(r["size"]))
    sizes = [int(r["size"]) for r in dense]

    fig, ax = plt.subplots(figsize=(8, 5))
    for metric, label in [("latency_p50_ms", "p50"),
                          ("latency_p95_ms", "p95"),
                          ("latency_p99_ms", "p99")]:
        ys = [float(r[metric]) for r in dense]
        ax.plot(sizes, ys, marker="o", label=label)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("corpus size (passages)")
    ax.set_ylabel("latency (ms, log)")
    ax.set_title("Dense brute-force latency vs corpus size (linear in N)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out = config.RESULTS_DIR / "scaling_latency.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


def plot_all_retrievers_at_size(rows: list[dict], target_size: int = 300_000) -> None:
    """Bar chart comparing all retrievers at one size on key metrics."""
    at_size = [r for r in rows if int(r["size"]) == target_size]
    if not at_size:
        return

    order = ["dense", "bm25", "hybrid", "hybrid_weighted", "rerank", "rerank_weighted"]
    at_size.sort(key=lambda r: order.index(r["retriever"]) if r["retriever"] in order else 99)
    names = [r["retriever"] for r in at_size]

    metrics = ("recall@1", "recall@10", "mrr@10")
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 4.5), sharey=True)

    x = list(range(len(names)))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]

    for ax, m in zip(axes, metrics):
        ys = [float(r[m]) for r in at_size]
        bars = ax.bar(x, ys, color=colors[:len(names)])
        for bar, v in zip(bars, ys):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_title(m)
        ax.set_ylim(0, 1.10)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel("metric value")
    fig.suptitle(f"All retrievers at corpus size = {target_size:,}")
    fig.tight_layout()

    out = config.RESULTS_DIR / "all_retrievers_300k.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


def plot_recall1_scaling_all(rows: list[dict]) -> None:
    """Line chart: recall@1 vs corpus size, one line per retriever."""
    by_retriever: dict[str, list[dict]] = {}
    for r in rows:
        by_retriever.setdefault(r["retriever"], []).append(r)
    for v in by_retriever.values():
        v.sort(key=lambda r: int(r["size"]))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    order = ["dense", "bm25", "hybrid", "hybrid_weighted", "rerank", "rerank_weighted"]
    for name in order:
        if name not in by_retriever:
            continue
        rs = by_retriever[name]
        sizes = [int(r["size"]) for r in rs]
        ys = [float(r["recall@1"]) for r in rs]
        ax.plot(sizes, ys, marker="o", label=name)

    ax.set_xscale("log")
    ax.set_xlabel("corpus size (passages)")
    ax.set_ylabel("recall@1")
    ax.set_title("recall@1 vs corpus size — all retrievers")
    ax.set_ylim(0.4, 1.05)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out = config.RESULTS_DIR / "recall1_all.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


def main() -> None:
    rows = load_rows()
    plot_recall(rows)
    plot_latency(rows)
    plot_all_retrievers_at_size(rows, target_size=300_000)
    plot_recall1_scaling_all(rows)


if __name__ == "__main__":
    main()
