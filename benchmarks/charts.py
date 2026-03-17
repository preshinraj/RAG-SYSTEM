# ============================================================
# benchmarks/charts.py
#
# Generates professional benchmark visualisation charts.
# These are what you show in your portfolio, README,
# and during technical interviews.
#
# Charts produced:
# 1. Recall@K comparison (bar chart)
# 2. Query latency comparison (bar + percentile)
# 3. Memory vs Recall tradeoff (scatter plot)
# 4. Build time comparison (horizontal bar)
# 5. Combined dashboard (all 4 in one figure)
# ============================================================

import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import BENCHMARK_RESULTS_DIR

# ── Color palette ─────────────────────────────────────────────
# Each index gets a consistent color across all charts
COLORS = {
    "FlatL2": "#2196F3",   # Blue
    "IVF":    "#FF9800",   # Orange
    "HNSW":   "#4CAF50",   # Green
    "PQ":     "#9C27B0",   # Purple
}

CHARTS_DIR = os.path.join(BENCHMARK_RESULTS_DIR, "charts")


def load_results() -> dict:
    """Load benchmark results from JSON file."""
    path = os.path.join(BENCHMARK_RESULTS_DIR, "benchmark_results.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No results found at {path}\n"
            f"Run: python benchmarks/benchmark.py first!"
        )
    with open(path) as f:
        return json.load(f)


def setup_style():
    """Apply a clean, professional style to all charts."""
    plt.rcParams.update({
        "figure.facecolor":  "#0F1117",   # Dark background
        "axes.facecolor":    "#1A1D27",
        "axes.edgecolor":    "#2D3045",
        "axes.labelcolor":   "#E0E0E0",
        "axes.titlecolor":   "#FFFFFF",
        "xtick.color":       "#B0B0B0",
        "ytick.color":       "#B0B0B0",
        "text.color":        "#E0E0E0",
        "grid.color":        "#2D3045",
        "grid.linestyle":    "--",
        "grid.alpha":        0.7,
        "font.family":       "monospace",
        "axes.titlesize":    13,
        "axes.labelsize":    11,
    })


# ══════════════════════════════════════════════════════════════
# CHART 1: Recall@K Comparison
# ══════════════════════════════════════════════════════════════

def chart_recall(results: dict, save: bool = True):
    """
    Grouped bar chart showing Recall@1, @5, @10 for each index.

    This is the most important chart — it directly shows
    which index finds the most relevant documents.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    index_names = list(results.keys())
    k_values = [1, 5, 10]
    x = np.arange(len(k_values))
    bar_width = 0.18

    for i, name in enumerate(index_names):
        recall_data = results[name]["recall"]
        values = [
            recall_data.get(f"recall@{k}", 0)
            for k in k_values
        ]
        offset = (i - len(index_names) / 2 + 0.5) * bar_width
        bars = ax.bar(
            x + offset, values,
            width=bar_width,
            color=COLORS[name],
            label=name,
            alpha=0.9,
            zorder=3,
        )
        # Add value labels on top of each bar
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.2f}",
                ha="center", va="bottom",
                fontsize=8, color="white",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"Recall@{k}" for k in k_values], fontsize=11)
    ax.set_ylabel("Recall Score (higher = better)")
    ax.set_title("Recall@K Comparison Across FAISS Index Types", pad=15)
    ax.set_ylim(0, 1.15)
    ax.axhline(y=1.0, color="#FF5252", linestyle="--", alpha=0.5, label="Perfect (1.0)")
    ax.legend(loc="lower right", framealpha=0.3)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()
    if save:
        path = os.path.join(CHARTS_DIR, "recall_comparison.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"   💾 Saved: {path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# CHART 2: Query Latency Comparison
# ══════════════════════════════════════════════════════════════

def chart_latency(results: dict, save: bool = True):
    """
    Grouped bar chart showing mean, p95, p99 latency per index.

    Lower = better. Shows that HNSW achieves better latency
    than FlatL2 while maintaining near-perfect recall.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    index_names = list(results.keys())
    metrics = ["mean_ms", "p95_ms", "p99_ms"]
    labels = ["Mean", "p95", "p99"]
    x = np.arange(len(metrics))
    bar_width = 0.18

    for i, name in enumerate(index_names):
        latency = results[name]["latency"]
        values = [latency.get(m, 0) for m in metrics]
        offset = (i - len(index_names) / 2 + 0.5) * bar_width
        bars = ax.bar(
            x + offset, values,
            width=bar_width,
            color=COLORS[name],
            label=name,
            alpha=0.9,
            zorder=3,
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                f"{val:.1f}",
                ha="center", va="bottom",
                fontsize=7.5, color="white",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Latency (ms) — lower is better")
    ax.set_title("Query Latency Distribution (Mean / p95 / p99)", pad=15)
    ax.legend(framealpha=0.3)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()
    if save:
        path = os.path.join(CHARTS_DIR, "latency_comparison.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"   💾 Saved: {path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# CHART 3: Memory vs Recall Tradeoff (Scatter)
# ══════════════════════════════════════════════════════════════

def chart_memory_vs_recall(results: dict, save: bool = True):
    """
    Scatter plot: X = memory (MB), Y = Recall@10.

    The ideal index is in the TOP-LEFT corner:
    high recall AND low memory.

    This chart shows the fundamental tradeoff in index design
    and is great for explaining engineering decisions.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, data in results.items():
        x = data["size_mb"]
        y = data["recall"].get("recall@10", 0)
        color = COLORS[name]

        ax.scatter(x, y, s=250, color=color, zorder=5, edgecolors="white", linewidth=1.5)
        ax.annotate(
            name,
            (x, y),
            textcoords="offset points",
            xytext=(10, 5),
            fontsize=11,
            color=color,
            fontweight="bold",
        )

    # Highlight the "ideal" region
    ax.axhspan(0.95, 1.05, alpha=0.07, color="#4CAF50", label="High recall zone (>0.95)")

    ax.set_xlabel("Index Size / Memory Footprint (MB)")
    ax.set_ylabel("Recall@10 (higher = better)")
    ax.set_title("Memory Footprint vs Recall@10 Tradeoff", pad=15)
    ax.set_ylim(-0.05, 1.15)
    ax.legend(framealpha=0.3)
    ax.grid(zorder=0)
    ax.set_axisbelow(True)

    # Arrow pointing to ideal zone
    ax.annotate(
        "← Ideal: high recall\n   low memory",
        xy=(0.4, 0.98),
        fontsize=9,
        color="#4CAF50",
        alpha=0.8,
    )

    plt.tight_layout()
    if save:
        path = os.path.join(CHARTS_DIR, "memory_vs_recall.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"   💾 Saved: {path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# CHART 4: Build Time Comparison
# ══════════════════════════════════════════════════════════════

def chart_build_time(results: dict, save: bool = True):
    """
    Horizontal bar chart of index build times.

    Build time matters for production systems where indexes
    need to be rebuilt when new documents are added.
    FlatL2 is instant — but it trades that for slow queries.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    names = list(results.keys())
    times = [results[n]["build_time"] for n in names]
    colors = [COLORS[n] for n in names]

    bars = ax.barh(names, times, color=colors, alpha=0.9, zorder=3, height=0.5)

    for bar, val in zip(bars, times):
        ax.text(
            val + 0.1,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}s",
            va="center", fontsize=10, color="white",
        )

    ax.set_xlabel("Build Time (seconds) — lower is better")
    ax.set_title("Index Build Time Comparison", pad=15)
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

    plt.tight_layout()
    if save:
        path = os.path.join(CHARTS_DIR, "build_time.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"   💾 Saved: {path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# CHART 5: Master Dashboard (all 4 in one)
# ══════════════════════════════════════════════════════════════

def chart_dashboard(results: dict, save: bool = True):
    """
    2x2 dashboard combining all 4 charts into one figure.
    This is the single image to include in your README/portfolio.
    """
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(
        "FAISS Index Benchmarks — RAG System Performance Analysis",
        fontsize=16, fontweight="bold", color="white", y=0.98,
    )

    # ── Top-left: Recall@K ─────────────────────────────────────
    ax1 = fig.add_subplot(2, 2, 1)
    index_names = list(results.keys())
    k_values = [1, 5, 10]
    x = np.arange(len(k_values))
    bar_width = 0.18

    for i, name in enumerate(index_names):
        values = [results[name]["recall"].get(f"recall@{k}", 0) for k in k_values]
        offset = (i - len(index_names) / 2 + 0.5) * bar_width
        ax1.bar(x + offset, values, width=bar_width,
                color=COLORS[name], label=name, alpha=0.9, zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"@{k}" for k in k_values])
    ax1.set_title("Recall@K")
    ax1.set_ylim(0, 1.2)
    ax1.axhline(1.0, color="#FF5252", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8, framealpha=0.2)
    ax1.grid(axis="y", zorder=0)

    # ── Top-right: Latency ─────────────────────────────────────
    ax2 = fig.add_subplot(2, 2, 2)
    metrics = ["mean_ms", "p95_ms", "p99_ms"]
    xlabels = ["Mean", "p95", "p99"]
    x2 = np.arange(len(metrics))

    for i, name in enumerate(index_names):
        values = [results[name]["latency"].get(m, 0) for m in metrics]
        offset = (i - len(index_names) / 2 + 0.5) * bar_width
        ax2.bar(x2 + offset, values, width=bar_width,
                color=COLORS[name], alpha=0.9, zorder=3)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(xlabels)
    ax2.set_title("Query Latency (ms)")
    ax2.set_ylabel("ms")
    ax2.grid(axis="y", zorder=0)

    # ── Bottom-left: Memory vs Recall scatter ──────────────────
    ax3 = fig.add_subplot(2, 2, 3)
    for name, data in results.items():
        ax3.scatter(
            data["size_mb"],
            data["recall"].get("recall@10", 0),
            s=200, color=COLORS[name], zorder=5,
            edgecolors="white", linewidth=1.2,
        )
        ax3.annotate(name, (data["size_mb"], data["recall"].get("recall@10", 0)),
                     xytext=(6, 4), textcoords="offset points",
                     fontsize=9, color=COLORS[name])

    ax3.set_xlabel("Size (MB)")
    ax3.set_ylabel("Recall@10")
    ax3.set_title("Memory vs Recall Tradeoff")
    ax3.set_ylim(-0.05, 1.15)
    ax3.grid(zorder=0)

    # ── Bottom-right: Build time ───────────────────────────────
    ax4 = fig.add_subplot(2, 2, 4)
    names = list(results.keys())
    times = [results[n]["build_time"] for n in names]
    colors_list = [COLORS[n] for n in names]
    bars = ax4.barh(names, times, color=colors_list, alpha=0.9, zorder=3, height=0.5)

    for bar, val in zip(bars, times):
        ax4.text(val + 0.05, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}s", va="center", fontsize=9, color="white")

    ax4.set_title("Index Build Time (s)")
    ax4.set_xlabel("Seconds")
    ax4.invert_yaxis()
    ax4.grid(axis="x", zorder=0)

    # Apply dark background to all subplots
    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_facecolor("#1A1D27")
        ax.tick_params(colors="#B0B0B0")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2D3045")

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save:
        path = os.path.join(CHARTS_DIR, "benchmark_dashboard.png")
        plt.savefig(path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"   💾 Saved: {path}")
    plt.close()
    return path


# ── RUN DIRECTLY ──────────────────────────────────────────────
if __name__ == "__main__":
    print("📊 Generating benchmark charts...")
    Path(CHARTS_DIR).mkdir(parents=True, exist_ok=True)

    setup_style()
    results = load_results()

    print("\nGenerating individual charts:")
    chart_recall(results)
    chart_latency(results)
    chart_memory_vs_recall(results)
    chart_build_time(results)

    print("\nGenerating master dashboard:")
    chart_dashboard(results)

    print(f"\n✅ All charts saved to: {CHARTS_DIR}/")
    print("\nFiles generated:")
    for f in Path(CHARTS_DIR).glob("*.png"):
        size_kb = f.stat().st_size / 1024
        print(f"   📈 {f.name} ({size_kb:.0f} KB)")