# ============================================================
# main.py
# THE MASTER SCRIPT — runs the entire RAG pipeline end to end.
#
# What this does in order:
# 1. Generates 80,000 synthetic documents
# 2. Embeds all documents into vectors
# 3. Builds all 4 FAISS indexes
# 4. Runs the full benchmark suite
# 5. Generates benchmark charts
# 6. Launches the interactive RAG demo
#
# Run with:  python main.py
# For demo only (skip slow steps): python main.py --demo
# ============================================================

import os
import sys
import time
import json
import argparse
import numpy as np
from pathlib import Path

from config.config import (
    SYNTHETIC_DOC_COUNT, SYNTHETIC_SEED, DATA_DIR,
    EMBEDDING_DIM, FAISS_INDEX_DIR,
    BENCHMARK_QUERY_COUNT, BENCHMARK_RESULTS_DIR,
)


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════════╗
║        OPTIMIZED RAG SYSTEM WITH FAISS INDEX ENGINEERING     ║
║                                                              ║
║  • 80,000+ documents indexed                                 ║
║  • 4 index types: FlatL2, IVF, HNSW, PQ                     ║
║  • Recall@10 benchmarked across all indexes                  ║
║  • Metadata filtering pipeline                               ║
║  • GPT-4o-mini response synthesis                            ║
╚══════════════════════════════════════════════════════════════╝
    """)


def step(number: int, title: str):
    """Print a clean step header."""
    print(f"\n{'='*65}")
    print(f"  STEP {number}: {title}")
    print(f"{'='*65}")


# ══════════════════════════════════════════════════════════════
# STEP 1: Generate Documents
# ══════════════════════════════════════════════════════════════

def run_generate(force: bool = False):
    step(1, "GENERATE SYNTHETIC CORPUS")

    shard_path = Path(DATA_DIR) / "shard_000.jsonl"
    if shard_path.exists() and not force:
        # Count existing docs
        existing = sum(1 for _ in open(shard_path))
        print(f"✅ Corpus already exists ({existing:,}+ docs in shard_000)")
        print(f"   Skipping generation. Use --force to regenerate.")
        return

    from data.generator import generate_corpus
    generate_corpus(n_docs=SYNTHETIC_DOC_COUNT, seed=SYNTHETIC_SEED)


# ══════════════════════════════════════════════════════════════
# STEP 2: Embed All Documents
# ══════════════════════════════════════════════════════════════

def run_embedding(sample_size: int = None):
    step(2, "EMBED DOCUMENTS → VECTORS")

    embeddings_path = Path(FAISS_INDEX_DIR) / "embeddings.npy"

    if embeddings_path.exists():
        embeddings = np.load(str(embeddings_path))
        print(f"✅ Embeddings already exist: {embeddings.shape}")
        print(f"   Skipping embedding. Delete indices/embeddings.npy to redo.")
        return embeddings

    from data.generator import load_corpus
    from utils.embedder import Embedder

    docs = load_corpus(DATA_DIR)

    # Use sample_size if provided (for faster testing)
    if sample_size:
        docs = docs[:sample_size]
        print(f"⚡ Using {sample_size:,} docs (sample mode)")

    embedder = Embedder()
    embeddings = embedder.embed_documents(docs)

    # Save embeddings to disk so we never have to recompute
    Path(FAISS_INDEX_DIR).mkdir(parents=True, exist_ok=True)
    np.save(str(embeddings_path), embeddings)
    print(f"\n💾 Embeddings saved → {embeddings_path}")
    print(f"   Shape: {embeddings.shape} | "
          f"Size: {embeddings.nbytes / 1e6:.1f} MB")

    return embeddings


# ══════════════════════════════════════════════════════════════
# STEP 3: Build All FAISS Indexes
# ══════════════════════════════════════════════════════════════

def run_indexing(embeddings: np.ndarray, force: bool = False):
    step(3, "BUILD FAISS INDEXES")

    from indexing.faiss_indexes import build_all_indexes, load_index

    # Check if all indexes already exist
    index_names = ["flatl2", "ivf", "hnsw", "pq"]
    all_exist = all(
        Path(FAISS_INDEX_DIR, f"{n}.faiss").exists()
        for n in index_names
    )

    if all_exist and not force:
        print("✅ All 4 indexes already built:")
        for name in index_names:
            path = Path(FAISS_INDEX_DIR) / f"{name}.faiss"
            size = path.stat().st_size / 1e6
            print(f"   {name:8s} → {size:.1f} MB")
        print("   Skipping build. Use --force to rebuild.")
        return

    build_all_indexes(embeddings)


# ══════════════════════════════════════════════════════════════
# STEP 4: Run Benchmarks
# ══════════════════════════════════════════════════════════════

def run_benchmarks(embeddings: np.ndarray, force: bool = False):
    step(4, "RUN BENCHMARKS")

    results_path = Path(BENCHMARK_RESULTS_DIR) / "benchmark_results.json"

    if results_path.exists() and not force:
        print(f"✅ Benchmark results already exist: {results_path}")
        print(f"   Skipping. Use --force to re-run.")

        with open(results_path) as f:
            results = json.load(f)

        # Print the summary table
        from benchmarks.benchmark import _print_summary_table
        _print_summary_table(results)
        return results

    from benchmarks.benchmark import run_full_benchmark
    return run_full_benchmark(
        embeddings=embeddings,
        n_queries=BENCHMARK_QUERY_COUNT,
    )


# ══════════════════════════════════════════════════════════════
# STEP 5: Generate Charts
# ══════════════════════════════════════════════════════════════

def run_charts(force: bool = False):
    step(5, "GENERATE BENCHMARK CHARTS")

    charts_dir = Path(BENCHMARK_RESULTS_DIR) / "charts"
    dashboard = charts_dir / "benchmark_dashboard.png"

    if dashboard.exists() and not force:
        print(f"✅ Charts already exist in {charts_dir}/")
        for f in charts_dir.glob("*.png"):
            print(f"   📈 {f.name}")
        print("   Skipping. Use --force to regenerate.")
        return

    from benchmarks.charts import (
        setup_style, load_results,
        chart_recall, chart_latency,
        chart_memory_vs_recall, chart_build_time,
        chart_dashboard,
    )

    charts_dir.mkdir(parents=True, exist_ok=True)
    setup_style()
    results = load_results()

    chart_recall(results)
    chart_latency(results)
    chart_memory_vs_recall(results)
    chart_build_time(results)
    chart_dashboard(results)

    print(f"\n✅ All charts saved to {charts_dir}/")


# ══════════════════════════════════════════════════════════════
# STEP 6: Interactive RAG Demo
# ══════════════════════════════════════════════════════════════

def run_demo(docs: list, index_name: str = "hnsw"):
    step(6, "INTERACTIVE RAG DEMO")

    from rag.rag_pipeline import RAGPipeline, pretty_print_answer

    print(f"Starting interactive demo with '{index_name}' index...")
    pipeline = RAGPipeline(index_name=index_name, docs=docs)

    # Pre-loaded demo questions
    demo_questions = [
        {
            "query": "How does gradient descent optimize neural networks?",
            "filters": None,
        },
        {
            "query": "What are the best practices for distributed systems?",
            "filters": {"min_year": 2021},
        },
        {
            "query": "Explain vector similarity search and FAISS indexing.",
            "filters": {"is_open_access": True},
        },
    ]

    print("\n🎯 Running 3 demo queries...\n")
    for i, q in enumerate(demo_questions, 1):
        print(f"\n--- Demo Query {i}/{len(demo_questions)} ---")
        result = pipeline.ask(q["query"], filters=q["filters"])
        pretty_print_answer(result)
        time.sleep(0.5)

    # Interactive mode
    print("\n\n" + "="*65)
    print("💬 INTERACTIVE MODE — Ask your own questions!")
    print("   Type 'quit' to exit")
    print("   Type 'filter' to add metadata filters")
    print("="*65)

    while True:
        print()
        query = input("❓ Your question: ").strip()

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("\n👋 Thanks for exploring the RAG system!")
            break

        # Optional filter
        filters = None
        use_filter = input("   Add filters? (y/n): ").strip().lower()
        if use_filter == "y":
            filters = {}
            yr = input("   Min year (press Enter to skip): ").strip()
            if yr.isdigit():
                filters["min_year"] = int(yr)
            oa = input("   Open access only? (y/n): ").strip().lower()
            if oa == "y":
                filters["is_open_access"] = True
            cit = input("   Min citations (press Enter to skip): ").strip()
            if cit.isdigit():
                filters["min_citations"] = int(cit)

        result = pipeline.ask(query, filters=filters if filters else None)
        pretty_print_answer(result)


# ══════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Optimized RAG System with FAISS Index Engineering"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Skip to interactive demo (uses existing indexes)"
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Use N docs instead of 80k (faster for testing). E.g. --sample 5000"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Rebuild everything even if it already exists"
    )
    parser.add_argument(
        "--index", type=str, default="hnsw",
        choices=["flatl2", "ivf", "hnsw", "pq"],
        help="Which index to use for the demo (default: hnsw)"
    )
    args = parser.parse_args()

    print_banner()
    total_start = time.time()

    # ── Load docs for demo ────────────────────────────────────
    from data.generator import load_corpus
    docs = load_corpus(DATA_DIR)
    if args.sample:
        docs = docs[:args.sample]
        print(f"⚡ Sample mode: using {len(docs):,} documents")

    if args.demo:
        # Jump straight to demo using existing indexes
        print("\n⚡ Demo mode: skipping generation/embedding/indexing")
        run_demo(docs, index_name=args.index)
        return

    # ── Full pipeline ─────────────────────────────────────────
    run_generate(force=args.force)
    embeddings = run_embedding(sample_size=args.sample)
    run_indexing(embeddings, force=args.force)
    run_benchmarks(embeddings, force=args.force)
    run_charts(force=args.force)
    run_demo(docs[:args.sample] if args.sample else docs, index_name=args.index)

    total_min = (time.time() - total_start) / 60
    print(f"\n\n✅ COMPLETE PIPELINE FINISHED in {total_min:.1f} minutes")


if __name__ == "__main__":
    main()