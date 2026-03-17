# ============================================================
# benchmarks/benchmark.py
#
# This file SCIENTIFICALLY MEASURES our 4 FAISS indexes.
# It answers the question: "Which index is best, and why?"
#
# We measure 4 things:
#
# 1. RECALL@K
#    "Did the correct answer appear in the top K results?"
#    Recall@10 = 0.95 means 95% of queries had the right
#    answer somewhere in the top 10 results.
#    We compare IVF/HNSW/PQ against FlatL2 (ground truth).
#
# 2. QUERY LATENCY
#    How many milliseconds does one search take?
#    Measured over 200 queries, we report average + percentiles.
#
# 3. MEMORY FOOTPRINT
#    How many MB does each index use on disk?
#    Important for deployment cost decisions.
#
# 4. INDEX BUILD TIME
#    How long does building the index take from scratch?
#    Important for re-indexing pipelines.
# ============================================================

import numpy as np
import time
import os
import sys
import json
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (
    FAISS_INDEX_DIR, TOP_K, RECALL_K_VALUES,
    BENCHMARK_QUERY_COUNT, BENCHMARK_RESULTS_DIR,
    EMBEDDING_DIM, IVF_NLIST, IVF_NPROBE,
    HNSW_M, HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH,
    PQ_M, PQ_NBITS,
)
import faiss


# ══════════════════════════════════════════════════════════════
# RECALL@K MEASUREMENT
# ══════════════════════════════════════════════════════════════

def compute_recall(
    ground_truth_ids: list,
    retrieved_ids: list,
    k: int,
) -> float:
    """
    Compute Recall@K for a single query.

    WHAT IS RECALL@K?
    Recall@K asks: "Of all the relevant documents,
    how many appeared in my top K results?"

    In our setup, we use FlatL2 as ground truth.
    FlatL2 is 100% exact, so its top-K results ARE
    the true nearest neighbors.

    We then ask: "Does IVF/HNSW/PQ find the same ones?"

    Example:
        FlatL2 top-5:  [10, 42, 7, 99, 3]  ← ground truth
        HNSW   top-5:  [10, 42, 7, 99, 3]  ← Recall@5 = 1.0  (perfect)
        IVF    top-5:  [10, 42, 7, 55, 3]  ← Recall@5 = 0.8  (missed doc 99)
        PQ     top-5:  [10, 42, 88, 55, 3] ← Recall@5 = 0.6  (missed 2)

    Parameters:
        ground_truth_ids : top-K doc IDs from FlatL2 (exact search)
        retrieved_ids    : top-K doc IDs from approximate index
        k                : cutoff value

    Returns:
        Float between 0.0 and 1.0
    """
    # Take the top-k from each list
    gt_set = set(ground_truth_ids[:k])
    ret_set = set(retrieved_ids[:k])

    if len(gt_set) == 0:
        return 0.0

    # Intersection = documents found by both methods
    overlap = len(gt_set & ret_set)
    return overlap / len(gt_set)


def measure_latency(index, query_vectors: np.ndarray, k: int = TOP_K) -> dict:
    """
    Measure query latency over many queries.

    We run ALL queries and record each individual latency.
    Then compute statistics: average, min, max, p95, p99.

    WHY PERCENTILES?
    Average latency can be misleading.
    p95 = "95% of queries finish within this time"
    p99 = "99% of queries finish within this time"
    In production systems, p99 latency matters most —
    it represents the worst-case user experience.

    Parameters:
        index         : a FAISS index
        query_vectors : matrix of query embeddings (n_queries, 384)
        k             : results per query

    Returns:
        dict with latency statistics in milliseconds
    """
    latencies = []

    for i in range(len(query_vectors)):
        q = query_vectors[i].reshape(1, -1)

        start = time.perf_counter()
        index.search(q, k)
        elapsed_ms = (time.perf_counter() - start) * 1000

        latencies.append(elapsed_ms)

    latencies = np.array(latencies)
    return {
        "mean_ms":   round(float(np.mean(latencies)), 3),
        "min_ms":    round(float(np.min(latencies)), 3),
        "max_ms":    round(float(np.max(latencies)), 3),
        "p50_ms":    round(float(np.percentile(latencies, 50)), 3),
        "p95_ms":    round(float(np.percentile(latencies, 95)), 3),
        "p99_ms":    round(float(np.percentile(latencies, 99)), 3),
        "all_ms":    latencies.tolist(),
    }


def measure_index_size(index_name: str) -> float:
    """
    Return the disk size of a saved index in MB.

    Disk size ≈ memory footprint when loaded.
    This tells us the RAM cost of each index type.
    """
    path = os.path.join(FAISS_INDEX_DIR, f"{index_name}.faiss")
    if not os.path.exists(path):
        return 0.0
    return round(os.path.getsize(path) / (1024 * 1024), 2)


# ══════════════════════════════════════════════════════════════
# FULL BENCHMARK RUNNER
# ══════════════════════════════════════════════════════════════

def run_full_benchmark(
    embeddings: np.ndarray,
    n_queries: int = 200,
    seed: int = 42,
) -> dict:
    """
    Run the complete benchmark across all 4 index types.

    Steps:
    1. Build all 4 indexes from scratch (measuring build time)
    2. Generate random query vectors
    3. Get ground truth from FlatL2
    4. Measure Recall@K for each approximate index
    5. Measure latency for each index
    6. Measure memory footprint
    7. Save results to JSON

    Parameters:
        embeddings : document embedding matrix (n_docs, 384)
        n_queries  : number of test queries to run
        seed       : for reproducible query generation
    """
    print("\n" + "="*60)
    print("🏁 STARTING FULL BENCHMARK")
    print("="*60)
    print(f"Documents: {len(embeddings):,}")
    print(f"Query count: {n_queries}")
    print(f"Recall measured at K = {RECALL_K_VALUES}")
    print("="*60)

    results = {}
    rng = np.random.RandomState(seed)

    # ── STEP 1: Generate random query vectors ──────────────────
    # In a real system these would be real user queries.
    # For benchmarking we use random vectors — they test
    # the index structure independent of semantic content.
    print(f"\nGenerating {n_queries} random query vectors...")
    query_vectors = rng.random((n_queries, EMBEDDING_DIM)).astype(np.float32)
    print("✅ Queries ready")

    # ── STEP 2: Build all indexes + measure build time ─────────
    index_configs = {
        "FlatL2": lambda: _build_flatl2(embeddings),
        "IVF":    lambda: _build_ivf(embeddings),
        "HNSW":   lambda: _build_hnsw(embeddings),
        "PQ":     lambda: _build_pq(embeddings),
    }

    built_indexes = {}
    build_times = {}

    for name, builder in index_configs.items():
        print(f"\n⚙️  Building {name}...")
        start = time.time()
        index = builder()
        build_times[name] = round(time.time() - start, 2)
        built_indexes[name] = index
        print(f"   ✅ {name} built in {build_times[name]}s")

    # ── STEP 3: Get ground truth from FlatL2 ───────────────────
    print("\n📐 Computing ground truth with FlatL2...")
    flatl2 = built_indexes["FlatL2"]
    gt_distances, gt_indices = flatl2.search(query_vectors, max(RECALL_K_VALUES))
    print(f"✅ Ground truth computed for {n_queries} queries")

    # ── STEP 4: Benchmark each index ───────────────────────────
    for name, index in built_indexes.items():
        print(f"\n📊 Benchmarking {name}...")

        # Get this index's results for all queries
        _, pred_indices = index.search(query_vectors, max(RECALL_K_VALUES))

        # Compute Recall@K for each K value
        recall_scores = {}
        for k in RECALL_K_VALUES:
            recalls = []
            for q_idx in range(n_queries):
                r = compute_recall(
                    ground_truth_ids=gt_indices[q_idx].tolist(),
                    retrieved_ids=pred_indices[q_idx].tolist(),
                    k=k,
                )
                recalls.append(r)
            recall_scores[f"recall@{k}"] = round(float(np.mean(recalls)), 4)

        # Measure latency
        latency = measure_latency(index, query_vectors)

        # Measure memory
        index_file_map = {
            "FlatL2": "flatl2", "IVF": "ivf",
            "HNSW": "hnsw", "PQ": "pq"
        }
        size_mb = measure_index_size(index_file_map[name])

        results[name] = {
            "recall":     recall_scores,
            "latency":    latency,
            "size_mb":    size_mb,
            "build_time": build_times[name],
        }

        print(f"   Recall@10:  {recall_scores.get('recall@10', 'N/A')}")
        print(f"   Latency:    {latency['mean_ms']}ms avg | "
              f"{latency['p95_ms']}ms p95")
        print(f"   Index size: {size_mb} MB")
        print(f"   Build time: {build_times[name]}s")

    # ── STEP 5: Save results ────────────────────────────────────
    Path(BENCHMARK_RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    output_path = os.path.join(BENCHMARK_RESULTS_DIR, "benchmark_results.json")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n💾 Results saved → {output_path}")

    # ── STEP 6: Print summary table ────────────────────────────
    _print_summary_table(results)

    return results


def _print_summary_table(results: dict):
    """Print a clean comparison table of all benchmark results."""
    print("\n" + "="*70)
    print("📊 BENCHMARK SUMMARY")
    print("="*70)
    print(f"{'Index':<10} {'Recall@1':>9} {'Recall@5':>9} {'Recall@10':>10} "
          f"{'Latency':>10} {'p95':>8} {'Size MB':>9} {'Build(s)':>9}")
    print("-"*70)

    for name, data in results.items():
        r = data["recall"]
        l = data["latency"]
        print(
            f"{name:<10} "
            f"{r.get('recall@1', 0):>9.3f} "
            f"{r.get('recall@5', 0):>9.3f} "
            f"{r.get('recall@10', 0):>10.3f} "
            f"{l['mean_ms']:>9.2f}ms "
            f"{l['p95_ms']:>7.2f}ms "
            f"{data['size_mb']:>8.1f} "
            f"{data['build_time']:>9.2f}s"
        )

    print("="*70)
    print("\n💡 Key Insights:")
    print("   • FlatL2  = ground truth (100% recall, slowest)")
    print("   • HNSW    = best speed/accuracy tradeoff")
    print("   • IVF     = great for very large corpora")
    print("   • PQ      = best when RAM is the bottleneck")


# ── Internal index builders (lightweight, no saving) ──────────

def _build_flatl2(embeddings):
    idx = faiss.IndexFlatL2(EMBEDDING_DIM)
    idx.add(embeddings)
    return idx

def _build_ivf(embeddings):
    quantizer = faiss.IndexFlatL2(EMBEDDING_DIM)
    idx = faiss.IndexIVFFlat(quantizer, EMBEDDING_DIM, IVF_NLIST)
    idx.train(embeddings)
    idx.add(embeddings)
    idx.nprobe = IVF_NPROBE
    return idx

def _build_hnsw(embeddings):
    idx = faiss.IndexHNSWFlat(EMBEDDING_DIM, HNSW_M)
    idx.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    idx.hnsw.efSearch = HNSW_EF_SEARCH
    idx.add(embeddings)
    return idx

def _build_pq(embeddings):
    idx = faiss.IndexPQ(EMBEDDING_DIM, PQ_M, PQ_NBITS)
    idx.train(embeddings)
    idx.add(embeddings)
    return idx


# ── RUN DIRECTLY ──────────────────────────────────────────────
if __name__ == "__main__":
    print("Running benchmark on 5,000 sample documents...")
    print("(Full 80k benchmark runs via main.py)\n")

    # Use random vectors to avoid waiting for embedding
    # In main.py we use real document embeddings
    np.random.seed(42)
    sample_embeddings = np.random.random((5000, EMBEDDING_DIM)).astype(np.float32)

    results = run_full_benchmark(
        embeddings=sample_embeddings,
        n_queries=200,
    )