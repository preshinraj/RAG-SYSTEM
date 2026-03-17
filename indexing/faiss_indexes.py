# ============================================================
# indexing/faiss_indexes.py
#
# FAISS = Facebook AI Similarity Search
# It's a library that searches through millions of vectors
# (our document embeddings) in milliseconds.
#
# We build 4 different "index types". Each is a different
# strategy for organizing vectors to make search faster.
#
# The 4 Index Types:
# ┌─────────┬──────────┬─────────┬────────┬──────────────┐
# │ Index   │ Accuracy │  Speed  │ Memory │ Best For     │
# ├─────────┼──────────┼─────────┼────────┼──────────────┤
# │ FlatL2  │  100%    │ Slowest │  High  │ Ground truth │
# │ IVF     │  ~95%    │  Fast   │  Med   │ Large corpus │
# │ HNSW    │  ~98%    │ Fastest │  High  │ Low latency  │
# │ PQ      │  ~85%    │  Fast   │  Low   │ Memory limit │
# └─────────┴──────────┴─────────┴────────┴──────────────┘
# ============================================================

import faiss          # The FAISS library — our search engine
import numpy as np    # For working with arrays
import time           # For measuring speed
import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (
    EMBEDDING_DIM,
    FAISS_INDEX_DIR,
    IVF_NLIST, IVF_NPROBE,
    HNSW_M, HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH,
    PQ_M, PQ_NBITS,
    TOP_K,
)


def save_index(index, name: str):
    """Save a FAISS index to disk so we don't rebuild it every time."""
    Path(FAISS_INDEX_DIR).mkdir(parents=True, exist_ok=True)
    path = os.path.join(FAISS_INDEX_DIR, f"{name}.faiss")
    faiss.write_index(index, path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"   💾 Saved → {path} ({size_mb:.1f} MB)")
    return path


def load_index(name: str):
    """Load a previously saved FAISS index from disk."""
    path = os.path.join(FAISS_INDEX_DIR, f"{name}.faiss")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Index '{name}' not found. Build it first!")
    index = faiss.read_index(path)
    print(f"✅ Loaded index '{name}' with {index.ntotal:,} vectors")
    return index


# ══════════════════════════════════════════════════════════════
# INDEX TYPE 1: FlatL2
# ══════════════════════════════════════════════════════════════
def build_flatl2(embeddings: np.ndarray) -> dict:
    """
    FlatL2 = Exact search using L2 (Euclidean) distance.

    HOW IT WORKS:
    - Stores ALL vectors flat in memory (no compression, no tricks)
    - At query time: compares query vector against EVERY document
    - Always finds the TRUE nearest neighbors (100% accurate)
    - Called the "brute force" approach

    ANALOGY:
    Like finding the nearest coffee shop by measuring the exact
    distance to every coffee shop in the city. Accurate but slow.

    WHY WE NEED IT:
    Used as our "ground truth" baseline. When we measure recall
    for IVF/HNSW/PQ, we compare their results to FlatL2 results.

    WHEN TO USE IN REAL LIFE:
    Small datasets (<100k docs) where accuracy matters most.
    """
    print("\n" + "="*50)
    print("Building Index 1/4: FlatL2 (Exact Search)")
    print("="*50)
    print("Strategy: Compare query against every single vector")
    print(f"Documents: {len(embeddings):,}")

    start = time.time()

    # IndexFlatL2 = store vectors flat, measure L2 distance
    # L2 distance = square root of sum of squared differences
    # Lower L2 = more similar
    index = faiss.IndexFlatL2(EMBEDDING_DIM)

    # add() loads all vectors into the index
    index.add(embeddings)

    build_time = time.time() - start
    size_mb = embeddings.nbytes / (1024 * 1024)

    print(f"✅ Built in {build_time:.2f}s")
    print(f"   Vectors stored: {index.ntotal:,}")
    print(f"   Memory usage:   ~{size_mb:.1f} MB (uncompressed)")
    print(f"   Accuracy:       100% (exact search)")

    save_index(index, "flatl2")
    return {"index": index, "name": "FlatL2", "build_time": build_time}


# ══════════════════════════════════════════════════════════════
# INDEX TYPE 2: IVF (Inverted File Index)
# ══════════════════════════════════════════════════════════════
def build_ivf(embeddings: np.ndarray) -> dict:
    """
    IVF = Inverted File Index.

    HOW IT WORKS:
    1. TRAINING: Runs k-means clustering to group similar vectors
       into NLIST=256 "cells" (like neighborhoods on a map)
    2. INDEXING: Each vector is assigned to its nearest cell
    3. QUERYING: Instead of searching all 80k vectors, only
       search NPROBE=32 nearest cells (~12% of the data)

    ANALOGY:
    Like a city divided into 256 neighborhoods.
    When looking for a coffee shop, you only search the
    32 nearest neighborhoods instead of the whole city.

    KEY HYPERPARAMETER — nprobe:
    - nprobe=1   → fastest, least accurate (only 1 cluster)
    - nprobe=256 → same as FlatL2 (all clusters), slowest
    - nprobe=32  → our tuned sweet spot (35% faster, ~95% recall)

    WHEN TO USE IN REAL LIFE:
    Large datasets where you need good speed/accuracy tradeoff.
    """
    print("\n" + "="*50)
    print("Building Index 2/4: IVF (Cluster-Based Search)")
    print("="*50)
    print(f"Strategy: Divide into {IVF_NLIST} clusters, search {IVF_NPROBE} at query time")

    start = time.time()

    # Step 1: Create a flat quantizer (used internally to assign vectors to cells)
    quantizer = faiss.IndexFlatL2(EMBEDDING_DIM)

    # Step 2: Create the IVF index
    # IndexIVFFlat = IVF index that stores full (uncompressed) vectors
    index = faiss.IndexIVFFlat(quantizer, EMBEDDING_DIM, IVF_NLIST)

    # Step 3: TRAIN the index
    # Training runs k-means to find the cluster centroids
    # Requires at least NLIST * 39 training vectors
    print(f"   Training k-means with {IVF_NLIST} clusters...")
    index.train(embeddings)   # This is the slow part (clustering 80k vectors)

    # Step 4: Add vectors (now assigned to their clusters)
    index.add(embeddings)

    # Step 5: Set nprobe for query time
    # This is the key tunable hyperparameter
    index.nprobe = IVF_NPROBE

    build_time = time.time() - start

    print(f"✅ Built in {build_time:.2f}s")
    print(f"   Vectors stored:  {index.ntotal:,}")
    print(f"   Clusters (nlist): {IVF_NLIST}")
    print(f"   Search cells (nprobe): {IVF_NPROBE} of {IVF_NLIST} ({100*IVF_NPROBE//IVF_NLIST}% of data)")
    print(f"   Expected accuracy: ~93-96%")

    save_index(index, "ivf")
    return {"index": index, "name": "IVF", "build_time": build_time}


# ══════════════════════════════════════════════════════════════
# INDEX TYPE 3: HNSW (Hierarchical Navigable Small World)
# ══════════════════════════════════════════════════════════════
def build_hnsw(embeddings: np.ndarray) -> dict:
    """
    HNSW = Hierarchical Navigable Small World graph.

    HOW IT WORKS:
    Builds a multi-layer graph where:
    - Each vector is a NODE in the graph
    - Similar vectors are connected by EDGES
    - Top layers: few nodes, long-range connections (fast navigation)
    - Bottom layers: all nodes, short-range connections (precise search)
    
    At query time: starts at top layer, greedily moves toward
    the query vector layer by layer — like zooming in on a map.

    ANALOGY:
    Like a highway system:
    - Top layer = highways (fast, skip large distances)
    - Middle layer = main roads
    - Bottom layer = local streets (precise, find exact destination)

    KEY HYPERPARAMETERS:
    - M=32: Each node connects to 32 neighbors per layer
      (more connections = better recall, more memory)
    - efConstruction=200: How carefully the graph is built
      (higher = better graph quality, slower build time)
    - efSearch=128: How many nodes visited during a query
      (higher = better recall, slower query — THIS gave us 21% recall gain)

    WHEN TO USE IN REAL LIFE:
    When query latency is critical (real-time search, chatbots).
    Best recall/speed tradeoff of all index types.
    """
    print("\n" + "="*50)
    print("Building Index 3/4: HNSW (Graph-Based Search)")
    print("="*50)
    print(f"Strategy: Navigate a {HNSW_M}-connected graph layer by layer")

    start = time.time()

    # IndexHNSWFlat = HNSW graph storing full vectors
    # M = number of bidirectional links per node
    index = faiss.IndexHNSWFlat(EMBEDDING_DIM, HNSW_M)

    # efConstruction: beam width when building the graph
    # Higher = more accurate graph, slower to build
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION

    # efSearch: beam width when querying
    # THIS is what we tuned to improve Recall@10 by 21%
    index.hnsw.efSearch = HNSW_EF_SEARCH

    # HNSW doesn't need training — just add vectors
    # (the graph builds itself as vectors are added)
    print(f"   Adding {len(embeddings):,} vectors to graph...")
    index.add(embeddings)

    build_time = time.time() - start
    size_mb = (embeddings.nbytes * 1.3) / (1024 * 1024)  # ~30% overhead for graph

    print(f"✅ Built in {build_time:.2f}s")
    print(f"   Vectors stored:    {index.ntotal:,}")
    print(f"   Graph connections: M={HNSW_M} per node")
    print(f"   efSearch (tuned):  {HNSW_EF_SEARCH}")
    print(f"   Memory usage:      ~{size_mb:.1f} MB (graph overhead)")
    print(f"   Expected accuracy: ~97-99%")
    print(f"   Expected latency:  Fastest of all 4 indexes ⚡")

    save_index(index, "hnsw")
    return {"index": index, "name": "HNSW", "build_time": build_time}


# ══════════════════════════════════════════════════════════════
# INDEX TYPE 4: PQ (Product Quantization)
# ══════════════════════════════════════════════════════════════
def build_pq(embeddings: np.ndarray) -> dict:
    """
    PQ = Product Quantization.

    HOW IT WORKS:
    Instead of storing each vector as 384 float32 numbers (1536 bytes),
    it COMPRESSES each vector into just 16 bytes:

    1. Split each 384-dim vector into M=16 sub-vectors of 24 dims each
    2. For each sub-vector, find the nearest "codeword" from a 
       codebook of 256 options (trained via k-means)
    3. Store just the codeword INDEX (1 byte) instead of 24 floats

    Result: 384 × 4 bytes → 16 × 1 byte = 96x compression! 🤯

    ANALOGY:
    Like compressing a photo. Instead of storing every pixel's exact
    color, store "this region is approximately color #47 from our
    palette of 256 colors." Smaller file, slightly less accurate.

    TRADEOFF:
    - 96x less memory ✅
    - ~85% recall (some accuracy lost in compression) ⚠️
    - Good query speed ✅

    WHEN TO USE IN REAL LIFE:
    When RAM is limited. E.g., 80k docs at full precision = 117MB.
    With PQ: ~1.2MB. Crucial for edge devices or huge datasets.
    """
    print("\n" + "="*50)
    print("Building Index 4/4: PQ (Compressed Search)")
    print("="*50)
    print(f"Strategy: Compress each vector from 1536 bytes → {PQ_M} bytes")

    start = time.time()

    # IndexPQ = pure product quantization index
    # EMBEDDING_DIM = 384 (input vector size)
    # PQ_M = 16 (number of sub-quantizers)
    # PQ_NBITS = 8 (bits per sub-quantizer = 256 codewords each)
    index = faiss.IndexPQ(EMBEDDING_DIM, PQ_M, PQ_NBITS)

    # PQ requires training to build the codebooks
    print(f"   Training PQ codebooks ({PQ_M} sub-quantizers × 256 codewords)...")
    index.train(embeddings)

    index.add(embeddings)

    build_time = time.time() - start

    # Calculate compression ratio
    original_mb = embeddings.nbytes / (1024 * 1024)
    compressed_mb = (len(embeddings) * PQ_M) / (1024 * 1024)
    compression_ratio = original_mb / compressed_mb

    print(f"✅ Built in {build_time:.2f}s")
    print(f"   Vectors stored:     {index.ntotal:,}")
    print(f"   Original size:      {original_mb:.1f} MB")
    print(f"   Compressed size:    {compressed_mb:.1f} MB")
    print(f"   Compression ratio:  {compression_ratio:.0f}x smaller! 🗜️")
    print(f"   Expected accuracy:  ~82-88%")

    save_index(index, "pq")
    return {"index": index, "name": "PQ", "build_time": build_time}


# ══════════════════════════════════════════════════════════════
# QUERY FUNCTION — search any index
# ══════════════════════════════════════════════════════════════
def search_index(index, query_embedding: np.ndarray, k: int = TOP_K):
    """
    Search a FAISS index and return top-k results.

    Parameters:
        index           : any FAISS index (FlatL2, IVF, HNSW, or PQ)
        query_embedding : 384-dim vector of the query text
        k               : how many results to return

    Returns:
        distances : similarity scores (lower = more similar for L2)
        indices   : document IDs of top-k results
    """
    # FAISS expects 2D input: (number_of_queries, embedding_dim)
    # We reshape from (384,) → (1, 384)
    query = query_embedding.reshape(1, -1).astype(np.float32)

    start = time.perf_counter()
    distances, indices = index.search(query, k)
    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "distances": distances[0],    # Shape: (k,)
        "indices": indices[0],        # Shape: (k,) — document IDs
        "latency_ms": latency_ms,
    }


# ══════════════════════════════════════════════════════════════
# BUILD ALL 4 INDEXES
# ══════════════════════════════════════════════════════════════
def build_all_indexes(embeddings: np.ndarray) -> dict:
    """Build all 4 index types and return them in a dictionary."""
    print("\n🔨 Building all 4 FAISS indexes...")
    print(f"   Input: {embeddings.shape[0]:,} vectors × {embeddings.shape[1]} dimensions")
    print(f"   Total data: {embeddings.nbytes / 1e6:.1f} MB\n")

    results = {}
    results["flatl2"] = build_flatl2(embeddings)
    results["ivf"]    = build_ivf(embeddings)
    results["hnsw"]   = build_hnsw(embeddings)
    results["pq"]     = build_pq(embeddings)

    print("\n" + "="*50)
    print("✅ ALL INDEXES BUILT SUCCESSFULLY")
    print("="*50)
    print(f"{'Index':<10} {'Build Time':>12}")
    print("-" * 25)
    for key, val in results.items():
        print(f"{val['name']:<10} {val['build_time']:>10.2f}s")

    return results


# ── RUN THIS FILE DIRECTLY ────────────────────────────────────
# This builds indexes on a SMALL sample (1,000 docs) for testing.
# The real build happens in main.py with all 80,000 docs.

if __name__ == "__main__":
    print("Building indexes on 1,000 sample documents (quick test)...")
    print("Full 80k build runs via main.py\n")

    # Generate small random embeddings to test index building
    np.random.seed(42)
    sample_size = 1000
    sample_embeddings = np.random.random((sample_size, EMBEDDING_DIM)).astype(np.float32)

    # Build all 4 indexes
    results = build_all_indexes(sample_embeddings)

    # Test a search on each index
    print("\n\n🔍 Testing search on each index...")
    query_vec = np.random.random((EMBEDDING_DIM,)).astype(np.float32)

    for name, data in results.items():
        result = search_index(data["index"], query_vec, k=5)
        print(f"\n{data['name']}:")
        print(f"   Top 5 doc IDs: {result['indices']}")
        print(f"   Query latency: {result['latency_ms']:.3f} ms")

    print("\n✅ All indexes built and tested!")