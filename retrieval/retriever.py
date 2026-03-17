# ============================================================
# retrieval/retriever.py
#
# This is the SEARCH PIPELINE — the layer between the user's
# question and the FAISS index.
#
# It does 3 things:
# 1. Takes a plain English query ("What is gradient descent?")
# 2. Converts it to a vector using our embedder
# 3. Searches FAISS and returns matching documents
#
# BONUS: It also has a METADATA FILTER layer.
# Example: "Only return papers from 2022 about machine learning"
# FAISS finds similar vectors → filter removes wrong years/domains
# ============================================================

import numpy as np
import time
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import TOP_K
from utils.embedder import Embedder
from indexing.faiss_indexes import load_index, search_index


class Retriever:
    """
    The main search engine for our RAG system.

    Takes a natural language query → returns relevant documents.

    Usage:
        retriever = Retriever(index_name="hnsw", docs=my_docs)
        results = retriever.search("What is gradient descent?", top_k=5)
    """

    def __init__(self, index_name: str, docs: list):
        """
        Set up the retriever with a specific FAISS index.

        Parameters:
            index_name : "flatl2", "ivf", "hnsw", or "pq"
            docs       : the full list of document dicts from generator.py
                         (needed to return actual text, not just IDs)
        """
        print(f"\n🔧 Setting up Retriever with '{index_name}' index...")

        # Load the pre-built FAISS index from disk
        self.index = load_index(index_name)
        self.index_name = index_name

        # Store documents in a dict for fast lookup by ID
        # Instead of searching a list, we can do docs[id] instantly
        self.docs = {doc["doc_id"]: doc for doc in docs}
        self.doc_list = docs   # Keep the original list too

        # Load the embedding model (converts query text → vector)
        self.embedder = Embedder()

        print(f"✅ Retriever ready!")
        print(f"   Index: {index_name}")
        print(f"   Documents: {len(self.docs):,}\n")

    def search(
        self,
        query: str,
        top_k: int = TOP_K,
        filters: dict = None,
    ) -> dict:
        """
        Search for documents matching the query.

        Parameters:
            query  : plain English question or search text
            top_k  : how many results to return
            filters: optional dict to filter results by metadata
                     Example: {"domain": "machine_learning", "year": 2022}
                     Example: {"min_citations": 100}
                     Example: {"is_open_access": True}

        Returns:
            dict with results, timings, and query info
        """
        total_start = time.perf_counter()

        # ── STEP 1: Embed the query ──────────────────────────────
        # Convert plain text → 384-dim vector
        embed_start = time.perf_counter()
        query_vector = self.embedder.embed_one(query)
        embed_time = (time.perf_counter() - embed_start) * 1000

        # ── STEP 2: Search FAISS ─────────────────────────────────
        # Find the top-k most similar vectors in the index
        # If filters are active, we over-fetch to account for filtered-out docs
        fetch_k = top_k * 5 if filters else top_k
        search_result = search_index(self.index, query_vector, k=fetch_k)

        faiss_indices = search_result["indices"]    # Document IDs
        faiss_distances = search_result["distances"] # Similarity scores
        faiss_time = search_result["latency_ms"]

        # ── STEP 3: Retrieve document text ───────────────────────
        # Map FAISS integer IDs → actual document dicts
        raw_results = []
        for rank, (doc_idx, distance) in enumerate(zip(faiss_indices, faiss_distances)):
            if doc_idx == -1:   # FAISS returns -1 for empty slots
                continue

            # Look up the actual document
            doc = self.doc_list[doc_idx] if doc_idx < len(self.doc_list) else None
            if doc is None:
                continue

            raw_results.append({
                "rank": rank + 1,
                "doc_id": doc["doc_id"],
                "text": doc["text"],
                "metadata": doc["metadata"],
                "distance": float(distance),
                # Convert distance to a 0-1 similarity score
                # (lower distance = higher similarity)
                "similarity_score": float(1 / (1 + distance)),
            })

        # ── STEP 4: Apply metadata filters ───────────────────────
        # This is our custom filter layer ON TOP of FAISS
        # FAISS only does vector similarity — it knows nothing about metadata
        # We add filtering here in Python after retrieval
        filter_start = time.perf_counter()
        if filters:
            raw_results = self._apply_filters(raw_results, filters)
        filter_time = (time.perf_counter() - filter_start) * 1000

        # Trim to requested top_k after filtering
        final_results = raw_results[:top_k]

        total_time = (time.perf_counter() - total_start) * 1000

        return {
            "query": query,
            "results": final_results,
            "num_results": len(final_results),
            "filters_applied": filters or {},
            "timings": {
                "embed_ms":   round(embed_time, 3),
                "faiss_ms":   round(faiss_time, 3),
                "filter_ms":  round(filter_time, 3),
                "total_ms":   round(total_time, 3),
            },
            "index_used": self.index_name,
        }

    def _apply_filters(self, results: list, filters: dict) -> list:
        """
        Filter retrieved documents by their metadata fields.

        This runs AFTER FAISS retrieval — it's a post-processing step.
        FAISS finds the most similar vectors, then we remove any that
        don't match the user's filters.

        Supported filters:
            domain         : exact match  e.g. "machine_learning"
            year           : exact match  e.g. 2022
            min_year       : minimum year e.g. 2020
            max_year       : maximum year e.g. 2023
            is_open_access : boolean      e.g. True
            min_citations  : minimum      e.g. 100
            author         : exact match  e.g. "Author_42"
        """
        filtered = []
        for result in results:
            meta = result["metadata"]
            passed = True

            # Domain filter — exact match on domain string
            if "domain" in filters:
                if meta.get("domain") != filters["domain"]:
                    passed = False

            # Year filters
            if "year" in filters:
                if meta.get("year") != filters["year"]:
                    passed = False

            if "min_year" in filters:
                if meta.get("year", 0) < filters["min_year"]:
                    passed = False

            if "max_year" in filters:
                if meta.get("year", 9999) > filters["max_year"]:
                    passed = False

            # Open access filter
            if "is_open_access" in filters:
                if meta.get("is_open_access") != filters["is_open_access"]:
                    passed = False

            # Citation count filter
            if "min_citations" in filters:
                if meta.get("citation_count", 0) < filters["min_citations"]:
                    passed = False

            # Author filter
            if "author" in filters:
                if meta.get("author") != filters["author"]:
                    passed = False

            if passed:
                filtered.append(result)

        return filtered

    def search_multi_index(
        self,
        query: str,
        index_names: list,
        top_k: int = TOP_K,
    ) -> dict:
        """
        Search the same query across multiple indexes and compare results.
        Useful for benchmarking — see which index finds the best documents.
        """
        print(f"\n🔍 Multi-index search: '{query}'")
        all_results = {}

        original_index = self.index
        original_name = self.index_name

        for name in index_names:
            self.index = load_index(name)
            self.index_name = name
            result = self.search(query, top_k=top_k)
            all_results[name] = result
            print(f"   {name:8s} → {result['timings']['faiss_ms']:.2f}ms | "
                  f"Top doc: {result['results'][0]['doc_id'] if result['results'] else 'None'}")

        # Restore original index
        self.index = original_index
        self.index_name = original_name

        return all_results


def pretty_print_results(search_output: dict):
    """
    Print search results in a clean, readable format.
    Great for demos and showcasing the project.
    """
    print("\n" + "="*60)
    print(f"🔍 Query: {search_output['query']}")
    print(f"   Index: {search_output['index_used']}")
    print(f"   Found: {search_output['num_results']} results")

    t = search_output["timings"]
    print(f"   Time:  embed={t['embed_ms']}ms | "
          f"faiss={t['faiss_ms']}ms | "
          f"total={t['total_ms']}ms")

    if search_output["filters_applied"]:
        print(f"   Filters: {search_output['filters_applied']}")

    print("-"*60)

    for r in search_output["results"]:
        print(f"\n  #{r['rank']} | Score: {r['similarity_score']:.4f} | "
              f"Doc {r['doc_id']}")
        print(f"      Domain: {r['metadata']['domain']} | "
              f"Year: {r['metadata']['year']} | "
              f"Citations: {r['metadata']['citation_count']}")
        # Show first 120 characters of the document text
        print(f"      Text: {r['text'][:120]}...")

    print("="*60)


# ── TEST THIS FILE DIRECTLY ───────────────────────────────────
if __name__ == "__main__":
    import json
    from pathlib import Path

    # Load a small sample of documents for testing
    print("Loading sample documents...")
    sample_docs = []
    shard_path = "data/corpus/shard_000.jsonl"

    if not Path(shard_path).exists():
        print("❌ No documents found. Run: python data/generator.py first!")
        sys.exit(1)

    with open(shard_path) as f:
        for line in f:
            sample_docs.append(json.loads(line))

    print(f"Loaded {len(sample_docs):,} documents for testing\n")

    # Build a small test index
    print("Building small test index (HNSW on 1k docs)...")
    from indexing.faiss_indexes import build_hnsw
    from utils.embedder import Embedder

    embedder = Embedder()
    test_docs = sample_docs[:1000]
    texts = [d["text"] for d in test_docs]
    embeddings = embedder.embed_batch(texts, show_progress=False)

    # Temporarily save this as hnsw index for testing
    import faiss
    index = faiss.IndexHNSWFlat(384, 32)
    index.hnsw.efSearch = 128
    index.add(embeddings)
    faiss.write_index(index, "indices/hnsw.faiss")

    # ── Test 1: Basic search ──────────────────────────────────
    retriever = Retriever(index_name="hnsw", docs=test_docs)

    print("\n" + "="*60)
    print("TEST 1: Basic Search (no filters)")
    result = retriever.search("How does gradient descent optimize neural networks?")
    pretty_print_results(result)

    # ── Test 2: Search with metadata filter ──────────────────
    print("\nTEST 2: Search with metadata filter")
    result_filtered = retriever.search(
        query="What are the best practices for query optimization?",
        filters={"is_open_access": True, "min_citations": 50},
    )
    pretty_print_results(result_filtered)

    # ── Test 3: Year range filter ─────────────────────────────
    print("\nTEST 3: Recent papers only (2022+)")
    result_recent = retriever.search(
        query="What are advances in transformer architecture?",
        filters={"min_year": 2022},
    )
    pretty_print_results(result_recent)