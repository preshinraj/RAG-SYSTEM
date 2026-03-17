# ============================================================
# data/generator.py
# This file CREATES our 80,000 fake documents.
# Real RAG projects use real documents (PDFs, websites, etc.)
# We use fake ones so the project runs on any computer
# without needing to download a huge dataset.
# ============================================================

import random      # Built-in Python library for generating random things
import json        # Built-in library for saving data in JSON format
import os          # Built-in library for creating folders and file paths
import uuid        # Built-in library for generating unique IDs
from pathlib import Path   # Modern way to handle file paths in Python

# ── TOPIC LIBRARY ────────────────────────────────────────────
# We have 5 topic domains. Each domain has subtopics.
# Documents will be randomly generated from these topics.
# This makes our fake documents feel realistic and varied.

DOMAINS = {
    "machine_learning": [
        "gradient descent", "neural networks", "transformers",
        "attention mechanisms", "model distillation", "few-shot learning",
        "hyperparameter tuning", "overfitting", "regularization",
    ],
    "information_retrieval": [
        "BM25 ranking", "dense retrieval", "vector search",
        "semantic search", "inverted index", "query expansion",
        "approximate nearest neighbor", "FAISS indexing", "reranking",
    ],
    "databases": [
        "query optimization", "B-tree indexing", "distributed transactions",
        "sharding strategies", "columnar storage", "vector databases",
        "replication", "ACID properties", "NoSQL vs SQL",
    ],
    "cloud_computing": [
        "container orchestration", "serverless architecture", "microservices",
        "load balancing", "auto-scaling", "infrastructure as code",
        "CI/CD pipelines", "Kubernetes", "Docker",
    ],
    "data_engineering": [
        "ETL pipelines", "data lineage", "stream processing",
        "batch processing", "data lake architecture", "Apache Spark",
        "data quality", "schema evolution", "data catalog",
    ],
}

# ── SENTENCE TEMPLATES ───────────────────────────────────────
# These are fill-in-the-blank sentence patterns.
# We randomly pick a template and fill in {topic} and {domain}.
# This creates varied, realistic-looking sentences.

TEMPLATES = [
    "This document explores {topic} in the context of {domain} systems.",
    "A comprehensive analysis of {topic} reveals key insights for practitioners.",
    "Recent advances in {topic} have significantly improved {domain} performance.",
    "The {topic} approach outperforms baseline methods by a significant margin.",
    "Practitioners working with {topic} must consider scalability and latency tradeoffs.",
    "This paper presents a novel framework for {topic} using {domain} techniques.",
    "Empirical evaluation of {topic} demonstrates strong results on benchmarks.",
    "The core challenge in {topic} is balancing accuracy and computational cost.",
    "We propose an efficient algorithm for {topic} that reduces memory overhead.",
    "Understanding {topic} requires familiarity with foundational {domain} principles.",
]

# Fake author names and journal names to make metadata realistic
AUTHORS = [f"Author_{i}" for i in range(1, 201)]   # Author_1 through Author_200
JOURNALS = [
    "Journal of Machine Learning Research",
    "NeurIPS Proceedings",
    "ICML Conference",
    "ACM SIGIR",
    "VLDB Journal",
    "ACL Anthology",
    "CVPR Proceedings",
    "ICLR Conference",
    "KDD Proceedings",
]


def generate_single_document(doc_id: int, rng: random.Random) -> dict:
    """
    Generate ONE document with text + metadata.
    
    Parameters:
        doc_id : a unique number for this document
        rng    : a random number generator (we pass it in so
                 results are reproducible with the same seed)
    
    Returns:
        A dictionary with 'doc_id', 'text', and 'metadata'
    """

    # 1. Pick a random domain (e.g. "machine_learning")
    domain = rng.choice(list(DOMAINS.keys()))

    # 2. Pick 2-3 random topics from that domain
    topics = rng.sample(DOMAINS[domain], k=min(3, len(DOMAINS[domain])))

    # 3. Build the document text: 4 to 7 sentences
    n_sentences = rng.randint(4, 7)
    sentences = []
    for _ in range(n_sentences):
        template = rng.choice(TEMPLATES)
        sentence = template.format(
            topic=rng.choice(topics),
            domain=domain.replace("_", " ")   # "machine_learning" → "machine learning"
        )
        sentences.append(sentence)

    # Join sentences into one block of text
    text = " ".join(sentences)

    # 4. Build metadata — extra info about the document
    #    This is used later by the metadata filtering pipeline
    return {
        "doc_id": doc_id,                          # Unique number
        "text": text,                               # The actual content
        "metadata": {
            "domain": domain,                       # Which topic area
            "topics": topics,                       # Specific subtopics
            "author": rng.choice(AUTHORS),          # Random author
            "journal": rng.choice(JOURNALS),        # Random journal
            "year": rng.randint(2018, 2024),        # Random publish year
            "citation_count": rng.randint(0, 500),  # Random citation count
            "is_open_access": rng.random() > 0.4,   # 60% chance open access
        }
    }


def generate_corpus(
    n_docs: int = 80_000,
    output_dir: str = "data/corpus",
    seed: int = 42,
    batch_size: int = 10_000,
):
    """
    Generate the full corpus of documents and save them to disk.
    
    We save in JSONL format (one JSON object per line).
    We split into "shards" (multiple files) because:
    - 80,000 docs in one file = slow to load
    - 8 files of 10,000 each = fast, parallelizable
    
    Parameters:
        n_docs     : total documents to generate (default 80,000)
        output_dir : folder to save files in
        seed       : random seed for reproducibility
        batch_size : how many docs per shard file
    """

    # Create the output folder if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Create a random generator with our fixed seed
    # Same seed = same documents every time = reproducible experiments
    rng = random.Random(seed)

    print(f"Generating {n_docs:,} documents...")
    print(f"Saving to: {output_dir}/")
    print(f"Shard size: {batch_size:,} docs per file\n")

    total_written = 0
    shard_number = 0

    # Process documents in batches (one batch = one shard file)
    for batch_start in range(0, n_docs, batch_size):
        batch_end = min(batch_start + batch_size, n_docs)

        # Name each shard file: shard_000.jsonl, shard_001.jsonl, etc.
        shard_path = os.path.join(output_dir, f"shard_{shard_number:03d}.jsonl")

        # Write documents to the shard file
        with open(shard_path, "w") as f:
            for doc_id in range(batch_start, batch_end):
                doc = generate_single_document(doc_id, rng)

                # json.dumps converts dict → JSON string
                # + "\n" puts each document on its own line (JSONL format)
                f.write(json.dumps(doc) + "\n")
                total_written += 1

        print(f"  ✓ Shard {shard_number:03d}: docs {batch_start:,} to {batch_end:,}")
        shard_number += 1

    print(f"\n✅ Done! Generated {total_written:,} documents in {shard_number} files.")
    return output_dir


def load_corpus(data_dir: str = "data/corpus") -> list:
    """
    Load all documents from disk back into memory.
    Used by the indexing and benchmark scripts.
    """
    docs = []
    shard_files = sorted(Path(data_dir).glob("shard_*.jsonl"))

    if not shard_files:
        raise FileNotFoundError(
            f"No documents found in '{data_dir}'.\n"
            f"Run generate_corpus() first!"
        )

    print(f"Loading corpus from {len(shard_files)} shard files...")
    for shard_file in shard_files:
        with open(shard_file) as f:
            for line in f:
                docs.append(json.loads(line))  # JSON string → dict

    print(f"✅ Loaded {len(docs):,} documents.")
    return docs


def generate_test_queries(n_queries: int = 500, seed: int = 99) -> list:
    """
    Generate test questions for benchmarking.
    
    These are used to measure how well our search engine works.
    Each query has a 'relevant_domain' so we can check if
    retrieved documents are actually about the right topic.
    """
    rng = random.Random(seed)
    queries = []

    question_templates = [
        "What are the best practices for {topic}?",
        "Explain how {topic} works in detail.",
        "What are the key challenges in {topic}?",
        "How does {topic} improve system performance?",
        "Describe recent advances in {topic}.",
        "Compare different approaches to {topic}.",
        "What metrics are used to evaluate {topic}?",
    ]

    for i in range(n_queries):
        domain = rng.choice(list(DOMAINS.keys()))
        topic = rng.choice(DOMAINS[domain])
        template = rng.choice(question_templates)

        queries.append({
            "query_id": i,
            "query": template.format(topic=topic),
            "relevant_domain": domain,    # Ground truth — used in benchmarks
            "relevant_topic": topic,
        })

    return queries


# ── RUN THIS FILE DIRECTLY TO GENERATE DOCUMENTS ─────────────
# When you run: python data/generator.py
# It will generate all 80,000 documents immediately.

if __name__ == "__main__":
    generate_corpus(n_docs=80_000)
    
    # Preview the first 2 generated documents
    print("\n--- Preview of first 2 documents ---")
    docs = load_corpus()
    for doc in docs[:2]:
        print(f"\nDoc ID: {doc['doc_id']}")
        print(f"Text: {doc['text'][:200]}...")
        print(f"Metadata: {doc['metadata']}")