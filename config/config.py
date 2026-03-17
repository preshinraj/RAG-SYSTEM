# ============================================================
# config/config.py
# This is the CONTROL PANEL for the entire project.
# All important numbers and settings live here.
# Change a number here → it changes everywhere in the project.
# ============================================================

# ── EMBEDDING SETTINGS ───────────────────────────────────────
# An "embedding" turns a sentence into a list of 384 numbers.
# AI models compare these numbers to find similar documents.

# ── LLM SETTINGS ─────────────────────────────────────────────
# Set USE_REAL_LLM = True and add your OpenAI key to use GPT-4o-mini
# Leave as False to run in mock mode (no API key needed)
USE_REAL_LLM = False
OPENAI_API_KEY = ""
LLM_MODEL = "gpt-4o-mini"
MAX_TOKENS_PER_RESPONSE = 512
EMBEDDING_DIM = 384          # How many numbers represent each document
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# ↑ A free, fast AI model that converts text → numbers

# ── CHUNKING SETTINGS ────────────────────────────────────────
# We can't feed a 10-page document to AI all at once.
# We cut it into "chunks" (small pieces) first.
CHUNK_SIZE = 256             # Max tokens (≈words) per chunk
CHUNK_OVERLAP = 32           # How many tokens overlap between chunks
#                              (overlap keeps context at boundaries)

# ── FAISS INDEX SETTINGS ─────────────────────────────────────
# FAISS is the search engine. It has 4 "index types":
# FlatL2  → Exact search, slow but 100% accurate (baseline)
# IVF     → Clusters documents, searches only nearby clusters
# HNSW    → Graph-based, fastest query speed
# PQ      → Compresses vectors, lowest memory usage

FAISS_INDEX_DIR = "indices"  # Folder where built indexes are saved

# IVF settings
IVF_NLIST = 256              # Number of clusters to divide documents into
IVF_NPROBE = 32              # How many clusters to search per query
#                              (more = better accuracy, slower speed)

# HNSW settings
HNSW_M = 32                  # Connections per node in the graph
#                              (more = better recall, more memory)
HNSW_EF_CONSTRUCTION = 200   # How carefully the graph is built
HNSW_EF_SEARCH = 128         # How carefully the graph is searched
#                              (tuning this gave us 21% better recall)

# PQ (Product Quantization) settings
PQ_M = 16                    # Splits each vector into 16 sub-parts
PQ_NBITS = 8                 # Each sub-part uses 8 bits (256 options)
#                              Together: compresses 384 floats → 16 bytes!

# ── RETRIEVAL SETTINGS ───────────────────────────────────────
TOP_K = 10                   # Return top 10 most relevant documents
RECALL_K_VALUES = [1, 5, 10] # We measure: did the answer appear in top 1? 5? 10?

# ── DATA SETTINGS ────────────────────────────────────────────
SYNTHETIC_DOC_COUNT = 80_000 # Generate 80,000 fake documents
SYNTHETIC_SEED = 42          # "Seed" makes random generation reproducible
#                              Seed 42 always produces the same documents
DATA_DIR = "data/corpus"     # Where generated documents are saved

# ── BENCHMARK SETTINGS ───────────────────────────────────────
BENCHMARK_QUERY_COUNT = 500  # Run 500 test queries to measure performance
BENCHMARK_RESULTS_DIR = "benchmarks/results"