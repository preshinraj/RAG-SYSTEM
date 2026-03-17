# ============================================================
# utils/embedder.py
# This file converts TEXT → NUMBERS (called "embeddings").
#
# Why do we need this?
# Computers can't compare sentences directly.
# But they CAN compare lists of numbers very fast.
#
# Example:
#   "neural networks"  → [0.12, -0.45, 0.89, ... ] (384 numbers)
#   "deep learning"    → [0.11, -0.43, 0.91, ... ] (384 numbers)
#   "pizza recipes"    → [-0.72, 0.33, -0.12, ...] (384 numbers)
#
# The first two are CLOSE in number-space → similar meaning ✓
# The third is FAR away → unrelated meaning ✓
#
# This is how AI "understands" similarity between sentences.
# ============================================================

import numpy as np                          # For working with arrays of numbers
from sentence_transformers import SentenceTransformer  # The AI embedding model
from typing import List                     # For type hints (good practice)
import time                                 # For measuring how long things take
import os
import sys

# Add parent folder to path so we can import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import EMBEDDING_MODEL, EMBEDDING_DIM


class Embedder:
    """
    Wraps the SentenceTransformer model to convert text into vectors.
    
    A "vector" is just a list of numbers (384 numbers in our case).
    FAISS will later use these vectors to find similar documents.
    
    Usage:
        embedder = Embedder()
        vector = embedder.embed_one("What is machine learning?")
        # vector is now a list of 384 numbers
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        """
        Load the embedding model.
        First time: downloads ~90MB model from the internet.
        After that: loads from local cache instantly.
        """
        print(f"Loading embedding model: {model_name}")
        print("(First run downloads ~90MB — this is normal)\n")

        # SentenceTransformer is a pre-trained AI model
        # "all-MiniLM-L6-v2" means:
        #   - MiniLM = a small, fast version of BERT
        #   - L6     = 6 layers deep
        #   - v2     = version 2
        # It's the best balance of speed vs quality for our use case
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = EMBEDDING_DIM
        print(f"✅ Model loaded. Each text → {self.embedding_dim} numbers.\n")

    def embed_one(self, text: str) -> np.ndarray:
        """
        Convert a single piece of text into a vector.
        
        Parameters:
            text : any string (a sentence, paragraph, or query)
        
        Returns:
            numpy array of shape (384,) — 384 floating point numbers
        """
        # encode() runs the AI model on the text
        # The model was pre-trained on billions of sentences
        # so it already "knows" what words mean
        vector = self.model.encode(text, convert_to_numpy=True)
        return vector.astype(np.float32)  # float32 = 32-bit numbers (FAISS requires this)

    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 256,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Convert a LIST of texts into vectors efficiently.
        
        Processing texts one at a time is slow.
        Batching processes many at once using the GPU/CPU in parallel.
        
        Parameters:
            texts         : list of strings to embed
            batch_size    : how many texts to process at once
                            256 is a good default for most machines
            show_progress : print a progress bar
        
        Returns:
            numpy array of shape (len(texts), 384)
            — one row of 384 numbers per text
        """
        print(f"Embedding {len(texts):,} texts (batch size: {batch_size})...")
        start_time = time.time()

        # The model handles batching internally
        # show_progress_bar prints a live progress bar in the terminal
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

        elapsed = time.time() - start_time
        speed = len(texts) / elapsed

        print(f"\n✅ Embedded {len(texts):,} texts in {elapsed:.1f}s ({speed:.0f} texts/sec)")
        print(f"   Output shape: {embeddings.shape}")
        # Shape example: (80000, 384)
        # Meaning: 80,000 documents, each with 384 numbers

        return embeddings.astype(np.float32)

    def embed_documents(self, docs: list) -> np.ndarray:
        """
        Convenience method: extract text from document dicts and embed them.
        
        Takes the list of document dicts from generator.py
        and returns their embeddings as a matrix.
        """
        # Extract just the text field from each document dict
        texts = [doc["text"] for doc in docs]
        return self.embed_batch(texts)


# ── TEST THIS FILE DIRECTLY ───────────────────────────────────
# Run: python utils/embedder.py

if __name__ == "__main__":
    embedder = Embedder()

    # Test 1: embed a single sentence
    print("=== Test 1: Single embedding ===")
    vec = embedder.embed_one("What is machine learning?")
    print(f"Text: 'What is machine learning?'")
    print(f"Vector shape: {vec.shape}")        # Should print: (384,)
    print(f"First 5 numbers: {vec[:5]}")       # Peek at the first 5 values
    print(f"Vector magnitude: {np.linalg.norm(vec):.4f}\n")  # Length of the vector

    # Test 2: embed multiple sentences
    print("=== Test 2: Batch embedding ===")
    sentences = [
        "Gradient descent optimizes neural network weights.",
        "FAISS enables fast similarity search at scale.",
        "Pizza is a popular Italian dish.",
        "Query optimization improves database performance.",
    ]
    vecs = embedder.embed_batch(sentences, show_progress=False)
    print(f"\nEmbedded {len(sentences)} sentences.")
    print(f"Matrix shape: {vecs.shape}")       # Should print: (4, 384)

    # Test 3: measure similarity between sentences
    # Cosine similarity: 1.0 = identical, 0.0 = unrelated, -1.0 = opposite
    print("\n=== Test 3: Similarity check ===")
    from numpy.linalg import norm

    def cosine_similarity(a, b):
        return np.dot(a, b) / (norm(a) * norm(b))

    sim_ml = cosine_similarity(vecs[0], vecs[1])   # ML vs FAISS (related)
    sim_pizza = cosine_similarity(vecs[0], vecs[2]) # ML vs Pizza (unrelated)

    print(f"ML sentence vs FAISS sentence similarity:  {sim_ml:.4f}  (should be HIGH)")
    print(f"ML sentence vs Pizza sentence similarity:  {sim_pizza:.4f}  (should be LOW)")
    print("\n✅ Embedder working correctly!")