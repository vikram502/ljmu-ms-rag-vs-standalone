import faiss
import pickle
import numpy as np
from pathlib import Path

# 1. Configuration
INPUT_INDEX = "data/wiki_faiss.index"
OUTPUT_INDEX = "data/wiki_faiss_ivf.index"
DIMS = 768  # For all-mpnet-base-v2
N_CENTROIDS = 2048  # Optimized for 5M-6.5M scale

print(f"Loading existing Flat index from {INPUT_INDEX}...")
index_flat = faiss.read_index(INPUT_INDEX)
n_total = index_flat.ntotal
DIMS = index_flat.d  # Auto-detect dimensions (768 for Local/Gemini, 1536 for OpenAI)
print(f"Index loaded. Total passages: {n_total} | Dimensions: {DIMS}")

# 2. Reconstruct vectors to train the new index
print("Reconstructing vectors (this may take a few minutes)...")
# We reconstruct all vectors from the Flat index to train the IVF structure
vectors = index_flat.reconstruct_n(0, n_total)

# 3. Create and Train IVF Index
print(f"Training IVF index with {N_CENTROIDS} centroids...")
quantizer = faiss.IndexFlatIP(DIMS)
index_ivf = faiss.IndexIVFFlat(quantizer, DIMS, N_CENTROIDS, faiss.METRIC_INNER_PRODUCT)

# Training on the 5M vectors
index_ivf.train(vectors)
print("Training complete.")

# 4. Add vectors to the new index
print("Adding vectors to IVF index...")
index_ivf.add(vectors)
print(f"Conversion complete. New index has {index_ivf.ntotal} passages.")

# 5. Save
print(f"Saving IVF index to {OUTPUT_INDEX}...")
faiss.write_index(index_ivf, OUTPUT_INDEX)
print("\nSuccess! Now do the following:")
print(f"1. Rename {INPUT_INDEX} to wiki_faiss_OLD.index")
print(f"2. Rename {OUTPUT_INDEX} to wiki_faiss.index")
print("3. Restart your experiment. It will be 100x faster!")
