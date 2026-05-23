import os
import glob
import pickle
import numpy as np
import faiss

def merge_shards(output_index="data/wiki_faiss.index", output_meta="data/passages_meta.pkl",
                 index_pattern="data/wiki_faiss_*_to_*.index"):
    print("Looking for shards in data/ folder...")
    index_files = sorted(glob.glob(index_pattern))
    # Derive meta pattern from index pattern automatically
    meta_pattern = index_pattern.replace("wiki_faiss", "passages_meta").replace(".index", ".pkl")
    meta_files = sorted(glob.glob(meta_pattern))
    
    if not index_files or not meta_files:
        print("No sharded index/pkl files found in data/ folder. Did you download them from Kaggle?")
        return
        
    print(f"Found {len(index_files)} index shards to merge:")
    for f in index_files:
        print(f" - {f}")
    
    # ── 1. MERGE METADATA (.pkl) ──────────────────────────────────────────────────
    print("\nMerging metadata...")
    all_texts = []
    all_ids = []
    model_name = ""
    
    for mf in meta_files:
        print(f"  Loading {mf}...")
        with open(mf, "rb") as f:
            data = pickle.load(f)
            all_texts.extend(data["texts"])
            all_ids.extend(data["ids"])
            model_name = data.get("model", "sentence-transformers/all-mpnet-base-v2")
            
    print(f"Total merged metadata passages: {len(all_texts)}")
    
    print(f"Saving merged metadata to {output_meta}...")
    with open(output_meta, "wb") as f:
        pickle.dump({
            "texts": all_texts,
            "ids": all_ids,
            "model": model_name,
            "n": len(all_texts)
        }, f)
        
    # ── 2. MERGE FAISS INDEX (.index) ─────────────────────────────────────────────
    print("\nMerging FAISS indexes...")
    merged_index = None
    
    for idx_f in index_files:
        print(f"  Loading {idx_f}...")
        shard = faiss.read_index(idx_f)
        
        if merged_index is None:
            # Initialize the master index with the correct dimensions
            merged_index = faiss.IndexFlatIP(shard.d)
            
        print(f"    Extracting {shard.ntotal} vectors...")
        
        # FAISS reconstruct_n extracts the raw mathematical vectors back out of the shard
        # so we can pour them into the single master index
        try:
            vectors = shard.reconstruct_n(0, shard.ntotal)
            merged_index.add(vectors)
        except Exception:
            # Fallback for some FAISS versions if reconstruct_n isn't implemented
            for i in range(0, shard.ntotal, 100000):
                batch_size = min(100000, shard.ntotal - i)
                batch = np.array([shard.reconstruct(j) for j in range(i, i + batch_size)])
                merged_index.add(batch)
                
    print(f"Total merged vectors in final index: {merged_index.ntotal}")
    
    print(f"Saving merged index to {output_index}...")
    faiss.write_index(merged_index, output_index)
    
    print("\n=========================================")
    print("SUCCESS! Your shards are now merged.")
    print("You can now safely delete the separate shard files and run your experiments!")
    print("=========================================")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Merge FAISS index shards")
    parser.add_argument("--output-index", type=str, default="data/wiki_faiss.index")
    parser.add_argument("--output-meta", type=str, default="data/passages_meta.pkl")
    parser.add_argument("--pattern", type=str, default="data/wiki_faiss_*_to_*.index",
                        help="Glob pattern to find index shards")
    args = parser.parse_args()
    merge_shards(
        output_index=args.output_index,
        output_meta=args.output_meta,
        index_pattern=args.pattern
    )
