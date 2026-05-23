import os
import argparse
import pickle
from datasets import load_from_disk

def fix_pkl(start_idx, end_idx, input_dataset="data/wiki_passages"):
    print(f"Loading dataset from {input_dataset}...")
    wiki = load_from_disk(input_dataset)
    
    print(f"Slicing dataset from {start_idx} to {end_idx}...")
    wiki = wiki.select(range(start_idx, end_idx))
    
    print("Extracting texts and ids into memory...")
    # This list comprehension forces the PyArrow memory map to materialize into standard Python strings
    passages = [str(x) for x in wiki["text"]]
    passage_ids = [str(x) for x in wiki["id"]]
    
    meta_path = f"data/passages_meta_{start_idx}_to_{end_idx}.pkl"
    print(f"Saving fully materialized texts to {meta_path}...")
    
    with open(meta_path, "wb") as f:
        pickle.dump({
            "texts": passages,
            "ids": passage_ids,
            "model": "sentence-transformers/all-mpnet-base-v2",
            "n": len(passages)
        }, f)
        
    print(f"Done! File size of new PKL: {os.path.getsize(meta_path) / (1024*1024):.2f} MB")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fix corrupted Kaggle PKL files by extracting text locally.")
    parser.add_argument("--start-idx", type=int, required=True, help="Start index of the shard")
    parser.add_argument("--end-idx", type=int, required=True, help="End index of the shard")
    args = parser.parse_args()
    
    fix_pkl(args.start_idx, args.end_idx)
