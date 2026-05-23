import os
import argparse
from datasets import load_dataset, concatenate_datasets, load_from_disk

def download_range(start_idx, end_idx, output_dir):
    PARQUET_TEMPLATE = "hf://datasets/wiki_dpr/data/psgs_w100/nq/train-{i:05d}-of-00157.parquet"
    
    # We need to iterate through shards until we find our start/end range
    chunks = []
    global_pos = 0
    
    print(f"Searching for passages from {start_idx} to {end_idx}...")
    
    for i in range(157):
        # We don't know the exact size of each shard without loading metadata, 
        # but we can estimate to skip early shards if start_idx is high.
        # However, to be perfectly safe, we track global_pos.
        
        shard_size_est = 133856  # Approximate rows per shard
        if global_pos + shard_size_est < start_idx:
            global_pos += shard_size_est # This is an estimate, might be risky
            # Better to just load and check len() to be 100% accurate
            # But loading 157 shards is slow. 
            # Let's just load them; it's the safest way to handle row boundaries.
        
        print(f"Checking shard {i:05d} (Current position: {global_pos})...")
        shard = load_dataset("parquet", data_files=PARQUET_TEMPLATE.format(i=i), split="train")
        shard_len = len(shard)
        
        shard_end = global_pos + shard_len
        
        # Check if this shard overlaps with our target range [start_idx, end_idx)
        if shard_end > start_idx and global_pos < end_idx:
            # Calculate the intersection
            local_start = max(0, start_idx - global_pos)
            local_end = min(shard_len, end_idx - global_pos)
            
            print(f"  -> Selecting rows {local_start} to {local_end} from this shard")
            chunks.append(shard.select(range(local_start, local_end)))
            
        global_pos = shard_end
        
        if global_pos >= end_idx:
            break

    if not chunks:
        print("No passages found in that range.")
        return

    new_data = concatenate_datasets(chunks)
    print(f"Successfully retrieved {len(new_data)} new passages.")
    
    if os.path.exists(output_dir):
        print(f"Existing dataset found at {output_dir}. Merging...")
        old_data = load_from_disk(output_dir)
        final_data = concatenate_datasets([old_data, new_data])
    else:
        print(f"Creating new dataset at {output_dir}...")
        final_data = new_data
        
    print(f"Saving total {len(final_data)} passages to {output_dir}...")
    final_data.save_to_disk(output_dir)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Iteratively download Wikipedia passages.")
    parser.add_argument("--start", type=int, default=0, help="Start index (inclusive)")
    parser.add_argument("--end", type=int, default=5000000, help="End index (exclusive)")
    parser.add_argument("--output", type=str, default="data/wiki_passages_extended", help="Output directory")
    
    args = parser.parse_args()
    download_range(args.start, args.end, args.output)
