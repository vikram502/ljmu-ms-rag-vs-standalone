import json
import os
from pathlib import Path

def prime_ablation_caches():
    # 1. Load the main System B cache from your 23-hour run
    main_cache_path = "cache/system_b_hotpotqa_full_llama31_8b_5M_FINAL_cache.json"
    if not os.path.exists(main_cache_path):
        print(f"Main cache not found at {main_cache_path}")
        return

    with open(main_cache_path, "r") as f:
        main_cache = json.load(f)
    
    print(f"Loaded {len(main_cache)} answers from main cache.")

    # 2. Define the ablation configs
    # Note: Only (3, 1) can be fully primed because it matches the main run parameters
    # For others, we can't prime them because k or depth changed.
    configs = [(3, 1)] 
    
    for k, depth in configs:
        abl_cache_path = f"cache/ablation_k{k}_d{depth}_llama31_8b_cache.json"
        
        # Load existing ablation cache if it exists
        existing_abl = {}
        if os.path.exists(abl_cache_path):
            with open(abl_cache_path, "r") as f:
                existing_abl = json.load(f)
        
        # Merge data
        initial_count = len(existing_abl)
        existing_abl.update(main_cache)
        final_count = len(existing_abl)
        
        with open(abl_cache_path, "w") as f:
            json.dump(existing_abl, f, indent=2)
        
        print(f"Primed {abl_cache_path}: {initial_count} -> {final_count} entries.")

if __name__ == "__main__":
    prime_ablation_caches()
