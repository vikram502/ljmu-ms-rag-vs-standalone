import json
import pandas as pd
import numpy as np
from scipy import stats
from datasets import load_dataset
from pathlib import Path

def calculate_correlations():
    print("Calculating Retrieval-Generation Correlations...")
    
    # 1. Load Data
    csv_path = "results/llama-3.1-8b_results/main_results_full_llama31_8b_5M_FINAL.csv"
    cache_path = "cache/system_b_hotpotqa_full_llama31_8b_5M_FINAL_cache.json"
    
    if not Path(csv_path).exists() or not Path(cache_path).exists():
        print("❌ Required results files not found.")
        return

    df = pd.read_csv(csv_path)
    # Filter for HotpotQA and System B
    df_hp = df[df['benchmark'] == 'hotpotqa'].copy()
    
    with open(cache_path, 'r') as f:
        cache = json.load(f)
    
    # Clean cache keys
    clean_cache = {k.split("::")[-1] if "::" in k else k: v for k, v in cache.items()}
    
    # Load HotpotQA for gold facts
    print("  Loading HotpotQA dataset...")
    hotpot = load_dataset('hotpot_qa', 'fullwiki', split='validation')
    
    paired_data = []
    
    # 2. Match and Calculate Recall per Question
    print("  Matching questions and computing per-query recall...")
    for item in hotpot:
        question = item["question"]
        if question not in clean_cache:
            continue
            
        # Get generation results from CSV
        gen_row = df_hp[df_hp['question'] == question]
        if gen_row.empty:
            continue
            
        em = gen_row['em_b'].values[0]
        f1 = gen_row['f1_b'].values[0]
        rouge = gen_row['rougeL_b'].values[0]
        
        # Calculate Recall@3
        gold_titles = set(item.get("supporting_facts", {}).get("title", []))
        cached_result = clean_cache[question]
        retrieved_passages = cached_result.get("retrieved_passages", [])
        
        combined_text = " ".join([p.get("text", "").lower() for p in retrieved_passages[:3]])
        hits = sum(1 for title in gold_titles if title.lower() in combined_text)
        recall = hits / len(gold_titles) if gold_titles else 0
        
        paired_data.append({
            'recall': recall,
            'em': em,
            'f1': f1,
            'rougeL': rouge
        })
        
        if len(paired_data) >= 1000: break

    analysis_df = pd.DataFrame(paired_data)
    
    # 3. Calculate Correlations
    # Point-Biserial is best for Recall vs EM (binary)
    # Spearman is best for non-normal distributions (Recall vs F1)
    
    results = {}
    for metric in ['em', 'f1', 'rougeL']:
        pearson_r, pearson_p = stats.pearsonr(analysis_df['recall'], analysis_df[metric])
        spearman_r, spearman_p = stats.spearmanr(analysis_df['recall'], analysis_df[metric])
        
        results[metric] = {
            'pearson_r': round(pearson_r, 4),
            'pearson_p': round(pearson_p, 4),
            'spearman_r': round(spearman_r, 4),
            'spearman_p': round(spearman_p, 4)
        }

    print("\n=== CORRELATION RESULTS (Retrieval Recall vs Generation) ===")
    print(f"{'Metric':<10} {'Pearson R':<12} {'Pearson P':<12} {'Spearman R':<12}")
    print("-" * 50)
    for metric, res in results.items():
        print(f"{metric.upper():<10} {res['pearson_r']:<12} {res['pearson_p']:<12} {res['spearman_r']:<12}")
        
    # Save results
    with open("results/correlations.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n✓ Results saved to results/correlations.json")
    
    return results

if __name__ == "__main__":
    calculate_correlations()
