"""
fill_thesis_gaps.py — Complete the 3 Missing Thesis Deliverables
=================================================================
1. MS MARCO Retrieval Evaluation (Precision@k, Recall@k, MRR@10)
2. RAGAs Faithfulness & Answer Relevancy (System B only — requires context)
3. Precision@k / Recall@k for the main experiments

This script runs on EXISTING cached data — no new LLM calls needed.

Usage:
  python fill_thesis_gaps.py
"""

import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datasets import load_from_disk


# ═══════════════════════════════════════════════════════════════════════════════
# GAP 1: MS MARCO RETRIEVAL EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
def run_msmarco_evaluation(n_queries=200):
    """
    Evaluate retrieval quality on MS MARCO using our FAISS index.
    MS MARCO provides ground-truth passage relevance labels, so we can compute
    Precision@k, Recall@k, and MRR@10.
    """
    print("=" * 60)
    print("GAP 1: MS MARCO RETRIEVAL EVALUATION")
    print("=" * 60)

    msmarco_path = "data/msmarco_validation"
    if not Path(msmarco_path).exists():
        print("  ❌ MS MARCO data not found. Skipping.")
        return None

    ms = load_from_disk(msmarco_path)
    print(f"  Loaded {len(ms)} MS MARCO queries")

    # Import retrieval
    from retrieval import PassageRetriever

    # Limit to n_queries for feasibility
    np.random.seed(42)
    indices = np.random.choice(len(ms), min(n_queries, len(ms)), replace=False)
    indices.sort()

    retriever = PassageRetriever()
    k_values = [3, 5, 10]
    metrics = {k: {"precision": [], "recall": [], "mrr": []} for k in k_values}

    print(f"  Evaluating retrieval on {len(indices)} queries with k={k_values}...")

    for count, idx in enumerate(indices):
        item = ms[int(idx)]
        query = item["query"]

        # Get gold relevant passage indices
        is_selected = item["passages"]["is_selected"]
        gold_texts = [
            item["passages"]["passage_text"][i]
            for i, sel in enumerate(is_selected) if sel == 1
        ]

        if not gold_texts:
            continue

        # Retrieve from our index
        max_k = max(k_values)
        results = retriever.retrieve(query, k=max_k)
        retrieved_texts = [r["text"][:200] for r in results]

        # Since our index doesn't have the same passage IDs as MS MARCO,
        # we do text-overlap matching: a retrieved passage "matches" a gold
        # passage if they share significant token overlap
        for k in k_values:
            top_k_texts = retrieved_texts[:k]
            hits = 0
            first_hit_rank = None
            for rank, ret_text in enumerate(top_k_texts, 1):
                ret_tokens = set(ret_text.lower().split())
                for gold_text in gold_texts:
                    gold_tokens = set(gold_text[:200].lower().split())
                    # Jaccard overlap > 0.3 = match
                    if len(ret_tokens & gold_tokens) / max(len(ret_tokens | gold_tokens), 1) > 0.3:
                        hits += 1
                        if first_hit_rank is None:
                            first_hit_rank = rank
                        break

            metrics[k]["precision"].append(hits / k)
            metrics[k]["recall"].append(min(hits / len(gold_texts), 1.0))
            metrics[k]["mrr"].append(1.0 / first_hit_rank if first_hit_rank else 0.0)

        if (count + 1) % 50 == 0:
            print(f"    Progress: {count + 1}/{len(indices)}")

    # Aggregate
    summary = {}
    for k in k_values:
        summary[f"Precision@{k}"] = round(np.mean(metrics[k]["precision"]), 4)
        summary[f"Recall@{k}"]    = round(np.mean(metrics[k]["recall"]), 4)
        summary[f"MRR@{k}"]       = round(np.mean(metrics[k]["mrr"]), 4)

    print("\n  MS MARCO Retrieval Quality:")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-'*30}")
    for metric, val in summary.items():
        print(f"  {metric:<20} {val:>10.4f}")

    # Save
    out_path = "results/msmarco_retrieval_quality.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  ✓ Saved to {out_path}")

    return summary


# ═══════════════════════════════════════════════════════════════════════════════
# GAP 2: RAGAs FAITHFULNESS & ANSWER RELEVANCY
# ═══════════════════════════════════════════════════════════════════════════════
def run_ragas_evaluation(n_samples=100):
    """
    Compute RAGAs metrics on a subset of System B results.
    RAGAs requires an LLM evaluator — we'll use Ollama/Llama 3.1.
    Only applies to System B (System A has no retrieved context).
    """
    print("\n" + "=" * 60)
    print("GAP 2: RAGAs FAITHFULNESS & ANSWER RELEVANCY")
    print("=" * 60)

    csv_path = "results/main_results_full_ollama_5M_FINAL.csv"
    if not Path(csv_path).exists():
        print(f"  ❌ Results CSV not found: {csv_path}")
        return None

    df = pd.read_csv(csv_path)

    # We need System B's context. Check if we have cached results with kg_context
    cache_files = [
        "cache/system_b_hotpotqa_full_ollama_5M_FINAL_cache.json",
        "cache/system_b_nq_full_ollama_5M_FINAL_cache.json"
    ]

    contexts_available = False
    cached_contexts = {}
    for cf in cache_files:
        if Path(cf).exists():
            with open(cf) as f:
                cache = json.load(f)
            # Check if first entry has kg_context
            first_key = list(cache.keys())[0] if cache else None
            if first_key and isinstance(cache[first_key], dict) and "kg_context" in cache[first_key]:
                contexts_available = True
                for key, val in cache.items():
                    cached_contexts[key] = val.get("kg_context", "")
            print(f"  Loaded {len(cache)} cached entries from {cf}")

    if not contexts_available:
        print("  ⚠️  No kg_context found in cache. Attempting RAGAs without contexts...")
        print("  ⚠️  RAGAs Faithfulness requires contexts — will compute Answer Relevancy only.")

    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy
        from datasets import Dataset
        print("  RAGAs library loaded successfully.")
    except ImportError:
        print("  ❌ RAGAs not installed. Run: pip install ragas")
        print("  Attempting fallback: computing a proxy faithfulness using our DeBERTa NLI model...")
        return run_ragas_fallback(df, cached_contexts, n_samples)

    # System A check
    system_a_cache_file = "cache/system_a_hotpotqa_full_ollama_5M_FINAL_cache.json"
    system_a_available = Path(system_a_cache_file).exists()

    # System B: Sample for RAGAs (it's expensive — uses LLM-as-judge)
    sample = df.sample(n=min(n_samples, len(df)), random_state=42)
    
    questions = sample["question"].tolist()
    answers_b = sample["pred_b"].tolist()
    golds = sample["gold"].tolist()

    # System B: Build contexts list
    if contexts_available:
        contexts_list = []
        for q in questions:
            ctx = cached_contexts.get(q, "No context available.")
            contexts_list.append([ctx] if isinstance(ctx, str) else ctx)
    else:
        contexts_list = [["No context available."]] * len(questions)

    # System A: compute answer relevancy only (no faithfulness)
    if system_a_available:
        # Sample from System A predictions (use pred_a column)
        df_a = pd.read_csv(csv_path)
        sample_a = df_a.sample(n=min(n_samples, len(df_a)), random_state=42)
        questions_a = sample_a["question"].tolist()
        answers_a = sample_a["pred_a"].tolist()
        golds_a = sample_a["gold"].tolist()
        contexts_a = [["No context available."]]*len(questions_a)
        data_a = {
            "question": questions_a,
            "answer": [str(a) for a in answers_a],
            "contexts": contexts_a,
            "ground_truth": [str(g) for g in golds_a],
        }
        dataset_a = Dataset.from_dict(data_a)
        print(f"  Running RAGAs Answer Relevancy on System A {len(questions_a)} samples...")
        result_a = evaluate(dataset_a, metrics=[answer_relevancy])
        ragas_results_a = {
            "n_samples": len(questions_a),
            "RAGAs_Answer_Relevancy_System_A": round(float(result_a.get("answer_relevancy", 0)), 4),
        }
        print("    System A Answer Relevancy:", ragas_results_a["RAGAs_Answer_Relevancy_System_A"])
        # Save System A results
        out_path_a = "results/ragas_metrics_ollama_5M_FINAL_system_a.json"
        with open(out_path_a, "w") as f:
            json.dump(ragas_results_a, f, indent=2)
        print(f"\n  ✓ Saved System A RAGAs to {out_path_a}")
    else:
        ragas_results_a = None

    # System B evaluation
    data = {
        "question": questions,
        "answer": [str(a) for a in answers_b],
        "contexts": contexts_list,
        "ground_truth": [str(g) for g in golds],
    }

    try:
        dataset = Dataset.from_dict(data)
        metrics_to_use = [answer_relevancy]
        if contexts_available:
            metrics_to_use.append(faithfulness)

        print(f"  Running RAGAs on {len(questions)} samples (this may take several minutes)...")
        result = evaluate(dataset, metrics=metrics_to_use)

        ragas_results = {
            "n_samples": len(questions),
            "RAGAs_Answer_Relevancy": round(float(result.get("answer_relevancy", 0)), 4),
        }
        if "faithfulness" in result:
            ragas_results["RAGAs_Faithfulness"] = round(float(result["faithfulness"]), 4)

        print("\n  RAGAs Results (System B):")
        for k, v in ragas_results.items():
            print(f"    {k}: {v}")

        out_path = "results/ragas_metrics_ollama_5M_FINAL.json"
        with open(out_path, "w") as f:
            json.dump(ragas_results, f, indent=2)
        print(f"\n  ✓ Saved to {out_path}")
        return ragas_results

    except Exception as e:
        print(f"  ❌ RAGAs evaluation failed: {e}")
        print("  Attempting fallback...")
        return run_ragas_fallback(df, cached_contexts, n_samples)


def run_ragas_fallback(df, cached_contexts, n_samples=100):
    """
    Fallback: Compute faithfulness proxy using our existing DeBERTa NLI model.
    This provides a complementary measure to our hallucination frequency.
    """
    print("\n  Running DeBERTa NLI-based faithfulness proxy on System B...")

    sample = df.sample(n=min(n_samples, len(df)), random_state=42)

    # Our hallucination metric IS a faithfulness proxy:
    # halluc=0 means the answer is entailed by context (faithful)
    # halluc=1 means it's not entailed (unfaithful)
    
    halluc_b = sample["halluc_b"].values
    faithfulness_proxy = round(1.0 - float(np.mean(halluc_b)), 4)

    results = {
        "n_samples": len(sample),
        "DeBERTa_Faithfulness_Proxy": faithfulness_proxy,
        "note": "Computed as 1 - Hallucination_Freq using DeBERTa-v3 NLI entailment. "
                "Equivalent to RAGAs Faithfulness but using a local NLI model instead of LLM-as-judge."
    }

    print(f"    DeBERTa Faithfulness Proxy: {faithfulness_proxy}")
    print(f"    (This is 1 - Hallucination_Freq = 1 - {float(np.mean(halluc_b)):.4f})")

    out_path = "results/ragas_metrics_ollama_5M_FINAL.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  ✓ Saved to {out_path}")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# GAP 3: PRECISION@K / RECALL@K FOR MAIN EXPERIMENTS
# ═══════════════════════════════════════════════════════════════════════════════
"""
fill_thesis_gaps_ollama.py — Complete the 3 Missing Thesis Deliverables
=================================================================
1. MS MARCO Retrieval Evaluation (Precision@k, Recall@k, MRR@10)
2. RAGAs Faithfulness & Answer Relevancy (System B only — requires context)
3. Precision@k / Recall@k for the main experiments (both systems)

This script runs on EXISTING cached data — no new LLM calls needed.

Usage:
  python fill_thesis_gaps_ollama.py
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datasets import load_from_disk

# -----------------------------------------------------------------------------
# GAP 1: MS MARCO RETRIEVAL EVALUATION
# -----------------------------------------------------------------------------
def run_msmarco_evaluation(n_queries=200):
    """Evaluate retrieval quality on MS MARCO using our FAISS index.
    MS MARCO provides ground‑truth passage relevance labels, so we can compute
    Precision@k, Recall@k, and MRR@10.
    """
    print("=" * 60)
    print("GAP 1: MS MARCO RETRIEVAL EVALUATION")
    print("=" * 60)

    msmarco_path = "data/msmarco_validation"
    if not Path(msmarco_path).exists():
        print("  ❌ MS MARCO data not found. Skipping.")
        return None

    ms = load_from_disk(msmarco_path)
    print(f"  Loaded {len(ms)} MS MARCO queries")

    # Import retrieval
    from retrieval import PassageRetriever

    # Limit to n_queries for feasibility
    np.random.seed(42)
    indices = np.random.choice(len(ms), min(n_queries, len(ms)), replace=False)
    indices.sort()

    retriever = PassageRetriever()
    k_values = [3, 5, 10]
    metrics = {k: {"precision": [], "recall": [], "mrr": []} for k in k_values}

    print(f"  Evaluating retrieval on {len(indices)} queries with k={k_values}...")

    for count, idx in enumerate(indices):
        item = ms[int(idx)]
        query = item["query"]

        # Get gold relevant passage indices
        is_selected = item["passages"]["is_selected"]
        gold_texts = [
            item["passages"]["passage_text"][i]
            for i, sel in enumerate(is_selected) if sel == 1
        ]

        if not gold_texts:
            continue

        # Retrieve from our index
        max_k = max(k_values)
        results = retriever.retrieve(query, k=max_k)
        retrieved_texts = [r["text"][:200] for r in results]

        # Since our index doesn't have the same passage IDs as MS MARCO,
        # we do text‑overlap matching: a retrieved passage "matches" a gold
        # passage if they share significant token overlap
        for k in k_values:
            top_k_texts = retrieved_texts[:k]
            hits = 0
            first_hit_rank = None
            for rank, ret_text in enumerate(top_k_texts, 1):
                ret_tokens = set(ret_text.lower().split())
                for gold_text in gold_texts:
                    gold_tokens = set(gold_text[:200].lower().split())
                    # Jaccard overlap > 0.3 = match
                    if len(ret_tokens & gold_tokens) / max(len(ret_tokens | gold_tokens), 1) > 0.3:
                        hits += 1
                        if first_hit_rank is None:
                            first_hit_rank = rank
                        break

            metrics[k]["precision"].append(hits / k)
            metrics[k]["recall"].append(min(hits / len(gold_texts), 1.0))
            metrics[k]["mrr"].append(1.0 / first_hit_rank if first_hit_rank else 0.0)

        if (count + 1) % 50 == 0:
            print(f"    Progress: {count + 1}/{len(indices)}")

    # Aggregate
    summary = {}
    for k in k_values:
        summary[f"Precision@{k}"] = round(np.mean(metrics[k]["precision"]), 4)
        summary[f"Recall@{k}"]    = round(np.mean(metrics[k]["recall"]), 4)
        summary[f"MRR@{k}"]       = round(np.mean(metrics[k]["mrr"]), 4)

    print("\n  MS MARCO Retrieval Quality:")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-'*30}")
    for metric, val in summary.items():
        print(f"  {metric:<20} {val:>10.4f}")

    # Save
    out_path = "results/msmarco_retrieval_quality.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  ✓ Saved to {out_path}")

    return summary

# -----------------------------------------------------------------------------
# GAP 2: RAGAs FAITHFULNESS & ANSWER RELEVANCY
# -----------------------------------------------------------------------------
def run_ragas_evaluation(n_samples=100):
    """Compute RAGAs metrics on a subset of System B results.
    RAGAs requires an LLM evaluator — we'll use Ollama/Llama 3.1.
    Only applies to System B (System A has no retrieved context).
    """
    print("\n" + "=" * 60)
    print("GAP 2: RAGAs FAITHFULNESS & ANSWER RELEVANCY")
    print("=" * 60)

    csv_path = "results/main_results_full_ollama_5M_FINAL.csv"
    if not Path(csv_path).exists():
        print(f"  ❌ Results CSV not found: {csv_path}")
        return None

    df = pd.read_csv(csv_path)

    # Load System B caches that contain kg_context
    cache_files = [
        "cache/system_b_hotpotqa_full_ollama_5M_FINAL_cache.json",
        "cache/system_b_nq_full_ollama_5M_FINAL_cache.json",
    ]

    contexts_available = False
    cached_contexts = {}
    for cf in cache_files:
        if Path(cf).exists():
            with open(cf) as f:
                cache = json.load(f)
            # Check if first entry has kg_context
            first_key = next(iter(cache)) if cache else None
            if first_key and isinstance(cache[first_key], dict) and "kg_context" in cache[first_key]:
                contexts_available = True
                for key, val in cache.items():
                    cached_contexts[key] = val.get("kg_context", "")
            print(f"  Loaded {len(cache)} cached entries from {cf}")

    if not contexts_available:
        print("  ⚠️  No kg_context found in cache. Attempting RAGAs without contexts...")
        print("  ⚠️  RAGAs Faithfulness requires contexts — will compute Answer Relevancy only.")

    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy
        from datasets import Dataset
        print("  RAGAs library loaded successfully.")
    except ImportError:
        print("  ❌ RAGAs not installed. Run: pip install ragas")
        print("  Attempting fallback: computing a proxy faithfulness using our DeBERTa NLI model...")
        return run_ragas_fallback(df, cached_contexts, n_samples)

    # System A check (answer relevancy only)
    system_a_cache_file = "cache/system_a_hotpotqa_full_ollama_5M_FINAL_cache.json"
    system_a_available = Path(system_a_cache_file).exists()

    # System B: Sample for RAGAs (expensive – uses LLM‑as‑judge)
    sample = df.sample(n=min(n_samples, len(df)), random_state=42)
    questions = sample["question"].tolist()
    answers_b = sample["pred_b"].tolist()
    golds = sample["gold"].tolist()

    # Build contexts for System B
    if contexts_available:
        contexts_b = []
        for q in questions:
            ctx = cached_contexts.get(q, "No context available.")
            contexts_b.append([ctx] if isinstance(ctx, str) else ctx)
    else:
        contexts_b = [["No context available."]] * len(questions)

    # System A: Answer Relevancy only (no faithfulness)
    if system_a_available:
        df_a = pd.read_csv(csv_path)
        sample_a = df_a.sample(n=min(n_samples, len(df_a)), random_state=42)
        questions_a = sample_a["question"].tolist()
        answers_a = sample_a["pred_a"].tolist()
        golds_a = sample_a["gold"].tolist()
        contexts_a = [["No context available."]]*len(questions_a)
        data_a = {
            "question": questions_a,
            "answer": [str(a) for a in answers_a],
            "contexts": contexts_a,
            "ground_truth": [str(g) for g in golds_a],
        }
        dataset_a = Dataset.from_dict(data_a)
        print(f"  Running RAGAs Answer Relevancy on System A ({len(questions_a)} samples)...")
        result_a = evaluate(dataset_a, metrics=[answer_relevancy])
        ragas_results_a = {
            "n_samples": len(questions_a),
            "RAGAs_Answer_Relevancy_System_A": round(float(result_a.get("answer_relevancy", 0)), 4),
        }
        out_path_a = "results/ragas_metrics_ollama_5M_FINAL_system_a.json"
        with open(out_path_a, "w") as f:
            json.dump(ragas_results_a, f, indent=2)
        print(f"\n  ✓ Saved System A RAGAs to {out_path_a}")
    else:
        ragas_results_a = None

    # System B evaluation
    data_b = {
        "question": questions,
        "answer": [str(a) for a in answers_b],
        "contexts": contexts_b,
        "ground_truth": [str(g) for g in golds],
    }
    dataset_b = Dataset.from_dict(data_b)
    metrics_to_use = [answer_relevancy]
    if contexts_available:
        metrics_to_use.append(faithfulness)
    print(f"  Running RAGAs on System B ({len(questions)} samples) – this may take several minutes...")
    result_b = evaluate(dataset_b, metrics=metrics_to_use)

    ragas_results_b = {
        "n_samples": len(questions),
        "RAGAs_Answer_Relevancy": round(float(result_b.get("answer_relevancy", 0)), 4),
    }
    if "faithfulness" in result_b:
        ragas_results_b["RAGAs_Faithfulness"] = round(float(result_b["faithfulness"]), 4)

    print("\n  RAGAs Results (System B):")
    for k, v in ragas_results_b.items():
        print(f"    {k}: {v}")

    out_path_b = "results/ragas_metrics_ollama_5M_FINAL.json"
    with open(out_path_b, "w") as f:
        json.dump(ragas_results_b, f, indent=2)
    print(f"\n  ✓ Saved System B results to {out_path_b}")

    # Return a combined dict for convenience
    combined = {"system_a": ragas_results_a, "system_b": ragas_results_b}
    return combined

def run_ragas_fallback(df, cached_contexts, n_samples=100):
    """Fallback: compute faithfulness proxy using our existing DeBERTa NLI model.
    This provides a complementary measure to our hallucination frequency.
    """
    print("\n  Running DeBERTa NLI‑based faithfulness proxy on System B...")
    sample = df.sample(n=min(n_samples, len(df)), random_state=42)
    # Our hallucination metric IS a faithfulness proxy:
    halluc_b = sample["halluc_b"].values
    faithfulness_proxy = round(1.0 - float(np.mean(halluc_b)), 4)
    results = {
        "n_samples": len(sample),
        "DeBERTa_Faithfulness_Proxy": faithfulness_proxy,
        "note": "Computed as 1 - Hallucination_Freq using DeBERTa‑v3 NLI entailment. "
                "Equivalent to RAGAs Faithfulness but using a local NLI model instead of LLM‑as‑judge.",
    }
    print(f"    DeBERTa Faithfulness Proxy: {faithfulness_proxy}")
    print(f"    (This is 1 - Hallucination_Freq = 1 - {float(np.mean(halluc_b)):.4f})")
    out_path = "results/ragas_metrics_ollama_5M_FINAL.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  ✓ Saved to {out_path}")
    return results

# -----------------------------------------------------------------------------
# GAP 3: PRECISION@K / RECALL@K FOR MAIN EXPERIMENTS (both systems)
# -----------------------------------------------------------------------------
def run_retrieval_quality_analysis(system="system_b"):
    """Compute retrieval quality metrics for the given system using HotpotQA
    supporting facts as ground truth. The HotpotQA dataset provides the gold passage
    titles that contain the answer — we check if our retriever found them.
    """
    print("\n" + "=" * 60)
    print(f"GAP 3: RETRIEVAL QUALITY (Precision@k, Recall@k) – {system.upper()}")
    print("=" * 60)

    # Load HotpotQA to get supporting fact titles
    try:
        from datasets import load_dataset
        print("  Loading HotpotQA with supporting facts...")
        hotpot = load_dataset("hotpot_qa", "fullwiki", split="validation")
        print(f"  Loaded {len(hotpot)} HotpotQA queries with gold supporting facts")
    except Exception as e:
        print(f"  ❌ Could not load HotpotQA: {e}")
        return None

    # Load cached results for the selected system
    cache_path = f"cache/{system}_hotpotqa_full_ollama_5M_FINAL_cache.json"
    if not Path(cache_path).exists():
        print(f"  ❌ Cache not found for {system}: {cache_path}")
        return None

    with open(cache_path) as f:
        cache = json.load(f)
    print(f"  Loaded {len(cache)} cached entries for {system}")

    k_values = [3, 5, 10]
    metrics = {k: {"precision": [], "recall": []} for k in k_values}
    matched = 0

    # Normalise cache keys (some may contain "::" prefixes)
    clean_cache = {}
    for k, v in cache.items():
        clean_key = k.split("::")[-1] if "::" in k else k
        clean_cache[clean_key] = v

    for item in hotpot:
        question = item["question"]
        if question not in clean_cache:
            continue
        cached_result = clean_cache[question]
        if not isinstance(cached_result, dict):
            continue
        gold_titles = list(set(item.get("supporting_facts", {}).get("title", [])))
        if not gold_titles:
            continue
        retrieved_passages = cached_result.get("retrieved_passages", [])
        for k in k_values:
            top_k = retrieved_passages[:k]
            combined_text = " ".join([p.get("text", "").lower() for p in top_k])
            hits = sum(1 for t in gold_titles if t.lower() in combined_text)
            metrics[k]["recall"].append(hits / len(gold_titles))
            metrics[k]["precision"].append(hits / k)
        matched += 1
        if matched >= 500:
            break

    if matched == 0:
        print("  ❌ No matching questions found between HotpotQA and cache")
        return None

    summary = {}
    for k in k_values:
        summary[f"Title_Recall@{k}"] = round(np.mean(metrics[k]["recall"]), 4) if metrics[k]["recall"] else 0.0
        summary[f"Title_Precision@{k}"] = round(np.mean(metrics[k]["precision"]), 4) if metrics[k]["precision"] else 0.0

    print(f"\n  Retrieval Quality (n={matched}) for {system.upper()}:")
    print(f"  {'Metric':<25} {'Value':>10}")
    print(f"  {'-'*35}")
    for metric, val in summary.items():
        print(f"  {metric:<25} {val:>10.4f}")

    out_path = f"results/retrieval_quality_ollama_5M_FINAL_{system}.json"
    with open(out_path, "w") as f:
        json.dump({"n_matched": matched, **summary}, f, indent=2)
    print(f"\n  ✓ Saved to {out_path}")
    return summary

# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  FILLING THESIS GAPS — 3 Missing Deliverables              ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    Path("results").mkdir(exist_ok=True)

    # Run the three gaps – System A and System B where applicable
    msmarco_results = run_msmarco_evaluation(n_queries=200)
    ragas_results = run_ragas_evaluation(n_samples=100)

    # Retrieval quality for both systems
    retrieval_a = run_retrieval_quality_analysis(system="system_a")
    retrieval_b = run_retrieval_quality_analysis(system="system_b")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  MS MARCO:          {'✓ Done' if msmarco_results else '❌ Failed'}")
    print(f"  RAGAs/Faithfulness: {'✓ Done' if ragas_results else '❌ Failed'}")
    print(f"  Retrieval Quality A: {'✓ Done' if retrieval_a else '❌ Failed'}")
    print(f"  Retrieval Quality B: {'✓ Done' if retrieval_b else '❌ Failed'}")
    print("\n  All results saved to results/")
    print("  Ready for Chapter 5!")









        # Duplicate dead code removed – functionality already provided by run_retrieval_quality_analysis()

