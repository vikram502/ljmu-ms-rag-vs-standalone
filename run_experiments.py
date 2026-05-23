"""
run_experiments.py — Master Experiment Runner
==============================================
Runs the complete study: both systems on all benchmarks.
Saves all results to CSV for thesis table population.

Usage:
  # Step 1: Run smoke test (10 questions, free, fast)
  python run_experiments.py --mode smoke --model ollama
  # Google Gemini (set GEMINI_API_KEY, optional GEMINI_MODEL):
  #   python run_experiments.py --mode smoke --model gemini
  # On macOS, if NLI/hallucination crashes or is too slow, add: --no-halluc

  # Step 2: Run pilot (50 questions)
  python run_experiments.py --mode pilot --model ollama

  # Step 3: Run full evaluation (1000 questions per benchmark)
  python run_experiments.py --mode full --model ollama

  # Step 4: Run ablations (200 questions, 7 k/d combinations)
  python run_experiments.py --mode ablation --model ollama
"""

import json
import random
import argparse
import pickle
import time
from datetime import datetime
import pandas as pd
import numpy as np
from pathlib import Path
from datasets import load_from_disk

from system_a import SystemA
from system_b import SystemB
from evaluation import (
    compute_em, compute_f1, compute_all_metrics,
    compute_ragas_metrics, run_significance_test,
    run_all_significance_tests, print_results_table
)

# ── FIXED RANDOM SEED ─────────────────────────────────────────────────────────
# CRITICAL: Use the same seed every time so System A and System B
# see exactly the same questions → enables paired statistical tests
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── EXPERIMENT SIZES ──────────────────────────────────────────────────────────
SIZES = {
    "smoke":   10,     # Quick test — ~5 min, costs ~$0.01
    "pilot":   50,     # Pilot study (Section 5.2) — ~30 min, costs ~$0.30
    "full":  1000,     # Main evaluation — ~3 hours, costs ~$12
    "ablation": 200    # Ablation study — uses System B only
}


def load_datasets(limit: int, mode: str = "smoke", model_tag: str = "ollama", suffix: str = ""):
    """Load and sample datasets. Returns consistent splits."""
    print(f"Loading datasets (n={limit} per benchmark)...")
    Path("data").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    # HotpotQA
    hotpot = load_from_disk("data/hotpotqa_dev")
    hotpot_ids = random.sample(range(len(hotpot)), min(limit, len(hotpot)))
    hotpot_ids.sort()
    hotpot_sample = hotpot.select(hotpot_ids)

    hotpot_questions = [item["question"] for item in hotpot_sample]
    hotpot_answers   = [item["answer"]   for item in hotpot_sample]
    hotpot_types     = [item["type"]     for item in hotpot_sample]  # bridge/comparison

    # Natural Questions
    nq = load_from_disk("data/nq_validation")
    nq_ids = random.sample(range(len(nq)), min(limit, len(nq)))
    nq_ids.sort()
    nq_sample = nq.select(nq_ids)

    nq_questions = [item["question"] for item in nq_sample]
    nq_answers   = [
        item["answer"][0] if isinstance(item["answer"], list) else item["answer"]
        for item in nq_sample
    ]

    # Save sample IDs for perfect reproducibility
    ids_file = f"results/experiment_sample_ids_{mode}_{model_tag}_{suffix}.json" if suffix else f"results/experiment_sample_ids_{mode}_{model_tag}.json"
    with open(ids_file, "w") as f:
        json.dump({
            "hotpotqa_ids": hotpot_ids,
            "nq_ids": nq_ids,
            "limit": limit,
            "random_seed": RANDOM_SEED
        }, f, indent=2)

    bridge_count = sum(1 for t in hotpot_types if t == "bridge")
    comparison_count = sum(1 for t in hotpot_types if t == "comparison")
    print(f"  HotpotQA: {len(hotpot_questions)} questions "
          f"({bridge_count} bridge, {comparison_count} comparison)")
    print(f"  NQ:       {len(nq_questions)} questions")

    return {
        "hotpot_questions": hotpot_questions,
        "hotpot_answers":   hotpot_answers,
        "hotpot_types":     hotpot_types,
        "nq_questions":     nq_questions,
        "nq_answers":       nq_answers
    }


def run_both_systems(
    data: dict, sys_a: SystemA, sys_b: SystemB, mode: str, model_tag: str, suffix: str = ""
):
    """Run both systems on all benchmarks. Returns all results."""
    print("\n" + "="*60)
    print(f"RUNNING EXPERIMENTS — mode={mode}")
    print("="*60)

    # ── System A — HotpotQA ──────────────────────────────────────────────────
    print("\n[1/4] System A — HotpotQA")
    cache_a_hp = f"cache/system_a_hotpotqa_{mode}_{model_tag}_{suffix}_cache.json" if suffix else f"cache/system_a_hotpotqa_{mode}_{model_tag}_cache.json"
    results_a_hotpot = sys_a.run_batch(
        data["hotpot_questions"],
        benchmark="hotpotqa",
        cache_file=cache_a_hp
    )

    # ── System A — NQ ────────────────────────────────────────────────────────
    print("\n[2/4] System A — Natural Questions")
    cache_a_nq = f"cache/system_a_nq_{mode}_{model_tag}_{suffix}_cache.json" if suffix else f"cache/system_a_nq_{mode}_{model_tag}_cache.json"
    results_a_nq = sys_a.run_batch(
        data["nq_questions"],
        benchmark="nq",
        cache_file=cache_a_nq
    )

    # ── System B — HotpotQA ──────────────────────────────────────────────────
    # We use optimized parameters (k=3, d=1) for ALL runs to prevent context pollution
    hp_k, hp_d = 3, 1
    print(f"\n[3/4] System B — HotpotQA (k={hp_k}, depth={hp_d})")
    cache_b_hp = f"cache/system_b_hotpotqa_{mode}_{model_tag}_{suffix}_cache.json" if suffix else f"cache/system_b_hotpotqa_{mode}_{model_tag}_cache.json"
    results_b_hotpot = sys_b.run_batch(
        data["hotpot_questions"],
        k=hp_k, depth=hp_d,
        benchmark="hotpotqa",
        cache_file=cache_b_hp
    )

    # ── System B — NQ ────────────────────────────────────────────────────────
    print("\n[4/4] System B — Natural Questions (k=5, depth=1)")
    cache_b_nq = f"cache/system_b_nq_{mode}_{model_tag}_{suffix}_cache.json" if suffix else f"cache/system_b_nq_{mode}_{model_tag}_cache.json"
    results_b_nq = sys_b.run_batch(
        data["nq_questions"],
        k=5, depth=1,     # NQ is single-hop — depth=1 is sufficient
        benchmark="nq",
        cache_file=cache_b_nq
    )

    return results_a_hotpot, results_a_nq, results_b_hotpot, results_b_nq


def compute_and_display_metrics(data, results_a_hotpot, results_a_nq,
                                 results_b_hotpot, results_b_nq, mode: str,
                                 model_tag: str = "ollama",
                                 compute_halluc: bool = True, suffix: str = "",
                                 start_time_stamp: float = 0):
    """Compute all metrics and save results to CSV."""
    print("\n" + "="*60)
    print("COMPUTING METRICS")
    print("="*60)
    if not compute_halluc:
        print("(Skipping DeBERTa NLI / hallucination metrics — use full run for those.)")

    # Extract predictions
    pred_a_hotpot = [r["predicted_answer"] for r in results_a_hotpot]
    pred_b_hotpot = [r["predicted_answer"] for r in results_b_hotpot]
    pred_a_nq     = [r["predicted_answer"] for r in results_a_nq]
    pred_b_nq     = [r["predicted_answer"] for r in results_b_nq]

    # Context for hallucination (System B has KG context; System A has none)
    ctx_b_hotpot = [r["kg_context"] for r in results_b_hotpot]
    ctx_b_nq     = [r["kg_context"] for r in results_b_nq]

    # For System A, use a placeholder context (empty = no grounding)
    ctx_a = [""] * len(pred_a_hotpot)

    # Compute metrics
    print("Computing HotpotQA metrics...")
    metrics_a_hotpot = compute_all_metrics(
        pred_a_hotpot, data["hotpot_answers"],
        contexts=ctx_a, compute_halluc=compute_halluc
    )
    metrics_b_hotpot = compute_all_metrics(
        pred_b_hotpot, data["hotpot_answers"],
        contexts=ctx_b_hotpot, compute_halluc=compute_halluc
    )

    print("Computing NQ metrics...")
    metrics_a_nq = compute_all_metrics(
        pred_a_nq, data["nq_answers"],
        contexts=ctx_a[:len(pred_a_nq)], compute_halluc=compute_halluc
    )
    metrics_b_nq = compute_all_metrics(
        pred_b_nq, data["nq_answers"],
        contexts=ctx_b_nq, compute_halluc=compute_halluc
    )

    # Print tables
    print_results_table(metrics_a_hotpot, metrics_b_hotpot, "HotpotQA")
    print_results_table(metrics_a_nq, metrics_b_nq, "Natural Questions")

    # ── Save per-instance results to CSV ─────────────────────────────────────
    n_hotpot = len(data["hotpot_questions"])
    n_nq = len(data["nq_questions"])

    rows = []
    for i in range(n_hotpot):
        rows.append({
            "benchmark": "hotpotqa",
            "question_type": data["hotpot_types"][i],
            "question":  data["hotpot_questions"][i],
            "gold":      data["hotpot_answers"][i],
            "pred_a":    pred_a_hotpot[i],
            "pred_b":    pred_b_hotpot[i],
            "em_a":      metrics_a_hotpot["per_instance_em"][i],
            "em_b":      metrics_b_hotpot["per_instance_em"][i],
            "f1_a":      metrics_a_hotpot["per_instance_f1"][i],
            "f1_b":      metrics_b_hotpot["per_instance_f1"][i],
            "rougeL_a":  metrics_a_hotpot["per_instance_rougeL"][i],
            "rougeL_b":  metrics_b_hotpot["per_instance_rougeL"][i],
            "halluc_a":  metrics_a_hotpot.get("per_instance_halluc", [0]*n_hotpot)[i],
            "halluc_b":  metrics_b_hotpot.get("per_instance_halluc", [0]*n_hotpot)[i],
            "graph_nodes": results_b_hotpot[i]["graph_stats"]["nodes"],
            "graph_edges": results_b_hotpot[i]["graph_stats"]["edges"],
            "latency_b_ms": results_b_hotpot[i]["timing"]["total_ms"],
        })

    for i in range(n_nq):
        rows.append({
            "benchmark": "nq",
            "question_type": "single_hop",
            "question":  data["nq_questions"][i],
            "gold":      data["nq_answers"][i],
            "pred_a":    pred_a_nq[i],
            "pred_b":    pred_b_nq[i],
            "em_a":      metrics_a_nq["per_instance_em"][i],
            "em_b":      metrics_b_nq["per_instance_em"][i],
            "f1_a":      metrics_a_nq["per_instance_f1"][i],
            "f1_b":      metrics_b_nq["per_instance_f1"][i],
            "rougeL_a":  metrics_a_nq["per_instance_rougeL"][i],
            "rougeL_b":  metrics_b_nq["per_instance_rougeL"][i],
            "halluc_a":  metrics_a_nq.get("per_instance_halluc", [0]*n_nq)[i],
            "halluc_b":  metrics_b_nq.get("per_instance_halluc", [0]*n_nq)[i],
            "graph_nodes": results_b_nq[i]["graph_stats"]["nodes"],
            "graph_edges": results_b_nq[i]["graph_stats"]["edges"],
            "latency_b_ms": results_b_nq[i]["timing"]["total_ms"],
        })

    results_df = pd.DataFrame(rows)
    csv_path = f"results/main_results_{mode}_{model_tag}_{suffix}.csv" if suffix else f"results/main_results_{mode}_{model_tag}.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nPer-instance results saved to {csv_path}")

    # ── Save aggregate metrics JSON ───────────────────────────────────────────
    summary = {
        "hotpotqa": {
            "system_a": {k: v for k, v in metrics_a_hotpot.items()
                         if not k.startswith("per_instance")},
            "system_b": {k: v for k, v in metrics_b_hotpot.items()
                         if not k.startswith("per_instance")}
        },
        "nq": {
            "system_a": {k: v for k, v in metrics_a_nq.items()
                         if not k.startswith("per_instance")},
            "system_b": {k: v for k, v in metrics_b_nq.items()
                         if not k.startswith("per_instance")}
        }
    }
    agg_file = f"results/aggregate_metrics_{mode}_{model_tag}_{suffix}.json" if suffix else f"results/aggregate_metrics_{mode}_{model_tag}.json"
    with open(agg_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Aggregate metrics saved to {agg_file}")

    # ── Statistical significance tests ────────────────────────────────────────
    if mode in ["pilot", "full"]:
        print("\n=== STATISTICAL SIGNIFICANCE TESTS ===")
        sig_results = []
        sig_results += run_all_significance_tests(metrics_a_hotpot, metrics_b_hotpot, "hotpotqa")
        sig_results += run_all_significance_tests(metrics_a_nq, metrics_b_nq, "nq")

        for r in sig_results:
            sig_flag = "*** SIGNIFICANT ***" if r["significant"] else "not significant"
            print(f"  {r['metric']:<30} p={r['p_value']:.6f}  d={r['cohens_d']:.3f}  {sig_flag}")

        sig_file = f"results/significance_tests_{mode}_{model_tag}_{suffix}.json" if suffix else f"results/significance_tests_{mode}_{model_tag}.json"
        with open(sig_file, "w") as f:
            json.dump(sig_results, f, indent=2)
        print(f"Significance tests saved to {sig_file}")

    # ── Save human-readable summary text file ──────────────────────────────────
    log_path = f"results/experiment_summary_{mode}_{model_tag}_{suffix}.txt" if suffix else f"results/experiment_summary_{mode}_{model_tag}.txt"
    total_time = time.time() - START_TIME
    
    with open(log_path, "w") as f:
        f.write("="*60 + "\n")
        f.write(f"GRAPH-RAG EXPERIMENT SUMMARY\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*60 + "\n\n")
        f.write(f"CONFIGURATION:\n")
        f.write(f"  Mode:    {mode}\n")
        f.write(f"  Model:   {model_tag}\n")
        f.write(f"  Suffix:  {suffix if suffix else 'None'}\n")
        f.write(f"  Samples: {len(results_a_hotpot)} per benchmark\n\n")
        
        f.write(f"EXECUTION TIME:\n")
        duration = time.time() - start_time_stamp
        f.write(f"  Total Duration: {duration/60:.2f} minutes ({duration/3600:.2f} hours)\n\n")
        
        f.write("RESULTS: HOTPOTQA\n")
        f.write(f"  System A EM: {metrics_a_hotpot['EM']:.4f}\n")
        f.write(f"  System B EM: {metrics_b_hotpot['EM']:.4f}\n\n")
        
        f.write("RESULTS: NATURAL QUESTIONS\n")
        f.write(f"  System A EM: {metrics_a_nq['EM']:.4f}\n")
        f.write(f"  System B EM: {metrics_b_nq['EM']:.4f}\n\n")
        
        if mode in ["pilot", "full"]:
            f.write("SIGNIFICANCE TESTS:\n")
            for r in sig_results:
                f.write(f"  {r['metric']:<30} p={r['p_value']:.6f} sig={r['significant']}\n")

    print(f"\n✓ Experiment summary saved to {log_path}")
    print(f"Total execution time: {total_time/60:.2f} minutes")

    return metrics_a_hotpot, metrics_b_hotpot, metrics_a_nq, metrics_b_nq


def run_ablations(data: dict, sys_b: SystemB, model_tag: str):
    """Run 7 ablation configurations on a 200-instance HotpotQA subset."""
    print("\n" + "="*60)
    print("RUNNING ABLATION STUDIES (k × depth grid)")
    print("="*60)

    abl_questions = data["hotpot_questions"][:200]
    abl_answers   = data["hotpot_answers"][:200]

    configs = [
        (3, 1), (3, 2),
        (5, 1), (5, 2), (5, 3),
        (10, 2), (10, 3)
    ]

    ablation_rows = []

    for k, depth in configs:
        print(f"\nAblation: k={k}, depth={depth}")
        results = sys_b.run_batch(
            abl_questions, k=k, depth=depth,
            benchmark="hotpotqa",
            cache_file=f"cache/ablation_k{k}_d{depth}_{model_tag}_cache.json"
        )

        predictions = [r["predicted_answer"] for r in results]
        contexts    = [r["kg_context"]        for r in results]
        metrics     = compute_all_metrics(predictions, abl_answers,
                                          contexts=contexts, compute_halluc=False)

        avg_nodes   = np.mean([r["graph_stats"]["nodes"] for r in results])
        avg_edges   = np.mean([r["graph_stats"]["edges"] for r in results])
        avg_latency = np.mean([r["timing"]["total_ms"]   for r in results])

        row = {
            "k": k, "depth": depth,
            "EM":      metrics["EM"],
            "F1":      metrics["F1"],
            "ROUGE-L": metrics["ROUGE-L"],
            "avg_graph_nodes": round(float(avg_nodes), 1),
            "avg_graph_edges": round(float(avg_edges), 1),
            "avg_latency_ms":  round(float(avg_latency), 0)
        }
        ablation_rows.append(row)
        print(f"  EM={metrics['EM']:.4f}  F1={metrics['F1']:.4f}  "
              f"nodes={avg_nodes:.1f}  latency={avg_latency:.0f}ms")

    df = pd.DataFrame(ablation_rows)
    df.to_csv("results/ablation_results.csv", index=False)
    print(f"\nAblation results saved to results/ablation_results.csv")
    print("\n", df.to_string(index=False))

    return df


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    global START_TIME
    START_TIME = time.time()
    
    parser = argparse.ArgumentParser(description="Run thesis experiments")
    parser.add_argument("--mode", default="smoke",
                        choices=["smoke", "pilot", "full", "ablation"],
                        help="Experiment mode (start with smoke)")
    parser.add_argument("--model", default="ollama",
                        choices=["ollama", "huggingface", "openai", "gemini"],
                        help="LLM backend")
    parser.add_argument("--ablation-only", action="store_true",
                        help="Run only ablation studies (skip main eval)")
    parser.add_argument("--system-a-only", action="store_true",
                        help="Run only System A (for testing)")
    parser.add_argument("--no-halluc", action="store_true",
                        help="Skip DeBERTa hallucination metrics (faster; avoids heavy CPU/GPU NLI). "
                             "Recommended for smoke/pilot on macOS if NLI crashes or is too slow.")
    parser.add_argument("--suffix", type=str, default="",
                        help="Optional suffix for result filenames (e.g. 4M, baseline)")
    args = parser.parse_args()

    print(f"Thesis Experiment Runner")
    print(f"  Mode:  {args.mode} ({SIZES[args.mode]} questions)")
    print(f"  Model: {args.model}")
    print(f"  Seed:  {RANDOM_SEED}")
    if args.no_halluc:
        print(f"  Hallucination metrics: off (--no-halluc)")
    print()

    # Initialise systems
    sys_a = SystemA(backend=args.model)
    if not args.system_a_only:
        sys_b = SystemB(backend=args.model)

    # Load data
    n = SIZES["ablation"] if args.ablation_only else SIZES[args.mode]
    data = load_datasets(limit=n, mode=args.mode, model_tag=args.model, suffix=args.suffix)

    if args.ablation_only:
        run_ablations(data, sys_b, model_tag=args.model)
    elif args.system_a_only:
        # Just test System A
        cache_a_file = f"cache/system_a_hotpotqa_{args.mode}_{args.model}_{args.suffix}_cache.json" if args.suffix else f"cache/system_a_hotpotqa_{args.mode}_{args.model}_cache.json"
        results = sys_a.run_batch(
            data["hotpot_questions"][:SIZES[args.mode]],
            benchmark="hotpotqa",
            cache_file=cache_a_file,
        )
        preds   = [r["predicted_answer"] for r in results]
        golds   = data["hotpot_answers"][:SIZES[args.mode]]
        em_scores = [compute_em(p, g) for p, g in zip(preds, golds)]
        print(f"System A EM: {np.mean(em_scores):.4f}")
    else:
        # Run full comparison
        res = run_both_systems(data, sys_a, sys_b, args.mode, model_tag=args.model, suffix=args.suffix)
        compute_and_display_metrics(
            data, *res, mode=args.mode,
            model_tag=args.model,
            compute_halluc=not args.no_halluc,
            suffix=args.suffix,
            start_time_stamp=START_TIME
        )

        if args.mode in ["full"]:
            run_ablations(data, sys_b, model_tag=args.model)

    print("\n✓ Experiment run complete.")
    print("  Results saved to: results/")
    print("  To fill Chapter 5 tables: open results/main_results_*.csv")
