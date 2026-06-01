#!/usr/bin/env python3
"""
fill_thesis_gaps_gpt4o_mini.py — Generate the three missing GPT-4o-mini evaluation deliverables

1️⃣ MS‑MARCO retrieval quality (Precision@k, Recall@k, MRR@10)
2️⃣ RAGAs Faithfulness & Answer Relevancy (using all OpenAI cache files)
3️⃣ Retrieval quality for main experiments (HotpotQA & NQ title precision/recall)

All results are saved under `results/gpt-4o-mini_results/` to keep them separate from the Ollama outputs.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datasets import load_from_disk, load_dataset, Dataset

# Ensure the script never attempts to recompute embeddings – we assume the shard files already exist.
# If the environment variable is not set, we set it to "1" by default.
os.environ.setdefault("SKIP_EMBEDDING_REBUILD", "1")
os.environ.setdefault("OPENAI_MODEL", "gpt-4o-mini")

# Retrieval implementation that supports multi‑shard OpenAI indexes
from retrieval_open_ai_embedding import get_retriever

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def ensure_output_dir():
    out_dir = Path("results/gpt-4o-mini_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir

# ---------------------------------------------------------------------------
# GAP 1 – MS‑MARCO retrieval quality (OpenAI index)
# ---------------------------------------------------------------------------

def run_msmarco_evaluation_openai(n_queries: int = 200):
    """Evaluate retrieval on the MS‑MARCO validation set using the OpenAI FAISS shards.

    Mirrors the original script but uses the OpenAI `PassageRetriever` which streams shards.
    """
    msmarco_path = "data/msmarco_validation"
    if not Path(msmarco_path).exists():
        print("⚠️  MS‑MARCO data not found – skipping this gap.")
        return None
    ms = load_from_disk(msmarco_path)
    print(f"Loaded {len(ms)} MS‑MARCO queries.")
    np.random.seed(42)
    indices = np.random.choice(len(ms), min(n_queries, len(ms)), replace=False)
    indices.sort()
    retriever = get_retriever()  # auto‑detects shards, will not rebuild embeddings due to env flag
    k_vals = [3, 5, 10]
    metrics = {k: {"precision": [], "recall": [], "mrr": []} for k in k_vals}
    for cnt, idx in enumerate(indices):
        item = ms[int(idx)]
        query = item["query"]
        gold_texts = [
            item["passages"]["passage_text"][i]
            for i, sel in enumerate(item["passages"]["is_selected"]) if sel == 1
        ]
        if not gold_texts:
            continue
        results = retriever.retrieve(query, k=max(k_vals))
        retrieved_texts = [r["text"][:200] for r in results]
        for k in k_vals:
            top_k = retrieved_texts[:k]
            hits = 0
            first_hit = None
            for rank, ret in enumerate(top_k, 1):
                ret_tokens = set(ret.lower().split())
                for gold in gold_texts:
                    gold_tokens = set(gold[:200].lower().split())
                    if len(ret_tokens & gold_tokens) / max(len(ret_tokens | gold_tokens), 1) > 0.3:
                        hits += 1
                        if first_hit is None:
                            first_hit = rank
                        break
            metrics[k]["precision"].append(hits / k)
            metrics[k]["recall"].append(min(hits / len(gold_texts), 1.0))
            metrics[k]["mrr"].append(1.0 / first_hit if first_hit else 0.0)
        if (cnt + 1) % 50 == 0:
            print(f"Progress {cnt + 1}/{len(indices)}")
    summary = {}
    for k in k_vals:
        summary[f"Precision@{k}"] = round(float(np.mean(metrics[k]["precision"])), 4)
        summary[f"Recall@{k}"] = round(float(np.mean(metrics[k]["recall"])) , 4)
        summary[f"MRR@{k}"] = round(float(np.mean(metrics[k]["mrr"])) , 4)
    out_path = ensure_output_dir() / "msmarco_retrieval_quality.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"✓ MS‑MARCO results saved to {out_path}")
    return summary

# ---------------------------------------------------------------------------
# GAP 2 – RAGAs evaluation on all OpenAI cache files
# ---------------------------------------------------------------------------

def collect_openai_cache_data(system_prefix: str = ""):
    """Load `*_gpt4o_mini_cache.json` files. If system_prefix is provided
    (e.g. "system_a" or "system_b"), only caches for that system are loaded.
    Returns a list of records with question, answer, ground_truth, contexts.
    """
    cache_dir = Path("cache")
    records = []
    # Load CSV mapping of question to gold answer
    csv_path = Path("results/gpt-4o-mini_results/main_results_full_gpt4o_mini.csv")
    csv_gold_map = {}
    if csv_path.exists():
        df_csv = pd.read_csv(csv_path)
        for _, row in df_csv.iterrows():
            q_text = str(row.get("question", ""))
            gold_val = row.get("gold")
            if q_text:
                csv_gold_map[q_text] = gold_val
    pattern = f"{system_prefix}_*_gpt4o_mini_cache.json" if system_prefix else "*_gpt4o_mini_cache.json"
    for p in cache_dir.glob(pattern):
        print(f"Loading cache {p.name}")
        with p.open() as f:
            cache = json.load(f)
        for entry in cache.values():
            q_key = entry.get("question")
            answer = entry.get("pred_b") or entry.get("answer") or entry.get("pred") or entry.get("predicted_answer")
            gold = entry.get("gold") or entry.get("ground_truth")
            if gold is None:
                # Strip benchmark prefix (e.g., "hotpotqa::") before CSV lookup
                plain_q = q_key.split("::", 1)[-1] if isinstance(q_key, str) else q_key
                gold = csv_gold_map.get(plain_q)
            context = entry.get("kg_context") if isinstance(entry, dict) else None
            if answer is None or gold is None:
                continue
            records.append({
                "question": q_key,
                "answer": str(answer),
                "ground_truth": str(gold),
                "contexts": [context] if isinstance(context, str) else []
            })
    return records

def run_ragas_evaluation_openai(system_prefix: str = "", n_samples: int = 100):
    """Compute RAGAs metrics for OpenAI using cache data for a given system.
    Uses OpenAI gpt-4o-mini as the RAGAs judge LLM and text-embedding-3-small for embeddings.
    Falls back to DeBERTa faithfulness proxy from CSV hallucination columns if RAGAs fails.
    """
    records = collect_openai_cache_data(system_prefix)
    if not records:
        print(f"⚠️  No OpenAI cache records found for {system_prefix or 'all systems'} – skipping RAGAs.")
        return None
    df = pd.DataFrame(records)
    sample = df.sample(n=min(n_samples, len(df)), random_state=42)
    # Faithfulness requires non-empty retrieved contexts. Some caches (notably System A)
    # store only answers without `kg_context`, so computing faithfulness would be invalid
    # (it will collapse to 0.0 due to empty contexts).
    contexts_available = bool(
        sample["contexts"]
        .apply(lambda xs: isinstance(xs, list) and any(isinstance(x, str) and x.strip() for x in xs))
        .any()
    )
    data = {
        "question": sample["question"].tolist(),
        "answer": sample["answer"].tolist(),
        # Ensure `contexts` is always a list-of-list-of-str for ragas' v1->v2 conversion.
        "contexts": sample["contexts"].tolist()
        if contexts_available
        else [["No context available."]] * len(sample),
        "ground_truth": sample["ground_truth"].tolist(),
    }
    try:
        # NOTE: With ragas==0.4.x, `ragas.metrics.collections.faithfulness` is a *module*,
        # not a Metric instance, so passing it to `evaluate()` triggers:
        # "All metrics must be initialised metric objects".
        #
        # Use the legacy metric instances from `ragas.metrics` (still supported in 0.4.x).
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy
        from datasets import Dataset
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas.llms import LangchainLLMWrapper
        from ragas.run_config import RunConfig

        ds = Dataset.from_dict(data)
        metrics = [answer_relevancy] + ([faithfulness] if contexts_available else [])
        print("Running RAGAs (may take minutes)…")
        # Explicitly pass LangChain adapters to avoid ragas' embedding_factory creating a
        # BaseRagasEmbedding (no `embed_query`) and then wrapping it as LangChain embeddings.
        n_generations = int(os.environ.get("RAGAS_N_GENERATIONS", "3"))
        # Answer relevancy uses `strictness` parallel judge generations (default 3).
        answer_relevancy.strictness = n_generations
        chat_llm = ChatOpenAI(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
        )
        # bypass_n=True: batch duplicate prompts instead of OpenAI `n` (chat models often
        # return only 1 completion for n>1, causing "returned 1 generations instead of 3").
        llm = LangchainLLMWrapper(chat_llm, run_config=RunConfig(), bypass_n=True)
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        result = evaluate(ds, metrics=metrics, llm=llm, embeddings=embeddings)

        # Support both legacy dict-style and new scores-based EvaluationResult
        def _get_metric(result, key):
            if hasattr(result, "to_pandas"):
                df_r = result.to_pandas()
                if key in df_r.columns:
                    return round(float(df_r[key].mean()), 4)
            if hasattr(result, "scores") and result.scores:
                vals = [s.get(key, 0) for s in result.scores if s.get(key) is not None]
                return round(float(np.mean(vals)), 4) if vals else 0.0
            return round(float(result.get(key, 0)), 4)

        ragas_res = {
            "n_samples": len(sample),
            "RAGAs_Answer_Relevancy": _get_metric(result, "answer_relevancy"),
        }
        if contexts_available:
            ragas_res["RAGAs_Faithfulness"] = _get_metric(result, "faithfulness")
        else:
            ragas_res["RAGAs_Faithfulness"] = None
            ragas_res["note"] = "Faithfulness skipped: no non-empty contexts (kg_context) found in caches."
    except Exception as e:
        print(f"RAGAs not available ({e}); using DeBERTa faithfulness proxy.")
        # Fallback: use hallucination columns from the CSV (halluc_a or halluc_b)
        csv_path = Path("results/gpt-4o-mini_results/main_results_full_gpt4o_mini.csv")
        faith_proxy = None
        if csv_path.exists():
            df_csv = pd.read_csv(csv_path)
            halluc_col = "halluc_b" if system_prefix == "system_b" else "halluc_a"
            if halluc_col in df_csv.columns:
                faith_proxy = round(1.0 - float(df_csv[halluc_col].mean()), 4)
        ragas_res = {
            "n_samples": len(sample),
            "RAGAs_Answer_Relevancy": None,
            "DeBERTa_Faithfulness_Proxy": faith_proxy,
            "note": "RAGAs evaluation failed; proxy computed as 1 - Hallucination_Freq using DeBERTa-v3 NLI.",
        }
    out_filename = f"ragas_metrics_{system_prefix if system_prefix else 'all'}.json"
    out_path = ensure_output_dir() / out_filename
    out_path.write_text(json.dumps(ragas_res, indent=2))
    print(f"✓ RAGAs results saved to {out_path}")
    return ragas_res


# ---------------------------------------------------------------------------
# GAP 3 – Retrieval quality for main experiments (HotpotQA & NQ titles)
# ---------------------------------------------------------------------------

def load_openai_cache(cache_path: Path):
    with cache_path.open() as f:
        return json.load(f)

def run_retrieval_quality_analysis_openai():
    """Compute title‑based precision/recall using OpenAI caches for both System A & B.
    For each system the results are saved to `retrieval_quality_<system>.json`.
    Cache keys may have formats:
      System A: 'hotpotqa::<question>'
      System B: 'hotpotqa::k<K>::d<D>::<question>'
    We build a lookup from plain question -> cache entry to handle both formats.
    """
    try:
        hotpot = load_dataset("hotpot_qa", "fullwiki", split="validation")
    except Exception as e:
        print(f"Failed to load HotpotQA: {e}")
        return None
    cache_dir = Path("cache")
    systems = [
        ("system_a", "system_a_hotpotqa_full_gpt4o_mini_cache.json", "system_a_nq_full_gpt4o_mini_cache.json"),
        ("system_b", "system_b_hotpotqa_full_gpt4o_mini_cache.json", "system_b_nq_full_gpt4o_mini_cache.json"),
    ]
    overall_results = {}
    for label, hotpot_name, nq_name in systems:
        hotpot_cache_path = cache_dir / hotpot_name
        nq_cache_path = cache_dir / nq_name
        if not hotpot_cache_path.exists() or not nq_cache_path.exists():
            print(f"{label} caches missing – skipping this system.")
            continue
        hotpot_cache = load_openai_cache(hotpot_cache_path)
        nq_cache = load_openai_cache(nq_cache_path)
        unified = {**hotpot_cache, **nq_cache}

        # Build a normalised lookup: plain question text -> cache entry
        # This handles both 'hotpotqa::question' and 'hotpotqa::k3::d1::question' key formats
        question_to_entry = {}
        for cache_key, entry in unified.items():
            if isinstance(entry, dict) and entry.get("question"):
                question_to_entry[entry["question"]] = entry
            else:
                # Fallback: strip everything up to the last '::' separator
                plain = cache_key.rsplit("::", 1)[-1] if "::" in cache_key else cache_key
                question_to_entry[plain] = entry

        k_vals = [3, 5, 10]
        metrics = {k: {"precision": [], "recall": []} for k in k_vals}
        matched = 0
        for item in hotpot:
            question = item["question"]
            cached = question_to_entry.get(question)
            if cached is None or not isinstance(cached, dict):
                continue
            gold_titles = list(set(item.get("supporting_facts", {}).get("title", [])))
            if not gold_titles:
                continue
            retrieved = cached.get("retrieved_passages", [])
            if not retrieved:
                # System A has no retrieved_passages — scores will be 0 (expected)
                for k in k_vals:
                    metrics[k]["recall"].append(0.0)
                    metrics[k]["precision"].append(0.0)
                matched += 1
                if matched >= 500:
                    break
                continue
            for k in k_vals:
                top_k = retrieved[:k]
                combined = " ".join([p.get("text", "").lower() for p in top_k])
                hits = sum(1 for t in gold_titles if t.lower() in combined)
                metrics[k]["recall"].append(hits / len(gold_titles))
                metrics[k]["precision"].append(hits / k)
            matched += 1
            if matched >= 500:
                break
        if matched == 0:
            print(f"No matching questions found for {label} caches.")
            continue
        summary = {}
        for k in k_vals:
            summary[f"Title_Recall@{k}"] = round(float(np.mean(metrics[k]["recall"])), 4) if metrics[k]["recall"] else 0.0
            summary[f"Title_Precision@{k}"] = round(float(np.mean(metrics[k]["precision"])), 4) if metrics[k]["precision"] else 0.0
        out_path = ensure_output_dir() / f"retrieval_quality_{label}.json"
        out_path.write_text(json.dumps({"n_matched": matched, **summary}, indent=2))
        print(f"✓ Retrieval quality results saved to {out_path}")
        overall_results[label] = summary
    return overall_results

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    print("=== OpenAI Thesis Gap Evaluation ===")
    msmarco = run_msmarco_evaluation_openai()
    # Run RAGAs for each system separately
    systems = ["system_a", "system_b"]
    ragas_results = {}
    for sys in systems:
        ragas_results[sys] = run_ragas_evaluation_openai(sys)
    retrieval = run_retrieval_quality_analysis_openai()
    print("\n=== Summary ===")
    print(f"MS‑MARCO: {'✓' if msmarco else '✗'}")
    for sys, res in ragas_results.items():
        print(f"RAGAs ({sys}): {'✓' if res else '✗'}")
    print(f"Retrieval Quality: {'✓' if retrieval else '✗'}")
    print("All OpenAI results are stored in `results/gpt-4o-mini_results/`.")
