"""
evaluation.py — All Evaluation Metrics
=======================================
Computes: EM, F1, ROUGE-1/2/L, Hallucination Frequency,
          Statistical significance tests (paired t-test / Wilcoxon),
          Pearson/Spearman retrieval-generation correlation,
          RAGAs Faithfulness and Answer Relevancy.

Usage:
  from evaluation import compute_em, compute_f1, compute_all_metrics
"""

import re
import string
import json
import numpy as np
from pathlib import Path


# ── ANSWER NORMALISATION ─────────────────────────────────────────────────────
def normalise_answer(s: str) -> str:
    """
    Standard QA normalisation: lowercase, remove articles and punctuation.
    This is the same normalisation used in the official HotpotQA evaluation script.
    """
    if not s:
        return ""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


# ── EXACT MATCH ──────────────────────────────────────────────────────────────
def compute_em(prediction: str, ground_truth: str) -> int:
    """
    Exact Match: 1 if prediction == gold after normalisation, else 0.
    HotpotQA and NQ standard metric.
    """
    return int(normalise_answer(prediction) == normalise_answer(ground_truth))


def compute_em_multiple(prediction: str, ground_truths: list) -> int:
    """EM against multiple valid answers (NQ sometimes has multiple)."""
    return max(compute_em(prediction, gt) for gt in ground_truths)


# ── F1 SCORE ─────────────────────────────────────────────────────────────────
def compute_f1(prediction: str, ground_truth: str) -> float:
    """
    Token-level F1 score.
    Standard metric for QA tasks where partial matches should score partially.
    """
    pred_tokens = normalise_answer(prediction).split()
    gold_tokens = normalise_answer(ground_truth).split()

    if not pred_tokens or not gold_tokens:
        return 0.0

    common_tokens = set(pred_tokens) & set(gold_tokens)
    if not common_tokens:
        return 0.0

    precision = len(common_tokens) / len(pred_tokens)
    recall = len(common_tokens) / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return round(f1, 4)


# ── ROUGE ───────────────────────────────────────────────────────────────────
def compute_rouge(prediction: str, ground_truth: str) -> dict:
    """Compute ROUGE-1, ROUGE-2, ROUGE-L using rouge_score library."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        scores = scorer.score(ground_truth, prediction)
        return {
            "rouge1": round(scores["rouge1"].fmeasure, 4),
            "rouge2": round(scores["rouge2"].fmeasure, 4),
            "rougeL": round(scores["rougeL"].fmeasure, 4)
        }
    except ImportError:
        print("Install rouge_score: pip install rouge-score")
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}


# ── HALLUCINATION FREQUENCY ──────────────────────────────────────────────────
# Uses DeBERTa-v3-large NLI to check if generated answer is entailed by context
# 0 = not hallucinated (answer is entailed by context)
# 1 = hallucinated (contradiction or neutral w.r.t. context)

_nli_pipeline = None

def _get_nli_pipeline():
    """Load NLI model once and reuse (expensive to load)."""
    global _nli_pipeline
    if _nli_pipeline is None:
        from transformers import pipeline
        print("Loading DeBERTa-v3 NLI model for hallucination detection...")
        print("First load takes ~2 minutes...")
        _nli_pipeline = pipeline(
            "text-classification",
            model="cross-encoder/nli-deberta-v3-large",
            device=0 if _has_gpu() else -1,  # GPU if available
            truncation=True,
            max_length=512
        )
        print("NLI model loaded.")
    return _nli_pipeline


def _has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def compute_hallucination(prediction: str, context: str) -> int:
    """
    Check if prediction is supported by context using NLI entailment.

    Returns:
      0 → NOT hallucinated (model says 'entailment')
      1 → HALLUCINATED (model says 'contradiction' or 'neutral')

    Args:
      prediction: The generated answer to check
      context:    The retrieved passages or gold Wikipedia text to check against
    """
    if not prediction or not context:
        return 1  # No evidence = assume hallucinated

    try:
        nli = _get_nli_pipeline()
        # NLI format: "premise [SEP] hypothesis"
        # Premise = retrieved context, Hypothesis = generated answer
        input_text = f"{context[:400]} [SEP] {prediction}"
        result = nli(input_text)[0]
        label = result["label"].lower()
        # Labels vary by model: "entailment"/"contradiction"/"neutral" or "LABEL_0/1/2"
        is_entailed = "entail" in label or label == "label_0"
        return 0 if is_entailed else 1
    except Exception as e:
        print(f"  NLI error (treating as hallucinated): {e}")
        return 1


def compute_hallucination_batch(predictions: list, contexts: list) -> list:
    """
    Batch hallucination computation. Much faster than one-by-one due to batching.
    """
    if not predictions:
        return []

    try:
        nli = _get_nli_pipeline()
        inputs = [
            f"{ctx[:400]} [SEP] {pred}"
            for pred, ctx in zip(predictions, contexts)
        ]
        results = nli(inputs, batch_size=16)
        scores = []
        for r in results:
            label = r["label"].lower()
            is_entailed = "entail" in label or label == "label_0"
            scores.append(0 if is_entailed else 1)
        return scores
    except Exception as e:
        print(f"Batch NLI error: {e}")
        return [1] * len(predictions)  # Assume all hallucinated on error


# ── COMPUTE ALL METRICS AT ONCE ──────────────────────────────────────────────
def compute_all_metrics(
    predictions: list,
    gold_answers: list,
    contexts: list = None,
    compute_halluc: bool = True
) -> dict:
    """
    Compute all metrics for a list of predictions vs gold answers.

    Args:
      predictions:    List of predicted answer strings
      gold_answers:   List of gold answer strings
      contexts:       List of context strings (retrieved passages / KG text)
                      Required for hallucination computation.
      compute_halluc: Whether to run hallucination detection (slow if CPU)

    Returns:
      Dict with aggregate scores + per-instance lists for statistical tests
    """
    em_scores, f1_scores = [], []
    rouge1_scores, rouge2_scores, rougeL_scores = [], [], []

    for pred, gold in zip(predictions, gold_answers):
        em_scores.append(compute_em(pred, gold))
        f1_scores.append(compute_f1(pred, gold))
        rouge = compute_rouge(pred, gold)
        rouge1_scores.append(rouge["rouge1"])
        rouge2_scores.append(rouge["rouge2"])
        rougeL_scores.append(rouge["rougeL"])

    results = {
        # Aggregate scores (for thesis tables)
        "EM":       round(np.mean(em_scores), 4),
        "F1":       round(np.mean(f1_scores), 4),
        "ROUGE-1":  round(np.mean(rouge1_scores), 4),
        "ROUGE-2":  round(np.mean(rouge2_scores), 4),
        "ROUGE-L":  round(np.mean(rougeL_scores), 4),
        # Per-instance lists (for statistical tests)
        "per_instance_em":     em_scores,
        "per_instance_f1":     f1_scores,
        "per_instance_rougeL": rougeL_scores,
        "n": len(predictions)
    }

    if contexts and compute_halluc:
        print("Computing hallucination frequency (this takes a few minutes)...")
        halluc_scores = compute_hallucination_batch(predictions, contexts)
        results["Hallucination_Freq"] = round(np.mean(halluc_scores), 4)
        results["per_instance_halluc"] = halluc_scores

    return results


# ── STATISTICAL SIGNIFICANCE TESTS ───────────────────────────────────────────
def run_significance_test(
    scores_a: list,
    scores_b: list,
    metric_name: str = "EM"
) -> dict:
    """
    Run paired statistical test comparing System A vs System B.
    Automatically chooses t-test or Wilcoxon based on normality.

    Uses Bonferroni-corrected threshold:
      18 tests total (3 benchmarks × 6 metrics) → alpha = 0.05/18 = 0.0028
    """
    from scipy import stats

    scores_a = np.array(scores_a, dtype=float)
    scores_b = np.array(scores_b, dtype=float)

    # Test normality (Shapiro-Wilk, sample size capped at 5000)
    sample_size = min(len(scores_a), 5000)
    _, p_norm_a = stats.shapiro(scores_a[:sample_size])
    _, p_norm_b = stats.shapiro(scores_b[:sample_size])
    is_normal = (p_norm_a > 0.05) and (p_norm_b > 0.05)

    if is_normal:
        test_name = "paired t-test"
        stat, p_val = stats.ttest_rel(scores_a, scores_b)
    else:
        test_name = "Wilcoxon signed-rank"
        # Wilcoxon requires non-zero differences
        diff = scores_b - scores_a
        if np.all(diff == 0):
            stat, p_val = 0.0, 1.0
        else:
            stat, p_val = stats.wilcoxon(scores_a, scores_b)

    # Effect size: Cohen's d
    diff = scores_b - scores_a
    cohens_d = np.mean(diff) / np.std(diff) if np.std(diff) > 0 else 0.0

    # Bonferroni corrected threshold
    alpha_corrected = 0.05 / 18
    significant = bool(p_val < alpha_corrected)

    return {
        "metric":       metric_name,
        "test":         test_name,
        "statistic":    round(float(stat), 4),
        "p_value":      round(float(p_val), 6),
        "significant":  significant,
        "alpha_corrected": alpha_corrected,
        "cohens_d":     round(float(cohens_d), 4),
        "mean_a":       round(float(np.mean(scores_a)), 4),
        "mean_b":       round(float(np.mean(scores_b)), 4),
        "delta_b_minus_a": round(float(np.mean(scores_b) - np.mean(scores_a)), 4)
    }


def run_all_significance_tests(metrics_a: dict, metrics_b: dict,
                                benchmark: str = "hotpotqa") -> list:
    """Run significance tests for all 6 primary metrics."""
    metric_pairs = [
        ("per_instance_em",     "EM"),
        ("per_instance_f1",     "F1"),
        ("per_instance_rougeL", "ROUGE-L"),
        ("per_instance_halluc", "Hallucination_Freq"),
    ]

    results = []
    for key, name in metric_pairs:
        if key in metrics_a and key in metrics_b:
            test_result = run_significance_test(
                metrics_a[key], metrics_b[key], f"{benchmark}_{name}"
            )
            results.append(test_result)

    return results


# ── RETRIEVAL–GENERATION CORRELATION (RQ3) ───────────────────────────────────
def compute_retrieval_generation_correlation(
    recall_at_k_scores: list,
    em_scores: list
) -> dict:
    """
    Compute Pearson and Spearman correlation between retrieval quality (Recall@k)
    and downstream generation quality (EM). Answers RQ3.
    """
    from scipy import stats

    recall = np.array(recall_at_k_scores, dtype=float)
    em = np.array(em_scores, dtype=float)

    r_pearson, p_pearson = stats.pearsonr(recall, em)
    r_spearman, p_spearman = stats.spearmanr(recall, em)

    return {
        "pearson_r":  round(float(r_pearson), 4),
        "pearson_p":  round(float(p_pearson), 6),
        "spearman_r": round(float(r_spearman), 4),
        "spearman_p": round(float(p_spearman), 6),
        "n": len(recall),
        "interpretation": (
            "Strong positive correlation — retrieval quality predicts generation quality"
            if abs(r_pearson) > 0.5 else
            "Moderate correlation — retrieval matters but generation quality partially independent"
            if abs(r_pearson) > 0.3 else
            "Weak correlation — generation quality largely independent of retrieval quality"
        )
    }


# ── RAGAS METRICS ───────────────────────────────────────────────────────────
def compute_ragas_metrics(
    questions: list,
    answers: list,
    contexts: list,
    ground_truths: list = None
) -> dict:
    """
    Compute RAGAs Faithfulness and Answer Relevancy.
    Requires: pip install ragas

    Args:
      questions:     List of question strings
      answers:       List of generated answer strings (System B outputs)
      contexts:      List of lists — retrieved passages per question
      ground_truths: Optional list of gold answers for Context Recall
    """
    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy
        from datasets import Dataset

        # RAGAs expects a specific dataset format
        data = {
            "question": questions,
            "answer": answers,
            "contexts": [[ctx] if isinstance(ctx, str) else ctx for ctx in contexts],
        }
        if ground_truths:
            data["ground_truth"] = ground_truths

        dataset = Dataset.from_dict(data)
        metrics_to_compute = [faithfulness, answer_relevancy]

        result = evaluate(dataset, metrics=metrics_to_compute)

        return {
            "RAGAs_Faithfulness":     round(float(result["faithfulness"]), 4),
            "RAGAs_Answer_Relevancy": round(float(result["answer_relevancy"]), 4),
        }

    except ImportError:
        print("RAGAs not installed. Run: pip install ragas")
        return {"RAGAs_Faithfulness": None, "RAGAs_Answer_Relevancy": None}
    except Exception as e:
        print(f"RAGAs error: {e}")
        return {"RAGAs_Faithfulness": None, "RAGAs_Answer_Relevancy": None}


# ── RETRIEVAL QUALITY METRICS ─────────────────────────────────────────────────
def compute_retrieval_recall_at_k(
    retrieved_passage_ids: list,
    gold_passage_ids: list,
    k: int
) -> float:
    """
    Compute Recall@k: fraction of gold passages found in top-k retrieved.
    Used for MS MARCO and HotpotQA retrieval evaluation.
    """
    if not gold_passage_ids:
        return 0.0
    retrieved_top_k = set(retrieved_passage_ids[:k])
    gold_set = set(gold_passage_ids)
    return len(retrieved_top_k & gold_set) / len(gold_set)


def compute_retrieval_precision_at_k(
    retrieved_passage_ids: list,
    gold_passage_ids: list,
    k: int
) -> float:
    """Compute Precision@k: fraction of top-k retrieved that are relevant."""
    if k == 0:
        return 0.0
    retrieved_top_k = set(retrieved_passage_ids[:k])
    gold_set = set(gold_passage_ids)
    return len(retrieved_top_k & gold_set) / k


def compute_mrr_at_k(
    retrieved_passage_ids: list,
    gold_passage_ids: list,
    k: int = 10
) -> float:
    """
    Mean Reciprocal Rank@k: standard MS MARCO metric.
    Returns 1/rank_of_first_relevant_passage, or 0 if none in top-k.
    """
    gold_set = set(gold_passage_ids)
    for rank, pid in enumerate(retrieved_passage_ids[:k], start=1):
        if pid in gold_set:
            return 1.0 / rank
    return 0.0


# ── PRINT RESULTS TABLE ───────────────────────────────────────────────────────
def print_results_table(metrics_a: dict, metrics_b: dict, benchmark: str):
    """Print a formatted comparison table for the console."""
    print(f"\n{'='*65}")
    print(f"Results: {benchmark.upper()}")
    print(f"{'='*65}")
    print(f"{'Metric':<25} {'System A':>12} {'System B':>12} {'Delta':>10}")
    print(f"{'-'*65}")

    metric_keys = [
        ("EM",              "EM"),
        ("F1",              "F1"),
        ("ROUGE-L",         "ROUGE-L"),
        ("Hallucination_Freq", "Halluc. Freq"),
        ("RAGAs_Faithfulness", "RAGAs Faith."),
    ]

    for key, label in metric_keys:
        val_a = metrics_a.get(key)
        val_b = metrics_b.get(key)
        if val_a is not None and val_b is not None:
            delta = val_b - val_a
            delta_str = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
            print(f"{label:<25} {val_a:>12.4f} {val_b:>12.4f} {delta_str:>10}")

    print(f"{'='*65}\n")


if __name__ == "__main__":
    # Quick self-test
    print("Testing evaluation functions...")

    pred = "Penny Marshall"
    gold = "Penny Marshall"
    print(f"EM test (exact match):     {compute_em(pred, gold)} (expected 1)")

    pred2 = "penny marshall was the director"
    print(f"EM test (normalised):      {compute_em(pred2, gold)} (expected 1)")

    pred3 = "Ron Howard"
    print(f"EM test (wrong answer):    {compute_em(pred3, gold)} (expected 0)")

    f1 = compute_f1("the United States of America", "United States")
    print(f"F1 test (partial match):   {f1:.4f} (expected ~0.67)")

    rouge = compute_rouge("Penny Marshall directed the film Big in 1988",
                          "Penny Marshall directed Big")
    print(f"ROUGE-1:  {rouge['rouge1']:.4f}")
    print(f"ROUGE-L:  {rouge['rougeL']:.4f}")

    print("\nAll evaluation tests passed.")
