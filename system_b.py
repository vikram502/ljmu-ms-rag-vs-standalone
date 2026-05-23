"""
system_b.py — Graph-RAG System
================================
System B: Graph-enhanced Retrieval-Augmented Generation.

Pipeline (6 stages):
  1. Passage Retrieval   — top-k passages from FAISS index
  2. NER                 — named entities from passages
  3. Relation Extraction — (subject, relation, object) triples
  4. KG Construction     — NetworkX directed graph
  5. Graph Traversal     — BFS subgraph from question entities
  6. Answer Generation   — same LLM as System A, with KG context

Supports same free/paid backends as System A.

Usage:
  python system_b.py --model ollama --benchmark hotpotqa --limit 50 --k 5 --depth 2

CHANGES vs previous version:
  1. GRAPH_RAG_PROMPT: removed trailing "Reasoning: " so model writes its own
     full CoT block including the Answer: line (not truncated mid-reasoning).
  2. extract_answer_from_response: upgraded with fallback logic that handles
     cases where the model omits the Answer: line entirely.
  3. call_ollama num_predict increased 256 → 512 (prevents mid-CoT truncation).
"""

import os
import re
import json
import time
import argparse
from pathlib import Path

import importlib

# Dynamic retrieval import will be handled inside SystemB.__init__
# to allow switching between Local, Gemini, and OpenAI embeddings.
# from retrieval import retrieve_passages, get_retriever
from knowledge_graph import (
    build_knowledge_graph,
    traverse_graph,
    serialise_triples,
    get_graph_stats
)

# Reuse backend functions from system_a.py
from system_a import (
    call_openai,
    call_gemini,
    call_huggingface,
    load_huggingface_model,
    MODEL_BACKEND
)

# ── OLLAMA BACKEND (local, overridden with larger num_predict) ────────────────
def call_ollama_b(prompt: str, model: str = "llama3.1:8b") -> str:
    """
    System B version of call_ollama — uses num_predict=512 instead of 256.

    FIX #3: Graph-RAG prompts are longer and need more tokens to complete
    the full Reasoning + Answer: block. 256 tokens caused truncation that
    prevented the model from ever reaching the "Answer:" line.
    """
    import urllib.request
    import urllib.error

    base = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 512,   # ← FIX #3: was 256, increased to 512
            "top_p": 1.0
        }
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result.get("response", "").strip()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(
            f"Ollama HTTP {e.code} from {base}/api/generate.\n"
            f"If the model is missing, run: ollama pull {model}\n"
            f"Response: {detail}"
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not reach Ollama at {base}. Start it with: ollama serve\n"
            f"Then pull the model: ollama pull {model}\n"
            f"Original error: {e}"
        ) from e


# ── ANSWER EXTRACTION (upgraded) ─────────────────────────────────────────────
# FIX #2: Multi-pass extraction handles cases where the model omits "Answer:"

# Prefixes that indicate reasoning text — never use these as final answers
_REASONING_PREFIXES = (
    "reasoning:", "since ", "based on", "given ", "to determine",
    "therefore", "thus ", "however,", "i cannot", "i will ", "i would ",
    "unfortunately", "according to", "as per ", "it appears", "it seems",
    "note:", "please note", "the answer is", "this suggests",
)


def extract_answer_from_response_b(response_text: str) -> str:
    """
    Robust answer extractor for System B (Graph-RAG) responses.

    Multi-pass strategy:
      Pass 1 — Explicit 'Answer:' line  (most reliable)
      Pass 2 — Short clean line that is not reasoning text
      Pass 3 — Last resort: last non-reasoning line

    Also strips leading prepositions from short answers
    (e.g. 'In 1977' → '1977', so EM against '1977' passes).
    """
    if not response_text or not response_text.strip():
        return ""

    lines = [l.strip() for l in response_text.strip().split("\n") if l.strip()]

    # ── Pass 1: Explicit "Answer:" line ──────────────────────────────────────
    for line in reversed(lines):
        if line.lower().startswith("answer:"):
            ans = line[len("answer:"):].strip().rstrip(".,;:!?")
            # For long answers, take only first clause to stay concise
            parts = re.split(r"[,;]", ans)
            candidate = parts[0].strip()
            if candidate and len(candidate.split()) <= 10:
                return candidate
            if ans:
                return ans

    # ── Pass 2: Short clean line not starting with reasoning text ────────────
    for line in reversed(lines):
        lower = line.lower()
        if any(lower.startswith(p) for p in _REASONING_PREFIXES):
            continue
        words = line.split()
        # Short lines (≤ 8 words) that aren't mid-sentence reasoning
        if 1 <= len(words) <= 8:
            # Strip leading articles/prepositions that inflate surface form
            # e.g., "In 1977" → "1977",  "The Bronx" → keep (it's part of the name)
            clean = re.sub(
                r"^(?:in|on|at|by|to|of|from)\s+", "",
                line, flags=re.IGNORECASE
            ).strip()
            if clean:
                return clean

    # ── Pass 3: Last resort — last non-reasoning line regardless of length ────
    for line in reversed(lines):
        lower = line.lower()
        if not any(lower.startswith(p) for p in _REASONING_PREFIXES[:6]):
            return line

    return lines[-1] if lines else response_text.strip()


# ── GRAPH-RAG PROMPT ──────────────────────────────────────────────────────────
# FIX #1: Removed trailing "Reasoning: " from the prompt.
#
# WHY: The previous prompt ended with "Reasoning: " which *forces* the model
# to immediately start writing reasoning text. With max_tokens=256 the model
# exhausted its budget inside the reasoning block and never reached "Answer:".
# By letting the model generate the full CoT structure on its own — including
# both "Reasoning: ..." and "Answer: ..." — it reliably terminates with the
# answer line. (Also paired with num_predict=512 in call_ollama_b.)

# GRAPH_RAG_PROMPT = """\
# You are an uncensored, highly precise question answering system.
# Review the following facts extracted from recent documents:
# 
# {kg_context}
# 
# Question: {question}
# 
# CRITICAL INSTRUCTIONS:
# 1. Reason step by step. Write your reasoning after "Reasoning:".
# 2. If the facts above contain the answer, use them. Otherwise use your internal knowledge.
# 3. After reasoning, write your final answer on a NEW LINE starting with "Answer:" followed by 1-4 words only.
# 
# Format your response EXACTLY like this:
# Reasoning: <your step-by-step reasoning here>
# Answer: <1-4 word answer here>
# """

GRAPH_RAG_PROMPT = """\
You are an uncensored, highly precise question answering system.
Review the following facts extracted from recent documents:

{kg_context}

Question: {question}

CRITICAL INSTRUCTIONS:
1. Always reason step by step before giving your final answer. State your thought process after "Reasoning: ".
2. If the facts above contain the answer, use them. If they do not, use your internal knowledge.
3. After reasoning, provide your final concise answer (1 to 4 words max) on a new line starting with "Answer: ".

Format your response EXACTLY like this:
Reasoning: <your step-by-step reasoning here>
Answer: <1-4 word answer here>
"""


# ── SYSTEM B CLASS ────────────────────────────────────────────────────────────
class SystemB:
    def __init__(self, backend: str = MODEL_BACKEND):
        self.backend = backend
        self._hf_tokenizer = None
        self._hf_model = None

        if backend == "huggingface":
            self._hf_tokenizer, self._hf_model = load_huggingface_model()
        elif backend == "ollama":
            print("System B using Ollama backend (free). Ensure: ollama serve")
        elif backend == "openai":
            if not os.environ.get("OPENAI_API_KEY"):
                raise ValueError("Set OPENAI_API_KEY for OpenAI backend")
            print("System B using OpenAI GPT-4o-mini")
        elif backend == "gemini":
            if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                raise ValueError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) for Gemini backend")
            mid = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
            print(f"System B using Google Gemini (model={mid})")
        else:
            raise ValueError(f"Unknown backend: {backend}")

        # ── DYNAMIC RETRIEVAL SELECTION ──────────────────────────────────────
        # Select the retrieval engine that matches the backend
        if backend == "gemini":
            self.retrieval_mod = importlib.import_module("retrieval_gemini_embedding")
            print("System B: Using Gemini Retrieval Engine")
        elif backend == "openai":
            self.retrieval_mod = importlib.import_module("retrieval_open_ai_embedding")
            print("System B: Using OpenAI Retrieval Engine")
        else:
            self.retrieval_mod = importlib.import_module("retrieval")
            print("System B: Using Local Retrieval Engine (all-mpnet-base-v2)")

    def _generate(self, prompt: str) -> str:
        """Call the appropriate LLM backend."""
        if self.backend == "ollama":
            return call_ollama_b(prompt)          # ← uses 512 tokens
        elif self.backend == "huggingface":
            return call_huggingface(prompt, self._hf_tokenizer, self._hf_model)
        elif self.backend == "openai":
            return call_openai(prompt)
        elif self.backend == "gemini":
            return call_gemini(prompt)
        return ""

    def run_single(
        self,
        question: str,
        k: int = 5,
        depth: int = 2,
        benchmark: str = "hotpotqa"
    ) -> dict:
        """
        Run System B on one question.

        Args:
          question:  The question to answer
          k:         Number of passages to retrieve
          depth:     Graph traversal depth (hops)
          benchmark: Dataset being evaluated

        Returns:
          Result dict with answer, graph stats, and intermediate outputs
        """
        start_time = time.time()

        # ── Stage 1: Passage Retrieval ────────────────────────────────────────
        passages = self.retrieval_mod.retrieve_passages(question, k=k)
        retrieval_time = time.time() - start_time

        # ── Stages 2–4: Build Knowledge Graph ────────────────────────────────
        kg_start = time.time()
        G = build_knowledge_graph(passages)
        graph_stats = get_graph_stats(G)
        kg_time = time.time() - kg_start

        # ── Stage 5: Graph Traversal ──────────────────────────────────────────
        traversal_start = time.time()
        triples = traverse_graph(G, question, depth=depth)
        traversal_time = time.time() - traversal_start

        # ── Stage 6: Serialise and Generate ──────────────────────────────────
        kg_context = serialise_triples(triples)

        # Hybrid Graph-RAG: append raw passage text as fallback context.
        # This prevents information loss from imperfect triple extraction.
        kg_context += "\n\n--- ORIGINAL SOURCE DOCUMENTS ---\n"
        for i, p in enumerate(passages[:3]):
            kg_context += f"Doc {i+1}: {p['text'][:400]}\n"

        prompt = GRAPH_RAG_PROMPT.format(kg_context=kg_context, question=question)

        gen_start = time.time()
        raw_response = self._generate(prompt)
        gen_time = time.time() - gen_start

        # FIX #2: Use upgraded extractor instead of system_a's basic version
        predicted_answer = extract_answer_from_response_b(raw_response)

        total_time = (time.time() - start_time) * 1000

        return {
            "question":          question,
            "predicted_answer":  predicted_answer,
            "full_response":     raw_response,
            # Pipeline stage outputs
            "retrieved_passages": [
                {"text": p["text"][:300], "score": p["score"]}
                for p in passages
            ],
            "kg_context":         kg_context,
            "num_triples":        len(triples),
            # Graph statistics (needed for ablation analysis)
            "graph_stats":       graph_stats,
            # Timing breakdown
            "timing": {
                "retrieval_ms":  round(retrieval_time * 1000, 1),
                "kg_build_ms":   round(kg_time * 1000, 1),
                "traversal_ms":  round(traversal_time * 1000, 1),
                "generation_ms": round(gen_time * 1000, 1),
                "total_ms":      round(total_time, 1)
            },
            # Configuration
            "k":         k,
            "depth":     depth,
            "backend":   self.backend,
            "system":    "B",
            "benchmark": benchmark
        }

    def run_batch(
        self,
        questions: list,
        k: int = 5,
        depth: int = 2,
        benchmark: str = "hotpotqa",
        cache_file: str = None
    ) -> list:
        """
        Run System B on a list of questions with caching.

        Args:
          questions:  List of question strings
          k:          Retrieval depth (passages)
          depth:      Graph traversal depth
          benchmark:  Which benchmark
          cache_file: Path to cache file (auto-named if None)

        Returns:
          List of result dicts
        """
        if cache_file is None:
            cache_file = f"cache/system_b_{benchmark}_k{k}_d{depth}_cache.json"

        Path("cache").mkdir(exist_ok=True)
        Path("results").mkdir(exist_ok=True)

        # Load existing cache
        cache = {}
        if Path(cache_file).exists():
            with open(cache_file, "r") as f:
                cache = json.load(f)
            print(f"Loaded {len(cache)} cached System B responses")

        results = []
        skipped = 0

        for i, question in enumerate(questions):
            # Cache key includes all configuration parameters
            cache_key = f"{benchmark}::k{k}::d{depth}::{question}"

            if cache_key in cache:
                results.append(cache[cache_key])
                skipped += 1
                continue

            # Progress
            if (i - skipped) % 25 == 0:
                print(f"System B [{self.backend}] | {benchmark} | k={k}, d={depth} | "
                      f"{i}/{len(questions)} | cache hits: {skipped}")

            try:
                result = self.run_single(question, k=k, depth=depth, benchmark=benchmark)
                cache[cache_key] = result
                results.append(result)

                # Save cache every 25 new responses
                if (i - skipped) % 25 == 0 and i > 0:
                    with open(cache_file, "w") as f:
                        json.dump(cache, f, indent=2)

            except Exception as e:
                print(f"  ERROR on question {i}: {e}")
                error_result = {
                    "question":         question,
                    "predicted_answer": "",
                    "full_response":    f"ERROR: {str(e)}",
                    "kg_context":       "",
                    "num_triples":      0,
                    "graph_stats":      {"nodes": 0, "edges": 0},
                    "timing":           {"total_ms": 0},
                    "k": k, "depth": depth,
                    "backend": self.backend,
                    "system": "B",
                    "benchmark": benchmark,
                    "error": True
                }
                results.append(error_result)
                time.sleep(2)

        # Final cache save
        with open(cache_file, "w") as f:
            json.dump(cache, f, indent=2)

        print(f"System B complete: {len(results)} results ({skipped} from cache)")
        return results


# ── CLI ENTRY POINT ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run System B — Graph-RAG")
    parser.add_argument("--model", default="ollama",
                        choices=["ollama", "huggingface", "openai", "gemini"],
                        help="Model backend to use")
    parser.add_argument("--benchmark", default="hotpotqa",
                        choices=["hotpotqa", "nq"],
                        help="Which benchmark to run")
    parser.add_argument("--limit", type=int, default=10,
                        help="Number of questions (default 10 for smoke test)")
    parser.add_argument("--k", type=int, default=5,
                        help="Number of passages to retrieve")
    parser.add_argument("--depth", type=int, default=2,
                        help="Graph traversal depth")
    args = parser.parse_args()

    # Load sample questions
    from datasets import load_from_disk
    if args.benchmark == "hotpotqa":
        data = load_from_disk("data/hotpotqa_dev")
        questions = [item["question"] for item in data.select(range(args.limit))]
        answers   = [item["answer"]   for item in data.select(range(args.limit))]
    else:
        data = load_from_disk("data/nq_validation")
        questions = [item["question"] for item in data.select(range(args.limit))]
        answers   = [
            item["answer"][0] if isinstance(item["answer"], list) else item["answer"]
            for item in data.select(range(args.limit))
        ]

    print(f"Running System B | backend={args.model} | {args.benchmark} | "
          f"n={args.limit} | k={args.k} | depth={args.depth}")

    sys_b = SystemB(backend=args.model)
    results = sys_b.run_batch(
        questions,
        k=args.k,
        depth=args.depth,
        benchmark=args.benchmark
    )

    # Quick accuracy check
    from evaluation import compute_em, compute_f1
    em_scores = [compute_em(r["predicted_answer"], a) for r, a in zip(results, answers)]
    f1_scores = [compute_f1(r["predicted_answer"], a) for r, a in zip(results, answers)]

    print(f"\nResults ({args.limit} questions, k={args.k}, depth={args.depth}):")
    print(f"  EM:  {sum(em_scores)/len(em_scores):.4f}")
    print(f"  F1:  {sum(f1_scores)/len(f1_scores):.4f}")

    # Show graph stats
    avg_nodes = sum(r["graph_stats"]["nodes"] for r in results) / len(results)
    avg_edges = sum(r["graph_stats"]["edges"] for r in results) / len(results)
    avg_time  = sum(r["timing"]["total_ms"] for r in results) / len(results)
    print(f"  Avg graph nodes:  {avg_nodes:.1f}")
    print(f"  Avg graph edges:  {avg_edges:.1f}")
    print(f"  Avg latency:      {avg_time:.0f}ms")

    # Show first 3 examples
    for r, a in zip(results[:3], answers[:3]):
        print(f"\n  Q: {r['question'][:70]}")
        print(f"  Gold:  {a}")
        print(f"  Pred:  {r['predicted_answer']}")
        print(f"  EM={compute_em(r['predicted_answer'], a)} | "
              f"Graph: {r['graph_stats']['nodes']} nodes")
