"""
system_a.py — Standalone LLM with Chain-of-Thought Prompting
=============================================================
This is System A: the standalone LLM baseline.
No retrieval. Uses parametric knowledge only with CoT prompting.

Supports:
  - GPT-4o-mini (paid, ~$6 per 1000 questions)
  - Google Gemini Flash via API (GEMINI_API_KEY; default model from GEMINI_MODEL)
  - Llama 3.1-8B-Instruct via Ollama (FREE, runs locally)
  - HuggingFace Llama 3.1-8B-Instruct (FREE, needs ~16GB RAM or GPU)

Usage:
  python system_a.py --model ollama --benchmark hotpotqa --limit 50
"""

import os
import json
import time
import argparse
from pathlib import Path

# ── MODEL BACKEND SELECTION ───────────────────────────────────────────────────
# Choose ONE of these three options in your .env or environment:
#
#   MODEL_BACKEND=ollama         → FREE: Llama 3.1 via Ollama (recommended)
#   MODEL_BACKEND=huggingface    → FREE: Llama 3.1 via HuggingFace (needs GPU)
#   MODEL_BACKEND=openai         → PAID: GPT-4o-mini
#   MODEL_BACKEND=gemini         → PAID/free-tier: Google Gemini Flash (API key)
#       Set GEMINI_API_KEY (or GOOGLE_API_KEY). Optional: GEMINI_MODEL (default gemini-2.5-flash).
#
MODEL_BACKEND = os.environ.get("MODEL_BACKEND", "ollama")  # default = free

# ── COT PROMPT TEMPLATES ─────────────────────────────────────────────────────
# These few-shot examples teach the model to reason step by step
# before giving a final answer. Critical for System A performance.

HOTPOT_COT_PROMPT = """\
Answer the following multi-hop question by reasoning step by step.
After your reasoning, write your final answer on a new line starting with "Answer:".

Example 1:
Question: Which magazine was started first, Arthur's Magazine or First for Women?
Reasoning: Arthur's Magazine was started in 1844. First for Women was started in 1989. 1844 is earlier than 1989.
Answer: Arthur's Magazine

Example 2:
Question: The director of the romantic comedy "Big" was born in what city?
Reasoning: The director of "Big" is Penny Marshall. Penny Marshall was born in The Bronx, New York City.
Answer: The Bronx

Example 3:
Question: Were Scott Derrickson and Ed Wood of the same nationality?
Reasoning: Scott Derrickson is American. Ed Wood was American. They share the same nationality.
Answer: Yes

Example 4:
Question: What government position was held by the woman who portrayed Corliss Archer?
Reasoning: Corliss Archer was portrayed by Shirley Temple. Shirley Temple later became U.S. Ambassador to Ghana and Chief of Protocol.
Answer: Chief of Protocol of the United States

Now answer this question:
Question: {question}
Reasoning:"""

NQ_COT_PROMPT = """\
Answer the following question concisely and accurately.
Think through your answer step by step, then give the answer.

Example 1:
Question: who got the first nobel prize in physics?
Reasoning: The Nobel Prize in Physics was first awarded in 1901. The recipient was Wilhelm Röntgen for his discovery of X-rays.
Answer: Wilhelm Röntgen

Example 2:
Question: when did england last qualify for the world cup?
Reasoning: England is one of the founding members of FIFA and qualified for the 2018 FIFA World Cup in Russia.
Answer: 2018

Now answer this question:
Question: {question}
Reasoning:"""


def extract_answer_from_response(response_text: str) -> str:
    """
    Extract the final answer from a CoT response.
    Looks for the last 'Answer:' line. Falls back to last non-empty line.
    """
    lines = response_text.strip().split("\n")
    # Search from end for "Answer:" line
    for line in reversed(lines):
        line = line.strip()
        if line.lower().startswith("answer:"):
            answer = line[len("answer:"):].strip()
            if answer:
                return answer
    # Fallback: return last non-empty line
    for line in reversed(lines):
        if line.strip():
            return line.strip()
    return response_text.strip()


# ── OLLAMA BACKEND (FREE) ─────────────────────────────────────────────────────
def call_ollama(prompt: str, model: str = "llama3.1:8b") -> str:
    """
    Call Llama 3.1 via Ollama (completely free, runs locally).
    
    Setup (one-time):
      1. Install Ollama: https://ollama.com/download
      2. Run: ollama pull llama3.1:8b
      3. Start: ollama serve (default API: 127.0.0.1:11434; override with OLLAMA_BASE_URL)
    """
    import urllib.request
    import urllib.error

    # Use 127.0.0.1 (not "localhost"): on many systems localhost resolves to ::1
    # first while Ollama listens on IPv4 only, which looks like "Ollama not running".
    base = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 256,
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
        with urllib.request.urlopen(req, timeout=120) as response:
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


# ── HUGGINGFACE BACKEND (FREE, NEEDS GPU) ────────────────────────────────────
def call_huggingface(prompt: str, tokenizer=None, model=None) -> str:
    """
    Call Llama 3.1-8B-Instruct via HuggingFace Transformers.
    Requires ~16GB GPU VRAM or can use 4-bit quantisation.
    
    First call is slow (loads model). Subsequent calls are fast.
    """
    import torch
    
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=1.0,   # Must be 1.0 when do_sample=False
            do_sample=False,   # Greedy decoding = deterministic
            pad_token_id=tokenizer.eos_token_id
        )

    # Decode only the new tokens (not the prompt)
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def load_huggingface_model(model_name: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"):
    """Load the HuggingFace model. Call once, reuse many times."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch

    print(f"Loading {model_name} from HuggingFace...")
    print("This takes 3-5 minutes the first time and requires ~16GB RAM or GPU...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Try GPU first, fall back to CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
    else:
        # 4-bit quantisation for CPU — slower but uses less RAM
        try:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(load_in_4bit=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                device_map="auto"
            )
            print("Loaded with 4-bit quantisation")
        except ImportError:
            model = AutoModelForCausalLM.from_pretrained(model_name)
            model.eval()

    return tokenizer, model


# ── OPENAI BACKEND (PAID) ────────────────────────────────────────────────────
def call_openai(prompt: str, model: str = "gpt-4o-mini") -> str:
    """Call OpenAI GPT-4o-mini. Costs ~$0.006 per 1000 questions."""
    import openai
    client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a precise question answering assistant. "
                           "Always reason step by step before giving your final answer. "
                           "Keep answers concise — entity names or short phrases only."
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        max_tokens=256
    )
    return response.choices[0].message.content.strip()


# ── GEMINI BACKEND (Google AI / Gemini API) ─────────────────────────────────
def call_gemini(prompt: str, model: str | None = None) -> str:
    """
    Call Google Gemini (Flash family). Requires: pip install google-genai

    Environment:
      GEMINI_API_KEY or GOOGLE_API_KEY — required
      GEMINI_MODEL — optional, default gemini-2.5-flash (override e.g. gemini-3-flash-preview)
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError as e:
        raise ImportError(
            "Gemini backend requires the Google Gen AI SDK: pip install google-genai"
        ) from e

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Set GEMINI_API_KEY (or GOOGLE_API_KEY) for Gemini backend. "
            "Create a key at https://aistudio.google.com/app/apikey"
        )

    model_name = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    client = genai.Client(api_key=api_key)

    config = types.GenerateContentConfig(
        temperature=0,
        max_output_tokens=256,
        system_instruction=(
            "You are a precise question answering assistant. "
            "Always reason step by step before giving your final answer. "
            "Keep answers concise — entity names or short phrases only."
        ),
    )

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=config,
    )
    text = getattr(response, "text", None) or ""
    if not text.strip() and getattr(response, "candidates", None):
        # Fallback if .text is empty (safety blocks, etc.)
        parts = []
        for c in response.candidates:
            content = getattr(c, "content", None)
            if content and getattr(content, "parts", None):
                for p in content.parts:
                    t = getattr(p, "text", None)
                    if t:
                        parts.append(t)
        text = "\n".join(parts)
    return text.strip()


# ── MAIN RUN FUNCTION ─────────────────────────────────────────────────────────
class SystemA:
    def __init__(self, backend: str = MODEL_BACKEND):
        self.backend = backend
        self._hf_tokenizer = None
        self._hf_model = None

        if backend == "huggingface":
            self._hf_tokenizer, self._hf_model = load_huggingface_model()
        elif backend == "ollama":
            print("Using Ollama backend (free). Make sure: ollama serve")
        elif backend == "openai":
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("Set OPENAI_API_KEY environment variable for OpenAI backend")
            print("Using OpenAI GPT-4o-mini backend (~$6 per 1000 questions)")
        elif backend == "gemini":
            if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                raise ValueError(
                    "Set GEMINI_API_KEY (or GOOGLE_API_KEY) for Gemini backend"
                )
            mid = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
            print(f"Using Google Gemini backend (model={mid}). pip install google-genai")
        else:
            raise ValueError(
                f"Unknown backend: {backend}. Choose: ollama, huggingface, openai, gemini"
            )

    def run_single(self, question: str, benchmark: str = "hotpotqa") -> dict:
        """Run System A on one question. Returns result dict."""
        template = HOTPOT_COT_PROMPT if benchmark == "hotpotqa" else NQ_COT_PROMPT
        prompt = template.format(question=question)

        start_time = time.time()

        if self.backend == "ollama":
            raw_response = call_ollama(prompt)
        elif self.backend == "huggingface":
            raw_response = call_huggingface(prompt, self._hf_tokenizer, self._hf_model)
        elif self.backend == "openai":
            raw_response = call_openai(prompt)
        elif self.backend == "gemini":
            raw_response = call_gemini(prompt)

        latency_ms = (time.time() - start_time) * 1000

        predicted_answer = extract_answer_from_response(raw_response)

        return {
            "question": question,
            "predicted_answer": predicted_answer,
            "full_reasoning": raw_response,
            "latency_ms": latency_ms,
            "backend": self.backend,
            "system": "A",
            "benchmark": benchmark
        }

    def run_batch(self, questions: list, benchmark: str = "hotpotqa",
                  cache_file: str = "cache/system_a_cache.json") -> list:
        """
        Run System A on a list of questions.
        Caches every response immediately to avoid data loss.
        """
        Path("cache").mkdir(exist_ok=True)
        Path("results").mkdir(exist_ok=True)

        # Load existing cache
        cache = {}
        if Path(cache_file).exists():
            with open(cache_file, "r") as f:
                cache = json.load(f)
            print(f"Loaded {len(cache)} cached responses from {cache_file}")

        results = []
        skipped = 0

        for i, question in enumerate(questions):
            # Cache key includes benchmark to avoid cross-contamination
            cache_key = f"{benchmark}::{question}"

            if cache_key in cache:
                results.append(cache[cache_key])
                skipped += 1
                continue

            # Progress reporting
            if i % 50 == 0:
                print(f"System A [{self.backend}] | {benchmark} | "
                      f"{i}/{len(questions)} | cache hits: {skipped}")

            try:
                result = self.run_single(question, benchmark)
                cache[cache_key] = result
                results.append(result)

                # Save cache every 25 new responses
                if (i - skipped) % 25 == 0:
                    with open(cache_file, "w") as f:
                        json.dump(cache, f, indent=2)

            except Exception as e:
                print(f"  ERROR on question {i}: {e}")
                # Save error placeholder so we can resume
                error_result = {
                    "question": question,
                    "predicted_answer": "",
                    "full_reasoning": f"ERROR: {str(e)}",
                    "latency_ms": 0,
                    "backend": self.backend,
                    "system": "A",
                    "benchmark": benchmark,
                    "error": True
                }
                results.append(error_result)
                time.sleep(2)  # Brief pause on error

        # Final cache save
        with open(cache_file, "w") as f:
            json.dump(cache, f, indent=2)

        print(f"System A complete: {len(results)} results ({skipped} from cache)")
        return results


# ── CLI ENTRY POINT ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run System A — Standalone CoT")
    parser.add_argument("--model", default="ollama",
                        choices=["ollama", "huggingface", "openai", "gemini"],
                        help="Model backend to use")
    parser.add_argument("--benchmark", default="hotpotqa",
                        choices=["hotpotqa", "nq"],
                        help="Which benchmark to run")
    parser.add_argument("--limit", type=int, default=10,
                        help="Number of questions (default 10 for smoke test)")
    args = parser.parse_args()

    # Load sample questions
    from datasets import load_from_disk
    if args.benchmark == "hotpotqa":
        data = load_from_disk("data/hotpotqa_dev")
        questions = [item["question"] for item in data.select(range(args.limit))]
        answers = [item["answer"] for item in data.select(range(args.limit))]
    else:
        data = load_from_disk("data/nq_validation")
        questions = [item["question"] for item in data.select(range(args.limit))]
        answers = [item["answer"][0] if isinstance(item["answer"], list)
                   else item["answer"] for item in data.select(range(args.limit))]

    print(f"Running System A | backend={args.model} | benchmark={args.benchmark} | n={args.limit}")
    sys_a = SystemA(backend=args.model)
    results = sys_a.run_batch(questions, benchmark=args.benchmark)

    # Quick accuracy check
    from evaluation import compute_em, compute_f1
    em_scores = [compute_em(r["predicted_answer"], a) for r, a in zip(results, answers)]
    f1_scores = [compute_f1(r["predicted_answer"], a) for r, a in zip(results, answers)]

    print(f"\nResults ({args.limit} questions):")
    print(f"  EM:  {sum(em_scores)/len(em_scores):.4f}")
    print(f"  F1:  {sum(f1_scores)/len(f1_scores):.4f}")

    for r, a in zip(results[:5], answers[:5]):
        print(f"\n  Q: {r['question'][:70]}")
        print(f"  Gold:  {a}")
        print(f"  Pred:  {r['predicted_answer']}")
        print(f"  EM={compute_em(r['predicted_answer'], a)}")
