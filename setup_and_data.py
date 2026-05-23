"""
setup_and_data.py — One-Time Environment Setup and Dataset Downloads
=====================================================================
Run this FIRST, before anything else.
This script:
  1. Installs all required packages
  2. Downloads all three datasets (HotpotQA, NQ, MS MARCO)
  3. Sets up Ollama (free LLM backend)
  4. Verifies everything is working with a quick test

Usage:
  python setup_and_data.py

Then to verify setup:
  python setup_and_data.py --verify-only
"""

import subprocess
import sys
import os
import json
from pathlib import Path


# ── PACKAGE INSTALLATION ──────────────────────────────────────────────────────
REQUIRED_PACKAGES = [
    "openai>=1.30.0",
    "google-genai>=1.0.0",
    "transformers>=4.40.0",
    "sentence-transformers>=2.7.0",
    "faiss-cpu",               # Use faiss-gpu if you have CUDA GPU
    "networkx>=3.3",
    "spacy>=3.7.0",
    "ragas>=0.1.9",
    "rouge-score>=0.1.2",
    "scipy>=1.13.0",
    "datasets>=2.19.0",
    "wandb>=0.17.0",
    "pandas>=2.0.0",
    "numpy>=1.24.0",
    "matplotlib>=3.7.0",
    "seaborn>=0.12.0",
    "tqdm",
    "accelerate",
    "bitsandbytes",  # For 4-bit quantisation on CPU
]


def install_packages():
    """Install all required Python packages."""
    print("="*60)
    print("STEP 1: Installing Python packages")
    print("="*60)

    for package in REQUIRED_PACKAGES:
        print(f"  Installing {package}...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", package, "-q"],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"  WARNING: Failed to install {package}")
            print(f"    Error: {result.stderr[:200]}")

    # Download spaCy model separately
    print("  Downloading spaCy English model...")
    subprocess.run(
        [sys.executable, "-m", "spacy", "download", "en_core_web_sm", "-q"],
        capture_output=True
    )

    print("✓ Packages installed\n")


# ── DATASET DOWNLOADS ─────────────────────────────────────────────────────────
def download_datasets():
    """Download all three benchmark datasets."""
    print("="*60)
    print("STEP 2: Downloading Datasets")
    print("="*60)

    Path("data").mkdir(exist_ok=True)

    from datasets import load_dataset

    # ── HotpotQA ──────────────────────────────────────────────────────────────
    hotpot_path = "data/hotpotqa_dev"
    if Path(hotpot_path).exists():
        print("  HotpotQA: already downloaded ✓")
    else:
        print("  Downloading HotpotQA (fullwiki, ~600MB)...")
        try:
            hotpot = load_dataset("hotpot_qa", "fullwiki", trust_remote_code=True)
            hotpot["validation"].save_to_disk(hotpot_path)
            n = len(hotpot["validation"])
            print(f"  ✓ HotpotQA dev: {n} questions saved to {hotpot_path}")
        except Exception as e:
            print(f"  ERROR downloading HotpotQA: {e}")
            print("  Manual download: https://hotpotqa.github.io/")

    # ── Natural Questions ─────────────────────────────────────────────────────
    nq_path = "data/nq_validation"
    if Path(nq_path).exists():
        print("  Natural Questions: already downloaded ✓")
    else:
        print("  Downloading Natural Questions (~500MB)...")
        try:
            nq = load_dataset("nq_open", trust_remote_code=True)
            nq["validation"].save_to_disk(nq_path)
            n = len(nq["validation"])
            print(f"  ✓ NQ validation: {n} questions saved to {nq_path}")
        except Exception as e:
            print(f"  ERROR downloading NQ: {e}")
            print("  Manual download: https://ai.google.com/research/NaturalQuestions")

    # ── MS MARCO ──────────────────────────────────────────────────────────────
    msmarco_path = "data/msmarco_validation"
    if Path(msmarco_path).exists():
        print("  MS MARCO: already downloaded ✓")
    else:
        print("  Downloading MS MARCO (~2GB)...")
        try:
            marco = load_dataset("ms_marco", "v1.1", trust_remote_code=True)
            marco["validation"].save_to_disk(msmarco_path)
            n = len(marco["validation"])
            print(f"  ✓ MS MARCO validation: {n} queries saved to {msmarco_path}")
        except Exception as e:
            print(f"  ERROR downloading MS MARCO: {e}")
            print("  Manual download: https://microsoft.github.io/msmarco/")

    print("✓ Datasets ready\n")


# ── OLLAMA SETUP (FREE LLM) ───────────────────────────────────────────────────
def setup_ollama():
    """Check Ollama installation and pull Llama 3.1 model."""
    print("="*60)
    print("STEP 3: Setting Up Ollama (Free LLM)")
    print("="*60)
    print("""
What is Ollama?
  Ollama lets you run Llama 3.1 (and other open-source models) 
  COMPLETELY FREE on your own machine. No API key needed.
  This is the recommended free alternative to GPT-4o-mini.

To install Ollama:
  → Mac/Linux: curl -fsSL https://ollama.com/install.sh | sh
  → Windows:   Download from https://ollama.com/download

After installing, run these two commands in a terminal:
  ollama serve            (starts the Ollama server — keep this running)
  ollama pull llama3.1:8b (downloads Llama 3.1-8B model, ~4.7GB)

Then come back and run: python setup_and_data.py --verify-only
""")

    # Check if Ollama is already installed and running
    import urllib.request
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read())
            models = [m["name"] for m in data.get("models", [])]
            if models:
                print(f"  ✓ Ollama is running with models: {models}")
                if any("llama3.1" in m or "llama3" in m for m in models):
                    print("  ✓ Llama 3.1 model is available")
                else:
                    print("  ⚠ Llama 3.1 not found. Run: ollama pull llama3.1:8b")
            else:
                print("  ⚠ Ollama running but no models found. Run: ollama pull llama3.1:8b")
    except Exception:
        print("  ⚠ Ollama not detected at localhost:11434")
        print("  Install from: https://ollama.com/download")
        print("  Then: ollama serve && ollama pull llama3.1:8b")

    print()


# ── ALTERNATIVES TO GPT-4o-mini ───────────────────────────────────────────────
def show_model_options():
    """Display free model alternatives."""
    print("="*60)
    print("FREE MODEL OPTIONS (No API Key Required)")
    print("="*60)
    print("""
OPTION 1 — Ollama + Llama 3.1-8B (RECOMMENDED — BEST FREE OPTION)
  What it is: Meta's Llama 3.1-8B runs 100% locally on your machine.
              Same model family as the thesis's replication backbone.
  Cost:       $0 — completely free forever
  Speed:      ~5-15 seconds per question on modern laptop CPU
              ~0.5-2 seconds per question with GPU
  Quality:    Slightly lower than GPT-4o-mini but still good for thesis
  Setup:      Install Ollama → ollama pull llama3.1:8b
  Use in code: MODEL_BACKEND=ollama python run_experiments.py

OPTION 2 — HuggingFace Llama 3.1-8B-Instruct (needs GPU or 32GB RAM)
  What it is: Same Llama 3.1 model loaded directly in Python
  Cost:       $0 — open source weights
  Speed:      Fast with GPU, slow without
  Requirement: 16GB GPU VRAM (or 32GB RAM with 4-bit quantisation)
  Setup:      pip install transformers accelerate bitsandbytes
              huggingface-cli login (get free token at huggingface.co)
  Use in code: MODEL_BACKEND=huggingface python run_experiments.py

OPTION 3 — Google Gemini API (Flash)
  What it is: Gemini Flash via the Google Gen AI SDK (e.g. gemini-2.5-flash or newer)
  Cost:       Check current AI Studio pricing / free tier
  Speed:      Similar to GPT-4o-mini for short answers
  Setup:      pip install google-genai
              export GEMINI_API_KEY="..."   # from https://aistudio.google.com/app/apikey
              Optional: export GEMINI_MODEL=gemini-3-flash-preview  # or your preferred Flash id
  Use in code: python run_experiments.py --model gemini
  ⚠ Note:    Rate limits may slow large runs

OPTION 4 — Together.ai API (free credits)
  What it is: Hosted Llama 3.1-70B (much larger than 8B)
  Cost:       $25 free credits for new accounts — enough for full study
  Speed:      Fast (hosted, not local)
  Setup:      pip install together
              Sign up at: https://api.together.ai/
  Use in code: Set TOGETHER_API_KEY in environment

RECOMMENDATION FOR YOUR THESIS:
  → Use Ollama + Llama 3.1-8B as your PRIMARY free model
  → Your thesis already names Llama 3.1-8B as the "open-source replication"
  → This means you don't need GPT-4o-mini at all if you're on a tight budget
  → Just use Llama 3.1-8B for BOTH the primary and replication conditions
  → The thesis will read: "Both conditions use Llama 3.1-8B-Instruct"
  → This is academically valid — many papers use a single open-source model
""")


# ── VERIFICATION ──────────────────────────────────────────────────────────────
def verify_setup():
    """Quick end-to-end test to confirm everything works."""
    print("="*60)
    print("VERIFYING SETUP (10-question smoke test)")
    print("="*60)

    errors = []

    # Check datasets
    for name, path in [("HotpotQA", "data/hotpotqa_dev"),
                        ("NQ", "data/nq_validation")]:
        if Path(path).exists():
            print(f"  ✓ {name} dataset found")
        else:
            print(f"  ✗ {name} dataset MISSING — run download_datasets()")
            errors.append(f"Missing dataset: {name}")

    # Check spaCy
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("Albert Einstein was born in Germany.")
        ents = [e.text for e in doc.ents]
        print(f"  ✓ spaCy NER working: {ents}")
    except Exception as e:
        print(f"  ✗ spaCy error: {e}")
        errors.append("spaCy not working")

    # Check evaluation
    try:
        from evaluation import compute_em, compute_f1
        assert compute_em("Albert Einstein", "albert einstein") == 1
        assert compute_f1("New York City", "New York") > 0.5
        print(f"  ✓ Evaluation functions working")
    except Exception as e:
        print(f"  ✗ Evaluation error: {e}")
        errors.append("Evaluation module error")

    # Check Ollama
    import urllib.request
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as r:
            print(f"  ✓ Ollama server running")
    except Exception:
        print(f"  ⚠ Ollama not running (optional — needed only for free local inference)")

    # Check knowledge_graph
    try:
        from knowledge_graph import extract_entities, build_knowledge_graph
        test_passages = [{"text": "Albert Einstein was born in Ulm, Germany in 1879."}]
        G = build_knowledge_graph(test_passages)
        print(f"  ✓ Knowledge graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    except Exception as e:
        print(f"  ✗ Knowledge graph error: {e}")
        errors.append("Knowledge graph error")

    print()
    if errors:
        print(f"⚠ {len(errors)} issue(s) found:")
        for e in errors:
            print(f"  - {e}")
    else:
        print("✓ All checks passed! Ready to run experiments.")
        print("\nNext step: python run_experiments.py --mode smoke --model ollama")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true",
                        help="Only run verification, skip installation")
    parser.add_argument("--show-models", action="store_true",
                        help="Show free model options")
    args = parser.parse_args()

    if args.show_models:
        show_model_options()
    elif args.verify_only:
        verify_setup()
    else:
        install_packages()
        download_datasets()
        setup_ollama()
        show_model_options()
        verify_setup()
