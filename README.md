# Graph-RAG Scaling Thesis: Factual Grounding at Web-Scale

This repository contains the experimental framework, codebase, and results for the MSc AI/ML thesis: **"Scaling Graph-RAG: Controlled Comparisons of Factual Grounding vs. Standalone Generative AI at 5M Passages."**

## 🚀 Overview
The project evaluates a **Graph-enhanced Retrieval-Augmented Generation (Graph-RAG)** system against a **Standalone LLM baseline (Chain-of-Thought)** across 5 million Wikipedia passages. 

### Key Findings:
- **Hallucination Reduction:** Graph-RAG achieved a statistically significant reduction in hallucination frequency ($p < 0.001$).
- **Graph Noise Hypothesis:** Performance at the 5M scale is optimized at $k=3, d=1$; increasing retrieval depth beyond this introduces "entity noise" that degrades accuracy.
- **Accuracy-Grounding Trade-off:** While standalone models win on guessable comparison questions, Graph-RAG provides superior grounding for complex multi-hop "bridge" queries.

---

## 📁 Repository Structure

### Core Systems
- `system_a.py`: Standalone LLM baseline using Parametric Chain-of-Thought.
- `system_b.py`: Graph-RAG pipeline (Retrieval -> NER -> RE -> KG -> Traversal -> Generation).
- `knowledge_graph.py`: Logic for spaCy-based entity extraction and NetworkX graph construction.

### Retrieval & Indexing
- `retrieval.py`: Local vector retrieval (all-mpnet-base-v2) using FAISS.
- `retrieval_open_ai_embedding.py`: Cloud-based retrieval using OpenAI `text-embedding-3-small`.
- `retrieval_gemini_embedding.py`: Cloud-based retrieval using Google Gemini embeddings.

### Evaluation & Analysis
- `run_experiments.py`: Master runner for Smoke, Pilot, Full (2,000 questions), and Ablation studies.
- `evaluation.py`: Metrics implementation (EM, F1, ROUGE, Hallucination, RAGAs).
- `calculate_correlations.py`: Statistical analysis of the Retrieval-Generation relationship.

### Results
- `results/`: Contains aggregate metrics (JSON) and per-instance CSVs for the 5.0M full run.
- `documentation/THESIS_DOCUMENT.md`: A structured data-skeleton for populating the final thesis Word document.

---

## ⚙️ Setup & Reproduction

### 1. Installation
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Data Preparation

**Local FAISS index** (for Ollama runs) — ~5GB, takes 4–8 hours to build:
```bash
python retrieval.py --build-index --passages-limit 5000000
```

**OpenAI FAISS shards** (for OpenAI runs) — if the sharded index under `data/wiki_faiss_openai_*` does not yet exist, build it via `retrieval_open_ai_embedding.py` with your `OPENAI_API_KEY` set.

### 3. Running Experiments

The runner supports four backends: `ollama` (free, default), `openai`, `gemini`, and `huggingface`.

#### Ollama (free, local)
```bash
# Smoke test — 10 questions, ~5 min
python run_experiments.py --mode smoke --model ollama

# Full thesis evaluation — 1,000 questions per benchmark, ~3 hours
python run_experiments.py --mode full --model ollama
```

#### OpenAI (GPT-4o-mini, ~$6 per 1,000 questions)
Set your API key first:
```bash
export OPENAI_API_KEY=sk-...
```

```bash
# Smoke test
python run_experiments.py --mode smoke --model openai

# Full thesis evaluation
python run_experiments.py --mode full --model openai
```

> **Cost estimate:** smoke ≈ $0.01 · pilot ≈ $0.30 · full ≈ $12

#### Other options
```bash
# Skip slow DeBERTa NLI metrics (recommended on macOS for smoke/pilot)
python run_experiments.py --mode smoke --model ollama --no-halluc

# Ablation study only (7 k×depth configurations, 200 HotpotQA questions)
python run_experiments.py --mode ablation --model ollama --ablation-only
```

### 4. OpenAI thesis-gap deliverables (MS-MARCO + RAGAS + retrieval quality)
This script produces the three missing OpenAI evaluation deliverables under `results/gpt-4o-mini_results/`:

```bash
python3 fill_thesis_gaps_gpt4o_mini.py
```

#### RAGAS generations (cost vs stability)
You can control how many judge generations are requested for RAGAS answer relevancy (higher = more stable, more tokens). Default is **3**.

```bash
RAGAS_N_GENERATIONS=1 python3 fill_thesis_gaps_gpt4o_mini.py
```

```bash
RAGAS_N_GENERATIONS=3 python3 fill_thesis_gaps_gpt4o_mini.py
```

The scripts set `answer_relevancy.strictness` to match `RAGAS_N_GENERATIONS` and use RAGAS `LangchainLLMWrapper(bypass_n=True)` so multiple generations are obtained via batched prompts (avoids chat models returning only one completion when OpenAI `n>1` is requested).

### Llama 3.1 8B thesis-gap deliverables
MS-MARCO retrieval uses the Llama FAISS index at `data/_ollama/wiki_faiss.index` (with `data/_ollama/passages_meta.pkl`).

Reads `results/llama-3.1-8b_results/main_results_full_llama31_8b_5M_FINAL.csv` and writes gap outputs to `results/llama-3.1-8b_results/`, including:
- `ragas_metrics_llama31_8b_5M_FINAL_system_a.json` (answer relevancy; faithfulness N/A)
- `ragas_metrics_llama31_8b_5M_FINAL_system_b.json` (answer relevancy + faithfulness)

```bash
RAGAS_N_GENERATIONS=1 python3 fill_thesis_gaps_llama31_8b.py
```

Requires `OPENAI_API_KEY` for the RAGAS judge (gpt-4o-mini), even though main experiments used Ollama.

---

## ⚠️ Important Note on Data Files
To keep the repository lean and compliant with GitHub file limits, the following directories are **ignored**:
- `data/`: (Contains the 5M passage `.arrow` files and FAISS `.index`).
- `cache/`: (Contains the LLM response caches).
- `logs/`: (Contains execution logs).

**Reproducibility:** All results reported in the thesis are preserved in the `results/` folder as CSV/JSON files.
