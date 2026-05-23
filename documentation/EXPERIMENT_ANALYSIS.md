# Experiment Analysis: Why System A Outperforms System B

## Current Results (Smoke Test — 10 questions each)

| Benchmark | Metric | System A (Standalone) | System B (Graph-RAG) | Delta |
|-----------|--------|----------------------|---------------------|-------|
| HotpotQA  | EM     | **0.3000**           | 0.1000              | -0.20 |
| HotpotQA  | F1     | **0.3667**           | 0.1635              | -0.20 |
| HotpotQA  | ROUGE-L| **0.3667**           | 0.1685              | -0.20 |
| NQ        | EM     | **0.1000**           | 0.0000              | -0.10 |
| NQ        | F1     | **0.2200**           | 0.0000              | -0.22 |
| NQ        | ROUGE-L| **0.2600**           | 0.0124              | -0.25 |

> [!CAUTION]
> System A outperforms System B on **every metric** across **both benchmarks**. This is the **opposite** of the thesis hypothesis (RAG > standalone).

---

## Root Cause Analysis

### Issue 1: Tiny FAISS Index (100K vs 21M passages)

The FAISS index was built with only **100,000 passages** (a dev subset) instead of the full DPR Wikipedia corpus of **~21 million passages**.

- **Effect**: For most questions, the top-k retrieved passages are *completely irrelevant* to the question.
- **Evidence**: For the question *"Black Book starred the actress and writer of what heritage?"*, the top passage is about *Blackbeard the pirate and a silver drinking chalice*.

### Issue 2: Retrieved Passages Are Irrelevant → KG Is Off-Topic

Because the passage retrieval returns wrong documents, the entire downstream pipeline fails:

| Question | Retrieved Topic | Relevant? | Triples Used |
|----------|----------------|-----------|-------------|
| "Which actor does American Beauty..." | Lancaster (Hollywood Walk of Fame) | Partially | 30 (mostly irrelevant) |
| "Black Book starred the actress..." | Blackbeard pirate | ❌ No | 1 (irrelevant) |
| "Isabella Kelly was born at..." | Achill Island / Grace O'Malley | ❌ No | 30 (wrong castle) |
| "who has won the eurovision..." | (unrelated) | ❌ No | 0 |
| "who's the model on let's make a deal" | (unrelated) | ❌ No | 27 (irrelevant) |

### Issue 3: System B's LLM Outputs "I don't have information" Instead of Answering

When the KG context is irrelevant, the LLM correctly says *"I don't have information"* — but this scores **0** on all metrics. Meanwhile, System A (no retrieval) uses parametric knowledge and often guesses correctly.

**8 out of 10 NQ answers** from System B start with "Unfortunately, I don't have...". This is because the prompt instructs: *"If the knowledge graph does not contain enough information, answer based on your general knowledge **but indicate uncertainty**"* — the model is being too cautious and writing long hedged responses instead of concise answers.

---

## Per-Question Deep Dive (HotpotQA)

| # | Question | Gold | Sys A | Sys B | Winner |
|---|----------|------|-------|-------|--------|
| 1 | American Beauty actor | Kevin Spacey | ✅ Kevin Spacey | ✅ Kevin Spacey. | **Tie** |
| 2 | Isabella Kelly castle | The Changing Scottish Landscape | ❌ | ❌ | Tie |
| 3 | Black Book heritage | Dutch | ✅ Dutch | ❌ "I don't have info..." | **A** |
| 4 | Ethel Houbiers French voice | Salma Hayek Pinault | ❌ Dolores del Río | ❌ "I don't have info..." | Tie |
| 5 | Hung for surrender | John André | ❌ Benedict Arnold | ❌ "I don't have info..." | Tie |
| 6 | Updike & Clancy novels | yes | ✅ Yes | ❌ Long hedged response | **A** |
| 7 | Greyia vs Calibanus | Greyia | ❌ Calibanus | ❌ Long hedged response | Tie |
| 8 | Tokarev university year | 1755 | ❌ asks for context | ❌ "I don't have info..." | Tie |
| 9 | Airport replacing Croydon | Gatwick Airport | ❌ London Heathrow | ~Heathrow Airport (F1=0.5) | **B** |
| 10 | Ken Pruitt legislature | 40 members | ~40 (F1=0.67) | ❌ Long response (F1=0.09) | **A** |

System B only wins on **1 question** (airport) where the KG happened to have useful context.

---

## Remediation Plan

### Fix 1: Build a Larger FAISS Index (Critical)

The current 100K passages cover barely **0.5%** of Wikipedia. Increasing to at least **1M–5M** passages will dramatically improve retrieval relevance.

```bash
# Build with 1M passages (~1 hour on macOS CPU)
python retrieval.py --build-index --passages-limit 1000000

# Or 5M for even better coverage (~4 hours)
python retrieval.py --build-index --passages-limit 5000000
```

### Fix 2: Improve the Graph-RAG Prompt (Important)

The current prompt makes the LLM too cautious. When KG context is irrelevant, it should **still answer concisely** using general knowledge rather than outputting long disclaimers.

**Current prompt issue**: `"indicate uncertainty"` → model writes paragraphs of disclaimers → EM/F1 = 0

**Fix**: Change the fallback instruction to encourage a concise answer:
```
- If the knowledge graph does not contain the answer, answer from general knowledge
- Always give a concise final answer: a name, date, place, or short phrase
- NEVER respond with "I don't have information" — always provide your best answer
```

### Fix 3: Clear Stale Caches Before Re-running

After fixes, delete all System B caches to force fresh inference:
```bash
rm -f cache/system_b_*_cache.json
```

---

## Expected Outcome After Fixes

With a proper index (1M+ passages), System B should retrieve **relevant** passages, build **meaningful** knowledge graphs, and produce **grounded answers** — outperforming System A's purely parametric responses, especially on multi-hop HotpotQA questions where the LLM's parametric knowledge is insufficient.
