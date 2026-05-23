# Implementation Plan: Transitioning to OpenAI for Graph-RAG

This document outlines the steps required to switch the current Graph-RAG evaluation from local backends (Ollama/Sentence-Transformers) to OpenAI for both retrieval (embeddings) and generation (LLM).

## 1. Prerequisites (OpenAI Pay-As-You-Go Setup)
A standard $20/month "ChatGPT Plus" subscription will **not** give you API access for your Python scripts. You must set up a Developer Pay-As-You-Go account.

1.  **Go to the Platform:** Visit the [OpenAI Developer Platform](https://platform.openai.com/).
2.  **Set up Billing:** Navigate to **Settings > Billing**.
3.  **Add a Prepaid Balance:** Add a payment method and an initial prepaid balance.
4.  **Unlock Rate Limits:** Adding a prepaid balance immediately upgrades your account to **Tier 1 Rate Limits**. This is **mandatory** to avoid 429 Too Many Requests errors when indexing 5 million passages.
5.  **Generate the Key:** Go to **API Keys** and click "Create new secret key".
6.  **Export the Key:** In your terminal, run the following before executing any scripts:
    ```bash
    export OPENAI_API_KEY="<REDACTED>"
    ```

### 1.1 Cost Breakdown & API Economics
When building the index, you are billed purely on the volume of text (tokens) processed, not on time. 

*   **The Pricing Model:** The `text-embedding-3-small` model costs **$0.02 per 1,000,000 tokens**.
*   **The Data Volume:** The Wikipedia dataset contains passages that average roughly 150-160 tokens in length. 
*   **The Total Estimate:** 5,000,000 passages × 155 tokens = ~775,000,000 tokens. 
    *   775 Million Tokens / 1 Million × $0.02 = **~$15.50 Total Cost**.

**The Risk of Failure:** If the script crashes midway through processing, the API charges you for what was already computed, but the data is lost from your computer's RAM. For example, processing 900 batches (1.35 million passages) processes roughly 200 Million tokens. If the script crashes there, you lose approximately **$4.00**. This is why the `retrieval_open_ai_embedding.py` script is designed with an automatic "backoff-and-retry" loop to safely absorb API rate limits without crashing.

## 2. Step 1: Building the OpenAI FAISS Index
**CRITICAL:** You cannot reuse the existing `wiki_faiss.index`. The current index uses `all-mpnet-base-v2` (768 dimensions), while OpenAI's `text-embedding-3-small` uses 1536 dimensions.

1.  **Run the Indexer:**
    ```bash
    python retrieval_open_ai_embedding.py --build-index --passages-limit 5000000 --openai-model text-embedding-3-small
    ```
2.  **What this does:**
    *   Downloads/Loads the 5M Wikipedia passages.
    *   Encodes all 5M passages using the OpenAI API (in batches of 2000).
    *   Builds an **IVF (IndexIVFFlat)** index to ensure 100x faster search at the 5M scale.
    *   Saves the results to `data/wiki_faiss_openai.index` and `data/passages_meta_openai.pkl`.

## 3. Step 2: System Configuration
The code is already architected for this transition. When you set the model to `openai`:
*   **System A** will use `gpt-4o-mini`.
*   **System B** will dynamically import `retrieval_open_ai_embedding.py`.
*   **System B** will use the OpenAI index and use `gpt-4o-mini` for the final answer generation with KG context.

## 4. Step 3: Running the Experiments
Once the index is built, you can run the standard evaluation suite using the `--model openai` flag.

### A. Run a Smoke Test (Validation)
Verify the end-to-end pipeline (Retrieval -> NER -> Graph -> GPT-4o-mini).
```bash
python run_experiments.py --mode smoke --model openai
```

### B. Run the Full Evaluation (Thesis Results)
Execute the 2,000-question run (1,000 HotpotQA + 1,000 NQ).
```bash
python run_experiments.py --mode full --model openai
```

### C. Run Ablations
Test the sensitivity of OpenAI-based Graph-RAG to $k$ and $depth$.
```bash
python run_experiments.py --mode ablation --model openai
```

## 5. Comparison to Local Run (The "Thesis Value")
Running with OpenAI provides a powerful "Scaling Analysis" for your thesis:
1.  **Higher Reasoning Power:** Does GPT-4o-mini handle the "Graph Noise" better than Llama 3.1-8B?
2.  **Embedding Quality:** Do OpenAI's 1536-dim embeddings improve the Title Recall@k compared to the local 768-dim embeddings?
3.  **Cost-Benefit Analysis:** You can add a section in Chapter 6 comparing the "Free/Local" performance (Ollama) vs. "Paid/Cloud" performance (OpenAI).

## 6. Checklist & Troubleshooting
- [ ] **Check `retrieval_open_ai_embedding.py` paths:** Ensure it points to `data/wiki_faiss_openai.index` so it doesn't overwrite your local index.
- [ ] **Batch Size:** On macOS, if you face network timeouts, the script is already set to batch size 2000, which is optimal for OpenAI.
- [ ] **Monitor Usage:** Keep an eye on the OpenAI usage dashboard during the 5M indexing to ensure no unexpected costs.
