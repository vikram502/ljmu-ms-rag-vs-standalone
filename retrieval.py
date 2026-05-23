"""
retrieval.py — FAISS Index Building and Passage Retrieval
==========================================================
Stage 1 of the Graph-RAG pipeline.
Encodes Wikipedia passages using sentence-transformers and retrieves
the top-k most relevant passages for a given query using FAISS.

Usage:
  # One-time setup (takes 4-8 hours for full Wikipedia):
  python retrieval.py --build-index --passages-limit 1000000

  # macOS: if encode segfaults, use smaller batches, e.g. --batch-size 16

  # Retrieve passages for a query:
  from retrieval import retrieve_passages
  results = retrieve_passages("Who directed the film Big?", k=5)
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
from pathlib import Path


def _mitigate_darwin_encoder_crash():
    """
    macOS + Anaconda often segfaults in SentenceTransformer.encode (OpenMP/MKL
    clashes, tokenizers parallelism, or buggy MPS). Call before importing torch
    or sentence_transformers.
    """
    if sys.platform != "darwin":
        return
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# wiki_dpr on the Hub: NQ passages are stored as Parquet shards (datasets>=4 no longer runs wiki_dpr.py).
_WIKI_DPR_NQ_SHARDS = 157
_WIKI_DPR_NQ_PARQUET = (
    "hf://datasets/wiki_dpr/data/psgs_w100/nq/train-{{i:05d}}-of-{_n:05d}.parquet"
).format(_n=_WIKI_DPR_NQ_SHARDS)


def _load_wiki_dpr_nq_passages(limit: int | None):
    """
    Load DPR Wikipedia passages (NQ split) from Hugging Face Parquet files.

    Replaces legacy load_dataset(\"wiki_dpr\", \"psgs_w100.nq.exact\", ...), which
    breaks on datasets>=4 (dataset scripts disabled). Hub layout uses split ``nq``;
    it matches the same passage corpus used for NQ retrieval.
    """
    from datasets import load_dataset, concatenate_datasets

    if limit is not None and limit > 0:
        chunks = []
        seen = 0
        for i in range(_WIKI_DPR_NQ_SHARDS):
            if seen >= limit:
                break
            shard = load_dataset(
                "parquet",
                data_files=_WIKI_DPR_NQ_PARQUET.format(i=i),
                split="train",
            )
            take = min(limit - seen, len(shard))
            chunks.append(shard.select(range(take)))
            seen += take
        if not chunks:
            raise RuntimeError("No wiki_dpr shards loaded (limit too small?)")
        wiki = chunks[0] if len(chunks) == 1 else concatenate_datasets(chunks)
        return wiki

    return load_dataset(
        "parquet",
        data_files="hf://datasets/wiki_dpr/data/psgs_w100/nq/train-*.parquet",
        split="train",
    )


# ── INDEX BUILD ───────────────────────────────────────────────────────────────
def build_faiss_index(
    passages_path: str = "data/wiki_passages",
    index_path: str = "data/wiki_faiss.index",
    meta_path: str = "data/passages_meta.pkl",
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
    batch_size: int | None = None,
    limit: int = None,
    start_idx: int = 0,
    end_idx: int = None
):
    """
    Build a FAISS index from Wikipedia passages.

    Args:
      passages_path: Path to HuggingFace dataset of Wikipedia passages
      index_path:    Where to save the FAISS index
      meta_path:     Where to save passage text + ID lookup
      model_name:    Sentence transformer model to use for encoding
      batch_size:    Encoding batch size (None → 32 on macOS, 512 elsewhere)
      limit:         Limit number of passages (None = all ~21M, or use 100000 for dev)

    Note: Full Wikipedia (~21M passages) requires:
      - ~40GB disk space
      - 4-8 hours to encode on GPU
      - ~16GB RAM

    For development/testing, use limit=100000 (runs in ~10 minutes on GPU).
    """
    _mitigate_darwin_encoder_crash()

    import faiss
    from sentence_transformers import SentenceTransformer
    from datasets import load_from_disk

    if batch_size is None:
        batch_size = 32 if sys.platform == "darwin" else 512

    Path("data").mkdir(exist_ok=True)

    # Load or download passages
    need_download = False
    if Path(passages_path).exists():
        print(f"Loading passages from {passages_path}...")
        wiki = load_from_disk(passages_path)
        # Re-download if the user requested more passages than we have on disk.
        # Check both --passages-limit AND --end-idx, whichever is larger.
        required = max(
            limit if limit else 0,
            end_idx if end_idx else 0
        )
        if required > len(wiki):
            print(f"  ⚠ On-disk snapshot has {len(wiki)} passages but "
                  f"{required} were requested. Re-downloading...")
            need_download = True
    else:
        need_download = True

    if need_download:
        # Download enough passages to cover end_idx or limit, whichever is larger
        download_limit = max(
            limit if limit else 0,
            end_idx if end_idx else 0
        ) or None
        print("Downloading DPR Wikipedia passages from Hugging Face (Parquet)...")
        print(f"Fetching up to {download_limit or 'all'} passages...")
        wiki = _load_wiki_dpr_nq_passages(limit=download_limit)
        # Save what we materialised so future runs are instant
        print(f"Saving {len(wiki)} passages snapshot to {passages_path}...")
        wiki.save_to_disk(passages_path)

    if limit:
        wiki = wiki.select(range(min(limit, len(wiki))))
        print(f"Applying limit: {limit} passages")
        
    if end_idx is None:
        end_idx = len(wiki)
    end_idx = min(end_idx, len(wiki))
    
    if start_idx > 0 or end_idx < len(wiki):
        print(f"Slicing dataset from index {start_idx} to {end_idx} (Total: {end_idx - start_idx})")
        wiki = wiki.select(range(start_idx, end_idx))
    else:
        print(f"Using all {len(wiki)} passages")

    # Force materialization into standard Python lists to avoid lazy PyArrow pickling bugs on Kaggle
    passages = [str(x) for x in wiki["text"]]
    passage_ids = [str(x) for x in wiki["id"]]

    # ── Detect best available device ─────────────────────────────────────────
    import torch
    if sys.platform == "darwin":
        device = "cpu"  # MPS + mpnet segfaults; CPU is safer on Mac
        print("Platform: macOS → forcing CPU encoding (MPS is unstable for mpnet)")
    elif torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU detected: {gpu_name} ({gpu_mem:.1f} GB VRAM) → using CUDA")
    else:
        device = "cpu"
        print("WARNING: No GPU detected! Falling back to CPU. This will be VERY slow.")
        print("Check your Kaggle Settings -> Accelerator is set to GPU.")

    # Load encoder model
    print(f"Loading encoder: {model_name}")
    model = SentenceTransformer(model_name)
    model.to(device)

    # Encode all passages
    print(f"Encoding {len(passages)} passages (batch_size={batch_size}) on {device.upper()}...")
    print("This is the time-consuming step. Get a coffee.")

    encode_kw = {"device": device}

    embeddings = model.encode(
        passages,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,   # Required for cosine similarity via inner product
        convert_to_numpy=True,
        **encode_kw,
    )

    print(f"Embeddings shape: {embeddings.shape}")

    # Build FAISS index
    print("Building FAISS index...")
    dimension = embeddings.shape[1]  # 768 for all-mpnet-base-v2

    # IndexFlatIP = exact inner product search (most accurate)
    # For very large indices (>=5M), use IndexIVFFlat for scalability
    if len(passages) >= 5_000_000:
        print(f"Large index ({len(passages)} passages) — using IVF for faster search...")
        # Use 2048 centroids for high accuracy at 5M-6.5M scale
        n_centroids = 2048
        quantiser = faiss.IndexFlatIP(dimension)
        index = faiss.IndexIVFFlat(quantiser, dimension, n_centroids)
        index.train(embeddings.astype(np.float32))
    else:
        index = faiss.IndexFlatIP(dimension)

    index.add(embeddings.astype(np.float32))
    print(f"Index contains {index.ntotal} vectors")

    # Save index and metadata
    print(f"Saving index to {index_path}...")
    faiss.write_index(index, index_path)

    print(f"Saving passage metadata to {meta_path}...")
    with open(meta_path, "wb") as f:
        pickle.dump({
            "texts": passages,
            "ids":   [str(pid) for pid in passage_ids],
            "model": model_name,
            "n":     len(passages)
        }, f)

    print(f"FAISS index built successfully: {index.ntotal} passages")
    return index


# ── RETRIEVAL ─────────────────────────────────────────────────────────────────
class PassageRetriever:
    """
    Retrieves passages from the FAISS index.
    Loads the index once and reuses for multiple queries (efficient).
    """

    def __init__(
        self,
        index_path: str = "data/wiki_faiss.index",
        meta_path: str = "data/passages_meta.pkl",
        model_name: str = "sentence-transformers/all-mpnet-base-v2"
    ):
        _mitigate_darwin_encoder_crash()

        import faiss
        from sentence_transformers import SentenceTransformer

        if not Path(index_path).exists():
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}. "
                f"Run: python retrieval.py --build-index"
            )

        print(f"Loading FAISS index from {index_path}...")
        self.index = faiss.read_index(index_path)

        # Optimization: If it's an IVF index, set nprobe for accuracy
        # nprobe=10 checks 10 clusters (neighborhoods) instead of just 1.
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = 10

        print(f"Loading passage metadata from {meta_path}...")
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        self.passages = meta["texts"]
        self.passage_ids = meta["ids"]
        print(f"Loading encoder: {model_name}")
        self.model = SentenceTransformer(model_name)
        if sys.platform == "darwin":
            self.model.to("cpu")
        self._encode_extra = {"device": "cpu"} if sys.platform == "darwin" else {}

        print(f"Retriever ready: {self.index.ntotal} passages indexed")

    def retrieve(self, query: str, k: int = 5) -> list:
        """
        Retrieve top-k passages for a query.

        Args:
          query: The question or search query
          k:     Number of passages to retrieve

        Returns:
          List of dicts: {text, id, score, rank}
        """
        # Encode query
        query_vec = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            **self._encode_extra,
        )

        # Search FAISS
        scores, indices = self.index.search(
            query_vec.astype(np.float32), k
        )

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0:  # FAISS returns -1 for empty slots
                continue
            results.append({
                "text":  self.passages[idx],
                "id":    self.passage_ids[idx],
                "score": float(score),
                "rank":  rank + 1
            })

        return results

    def retrieve_batch(self, queries: list, k: int = 5) -> list:
        """
        Retrieve top-k passages for a batch of queries.
        More efficient than calling retrieve() in a loop.
        """
        query_vecs = self.model.encode(
            queries,
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=32 if sys.platform == "darwin" else 64,
            show_progress_bar=len(queries) > 100,
            **self._encode_extra,
        )

        scores_batch, indices_batch = self.index.search(
            query_vecs.astype(np.float32), k
        )

        all_results = []
        for scores, indices in zip(scores_batch, indices_batch):
            results = []
            for rank, (score, idx) in enumerate(zip(scores, indices)):
                if idx >= 0:
                    results.append({
                        "text":  self.passages[idx],
                        "id":    self.passage_ids[idx],
                        "score": float(score),
                        "rank":  rank + 1
                    })
            all_results.append(results)

        return all_results


# ── MODULE-LEVEL SINGLETON ────────────────────────────────────────────────────
# Single shared retriever instance — loaded once, used everywhere
_retriever = None


def get_retriever(**kwargs) -> PassageRetriever:
    """Get or create the shared PassageRetriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = PassageRetriever(**kwargs)
    return _retriever


def retrieve_passages(query: str, k: int = 5) -> list:
    """
    Convenience function: retrieve top-k passages for a query.
    Uses the shared retriever instance.

    Args:
      query: The question string
      k:     Number of passages to retrieve

    Returns:
      List of passage dicts: [{text, id, score, rank}, ...]
    """
    retriever = get_retriever()
    return retriever.retrieve(query, k=k)


# ── MS MARCO RETRIEVAL QUALITY EVALUATION ────────────────────────────────────
def evaluate_retrieval_quality_msmarco(
    msmarco_data: list,
    retriever: PassageRetriever,
    k_values: list = [5, 10]
) -> dict:
    """
    Evaluate retrieval quality on MS MARCO.
    Computes Precision@k, Recall@k, and MRR@10.

    Args:
      msmarco_data: List of dicts with 'query', 'passages' (with 'is_selected')
      retriever:    PassageRetriever instance
      k_values:     List of k values to evaluate

    Returns:
      Dict with Precision@k, Recall@k, MRR@10 for each k
    """
    from evaluation import (
        compute_retrieval_precision_at_k,
        compute_retrieval_recall_at_k,
        compute_mrr_at_k
    )

    metrics = {k: {"precision": [], "recall": [], "mrr": []} for k in k_values}

    for item in msmarco_data:
        query = item["query"]
        # Get IDs of relevant passages
        relevant_ids = [
            str(i) for i, p in enumerate(item["passages"]["is_selected"])
            if p == 1
        ]
        if not relevant_ids:
            continue

        # Retrieve
        max_k = max(k_values)
        results = retriever.retrieve(query, k=max_k)
        retrieved_ids = [r["id"] for r in results]

        # Compute metrics for each k
        for k in k_values:
            metrics[k]["precision"].append(
                compute_retrieval_precision_at_k(retrieved_ids, relevant_ids, k)
            )
            metrics[k]["recall"].append(
                compute_retrieval_recall_at_k(retrieved_ids, relevant_ids, k)
            )
            metrics[k]["mrr"].append(
                compute_mrr_at_k(retrieved_ids, relevant_ids, k)
            )

    # Aggregate
    summary = {}
    for k in k_values:
        summary[f"Precision@{k}"] = round(np.mean(metrics[k]["precision"]), 4)
        summary[f"Recall@{k}"]    = round(np.mean(metrics[k]["recall"]), 4)
        summary[f"MRR@{k}"]       = round(np.mean(metrics[k]["mrr"]), 4)

    return summary


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrieval utilities")
    parser.add_argument("--build-index", action="store_true",
                        help="Build the FAISS index from scratch")
    parser.add_argument("--passages-path", type=str, default="data/wiki_passages",
                        help="Path to pre-downloaded HuggingFace wiki_passages dataset (default: data/wiki_passages)")
    parser.add_argument("--passages-limit", type=int, default=None,
                        help="Limit passages for dev/test (e.g. 100000)")
    parser.add_argument("--start-idx", type=int, default=0,
                        help="Start index for sharding (e.g. 0)")
    parser.add_argument("--end-idx", type=int, default=None,
                        help="End index for sharding (e.g. 2000000)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="SentenceTransformer encode batch size "
                             "(default: 32 on macOS, 512 elsewhere; lower if you still crash)")
    parser.add_argument("--test-query", type=str, default=None,
                        help="Test retrieval with a query")
    args = parser.parse_args()

    if args.build_index:
        print("Building FAISS index...")
        # If sharding is used, dynamically rename output files so they don't overwrite
        out_idx = args.end_idx if args.end_idx else args.passages_limit
        suffix = f"_{args.start_idx}_to_{out_idx}" if (args.start_idx > 0 or args.end_idx) else ""
        idx_path = f"data/wiki_faiss{suffix}.index"
        meta_path = f"data/passages_meta{suffix}.pkl"
        
        build_faiss_index(
            passages_path=args.passages_path,
            limit=args.passages_limit, 
            batch_size=args.batch_size, 
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            index_path=idx_path,
            meta_path=meta_path
        )

    if args.test_query:
        print(f"Testing retrieval: '{args.test_query}'")
        retriever = PassageRetriever()
        results = retriever.retrieve(args.test_query, k=5)
        for r in results:
            print(f"\nRank {r['rank']} (score={r['score']:.4f}):")
            print(f"  {r['text'][:300]}")

    if not args.build_index and not args.test_query:
        parser.print_help()
