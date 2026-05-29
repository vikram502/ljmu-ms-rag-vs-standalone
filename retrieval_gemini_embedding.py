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
    """
    _mitigate_darwin_encoder_crash()

    import faiss
    import torch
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
    else:
        need_download = True

    if need_download:
        print("Downloading DPR Wikipedia passages from Hugging Face (Parquet)...")
        wiki = _load_wiki_dpr_nq_passages(limit=None) # Load all, then slice
        print(f"Saving snapshot to {passages_path}...")
        wiki.save_to_disk(passages_path)

    # Apply sharding/limits
    full_len = len(wiki)
    actual_end = min(end_idx if end_idx else full_len, full_len)
    if limit:
        actual_end = min(start_idx + limit, full_len)
    
    print(f"Slicing dataset: [{start_idx} : {actual_end}] (Total capacity: {full_len})")
    wiki_shard = wiki.select(range(start_idx, actual_end))
    
    # CRITICAL: Materialise to list to avoid Arrow serialization bugs on Kaggle
    passages = [str(t) for t in wiki_shard["text"]]
    passage_ids = [str(pid) for pid in wiki_shard["id"]]

    if "gemini-embedding" in model_name:
        from google import genai
        import time
        print("Using Google Gemini API for embeddings...")
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.")
        client = genai.Client(api_key=api_key)
        
        print(f"Encoding {len(passages)} passages via Gemini API (batch_size=100)...")
        embeddings = []
        batch_size = 100
        for i in range(0, len(passages), batch_size):
            batch = passages[i:i+batch_size]
            if (i // batch_size) % 10 == 0:
                print(f"  Encoding batch {i//batch_size + 1}/{(len(passages) + batch_size - 1)//batch_size}...")
            
            clean_batch = [t if len(t.strip()) > 0 else "empty" for t in batch]
            try:
                response = client.models.embed_content(model=model_name, contents=clean_batch)
                batch_embeddings = [emb.values for emb in response.embeddings]
                embeddings.extend(batch_embeddings)
            except Exception as e:
                print(f"Error on batch: {e}. Retrying in 10s...")
                time.sleep(10)
                response = client.models.embed_content(model=model_name, contents=clean_batch)
                batch_embeddings = [emb.values for emb in response.embeddings]
                embeddings.extend(batch_embeddings)
            
            time.sleep(1) # Respect Gemini API limits
        embeddings = np.array(embeddings)
    else:
        print(f"Loading encoder: {model_name}")
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Using device: {device}")
        model = SentenceTransformer(model_name, device=device)

        print(f"Encoding {len(passages)} passages...")
        embeddings = model.encode(
            passages,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

    print(f"Embeddings shape: {embeddings.shape}")

    # Build FAISS index
    print("Building FAISS index...")
    dimension = embeddings.shape[1]

    # Optimized switch for large datasets (5M threshold)
    if len(passages) >= 5_000_000:
        print(f"Large index ({len(passages)}) — using IVF Fast Search...")
        quantiser = faiss.IndexFlatIP(dimension)
        # Use 2048 centroids for the 5M-21M range
        index = faiss.IndexIVFFlat(quantiser, dimension, 2048, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings.astype(np.float32))
    else:
        index = faiss.IndexFlatIP(dimension)

    index.add(embeddings.astype(np.float32))
    
    # Save results
    if start_idx > 0 or end_idx:
        suffix = f"_{start_idx}_to_{actual_end}"
        index_path = index_path.replace(".index", f"{suffix}.index")
        meta_path = meta_path.replace(".pkl", f"{suffix}.pkl")

    print(f"Saving index to {index_path}...")
    faiss.write_index(index, index_path)

    print(f"Saving metadata to {meta_path}...")
    with open(meta_path, "wb") as f:
        pickle.dump({
            "texts": passages,
            "ids":   passage_ids,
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

        print(f"Loading passage metadata from {meta_path}...")
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        self.passages = meta["texts"]
        self.passage_ids = meta["ids"]
        # Auto-detect which model was used to build the index
        model_name = meta.get("model", model_name)

        print(f"Loading encoder: {model_name}")
        self.model_name = model_name
        self.is_gemini = "gemini-embedding" in model_name
        
        if self.is_gemini:
            from google import genai
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            self.client = genai.Client(api_key=api_key)
            self._encode_extra = {}
        else:
            self.model = SentenceTransformer(model_name)
            if sys.platform == "darwin":
                self.model.to("cpu")
            self._encode_extra = {"device": "cpu"} if sys.platform == "darwin" else {}

        print(f"Retriever ready: {self.index.ntotal} passages indexed")

    def retrieve(self, query: str, k: int = 5) -> list:
        """
        Retrieve top-k passages for a query.
        """
        if getattr(self, "is_gemini", False):
            # Encode query using Gemini
            res = self.client.models.embed_content(model=self.model_name, contents=[query])
            query_vec = np.array([res.embeddings[0].values])
        else:
            # Encode query
            query_vec = self.model.encode(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
                **self._encode_extra,
            )

        # Search FAISS
        # For IVF indices, set nprobe to 10 for better accuracy
        if isinstance(self.index, faiss.IndexIVF):
            self.index.nprobe = 10

        scores, indices = self.index.search(
            query_vec.astype(np.float32), k
        )

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0:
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
        """
        if getattr(self, "is_gemini", False):
            clean_queries = [q if len(q.strip()) > 0 else "empty" for q in queries]
            res = self.client.models.embed_content(model=self.model_name, contents=clean_queries)
            query_vecs = np.array([emb.values for emb in res.embeddings])
        else:
            query_vecs = self.model.encode(
                queries,
                normalize_embeddings=True,
                convert_to_numpy=True,
                batch_size=32 if sys.platform == "darwin" else 64,
                show_progress_bar=len(queries) > 100,
                **self._encode_extra,
            )

        # Search FAISS
        if isinstance(self.index, faiss.IndexIVF):
            self.index.nprobe = 10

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
_retriever = None

def get_retriever(**kwargs) -> PassageRetriever:
    """Get or create the shared PassageRetriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = PassageRetriever(**kwargs)
    return _retriever

def retrieve_passages(query: str, k: int = 5) -> list:
    """Convenience function: retrieve top-k passages for a query."""
    retriever = get_retriever()
    return retriever.retrieve(query, k=k)


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrieval utilities (Gemini)")
    parser.add_argument("--build-index", action="store_true",
                        help="Build the FAISS index from scratch")
    parser.add_argument("--passages-path", type=str, default="data/wiki_passages",
                        help="Path to passages dataset")
    parser.add_argument("--passages-limit", type=int, default=None,
                        help="Limit passages for dev/test")
    parser.add_argument("--start-idx", type=int, default=0,
                        help="Start index for sharding")
    parser.add_argument("--end-idx", type=int, default=None,
                        help="End index for sharding")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--test-query", type=str, default=None)
    parser.add_argument("--gemini", action="store_true", default=True,
                        help="Use Gemini embeddings")
    parser.add_argument("--gemini-model", type=str, default="models/gemini-embedding-2-preview")
    args = parser.parse_args()

    if args.build_index:
        build_faiss_index(
            passages_path=args.passages_path,
            limit=args.passages_limit,
            batch_size=args.batch_size,
            model_name=args.gemini_model,
            start_idx=args.start_idx,
            end_idx=args.end_idx
        )

    if args.test_query:
        retriever = PassageRetriever(model_name=args.gemini_model)
        results = retriever.retrieve(args.test_query, k=5)
        for r in results:
            print(f"\nRank {r['rank']} (score={r['score']:.4f}):")
            print(f"  {r['text'][:300]}")
