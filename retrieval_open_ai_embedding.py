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
    index_path: str = None,
    meta_path: str = None,
    model_name: str = "text-embedding-3-small",
    batch_size: int | None = None,
    limit: int = None,
    start_idx: int = 0,
    end_idx: int = None
):
    """
    Build a FAISS index from Wikipedia passages.
    """
    # Default paths for OpenAI
    if index_path is None:
        index_path = "data/wiki_faiss_openai.index"
    if meta_path is None:
        meta_path = "data/passages_meta_openai.pkl"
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
        wiki = _load_wiki_dpr_nq_passages(limit=None)
        print(f"Saving snapshot to {passages_path}...")
        wiki.save_to_disk(passages_path)

    # Apply sharding/limits
    full_len = len(wiki)
    actual_end = min(end_idx if end_idx else full_len, full_len)
    if limit:
        actual_end = min(start_idx + limit, full_len)
    
    print(f"Slicing dataset: [{start_idx} : {actual_end}] (Total capacity: {full_len})")
    wiki_shard = wiki.select(range(start_idx, actual_end))
    
    # Materialise to list to avoid Arrow serialization bugs on Kaggle
    passages = [str(t) for t in wiki_shard["text"]]
    passage_ids = [str(pid) for pid in wiki_shard["id"]]

    if model_name.startswith("text-embedding"):
        import openai
        import time
        print("Using OpenAI API for embeddings...")
        client = openai.OpenAI()

        batch_size = batch_size or 1000
        total_batches = (len(passages) + batch_size - 1) // batch_size

        # ── CHECKPOINT RESUME LOGIC ───────────────────────────────────────────
        checkpoint_path = f"data/checkpoint_openai_{start_idx}.npy"
        checkpoint_meta_path = f"data/checkpoint_openai_{start_idx}_meta.txt"

        embeddings = []
        resume_batch = 0

        if Path(checkpoint_path).exists():
            print(f"  [CHECKPOINT] Found checkpoint at {checkpoint_path}. Resuming...")
            embeddings = list(np.load(checkpoint_path))
            resume_batch = len(embeddings) // batch_size
            print(f"  [CHECKPOINT] Resuming from batch {resume_batch + 1}/{total_batches} "
                  f"({len(embeddings)} embeddings already done).")
        # ─────────────────────────────────────────────────────────────────────

        print(f"Encoding {len(passages)} passages via OpenAI API (batch_size={batch_size})...")

        for batch_num, i in enumerate(range(0, len(passages), batch_size)):
            # Skip already-processed batches from checkpoint
            if batch_num < resume_batch:
                continue

            batch = passages[i:i+batch_size]
            if batch_num % 10 == 0:
                print(f"  Encoding batch {batch_num + 1}/{total_batches}...")

            clean_batch = [t if len(t.strip()) > 0 else "empty" for t in batch]

            max_retries = 5
            for attempt in range(max_retries):
                try:
                    response = client.embeddings.create(
                        input=clean_batch,
                        model=model_name,
                        dimensions=768
                    )
                    break
                except openai.RateLimitError as e:
                    if attempt == max_retries - 1:
                        raise e
                    print(f"    Rate limit hit (429). Waiting 10 seconds before retry (attempt {attempt+1})...")
                    time.sleep(10)
                except openai.APIConnectionError as e:
                    if attempt == max_retries - 1:
                        raise e
                    print(f"    Network error. Waiting 15 seconds before retry (attempt {attempt+1})...")
                    time.sleep(15)

            batch_embeddings = [d.embedding for d in response.data]
            embeddings.extend(batch_embeddings)

            # Save checkpoint every 50 batches
            if (batch_num + 1) % 50 == 0:
                print(f"  [CHECKPOINT] Saving progress at batch {batch_num + 1}/{total_batches}...")
                np.save(checkpoint_path, np.array(embeddings))

        # All batches done — delete checkpoint
        if Path(checkpoint_path).exists():
            Path(checkpoint_path).unlink()
            print(f"  [CHECKPOINT] Deleted checkpoint {checkpoint_path} (run complete).")

        embeddings = np.array(embeddings)
    else:
        print(f"Loading encoder: {model_name}")
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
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

    # Optimized switch for large datasets
    if len(passages) >= 5_000_000:
        print(f"Large index ({len(passages)}) — using IVF Fast Search...")
        quantiser = faiss.IndexFlatIP(dimension)
        index = faiss.IndexIVFFlat(quantiser, dimension, 2048, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings.astype(np.float32))
    else:
        index = faiss.IndexFlatIP(dimension)

    index.add(embeddings.astype(np.float32))
    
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
    def __init__(
        self,
        index_path: str = "data/wiki_faiss_openai.index",
        meta_path: str = "data/passages_meta_openai.pkl",
        model_name: str = "text-embedding-3-small"
    ):
        _mitigate_darwin_encoder_crash()

        import faiss
        from sentence_transformers import SentenceTransformer

        if not Path(index_path).exists():
            raise FileNotFoundError(f"FAISS index not found at {index_path}")

        print(f"Loading FAISS index from {index_path}...")
        self.index = faiss.read_index(index_path)

        print(f"Loading metadata from {meta_path}...")
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        self.passages = meta["texts"]
        self.passage_ids = meta["ids"]
        model_name = meta.get("model", model_name)

        print(f"Loading encoder: {model_name}")
        self.model_name = model_name
        self.is_openai = model_name.startswith("text-embedding")
        
        if self.is_openai:
            import openai
            self.client = openai.OpenAI()
            self._encode_extra = {}
        else:
            self.model = SentenceTransformer(model_name)
            if sys.platform == "darwin":
                self.model.to("cpu")
            self._encode_extra = {"device": "cpu"} if sys.platform == "darwin" else {}

        print(f"Retriever ready: {self.index.ntotal} passages indexed")

    def retrieve(self, query: str, k: int = 5) -> list:
        if getattr(self, "is_openai", False):
            res = self.client.embeddings.create(input=[query], model=self.model_name)
            query_vec = np.array([res.data[0].embedding])
        else:
            query_vec = self.model.encode(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
                **self._encode_extra,
            )

# ── RETRIEVAL ─────────────────────────────────────────────────────────────────
class PassageRetriever:
    def __init__(
        self,
        index_path: str = "data/wiki_faiss_openai.index",
        meta_path: str = "data/passages_meta_openai.pkl",
        model_name: str = "text-embedding-3-small"
    ):
        _mitigate_darwin_encoder_crash()

        import faiss
        import glob

        # ── AUTO-DETECT SHARDS ────────────────────────────────────────────────
        # If the merged single-file index doesn't exist, look for shards
        if not Path(index_path).exists():
            shard_pattern = index_path.replace(".index", "_*_to_*.index")
            shard_files = sorted(glob.glob(shard_pattern))
            if shard_files:
                print(f"  [MULTI-SHARD] Merged index not found. Found {len(shard_files)} shards.")
                print(f"  [MULTI-SHARD] Will search shards one-at-a-time to save RAM.")
                self._shard_index_files = shard_files
                self._shard_meta_files = [
                    f.replace("wiki_faiss", "passages_meta").replace(".index", ".pkl")
                    for f in shard_files
                ]
                self._multi_shard = True
            else:
                raise FileNotFoundError(
                    f"No merged index at {index_path} and no shards matching {shard_pattern}"
                )
        else:
            print(f"Loading FAISS index from {index_path}...")
            self.index = faiss.read_index(index_path)
            print(f"Loading metadata from {meta_path}...")
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            self.passages = meta["texts"]
            self.passage_ids = meta["ids"]
            model_name = meta.get("model", model_name)
            self._multi_shard = False
        # ─────────────────────────────────────────────────────────────────────

        print(f"Loading encoder: {model_name}")
        self.model_name = model_name
        self.is_openai = model_name.startswith("text-embedding")

        if self.is_openai:
            import openai
            self.client = openai.OpenAI()
            self._encode_extra = {}
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            if sys.platform == "darwin":
                self.model.to("cpu")
            self._encode_extra = {"device": "cpu"} if sys.platform == "darwin" else {}

        if not self._multi_shard:
            print(f"Retriever ready: {self.index.ntotal} passages indexed")
        else:
            print(f"Retriever ready: {len(self._shard_index_files)} shards (multi-shard mode)")

    def _encode_query(self, query: str) -> np.ndarray:
        """Encode a single query to a vector."""
        if self.is_openai:
            res = self.client.embeddings.create(
                input=[query], model=self.model_name, dimensions=768
            )
            return np.array([res.data[0].embedding], dtype=np.float32)
        else:
            return self.model.encode(
                [query], normalize_embeddings=True,
                convert_to_numpy=True, **self._encode_extra
            ).astype(np.float32)

    def retrieve(self, query: str, k: int = 5) -> list:
        import faiss
        query_vec = self._encode_query(query)

        if not self._multi_shard:
            # Single merged index path
            if isinstance(self.index, faiss.IndexIVF):
                self.index.nprobe = 10
            scores, indices = self.index.search(query_vec, k)
            results = []
            for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx >= 0:
                    results.append({
                        "text":  self.passages[idx],
                        "id":    self.passage_ids[idx],
                        "score": float(score),
                        "rank":  rank + 1
                    })
            return results

        # ── MULTI-SHARD SEARCH ────────────────────────────────────────────────
        # Search each shard one at a time; keep global top-k
        all_candidates = []
        for idx_file, meta_file in zip(self._shard_index_files, self._shard_meta_files):
            shard = faiss.read_index(idx_file)
            with open(meta_file, "rb") as f:
                meta = pickle.load(f)
            shard_passages = meta["texts"]
            shard_ids = meta["ids"]

            if isinstance(shard, faiss.IndexIVF):
                shard.nprobe = 10
            scores, indices = shard.search(query_vec, k)

            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0:
                    all_candidates.append({
                        "text":  shard_passages[idx],
                        "id":    shard_ids[idx],
                        "score": float(score),
                    })
            del shard, shard_passages, shard_ids  # Free RAM immediately

        # Sort all candidates globally and return top-k
        all_candidates.sort(key=lambda x: x["score"], reverse=True)
        for rank, r in enumerate(all_candidates[:k]):
            r["rank"] = rank + 1
        return all_candidates[:k]


    def retrieve_batch(self, queries: list, k: int = 5) -> list:
        if getattr(self, "is_openai", False):
            clean_queries = [q if len(q.strip()) > 0 else "empty" for q in queries]
            res = self.client.embeddings.create(input=clean_queries, model=self.model_name)
            query_vecs = np.array([d.embedding for d in res.data])
        else:
            query_vecs = self.model.encode(
                queries,
                normalize_embeddings=True,
                convert_to_numpy=True,
                batch_size=32 if sys.platform == "darwin" else 64,
                **self._encode_extra,
            )

        if isinstance(self.index, faiss.IndexIVF):
            self.index.nprobe = 10

        scores_batch, indices_batch = self.index.search(query_vecs.astype(np.float32), k)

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
    parser = argparse.ArgumentParser(description="Retrieval utilities (OpenAI)")
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--passages-path", type=str, default="data/wiki_passages")
    parser.add_argument("--passages-limit", type=int, default=None)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--test-query", type=str, default=None)
    parser.add_argument("--openai", action="store_true", default=True)
    parser.add_argument("--openai-model", type=str, default="text-embedding-3-small")
    args = parser.parse_args()

    if args.build_index:
        build_faiss_index(
            passages_path=args.passages_path,
            limit=args.passages_limit,
            batch_size=args.batch_size,
            model_name=args.openai_model,
            start_idx=args.start_idx,
            end_idx=args.end_idx
        )

    if args.test_query:
        retriever = PassageRetriever(model_name=args.openai_model)
        results = retriever.retrieve(args.test_query, k=5)
        for r in results:
            print(f"\nRank {r['rank']} (score={r['score']:.4f}):")
            print(f"  {r['text'][:300]}")
