"""Phase 2a - Indexing: chunks.jsonl -> BM25 + dense (Chroma) indexes.

Two collections, kept apart so the Q&A docs (the eval set) can be left out at eval time:
  study - study material
  qa    - suggested answers and model test papers

BM25 runs over a cleaned copy of each chunk: heading breadcrumb + text with the table
pipes removed, so labels split into cells ("Gross | Margin") still match "gross margin".
Dense vectors are bge-m3 embeddings of breadcrumb + text, stored in Chroma with the
chunk metadata so retrieval can filter on level / subject / framework.

Usage:
    python index.py                 # build both indexes for both collections
    python index.py --only bm25     # rebuild just BM25 (seconds)
    python index.py --batch 8       # smaller embedding batches if the GPU runs out of memory
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import time

import config

_STOP = set("""a an the of to in on for and or is are was were be been by with as at from that
this which it its into than then there their such any all not no can may shall will""".split())
_TOKEN_RE = re.compile(r"[a-z0-9]+")
META_FIELDS = ("doc_id", "level", "subject", "part", "chapter", "unit", "doc_type",
               "exam_session", "framework")


def clean_text(chunk: dict) -> str:
    """Breadcrumb + text with table pipes and extra spaces removed (used for BM25 and rerank)."""
    body = re.sub(r"\s*\|\s*", " ", chunk["text"])
    crumb = " > ".join(chunk.get("heading_path") or [])
    return re.sub(r"[ \t]+", " ", f"{crumb}\n{body}" if crumb else body).strip()


def bm25_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


def dense_text(chunk: dict) -> str:
    crumb = " > ".join(chunk.get("heading_path") or [])
    return f"{crumb}\n{chunk['text']}" if crumb else chunk["text"]


def chroma_meta(chunk: dict) -> dict:
    # Chroma metadata values must be str/int/float/bool: store missing values as "".
    return {k: (chunk.get(k) or "") for k in META_FIELDS}


def load_chunks() -> list[dict]:
    with config.CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def split_collections(chunks: list[dict]) -> dict[str, list[dict]]:
    return {name: [c for c in chunks if c["doc_type"] in types]
            for name, types in config.COLLECTIONS.items()}


def build_bm25(name: str, chunks: list[dict]) -> None:
    from rank_bm25 import BM25Okapi

    t0 = time.time()
    tokens = [bm25_tokens(clean_text(c)) for c in chunks]
    bm25 = BM25Okapi(tokens)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with (config.INDEX_DIR / f"bm25_{name}.pkl").open("wb") as f:
        pickle.dump({"ids": [c["chunk_id"] for c in chunks], "bm25": bm25}, f)
    print(f"[bm25] {name}: {len(chunks)} chunks in {time.time() - t0:.1f}s")


def load_embedder():
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {"torch_dtype": torch.float16, "device_map": "cuda"} if device == "cuda" else {}
    model = SentenceTransformer(config.EMBED_MODEL, device=device, model_kwargs=kwargs)
    model.max_seq_length = config.EMBED_MAX_SEQ
    return model


def chroma_name(collection: str) -> str:
    return f"icai_{collection}"      # Chroma needs names of 3+ characters


def chroma_client():
    import chromadb

    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def build_dense(name: str, chunks: list[dict], model, batch: int) -> None:
    client = chroma_client()
    try:
        client.delete_collection(chroma_name(name))
    except Exception:
        pass
    col = client.create_collection(chroma_name(name), metadata={"hnsw:space": "cosine"})
    # Embed longest-first in sorted order so batches have similar lengths (less padding).
    order = sorted(range(len(chunks)), key=lambda i: -chunks[i]["n_tokens"])
    t0 = time.time()
    step = 256
    for s in range(0, len(order), step):
        part = [chunks[i] for i in order[s:s + step]]
        vecs = model.encode([dense_text(c) for c in part], batch_size=batch,
                            normalize_embeddings=True, show_progress_bar=False)
        col.add(ids=[c["chunk_id"] for c in part], embeddings=vecs.tolist(),
                metadatas=[chroma_meta(c) for c in part])
        done = min(s + step, len(order))
        print(f"[dense] {name}: {done}/{len(order)}  ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["bm25", "dense"])
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    cols = split_collections(load_chunks())
    if args.only != "dense":
        for name, chunks in cols.items():
            build_bm25(name, chunks)
    if args.only != "bm25":
        model = load_embedder()
        for name, chunks in cols.items():
            build_dense(name, chunks, model, args.batch)


if __name__ == "__main__":
    main()
