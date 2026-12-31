"""Phase 2b - Hybrid retrieval: BM25 + dense -> reciprocal rank fusion -> cross-encoder rerank.

retrieve(query, filters, k) returns the top-k chunks (dicts from chunks.jsonl plus scores).
  filters: level, subject (str or list), part, framework ("AS" / "Ind AS"), doc_id
  diversity: at most MAX_PER_DOC chunks per doc_id in the final top-k.

The reranker reads breadcrumb + pipe-free text with max_length RERANK_MAX_LENGTH (1024),
so the lower half of long chunks is not cut off.

Usage:
    python retrieve.py "What is the treatment of borrowing costs?" --level "CA Inter" -k 5
    python retrieve.py "deduction under section 80C" --subject "Section A Taxation"
    python retrieve.py "..." --collections study qa     # include the Q&A docs
"""
from __future__ import annotations

import argparse
import os
from contextlib import contextmanager
from pathlib import Path
import json
import pickle
import time
from functools import cached_property

import numpy as np

import config
from index import bm25_tokens, chroma_client, chroma_name, clean_text, load_chunks, load_embedder

FILTER_KEYS = ("level", "subject", "part", "framework", "doc_id")


def _matches(chunk: dict, filters: dict) -> bool:
    for k, v in filters.items():
        if v in (None, "", []):
            continue
        allowed = v if isinstance(v, (list, tuple, set)) else [v]
        if chunk.get(k) not in allowed:
            return False
    return True


def _chroma_where(filters: dict) -> dict | None:
    conds = []
    for k, v in filters.items():
        if v in (None, "", []):
            continue
        if isinstance(v, (list, tuple, set)):
            conds.append({k: {"$in": list(v)}})
        else:
            conds.append({k: v})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


MODEL_LOAD_LOCK = config.DATA_DIR / ".model_load.lock"
LOCK_STALE_S = 600


@contextmanager
def model_load_lock(path: Path = MODEL_LOAD_LOCK, poll: float = 2.0):
    """Cross-process lock around loading the GPU models, so two eval runs never load them at
    the same moment (two at once ran out of RAM: "paging file is too small"). A lock older
    than LOCK_STALE_S is from a dead process and is taken over."""
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime > LOCK_STALE_S:
                    path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            time.sleep(poll)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


class Retriever:
    def __init__(self, collections: tuple[str, ...] = ("study",)):
        self.collections = collections
        self.chunks = {c["chunk_id"]: c for c in load_chunks()}
        self.bm25 = {}
        for name in collections:
            with (config.INDEX_DIR / f"bm25_{name}.pkl").open("rb") as f:
                self.bm25[name] = pickle.load(f)
        client = chroma_client()
        self.dense = {name: client.get_collection(chroma_name(name)) for name in collections}

    @cached_property
    def embedder(self):
        with model_load_lock():
            return load_embedder()

    @cached_property
    def reranker(self):
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        kwargs = {"torch_dtype": torch.float16, "device_map": "cuda"} if device == "cuda" else {}
        with model_load_lock():
            return CrossEncoder(config.RERANK_MODEL, max_length=config.RERANK_MAX_LENGTH,
                                device=device, model_kwargs=kwargs)

    # -- the two GPU steps (space_app.py runs them on ZeroGPU) ----------------
    def embed(self, query: str) -> list[list[float]]:
        return self.embedder.encode([query], normalize_embeddings=True).tolist()

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(s) for s in self.reranker.predict(pairs, batch_size=8, show_progress_bar=False)]

    # -- candidate generation ------------------------------------------------
    def _sparse(self, query: str, filters: dict, n: int) -> list[str]:
        toks = bm25_tokens(query)
        ranked: list[tuple[float, str]] = []
        for name in self.collections:
            idx = self.bm25[name]
            scores = idx["bm25"].get_scores(toks)
            for i in np.argsort(-scores)[: n * 20]:   # over-fetch, then filter
                if scores[i] <= 0:
                    break
                cid = idx["ids"][i]
                if _matches(self.chunks[cid], filters):
                    ranked.append((float(scores[i]), cid))
        ranked.sort(reverse=True)
        return [cid for _, cid in ranked[:n]]

    def _dense(self, query: str, filters: dict, n: int) -> list[str]:
        vec = self.embed(query)
        where = _chroma_where({k: v for k, v in filters.items() if k in FILTER_KEYS})
        ranked: list[tuple[float, str]] = []
        for col in self.dense.values():
            res = col.query(query_embeddings=vec, n_results=n, where=where)
            ranked += [(d, cid) for d, cid in zip(res["distances"][0], res["ids"][0])]
        ranked.sort()
        return [cid for _, cid in ranked[:n]]

    def rerank(self, query: str, chunk_ids: list[str], pre_n: int = config.RERANK_TOP_N) -> list[dict]:
        """Cross-encoder ranking of given chunks (e.g. from a reference node). Above pre_n
        candidates, keep the pre_n with the best BM25 score for the query first."""
        ids = [c for c in dict.fromkeys(chunk_ids) if c in self.chunks]
        if len(ids) > pre_n:
            toks = bm25_tokens(query)
            bm = {}
            for idx in self.bm25.values():
                pos = {cid: i for i, cid in enumerate(idx["ids"])}
                wanted = [c for c in ids if c in pos]
                if wanted:
                    scores = idx["bm25"].get_batch_scores(toks, [pos[c] for c in wanted])
                    bm.update(zip(wanted, scores))
            ids = sorted(ids, key=lambda c: -bm.get(c, 0.0))[:pre_n]
        if not ids:
            return []
        scores = self.score([(query, clean_text(self.chunks[c])) for c in ids])
        return [{**self.chunks[c], "rerank_score": float(sc)}
                for sc, c in sorted(zip(scores, ids), key=lambda x: -x[0])]

    # -- public API ----------------------------------------------------------
    def retrieve(self, query: str, filters: dict | None = None, k: int = config.FINAL_K,
                 trace: dict | None = None) -> list[dict]:
        filters = {key: v for key, v in (filters or {}).items() if key in FILTER_KEYS}
        t0 = time.time()
        sparse = self._sparse(query, filters, config.SPARSE_TOP_N)
        dense = self._dense(query, filters, config.DENSE_TOP_N)

        fused: dict[str, float] = {}
        for ranking in (sparse, dense):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (config.RRF_K + rank + 1)
        candidates = sorted(fused, key=fused.get, reverse=True)[: config.RERANK_TOP_N]
        if not candidates:
            return []

        pairs = [(query, clean_text(self.chunks[cid])) for cid in candidates]
        scores = self.score(pairs)
        order = sorted(zip(scores, candidates), key=lambda x: -x[0])

        out, per_doc = [], {}
        for score, cid in order:
            c = self.chunks[cid]
            if per_doc.get(c["doc_id"], 0) >= config.MAX_PER_DOC:
                continue
            per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
            out.append({**c, "rerank_score": float(score), "rrf_score": fused[cid],
                        "in_sparse": cid in sparse, "in_dense": cid in dense})
            if len(out) == k:
                break
        if trace is not None:
            trace.update({"query": query, "filters": filters, "n_sparse": len(sparse),
                          "n_dense": len(dense), "n_candidates": len(candidates),
                          "chunk_ids": [c["chunk_id"] for c in out],
                          "seconds": round(time.time() - t0, 2)})
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=config.FINAL_K)
    ap.add_argument("--level")
    ap.add_argument("--subject")
    ap.add_argument("--framework", choices=["AS", "Ind AS"])
    ap.add_argument("--collections", nargs="+", default=["study"])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    r = Retriever(tuple(args.collections))
    trace: dict = {}
    hits = r.retrieve(args.query, {"level": args.level, "subject": args.subject,
                                   "framework": args.framework}, args.k, trace)
    if args.json:
        print(json.dumps({"trace": trace, "hits": hits}, ensure_ascii=False, indent=2))
        return
    print(f"{trace['seconds']}s, {trace['n_candidates']} candidates reranked")
    for h in hits:
        where = "+".join(n for n, f in (("bm25", h["in_sparse"]), ("dense", h["in_dense"])) if f)
        print(f"{h['rerank_score']:6.3f} [{where}] {h['chunk_id']}  "
              f"{' > '.join(h['heading_path'])[:90]}")
        print("        " + h["text"][:160].replace("\n", " "))


if __name__ == "__main__":
    main()
