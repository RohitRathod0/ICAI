"""The same two GPU steps (query embedding, reranking) on Modal, for when ZeroGPU gives the Space no GPU.

Same models, precision and code as everywhere else (retrieve.Retriever.embed / score), on a T4. Only the query
and the candidate chunks' text are sent, for the length of a call; nothing is stored there.

    python -m modal setup                  # once: sign in
    python -m modal deploy modal_gpu.py    # the Space then needs the secrets MODAL_TOKEN_ID and MODAL_TOKEN_SECRET

Without a call for SCALEDOWN_S the container stops, and costs nothing until the next one starts.
"""
from __future__ import annotations

import time

import modal

APP, SCALEDOWN_S = "icai-search-gpu", 60


def download_models() -> None:
    from retrieve import Retriever

    r = Retriever.__new__(Retriever)
    _ = (r.embedder, r.reranker)


image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.10.0", "sentence-transformers==6.3.0", "transformers==5.27.1", "accelerate==1.16.0")
         .env({"ICAI_DATA_DIR": "/tmp", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_python_source("config", "index", "retrieve", copy=True)
         .run_function(download_models))             # the weights become part of the image: a faster start
app = modal.App(APP, image=image)


@app.cls(gpu="T4", scaledown_window=SCALEDOWN_S, max_containers=1, timeout=120)
class Search:
    @modal.enter()
    def load(self) -> None:
        import torch
        from retrieve import Retriever

        if not torch.cuda.is_available():
            raise RuntimeError("no GPU in this container")       # never the slow, slightly different CPU path
        self.retriever = Retriever.__new__(Retriever)            # the models only: the index stays on the Space
        _ = (self.retriever.embedder, self.retriever.reranker)

    @modal.method()
    def run(self, kind: str, data) -> tuple[list, float]:
        t0 = time.time()
        out = self.retriever.embed(data) if kind == "embed" else self.retriever.score(data)
        return out, time.time() - t0


def call(kind: str, data) -> tuple[list, float]:
    """Used by space_app.py: run one step on the deployed app. -> (result, seconds of work)."""
    return modal.Cls.from_name(APP, "Search")().run.remote(kind, data)
