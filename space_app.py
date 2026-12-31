"""The app on a Hugging Face ZeroGPU Space: the same FastAPI app and page as on the laptop, with the two GPU
steps (query embedding, reranking) sent to ZeroGPU.

ZeroGPU lends a GPU only while a @spaces.GPU function runs, in a forked process that already has the models, so
only the texts and the scores travel. spaces' middleware tells it who is asking: the visitor's own daily quota
is used.

Expects two mounts: /icai-index (the private index dataset, read-only; copied to local disk at the start) and
/state (the private counters bucket: this copy writes /state/space, the laptop writes /state/laptop).
Secrets: ANTHROPIC_API_KEY, GEMINI_API_KEY, APP_ACCESS_CODE; optional HAIKU_SPEND_CAP_USD. If one is missing,
only a page naming it is served: without the access code anyone could spend the API credit.
"""
from __future__ import annotations

import spaces  # before torch: it replaces torch's CUDA start-up

import contextvars
import os
import shutil
import threading
import time
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener
from pathlib import Path

INDEX_MOUNT, STATE_MOUNT = Path("/icai-index"), Path("/state")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")         # the GPU process is forked
os.environ["SYSTEM"] = "phase5"          # Hugging Face sets SYSTEM=spaces, and config.py reads that name
os.environ.setdefault("ICAI_COUNTERS_DIR", str(STATE_MOUNT / "space"))
os.environ.setdefault("ICAI_OTHER_COUNTERS_DIR", str(STATE_MOUNT / "laptop"))

import uvicorn
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

import app as icai
import config
from retrieve import Retriever

REQUIRED = ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "APP_ACCESS_CODE")
GPU_MAX_S, GPU_IDLE_S = 20, 0.5       # seconds asked for per GPU session; given back after this long without work
RETRIEVER: Retriever | None = None


def gpu_work(kind: str, data) -> list:
    return Retriever.embed(RETRIEVER, data) if kind == "embed" else Retriever.score(RETRIEVER, data)


@spaces.GPU(duration=GPU_MAX_S)
def gpu_session(address, key: bytes) -> None:
    """Runs in the GPU process: does the jobs the app sends through a local socket. Ends, and so gives the GPU
    back, when none came for GPU_IDLE_S (an LLM call is running) or before the requested time is over."""
    t0 = time.time()
    with Client(address, authkey=key) as app_side:
        while time.time() - t0 < GPU_MAX_S - 5 and app_side.poll(GPU_IDLE_S):
            try:
                kind, data = app_side.recv()
            except (EOFError, OSError):           # the question is finished
                return
            t1 = time.time()
            try:
                app_side.send((gpu_work(kind, data), time.time() - t1, None))
            except Exception as exc:
                app_side.send((None, 0.0, f"{type(exc).__name__}: {exc}"))


class Gpu:
    """The GPU steps of one question. Getting a GPU takes seconds, a search on it about one, so one GPU serves
    all searches that follow each other. Counts the seconds for the trace; held_s is about what the visitor's
    daily quota is charged."""

    def __init__(self):
        self.conn = self.thread = self.error = None
        self.reset()

    def reset(self) -> None:
        self.close()
        self.sessions, self.searches, self.work, self.wait, self.held = 0, 0, 0.0, 0.0, 0.0

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        if self.thread is not None:
            self.thread.join()              # the GPU is given back and its time counted
            self.thread = None

    def _open(self) -> None:
        t0, key, self.error = time.time(), os.urandom(16), None
        with Listener(authkey=key) as listener:
            address, connected = listener.address, {}

            def hold() -> None:
                try:
                    gpu_session(address, key)
                except Exception as exc:                          # no GPU, quota used up, or stopped by ZeroGPU
                    self.error = exc
                    try:
                        Client(address, authkey=key).close()        # ends the accept() below
                    except (OSError, EOFError, AuthenticationError):
                        pass                                      # the session had already connected
                self.held += time.time() - connected.get("at", time.time())

            # in a copy of the request's context, which tells ZeroGPU who is asking
            self.thread = threading.Thread(target=contextvars.copy_context().run, args=(hold,), daemon=True)
            self.thread.start()
            self.conn = listener.accept()
            connected["at"] = time.time()
        self.sessions += 1
        self.wait += time.time() - t0

    def run(self, kind: str, data) -> list:
        for _ in range(2):                  # a session that ended while idle: once more in a new one
            if self.conn is None:
                self._open()
            try:
                self.conn.send((kind, data))
                out, work, error = self.conn.recv()
            except (EOFError, OSError):
                self.close()
                if self.error is not None:
                    raise self.error
                continue
            if error:
                raise RuntimeError(f"GPU step failed: {error}")
            self.work += work
            self.searches += kind != "embed"
            return out
        raise RuntimeError("the GPU session ended twice before it answered")

    def summary(self) -> dict:
        self.close()
        return {"sessions": self.sessions, "reranks": self.searches, "work_s": round(self.work, 2),
                "held_s": round(self.held, 2), "wait_s": round(self.wait, 2)}


class SpaceRetriever(Retriever):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gpu = Gpu()

    def embed(self, query: str) -> list[list[float]]:
        return self.gpu.run("embed", query)

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        return self.gpu.run("rerank", pairs)


def load() -> SpaceRetriever:
    t0 = time.time()
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copytree(INDEX_MOUNT, config.DATA_DIR, dirs_exist_ok=True)
    print(f"[space] index copied in {time.time() - t0:.0f} s", flush=True)
    r = SpaceRetriever(("study",))
    _ = (r.embedder, r.reranker)
    r._sparse("goodwill", {}, 1)                                  # first use of the CPU parts, no GPU needed
    for col in r.dense.values():
        col.query(query_embeddings=[[0.01] * 1024], n_results=1)
    icai.warm_up_llm()
    print(f"[space] ready after {time.time() - t0:.0f} s", flush=True)
    return r


def setup_page(missing: list[str]) -> FastAPI:
    web = FastAPI()

    @web.get("/{path:path}")
    def page(path: str) -> PlainTextResponse:
        return PlainTextResponse("Not set up yet. Add these secrets in the Space settings: " + ", ".join(missing), 503 if path else 200)
    return web


def main() -> None:
    global RETRIEVER
    missing = [n for n in REQUIRED if not os.environ.get(n, "").strip()]
    if missing:
        print(f"[space] missing secrets: {', '.join(missing)}", flush=True)
        web = setup_page(missing)
    else:
        RETRIEVER = load()
        icai.allow_answer_model()
        web = icai.create_app(RETRIEVER)
    web.add_middleware(spaces.zero.ZeroGPUMiddleware)             # also reports the start to ZeroGPU
    # Hugging Face adds the real visitor address last in X-Forwarded-For and forwards from 10.x: uvicorn then takes
    # that one, not an address the visitor wrote there, so the limit on wrong codes holds
    uvicorn.run(web, host="0.0.0.0", port=7860, proxy_headers=True, forwarded_allow_ips="10.0.0.0/8")


if __name__ == "__main__":
    main()
