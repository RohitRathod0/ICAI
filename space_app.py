"""The app on a Hugging Face ZeroGPU Space: the same FastAPI app and page as on the laptop, with the two GPU
steps (query embedding, reranking) sent to ZeroGPU.

ZeroGPU lends a GPU only while a @spaces.GPU function runs, in a forked process that already has the models, so
only the texts and the scores travel. The page asks through Gradio (space_gradio.py), which tells ZeroGPU who is
asking: a signed-in visitor's own daily quota is used.

Expects two mounts: /icai-index (the private index dataset, read-only; copied to local disk at the start) and
/state (the private counters bucket: this copy writes /state/space, the laptop writes /state/laptop).
Secrets: ANTHROPIC_API_KEY, GEMINI_API_KEY, APP_ACCESS_CODE; optional HAIKU_SPEND_CAP_USD, and MODAL_TOKEN_ID +
MODAL_TOKEN_SECRET for the second GPU (modal_gpu.py). If one is missing,
only a page naming it is served: without the access code anyone could spend the API credit.
"""
from __future__ import annotations

import spaces  # before torch: it replaces torch's CUDA start-up

import base64
import contextvars
import json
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
import space_gradio
from retrieve import Retriever

REQUIRED = ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "APP_ACCESS_CODE")
# Seconds asked for per GPU run: ZeroGPU compares them with what the visitor has left and stops a longer run.
# Measured: 1.3 s for a narrow question, about 0.35 s per further search, plus the sufficiency checks in between
# (1 to 3 s each), and 1 to 2 s to start. A run takes no more work in its last GPU_MARGIN_S.
# A question with many sufficiency checks used up 15 s and took a second run, so it asks for 25; only the time really
# held counts. The searches for parts the answer left uncovered (verify.py) come after the answer: a short run of their own.
GPU_NARROW_S, GPU_S, GPU_REPAIR_S, GPU_MARGIN_S = 6, 25, 8, 3
RETRIEVER: Retriever | None = None


def gpu_work(kind: str, data) -> list:
    return Retriever.embed(RETRIEVER, data) if kind == "embed" else Retriever.score(RETRIEVER, data)


@spaces.GPU(duration=lambda address, key, seconds: seconds)
def gpu_session(address, key: bytes, seconds: int) -> None:
    """Runs in the GPU process: does the jobs the app sends through a local socket, until the app closes it or
    the time asked for is nearly over."""
    end = time.time() + seconds - GPU_MARGIN_S
    with Client(address, authkey=key) as app_side:
        while app_side.poll(max(0.0, end - time.time())):
            try:
                kind, data = app_side.recv()
            except (EOFError, OSError):           # the searches are finished
                return
            t0 = time.time()
            try:
                app_side.send((gpu_work(kind, data), time.time() - t0, None))
            except Exception as exc:
                app_side.send((None, 0.0, f"{type(exc).__name__}: {exc}"))


def visitor() -> str:
    """Who this request's GPU time is charged to, as ZeroGPU will see it. Says nothing about who the user is."""
    token = {k.lower(): v for k, v in spaces.zero.context.get().headers.items()}.get("x-ip-token")
    if not token:
        return "none"
    try:
        part = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except (IndexError, ValueError):
        return "unreadable"
    if claims.get("error"):
        print(f"[gpu] the visitor's token carries an error: {str(claims['error'])[:100]}", flush=True)
    return "user" if claims.get("user") else "anonymous"


class Gpu:
    """The GPU steps of one question. ZeroGPU limits both the runs and the seconds per visitor, so a question
    takes one GPU and keeps it from its first search to its last, and gives it back before the answer is
    written. When ZeroGPU refuses, the rest of the question runs on Modal; if that fails too: GpuBusy."""

    def __init__(self):
        self.conn = self.thread = self.error = None
        self.fresh_pass = None              # set by app.start_question: asks the page for a new GPU pass
        self.reset()

    def reset(self) -> None:
        """A new question: called in the context of its request."""
        self.close()
        self.seconds, self.path, self.refused, self.visitor = GPU_S, "ZeroGPU", None, visitor()
        self.pass_old = False
        self.runs, self.searches, self.work, self.wait, self.held, self.modal_calls = 0, 0, 0.0, 0.0, 0.0, 0

    def stage(self, event: dict) -> None:
        """Follows the question's progress: a narrow question needs one search, and no search follows these stages."""
        if event.get("stage") == "route" and event.get("route") == "narrow":
            self.seconds = GPU_NARROW_S
        elif event.get("stage") in ("answering", "mapping", "reducing", "completing"):
            self.close()
        elif event.get("stage") == "repairing" and self.conn is None:
            self.seconds, self.pass_old = GPU_REPAIR_S, True        # the answer took longer than the 60 s a pass lasts

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        if self.thread is not None:
            self.thread.join()              # the GPU is given back and its time counted
            self.thread = None

    def _open(self) -> None:
        context = self.fresh_pass() if self.pass_old and self.fresh_pass else None
        self.pass_old = False
        t0, key, self.error = time.time(), os.urandom(16), None
        with Listener(authkey=key) as listener:
            address, connected = listener.address, {}

            def hold() -> None:
                try:
                    gpu_session(address, key, self.seconds)
                except Exception as exc:                          # no GPU, quota used up, or stopped by ZeroGPU
                    self.error = exc
                    try:
                        Client(address, authkey=key).close()        # ends the accept() below
                    except (OSError, EOFError, AuthenticationError):
                        pass                                      # the session had already connected
                self.held += time.time() - connected.get("at", time.time())

            # in a copy of the request's context, which tells ZeroGPU who is asking
            self.thread = threading.Thread(target=(context or contextvars.copy_context()).run, args=(hold,), daemon=True)
            self.thread.start()
            self.conn = listener.accept()
            connected["at"] = time.time()
        self.wait += time.time() - t0

    def _zero(self, kind: str, data) -> tuple[list, float]:
        for _ in range(2):                  # a run whose time was over between two searches: once more in a new one
            opened = self.conn is None
            if opened:
                self._open()
            try:
                self.conn.send((kind, data))
                out, work, error = self.conn.recv()
            except (EOFError, OSError):
                self.close()
                if self.error is not None:
                    raise self.error
                continue
            self.runs += opened
            if error:
                raise RuntimeError(f"GPU step failed: {error}")
            return out, work
        raise RuntimeError("the GPU run ended twice before it answered")

    def _modal(self, kind: str, data) -> tuple[list, float]:
        if not (os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET")):
            raise icai.GpuBusy(f"ZeroGPU: {self.refused}. Modal: not set up", self.visitor)
        import modal_gpu

        try:
            out = modal_gpu.call(kind, data)
        except Exception as exc:
            print(f"[gpu] Modal failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            raise icai.GpuBusy(f"ZeroGPU: {self.refused}. Modal: {type(exc).__name__}", self.visitor) from exc
        self.modal_calls += 1
        return out

    def run(self, kind: str, data) -> list:
        if self.path == "ZeroGPU":
            try:
                out, work = self._zero(kind, data)
            except Exception as exc:
                self.close()
                self.path, self.refused = "Modal", f"{type(exc).__name__}: {str(exc)[:160]}"
                print(f"[gpu] ZeroGPU refused (visitor={self.visitor}): {self.refused}", flush=True)
        if self.path == "Modal":
            out, work = self._modal(kind, data)
        self.work += work
        self.searches += kind != "embed"
        return out

    def summary(self) -> dict:
        self.close()
        s = {"path": self.path, "visitor": self.visitor, "runs": self.runs, "held_s": round(self.held, 2),
             "work_s": round(self.work, 2), "wait_s": round(self.wait, 2), "asked_s": self.seconds,
             "reranks": self.searches, "modal_calls": self.modal_calls, "refused": self.refused}
        print("[gpu] " + " ".join(f"{k}={v}" for k, v in s.items() if v is not None), flush=True)
        return s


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
        web = space_gradio.mount(icai.create_app(RETRIEVER), visitor)
    if not any(m.cls is spaces.zero.ZeroGPUMiddleware for m in web.user_middleware):       # mounting Gradio adds it
        web.add_middleware(spaces.zero.ZeroGPUMiddleware)         # also reports the start to ZeroGPU
    # Hugging Face adds the real visitor address last in X-Forwarded-For and forwards from 10.x: uvicorn then takes
    # that one, not an address the visitor wrote there, so the limit on wrong codes holds
    uvicorn.run(web, host="0.0.0.0", port=7860, proxy_headers=True, forwarded_allow_ips="10.0.0.0/8")


if __name__ == "__main__":
    main()
