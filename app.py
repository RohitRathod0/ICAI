"""Phase 6 - FastAPI app: ask a question, get a cited answer, with live progress.

    POST /ask {"question": "..."}      -> {answer, citations, unverified_refs, coverage, trace, seconds,
                                           fallback, answered_by}
    GET  /ask/stream?question=...      -> Server-Sent Events: routing, route, planning, sub_questions,
                                          retrieving, sufficiency, following_refs / rewriting,
                                          answering, verifying, repairing (per uncovered part),
                                          completing, then done (the /ask payload) or error.
                                          A "wide" question instead streams breadth_retrieving,
                                          docs_found, mapping (doc i/N), reducing. "fallback": the
                                          answer model failed and Haiku takes over. "renew" (Space only):
                                          the wait for a turn was too long, ask again.
    GET  /health                       -> system, effort, models per role, retriever state, Gemini calls today
    POST /access {"code": "..."}       -> sets the access cookie (see below)
    GET  /                             -> static/index.html

With APP_ACCESS_CODE set, /ask and /ask/stream answer 401 without the code: the page sends it once to /access
and gets a cookie, scripts send it as the header X-Access-Code. After ACCESS_MAX_WRONG wrong codes an address
has to wait (429). /health then only says that the app is up.

The system (baseline | phase4 | phase5) comes from config.APP_SYSTEM (env SYSTEM, default
phase5) and the reasoning effort from config.REASONING_EFFORT (env REASONING_EFFORT). With
config.APP_ROUTER (default on; env ROUTER=0 turns it off) phase4/phase5 first ask the router (its own
call): "narrow" questions take the baseline path, all others the system's own path. A request with
wide=true (the page's wide-mode checkbox) takes the map-reduce path in wide.py instead: a manual
override, available with any system.

config.APP_ANSWER_MODEL (gemini-helium) writes the final answer in one call; if that call fails for any reason,
Claude Haiku answers from the same sources. The router, planner and sufficiency check, and all of wide mode, run on
Haiku. The retrieval models load once at startup; questions run one at a time because they share the GPU.

Run:
    ./.venv/Scripts/python -m uvicorn app:app --port 8000
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import hmac
import json
import queue
import re
import secrets
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

import agent
import answer as answer_mod
import config
import counters
import llm

SYSTEMS = ("baseline", "phase4", "phase5")
STATIC_DIR = Path(__file__).resolve().parent / "static"
KEEPALIVE_S = 15          # SSE comment sent while a slow LLM call runs, so proxies keep the stream

# Short paper names for citation labels: "Final / FR / Ch 13-U2 / para 5.5".
SUBJECT_ABBR = {
    "Financial Reporting": "FR",
    "Advanced Financial Management": "AFM",
    "Advanced Auditing, Assurance and Professional Ethics": "Audit",
    "Direct Tax Laws & International Taxation": "DT",
    "Indirect Tax Laws": "IDT",
    "Advanced Accounting": "AA",
    "Auditing & Ethics": "Audit",
    "Corporate & Other Laws": "Law",
    "Cost and Management Accounting": "CMA",
    "Financial Management and Strategic Management": "FM-SM",
    "Section A Taxation": "Tax-A",
    "Section B Taxation": "Tax-B",
    "Taxation": "Tax",
}


def subject_abbr(subject: str) -> str:
    if subject in SUBJECT_ABBR:
        return SUBJECT_ABBR[subject]
    return "".join(w[0] for w in re.findall(r"[A-Za-z0-9]+", subject) if w[0].isupper() or w[0].isdigit()) or subject


def citation_label(chunk: dict) -> str:
    """answer.citation_tag with the subject abbreviated and no brackets."""
    return answer_mod.citation_tag({**chunk, "subject": subject_abbr(chunk["subject"])})[1:-1]


class GpuBusy(RuntimeError):
    """On the Space: neither GPU could run the search (space_app.py)."""

    def __init__(self, message: str, visitor: str = ""):
        super().__init__(message)
        self.visitor = visitor


def friendly_error(exc: Exception) -> dict:
    """{title, hint} in plain words for the page; the technical message is sent next to them."""
    msg, status = str(exc), getattr(exc, "status_code", None)
    if "spend cap" in msg:
        return {"title": "The spending limit for this app has been reached",
                "hint": "No more answers can be written until the limit (HAIKU_SPEND_CAP_USD) is raised."}
    if isinstance(exc, GpuBusy):
        own = ("" if exc.visitor == "user" else " Opening the app on its huggingface.co page while signed in to a free "
               "account gives you your own GPU time.")
        return {"title": "Temporarily busy", "hint": "No GPU is free for the search. Retry in a minute." + own}
    if re.search(r"No \w+ key", msg) or status in (401, 403) or "AuthenticationError" in msg:
        return {"title": "The answer model is not set up",
                "hint": "Its API key is missing or was not accepted. Check the .env file, then restart the app."}
    if "RateLimitError" in msg or status == 429:
        return {"title": "The answer model is busy", "hint": "Wait a minute, then try again."}
    if isinstance(exc, llm.DailyLimitError) and not isinstance(exc, llm.HaikuStop):
        return {"title": "The answer model has reached its limit for today",
                "hint": "The limit resets daily. Try again tomorrow, or switch to another model."}
    if "Haiku refused" in msg:
        return {"title": "The model declined to answer this question", "hint": "Try wording it differently."}
    if "API error" in msg or status in (408, 500, 502, 503, 504) or "Connection" in type(exc).__name__:
        return {"title": "The answer model could not be reached",
                "hint": "This is usually short-lived. Check the internet connection and try again."}
    return {"title": "Something went wrong while answering", "hint": "Try again. If it keeps happening, see the "
            "technical detail below."}


def model_name(model: str) -> str:
    """The short name the page shows: gemini-helium -> Gemini Helium."""
    names = {"gemini-helium": "Gemini Helium", config.HAIKU_MODEL: "Claude Haiku"}
    return names.get(model, model)


def build_payload(out: dict, chunks: dict[str, dict], system: str, seconds: float,
                  fallback: dict | None = None, model: str = config.HAIKU_MODEL) -> dict:
    """The /ask response from an answer.generate / agent.run result."""
    citations, label_of = [], {}
    base = {c["chunk_id"]: citation_label(chunks[c["chunk_id"]]) for c in out["citations"]}
    for c in out["citations"]:
        chunk = chunks[c["chunk_id"]]
        label = base[c["chunk_id"]]
        # two chunks of one long paragraph have the same label: number them, or the answer's [label]
        # would point at both
        same = [cid for cid in base if base[cid] == label]
        if len(same) > 1:
            label += f" (part {same.index(c['chunk_id']) + 1})"
        label_of[c["n"]] = label
        level, subject, chapter_unit, para = answer_mod.citation_parts(chunk)
        citations.append({"n": c["n"], "label": label, "chunk_id": c["chunk_id"],
                          "source": {"level": level, "subject": subject, "chapter_unit": chapter_unit,
                                     "para": para + label[len(base[c["chunk_id"]]):]},
                          "snippet": chunk["text"][:config.APP_SNIPPET_CHARS]})
    # [n] -> [label]; the Unverified reference lines go in unverified_refs, not the text
    text = re.sub(r"\[(\d{1,2})\]", lambda m: f"[{label_of[int(m.group(1))]}]"
                  if int(m.group(1)) in label_of else m.group(0), out["raw_answer"] or "")
    trace = {"system": system, **(out.get("trace") or {})}
    return {"answer": text, "citations": citations, "unverified_refs": list(out.get("ungrounded_refs") or []),
            "coverage": trace.get("coverage"), "trace": trace, "seconds": round(seconds, 2),
            "fallback": fallback, "answered_by": {"model": model, "name": model_name(model)}}


def run_question(question: str, retriever, system: str, progress=None, router: bool = False,
                 wide: bool = False) -> dict:
    """_run_question, and the GPU given back whatever happens."""
    try:
        return _run_question(question, retriever, system, progress, router, wide)
    finally:
        if gpu := getattr(retriever, "gpu", None):
            gpu.close()


def _run_question(question: str, retriever, system: str, progress, router: bool, wide: bool) -> dict:
    """Answer one question with the chosen system; progress(event) gets the live stages.
    wide=True forces the wide map-reduce path (manual override)."""
    emit = progress or (lambda e: None)
    t0 = time.time()
    fallback: dict = {}
    model = config.HARD_LLM_MODEL if wide else config.APP_ANSWER_MODEL
    gpu = getattr(retriever, "gpu", None)       # GPU seconds, counted on the Space only
    if gpu:
        gpu.reset()
        show = emit

        def emit(event: dict) -> None:
            gpu.stage(event)
            show(event)

    def on_fallback(info: dict) -> None:
        fallback.update(info)
        emit({"stage": "fallback", **info})

    if wide:
        out = agent.run(question, retriever, progress=emit, wide=True, on_fallback=on_fallback, checked=config.APP_QUALITY_PASS)
        out["trace"]["retrieved"] = out["retrieved"]
    elif system == "baseline":
        emit({"stage": "retrieving", "sub": 1, "of": 1, "query": question})
        rtrace: dict = {}
        chunks = retriever.retrieve(question, None, config.FINAL_K, rtrace)
        emit({"stage": "answering", "n_sources": len(chunks)})
        out = answer_mod.generate(question, chunks, model=model, retriever=retriever, on_fallback=on_fallback,
                                  checked=config.APP_QUALITY_PASS, progress=emit)
        out["trace"] = {"retrieval": rtrace, "retrieved": [c["chunk_id"] for c in chunks],
                        "sources_dropped": len(chunks) - len(out["sources_sent"]),
                        "retried_truncated": out["retried_truncated"], "ungrounded_refs": out["ungrounded_refs"],
                        **({"verification": out["verification"]} if "verification" in out else {})}
    else:
        out = agent.run(question, retriever, loop=(system == "phase5"), progress=emit, routed=router,
                        on_fallback=on_fallback, answer_model=model, wide_route=False, checked=config.APP_QUALITY_PASS)
        out["trace"]["retrieved"] = out["retrieved"]
    if gpu:
        out["trace"]["gpu"] = gpu.summary()
    return build_payload(out, retriever.chunks, system, time.time() - t0, fallback or None,
                         fallback.get("to", model))


def load_retriever():
    """Build the retriever and load both models now, not on the first request."""
    from retrieve import Retriever

    r = Retriever(("study",))
    _ = (r.embedder, r.reranker)     # cached properties: load the GPU models once
    warm_up(r)
    return r


def warm_up(retriever) -> None:
    """Do the slow first-use work now, so the first visitor does not wait for it: one search, the tokenizer
    and the LLM clients. No LLM call."""
    retriever.retrieve("goodwill", None, 1)
    warm_up_llm()


def warm_up_llm() -> None:
    llm._prompt_tokens([{"content": "goodwill"}])
    for build in (llm._haiku_client, lambda: llm.client(llm.provider_of(config.APP_ANSWER_MODEL))):
        try:
            build()
        except RuntimeError as exc:          # a missing key: reported when a question needs it
            print(f"[app] {exc}")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    wide: bool = False          # wide-mode checkbox: force the wide path


class AccessRequest(BaseModel):
    code: str = Field(max_length=200)


class AccessGate:
    """The access code, checked in constant time, with a limit on wrong tries per address."""
    COOKIE = "icai_access"

    def __init__(self, code: str):
        self.code = code
        self.token = hmac.new(code.encode(), b"icai-access-v1", hashlib.sha256).hexdigest()    # the cookie, never the code
        self.wrong: dict[str, list[float]] = {}
        self.lock = threading.Lock()

    def set_cookie(self, request: Request, response: Response, open_: bool) -> None:
        """Set the cookie, or delete it. On a Space the page sits in a frame on huggingface.co, where browsers
        only keep a cookie marked SameSite=None and Partitioned (Starlette cannot write that one)."""
        if config.ON_SPACE:
            value, age = (self.token, 7 * 86400) if open_ else ('""', 0)
            response.headers.append("set-cookie", f"{self.COOKIE}={value}; Max-Age={age}; Path=/; HttpOnly; Secure; "
                                                  "SameSite=None; Partitioned")
        elif open_:
            response.set_cookie(self.COOKIE, self.token, max_age=7 * 86400, httponly=True, samesite="strict",
                                secure=request.url.scheme == "https")
        else:
            response.delete_cookie(self.COOKIE)

    def _try(self, address: str, given: str, wanted: str) -> bool:
        with self.lock:
            now = time.time()
            self.wrong = {a: t for a, t in self.wrong.items() if now - t[-1] < config.ACCESS_WINDOW_S}
            tries = [t for t in self.wrong.get(address, []) if now - t < config.ACCESS_WINDOW_S]
            if len(tries) >= config.ACCESS_MAX_WRONG:
                raise HTTPException(429, "Too many wrong codes. Wait 10 minutes, then try again.")
            ok = hmac.compare_digest(given.encode(), wanted.encode())
            if not ok:
                self.wrong[address] = tries + [now]
            return ok

    def check_code(self, request: Request, code: str) -> bool:
        return self._try(request.client.host if request.client else "", code.strip(), self.code)

    def is_open(self, request: Request) -> bool:
        """True without a code set, or when the request carries the right cookie or header."""
        if not self.code:
            return True
        if header := request.headers.get("x-access-code"):
            return self.check_code(request, header)
        if cookie := request.cookies.get(self.COOKIE):          # counted too, or cookies would be a way around the limit
            return self._try(request.client.host if request.client else "", cookie, self.token)
        return False

    def require(self, request: Request) -> None:
        if not self.is_open(request):
            raise HTTPException(401, "Access code needed")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(retriever=None, system: str | None = None, router: bool | None = None) -> FastAPI:
    """retriever=None loads the real one at startup; tests pass a fake."""
    system = system or config.APP_SYSTEM
    router = config.APP_ROUTER if router is None else router
    if system not in SYSTEMS:
        raise ValueError(f"SYSTEM must be one of {SYSTEMS}, got {system!r}")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.retriever is None:
            app.state.retriever = await asyncio.to_thread(load_retriever)
        yield

    app = FastAPI(title="ICAI multi-doc RAG", lifespan=lifespan)
    app.state.retriever = retriever
    app.state.system = system
    app.state.router = router
    app.state.gate = gate = AccessGate(config.APP_ACCESS_CODE)
    app.state.gradio = False               # True on the Space: questions go through Gradio (space_gradio.py)
    app.state.passes = {}                  # GPU passes the page was asked for (start_question, space_gradio.py)
    app.state.lock = threading.Lock()      # one question at a time: the models share one GPU

    @contextmanager
    def turn():
        """One question at a time; the counters are exchanged with the other copy of the app around it."""
        with app.state.lock:
            counters.sync()
            try:
                yield
            finally:
                counters.sync()

    def _question(q: str) -> str:
        q = (q or "").strip()
        if not q:
            raise HTTPException(422, "question is empty")
        return q

    @app.post("/access")
    def access(req: AccessRequest, request: Request, response: Response) -> dict:
        if gate.code and not gate.check_code(request, req.code):
            raise HTTPException(401, "That code is not right.")
        gate.set_cookie(request, response, True)
        return {"access": "ok"}

    @app.get("/health")
    def health(request: Request, response: Response) -> dict:
        if not gate.is_open(request):
            gate.set_cookie(request, response, False)         # an old cookie must not count as a wrong try again
            return {"status": "ok", "access": "code needed"}
        return {"status": "ok", "access": "ok", "system": app.state.system, "reasoning_effort": config.REASONING_EFFORT,
                "router": app.state.router, "wide_mode": True, "gradio": app.state.gradio,
                "quality_pass": int(config.APP_QUALITY_PASS),
                "coverage_repair": int(config.APP_QUALITY_PASS and config.APP_COVERAGE_REPAIR),
                "retriever_loaded": app.state.retriever is not None,
                "busy": app.state.lock.locked(),
                "gemini_quota": (llm.gemini_quota(config.APP_ANSWER_MODEL)
                                 if llm.provider_of(config.APP_ANSWER_MODEL) == "gemini" else None),
                "models": {"answer": config.APP_ANSWER_MODEL, "answer_fallback": config.HAIKU_MODEL,
                           "answer_wide_mode": config.HARD_LLM_MODEL, "planner": config.PLANNER_MODEL,
                           "sufficiency": config.SUFFICIENCY_MODEL,
                           "providers": {r: llm.provider_of(m) for r, m in (
                               ("answer", config.APP_ANSWER_MODEL), ("planner", config.PLANNER_MODEL),
                               ("sufficiency", config.SUFFICIENCY_MODEL))}}}

    @app.post("/ask", dependencies=[Depends(gate.require)])
    def ask(req: AskRequest) -> dict:
        q = _question(req.question)
        with turn():
            try:
                return run_question(q, app.state.retriever, app.state.system, router=app.state.router,
                                    wide=req.wide)
            except llm.DailyLimitError as exc:
                raise HTTPException(503, f"LLM provider limit reached: {exc}") from exc

    def start_question(q: str, wide: bool, page: bool = False) -> queue.Queue:
        """Answer in a thread; the queue gets (event, data) pairs, the last one done, error or renew.
        page: the asker is the Space's page, which answers a "gpu_pass" event with a new GPU pass."""
        events: queue.Queue = queue.Queue()
        t0 = time.time()

        def now() -> float:
            return round(time.time() - t0, 1)

        def progress(event: dict) -> None:
            events.put((event["stage"], {**event, "t": now()}))

        def fresh_pass():
            """The context of a new request by the same visitor, or None: a GPU pass lasts 60 s, an answer longer."""
            key, answer = secrets.token_hex(16), queue.Queue()
            app.state.passes[key] = answer
            events.put(("gpu_pass", {"id": key}))
            try:
                return answer.get(timeout=config.GPU_PASS_WAIT_S)
            except queue.Empty:
                return None
            finally:
                app.state.passes.pop(key, None)

        def work() -> None:
            with turn():
                if gpu := getattr(app.state.retriever, "gpu", None):
                    gpu.fresh_pass = fresh_pass if page else None
                if config.ON_SPACE and time.time() - t0 > config.SPACE_MAX_WAIT_S:
                    events.put(("renew", {}))
                    return
                progress({"stage": "started", "system": app.state.system, "wide": wide})
                try:
                    result = run_question(q, app.state.retriever, app.state.system, progress, router=app.state.router, wide=wide)
                    events.put(("done", {"stage": "done", "t": now(), "result": result}))
                except Exception as exc:       # reported to the page, not swallowed
                    events.put(("error", {"stage": "error", **friendly_error(exc),
                                          "message": f"{type(exc).__name__}: {exc}"[:500]}))

        # in a copy of the request's context: on ZeroGPU it says whose GPU quota the search uses
        threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()
        return events

    app.state.start_question = start_question

    @app.get("/ask/stream", dependencies=[Depends(gate.require)])
    async def ask_stream(question: str = Query(..., min_length=1, max_length=4000), wide: bool = False):
        events = start_question(_question(question), wide)

        async def stream():
            event = ""
            while event not in ("done", "error", "renew"):
                try:
                    event, data = await asyncio.to_thread(events.get, True, KEEPALIVE_S)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                yield _sse(event, data)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


def allow_answer_model() -> None:
    """Lift llm.chat's guard for the app's own answer model, in this process only and only for the answer role."""
    provider = llm.provider_of(config.APP_ANSWER_MODEL)
    if provider == "gemini":
        config.ALLOW_GEMINI_ANSWER = True
    elif provider == "nvidia":
        config.ALLOW_NVIDIA_ANSWER = True


def __getattr__(name: str):
    """`uvicorn app:app` builds the real app on first access; importing app.py for tests loads nothing."""
    if name == "app":
        allow_answer_model()
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
