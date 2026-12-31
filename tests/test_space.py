"""The Hugging Face Space version: shared counters, cookie inside the frame, GPU calls, upload list."""
import json
import sys
import threading
import time
import types

import pytest
from fastapi.testclient import TestClient

import app as app_mod
import config
import counters
import deploy_space
import llm
from test_app import FakeRetriever


@pytest.fixture
def two_copies(monkeypatch, tmp_path):
    own, other = tmp_path / "own", tmp_path / "other"
    own.mkdir(), other.mkdir()
    monkeypatch.setattr(config, "COUNTERS_DIR", own)
    monkeypatch.setattr(config, "HAIKU_LEDGER", own / "haiku_spend.json")
    monkeypatch.setattr(config, "HAIKU_CALL_LOG", own / "haiku_calls.jsonl")
    monkeypatch.setattr(config, "GEMINI_USAGE", own / "gemini_usage.json")
    monkeypatch.setattr(config, "OTHER_COUNTERS_DIR", other)
    return own, other


def test_spend_adds_the_other_copy_and_writes_only_its_own(two_copies):
    own, other = two_copies
    (other / "haiku_spend.json").write_text('{"usd": 1.7}')
    assert llm.haiku_spent() == 1.7
    assert llm._record_haiku({"role": "plan"}, 0.1) == pytest.approx(1.8)
    assert json.loads((own / "haiku_spend.json").read_text())["usd"] == 0.1
    assert json.loads((other / "haiku_spend.json").read_text()) == {"usd": 1.7}
    assert llm.haiku_spent() == pytest.approx(1.8)


def test_the_cap_holds_over_both_copies(two_copies, monkeypatch):
    (two_copies[1] / "haiku_spend.json").write_text('{"usd": 1.9999}')
    monkeypatch.setattr(config, "HAIKU_SPEND_CAP_USD", 2.0)
    monkeypatch.setattr(llm, "_haiku_client", lambda: pytest.fail("called Haiku above the cap"))
    with pytest.raises(llm.HaikuStop, match="spend cap"):
        llm._haiku_once("", [{"role": "user", "content": "x"}], 300, "low", "router", 10)


@pytest.mark.parametrize("content", [None, "", "{}", '{"usd": null}'])
def test_unreadable_other_copy_stops_haiku(two_copies, content):
    if content is not None:
        (two_copies[1] / "haiku_spend.json").write_text(content)
    with pytest.raises(llm.HaikuStop, match="other copy"):
        llm.haiku_spent()


def test_gemini_count_adds_the_other_copy(two_copies):
    today = llm._pacific_now().date().isoformat()
    (two_copies[1] / "gemini_usage.json").write_text(json.dumps({"day": today, "calls": {"gemini-helium": 13}}))
    llm._count_gemini_call("gemini-helium")
    assert llm.gemini_quota("gemini-helium")["used"] == 14
    exc = type("E", (Exception,), {"status_code": 503})()
    assert not llm._retry_gemini(exc, "gemini-helium")          # 14 used over both copies: straight to Haiku
    (two_copies[1] / "gemini_usage.json").write_text(json.dumps({"day": "2020-01-01", "calls": {"gemini-helium": 13}}))
    assert llm.gemini_quota("gemini-helium")["used"] == 1


def test_sync_sends_own_files_and_fetches_the_other(two_copies, monkeypatch):
    own, other = two_copies
    (own / "haiku_spend.json").write_text('{"usd": 1.0}')
    calls = {}

    class Api:
        def batch_bucket_files(self, bucket, add):
            calls["add"] = [t for _, t in add]

        def download_bucket_files(self, bucket, files):
            for name, path in files:
                path.write_text('{"usd": 0.5}' if "spend" in name else "{}")
    monkeypatch.setattr(counters, "_api", Api())
    assert not counters.sync() and not calls                     # no bucket set: nothing happens
    monkeypatch.setattr(config, "COUNTERS_BUCKET", "u/b")
    assert counters.sync() and calls["add"] == ["laptop/haiku_spend.json"]
    assert llm.haiku_spent() == 1.5
    monkeypatch.setattr(counters, "_api", object())              # the hub fails: the last copy stays in use
    assert not counters.sync() and llm.haiku_spent() == 1.5


@pytest.mark.parametrize("on_space", [True, False])
def test_cookie_works_inside_the_frame_only_on_the_space(monkeypatch, on_space):
    monkeypatch.setattr(config, "APP_ACCESS_CODE", "demo-code")
    monkeypatch.setattr(config, "ON_SPACE", on_space)
    with TestClient(app_mod.create_app(FakeRetriever(), "phase5"), base_url="https://testserver") as c:
        cookie = c.post("/access", json={"code": "demo-code"}).headers["set-cookie"]
        assert ("SameSite=None; Partitioned" in cookie) == on_space and "demo-code" not in cookie
        assert "HttpOnly" in cookie and "Secure" in cookie
        assert c.get("/health").json()["access"] == "ok"
        c.cookies.clear()
        bad = c.get("/health", headers={"cookie": "icai_access=old"})
        assert bad.json()["access"] == "code needed" and "Max-Age=0" in bad.headers["set-cookie"]


@pytest.fixture
def space_app(monkeypatch):
    """space_app.py with a stand-in for the spaces package, which exists on the Space only."""
    class Middleware:
        def __init__(self, app):
            self.app = app

        async def __call__(self, *a):
            await self.app(*a)
    fake = types.SimpleNamespace(GPU=lambda duration: (lambda f: f), zero=types.SimpleNamespace(ZeroGPUMiddleware=Middleware))
    monkeypatch.setitem(sys.modules, "spaces", fake)
    monkeypatch.setenv("SYSTEM", "spaces")                        # as on Hugging Face
    for name in ("ICAI_COUNTERS_DIR", "ICAI_OTHER_COUNTERS_DIR", "TOKENIZERS_PARALLELISM"):
        monkeypatch.setenv(name, "x")
    monkeypatch.delitem(sys.modules, "space_app", raising=False)
    import space_app
    yield space_app
    sys.modules.pop("space_app", None)


@pytest.fixture
def gpu(space_app, monkeypatch):
    """The real session code; the "GPU process" is a thread, the models are stand-ins."""
    monkeypatch.setattr(space_app, "GPU_IDLE_S", 0.3)
    r = space_app.SpaceRetriever.__new__(space_app.SpaceRetriever)
    r.gpu = space_app.Gpu()
    vec = types.SimpleNamespace(tolist=lambda: [[1.0]])
    r.__dict__["embedder"] = types.SimpleNamespace(encode=lambda q, normalize_embeddings: vec)
    r.__dict__["reranker"] = types.SimpleNamespace(predict=lambda p, **k: [0.5] * len(p))
    monkeypatch.setattr(space_app, "RETRIEVER", r)
    yield r
    r.gpu.close()


def test_searches_in_a_row_share_one_gpu_session(gpu):
    for _ in range(3):
        assert gpu.embed("q") == [[1.0]] and gpu.score([("q", "a"), ("q", "b")]) == [0.5, 0.5]
    s = gpu.gpu.summary()
    assert (s["sessions"], s["reranks"]) == (1, 3) and s["held_s"] < 2
    gpu.gpu.reset()
    assert gpu.gpu.summary()["sessions"] == 0


def test_the_gpu_is_given_back_when_idle_and_taken_again(gpu):
    gpu.embed("q")
    gpu.gpu.thread.join(2)
    assert not gpu.gpu.thread.is_alive()                          # an LLM call is running: no GPU held
    assert gpu.score([("q", "a")]) == [0.5]
    assert gpu.gpu.summary()["sessions"] == 2


def test_a_long_burst_moves_to_a_new_session(gpu, space_app, monkeypatch):
    monkeypatch.setattr(space_app, "GPU_MAX_S", 5.2)              # a session takes jobs for 0.2 s
    end = time.time() + 1
    while time.time() < end:
        assert gpu.embed("q") == [[1.0]]
    assert gpu.gpu.summary()["sessions"] >= 3


def test_no_gpu_quota_is_reported_and_does_not_hang(gpu, space_app, monkeypatch):
    class ZeroGPUQuotaExceeded(Exception):
        pass

    def refuse(address, key):
        raise ZeroGPUQuotaExceeded("0s left")
    monkeypatch.setattr(space_app, "gpu_session", refuse)
    with pytest.raises(ZeroGPUQuotaExceeded):
        gpu.embed("q")


def test_an_error_on_the_gpu_is_reported(gpu):
    gpu.__dict__["reranker"] = types.SimpleNamespace(predict=lambda p, **k: 1 / 0)
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        gpu.score([("q", "a")])


def test_hugging_faces_own_SYSTEM_variable_is_replaced(space_app):
    import os
    assert os.environ["SYSTEM"] in app_mod.SYSTEMS


def test_without_a_secret_only_the_setup_page_is_served(space_app, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k"), monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("APP_ACCESS_CODE", " ")
    monkeypatch.setattr(space_app, "load", lambda: pytest.fail("loaded without an access code"))
    served = {}
    monkeypatch.setattr(space_app.uvicorn, "run", lambda web, **k: served.update(web=web, **k))
    space_app.main()
    c = TestClient(served["web"])
    assert "APP_ACCESS_CODE" in c.get("/").text and c.get("/ask/stream?question=x").status_code == 503
    assert served["forwarded_allow_ips"] == "10.0.0.0/8"          # never "*": visitors could fake their address


def test_a_question_runs_in_the_context_of_its_request(monkeypatch):
    """ZeroGPU reads the visitor from a context variable, which a plain thread would not see."""
    from contextvars import ContextVar
    var, seen = ContextVar("visitor", default=None), []
    monkeypatch.setattr(app_mod, "run_question", lambda *a, **k: seen.append((var.get(), threading.current_thread().name)) or {})

    class Visitor:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            var.set("me")
            await self.app(scope, receive, send)
    web = app_mod.create_app(FakeRetriever(), "phase5")
    web.add_middleware(Visitor)
    with TestClient(web) as c:
        assert "event: done" in c.get("/ask/stream?question=x").text
    assert seen[0][0] == "me"


@pytest.mark.parametrize("on_space", [True, False])
def test_a_long_wait_for_a_turn_asks_the_page_to_come_again(monkeypatch, on_space):
    monkeypatch.setattr(config, "ON_SPACE", on_space)
    monkeypatch.setattr(config, "SPACE_MAX_WAIT_S", 0.2)
    ran = []
    monkeypatch.setattr(app_mod, "run_question", lambda *a, **k: ran.append(1) or {})
    web = app_mod.create_app(FakeRetriever(), "phase5")
    with TestClient(web) as c:
        web.state.lock.acquire()
        threading.Timer(0.6, web.state.lock.release).start()
        first = c.get("/ask/stream?question=x").text
        assert ("event: renew" in first) == on_space and len(ran) == (0 if on_space else 1)
        assert "event: done" in c.get("/ask/stream?question=x").text


@pytest.mark.parametrize("name,text,title", [("ZeroGPUQuotaExceeded", "x", "GPU time is used up"), ("ZeroGPUQueueTimeout", "x", "No GPU is free"),
                                             ("ZeroGPUClientError", "Expired ZeroGPU proxy token", "took too long")])
def test_gpu_errors_in_plain_words(name, text, title):
    assert title in app_mod.friendly_error(type(name, (Exception,), {})(text))["title"]


def test_upload_list_has_every_module_and_no_private_file():
    import re
    sources = set(deploy_space.CODE)
    assert not [s for s in sources if s.startswith((".env", "data")) or s.endswith((".pdf", ".jsonl"))]
    local = {p.stem for p in config.PROJECT_DIR.glob("*.py")}
    for s in (s for s in sources if s.endswith(".py")):
        text = (config.PROJECT_DIR / s).read_text(encoding="utf-8")
        for mod in re.findall(r"^\s*(?:from|import) (\w+)", text, re.M):
            assert mod not in local or f"{mod}.py" in sources, f"{s} needs {mod}.py"


def test_upload_stops_on_a_key(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_DIR", tmp_path)
    (tmp_path / ".env").write_text("X_API_KEY=abcdef123456\n")
    bad = tmp_path / "f.py"
    bad.write_text("k = 'abcdef123456'")
    with pytest.raises(SystemExit, match="X_API_KEY"):
        deploy_space.check_no_secrets([bad])


@pytest.mark.parametrize("kind,ok", [("dataset", False), ("space", True)])
def test_the_index_never_goes_to_a_public_repo(tmp_path, monkeypatch, kind, ok):
    f = tmp_path / "f.py"
    f.write_text("x")
    sent = []
    api = types.SimpleNamespace(repo_info=lambda r, repo_type: types.SimpleNamespace(private=False),
                                create_commit=lambda *a, **k: sent.append(1))
    monkeypatch.setattr(deploy_space, "check_no_secrets", lambda paths: None)
    if ok:
        deploy_space.upload(api, "u/r", kind, {f: "f.py"}, "m")
    else:
        with pytest.raises(SystemExit, match="not private"):
            deploy_space.upload(api, "u/r", kind, {f: "f.py"}, "m")
    assert bool(sent) == ok
