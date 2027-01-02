"""The Space's Gradio entry point: real Gradio on a free local port; no model, no GPU, no outside request."""
import contextlib
import inspect
import socket
import threading
import time
from contextvars import ContextVar
from functools import wraps
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from gradio import utils as gradio_utils
from gradio_client import Client

import app as app_mod
import config
import space_gradio

VISITOR = ContextVar("visitor", default="none")


@pytest.fixture(scope="module")
def site():
    """The mounted app with an access code; as on ZeroGPU, each Gradio call runs with its visitor in a context variable."""
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "APP_ACCESS_CODE", "sesame")
    real, ran = gradio_utils.get_function_with_locals, []

    def with_visitor(*a, request=None, **k):                  # the way the spaces package does it
        fn = real(*a, request=request, **k)
        name = dict(request.headers).get("x-test-visitor", "none") if request is not None else "none"

        @contextlib.contextmanager
        def visiting():
            token = VISITOR.set(name)
            try:
                yield
            finally:
                VISITOR.reset(token)
        if inspect.isgeneratorfunction(fn):
            @wraps(fn)
            def gen(*args):
                it = fn(*args)
                while True:
                    with visiting():
                        try:
                            out = next(it)
                        except StopIteration:
                            return
                    yield out
            return gen

        @wraps(fn)
        def plain(*args):
            with visiting():
                return fn(*args)
        return plain
    mp.setattr(gradio_utils, "get_function_with_locals", with_visitor)

    def run_question(q, retriever, system, progress, router, wide):
        ran.append((q, wide, VISITOR.get()))
        progress({"stage": "routing"})
        if q == "repair":                                     # a search after the answer: in the page's new request
            new = retriever.gpu.fresh_pass()
            return {"answer": new.run(VISITOR.get) if new else "no new pass"}
        if q == "fail":
            raise app_mod.GpuBusy("ZeroGPU: refused. Modal: not set up", "anonymous")
        return {"answer": "42"}
    mp.setattr(app_mod, "run_question", run_question)
    web = space_gradio.mount(app_mod.create_app(SimpleNamespace(chunks={}, gpu=SimpleNamespace()), "phase5"), VISITOR.get)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(web, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield SimpleNamespace(url=f"http://127.0.0.1:{port}", ran=ran, web=web)
    server.should_exit = True
    thread.join(5)
    mp.undo()


def client(site, visitor="user"):
    return Client(site.url + "/gradio", headers={"x-access-code": "sesame", "x-test-visitor": visitor}, verbose=False)


def ask(site, question, visitor="user"):
    site.ran.clear()
    return list(client(site, visitor).submit(question=question, wide=False, api_name="/ask"))


def test_a_question_runs_as_the_visitor_who_asked(site):
    """In the thread that searches, ZeroGPU must still see the request that Gradio received."""
    events = ask(site, " What is 6 x 7? ")
    assert [e["event"] for e in events] == ["started", "routing", "done"] and [e["n"] for e in events] == [1, 2, 3]
    assert events[-1]["data"]["result"] == {"answer": "42"} and site.ran == [("What is 6 x 7?", False, "user")]


@pytest.mark.parametrize("replies", [True, False])
def test_the_page_gives_a_new_gpu_pass_for_a_late_search(site, monkeypatch, replies):
    monkeypatch.setattr(config, "GPU_PASS_WAIT_S", 10 if replies else 0.3)
    last, c = None, client(site)
    for last in c.submit(question="repair", wide=False, api_name="/ask"):
        if last["event"] == "gpu_pass" and replies:
            assert client(site, "user, later").predict(id=last["data"]["id"], api_name="/gpu_pass") == {"used": True}
    assert last["data"]["result"]["answer"] == ("user, later" if replies else "no new pass")
    assert not site.web.state.passes and c.predict(id="unknown", api_name="/gpu_pass") == {"used": False}


def test_busy_reaches_the_page_as_an_error_event(site):
    last = ask(site, "fail", "anonymous")[-1]
    assert last["event"] == "error" and last["data"]["title"] == "Temporarily busy" and len(site.ran) == 1


def test_an_empty_question_runs_nothing(site):
    site.ran.clear()
    with pytest.raises(Exception, match="empty"):
        client(site).submit(question="  ", wide=False, api_name="/ask").result(20)
    assert site.ran == []


@pytest.mark.parametrize("who", ["user", "anonymous"])
def test_the_account_check_asks_nothing(site, capsys, who):
    site.ran.clear()
    assert client(site, who).predict(api_name="/account")["visitor"] == who
    assert site.ran == [] and f"account check: visitor={who}" in capsys.readouterr().out


@pytest.mark.parametrize("method,path", [("GET", "/"), ("GET", "/config"), ("GET", "/gradio_api/info"), ("POST", "/gradio_api/queue/join"),
                                         ("POST", "/gradio_api/call/ask"), ("POST", "/gradio_api/run/ask"), ("POST", "/gradio_api/upload")])
def test_gradio_needs_the_access_code_too(site, method, path):
    body = {"json": {"data": ["x", False], "fn_index": 0, "session_hash": "s"}} if method == "POST" else {}
    site.ran.clear()
    assert httpx.request(method, site.url + "/gradio" + path, **body).status_code == 401 and site.ran == []


def test_the_page_is_told_to_use_gradio(site):
    assert httpx.get(site.url + "/health", headers={"x-access-code": "sesame"}).json()["gradio"] is True
    assert "zerogpu-headers" in httpx.get(site.url + "/gradio_client.js").text
