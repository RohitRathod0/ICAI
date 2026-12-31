"""The access gate: nothing reaches the retriever or an LLM without the code."""
import pytest
from fastapi.testclient import TestClient

import app as app_mod
import config

CODE = "right-code-123"


@pytest.fixture
def client(monkeypatch):
    asked = []
    monkeypatch.setattr(config, "APP_ACCESS_CODE", CODE)
    monkeypatch.setattr(app_mod, "run_question", lambda q, *a, **kw: asked.append(q) or {"answer": "A"})
    with TestClient(app_mod.create_app(retriever=object(), system="phase5", router=False)) as c:
        c.asked = asked
        yield c


def _statuses(c, **kw):
    return (c.post("/ask", json={"question": "Q"}, **kw).status_code,
            c.get("/ask/stream", params={"question": "Q"}, **kw).status_code)


def test_ask_and_stream_reject_without_the_code_or_with_a_wrong_one(client):
    assert _statuses(client) == (401, 401)
    assert _statuses(client, headers={"X-Access-Code": "wrong"}) == (401, 401)
    assert client.post("/access", json={"code": "wrong"}).status_code == 401 and not client.cookies
    client.cookies.set("icai_access", CODE)                     # the code itself is not a valid cookie
    assert _statuses(client) == (401, 401)
    assert client.asked == []


def test_the_code_opens_the_app_by_cookie_and_by_header(client):
    assert _statuses(client, headers={"X-Access-Code": CODE}) == (200, 200)
    r = client.post("/access", json={"code": f" {CODE} "})
    cookie = r.headers["set-cookie"]
    assert r.status_code == 200 and CODE not in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert _statuses(client) == (200, 200) and len(client.asked) == 4
    assert client.get("/health").json()["access"] == "ok"


def test_health_and_page_without_the_code_say_nothing_about_the_setup(client):
    assert client.get("/health").json() == {"status": "ok", "access": "code needed"}
    page = client.get("/").text
    assert 'id="gate"' in page and CODE not in page


def test_guessing_is_stopped_also_through_the_cookie(client, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(app_mod.time, "time", lambda: now[0])
    for i in range(config.ACCESS_MAX_WRONG - 1):
        assert client.post("/access", json={"code": f"guess{i}"}).status_code == 401
    assert client.get("/health", headers={"Cookie": "icai_access=guess"}).json()["access"] == "code needed"
    assert client.post("/access", json={"code": CODE}).status_code == 429        # even the right code has to wait
    assert _statuses(client, headers={"X-Access-Code": CODE}) == (429, 429) and client.asked == []
    now[0] += config.ACCESS_WINDOW_S + 1
    assert client.post("/access", json={"code": CODE}).status_code == 200


def test_no_code_set_means_no_gate(monkeypatch):
    monkeypatch.setattr(app_mod, "run_question", lambda q, *a, **kw: {"answer": "A"})
    with TestClient(app_mod.create_app(retriever=object(), system="phase5", router=False)) as c:
        assert _statuses(c) == (200, 200) and c.get("/health").json()["access"] == "ok"
