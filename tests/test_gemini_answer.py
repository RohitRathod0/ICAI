"""Gemini as the app's answer model: daily count, time limit, prompt. Fake clients, no network beyond localhost."""
import json
import socket
import threading
import time
from datetime import datetime
from types import SimpleNamespace as NS
from zoneinfo import ZoneInfo

import pytest

import answer
import config
import llm

GEMINI = "gemini-helium"
MSG = [{"role": "user", "content": "x"}]
PACIFIC = ZoneInfo("America/Los_Angeles")


class _Err(Exception):
    def __init__(self, status, per="day"):
        super().__init__(f"HTTP {status}")
        body = {"error": {"message": "* Quota exceeded for metric: g/requests, limit: 20, model: gemini-helium, "
                                     f"description: requests per {per} limit exceeded.\n"}}
        self.status_code, self.response = status, NS(json=lambda: [body], headers={})


@pytest.fixture
def gemini(monkeypatch, tmp_path):
    """Gemini allowed, its count in a temp file, a fake client. Returns the list of requests; put errors in .errors."""
    calls = NS(sent=[], options=[], errors=[], text=r"So $\frac{1}{2}$ [1].")

    def create(**kw):
        calls.sent.append(kw)
        if calls.errors:
            raise calls.errors.pop(0)
        return NS(choices=[NS(message=NS(content=calls.text), finish_reason="stop")],
                  usage=NS(prompt_tokens=10, completion_tokens=5, total_tokens=40), model=GEMINI)
    api = NS(chat=NS(completions=NS(create=create)))
    api.with_options = lambda **kw: calls.options.append(kw) or api
    monkeypatch.setattr(llm, "client", lambda provider: api)
    monkeypatch.setattr(config, "ALLOW_GEMINI_ANSWER", True)
    monkeypatch.setattr(config, "GEMINI_USAGE", tmp_path / "usage.json")
    monkeypatch.setattr(llm, "LIMITS_LOG", tmp_path / "limits.jsonl")
    return calls


def test_every_request_counts_also_a_failed_one(gemini):
    assert llm.gemini_quota(GEMINI)["used"] == 0
    llm.chat(MSG, model=GEMINI, role="answer")
    gemini.errors = [_Err(503)]
    with pytest.raises(_Err):
        llm.chat(MSG, model=GEMINI, role="answer", retries=1)
    q = llm.gemini_quota(GEMINI)
    assert (q["used"], q["limit"]) == (2, config.GEMINI_DAILY_LIMIT) and llm.gemini_quota("gemini-x")["used"] == 0


def test_googles_daily_limit_marks_the_day_as_used_up_but_a_minute_limit_does_not(gemini):
    for per, used in (("minute", 1), ("day", config.GEMINI_DAILY_LIMIT)):
        gemini.errors = [_Err(429, per)]
        with pytest.raises(_Err):
            llm.chat(MSG, model=GEMINI, role="answer", retries=1)
        assert llm.gemini_quota(GEMINI)["used"] == used


def test_the_count_starts_again_at_midnight_pacific(gemini, monkeypatch):
    monkeypatch.setattr(llm, "_pacific_now", lambda: datetime(2026, 12, 30, 23, 59, tzinfo=PACIFIC))
    llm.chat(MSG, model=GEMINI, role="answer")
    assert llm.gemini_quota(GEMINI)["used"] == 1
    assert llm.gemini_quota(GEMINI)["resets_at"] == "2026-12-31T00:00:00-08:00"
    monkeypatch.setattr(llm, "_pacific_now", lambda: datetime(2026, 12, 31, 0, 1, tzinfo=PACIFIC))
    assert llm.gemini_quota(GEMINI)["used"] == 0
    config.GEMINI_USAGE.write_text("broken", encoding="utf-8")
    assert llm.gemini_quota(GEMINI)["used"] == 0


CHUNK = {"chunk_id": "c", "level": "CA Inter", "subject": "S", "chapter": 1, "unit": None, "doc_type": "study_material",
         "page_start": 1, "heading_path": ["H"], "text": "word " * 700}


def test_gemini_gets_haikus_source_budget_the_no_latex_rule_and_room_to_think(gemini):
    notices = []
    out = answer.generate("Q?", [{**CHUNK, "chunk_id": f"c{i}"} for i in range(12)], model=GEMINI, on_fallback=notices.append)
    kw = gemini.sent[0]
    system, user = (m["content"] for m in kw["messages"])
    assert system == answer.SYSTEM + answer.NO_LATEX and kw["max_tokens"] == 16_000
    assert len(out["sources_sent"]) == 12                                       # 6,000 tokens would hold about 8
    assert gemini.options == [{"timeout": config.APP_ANSWER_TIMEOUT_S}] and len(gemini.sent) == 1 and not notices
    assert out["raw_answer"] == "So 1/2 [1]." and [c["n"] for c in out["citations"]] == [1]


def test_haikus_prompt_has_no_latex_rule(monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "chat", lambda m, **kw: seen.append(m) or {"text": "A [1].", "seconds": 0, "finish_reason": "stop"})
    answer.generate("Q?", [CHUNK], model=config.HAIKU_MODEL)
    assert seen[0][0]["content"] == answer.SYSTEM


@pytest.mark.parametrize("used_before, status, calls", [
    (0, 503, 2), (12, 503, 2), (13, 503, 1), (19, 503, 1), (0, 500, 1), (0, 429, 1)])
def test_a_503_is_retried_once_after_10_s_while_fewer_than_14_calls_are_used(gemini, monkeypatch, used_before, status, calls):
    waits, notices = [], []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    monkeypatch.setattr(llm, "_chat_haiku", lambda *a, **kw: {"text": "Haiku [1].", "seconds": 0, "finish_reason": "stop"})
    for _ in range(used_before):
        llm._count_gemini_call(GEMINI)
    gemini.errors = [_Err(status, "minute"), _Err(503)]
    out = answer.generate("Q?", [CHUNK], model=GEMINI, on_fallback=notices.append)
    assert len(gemini.sent) == calls and waits == [10] * (calls - 1)
    assert out["raw_answer"] == "Haiku [1]." and len(notices) == 1
    assert llm.gemini_quota(GEMINI)["used"] == used_before + calls


def test_a_retry_that_works_needs_no_haiku(gemini, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    gemini.errors, notices = [_Err(503)], []
    assert answer.generate("Q?", [CHUNK], model=GEMINI, on_fallback=notices.append)["raw_answer"] == "So 1/2 [1]."
    assert not notices and len(gemini.sent) == 2


def test_a_server_that_never_replies_is_given_up_on(monkeypatch, tmp_path):
    """The real OpenAI client against a silent local server: the time limit works and Haiku gets the question."""
    from openai import OpenAI
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        threading.Thread(target=lambda: [srv.accept(), time.sleep(5)], daemon=True).start()
        api = OpenAI(api_key="test", base_url=f"http://127.0.0.1:{srv.getsockname()[1]}/", max_retries=0, timeout=60)
        monkeypatch.setattr(llm, "client", lambda provider: api)
        monkeypatch.setattr(llm, "_chat_haiku", lambda *a, **kw: {"text": "Haiku [1].", "seconds": 0, "finish_reason": "stop"})
        monkeypatch.setattr(config, "ALLOW_GEMINI_ANSWER", True)
        monkeypatch.setattr(config, "APP_ANSWER_TIMEOUT_S", 0.5)
        monkeypatch.setattr(config, "GEMINI_USAGE", tmp_path / "usage.json")
        notices, t0 = [], time.time()
        out = answer.generate("Q?", [CHUNK], model=GEMINI, on_fallback=notices.append)
    assert out["raw_answer"] == "Haiku [1]." and time.time() - t0 < 4
    assert notices == [{"from": GEMINI, "to": config.HAIKU_MODEL, "reason": "timeout"}]
