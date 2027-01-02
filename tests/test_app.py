"""app.py tests: fake LLM + fake retriever, no models, no network, no data files."""
import json

import pytest
from fastapi.testclient import TestClient

import app as app_mod
import config
import fake_check
import llm
import refs

@pytest.fixture(autouse=True)
def quality_pass(no_access_code, monkeypatch):
    """Most tests here run with the optional pass; the ones named "as_evaluated" run the default."""
    monkeypatch.setattr(config, "APP_QUALITY_PASS", True)


SUFFICIENCY_HEAD = "You check whether retrieved"
PLANNER_HEAD = "You plan retrieval"


def _chunk(cid, text, subject="Financial Reporting", level="CA Final", chapter="13", unit="2", para="5.5"):
    return {"chunk_id": cid, "doc_id": "doc-" + cid, "level": level, "subject": subject, "part": "",
            "doc_type": "study_material", "chapter": chapter, "unit": unit, "para_no": para, "labels": [],
            "page_start": 1, "exam_session": "", "framework": None, "heading_path": ["H"], "text": text}


CHUNKS = {
    "fr1": _chunk("fr1", "Ind AS 103 requires goodwill to be tested for impairment annually."),
    "aa1": _chunk("aa1", "Under AS 14 goodwill on amalgamation is amortised over five years.",
                  subject="Advanced Accounting", level="CA Inter", chapter="5", unit="", para="3.1"),
    "gca": _chunk("gca", "Double jeopardy: section 26 of the General Clauses Act bars punishing twice.",
                  subject="Corporate & Other Laws", level="CA Inter", chapter="1", unit="", para="26"),
}


class FakeRetriever:
    chunks = CHUNKS

    def __init__(self):
        self.queries = []

    def retrieve(self, query, filters=None, k=8, trace=None):
        self.queries.append(query)
        if trace is not None:
            trace.update({"query": query})
        if "double jeopardy" in query:
            return [CHUNKS["gca"]]
        return [CHUNKS["fr1"], CHUNKS["aa1"]][:k]

    def rerank(self, query, ids):
        # the penalty chunk is the best match for the truck sub-question; else keep the given order
        best = "gca" if "Truck" in query else None
        return [CHUNKS[i] for i in sorted(dict.fromkeys(ids), key=lambda i: i != best) if i in CHUNKS]


ANSWER = ("Under Ind AS 103 goodwill is tested for impairment [1]. Under AS 14 it is amortised [2]. "
          "A second penalty is barred by double jeopardy [3]. See also Section 999.")


@pytest.fixture
def fake_llm(monkeypatch):
    """Planner -> 2 sub-questions; sufficiency hop 1 -> sub 2 missing (rewrite), hop 2 -> covered;
    answer -> cites [1][2][3] and names an ungrounded Section 999."""
    monkeypatch.setattr(refs, "nodes_of", lambda ids: [])
    calls = {"suff": 0}

    def chat(messages, model=None, json_mode=False, max_tokens=None, **kw):
        system = messages[0]["content"]
        base = {"prompt_tokens": 10, "completion_tokens": 5, "seconds": 0.01, "finish_reason": "stop"}
        if kw.get("role") == "verify":
            return fake_check.reply(messages)
        if system.startswith(PLANNER_HEAD):
            return {**base, "text": json.dumps({"sub_questions": [
                {"query": "Goodwill under Ind AS 103", "level": "CA Final", "subjects": [], "framework": "Ind AS"},
                {"query": "Truck charged under two laws", "level": None, "subjects": [], "framework": None}]})}
        if system.startswith(SUFFICIENCY_HEAD):
            calls["suff"] += 1
            if calls["suff"] == 1:
                verdicts = [{"i": 1, "covered": True},
                            {"i": 2, "covered": False, "missing": "double jeopardy",
                             "rewrite": "double jeopardy section 26"}]
            else:
                verdicts = [{"i": 1, "covered": True}, {"i": 2, "covered": True}]
            return {**base, "text": json.dumps({"sub_questions": verdicts})}
        return {**base, "text": ANSWER}

    monkeypatch.setattr(llm, "chat", chat)
    return calls


def _client(system="phase5", router=False):
    return TestClient(app_mod.create_app(retriever=FakeRetriever(), system=system, router=router))


def _events(body: str) -> list[tuple[str, dict]]:
    out = []
    for block in body.split("\n\n"):
        lines = [l for l in block.splitlines() if l and not l.startswith(":")]
        if not lines:
            continue
        ev = next(l[7:] for l in lines if l.startswith("event: "))
        data = json.loads(next(l[6:] for l in lines if l.startswith("data: ")))
        out.append((ev, data))
    return out


def _check_payload(res: dict) -> None:
    assert set(res) == {"answer", "citations", "unverified_refs", "coverage", "trace", "seconds", "fallback",
                        "answered_by"}
    assert all(set(c) == {"n", "label", "chunk_id", "snippet", "source"} for c in res["citations"])
    assert isinstance(res["seconds"], float)


def test_health():
    with _client() as c:
        h = c.get("/health").json()
    assert h["status"] == "ok" and h["system"] == "phase5" and h["retriever_loaded"]
    assert h["reasoning_effort"] and set(h["models"]["providers"]) == {"answer", "planner", "sufficiency"}
    assert h["models"]["answer"] == GEMINI and h["models"]["planner"] == h["models"]["sufficiency"] == "claude-haiku-5-5"
    assert set(h["gemini_quota"]) == {"model", "used", "limit", "resets_at"}


@pytest.mark.parametrize("on, repair, shown", [(False, False, (0, 0)), (False, True, (0, 0)), (True, False, (1, 0)), (True, True, (1, 1))])
def test_health_shows_the_quality_pass(monkeypatch, on, repair, shown):
    monkeypatch.setattr(config, "APP_QUALITY_PASS", on)
    monkeypatch.setattr(config, "APP_COVERAGE_REPAIR", repair)
    with _client() as c:
        h = c.get("/health").json()
    assert (h["quality_pass"], h["coverage_repair"]) == shown


def test_the_default_app_answers_as_evaluated(fake_llm, monkeypatch):
    """Evaluated prompts, string-match warnings, no check after the answer."""
    import agent
    import answer
    monkeypatch.setattr(config, "APP_QUALITY_PASS", False)
    inner, seen = llm.chat, []

    def chat(messages, role=None, **kw):
        seen.append((role, messages[0]["content"]))
        return inner(messages, role=role, **kw)
    monkeypatch.setattr(llm, "chat", chat)
    with _client() as c:
        evs = _events(c.get("/ask/stream", params={"question": "Goodwill AS vs Ind AS, and the overloaded truck?"}).text)
    assert [e for e, _ in evs] == ["started", "planning", "sub_questions", "retrieving", "retrieving", "sufficiency", "sufficiency", "rewriting",
                                   "sufficiency", "sufficiency", "answering", "done"]
    res = evs[-1][1]["result"]
    _check_payload(res)
    assert res["unverified_refs"] == ["Section 999"] and "not confirmed" not in res["answer"] and "verification" not in res["trace"]
    assert not {r for r, _ in seen} & {"verify", "repair"} and not any(answer.FRAMEWORK_RULE in s for _, s in seen)
    assert {s for r, s in seen if r == "sufficiency"} == {agent.SUFFICIENCY}


def test_ask_phase5_payload_citations_and_unverified_refs(fake_llm):
    with _client() as c:
        r = c.post("/ask", json={"question": "Goodwill AS vs Ind AS, and the overloaded truck?"})
    assert r.status_code == 200
    res = r.json()
    _check_payload(res)
    sent = res["trace"]["retrieved"]                  # [n] cites the n-th chunk sent to the answer step
    assert sent == ["fr1", "aa1", "gca"]                # the original question's hits, then sub-question 2's
    by_id = {x["chunk_id"]: x for x in res["citations"]}
    assert all(sent[x["n"] - 1] == x["chunk_id"] for x in res["citations"])
    assert by_id["fr1"]["label"] == "Final / FR / Ch 13-U2 / para 5.5"
    assert by_id["aa1"]["label"] == "Inter / AA / Ch 5 / para 3.1"
    assert by_id["gca"]["label"] == "Inter / Law / Ch 1 / para 26"
    assert by_id["gca"]["snippet"].startswith("Double jeopardy")
    assert by_id["fr1"]["source"] == {"level": "Final", "subject": "Financial Reporting",
                                      "chapter_unit": "Ch 13-U2", "para": "para 5.5"}
    assert res["fallback"] is None and res["answered_by"] == {"model": GEMINI, "name": "Gemini Helium"}
    assert "[Final / FR / Ch 13-U2 / para 5.5]" in res["answer"] and "[1]" not in res["answer"]
    assert "See also Section 999 (not confirmed by the sources)." in res["answer"]
    assert res["unverified_refs"] == ["Section 999"]
    tr = res["trace"]
    assert tr["verification"]["checked"] == tr["verification"]["flagged"] == 1
    assert tr["system"] == "phase5" and tr["n_checks"] == 2 and tr["rewrites"] == ["double jeopardy section 26"]
    assert "gca" in tr["retrieved"] and fake_llm["suff"] == 2


def test_ask_rejects_empty_question():
    with _client() as c:
        assert c.post("/ask", json={"question": "   "}).status_code == 422
        assert c.post("/ask", json={}).status_code == 422


def test_stream_event_order_and_final_payload(fake_llm):
    with _client() as c:
        r = c.get("/ask/stream", params={"question": "Goodwill AS vs Ind AS, and the overloaded truck?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    evs = _events(r.text)
    names = [e for e, _ in evs]
    assert names == ["started", "planning", "sub_questions", "retrieving", "retrieving",
                     "sufficiency", "sufficiency", "rewriting",
                     "sufficiency", "sufficiency", "answering", "verifying", "done"]
    data = dict(enumerate(d for _, d in evs))
    assert [d["sub"] for e, d in evs if e == "retrieving"] == [1, 2]
    assert [d["status"] for e, d in evs if e == "sufficiency"] == ["checking", "checked", "checking", "checked"]
    assert evs[6][1]["missing"] == [{"sub": 2, "missing": "double jeopardy"}]
    assert evs[7][1]["query"] == "double jeopardy section 26"
    assert all("t" in d for d in data.values())
    final = evs[-1][1]["result"]
    _check_payload(final)
    assert final["unverified_refs"] == ["Section 999"]
    assert {c["chunk_id"] for c in final["citations"]} == {"fr1", "aa1", "gca"}


def test_stream_following_refs_event(fake_llm, monkeypatch):
    monkeypatch.setattr(refs, "nodes_of", lambda ids: ["General Clauses Act s.26"])
    monkeypatch.setattr(refs, "expand", lambda node, exclude=frozenset(): [c for c in ["gca"] if c not in exclude])

    class RefRetriever(FakeRetriever):
        def rerank(self, query, ids):          # the expanded chunk ranks above the shown ones
            return [CHUNKS[i] for i in sorted(dict.fromkeys(ids), key=lambda i: i != "gca")]

    with TestClient(app_mod.create_app(retriever=RefRetriever(), system="phase5", router=False)) as c:
        evs = _events(c.get("/ask/stream", params={"question": "Q"}).text)
    refs_ev = [d for e, d in evs if e == "following_refs"]
    assert refs_ev and refs_ev[0]["nodes"] == ["General Clauses Act s.26"] and refs_ev[0]["sub"] == 2
    assert "rewriting" not in [e for e, _ in evs] and evs[-1][0] == "done"


def test_stream_baseline_and_phase4_stages(fake_llm):
    with _client("baseline") as c:
        names = [e for e, _ in _events(c.get("/ask/stream", params={"question": "Q"}).text)]
    assert names == ["started", "retrieving", "answering", "verifying", "done"]
    with _client("phase4") as c:
        evs = _events(c.get("/ask/stream", params={"question": "Q"}).text)
    names = [e for e, _ in evs]
    assert names == ["started", "planning", "sub_questions", "retrieving", "retrieving", "answering", "verifying", "done"]
    assert fake_llm["suff"] == 0 and evs[-1][1]["result"]["trace"]["system"] == "phase4"


def test_stream_reports_errors(monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("provider down")
    monkeypatch.setattr(llm, "chat", boom)
    with _client("baseline") as c:
        evs = _events(c.get("/ask/stream", params={"question": "Q"}).text)
    assert evs[-1][0] == "error" and "provider down" in evs[-1][1]["message"]
    assert evs[-1][1]["title"] == "Something went wrong while answering" and evs[-1][1]["hint"]


def test_bad_system_and_index_page():
    with pytest.raises(ValueError):
        app_mod.create_app(retriever=FakeRetriever(), system="phase9")
    with _client() as c:
        r = c.get("/")
    assert r.status_code == 200 and "/ask/stream" in r.text


def test_subject_abbreviation_fallback():
    assert app_mod.subject_abbr("Financial Reporting") == "FR"
    assert app_mod.subject_abbr("Some New Paper") == "SNP"


def test_sources_with_the_same_label_are_told_apart():
    ch = {"level": "CA Final", "subject": "Indirect Tax Laws", "chapter": 2, "unit": None, "para": "4", "text": "t",
          "doc_type": "study_material", "page_start": 1, "printed_page": None}
    chunks = {c: {**ch, "chunk_id": c} for c in ("d#1", "d#2")} | {"e#1": {**ch, "chunk_id": "e#1", "chapter": 9}}
    out = {"raw_answer": "First [1]. Second [2]. Third [3].", "trace": {},
           "citations": [{"n": n, "chunk_id": c} for n, c in enumerate(("d#1", "d#2", "e#1"), 1)]}
    res = app_mod.build_payload(out, chunks, "phase5", 1.0)
    labels = [c["label"] for c in res["citations"]]
    assert len(set(labels)) == 3 and labels[0].endswith("(part 1)") and labels[1].endswith("(part 2)")
    assert "part" not in labels[2] and res["answer"] == f"First [{labels[0]}]. Second [{labels[1]}]. Third [{labels[2]}]."


# ---- fallback to Haiku: the app only, for the optional answer models only
GEMINI = "gemini-helium"


class _Status(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.status_code = code


def _gemini_down(monkeypatch, exc, calls):
    """The fake LLM's chat, but every Gemini call raises exc."""
    inner = llm.chat

    def chat(messages, model=None, **kw):
        calls.append((model, kw.get("retries")))
        if str(model).startswith("gemini"):
            raise exc
        return inner(messages, model=model, **kw)
    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(config, "APP_ANSWER_MODEL", GEMINI)


@pytest.mark.parametrize("exc, reason", [
    (llm.DailyLimitError("quota"), "limit"), (_Status(429), "limit"), (_Status(503), "unavailable"),
    (_Status(504), "timeout"), (llm.ProviderRefused("off"), "not_enabled"), (_Status(401), "key"),
    (RuntimeError("No Gemini key: set GEMINI_API_KEY in .env"), "key"), (_Status(400), "error"), (ValueError("x"), "error")])
def test_any_gemini_error_is_answered_by_haiku_with_a_notice(fake_llm, monkeypatch, exc, reason):
    calls = []
    _gemini_down(monkeypatch, exc, calls)
    with _client() as c:
        evs = _events(c.get("/ask/stream", params={"question": "Q"}).text)
    info = {"from": GEMINI, "to": "claude-haiku-5-5", "reason": reason}
    res = evs[-1][1]["result"]
    assert evs[-1][0] == "done" and res["fallback"] == info and res["citations"]
    assert res["answered_by"] == {"model": "claude-haiku-5-5", "name": "Claude Haiku"}
    assert [{k: d[k] for k in info} for e, d in evs if e == "fallback"] == [info]
    assert calls[-3:-1] == [(GEMINI, 1), ("claude-haiku-5-5", None)]        # one try, no back-off wait; then the check


@pytest.mark.parametrize("text, finish", [("", "stop"), ("  \n", None), ("Half an ans", "length"), ("x", "content_filter")])
def test_an_empty_or_cut_gemini_answer_goes_to_haiku_after_one_call(fake_llm, monkeypatch, text, finish):
    inner, calls = llm.chat, []

    def chat(messages, model=None, **kw):
        calls.append(model)
        out = inner(messages, model=model, **kw)
        return {**out, "text": text, "finish_reason": finish} if model == GEMINI else out
    monkeypatch.setattr(llm, "chat", chat)
    with _client() as c:
        res = c.post("/ask", json={"question": "Q"}).json()
    assert res["fallback"]["reason"] == "no_answer" and res["answered_by"]["name"] == "Claude Haiku"
    assert calls.count(GEMINI) == 1 and res["citations"]


@pytest.mark.parametrize("route", ["narrow", "compositional", "chain", "wide"])
def test_one_gemini_call_writes_the_answer_on_every_route(fake_llm, monkeypatch, route):
    inner, calls = llm.chat, []

    def chat(messages, model=None, role=None, **kw):
        calls.append((role, model))
        if role == "router":
            return {"text": json.dumps({"route": route, "concepts": [{"query": "a"}, {"query": "b"}]}), "prompt_tokens": 1,
                    "completion_tokens": 1, "seconds": 0.0, "finish_reason": "stop"}
        return inner(messages, model=model, role=role, **kw)
    monkeypatch.setattr(llm, "chat", chat)
    with _client(router=True) as c:
        res = c.post("/ask", json={"question": "Q"}).json()
    assert res["trace"]["route"] == route and res["coverage"] is None           # wide: the Phase 5 path, not wide.py
    assert [c for c in calls if c[1] == GEMINI] == [("answer", GEMINI)] == calls[-2:-1]
    assert calls[-1][0] == "verify"
    assert {m for r, m in calls if r != "answer"} == {"claude-haiku-5-5"}
    assert ("plan" in {r for r, _ in calls}) is (route != "narrow")


def test_an_evaluation_run_is_not_checked_and_keeps_its_prompts(fake_llm, monkeypatch):
    """eval.py never passes checked=True: same prompts, same string-match warnings, no extra call."""
    import agent
    import answer
    inner, seen = llm.chat, []

    def chat(messages, role=None, **kw):
        seen.append((role, messages[0]["content"]))
        return inner(messages, role=role, **kw)
    monkeypatch.setattr(llm, "chat", chat)
    out = agent.run("Q", FakeRetriever(), loop=True)
    assert "verify" not in {r for r, _ in seen} and out["ungrounded_refs"] and "verification" not in out["trace"]
    assert {s for r, s in seen if r == "sufficiency"} == {agent.SUFFICIENCY}
    assert not any(answer.FRAMEWORK_RULE in s for _, s in seen)
    seen.clear()
    agent.run("Q", FakeRetriever(), loop=True, checked=True)
    assert {s for r, s in seen if r == "sufficiency"} == {agent.SUFFICIENCY_CHECKED} != {agent.SUFFICIENCY}
    assert any(answer.FRAMEWORK_RULE in s for r, s in seen if r == "answer")


def test_no_fallback_outside_the_app(fake_llm, monkeypatch):
    import agent
    calls = []
    _gemini_down(monkeypatch, llm.DailyLimitError("quota"), calls)
    with pytest.raises(llm.DailyLimitError):                    # an evaluation run: no on_fallback
        agent.run("Q", FakeRetriever(), loop=True, answer_model=GEMINI)
    assert calls[-1][0] == GEMINI


def test_only_the_real_app_lifts_the_gemini_guard(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_GEMINI_ANSWER", False)
    with _client():
        assert config.ALLOW_GEMINI_ANSWER is False
    app_mod.allow_answer_model()
    assert config.ALLOW_GEMINI_ANSWER is True and config.ALLOW_NVIDIA_ANSWER is False
    monkeypatch.setattr(config, "ALLOW_GEMINI_ANSWER", False)
    monkeypatch.setattr(config, "APP_ANSWER_MODEL", "claude-haiku-5-5")
    app_mod.allow_answer_model()
    assert config.ALLOW_GEMINI_ANSWER is False
    with _client() as c:
        assert c.get("/health").json()["gemini_quota"] is None


def test_haiku_and_groq_errors_never_switch_models():
    seen = []

    def call(model, **kw):
        seen.append(model)
        raise llm.DailyLimitError("limit")
    for model in ("claude-haiku-5-5", "openai/gpt-oss-120b"):
        with pytest.raises(llm.DailyLimitError):
            llm.with_haiku_fallback(call, model, on_fallback=seen.append)
    assert seen == ["claude-haiku-5-5", "openai/gpt-oss-120b"]


@pytest.mark.parametrize("exc, title", [
    (llm.HaikuStop("Haiku spend cap: $1.99 spent"), "The spending limit for this app has been reached"),
    (llm.HaikuStop("No Anthropic key: set ANTHROPIC_API_KEY in .env"), "The answer model is not set up"),
    (llm.HaikuStop("Haiku API error (answer): RateLimitError: 429"), "The answer model is busy"),
    (llm.HaikuStop("Haiku API error (answer): APIConnectionError: x"), "The answer model could not be reached"),
    (llm.HaikuStop("Haiku refused (answer): None"), "The model declined to answer this question"),
    (llm.DailyLimitError("quota used up"), "The answer model has reached its limit for today"),
    (_Status(503), "The answer model could not be reached"),
    (KeyError("x"), "Something went wrong while answering"),
])
def test_friendly_errors(exc, title):
    out = app_mod.friendly_error(exc)
    assert out["title"] == title and out["hint"]


def test_warm_up_makes_no_llm_call_and_survives_a_missing_key(monkeypatch, capsys):
    built = []

    def no_key():
        raise llm.HaikuStop("No Anthropic key: set ANTHROPIC_API_KEY in .env")
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: pytest.fail("an LLM call"))
    monkeypatch.setattr(llm, "_haiku_client", no_key)
    monkeypatch.setattr(llm, "client", built.append)
    r = FakeRetriever()
    app_mod.warm_up(r)
    assert len(r.queries) == 1 and built == ["gemini"] and "No Anthropic key" in capsys.readouterr().out
