"""app.py tests: fake LLM + fake retriever, no models, no network, no data files."""
import json

import pytest
from fastapi.testclient import TestClient

import app as app_mod
import llm
import refs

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
    assert set(res) == {"answer", "citations", "unverified_refs", "coverage", "trace", "seconds"}
    assert all(set(c) == {"n", "label", "chunk_id", "snippet"} for c in res["citations"])
    assert isinstance(res["seconds"], float)


def test_health():
    with _client() as c:
        h = c.get("/health").json()
    assert h["status"] == "ok" and h["system"] == "phase5" and h["retriever_loaded"]
    assert h["reasoning_effort"] and set(h["models"]["providers"]) == {"answer", "planner", "sufficiency"}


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
    assert "[Final / FR / Ch 13-U2 / para 5.5]" in res["answer"] and "[1]" not in res["answer"]
    assert "Unverified reference" not in res["answer"]          # moved to unverified_refs
    assert res["unverified_refs"] == ["Section 999"]
    tr = res["trace"]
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
                     "sufficiency", "sufficiency", "answering", "done"]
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
    assert names == ["started", "retrieving", "answering", "done"]
    with _client("phase4") as c:
        evs = _events(c.get("/ask/stream", params={"question": "Q"}).text)
    names = [e for e, _ in evs]
    assert names == ["started", "planning", "sub_questions", "retrieving", "retrieving", "answering", "done"]
    assert fake_llm["suff"] == 0 and evs[-1][1]["result"]["trace"]["system"] == "phase4"


def test_stream_reports_errors(monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("provider down")
    monkeypatch.setattr(llm, "chat", boom)
    with _client("baseline") as c:
        evs = _events(c.get("/ask/stream", params={"question": "Q"}).text)
    assert evs[-1][0] == "error" and "provider down" in evs[-1][1]["message"]


def test_bad_system_and_index_page():
    with pytest.raises(ValueError):
        app_mod.create_app(retriever=FakeRetriever(), system="phase9")
    with _client() as c:
        r = c.get("/")
    assert r.status_code == 200 and "EventSource" in r.text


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
