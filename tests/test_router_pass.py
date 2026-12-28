"""router_pass.py with a fake router LLM (no network, no GPU)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import llm
import router_pass as rp

def _items():
    types = ["single-doc", "cross-doc", "final-single", "wide", "wide"]
    return [("set.jsonl", {"qid": f"x{i}", "type": t, "question": f"question {i} {t}"}) for i, t in enumerate(types)]


def _fake_chat(route_for):
    def chat(messages, **kw):
        q = messages[1]["content"]
        route = route_for(q)
        body = {"route": route, "concepts": [{"query": "related party"}] if route == "wide" else []}
        return {"text": json.dumps(body), "prompt_tokens": 5, "completion_tokens": 3, "seconds": 0.1,
                "finish_reason": "stop"}
    return chat


def test_classify_checkpoints_resumes_and_confusion(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "chat", lambda m, **kw: (calls.append(m[1]["content"]),
                                                     _fake_chat(lambda q: "wide" if "wide" in q else "narrow")(m))[1])
    out = tmp_path / "results.jsonl"
    rows = rp.classify(_items()[:2], out, log=lambda s: None)
    rows = rp.classify(_items(), out, log=lambda s: None)            # resume: only the 3 new ones
    assert len(calls) == 5 and [r["qid"] for r in rows] == ["x0", "x1", "x2", "x3", "x4"]
    table = rp.confusion(rows)
    assert "| single-doc | 1 | 0 | 0 | 0 | 1 |" in table and "| wide | 0 | 0 | 0 | 2 | 2 |" in table
    assert "| all | 3 | 0 | 0 | 2 | 5 |" in table
    v = rp.verdict(rows)
    assert v["passed"] and v["wide_to_wide"] == "2/2" and v["non_wide_to_wide"] == "0/3"
    t = rp.timing(rows)
    assert t["completion_tokens_mean"] == 3 and t["retried_cut"] == 0 and t["max"] >= t["median"]
    assert all(r["tokens"] == 8 for r in rows)


def test_verdict_fails_on_missed_wide_or_too_many_false_wide():
    rows = [{"qid": "w1", "type": "wide", "route": "compositional"},
            {"qid": "w2", "type": "wide", "route": "wide"}]
    assert not rp.verdict(rows)["passed"] and rp.verdict(rows)["missed_wide"] == ["w1"]
    rows = [{"qid": "w1", "type": "wide", "route": "wide"}] + \
           [{"qid": f"q{i}", "type": "cross-doc", "route": "wide"} for i in range(3)]
    v = rp.verdict(rows)
    assert not v["passed"] and v["false_wide"] == ["q0", "q1", "q2"]
    rows = rows[:3]                                                              # 2 false wide: allowed
    assert rp.verdict(rows)["passed"]


def test_wide_without_concepts_counts_as_compositional(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda m, **kw: {"text": json.dumps({"route": "wide", "concepts": []}),
                                                      "prompt_tokens": 1, "completion_tokens": 1, "seconds": 0.1,
                                                      "finish_reason": "stop"})
    rows = rp.classify(_items()[3:4], tmp_path / "r.jsonl", log=lambda s: None)
    assert rows[0]["route"] == "compositional" and rows[0]["route_raw"] == "wide"
