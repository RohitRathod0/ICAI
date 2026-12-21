"""Phase 4 agent tests that need no LLM or models."""
from agent import _clean_plan, merge, retrieve_sub

CAT = {"CA Inter": {"Auditing & Ethics", "Advanced Accounting"}, "CA Final": {"Financial Reporting"}}


def test_clean_plan_drops_invalid_filters_and_caps_subquestions():
    raw = {"sub_questions": [
        {"query": "What does AS 26 say about research?", "level": "CA Inter",
         "subjects": ["Advanced Accounting", "Made-up Subject", "Financial Reporting"], "framework": "AS"},
        {"query": "Audit procedures for intangibles", "level": "Inter", "subjects": ["Auditing & Ethics"],
         "framework": "GAAP"},
        {"query": "  "}, {"query": "q3"}, {"query": "q4"}, {"query": "q5"},
    ]}
    subs = _clean_plan(raw, "Q", CAT)
    assert len(subs) == 3                                  # first 4 entries, blank one dropped
    assert subs[0]["subjects"] == ["Advanced Accounting"]  # unknown + wrong-level subject dropped
    assert subs[0]["framework"] == "AS"
    assert subs[1]["level"] is None and subs[1]["framework"] is None
    assert subs[1]["subjects"] == ["Auditing & Ethics"]


def test_clean_plan_falls_back_to_the_question():
    assert _clean_plan({}, "Whole question", CAT) == [
        {"query": "Whole question", "level": None, "subjects": [], "framework": None}]


def _c(cid, doc, framework=None):
    return {"chunk_id": cid, "doc_id": doc, "framework": framework}


def test_merge_round_robin_dedupe_and_doc_cap():
    a = [_c("a1", "d1"), _c("a2", "d1"), _c("a3", "d1"), _c("a4", "d1")]
    b = [_c("a1", "d1"), _c("b1", "d2"), _c("b2", "d2")]
    got = [c["chunk_id"] for c in merge([a, b], 8)]
    assert got == ["a1", "a2", "b1", "a3", "b2"]           # d1 capped at 3, a1 once
    assert len(merge([a, b], 2)) == 2


class FakeRetriever:
    def __init__(self, filtered, unfiltered):
        self.filtered, self.unfiltered = filtered, unfiltered

    def retrieve(self, query, filters=None, k=8, trace=None):
        if trace is not None:
            trace.update({"query": query, "filters": filters})
        return list(self.filtered if filters else self.unfiltered)[:k]


def test_retrieve_sub_tops_up_and_drops_other_framework():
    r = FakeRetriever([_c("f1", "d1", "AS")],
                      [_c("f1", "d1", "AS"), _c("x1", "d9", "Ind AS"), _c("u1", "d2"), _c("u2", "d3")])
    sub = {"query": "AS 2 inventory", "level": "CA Inter", "subjects": ["Advanced Accounting"], "framework": "AS"}
    hits, tr = retrieve_sub(r, sub, 3)
    assert [c["chunk_id"] for c in hits] == ["f1", "u1", "u2"]
    assert tr["topped_up"] == 2


# ---------------------------------------------------------------- Phase 5 loop
import json

import agent
from agent import _interleave, sufficiency_loop


def _t(cid, doc, text="x"):
    return {"chunk_id": cid, "doc_id": doc, "framework": None, "text": text, "heading_path": []}


def test_interleave_keeps_old_evidence():
    got = [c["chunk_id"] for c in _interleave([_t("n1", "d"), _t("o1", "d")], [_t("o1", "d"), _t("o2", "d")])]
    assert got == ["n1", "o1", "o2"]


class LoopRetriever:
    """retrieve() answers rewrites; rerank() orders by a fixed score table."""
    def __init__(self, by_query, scores):
        self.by_query, self.scores = by_query, scores

    def retrieve(self, query, filters=None, k=8, trace=None):
        return list(self.by_query.get(query, []))[:k]

    def rerank(self, query, ids):
        return sorted((_t(i, "d" + i) for i in dict.fromkeys(ids)), key=lambda c: -self.scores.get(c["chunk_id"], 0))


def _fake_checks(monkeypatch, verdict_lists):
    calls = iter(verdict_lists)

    def chat(messages, **kw):
        return {"text": json.dumps({"sub_questions": next(calls)}), "prompt_tokens": 10, "completion_tokens": 5}
    monkeypatch.setattr(agent.llm, "chat", chat)


def test_loop_stops_when_covered(monkeypatch):
    _fake_checks(monkeypatch, [[{"i": 1, "covered": True}]])
    subs = [{"query": "q", "level": None, "subjects": [], "framework": None}]
    ranks, tr, tokens = sufficiency_loop("Q", subs, [[_t("a", "d1")]], LoopRetriever({}, {}), 8, [lambda c: True])
    assert tr["n_checks"] == 1 and tr["n_expansion_hops"] == 0 and tr["all_covered"] and tokens == 15


def test_loop_rewrites_when_no_node_helps(monkeypatch):
    import refs
    monkeypatch.setattr(refs, "nodes_of", lambda ids: [])
    _fake_checks(monkeypatch, [
        [{"i": 1, "covered": False, "missing": "double jeopardy", "rewrite": "double jeopardy section 26"}],
        [{"i": 1, "covered": True}]])
    subs = [{"query": "charged twice", "level": None, "subjects": [], "framework": None}]
    r = LoopRetriever({"double jeopardy section 26": [_t("gca26", "gca")]}, {})
    ranks, tr, _ = sufficiency_loop("Q", subs, [[_t("a", "d1")]], r, 8, [lambda c: True])
    assert [c["chunk_id"] for c in ranks[0]][:2] == ["gca26", "a"]
    assert tr["rewrites"] == ["double jeopardy section 26"] and tr["n_checks"] == 2 and tr["all_covered"]


def test_loop_expands_reference_node_and_caps_hops(monkeypatch):
    import refs
    monkeypatch.setattr(refs, "nodes_of", lambda ids: ["Companies Act s.68"])
    monkeypatch.setattr(refs, "expand", lambda node, exclude=frozenset(): [c for c in ["s68a", "s68b"] if c not in exclude])
    never = [{"i": 1, "covered": False, "missing": "section 68 conditions", "rewrite": "buy-back section 68"}]
    _fake_checks(monkeypatch, [never] * 5)
    subs = [{"query": "buy-back", "level": None, "subjects": [], "framework": None}]
    r = LoopRetriever({}, {"s68a": 9, "a": 5, "s68b": 1})
    ranks, tr, _ = sufficiency_loop("Q", subs, [[_t("a", "d1")]], r, 8, [lambda c: True])
    first = tr["hops"][0]["actions"][0]
    assert first["kind"] == "expand" and first["added"] == ["s68a"]      # s68b scores below the shown chunk
    assert tr["nodes_followed"] == ["Companies Act s.68"]
    assert tr["n_checks"] <= agent.MAX_HOPS and not tr["all_covered"]


def test_one_sufficiency_call_per_hop_covers_all_subquestions(monkeypatch):
    """Four sub-questions, none ever covered: exactly one check call per hop, each carrying
    all four sub-questions, and at most MAX_HOPS (3) calls for the question."""
    import refs
    monkeypatch.setattr(refs, "nodes_of", lambda ids: [])
    seen = []

    def chat(messages, **kw):
        seen.append(messages[-1]["content"])
        n = len(seen)
        return {"text": json.dumps({"sub_questions": [
            {"i": i, "covered": False, "missing": "x", "rewrite": f"r{i} hop{n}"} for i in range(1, 5)]}),
            "prompt_tokens": 1, "completion_tokens": 1}
    monkeypatch.setattr(agent.llm, "chat", chat)
    subs = [{"query": f"s{i}", "level": None, "subjects": [], "framework": None} for i in range(1, 5)]
    by_query = {f"r{i} hop{h}": [_t(f"n{i}{h}", f"d{i}{h}")] for i in range(1, 5) for h in range(1, 6)}
    ranks, tr, _ = sufficiency_loop("Q", subs, [[_t(f"a{i}", f"d{i}")] for i in range(1, 5)],
                                    LoopRetriever(by_query, {}), 8, [lambda c: True] * 4)
    assert len(seen) == tr["n_checks"] == agent.MAX_HOPS == 3
    assert all(all(f"Sub-question {i}:" in p for i in range(1, 5)) for p in seen)


def test_sufficiency_json_failure_counts_as_covered(monkeypatch):
    class Err(Exception):
        status_code = 400

    def chat(messages, **kw):
        raise Err("Failed to generate JSON")
    monkeypatch.setattr(agent.llm, "chat", chat)
    subs = [{"query": "q", "level": None, "subjects": [], "framework": None}]
    verdicts, resp = agent.check_sufficiency("Q", subs, [[_t("a", "d1")]], 2)
    assert verdicts[0]["covered"] and not verdicts[0]["parsed"] and resp["prompt_tokens"] == 0
