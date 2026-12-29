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
from agent import merge, sufficiency_loop


def _t(cid, doc, text="x"):
    return {"chunk_id": cid, "doc_id": doc, "framework": None, "text": text, "heading_path": []}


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
    r = LoopRetriever({"double jeopardy section 26": [_t("gca26", "gca")]}, {"gca26": 1})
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


class SameDocRetriever:
    """All chunks from one document; rerank scores depend on the query, as a cross-encoder's do."""
    def __init__(self, chunks, scores):
        self.chunks, self.scores, self.queries = {c["chunk_id"]: c for c in chunks}, scores, []

    def rerank(self, query, ids):
        self.queries.append(query)
        table = self.scores[query]
        return [self.chunks[i] for i in sorted(dict.fromkeys(ids), key=lambda i: -table[i])]


def _expand_three_hops(monkeypatch, sub_scores):
    """An initial chunk "ans" and, per hop, one new chunk of the same document."""
    import refs
    old, new = ["o1", "ans", "o2"], ["n1", "n2", "n3"]
    monkeypatch.setattr(refs, "nodes_of", lambda ids: ["A s.1", "A s.2", "A s.3"])
    monkeypatch.setattr(refs, "expand", lambda node, exclude=frozenset(): [
        c for c in ["n" + node[-1]] if c not in exclude])
    monkeypatch.setattr(agent, "MAX_NODES_PER_HOP", 1)
    _fake_checks(monkeypatch, [[{"i": 1, "covered": False, "missing": "m", "rewrite": "rw"}]] * 3)
    chunks = [_t(c, "doc") for c in old + new]
    r = SameDocRetriever(chunks, {"rw": {**dict.fromkeys(old, 0), **dict.fromkeys(new, 9)}, "q": sub_scores})
    subs = [{"query": "q", "level": None, "subjects": [], "framework": None}]
    ranks, tr, _ = sufficiency_loop("Q", subs, [chunks[:3]], r, 8, [lambda c: True])
    assert [a["added"] for h in tr["hops"] for a in h["actions"]] == [["n1"], ["n2"], ["n3"]]
    return [c["chunk_id"] for c in merge(ranks, 8)]


def test_initial_answer_chunk_survives_expansion_from_same_document(monkeypatch):
    """The q04 bug: three expansions of one document filled its per-document cap."""
    final = _expand_three_hops(monkeypatch, {"ans": 9, "o1": 3, "o2": 1, "n1": 5, "n2": 4, "n3": 2})
    assert final == ["ans", "n1", "n2"]              # cap of 3 kept, best evidence first


def test_better_expanded_chunks_still_replace_weak_initial_ones(monkeypatch):
    final = _expand_three_hops(monkeypatch, {"ans": 1, "o1": 3, "o2": 2, "n1": 9, "n2": 8, "n3": 7})
    assert final == ["n1", "n2", "n3"]


def test_sufficiency_check_sees_the_whole_chunk(monkeypatch):
    seen = []

    def chat(messages, **kw):
        seen.append(messages[-1]["content"])
        return {"text": json.dumps({"sub_questions": [{"i": 1, "covered": True}]}),
                "prompt_tokens": 1, "completion_tokens": 1}
    monkeypatch.setattr(agent.llm, "chat", chat)
    subs = [{"query": "q", "level": None, "subjects": [], "framework": None}]
    agent.check_sufficiency("Q", subs, [[_t("a", "d", "x" * 5000 + " absoluta sententia")]], 2)
    assert "absoluta sententia" in seen[0]


def _ids(chunks):
    return [c["chunk_id"] for c in chunks]


def test_select_keeps_the_baselines_top_8_and_adds_4():
    base = [_t(f"b{i}", f"d{i // 3}") for i in range(12)]
    subs = [[_t("b1", "d0"), _t("s1", "x"), _t("s2", "x")], [_t("s3", "d0"), _t("s4", "y"), _t("s5", "y")]]
    got = _ids(agent.select(base, subs, 12))
    assert got[:8] == [f"b{i}" for i in range(8)]                  # the baseline's own top 8, in order
    assert got[8:] == ["s1", "s4", "s2", "s5"]                     # b1 is a duplicate; s3's document is full
    one = _ids(agent.select(base, [[_t("b0", "d0"), _t("s1", "x")]], 12))
    assert one == [f"b{i}" for i in range(8)] + ["s1", "b8", "b9", "b10"]     # free slots: the next base hits


def test_phase5_never_loses_a_baseline_top_8_chunk(monkeypatch):
    """However the plan and loop turn out, the answer step gets the baseline's top 8 first."""
    base = [_t(f"b{i}", f"d{i}") for i in range(12)]
    other = [_t(f"s{i}", "z") for i in range(12)]

    class R:
        chunks = {}

        def retrieve(self, query, filters=None, k=12, trace=None):
            return (base if query == "Q" else other)[:k]
    monkeypatch.setattr(agent, "subject_catalog", lambda chunks: {})
    monkeypatch.setattr(agent, "plan", lambda q, c: (
        [{"query": "s", "level": None, "subjects": [], "framework": None}],
        {"fallback": False, "prompt_tokens": 1, "completion_tokens": 1, "seconds": 0.0}))
    _fake_checks(monkeypatch, [[{"i": 1, "covered": True}]])
    out = agent.run("Q", R(), k=12, answer=False, loop=True)
    assert out["retrieved"] == _ids(base[:8]) + ["s0", "s1", "s2", "b8"]      # 3 per document, then base
    assert out["trace"]["phase4_retrieved"] == out["retrieved"] and out["trace"]["base_retrieved"] == _ids(base)
