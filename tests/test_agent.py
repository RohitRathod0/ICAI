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
