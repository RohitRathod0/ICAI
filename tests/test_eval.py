"""Offline tests for eval.py metric helpers."""
import json

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import citation_pairs, retrieval_recall, summarize

CAT = {
    "inter-aa-ch2": {"level": "CA Inter", "subject": "Advanced Accounting", "part": None, "chapter": "2", "unit": None},
    "inter-aa-ch10-u1": {"level": "CA Inter", "subject": "Advanced Accounting", "part": None, "chapter": "10", "unit": "1"},
    "inter-law-ch1": {"level": "CA Inter", "subject": "Corporate & Other Laws", "part": None, "chapter": "1", "unit": None},
}
CHUNKS = {
    "inter-aa-ch10-u2#0001": {**CAT["inter-aa-ch10-u1"], "unit": "2"},   # same chapter, other unit
    "inter-aa-ch2#0003": CAT["inter-aa-ch2"],
}


def test_units_of_one_chapter_are_different_keys():
    from eval import chapter_key
    assert chapter_key(CAT["inter-aa-ch10-u1"]) != chapter_key({**CAT["inter-aa-ch10-u1"], "unit": "2"})
    r, all_hit = retrieval_recall(["inter-aa-ch10-u1", "inter-law-ch1"], ["inter-aa-ch10-u2#0001"], CAT, CHUNKS)
    assert r == 0.0 and not all_hit        # another unit of the same chapter is not a hit


def test_recall_is_doc_level():
    r, all_hit = retrieval_recall(["inter-aa-ch2"], ["inter-aa-ch2#0003"], CAT, CHUNKS)
    assert r == 1.0 and all_hit


def test_citation_pairs():
    claims = citation_pairs("Borrowing costs are capitalised [1][3]. Hello.\nThe rate is 12% per annum [2].")
    assert claims == [("Borrowing costs are capitalised .", [1, 3]), ("The rate is 12% per annum .", [2])]


def test_summarize_per_type():
    rows = [
        {"type": "numerical", "recall": 1.0, "all_gold_hit": True, "correctness": 1.0,
         "citation_pairs": 4, "citation_supported": 3, "tokens": 100, "seconds": 2.0},
        {"type": "cross-doc", "recall": 0.5, "all_gold_hit": False, "correctness": 0.5,
         "citation_pairs": 0, "citation_supported": 0, "tokens": 300, "seconds": 4.0},
    ]
    s = {r["type"]: r for r in summarize(rows)}
    assert s["numerical"]["citation_precision"] == 0.75
    assert s["overall"]["n"] == 2 and s["overall"]["recall_at_k"] == 0.75


def test_summarize_reports_with_and_without_act_mismatch():
    base = {"recall": 1.0, "all_gold_hit": True, "citation_pairs": 1, "citation_supported": 1,
            "tokens": 10, "seconds": 1.0, "type": "single-doc"}
    rows = [{**base, "correctness": 1.0, "act_mismatch": False},
            {**base, "correctness": 0.0, "act_mismatch": True}]
    s = {(r["subset"], r["type"]): r for r in summarize(rows)}
    assert s[("all", "overall")]["correctness"] == 0.5
    assert s[("excl_act_mismatch", "overall")]["correctness"] == 1.0
    assert s[("excl_act_mismatch", "overall")]["n"] == 1


def test_parse_verdicts_tolerates_lists_and_strings():
    from eval import parse_verdicts
    got = parse_verdicts([{"claim": 1, "source": [1, 2], "supported": True},
                          {"claim": "2", "source": "3", "supported": False}, "junk"])
    assert got == {(1, 1): True, (1, 2): True, (2, 3): False}


def test_citation_pairs_marker_after_full_stop():
    claims = citation_pairs("- **Common purpose** – it creates unanimity of purpose. [1]  \n- It guides resource allocation in the firm. [2][3]")
    assert [ns for _, ns in claims] == [[1], [2, 3]]


def test_run_config_unchanged_for_default_baseline():
    from eval import run_config
    import config
    assert "retrieval_only" not in run_config("baseline")
    assert run_config("baseline")["k"] == config.FINAL_K
    assert run_config("agent", 12, True)["k"] == 12 and run_config("agent", 12, True)["retrieval_only"]


def test_summarize_retrieval_only_and_plan_stats():
    rows = [{"type": "cross-doc", "recall": 1.0, "all_gold_hit": True, "correctness": None,
             "citation_pairs": 0, "citation_supported": 0, "tokens": 10, "seconds": 1.0,
             "trace": {"plan_fallback": True, "n_sub_questions": 1}},
            {"type": "cross-doc", "recall": 0.5, "all_gold_hit": False, "correctness": None,
             "citation_pairs": 0, "citation_supported": 0, "tokens": 10, "seconds": 1.0,
             "trace": {"plan_fallback": False, "n_sub_questions": 3}}]
    s = {(x["subset"], x["type"]): x for x in summarize(rows)}[("all", "cross-doc")]
    assert s["correctness"] is None and s["plan_fallback_rate"] == 0.5 and s["sub_questions_per_q"] == 2.0


def test_compare_deltas(tmp_path):
    from eval import compare
    def row(qid, t, recall):
        return {"qid": qid, "type": t, "recall": recall, "all_gold_hit": recall == 1.0, "correctness": 1.0,
                "citation_pairs": 1, "citation_supported": 1, "tokens": 1, "seconds": 1.0, "trace": {}}
    for name, rs in (("a", [row("q1", "cross-doc", 0.5), row("q2", "single-doc", 1.0)]),
                     ("b", [row("q1", "cross-doc", 1.0), row("q2", "single-doc", 1.0), row("q3", "cross-doc", 0.0)])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rs), encoding="utf-8")
        (tmp_path / name / "config.json").write_text(json.dumps({"llm": "openai/gpt-oss-120b"}), encoding="utf-8")
    out = {(r["subset"], r["type"]): r for r in compare(str(tmp_path / "a"), str(tmp_path / "b"))}
    assert out[("all", "cross-doc")]["recall_at_k_delta"] == 0.5    # q3 ignored: not in both runs
    assert out[("all", "single-doc")]["recall_at_k_delta"] == 0.0
    assert out[("all", "cross-doc")]["improved"] == ["q1"] and out[("all", "single-doc")]["regressed"] == []


def test_citation_pairs_table_row_is_one_claim():
    raw = ("| Characteristic | Effect | Source |\n|---|---|---|\n"
           "| **Tangible** – a physical good (e.g., car, handset). | Shapes delivery. | [1] |\n"
           "| **Features** – design, quality. | Differentiates. | [1][2] |")
    assert [ns for _, ns in citation_pairs(raw)] == [[1], [1, 2]]


def test_phase4_verdict():
    from eval import phase4_verdict
    comp = {"recall_at_k_delta": 0.25}
    single = {"regressed": ["q02"]}
    assert "PASS" in phase4_verdict(comp, {"improved": ["q40"], "regressed": ["q11"]}, single)
    assert "FAIL" in phase4_verdict(comp, {"improved": [], "regressed": ["q11"]}, single)
    assert "FAIL" in phase4_verdict({"recall_at_k_delta": 0.0}, {"improved": [], "regressed": []}, single)
    assert "FAIL" in phase4_verdict(comp, {"improved": [], "regressed": []}, {"regressed": ["q02", "q05"]})


def test_recall_alternative_gold_slot():
    retrieved = ["inter-aa-ch2#0003"]
    alt = [["inter-aa-ch2", "inter-law-ch1"]]
    assert retrieval_recall(alt, retrieved, CAT, CHUNKS) == (1.0, True)
    assert retrieval_recall([*alt, "inter-aa-ch10-u1"], retrieved, CAT, CHUNKS) == (0.5, False)
    assert retrieval_recall(["inter-law-ch1"], retrieved, CAT, CHUNKS) == (0.0, False)


def test_compare_refuses_different_answer_models(tmp_path):
    import pytest
    from eval import compare
    for name, cfg in (("a", {"llm": "openai/gpt-oss-120b"}),
                      ("b", {"roles": {"answer": {"provider": "gemini", "model": "gemini-3.8-flash"}}})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.jsonl").write_text("", encoding="utf-8")
        (tmp_path / name / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(SystemExit, match="answer model differs"):
        compare(str(tmp_path / "a"), str(tmp_path / "b"))


def test_rejudge_all_switches_config_only_when_every_row_is_done(tmp_path, monkeypatch):
    import config
    import eval as ev
    rows = [{"qid": q, "type": "single-doc", "recall": 1.0, "all_gold_hit": True, "correctness": 0.5,
             "citation_pairs": 1, "citation_supported": 0, "tokens": 1, "seconds": 1.0, "trace": {},
             "answer": "a", "raw_answer": "a [1]", "sources_sent": ["c1"], "retrieved": ["c1"]} for q in ("q1", "q2")]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({"system": "baseline", "judge": "old-judge"}), encoding="utf-8")
    eset = tmp_path / "eval_set.jsonl"
    eset.write_text("".join(json.dumps({"qid": q, "question": "Q", "official_answer": "A"}) + "\n" for q in ("q1", "q2")))
    monkeypatch.setattr(ev, "EVAL_SET", eset)
    monkeypatch.setattr(ev, "_load_chunk_meta", lambda: [{"chunk_id": "c1", "text": "t"}])
    monkeypatch.setattr(config, "JUDGE_MODEL", "new-judge")
    calls = {"n": 0}

    def corr(item, ans):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("daily limit")
        return {"score": 1.0, "reason": "ok"}
    monkeypatch.setattr(ev, "judge_correctness", corr)
    monkeypatch.setattr(ev, "judge_citations", lambda raw, src: {"pairs": 1, "supported": 1, "verdicts": []})
    import pytest
    with pytest.raises(RuntimeError):
        ev.rejudge_all(tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["judge"] == "old-judge"   # half done: unchanged
    ev.rejudge_all(tmp_path)                                                               # resume
    cfg = json.loads((tmp_path / "config.json").read_text())
    saved = [json.loads(l) for l in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert cfg["judge"] == "new-judge" and cfg["rejudged_from"]["judge"] == "old-judge"
    assert calls["n"] == 3 and all(r["judge_model"] == "new-judge" and r["correctness"] == 1.0 for r in saved)


def test_saved_retrieval_returns_the_run_chunks_in_order(tmp_path, monkeypatch):
    import eval as ev, index
    monkeypatch.setattr(index, "load_chunks", lambda: [{"chunk_id": c, "text": c} for c in ("a", "b", "c")])
    eset = tmp_path / "eval_set.jsonl"
    eset.write_text(json.dumps({"qid": "q01", "question": "Q one"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(ev, "EVAL_SET", eset)
    run = tmp_path / "run"; run.mkdir()
    (run / "results.jsonl").write_text(json.dumps({"qid": "q01", "retrieved": ["c", "a"]}) + "\n", encoding="utf-8")
    (run / "config.json").write_text(json.dumps({"k": 12}), encoding="utf-8")
    r = ev.SavedRetrieval(run)
    assert [c["chunk_id"] for c in r.retrieve("Q one")] == ["c", "a"]
    with pytest.raises(KeyError):
        r.retrieve("unknown question")
    assert ev.run_config("baseline", reuse_retrieval=run)["reuse_retrieval"] == "run"


# ---------------------------------------------------------------- --eval-set
def test_eval_set_path_override_run_config_and_default(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    import eval as ev

    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    default, other = tmp_path / "eval_set.jsonl", tmp_path / "eval_set_final.jsonl"
    default.write_text('{"qid": "q01"}\n', encoding="utf-8")
    other.write_text('{"qid": "f01", "type": "final-single"}\n', encoding="utf-8")
    monkeypatch.setattr(ev, "EVAL_SET", default)

    assert ev.eval_set_path() == default
    assert ev.eval_set_path(override="eval_set_final.jsonl") == other      # name resolved in EVAL_DIR
    with pytest.raises(SystemExit):
        ev.eval_set_path(override="missing.jsonl")

    # the default set adds nothing to the run config (older runs resume unchanged)
    assert "eval_set" not in ev.run_config("baseline", eval_set=default)
    cfg = ev.run_config("baseline", eval_set=other)
    assert cfg["eval_set"] == "eval_set_final.jsonl"
    with pytest.raises(SystemExit):
        ev.run_config("baseline", eval_set=Path(__file__))                  # must live in EVAL_DIR

    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert ev.eval_set_path(run) == other                                    # rescore/rejudge follow the run
    assert [i["qid"] for i in ev.load_items(ev.eval_set_path(run))] == ["f01"]


def test_summarize_reports_final_types():
    import eval as ev

    row = {"type": "final-composed", "recall": 0.5, "all_gold_hit": False, "citation_pairs": 0,
           "citation_supported": 0, "tokens": 10, "seconds": 1.0, "correctness": 1.0, "trace": {}}
    types = {s["type"] for s in ev.summarize([row])}
    assert {"final-composed", "overall"} <= types


def test_wide_questions_are_judged_per_slot_with_the_full_answer(monkeypatch):
    import eval as ev
    import llm

    item = {"question": "Related parties across frameworks?", "official_answer": "unused when key_slots exist",
            "key_slots": [{"slot": "AS 18", "key": "k1"}, {"slot": "SA 550", "key": "k2"},
                          {"slot": "GST", "key": "k3"}]}
    answer = "A" * 9000 + " TAIL-MARKER"            # longer than the 6,000-char single-judge cut
    seen = []
    scores = iter([1, 0.5, 0.7])                     # 0.7 is not a valid grade -> 0

    def fake_chat(messages, **kw):
        seen.append(messages)
        return {"text": json.dumps({"score": next(scores), "reason": "r"})}

    monkeypatch.setattr(llm, "chat", fake_chat)
    out = ev.judge_correctness(item, answer)
    assert len(seen) == 3
    assert all(m[0]["content"] == ev.JUDGE_SLOT for m in seen)
    for m, slot in zip(seen, ("AS 18", "SA 550", "GST")):
        assert f"Part to grade: {slot}" in m[1]["content"] and "TAIL-MARKER" in m[1]["content"]
    assert "k1" in seen[0][1]["content"] and "k2" not in seen[0][1]["content"]   # only that slot's key
    assert [s["score"] for s in out["slots"]] == [1.0, 0.5, 0.0]
    assert out["score"] == 0.5 and out["reason"] == "AS 18 1; SA 550 0.5; GST 0"


def test_gold_slot_hits_in_order_with_alternatives():
    import eval as ev

    gold = ["inter-law-ch1", ["inter-aa-ch2", "inter-law-ch1"], "inter-aa-ch10-u1"]
    hits = ev.gold_slot_hits(gold, ["inter-aa-ch2#0003", "inter-aa-ch10-u2#0001"], CAT, CHUNKS)
    assert hits == [False, True, False]              # unit 2 is not unit 1


def test_slot_judge_recorded_only_for_sets_with_key_slots(tmp_path, monkeypatch):
    import eval as ev

    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    final, wide = tmp_path / "eval_set_final.jsonl", tmp_path / "eval_set_wide.jsonl"
    final.write_text('{"qid": "f01"}\n', encoding="utf-8")
    wide.write_text(json.dumps({"qid": "w01", "key_slots": [{"slot": "a", "key": "b"}]}) + "\n", encoding="utf-8")
    assert "slot_judge" not in ev.run_config("phase5", eval_set=final)        # queued Final runs unchanged
    assert len(ev.run_config("phase6", eval_set=wide)["slot_judge"]) == 10


def test_mixed_chunk_budgets_are_refused(tmp_path, monkeypatch):
    import eval as ev
    monkeypatch.setattr(ev, "RUNS_DIR", tmp_path)
    for name, cfg in (("old", {"llm": "m", "k": 8}), ("new", {"llm": "m", "k": 12})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (tmp_path / name / "results.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="chunks per question differ"):
        ev.compare("old", "new")
    saved = object.__new__(ev.SavedRetrieval)
    saved.k, saved.name, saved.by_question, saved.chunks = 8, "old", {"Q": []}, {}
    assert saved.retrieve("Q", k=8) == []
    with pytest.raises(SystemExit, match="needs 12"):
        saved.retrieve("Q", k=12)


def test_judges_reason_before_score():
    import eval as ev
    for prompt in (ev.JUDGE_CORRECTNESS, ev.JUDGE_SLOT):
        assert 0 < prompt.index('"reason"') < prompt.index('"score"')


def test_judges_see_the_full_answer_and_sources(monkeypatch):
    import eval as ev
    seen = []

    def chat(messages, **kw):
        seen.append(messages[1]["content"])
        return {"text": '{"reason": "ok", "score": 1, "verdicts": []}'}
    monkeypatch.setattr(ev.llm, "chat", chat)
    ev.judge_correctness({"question": "Q" * 5000, "official_answer": "O" * 7000}, "x" * 9000 + "TOTAL")
    assert "O" * 7000 in seen[0] and seen[0].endswith("TOTAL") and "Q" * 5000 in seen[0]
    ev.judge_citations("The limit is two crore rupees [1].", [{"text": "s" * 5000 + "TAIL"}])
    assert "TAIL" in seen[1]
