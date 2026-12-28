"""phase6_regression.py on synthetic runs (no LLM, no GPU)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval as ev
import phase6_regression as pr


def _row(qid, typ, recall, corr, **kw):
    return {"qid": qid, "type": typ, "recall": recall, "all_gold_hit": recall == 1, "correctness": corr,
            "citation_pairs": 0, "citation_supported": 0, "tokens": 1, "seconds": 1.0, "trace": {}, **kw}


def _write(root, name, rows, cfg=None):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "config.json").write_text(json.dumps(cfg or {"system": "phase5", "llm": "m"}), encoding="utf-8")


ROUTER = [{"qid": "q1", "route": "narrow"}, {"qid": "q2", "route": "wide"},
          {"qid": "q3", "route": "compositional"}, {"qid": "q4", "route": "wide"}]
P5 = [_row("q1", "single-doc", 1.0, 1.0), _row("q2", "cross-doc", 0.5, 0.5),
      _row("q3", "composed", 0.5, 1.0), _row("q4", "single-doc", 1.0, 1.0)]


def test_combine_reuses_phase5_rows_for_non_wide_routes():
    p6 = [_row("q2", "cross-doc", 1.0, 1.0, trace={"route": "wide"}), _row("q4", "single-doc", 1.0, 0.5)]
    out = pr.combine(P5, p6, ROUTER, "phase5-nv")
    assert [r["combined_source"] for r in out] == ["phase5-nv", "phase6", "phase5-nv", "phase6"]
    assert out[0]["trace"]["route"] == "narrow" and out[1]["recall"] == 1.0
    res = pr.check(P5, out)
    assert res["from_phase6"] == ["q2", "q4"] and res["recall_improved"] == ["q2"] and not res["recall_regressed"]
    assert res["correctness_improved"] == ["q2"] and res["correctness_regressed"] == ["q4"] and res["passed"]


def test_check_fails_on_net_regression_or_lost_single_doc_gold():
    p6 = [_row("q2", "cross-doc", 0.0, 0.5), _row("q4", "single-doc", 0.0, 1.0)]
    res = pr.check(P5, pr.combine(P5, p6, ROUTER, "p5"))
    assert res["recall_regressed"] == ["q2", "q4"] and res["single_doc_lost_gold"] == ["q4"] and not res["passed"]


def test_combine_refuses_missing_phase6_rows_or_routes():
    with pytest.raises(SystemExit):
        pr.combine(P5, [_row("q2", "cross-doc", 1.0, 1.0)], ROUTER, "p5")          # q4 not run
    with pytest.raises(SystemExit):
        pr.combine(P5, [], ROUTER[:2], "p5")                                       # q3 has no route


def test_main_writes_combined_run_and_app_default(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RUNS_DIR", tmp_path)
    _write(tmp_path, "p5", P5)
    _write(tmp_path, "p6w", [_row("q2", "cross-doc", 1.0, 1.0), _row("q4", "single-doc", 1.0, 1.0)])
    _write(tmp_path, "router", ROUTER)
    (tmp_path / "router" / "verdict.json").write_text(json.dumps({"passed": True, "complete": True}))
    monkeypatch.setattr(sys, "argv", ["x", "--router", "router", "--set", "p5", "p6w", "p6c"])
    pr.main()
    saved = json.loads((tmp_path / "router" / "phase6_regression.json").read_text())
    assert saved["app_default"] == "phase6" and saved["sets"]["p6c"]["passed"]
    assert json.loads((tmp_path / "p6c" / "config.json").read_text())["combined_from"]["phase5"] == "p5"
    assert (tmp_path / "p6c" / "metrics.csv").exists()
    (tmp_path / "router" / "verdict.json").write_text(json.dumps({"passed": False, "complete": True}))
    pr.main()
    assert json.loads((tmp_path / "router" / "phase6_regression.json").read_text())["app_default"] == "phase5"


def test_only_qids_rejects_a_qid_not_in_the_set(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(ev, "EVAL_SET", tmp_path / "eval_set.jsonl")
    monkeypatch.setattr(ev, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(ev, "CATALOG", tmp_path / "catalog.json")
    (tmp_path / "catalog.json").write_text("{}")
    (tmp_path / "eval_set.jsonl").write_text('{"qid": "q1", "type": "single-doc", "question": "a"}\n'
                                             '{"qid": "q2", "type": "single-doc", "question": "b"}\n')
    monkeypatch.setattr(sys, "argv", ["eval.py", "--name", "sub", "--only-qids", "q9"])
    with pytest.raises(SystemExit):
        ev.main()                                                                   # unknown qid
