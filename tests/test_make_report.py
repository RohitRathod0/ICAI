"""make_report.py on synthetic runs in a temp folder (no real data)."""
import csv
import json

import pytest

import make_report as mr


def _write_run(root, name, n, recall, correctness=None):
    d = root / name
    d.mkdir(parents=True)
    rows = []
    for i in range(n):
        gold = [f"g{j}" for j in range(1 + i % 3)]            # 1, 2, 3 gold docs in turn
        rows.append({"qid": f"q{i + 1:02d}", "type": "single-doc", "recall": recall(i), "all_gold_hit": recall(i) == 1,
                     "gold_docs": gold, "correctness": correctness, "act_mismatch": False})
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with (d / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["subset", "type", "n", "recall_at_k", "all_gold_hit", "correctness",
                                          "citation_precision", "seconds_per_q", "tokens_per_q", "truncation_retries",
                                          "plan_fallback_rate", "checks_per_q"])
        w.writeheader()
        for subset in ("all", "excl_act_mismatch"):
            for t in ("single-doc", "overall"):
                w.writerow({"subset": subset, "type": t, "n": n, "recall_at_k": sum(map(recall, range(n))) / n,
                            "all_gold_hit": 0.5, "correctness": correctness if correctness is not None else "",
                            "citation_precision": 0.9, "seconds_per_q": 12, "tokens_per_q": 900,
                            "truncation_retries": 1, "plan_fallback_rate": "", "checks_per_q": ""})


def test_report_tables_placeholders_and_readme_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "RUNS_DIR", tmp_path)
    _write_run(tmp_path, "base", 50, lambda i: 0.5, correctness=0.6)
    _write_run(tmp_path, "p5r", 50, lambda i: 1.0 if i == 17 else 0.5)          # q18 improves
    _write_run(tmp_path, "p5", 20, lambda i: 1.0)                              # still running
    runs = {"baseline": mr.Run("baseline", "base", None), "phase4": mr.Run("phase4", None, None),
            "phase5": mr.Run("phase5", "p5", "p5r")}
    assert runs["phase5"].r_name == "p5r" and not runs["phase5"].complete
    out = mr.build(runs)
    assert "`p5` pending (20/50); recall from `p5r`" in out
    assert "| Baseline (hybrid, single shot) | 0.50 |" in out
    assert "_pending_" in out                                                  # phase 4 and phase-5 answers
    assert "q18: " in out and "recall 1.00" in out
    assert "| Phase 5 (+ refs / sufficiency loop) | q18 | none |" in out        # improved / regressed
    assert "(n=17)" in out                                                     # 3+ gold bucket: 50 // 3 rows

    assert "Recall@12" in out and "same budget of 12 chunks" in out            # no saved k: the current one
    (tmp_path / "base" / "config.json").write_text('{"k": 12}', encoding="utf-8")
    (tmp_path / "p5r" / "config.json").write_text('{"k": 8}', encoding="utf-8")
    with pytest.raises(SystemExit, match="chunks per question differ"):
        mr.build(runs)
    (tmp_path / "base" / "config.json").write_text('{"k": 8}', encoding="utf-8")
    assert "Recall@8" in mr.build(runs)                                        # old runs, labelled as such

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n\n{mr.START}\nSTALE-SECTION\n{mr.END}\n\nafter\n", encoding="utf-8")
    mr.write_readme(out, readme)
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("intro") and text.rstrip().endswith("after") and "STALE-SECTION" not in text


def test_wide_table_recall_slots_and_routes(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "RUNS_DIR", tmp_path)

    def write(name, n, per_row):
        d = tmp_path / name
        d.mkdir()
        d.joinpath("results.jsonl").write_text(
            "".join(json.dumps({"qid": f"w{i + 1:02d}", **per_row(i)}) + "\n" for i in range(n)), encoding="utf-8")

    write("bw", 5, lambda i: {"recall": 0.5, "all_gold_hit": False, "gold_docs": ["a", "b"],
                              "gold_slots_hit": [True, False], "retrieved": ["c"] * 8, "n_retrieved": 8,
                              "correctness": 0.25, "citation_pairs": 2, "citation_supported": 1, "seconds": 10})
    write("w6", 5, lambda i: {"recall": 1.0, "all_gold_hit": True, "gold_docs": ["a", "b"],
                              "retrieved": ["c"] * 60, "correctness": 0.75, "citation_pairs": 0,
                              "citation_supported": 0, "seconds": 100,
                              "trace": {"route": "wide" if i else "compositional"}})   # no gold_slots_hit: from recall
    write("p5w", 2, lambda i: {"recall": 1.0, "all_gold_hit": True, "gold_docs": ["a"], "retrieved": [],
                               "seconds": 1})
    out = mr.wide({"baseline": "bw", "phase5": "p5w", "phase6": "w6"})
    assert "`bw` | 8 | 0.50 | 0.00 | 5/10 | 0.25 | 0.50 | 10 |" in out
    assert "`p5w` (2/5) | _pending_" in out
    assert "(routes: w01 compositional, w02 wide" in out and "| 60 | 1.00 | 1.00 | 10/10 | 0.75 | n/a | 100 |" in out
    assert "| w01 | 1/2 slots, correct 0.25 | _pending_ | 2/2 slots, correct 0.75 |" in out


def test_final_set_paired_correctness_router_and_note(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "RUNS_DIR", tmp_path)

    def write(name, scores):
        d = tmp_path / name
        d.mkdir()
        rows = [{"qid": f"f{i + 1:02d}", "type": "final-composed" if i > 7 else "final-single", "recall": 1.0,
                 "all_gold_hit": True, "correctness": c, "citation_pairs": 4, "citation_supported": 3, "cost_usd": 0.004}
                for i, c in enumerate(scores)]
        (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    write("bf", [0.5] * 11)
    write("pf", [1.0, 0.0, None] + [0.5] * 8)
    out = mr.small_set({"baseline": "bf", "phase5": "pf"}, 11, ("final-single", "final-composed"))
    assert "| Baseline (hybrid, single shot) | final-composed | 3 | 1.00 | 1.00 | 0.50 | 0.75 |" in out
    assert "on 10 questions: better on 1 (f01), worse on 1 (f02), equal on 8." in out      # a missing score is left out
    assert "`pf` (11/12) | _pending_" in mr.small_set({"phase5": "pf"}, 12, ())
    assert mr.usd_per_q(mr.load_rows("bf")) == "0.0040"
    (tmp_path / "rp").mkdir()
    (tmp_path / "rp" / "confusion.md").write_text("ROUTER TABLE\n", encoding="utf-8")
    runs = {s: mr.Run(s, None, None) for s in mr.SYSTEMS}
    text = mr.build(runs, router_run="rp", final_runs={"baseline": "bf", "phase5": "pf"})
    assert "ROUTER TABLE" in text and "97 of the 105 sums" in text and "### Wide questions, held out (3)" in text


def test_map_loss_cut_answers_and_takeaways(tmp_path, monkeypatch):
    runs_dir = tmp_path / "runs"
    monkeypatch.setattr(mr, "RUNS_DIR", runs_dir)
    (runs_dir / "p6").mkdir(parents=True)
    row = {"qid": "w01", "gold_docs": ["a", ["b", "c"], "d"],
           "correctness_slots": [{"score": 0}, {"score": 1}, {"score": 0.5}],
           "trace": {"maps": [{"doc_id": "a", "relevant": False}, {"doc_id": "b", "relevant": False},
                              {"doc_id": "c", "relevant": True}, {"doc_id": "d", "relevant": True}]}}
    (runs_dir / "p6" / "results.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    text = mr.map_fix(["p6", None], [None])
    assert "for 1 of 3 slots. Those slots scored 0.00" in text and "other 2 scored 0.75" in text and "After it" not in text
    assert "After it, 1 of 3 slots" in mr.map_fix(["p6"], ["p6"]) and mr.map_fix([None], [None]) == ""

    assert mr.cut_answers("base", {"truncation_retries": "2"}) == 2             # no log: the saved count
    (tmp_path / "base.log").write_text("[llm] haiku answer cut at 2500: retrying once at 4000\n" * 3, encoding="utf-8")
    assert mr.cut_answers("base", {"truncation_retries": "0"}) == 3

    _write_run(runs_dir, "base", 50, lambda i: 1.0, correctness=0.5)
    _write_run(runs_dir, "p5", 50, lambda i: 1.0, correctness=1.0)
    _write_run(runs_dir, "bf", 11, lambda i: 1.0, correctness=1.0)
    _write_run(runs_dir, "pf", 11, lambda i: 1.0, correctness=0.5)
    runs = {"baseline": mr.Run("baseline", "base", None), "phase5": mr.Run("phase5", "p5", None)}
    out = mr.takeaways(runs, {"baseline": "bf", "phase5": "pf"})
    assert "+0.50 on the 50" in out and "-0.50 on the 11" in out and "better on 50, worse on 11" in out
    assert mr.takeaways(runs, {}) == mr.PENDING


def test_routed_table_takes_each_row_from_the_routes_system(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(mr, "N_QUESTIONS", 2)
    monkeypatch.setattr(mr, "FINAL_N", 1)
    monkeypatch.setattr(mr, "WIDE_N", 1)
    monkeypatch.setattr(mr, "WIDE_HELDOUT_N", 1)

    def write(name, scores):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.jsonl").write_text("".join(json.dumps(
            {"qid": q, "type": "x", "correctness": c, "recall": c, "all_gold_hit": c == 1, "seconds": 1,
             "cost_usd": 0.001}) + "\n" for q, c in scores.items()), encoding="utf-8")

    write("b", {"q01": 1.0, "q02": 0.0})
    write("p", {"q01": 0.0, "q02": 1.0})
    for name, c in (("bf", 0.5), ("pf", 1.0)):
        write(name, {"f01": c})
    for name, c in (("bw", 0.0), ("pw", 0.0), ("fw", 1.0)):
        write(name, {"w01": c})
        write(name + "h", {"h01": c})
    routes = {"q01": "narrow", "q02": "chain", "f01": "compositional", "w01": "wide", "h01": "wide"}
    (tmp_path / "rt").mkdir()
    (tmp_path / "rt" / "results.jsonl").write_text(
        "".join(json.dumps({"qid": q, "route": x}) + "\n" for q, x in routes.items()), encoding="utf-8")
    runs = {"baseline": mr.Run("baseline", "b", None), "phase5": mr.Run("phase5", "p", None)}
    args = (runs, {"baseline": "bf", "phase5": "pf"}, {"baseline": "bw", "phase5": "pw", "phase6fix": "fw"},
            {"baseline": "bwh", "phase5": "pwh", "phase6fix": "fwh"})
    out = mr.routed_table(*args, "rt")
    assert "| Inter (2) | Routed | 1.000 |" in out and "| Inter (2) | Phase 5 | 0.500 |" in out
    assert "| **All (5)** | Routed | 1.000 |" in out and "| **All (5)** | Baseline | 0.300 |" in out
    assert mr.routed_table(*args, None) == mr.PENDING                          # no router labels
