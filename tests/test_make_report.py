"""make_report.py on synthetic runs in a temp folder (no real data)."""
import csv
import json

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

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n\n{mr.START}\nSTALE-SECTION\n{mr.END}\n\nafter\n", encoding="utf-8")
    mr.write_readme(out, readme)
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("intro") and text.rstrip().endswith("after") and "STALE-SECTION" not in text
