"""Phase 6 regression check without re-running the questions phase 6 answers exactly as phase 5.

With the split router, a question routed narrow / compositional / chain runs the unchanged
Phase 5 path (same plan(), loop and answer step), so its phase5 row stands for phase 6. Only the
questions the router sends to "wide" take a different path; those come from a phase6 run limited
to them (eval.py --system phase6 --only-qids ...).

For each set, writes a combined run folder (phase5 rows + phase6 rows for wide-routed questions)
and compares it with phase5 under the no-net-regression rule:
  recall:       as many or more questions improved as regressed
  correctness:  as many or more questions improved as regressed
  single-doc:   at most MAX_SINGLE_DOC_REGRESSIONS single-doc questions lose a gold doc
Then the app default: phase6 only if the router pass met its target AND every set passes.

Usage:
    python phase6_regression.py --router router-pass \
        --set phase5-nv phase6-nv-misrouted phase6-nv-combined \
        --set phase5-nv-final phase6-nv-final-misrouted phase6-nv-final-combined
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import eval as ev

SINGLE_TYPES = ("single-doc", "final-single")
MAX_SINGLE_DOC_REGRESSIONS = ev.MAX_SINGLE_DOC_REGRESSIONS


def _rows(run: str) -> list[dict]:
    path = ev.RUNS_DIR / run / "results.jsonl"
    return [json.loads(l) for l in path.open(encoding="utf-8")] if path.exists() else []


def wide_routed(router_rows: list[dict], qids: list[str]) -> list[str]:
    routes = {r["qid"]: r["route"] for r in router_rows}
    missing = [q for q in qids if q not in routes]
    if missing:
        raise SystemExit(f"router pass has no route for {missing}")
    return [q for q in qids if routes[q] == "wide"]


def combine(p5_rows: list[dict], p6_rows: list[dict], router_rows: list[dict], p5_run: str) -> list[dict]:
    """phase5 row for every non-wide-routed question, phase6 row for every wide-routed one."""
    routes = {r["qid"]: r["route"] for r in router_rows}
    wide_q = set(wide_routed(router_rows, [r["qid"] for r in p5_rows]))
    p6 = {r["qid"]: r for r in p6_rows}
    absent = sorted(wide_q - set(p6))
    if absent:
        raise SystemExit(f"phase6 rows missing for wide-routed questions {absent}")
    out = []
    for r in p5_rows:
        if r["qid"] in wide_q:
            out.append({**p6[r["qid"]], "combined_source": "phase6"})
        else:
            out.append({**r, "combined_source": p5_run,
                        "trace": {**(r.get("trace") or {}), "route": routes[r["qid"]]}})
    return out


def check(p5_rows: list[dict], combined: list[dict]) -> dict:
    a = {r["qid"]: r for r in p5_rows}
    up_r = sorted(r["qid"] for r in combined if r["recall"] > a[r["qid"]]["recall"])
    down_r = sorted(r["qid"] for r in combined if r["recall"] < a[r["qid"]]["recall"])
    judged = [r for r in combined if r.get("correctness") is not None
              and a[r["qid"]].get("correctness") is not None]
    up_c = sorted(r["qid"] for r in judged if r["correctness"] > a[r["qid"]]["correctness"])
    down_c = sorted(r["qid"] for r in judged if r["correctness"] < a[r["qid"]]["correctness"])
    lost = sorted(q for q in down_r if a[q]["type"] in SINGLE_TYPES)
    ok = len(up_r) >= len(down_r) and len(up_c) >= len(down_c) and len(lost) <= MAX_SINGLE_DOC_REGRESSIONS
    return {"n": len(combined), "from_phase6": sorted(r["qid"] for r in combined if r["combined_source"] == "phase6"),
            "recall_improved": up_r, "recall_regressed": down_r,
            "correctness_improved": up_c, "correctness_regressed": down_c,
            "single_doc_lost_gold": lost, "passed": ok}


def write_combined(name: str, rows: list[dict], p5_run: str, p6_run: str) -> None:
    d = ev.RUNS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ev.RUNS_DIR / p5_run / "config.json").read_text(encoding="utf-8"))
    cfg.update({"system": "phase6-combined", "combined_from": {"phase5": p5_run, "phase6_wide_routed": p6_run}})
    (d / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (d / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                     encoding="utf-8")
    ev.write_metrics(d, rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", default="router-pass", help="router_pass.py run folder")
    ap.add_argument("--set", nargs=3, action="append", required=True,
                    metavar=("PHASE5_RUN", "PHASE6_WIDE_ROUTED_RUN", "COMBINED_RUN"))
    args = ap.parse_args()
    router_rows = _rows(args.router)
    router_ok = json.loads((ev.RUNS_DIR / args.router / "verdict.json").read_text(encoding="utf-8"))
    report, results = [], {}
    for p5_run, p6_run, name in args.set:
        p5_rows = _rows(p5_run)
        combined = combine(p5_rows, _rows(p6_run), router_rows, p5_run)
        write_combined(name, combined, p5_run, p6_run)
        res = check(p5_rows, combined)
        results[name] = res
        report.append(f"- `{name}` vs `{p5_run}` ({res['n']} questions; phase6 path for "
                      f"{', '.join(res['from_phase6']) or 'none'}): recall improved {res['recall_improved']}, "
                      f"regressed {res['recall_regressed']}; correctness improved {res['correctness_improved']}, "
                      f"regressed {res['correctness_regressed']}; single-doc lost gold {res['single_doc_lost_gold']} "
                      f"-> {'PASS' if res['passed'] else 'FAIL'}")
    sets_ok = all(r["passed"] for r in results.values())
    default = "phase6" if router_ok.get("passed") and router_ok.get("complete") and sets_ok else "phase5"
    report.append(f"\nRouter target {'met' if router_ok.get('passed') else 'NOT met'}; regression "
                  f"{'PASS' if sets_ok else 'FAIL'} -> app default SYSTEM={default}"
                  + ("" if default == "phase6" else " (wide mode offered as a UI option)"))
    text = "\n".join(report)
    out = ev.RUNS_DIR / args.router / "phase6_regression.md"
    out.write_text(text + "\n", encoding="utf-8")
    (ev.RUNS_DIR / args.router / "phase6_regression.json").write_text(
        json.dumps({"sets": results, "router_passed": router_ok.get("passed"), "app_default": default}, indent=2),
        encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
