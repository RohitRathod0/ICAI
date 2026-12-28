"""Router-only pass: classify every eval question with the Phase 6 router (no retrieval, no GPU).

One router call per question (agent.route: route + concepts only), checkpointed per question, so a stopped pass
resumes where it left off. Writes a confusion table, route chosen vs question type, and the
verdict for the target: every wide question routed "wide", at most MAX_FALSE_WIDE of the others.

Usage:
    python router_pass.py                         # Inter + Final + wide sets -> data/eval/runs/router-pass
    python router_pass.py --sets eval_set_wide.jsonl --name router-wide
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import agent
import config
import eval as ev

DEFAULT_SETS = ("eval_set.jsonl", "eval_set_final.jsonl", "eval_set_wide.jsonl")
MAX_FALSE_WIDE = 2


def run_settings() -> dict:
    return {"router_prompt": hashlib.sha1(agent.ROUTE.encode()).hexdigest()[:10],
            "planner": config.PLANNER_MODEL, "max_concepts": config.WIDE_MAX_CONCEPTS,
            "reasoning_effort": config.ROUTER_REASONING_EFFORT, "max_tokens": config.ROUTER_MAX_TOKENS}


def classify(items: list[tuple[str, dict]], out_path: Path, log=print) -> list[dict]:
    """Route each (set name, item) not yet in out_path; append one row per question."""
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8")] if out_path.exists() else []
    done = {r["qid"] for r in rows}
    todo = [(s, i) for s, i in items if i["qid"] not in done]
    with out_path.open("a", encoding="utf-8") as f:
        for n, (set_name, item) in enumerate(todo, len(done) + 1):
            t0 = time.time()
            try:
                resp = agent.route(item["question"])
            except Exception as exc:          # rate limit etc.: stop, resume later
                log(f"[stopped] {item['qid']}: {type(exc).__name__}: {str(exc)[:200]}")
                break
            row = {"qid": item["qid"], "set": set_name, "type": item["type"], "route": resp["route"],
                   "route_raw": resp.get("route_raw"), "concepts": [c["query"] for c in resp["concepts"]],
                   "retried_cut": resp["retried_cut"],
                   "tokens": resp["prompt_tokens"] + resp["completion_tokens"],
                   "completion_tokens": resp["completion_tokens"], "seconds": round(time.time() - t0, 1)}
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            log(f"[{n}/{len(items)}] {item['qid']} {item['type']:14s} -> {row['route']}"
                + (f" (raw {row['route_raw']!r})" if row["route_raw"] != row["route"] else "")
                + f" ({row['seconds']}s)")
    return rows


def confusion(rows: list[dict]) -> str:
    """Markdown table: one row per question type, one column per route, plus totals."""
    types = [t for t in ev.TYPES if any(r["type"] == t for r in rows)]
    types += sorted({r["type"] for r in rows} - set(types))
    counts = Counter((r["type"], r["route"]) for r in rows)
    header = ["Question type", *agent.ROUTES, "n"]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for t in types:
        n = sum(counts[(t, x)] for x in agent.ROUTES)
        lines.append("| " + " | ".join([t, *[str(counts[(t, x)]) for x in agent.ROUTES], str(n)]) + " |")
    lines.append("| " + " | ".join(["all", *[str(sum(r["route"] == x for r in rows)) for x in agent.ROUTES],
                                    str(len(rows))]) + " |")
    return "\n".join(lines)


def timing(rows: list[dict]) -> dict:
    secs = sorted(r["seconds"] for r in rows)
    if not secs:
        return {}
    return {"mean": round(sum(secs) / len(secs), 1), "median": secs[len(secs) // 2], "max": secs[-1],
            "completion_tokens_mean": round(sum(r.get("completion_tokens") or 0 for r in rows) / len(rows)),
            "retried_cut": sum(bool(r.get("retried_cut")) for r in rows)}


def verdict(rows: list[dict]) -> dict:
    wide = [r for r in rows if r["type"] == "wide"]
    other = [r for r in rows if r["type"] != "wide"]
    false_wide = sorted(r["qid"] for r in other if r["route"] == "wide")
    missed = sorted(r["qid"] for r in wide if r["route"] != "wide")
    return {"wide_to_wide": f"{len(wide) - len(missed)}/{len(wide)}", "missed_wide": missed,
            "non_wide_to_wide": f"{len(false_wide)}/{len(other)}", "false_wide": false_wide,
            "passed": bool(wide) and not missed and len(false_wide) <= MAX_FALSE_WIDE}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="*", default=list(DEFAULT_SETS), help="eval-set files in data/eval")
    ap.add_argument("--name", default="router-pass")
    args = ap.parse_args()

    items = [(s, i) for s in args.sets for i in ev.load_items(ev.eval_set_path(override=s))]
    qids = [i["qid"] for _, i in items]
    if len(set(qids)) != len(qids):
        raise SystemExit("question ids repeat across the sets")
    run_dir = ev.RUNS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path, out_path = run_dir / "config.json", run_dir / "results.jsonl"
    cfg = {**run_settings(), "sets": list(args.sets)}
    if cfg_path.exists():
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        changed = {k: (saved.get(k), v) for k, v in cfg.items() if saved.get(k) != v}
        if changed:
            raise SystemExit(f"Refusing to resume {run_dir}: settings changed {changed}. Use a new --name.")
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    rows = classify(items, out_path)
    table, v, t = confusion(rows), verdict(rows), timing(rows)
    report = (f"Router pass `{args.name}`: {len(rows)}/{len(items)} questions, planner `{cfg['planner']}`.\n\n"
              f"{table}\n\nWide -> wide: {v['wide_to_wide']} (missed: {', '.join(v['missed_wide']) or 'none'}). "
              f"Non-wide -> wide: {v['non_wide_to_wide']} (target <= {MAX_FALSE_WIDE}; "
              f"{', '.join(v['false_wide']) or 'none'}). Target {'MET' if v['passed'] else 'NOT met'}.\n\n"
              f"Seconds per route call: mean {t.get('mean')}, median {t.get('median')}, max {t.get('max')}; "
              f"completion tokens mean {t.get('completion_tokens_mean')}; cut replies retried {t.get('retried_cut')}.")
    (run_dir / "confusion.md").write_text(report + "\n", encoding="utf-8")
    (run_dir / "verdict.json").write_text(json.dumps({**v, "seconds_per_route_call": t,
                                                      "complete": len(rows) == len(items)}, indent=2),
                                          encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
