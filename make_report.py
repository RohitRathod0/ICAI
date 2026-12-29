"""Write the README's Evaluation section from the eval runs.

Reads, for each system, data/eval/runs/<run>/metrics.csv (per type, all and excl_act_mismatch)
and results.jsonl (gold-count buckets, key questions, improved/regressed when no
compare_vs_<base>.csv exists). A run with fewer than 50 rows is shown as a placeholder.
Nothing under data/ is written. The section between the EVAL markers in README.md is replaced.

Usage:
    python make_report.py                 # rewrite README.md's Evaluation section
    python make_report.py --print         # print the section instead
    python make_report.py --runs baseline=baseline-nv phase4=phase4-nv phase5=phase5-nv \
        --retrieval-runs phase5=phase5-nv-retrieval

Systems are compared at the same number of chunks per question (config.FINAL_K, or the k of the
given runs): runs with different k are refused.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import config

RUNS_DIR = config.DATA_DIR / "eval" / "runs"
README = config.PROJECT_DIR / "README.md"
START, END = "<!-- EVAL:START -->", "<!-- EVAL:END -->"
N_QUESTIONS = 50
TYPES = ("single-doc", "cross-doc", "multi-hop", "numerical", "composed", "overall")
SYSTEMS = ("baseline", "phase4", "phase5")
LABELS = {"baseline": "Baseline (hybrid, single shot)", "phase4": "Phase 4 (decomposition)",
          "phase5": "Phase 5 (+ refs / sufficiency loop)"}
KEY_QUESTIONS = {"q18": "overloaded truck, two laws: needs the double-jeopardy term",
                 "q14": "long numerical answer (truncation case)",
                 "q26": "multi-hop chain"}
DEFAULT_RUNS = {"baseline": "baseline-haiku-k12", "phase4": "phase4-haiku-k12", "phase5": "phase5-haiku-k12"}
# wide questions (one concept across many chapters): run per system, scored per gold slot
WIDE_N = 5
WIDE_SYSTEMS = ("baseline", "phase5", "phase6", "phase6fix")
WIDE_LABELS = {**LABELS, "phase6": "Phase 6 (wide map-reduce), before the map fix",
               "phase6fix": "Phase 6, after the map fix (dev)"}
DEFAULT_WIDE_RUNS = {"baseline": "baseline-haiku-k12-wide", "phase5": "phase5-haiku-k12-wide",
                     "phase6": "phase6-haiku-k12-wide", "phase6fix": "phase6-haiku-k12-wide-mapfix"}
WIDE_HELDOUT_N = 3               # written after the router prompt was fixed, not used for tuning
DEFAULT_HELDOUT_RUNS = {s: r.replace("-wide", "-wide-heldout") for s, r in DEFAULT_WIDE_RUNS.items()}
FINAL_N = 11                     # CA Final set, baseline and Phase 5 only
DEFAULT_FINAL_RUNS = {"baseline": "baseline-haiku-k12-final", "phase5": "phase5-haiku-k12-final"}
DEFAULT_ROUTER_RUN = "router-pass-haiku"
# the routed system: which system answers a question, by the router's label
ROUTED = {"narrow": "baseline", "compositional": "phase5", "chain": "phase5", "wide": "phase6fix"}
TRIED = """Tried and left out: a calculator, worked-example templates and a per-sub-question checklist in the answer step
(`ANSWER_PROMPT=v4`). On a 7-question pilot correctness did not improve (baseline 0.50 to 0.43, Phase 5 0.43 to 0.29).
97 of the 105 sums written out in the earlier answers were already right: the errors are method errors (a wrong figure or
step chosen), which a calculator does not fix. The model also writes the steps without seeing their results, so it cannot
notice a balance sheet that does not balance. The three parts were tested together, so their separate effects are unknown.
The code stays in `calc.py` and `templates.py`, off by default. The runs above use `ANSWER_PROMPT=v3`."""
# recall is LLM-answer-independent: a retrieval-only run can stand in until the full run is done
DEFAULT_RETRIEVAL_RUNS = {"baseline": "baseline-retrieval-k12", "phase4": "phase4-haiku-k12",
                          "phase5": "phase5-haiku-k12-retrieval"}
OLD_K = 8                       # runs saved before config.FINAL_K was raised to 12


# ---------------------------------------------------------------- loading
def load_rows(run: str | None) -> list[dict]:
    path = RUNS_DIR / run / "results.jsonl" if run else None
    if not path or not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_k(run: str | None) -> int | None:
    """Chunks per question of a run; None when the run does not exist or has no config."""
    path = RUNS_DIR / run / "config.json" if run else None
    if not path or not path.exists():
        return None
    return int(json.loads(path.read_text(encoding="utf-8")).get("k") or OLD_K)


def same_k(names: list[str | None]) -> int:
    """The one k all these runs share (config.FINAL_K when none exists yet); refuses a mix."""
    ks = {n: k for n in names if (k := run_k(n)) is not None}
    if len(set(ks.values())) > 1:
        raise SystemExit("Refusing to report: chunks per question differ ("
                         + ", ".join(f"{n}: {k}" for n, k in ks.items()) + ")")
    return next(iter(ks.values()), config.FINAL_K)


def load_metrics(run: str | None) -> dict[tuple[str, str], dict]:
    path = RUNS_DIR / run / "metrics.csv" if run else None
    if not path or not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {(r["subset"], r["type"]): r for r in csv.DictReader(f)}


def load_compare(run: str | None, base: str | None) -> dict[tuple[str, str], dict]:
    path = RUNS_DIR / run / f"compare_vs_{base}.csv" if run and base else None
    if not path or not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {(r["subset"], r["type"]): r for r in csv.DictReader(f)}


class Run:
    """One system's numbers: answer metrics from the full run, recall from the full run or,
    until it finishes, from the retrieval-only run."""

    def __init__(self, system: str, run: str | None, retrieval_run: str | None):
        self.system, self.run, self.retrieval_run = system, run, retrieval_run
        self.rows = load_rows(run)
        self.complete = len(self.rows) >= N_QUESTIONS
        self.metrics = load_metrics(run) if self.complete else {}
        if self.complete:
            self.r_name, self.r_rows, self.r_metrics = run, self.rows, self.metrics
        else:
            rr = load_rows(retrieval_run)
            ok = len(rr) >= N_QUESTIONS
            self.r_name = retrieval_run if ok else None
            self.r_rows = rr if ok else []
            self.r_metrics = load_metrics(retrieval_run) if ok else {}
        self.answered = self.complete and any(r.get("correctness") is not None for r in self.rows)

    def status(self) -> str:
        if self.complete:
            return f"`{self.run}` (50/50)"
        done = len(self.rows)
        rr = f"; recall from `{self.r_name}`" if self.r_name else ""
        return f"`{self.run}` pending ({done}/50){rr}" if self.run else f"no run{rr}"


# ---------------------------------------------------------------- formatting
PENDING = "_pending_"


def num(x, digits=2) -> str:
    if x in (None, "", "None"):
        return "n/a"
    try:
        return f"{float(x):.{digits}f}"
    except ValueError:
        return str(x)


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def gold_bucket(row: dict) -> str:
    n = len(row.get("gold_docs") or [])
    return "3+" if n >= 3 else str(n)


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- sections
def per_type(runs: dict[str, Run], subset: str, k: int) -> str:
    header = ["System", *[t for t in TYPES]]
    blocks = []
    for metric, label, source in (("recall_at_k", f"Recall@{k} (chapter level)", "r"),
                                  ("all_gold_hit", "All gold docs found", "r"),
                                  ("correctness", "Answer correctness (judge, 0-1)", "a"),
                                  ("citation_precision", "Citation precision", "a")):
        rows = []
        for s in SYSTEMS:
            run = runs[s]
            m = run.r_metrics if source == "r" else (run.metrics if run.answered else {})
            if not m:
                why = "retrieval only" if source == "a" and run.r_metrics and s == "phase4" else "pending"
                rows.append([LABELS[s], *([f"_{why}_"] * len(TYPES))])
                continue
            rows.append([LABELS[s], *[num((m.get((subset, t)) or {}).get(metric)) for t in TYPES]])
        blocks.append(f"**{label}**\n\n" + table(header, rows))
    n_row = next((r for r in (runs[s].r_metrics for s in SYSTEMS) if r), {})
    ns = ", ".join(f"{t} {(n_row.get((subset, t)) or {}).get('n', '?')}" for t in TYPES) if n_row else ""
    return (f"Questions per type: {ns}.\n\n" if ns else "") + "\n\n".join(blocks)


def buckets(runs: dict[str, Run], k: int) -> str:
    header = ["System", "1 gold doc", "2 gold docs", "3+ gold docs"]
    rows = []
    for s in SYSTEMS:
        rr = runs[s].r_rows
        if not rr:
            rows.append([LABELS[s], PENDING, PENDING, PENDING])
            continue
        cells = []
        for b in ("1", "2", "3+"):
            sel = [r for r in rr if gold_bucket(r) == b]
            cells.append(f"{num(mean([r['recall'] for r in sel]))} / {num(mean([float(r['all_gold_hit']) for r in sel]))} (n={len(sel)})"
                         if sel else "n/a")
        rows.append([LABELS[s], *cells])
    return f"Recall@{k} / all-gold-found, by how many documents the gold answer needs:\n\n" + table(header, rows)


def key_questions(runs: dict[str, Run]) -> str:
    header = ["Question", *[LABELS[s] for s in SYSTEMS]]
    rows = []
    for q, why in KEY_QUESTIONS.items():
        cells = []
        for s in SYSTEMS:
            r = next((x for x in runs[s].r_rows if x["qid"] == q), None)
            if r is None:
                cells.append(PENDING)
                continue
            full = next((x for x in runs[s].rows if x["qid"] == q), None) if runs[s].answered else None
            c = f", correct {num(full.get('correctness'), 1)}" if full and full.get("correctness") is not None else ""
            cells.append(f"recall {num(r['recall'])}{c}")
        rows.append([f"{q}: {why}", *cells])
    return table(header, rows)


def improved_regressed(runs: dict[str, Run]) -> str:
    base = runs["baseline"]
    header = ["vs baseline", "Improved (recall up)", "Regressed (recall down)"]
    rows = []
    for s in ("phase4", "phase5"):
        run = runs[s]
        csv_rows = load_compare(run.r_name, base.r_name)
        if csv_rows and ("all", "overall") in csv_rows:
            imp = ", ".join(json.loads(csv_rows[("all", "overall")]["improved"].replace("'", '"')))
            reg = ", ".join(json.loads(csv_rows[("all", "overall")]["regressed"].replace("'", '"')))
        elif run.r_rows and base.r_rows:
            a = {r["qid"]: r for r in base.r_rows}
            common = [r for r in run.r_rows if r["qid"] in a]
            imp = ", ".join(sorted(r["qid"] for r in common if r["recall"] > a[r["qid"]]["recall"]))
            reg = ", ".join(sorted(r["qid"] for r in common if r["recall"] < a[r["qid"]]["recall"]))
        else:
            rows.append([LABELS[s], PENDING, PENDING])
            continue
        rows.append([LABELS[s], imp or "none", reg or "none"])
    return table(header, rows)


def paired(a_rows: list[dict], b_rows: list[dict]) -> str:
    """Phase 5 against the baseline on correctness, question by question."""
    a = {r["qid"]: r["correctness"] for r in a_rows if r.get("correctness") is not None}
    both = [(r["qid"], r["correctness"] - a[r["qid"]]) for r in b_rows
            if r["qid"] in a and r.get("correctness") is not None]
    up, down = sorted(q for q, d in both if d > 0), sorted(q for q, d in both if d < 0)
    if not both:
        return PENDING
    return (f"Phase 5 vs baseline on {len(both)} questions: better on {len(up)} ({', '.join(up) or 'none'}), "
            f"worse on {len(down)} ({', '.join(down) or 'none'}), equal on {len(both) - len(up) - len(down)}.")


def small_set(set_runs: dict[str, str], n: int, types: tuple[str, ...]) -> str:
    """Baseline vs Phase 5 on a small set, from the rows: recall / all gold / correctness / citations."""
    header = ["System", "Type", "n", "Recall", "All gold found", "Correctness", "Citation precision"]
    out, loaded = [], {}
    for s, run in set_runs.items():
        rr = load_rows(run)
        if len(rr) < n:
            out.append([f"{LABELS[s]} `{run}` ({len(rr)}/{n})", *([PENDING] * (len(header) - 1))])
            continue
        loaded[s] = rr
        for t in (*types, "overall"):
            sel = [r for r in rr if t in ("overall", r["type"])]
            pairs = sum(r.get("citation_pairs") or 0 for r in sel)
            out.append([LABELS[s], t, str(len(sel)), num(mean([r["recall"] for r in sel])),
                        num(mean([float(r["all_gold_hit"]) for r in sel])),
                        num(mean([r["correctness"] for r in sel if r.get("correctness") is not None])),
                        num(sum(r.get("citation_supported") or 0 for r in sel) / pairs) if pairs else "n/a"])
    text = table(header, out)
    if len(loaded) == 2:
        text += "\n\nCorrectness. " + paired(loaded["baseline"], loaded["phase5"])
    return text


def router(run: str | None) -> str:
    """Confusion table and verdict of a router pass (router_pass.py wrote them)."""
    path = RUNS_DIR / run / "confusion.md" if run else None
    return path.read_text(encoding="utf-8").strip() if path and path.exists() else PENDING


def usd_per_q(rows: list[dict]) -> str:
    vals = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    return f"{mean(vals):.4f}" if vals else "n/a"


def cut_answers(name: str, overall: dict) -> int:
    """Answers cut at the output limit and asked again. Rows saved before the Haiku retry was recorded
    in them say 0, so the run's log (data/eval/<run>.log) is counted too."""
    log = RUNS_DIR.parent / f"{name}.log"
    logged = log.read_text(encoding="utf-8", errors="replace").count("haiku answer cut at") if log.exists() else 0
    return max(logged, int(float(overall.get("truncation_retries") or 0)))


def slots_kept_lost(set_runs: list[str | None]) -> tuple[list[float], list[float]]:
    """Scores of the wide gold slots whose chapters the map step used / marked NOT RELEVANT (all of them)."""
    kept, lost = [], []
    for run in set_runs:
        for r in load_rows(run):
            maps = {m["doc_id"]: m["relevant"] for m in (r.get("trace") or {}).get("maps") or []}
            for gold, slot in zip(r.get("gold_docs") or [], r.get("correctness_slots") or []):
                docs = gold if isinstance(gold, list) else [gold]
                if maps and slot.get("score") is not None:
                    (kept if any(maps.get(d) for d in docs) else lost).append(slot["score"])
    return kept, lost


def map_fix(before: list[str | None], after: list[str | None]) -> str:
    """What the map fix changed, over both wide sets."""
    kept, lost = slots_kept_lost(before)
    if not kept or not lost:
        return ""
    text = (f"**The map fix.** Before it, every map call saw one chapter and the whole multi-framework question, and marked the "
            f"right chapter \"NOT RELEVANT\" for {len(lost)} of {len(kept) + len(lost)} slots. Those slots scored "
            f"{num(mean(lost))} on average, the other {len(kept)} scored {num(mean(kept))}. Now each call asks only what the "
            "chapter says about its own concept.")
    k2, l2 = slots_kept_lost(after)
    if k2 or l2:
        text += (f" After it, {len(l2)} of {len(k2) + len(l2)} slots are lost that way, and the average over all slots went from "
                 f"{num(mean(kept + lost))} to {num(mean(k2 + l2))}.")
    return text


def routed_rows(by_system: dict[str, list[dict]], labels: dict[str, str]) -> list[dict]:
    """The saved row of the system each question's route maps to; [] when any row is missing."""
    idx = {s: {r["qid"]: r for r in rows} for s, rows in by_system.items()}
    out = [idx.get(ROUTED.get(labels.get(q), ""), {}).get(q) for q in idx.get("baseline", {})]
    return out if out and all(out) else []


def routed_table(runs: dict[str, Run], final_runs: dict[str, str], wide_runs: dict[str, str],
                 heldout_runs: dict[str, str], router_run: str | None) -> str:
    """Baseline vs Phase 5 vs routed on every question set and over all of them. No new calls: saved rows only."""
    labels = {r["qid"]: r["route"] for r in load_rows(router_run)}
    sets = [("Inter", {s: runs[s].rows for s in ("baseline", "phase5")}, N_QUESTIONS),
            ("Final", {s: load_rows(final_runs.get(s)) for s in ("baseline", "phase5")}, FINAL_N),
            ("Wide", {s: load_rows(wide_runs.get(s)) + load_rows(heldout_runs.get(s))
                      for s in ("baseline", "phase5", "phase6fix")}, WIDE_N + WIDE_HELDOUT_N)]
    total = {"baseline": [], "phase5": [], "routed": []}
    header = ["Questions", "System", "Correctness", "Recall", "All gold found", "Citation precision", "Seconds per q",
              "USD per q (with judging)"]
    names = {"baseline": "Baseline", "phase5": "Phase 5", "routed": "Routed"}

    def line(label: str, s: str, rr: list[dict]) -> list[str]:
        pairs = sum(r.get("citation_pairs") or 0 for r in rr)
        return [label, names[s], num(mean([r["correctness"] for r in rr if r.get("correctness") is not None]), 3),
                num(mean([r["recall"] for r in rr])), num(mean([float(r["all_gold_hit"]) for r in rr])),
                num(sum(r.get("citation_supported") or 0 for r in rr) / pairs) if pairs else "n/a",
                num(mean([r["seconds"] for r in rr if r.get("seconds") is not None]), 0), usd_per_q(rr)]

    out = []
    for name, by, n in sets:
        by = {**by, "routed": routed_rows(by, labels)}
        for s in total:
            if len(by[s]) < n:
                return PENDING
            out.append(line(f"{name} ({n})", s, by[s]))
            total[s] += by[s]
    n = len(total["baseline"])
    score = {s: mean([r["correctness"] for r in total[s] if r.get("correctness") is not None]) for s in total}
    verdict = (f"Over all {n} questions the routed system scores {score['routed'] - score['phase5']:+.3f} against Phase 5 and "
               f"{score['routed'] - score['baseline']:+.3f} against the baseline. The narrow route changes no score, it only saves "
               "time and cost; the whole difference to Phase 5 comes from the wide questions.")
    same = all(r["correctness"] == p["correctness"] for r, p in zip(total["routed"], total["phase5"])
               if labels.get(r["qid"]) == "narrow")
    return (verdict + "\n\n" if same else "") + table(header, out + [line(f"**All ({n})**", s, total[s]) for s in total])


def takeaways(runs: dict[str, Run], final_runs: dict[str, str]) -> str:
    """Correctness of Phase 5 vs the baseline over Inter and Final together, with the limits of the numbers."""
    def diffs(a_rows, b_rows):
        a = {r["qid"]: r["correctness"] for r in a_rows if r.get("correctness") is not None}
        return [r["correctness"] - a[r["qid"]] for r in b_rows if r["qid"] in a and r.get("correctness") is not None]

    inter = diffs(runs["baseline"].rows, runs["phase5"].rows)
    final = diffs(load_rows(final_runs.get("baseline")), load_rows(final_runs.get("phase5")))
    if len(inter) < N_QUESTIONS or len(final) < FINAL_N:
        return PENDING
    both = inter + final
    return "\n".join([
        f"- **Correctness, Phase 5 minus baseline:** {mean(inter):+.2f} on the {len(inter)} Inter questions, {mean(final):+.2f} on the "
        f"{len(final)} Final questions, {mean(both):+.2f} on all {len(both)} (better on {sum(d > 0 for d in both)}, worse on "
        f"{sum(d < 0 for d in both)}). That is too small a gap, on too few questions, to call a real difference.",
        "- Each system ran once. The answers vary from run to run, and one question can move an Inter type average by up to 0.17.",
        "- One small model (Claude Haiku 5.5) writes, plans and judges, so it grades its own answers. On 24 earlier answers its "
        "judge gave the same score as a gpt-oss judge on 19, and was within half a point on all 24.",
    ])


def costs(runs: dict[str, Run]) -> str:
    header = ["Run", "Seconds per question", "Tokens per question", "Answers cut and retried",
              "Planner fallback rate", "Sufficiency checks per question", "USD per question (with judging)"]
    rows = []
    seen = set()
    for s in SYSTEMS:
        for name, m in ((runs[s].run, runs[s].metrics), (runs[s].r_name, runs[s].r_metrics)):
            if not name or not m or name in seen:
                continue
            seen.add(name)
            o = m.get(("all", "overall"), {})
            if s == "phase4" and not runs[s].answered:      # copied from the Phase 5 run: no cost of its own
                continue
            rows.append([f"`{name}`", num(o.get("seconds_per_q"), 0), num(o.get("tokens_per_q"), 0),
                         str(cut_answers(name, o)), num(o.get("plan_fallback_rate")),
                         num(o.get("checks_per_q")), usd_per_q(load_rows(name))])
    return table(header, rows) if rows else PENDING


def roles(runs: dict[str, Run]) -> str:
    for s in ("phase5", "baseline"):
        run = runs[s].run or runs[s].r_name
        p = RUNS_DIR / run / "config.json" if run else None
        if p and p.exists():
            cfg = json.loads(p.read_text(encoding="utf-8"))
            r = cfg.get("roles") or {}
            if r:
                parts = [f"{k}: `{(v or {}).get('model', v) if isinstance(v, dict) else v}`" for k, v in r.items()]
                eff = cfg.get("reasoning_effort")
                return "Models: " + "; ".join(parts) + (f". Reasoning effort `{eff}`." if eff else ".")
    return ""


def slots_hit(row: dict) -> tuple[int, int]:
    """(gold slots found, gold slots) for one row; older rows without per-slot hits use recall."""
    hits = row.get("gold_slots_hit")
    if hits is not None:
        return sum(map(bool, hits)), len(hits)
    n = len(row.get("gold_docs") or [])
    return round(row["recall"] * n), n


def wide(wide_runs: dict[str, str], n: int = WIDE_N) -> str:
    """Wide set: recall over every chunk the system scored (k for baseline / Phase 5; every chunk
    sent to the map step for the wide path), all-gold-hit, gold slots covered, slot-averaged correctness."""
    header = ["System", "Chunks scored per q", "Recall", "All gold found", "Slots covered",
              "Correctness (slot avg)", "Citation precision", "Seconds per q"]
    rows, per_q = [], {}
    for s in WIDE_SYSTEMS:
        run = wide_runs.get(s)
        rr = load_rows(run)
        label = f"{WIDE_LABELS[s]} `{run}`" if run else WIDE_LABELS[s]
        if len(rr) < n:
            rows.append([label + f" ({len(rr)}/{n})", *([PENDING] * (len(header) - 1))])
            continue
        h = [slots_hit(r) for r in rr]
        judged = [r["correctness"] for r in rr if r.get("correctness") is not None]
        pairs = sum(r.get("citation_pairs") or 0 for r in rr)
        routes = [((r.get("trace") or {}).get("route")) for r in rr]
        if s.startswith("phase6"):
            label += " (routes: " + ", ".join(f"{r['qid']} {x or '?'}" for r, x in zip(rr, routes)) + ")"
        rows.append([label, num(mean([r.get("n_retrieved") or len(r["retrieved"]) for r in rr]), 0),
                     num(mean([r["recall"] for r in rr])), num(mean([float(r["all_gold_hit"]) for r in rr])),
                     f"{sum(a for a, _ in h)}/{sum(b for _, b in h)}", num(mean(judged)),
                     num(sum(r.get("citation_supported") or 0 for r in rr) / pairs) if pairs else "n/a",
                     num(mean([r["seconds"] for r in rr]), 0)])
        for r, (a, b) in zip(rr, h):
            c = r.get("correctness")
            per_q.setdefault(r["qid"], {})[s] = f"{a}/{b} slots" + (f", correct {num(c)}" if c is not None else "")
    out = [table(header, rows)]
    if per_q:
        out.append("Per question (gold slots found, slot-averaged correctness):\n\n" + table(
            ["Question", *[WIDE_LABELS[s] for s in WIDE_SYSTEMS]],
            [[q, *[per_q[q].get(s, PENDING) for s in WIDE_SYSTEMS]] for q in sorted(per_q)]))
    return "\n\n".join(out)


def build(runs: dict[str, Run], wide_runs: dict[str, str] | None = None, heldout_runs: dict[str, str] | None = None,
          final_runs: dict[str, str] | None = None, router_run: str | None = DEFAULT_ROUTER_RUN) -> str:
    status = "; ".join(f"{s}: {runs[s].status()}" for s in SYSTEMS)
    k = same_k([n for s in SYSTEMS for n in ((runs[s].run if runs[s].rows else None), runs[s].r_name)])
    wide_runs = DEFAULT_WIDE_RUNS if wide_runs is None else wide_runs
    heldout_runs = DEFAULT_HELDOUT_RUNS if heldout_runs is None else heldout_runs
    final_runs = DEFAULT_FINAL_RUNS if final_runs is None else final_runs
    # the wide path has no fixed k
    wide_k = same_k([r.get(s) for r in (wide_runs, heldout_runs) for s in ("baseline", "phase5")])
    final_k = same_k(list(final_runs.values()))
    parts = [
        START,
        "<!-- Generated by make_report.py; edit that script, not this section. -->",
        f"Runs: {status}.",
        roles(runs),
        f"Baseline, Phase 4 and Phase 5 get the same budget of {k} chunks per question; only the wide path (Phase 6) reads more, "
        "up to 60. "
        f"Recall is chapter level at k = {k} (a gold document counts as found when a chunk from its "
        "chapter/unit is retrieved). Correctness is judged 0 / 0.5 / 1 against the official "
        "answer; citation precision is the share of (claim, cited source) pairs the judge finds "
        "supported. Phase 4 is derived from Phase 5's pre-loop retrieval (same plan), so it has "
        "recall only.",
        "### Baseline vs Phase 5 vs routed\n\nThe routed system sends each question where the router says: narrow to the "
        "baseline, compositional and chain to Phase 5, wide to Phase 6 (after the map fix). It is put together from the saved "
        "rows of those runs. **This rule was chosen after seeing the results**, and the map fix was made after seeing how all 8 "
        "wide questions failed, so the routed numbers are a fit to this eval set, not a clean test.\n\n"
        + routed_table(runs, final_runs, wide_runs, heldout_runs, router_run),
        "### How to read this\n\n" + takeaways(runs, final_runs),
        "### All 50 questions, per type\n\n" + per_type(runs, "all", k),
        "### Excluding the 3 Act-mismatch questions\n\n" + per_type(runs, "excl_act_mismatch", k),
        "### By number of gold documents\n\n" + buckets(runs, k),
        "### Key questions\n\n" + key_questions(runs),
        "### Improved / regressed questions (recall)\n\n" + improved_regressed(runs),
        "### Correctness, question by question\n\n" + paired(runs["baseline"].rows, runs["phase5"].rows),
        "### Cost and latency\n\n" + costs(runs),
        "### Wide questions (5, one concept across 3-6 chapters)\n\nRecall is over every chunk the system "
        f"scored: the {wide_k} sent to the answer step for baseline / Phase 5, every chunk sent to the map step for the "
        "wide path. Correctness is judged per framework slot (0 / 0.5 / 1 each) and averaged.\n\n"
        + wide(wide_runs),
        "### Wide questions, held out (3)\n\nWritten after the router prompt was fixed. Their keys were not reviewed by a "
        "person. **The clean test result is the row before the map fix.** The fix was made after seeing these questions fail, "
        "so the row after it is a development result.\n\n" + wide(heldout_runs, WIDE_HELDOUT_N),
        map_fix([d.get("phase6") for d in (wide_runs, heldout_runs)], [d.get("phase6fix") for d in (wide_runs, heldout_runs)]),
        f"### CA Final ({FINAL_N} questions, k = {final_k})\n\n"
        + small_set(final_runs, FINAL_N, ("final-single", "final-composed")),
        "### Router\n\nRoute chosen vs question type, over every eval question (Inter, Final, wide, held out). Only the wide "
        "route changes what the system does.\n\n" + router(router_run),
        "### What we tried\n\n" + TRIED.replace("\n", " "),
        END,
    ]
    return "\n\n".join(p for p in parts if p)


def write_readme(section: str, path: Path = README) -> None:
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"{path} has no {START} ... {END} markers")
    new = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda m: section, text, flags=re.S)
    path.write_text(new, encoding="utf-8")


def _pairs(items: list[str] | None, default: dict) -> dict:
    out = dict(default)
    for it in items or []:
        k, _, v = it.partition("=")
        if k not in SYSTEMS or not v:
            raise SystemExit(f"expected system=run with system in {SYSTEMS}, got {it!r}")
        out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", help="system=run for the full (answer) runs")
    ap.add_argument("--retrieval-runs", nargs="*", help="system=run for recall until the full run is done")
    ap.add_argument("--wide-runs", nargs="*", help="system=run for the wide set (baseline, phase5, phase6, phase6fix)")
    ap.add_argument("--print", action="store_true", help="print instead of writing README.md")
    args = ap.parse_args()
    full, retr = _pairs(args.runs, DEFAULT_RUNS), _pairs(args.retrieval_runs, DEFAULT_RETRIEVAL_RUNS)
    runs = {s: Run(s, full[s], retr[s]) for s in SYSTEMS}
    wide_runs = dict(DEFAULT_WIDE_RUNS)
    for it in args.wide_runs or []:
        k, _, v = it.partition("=")
        if k not in WIDE_SYSTEMS or not v:
            raise SystemExit(f"expected system=run with system in {WIDE_SYSTEMS}, got {it!r}")
        wide_runs[k] = v
    section = build(runs, wide_runs)
    if args.print:
        print(section)
    else:
        write_readme(section)
        print(f"README.md Evaluation section updated ({'; '.join(runs[s].status() for s in SYSTEMS)})")


if __name__ == "__main__":
    main()
