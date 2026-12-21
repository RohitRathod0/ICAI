"""Phase 4 - Decomposition agent: plan sub-questions, retrieve per sub-question, answer once.

  1. Plan: the LLM splits the question into 1-4 sub-questions and picks filters for each
     (level, subjects, framework) from the subjects that exist in the corpus.
  2. Retrieve: one hybrid retrieval per sub-question. A filtered search that returns fewer
     than k chunks is topped up from an unfiltered one; a framework (AS / Ind AS) drops
     chunks of the other framework instead of filtering, so audit/law chunks survive.
  3. Merge: round-robin over the per-sub-question rankings, deduplicated, at most
     MAX_PER_DOC chunks per doc, FINAL_K chunks in all (the baseline's budget).
  4. Answer: the baseline's answer step, unchanged, so only retrieval differs.

The sufficiency check, reference expansion and hop cap are Phase 5.

Usage:
    python agent.py "question" [--json]
"""
from __future__ import annotations

import argparse
import json
import time

import config
import llm
from answer import generate

LEVELS = ("CA Inter", "CA Final")
MAX_SUBQ = 4

PLANNER = """You plan retrieval for questions about ICAI CA study material (CA Inter and CA Final).
Split the question into 1 to {max_subq} self-contained sub-questions, one per distinct concept, provision, standard or computation step the answer needs. A question about one concept stays as one sub-question; do not pad. Each sub-question must be answerable on its own: repeat the needed facts (names, amounts, the standard or section) instead of saying "it" or "the above".
For each sub-question choose search filters, only when you are confident:
- level: "CA Inter" or "CA Final", or null if unsure.
- subjects: a list of subjects from the catalog below that should contain the answer, or [] if unsure. A sub-question about an accounting standard belongs to Advanced Accounting (AS, CA Inter) or Financial Reporting (Ind AS, CA Final); about an SA or audit procedure to the auditing subject; about the Companies Act to Corporate & Other Laws; income tax to Section A Taxation / Direct Tax Laws; GST to Section B Taxation / Indirect Tax Laws.
- framework: "AS" or "Ind AS" when the sub-question is about accounting standards and the framework is clear (e.g. "AS 2" -> AS, "Ind AS 115" -> Ind AS), else null.

Subject catalog:
{catalog}

Return JSON: {{"sub_questions": [{{"query": "...", "level": ..., "subjects": [...], "framework": ...}}]}}"""


def subject_catalog(chunks: dict) -> dict[str, set[str]]:
    """level -> subjects present in the study material."""
    cat: dict[str, set[str]] = {}
    for c in chunks.values():
        if c["doc_type"] == "study_material":
            cat.setdefault(c["level"], set()).add(c["subject"])
    return cat


def _clean_plan(raw: dict, question: str, catalog: dict[str, set[str]]) -> list[dict]:
    """Keep only valid filters; fall back to the whole question if the plan is unusable."""
    all_subjects = set().union(*catalog.values())
    subs = []
    for s in (raw.get("sub_questions") or [])[:MAX_SUBQ]:
        if not isinstance(s, dict) or not str(s.get("query") or "").strip():
            continue
        level = s.get("level") if s.get("level") in LEVELS else None
        allowed = catalog.get(level, all_subjects) if level else all_subjects
        subjects = [x for x in (s.get("subjects") or []) if isinstance(x, str) and x in allowed]
        framework = s.get("framework") if s.get("framework") in ("AS", "Ind AS") else None
        subs.append({"query": str(s["query"]).strip(), "level": level,
                     "subjects": subjects, "framework": framework})
    return subs or [{"query": question, "level": None, "subjects": [], "framework": None}]


def plan(question: str, catalog: dict[str, set[str]]) -> tuple[list[dict], dict]:
    cat_txt = "\n".join(f"- {lvl}: " + "; ".join(sorted(subs)) for lvl, subs in sorted(catalog.items()))
    resp = llm.chat([{"role": "system", "content": PLANNER.format(max_subq=MAX_SUBQ, catalog=cat_txt)},
                     {"role": "user", "content": question}], json_mode=True, max_tokens=3000)
    try:
        raw = json.loads(resp["text"])
    except json.JSONDecodeError:
        raw = {}
    subs = _clean_plan(raw if isinstance(raw, dict) else {}, question, catalog)
    resp["fallback"] = not _clean_plan_had_valid(raw)
    return subs, resp


def _clean_plan_had_valid(raw) -> bool:
    """True when the planner returned at least one usable sub-question (no fallback)."""
    subs = raw.get("sub_questions") if isinstance(raw, dict) else None
    return any(isinstance(s, dict) and str(s.get("query") or "").strip() for s in (subs or []))


def retrieve_sub(retriever, sub: dict, k: int) -> tuple[list[dict], dict]:
    """Filtered retrieval with an unfiltered top-up; framework drops the other framework."""
    filters = {}
    if sub["level"]:
        filters["level"] = sub["level"]
    if sub["subjects"]:
        filters["subject"] = sub["subjects"]
    other = {"AS": "Ind AS", "Ind AS": "AS"}.get(sub["framework"])
    keep = lambda c: not other or c.get("framework") != other   # noqa: E731

    trace: dict = {}
    hits = [c for c in retriever.retrieve(sub["query"], filters, k * 2, trace) if keep(c)][:k]
    trace["topped_up"] = 0
    if filters and len(hits) < k:
        seen = {c["chunk_id"] for c in hits}
        extra = [c for c in retriever.retrieve(sub["query"], None, k * 2)
                 if c["chunk_id"] not in seen and keep(c)]
        trace["topped_up"] = min(len(extra), k - len(hits))
        hits += extra[: k - len(hits)]
    trace["chunk_ids"] = [c["chunk_id"] for c in hits]
    return hits, trace


def merge(rankings: list[list[dict]], k: int) -> list[dict]:
    """Round-robin over the rankings, deduplicated, at most MAX_PER_DOC per doc."""
    out, seen, per_doc = [], set(), {}
    for rank in range(max((len(r) for r in rankings), default=0)):
        for r in rankings:
            if rank >= len(r):
                continue
            c = r[rank]
            if c["chunk_id"] in seen or per_doc.get(c["doc_id"], 0) >= config.MAX_PER_DOC:
                continue
            seen.add(c["chunk_id"])
            per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
            out.append(c)
            if len(out) == k:
                return out
    return out


def run(question: str, retriever=None, k: int = config.FINAL_K, answer: bool = True) -> dict:
    """answer=False stops after retrieval (planner call only): for cheap recall runs."""
    from retrieve import Retriever

    retriever = retriever or Retriever(("study",))
    t0 = time.time()
    subs, plan_resp = plan(question, subject_catalog(retriever.chunks))
    rankings, sub_traces = [], []
    for sub in subs:
        hits, tr = retrieve_sub(retriever, sub, k)
        rankings.append(hits)
        sub_traces.append({**sub, "retrieval": tr})
    chunks = merge(rankings, k)
    plan_tokens = plan_resp["prompt_tokens"] + plan_resp["completion_tokens"]
    trace = {"plan": sub_traces, "n_sub_questions": len(subs), "plan_fallback": plan_resp["fallback"],
             "plan_tokens": plan_tokens, "plan_seconds": plan_resp["seconds"]}
    if not answer:
        return {"question": question, "answer": None, "raw_answer": None, "sources_sent": None,
                "retrieved": [c["chunk_id"] for c in chunks], "trace": trace,
                "tokens": plan_tokens, "seconds": round(time.time() - t0, 2)}
    out = generate(question, chunks)
    out.update({
        "question": question,
        "retrieved": [c["chunk_id"] for c in chunks],
        "trace": {**trace, "sources_dropped": len(chunks) - len(out["sources_sent"]),
                  "retried_truncated": out["retried_truncated"]},
        "tokens": plan_tokens + out["llm"]["prompt_tokens"] + out["llm"]["completion_tokens"],
        "seconds": round(time.time() - t0, 2),
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    out = run(args.question)
    if args.json:
        print(json.dumps({k: v for k, v in out.items() if k != "llm"}, ensure_ascii=False, indent=2))
        return
    for i, s in enumerate(out["trace"]["plan"], 1):
        print(f"[sub {i}] {s['query']}\n        level={s['level']} subjects={s['subjects']} "
              f"framework={s['framework']} topped_up={s['retrieval']['topped_up']}")
    print(f"plan_fallback={out['trace']['plan_fallback']}")
    print(f"\n{out['answer']}\n\n({out['tokens']} tokens, {out['seconds']}s)")


if __name__ == "__main__":
    main()
