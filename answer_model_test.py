"""Compare answer models on saved Phase 5 retrieval: only the answer model changes.

Each question's saved chunks (the ones Haiku was sent) and the same answer prompt go to a Gemini model,
one call per question. Haiku judges the Gemini answers with eval.py's judges; Haiku's own answers and
scores come from the saved runs. Every answer is saved before it is judged, so a judge problem never
costs another Gemini call, and a daily limit stops the run cleanly: run the same command again to resume.

    ANSWER_PROMPT=v3 JUDGE_MODEL=claude-haiku-5-5 python answer_model_test.py answer --model gemini-helium
    ... answer_model_test.py judge  --model gemini-helium
    ... answer_model_test.py report --model gemini-helium
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime

import answer as answer_mod
import config
import eval as ev
import llm

QIDS = ("q04 q03 q18 q29 q32 q35 q23 q24 q26 q40 q14 q46 q51 f02 f06 f09 f08 w01 w03 h01").split()
SETS = {"phase5-haiku-k12": "eval_set.jsonl", "phase5-haiku-k12-final": "eval_set_final.jsonl",
        "phase5-haiku-k12-wide": "eval_set_wide.jsonl", "phase5-haiku-k12-wide-heldout": "eval_set_wide_heldout.jsonl"}
OUT = config.DATA_DIR / "eval" / "runs" / "answer-model-test"
MAX_TOKENS = 16_000          # Gemini's thinking counts as output and cannot be turned off
MIN_GAP_S = 13.0             # start of one call to the start of the next: free tier, 5 per minute
_LATEX_RE = re.compile(r"\\(?:frac|text|times|begin|left|sum)|\$\$|\\\(")


def load_jsonl(path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def saved() -> tuple[dict[str, dict], dict[str, dict]]:
    """(eval item, Haiku's saved Phase 5 row) per qid."""
    items, rows = {}, {}
    for run, set_name in SETS.items():
        items.update({i["qid"]: i for i in ev.load_items(ev.EVAL_DIR / set_name)})
        rows.update({r["qid"]: r for r in load_jsonl(ev.RUNS_DIR / run / "results.jsonl")})
    return items, rows


def messages_for(question: str, chunks: list[dict]) -> list[dict]:
    """Exactly the messages Haiku got: its source budget, and the chunks it was actually sent."""
    user, sent = answer_mod.build_user_prompt(question, chunks, model=config.HAIKU_MODEL)
    assert len(sent) == len(chunks), "the saved sources no longer fit the budget they were sent under"
    return [{"role": "system", "content": answer_mod.SYSTEM}, {"role": "user", "content": user}]


def finish(raw_text: str, chunks: list[dict]) -> dict:
    """The same steps answer.generate runs on a reply."""
    raw = answer_mod.normalize_citation_marks(raw_text)
    text, _ = answer_mod.resolve_citations(raw, chunks)
    return {"raw_answer": raw, "answer": answer_mod.flag_ungrounded(text, answer_mod.ungrounded_references(raw, chunks))}


def format_breaks(raw: str, n_sources: int, finish_reason: str | None = "stop") -> list[str]:
    """What would show up as a problem in the app: refusal or empty reply, cut reply, no or invalid citations, LaTeX."""
    out = []
    if not (raw or "").strip():
        return [f"empty reply ({finish_reason})"]
    if finish_reason not in ("stop", None):
        out.append(f"finish: {finish_reason}")
    nums = [int(n) for n in re.findall(r"\[(\d{1,2})\]", raw)]
    if not nums:
        out.append("no citations")
    if any(n < 1 or n > n_sources for n in nums):
        out.append("cites a source that does not exist")
    if _LATEX_RE.search(raw):
        out.append("LaTeX")
    return out


def run_answers(model: str, qids: list[str], effort: str = config.REASONING_EFFORT) -> bool:
    """One call per missing question, saved at once. False when it stopped early."""
    if config.ANSWER_PROMPT != "v3":
        raise SystemExit("Set ANSWER_PROMPT=v3: the saved Haiku answers used it")
    from index import load_chunks

    config.ALLOW_GEMINI_ANSWER = True                   # this process only
    items, rows = saved()
    chunks = {c["chunk_id"]: c for c in load_chunks()}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{model}.answers.jsonl"
    done = {r["qid"] for r in load_jsonl(path)}
    for q in [q for q in qids if q not in done]:
        src = [chunks[c] for c in rows[q]["sources_sent"]]
        t0 = time.time()
        try:
            resp = llm.chat(messages_for(items[q]["question"], src), model=model, role="answer",
                            reasoning_effort=effort, max_tokens=MAX_TOKENS)
        except Exception as exc:                        # daily limit, overload, bad request: stop, resume later
            print(f"[stopped] {q}: {type(exc).__name__}: {str(exc)[:400]}")
            print(f"{len(done)} answers saved in {path.name}; run the same command to resume")
            return False
        rec = {"qid": q, "time": datetime.now().isoformat(timespec="seconds"), "model": model,
               "served_model": resp["served_model"], "effort": effort, "finish_reason": resp["finish_reason"],
               "seconds": resp["call_seconds"], "attempts": resp["attempts"], "prompt_tokens": resp["prompt_tokens"],
               "completion_tokens": resp["completion_tokens"], "sources_sent": rows[q]["sources_sent"],
               "text": resp["text"], **finish(resp["text"], src)}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done.add(q)
        print(f"{q} {rec['served_model']} {rec['seconds']}s tries {rec['attempts']} out {rec['completion_tokens']} "
              f"{rec['finish_reason']} {format_breaks(rec['raw_answer'], len(src), rec['finish_reason']) or 'ok'}", flush=True)
        time.sleep(max(0.0, MIN_GAP_S - (time.time() - t0)))
    return True


def run_judge(model: str) -> None:
    """Haiku judges each saved answer once, with eval.py's judges (per slot for wide questions)."""
    if config.JUDGE_MODEL != config.HAIKU_MODEL:
        raise SystemExit(f"Set JUDGE_MODEL={config.HAIKU_MODEL}: the saved Haiku scores used it")
    from index import load_chunks

    items, _ = saved()
    chunks = {c["chunk_id"]: c for c in load_chunks()}
    path = OUT / f"{model}.judged.jsonl"
    done = {r["qid"] for r in load_jsonl(path)}
    for a in load_jsonl(OUT / f"{model}.answers.jsonl"):
        if a["qid"] in done:
            continue
        corr = ev.judge_correctness(items[a["qid"]], a["answer"])
        cit = ev.judge_citations(a["raw_answer"], [chunks[c] for c in a["sources_sent"]])
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": a["qid"], "correctness": corr["score"], "correctness_reason": corr["reason"],
                                "correctness_slots": corr.get("slots"), "citation_pairs": cit["pairs"],
                                "citation_supported": cit["supported"], "citation_verdicts": cit.get("verdicts"),
                                "judge_missing": bool(corr.get("judge_missing") or cit.get("judge_missing"))},
                               ensure_ascii=False) + "\n")
        print(f"{a['qid']} correct {corr['score']} cites {cit['supported']}/{cit['pairs']} spent ${llm.haiku_spent():.4f}", flush=True)


def group(qtype: str) -> str:
    return "final" if qtype.startswith("final") else qtype


def mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def report(model: str) -> str:
    items, haiku = saved()
    ans = {r["qid"]: r for r in load_jsonl(OUT / f"{model}.answers.jsonl")}
    jud = {r["qid"]: r for r in load_jsonl(OUT / f"{model}.judged.jsonl")}
    qids = [q for q in QIDS if q in jud]
    n = lambda x: "n/a" if x is None else f"{x:.2f}"                                      # noqa: E731
    cite = lambda r: f"{r['citation_supported']}/{r['citation_pairs']}"                  # noqa: E731
    lines = [f"| Question | Type | Haiku correct | {model} correct | Haiku citations | {model} citations | {model} seconds | Haiku format | {model} format |",
             "|" + " --- |" * 9]
    for q in qids:
        h, g, a = haiku[q], jud[q], ans[q]
        k = len(a["sources_sent"])
        lines.append(f"| {q} | {h['type']} | {n(h['correctness'])} | {n(g['correctness'])} | {cite(h)} | {cite(g)} | {a['seconds']:.0f} | "
                     f"{'; '.join(format_breaks(h['raw_answer'], k)) or 'ok'} | "
                     f"{'; '.join(format_breaks(a['raw_answer'], k, a['finish_reason'])) or 'ok'} |")
    lines += ["", f"| Type | n | Haiku correct | {model} correct | Haiku citation precision | {model} citation precision | {model} seconds |", "|" + " --- |" * 7]
    prec = lambda rs: (sum(r["citation_supported"] for r in rs) / sum(r["citation_pairs"] for r in rs)       # noqa: E731
                       if sum(r["citation_pairs"] for r in rs) else None)
    for t in [*dict.fromkeys(group(haiku[q]["type"]) for q in qids), "all"]:
        sel = [q for q in qids if t in ("all", group(haiku[q]["type"]))]
        hs, gs = [haiku[q] for q in sel], [jud[q] for q in sel]
        lines.append(f"| {t} | {len(sel)} | {n(mean([r['correctness'] for r in hs]))} | {n(mean([r['correctness'] for r in gs]))} | "
                     f"{n(prec(hs))} | {n(prec(gs))} | {mean([ans[q]['seconds'] for q in sel]):.0f} |")
    diff = [(q, jud[q]["correctness"] - haiku[q]["correctness"]) for q in qids
            if jud[q]["correctness"] is not None and haiku[q]["correctness"] is not None]
    up, down = [q for q, d in diff if d > 0], [q for q, d in diff if d < 0]
    lines += ["", f"{model} better on {len(up)} ({', '.join(up) or 'none'}), worse on {len(down)} ({', '.join(down) or 'none'}), "
              f"equal on {len(diff) - len(up) - len(down)} of {len(diff)}."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("answer", "judge", "report"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--qids", help="comma-separated subset (default: all 20)")
    args = ap.parse_args()
    if args.stage == "answer":
        run_answers(args.model, args.qids.split(",") if args.qids else QIDS)
    elif args.stage == "judge":
        run_judge(args.model)
    else:
        print(report(args.model))


if __name__ == "__main__":
    main()
