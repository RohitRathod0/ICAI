"""Compare answer models on saved Phase 5 retrieval: only the answer model changes.

Each question's saved chunks (the ones Haiku was sent) and the same answer prompt go to another model
(Gemini or NVIDIA), one answer per question. Haiku judges those answers with eval.py's judges; Haiku's own answers and
scores come from the saved runs. Every answer is saved before it is judged, so a judge problem never
costs another answer call, and a daily limit stops the run cleanly: run the same command again to resume.

    ANSWER_PROMPT=v3 JUDGE_MODEL=claude-haiku-5-5 python answer_model_test.py answer --model gemini-helium
    ... answer_model_test.py judge  --model gemini-helium
    ... answer_model_test.py report --model gemini-helium

claude-sonnet-5-5 runs as ONE Message Batch instead of the answer stage (thinking off, at most 2,500 output tokens):

    ANSWER_PROMPT=v3 HAIKU_SPEND_CAP_USD=1.80 python answer_model_test.py batch-count   (exact tokens, worst-case cost)
    ... batch-submit   (counts again, refuses above the cap, refuses a second batch)
    ... batch-collect  (waits, saves the answers, books the real cost)
    ... judge --model claude-sonnet-5-5, then compare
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
MIN_GAP_S = 13.0             # Gemini, start of one call to the start of the next: free tier, 5 per minute
NO_LATEX = "\n\nWrite in plain text, no LaTeX."       # added for NVIDIA models only (Gemini's test ran without it)
STALL_S = 300                # an NVIDIA call without a reply for this long is a stall
MAX_TRIES = 3                # NVIDIA tries per question (at most 2 stalls)
MAX_FAILED = 2               # questions in a row given up on: stop, the endpoint is down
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


def slug(model: str) -> str:
    return model.replace("/", "_")


def messages_for(question: str, chunks: list[dict], suffix: str = "") -> list[dict]:
    """The messages Haiku got: its source budget, and the chunks it was actually sent (+ suffix on the system prompt)."""
    user, sent = answer_mod.build_user_prompt(question, chunks, model=config.HAIKU_MODEL)
    assert len(sent) == len(chunks), "the saved sources no longer fit the budget they were sent under"
    return [{"role": "system", "content": answer_mod.SYSTEM + suffix}, {"role": "user", "content": user}]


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
    if "<think>" in raw or "</think>" in raw:
        out.append("reasoning in the answer")
    if _LATEX_RE.search(raw):
        out.append("LaTeX")
    return out


def nvidia_call(messages: list[dict], model: str, effort: str, qid: str, tries: int = MAX_TRIES) -> dict | None:
    """One answer, each failed try logged to <model>.events.jsonl. None when every try failed; a daily limit,
    no access or a bad request is raised."""
    stalls = 0
    for attempt in range(1, tries + 1):
        t0 = time.time()
        try:
            return {**llm.chat(messages, model=model, role="answer", reasoning_effort=effort, max_tokens=MAX_TOKENS,
                               retries=1), "attempts": attempt}
        except llm.DailyLimitError:
            raise
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            stall = "timeout" in type(exc).__name__.lower() or status in (408, 504)
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            event = {"qid": qid, "time": datetime.now().isoformat(timespec="seconds"), "try": attempt, "status": status,
                     "kind": "stall" if stall else type(exc).__name__, "seconds": round(time.time() - t0, 1),
                     "retry_after": headers.get("retry-after"), "message": str(exc)[:300]}
            with (OUT / f"{slug(model)}.events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
            print(f"{qid} try {attempt}: {event['kind']} {status} after {event['seconds']}s {event['message'][:160]}", flush=True)
            if status in (400, 401, 402, 403, 404, 410, 422):
                raise
            stalls += stall
            if attempt == tries or stalls == 2:
                return None
            time.sleep(min(float(event["retry_after"] or 0) or (5 if stall else 15 * attempt), 120))
    return None


def run_answers(model: str, qids: list[str], effort: str = config.REASONING_EFFORT,
                tries: int | None = None) -> bool:
    """One call per missing question, saved at once. False when it stopped early. tries: per question
    (default MAX_TRIES for NVIDIA, llm.chat's own for Gemini, where failed tries can use up the daily quota)."""
    if config.ANSWER_PROMPT != "v3":
        raise SystemExit("Set ANSWER_PROMPT=v3: the saved Haiku answers used it")
    from index import load_chunks

    nvidia = llm.provider_of(model) == "nvidia"
    if nvidia:                                          # both flags: this process only
        config.ALLOW_NVIDIA_ANSWER, config.NVIDIA_TIMEOUT_S = True, STALL_S
    else:
        config.ALLOW_GEMINI_ANSWER = True
    failed = 0
    items, rows = saved()
    chunks = {c["chunk_id"]: c for c in load_chunks()}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{slug(model)}.answers.jsonl"
    done = {r["qid"] for r in load_jsonl(path)}
    for q in [q for q in qids if q not in done]:
        src = [chunks[c] for c in rows[q]["sources_sent"]]
        t0 = time.time()
        try:
            if nvidia:
                resp = nvidia_call(messages_for(items[q]["question"], src, NO_LATEX), model, effort, q, tries or MAX_TRIES)
            else:
                resp = llm.chat(messages_for(items[q]["question"], src), model=model, role="answer",
                                reasoning_effort=effort, max_tokens=MAX_TOKENS, **({"retries": tries} if tries else {}))
        except Exception as exc:                        # daily limit, overload, bad request: stop, resume later
            print(f"[stopped] {q}: {type(exc).__name__}: {str(exc)[:400]}")
            print(f"{len(done)} answers saved in {path.name}; run the same command to resume")
            return False
        if resp is None:
            failed += 1
            print(f"{q}: no answer after every try; run again to retry it", flush=True)
            if failed >= MAX_FAILED:
                print(f"[stopped] {failed} questions in a row failed; {len(done)} answers saved in {path.name}")
                return False
            continue
        failed = 0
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
        if not nvidia:
            time.sleep(max(0.0, MIN_GAP_S - (time.time() - t0)))
    return all(q in done for q in qids)


def run_judge(model: str) -> None:
    """Haiku judges each saved answer once, with eval.py's judges (per slot for wide questions)."""
    if config.JUDGE_MODEL != config.HAIKU_MODEL:
        raise SystemExit(f"Set JUDGE_MODEL={config.HAIKU_MODEL}: the saved Haiku scores used it")
    from index import load_chunks

    items, _ = saved()
    chunks = {c["chunk_id"]: c for c in load_chunks()}
    path = OUT / f"{slug(model)}.judged.jsonl"
    done = {r["qid"] for r in load_jsonl(path)}
    for a in load_jsonl(OUT / f"{slug(model)}.answers.jsonl"):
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
    ans = {r["qid"]: r for r in load_jsonl(OUT / f"{slug(model)}.answers.jsonl")}
    jud = {r["qid"]: r for r in load_jsonl(OUT / f"{slug(model)}.judged.jsonl")}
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


# ---------------------------------------------------------------- Sonnet, one batch
BATCH_QIDS = "q32 q24 q14 q46 q51 q23".split()
JUDGE_CALL_WORST = 15_000 * config.HAIKU_PRICE_IN + 1000 * config.HAIKU_PRICE_OUT    # prompt of 12 sources + full reply
JUDGE_RESERVE_USD = 2 * len(BATCH_QIDS) * 1.5 * JUDGE_CALL_WORST                     # 2 calls each, half of them retried


def batch_requests(qids: list[str] = BATCH_QIDS) -> dict[str, list[dict]]:
    if config.ANSWER_PROMPT != "v3":
        raise SystemExit("Set ANSWER_PROMPT=v3: the saved Haiku answers used it")
    from index import load_chunks

    config.ALLOW_SONNET_BATCH = True                    # this process only
    items, rows = saved()
    chunks = {c["chunk_id"]: c for c in load_chunks()}
    return {q: messages_for(items[q]["question"], [chunks[c] for c in rows[q]["sources_sent"]], NO_LATEX) for q in qids}


def batch_count(requests: dict[str, list[dict]]) -> float:
    """Print exact input tokens and the projected spend; returns the batch's worst-case cost."""
    counts = {q: llm.sonnet_count(m, config.REASONING_EFFORT) for q, m in requests.items()}
    total = sum(counts.values())
    worst = llm.sonnet_batch_cost(total, len(requests) * config.SONNET_BATCH_MAX_TOKENS)
    spent = llm.haiku_spent()
    print("input tokens: " + ", ".join(f"{q} {n}" for q, n in counts.items()) + f" = {total}")
    print(f"spent ${spent:.4f} + worst-case batch ${worst:.4f} + judge reserve ${JUDGE_RESERVE_USD:.4f} = "
          f"${spent + worst + JUDGE_RESERVE_USD:.4f} (cap ${config.HAIKU_SPEND_CAP_USD:.2f})")
    return worst


def batch_submit() -> None:
    state = OUT / f"{config.SONNET_MODEL}.batch.json"
    if state.exists():                                  # also after a submit that failed half-way: look before retrying
        raise SystemExit(f"{state.name} exists: this test was already submitted. Not submitting again.")
    requests = batch_requests()
    worst = batch_count(requests)
    if llm.haiku_spent() + worst + JUDGE_RESERVE_USD > config.HAIKU_SPEND_CAP_USD:
        raise SystemExit("STOP: the projected spend is above the cap. Nothing was submitted.")
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"id": None, "reserved_usd": worst, "qids": list(requests), "settled": False}
    state.write_text(json.dumps(rec), encoding="utf-8")
    rec["id"] = llm.sonnet_batch_submit(requests, config.REASONING_EFFORT, worst, JUDGE_RESERVE_USD)
    state.write_text(json.dumps(rec), encoding="utf-8")
    print(f"submitted {rec['id']} ({len(requests)} requests)")


def batch_collect(poll_s: float = 20.0) -> None:
    from index import load_chunks

    state = OUT / f"{config.SONNET_MODEL}.batch.json"
    rec = json.loads(state.read_text(encoding="utf-8"))
    if rec["settled"]:
        raise SystemExit("already collected")
    batches = llm._haiku_client().messages.batches
    while (b := batches.retrieve(rec["id"])).processing_status != "ended":
        print(f"{b.processing_status}: {b.request_counts.processing} still running", flush=True)
        time.sleep(poll_s)
    _, rows = saved()
    chunks = {c["chunk_id"]: c for c in load_chunks()}
    got, n_in, n_out = {}, 0, 0
    for r in batches.results(rec["id"]):                # any order: keyed by custom_id
        if r.result.type != "succeeded":
            print(f"{r.custom_id}: {r.result.type} {getattr(r.result, 'error', '')}")
            continue
        m = r.result.message
        n_in, n_out = n_in + m.usage.input_tokens, n_out + m.usage.output_tokens
        text = "".join(b.text for b in m.content if b.type == "text")
        src = rows[r.custom_id]["sources_sent"]
        got[r.custom_id] = {"qid": r.custom_id, "time": datetime.now().isoformat(timespec="seconds"), "model": config.SONNET_MODEL,
                            "served_model": m.model, "effort": config.REASONING_EFFORT,
                            "finish_reason": {"end_turn": "stop", "max_tokens": "length"}.get(m.stop_reason, m.stop_reason),
                            "seconds": None, "attempts": 1, "prompt_tokens": m.usage.input_tokens,
                            "completion_tokens": m.usage.output_tokens, "sources_sent": src, "text": text,
                            "block_types": [b.type for b in m.content], **finish(text, [chunks[c] for c in src])}
    with (OUT / f"{config.SONNET_MODEL}.answers.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(got[q], ensure_ascii=False) + "\n" for q in rec["qids"] if q in got)
    rec.update(actual_usd=llm.sonnet_batch_settle(rec["reserved_usd"], n_in, n_out), settled=True)
    state.write_text(json.dumps(rec), encoding="utf-8")
    for a in got.values():
        print(f"{a['qid']} {a['served_model']} in {a['prompt_tokens']} out {a['completion_tokens']} {a['block_types']} "
              f"{format_breaks(a['raw_answer'], len(a['sources_sent']), a['finish_reason']) or 'ok'}")
    print(f"{len(got)} of {len(rec['qids'])} answered; batch cost ${rec['actual_usd']:.4f}; total spent ${llm.haiku_spent():.4f}")


def compare(models: list[str], qids: list[str] = BATCH_QIDS) -> str:
    """Correctness and supported/total citations per question: Haiku's saved rows next to each model's."""
    _, haiku = saved()
    cols = {"Haiku": haiku, **{m: {r["qid"]: r for r in load_jsonl(OUT / f"{slug(m)}.judged.jsonl")} for m in models}}
    cell = lambda r: ("n/a" if r is None or r["correctness"] is None else f"{r['correctness']:.2f}",             # noqa: E731
                      "n/a" if r is None else f"{r['citation_supported']}/{r['citation_pairs']}")
    lines = ["| Question | Type | " + " | ".join(f"{m} correct | {m} citations" for m in cols) + " |", "|" + " --- |" * (2 + 2 * len(cols))]
    for q in qids:
        lines.append(f"| {q} | {haiku[q]['type']} | " + " | ".join(" | ".join(cell(c.get(q))) for c in cols.values()) + " |")
    means = []
    for c in cols.values():
        rs = [c[q] for q in qids if q in c]
        s, p = sum(r["citation_supported"] for r in rs), sum(r["citation_pairs"] for r in rs)
        avg = mean([r["correctness"] for r in rs])
        means += ["n/a" if avg is None else f"{avg:.2f}", f"{s}/{p}" + (f" = {s / p:.2f}" if p else "")]
    return "\n".join([*lines, f"| all | {len(qids)} questions | " + " | ".join(means) + " |"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("answer", "judge", "report", "batch-count", "batch-submit", "batch-collect", "compare"))
    ap.add_argument("--model", default=config.SONNET_MODEL)
    ap.add_argument("--tries", type=int, help="tries per question (1 or 2 for a smoke test)")
    ap.add_argument("--qids", help="comma-separated subset (default: all 20)")
    args = ap.parse_args()
    if args.stage == "batch-count":
        batch_count(batch_requests())
    elif args.stage == "batch-submit":
        batch_submit()
    elif args.stage == "batch-collect":
        batch_collect()
    elif args.stage == "compare":
        print(compare(["gemini-helium", config.SONNET_MODEL]))
    elif args.stage == "answer":
        run_answers(args.model, args.qids.split(",") if args.qids else QIDS, tries=args.tries)
    elif args.stage == "judge":
        run_judge(args.model)
    else:
        print(report(args.model))


if __name__ == "__main__":
    main()
