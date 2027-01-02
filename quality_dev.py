"""Before / after check of the quality pass (verify.py and the newer sufficiency and framework rules) on 10 mixed
development questions. These are development numbers, not a clean test: the questions are from the evaluation sets.

before: the Gemini answers saved by answer_model_test.py (the system as evaluated, 12 chunks).
after:  the same question and the same saved plan through the app's current path, with a new Gemini answer.
Both are judged now with eval.py's Haiku judges, and verify.check counts the unsupported figures and references in
both final texts. At most MAX_GEMINI calls are made, failed ones included; nothing is asked twice once saved.

    python quality_dev.py run       # needs the GPU; saves data/eval/runs/quality-dev/after.jsonl
    python quality_dev.py recheck   # needs the GPU for repairs: verify.py again on the saved drafts, after a change to it;
                                    # also the questions in SAVED_DRAFT, which have no new answer
    python quality_dev.py judge     # Haiku only
    python quality_dev.py drafts    # Haiku only: the answers that verify.py changed, before and after its changes
    python quality_dev.py report
"""
from __future__ import annotations

import json
import sys
import time

import agent
import answer_model_test as amt
import config
import eval as ev
import llm
import verify
from plain_text import from_latex

QIDS = "q03 q29 q35 q24 q14 q46 q51 f02 f09 w01".split()
KINDS = dict(zip(QIDS, ("simple", "numerical", "numerical", "multi-hop", "cross-doc", "composed", "composed", "Final", "Final, composed", "wide")))
MODEL, MAX_GEMINI = "gemini-helium", 10
OUT = ev.RUNS_DIR / "quality-dev"
config.APP_COVERAGE_REPAIR = True          # measured with the repair; the app has it off by default
# after = the same saved answer with verify.py: w01 (wide mode runs on Haiku, no Gemini) and f02 (its new answer was lost
# in a crash, and the 10 calls were used up)
SAVED_DRAFT = ("w01", "f02")


def add(name: str, row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def rows(name: str) -> dict[str, dict]:
    return {r["qid"]: r for r in amt.load_jsonl(OUT / name)}


def run(qids: list[str]) -> None:
    from retrieve import Retriever

    config.ALLOW_GEMINI_ANSWER = True
    items, saved = amt.saved()
    retriever, real, draft = Retriever(("study",)), llm.chat, {}

    def chat(messages, model=config.LLM_MODEL, **kw):
        if model != MODEL:
            return real(messages, model=model, **kw)
        used = len(amt.load_jsonl(OUT / "gemini_calls.jsonl"))
        if used >= MAX_GEMINI:
            raise SystemExit(f"stopped: {used} Gemini calls made")
        add("gemini_calls.jsonl", {"time": time.time()})
        resp = real(messages, model=model, **{**kw, "retries": 1})
        draft["text"] = resp["text"]
        return resp
    llm.chat = chat
    for q in [q for q in qids if q not in rows("after.jsonl")]:
        subs = [{k: s[k] for k in ("query", "level", "subjects", "framework")} for s in saved[q]["trace"]["plan"]]
        agent.plan = lambda question, catalog: (subs, {"prompt_tokens": 0, "completion_tokens": 0, "seconds": 0, "fallback": False})
        t0, spent = time.time(), llm.haiku_spent()
        try:
            out = agent.run(items[q]["question"], retriever, loop=True, answer_model=MODEL, checked=True)
        except Exception as exc:
            print(f"{q}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            continue
        add("after.jsonl", {"qid": q, "draft": draft["text"], "raw_answer": out["raw_answer"], "answer": out["answer"], "flagged": out["ungrounded_refs"],
                            "sources_sent": out["sources_sent"], "retrieved": out["retrieved"], "trace": out["trace"],
                            "seconds": round(time.time() - t0, 1), "usd": round(llm.haiku_spent() - spent, 5)})
        v = out["trace"]["verification"]
        print(f"{q} {time.time() - t0:.0f}s checks {out['trace']['n_checks']} (before {saved[q]['trace']['n_checks']}) "
              f"{ {k: x for k, x in v.items() if k not in ('items', 'repairs')} } repairs {len(v.get('repairs', []))}", flush=True)


def before() -> dict[str, dict]:
    """The saved answers: Gemini's, and w01 as the app answers it, in wide mode."""
    wide = amt.load_jsonl(ev.RUNS_DIR / "phase6-haiku-k12-wide-mapfix" / "results.jsonl")
    return {r["qid"]: r for r in [*amt.load_jsonl(amt.OUT / f"{MODEL}.answers.jsonl"), *(r for r in wide if r["qid"] == "w01")]}


def recheck(qids: list[str]) -> None:
    """The final verify.py on the saved drafts (the same Gemini answers), so that a change to it needs no new answer."""
    from answer import normalize_citation_marks, resolve_citations
    from retrieve import Retriever

    retriever, (items, _), drafts = Retriever(("study",)), amt.saved(), rows("after.jsonl")
    old = before()
    drafts |= {q: {"draft": old[q]["raw_answer"].split("\n\nCoverage: ")[0], "sources_sent": old[q]["sources_sent"], "trace": {}} for q in SAVED_DRAFT}
    for q in [q for q in qids if q in drafts]:
        r, t0, spent = drafts[q], time.time(), llm.haiku_spent()
        added = {c for s in r["trace"].get("verification", {}).get("repairs", []) for c in s["added"]}
        sources = [retriever.chunks[c] for c in r["sources_sent"] if c not in added]
        out = verify.finish(items[q]["question"], normalize_citation_marks(from_latex(r["draft"])), sources, retriever)
        add("final.jsonl", {"qid": q, "draft": r["draft"], "raw_answer": out["raw"], "answer": resolve_citations(out["raw"], out["chunks"])[0],
                            "flagged": out["flagged"], "sources_sent": [c["chunk_id"] for c in out["chunks"]], "verification": out["report"],
                            "n_checks": r["trace"].get("n_checks"), "seconds": round(time.time() - t0, 1), "usd": round(llm.haiku_spent() - spent, 5)})
        v = out["report"]
        print(q, f"{time.time() - t0:.0f}s", {k: x for k, x in v.items() if k != "items"}, out["flagged"], flush=True)


def _score(item: dict, raw: str, answer: str, sources: list[dict]) -> dict:
    corr, cit = ev.judge_correctness(item, answer), ev.judge_citations(raw, sources)
    found = verify.check(item["question"], verify.split(raw), sources)["items"]
    return {"correctness": corr["score"], "reason": corr["reason"], "slots": corr.get("slots"), "pairs": cit["pairs"], "supported": cit["supported"],
            "verdicts": cit.get("verdicts"), "checked": sum(i["kind"] == "rule" for i in found),
            "unsupported": [i for i in found if i["status"] == "unsupported"]}


def judge() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from answer import resolve_citations
    from index import load_chunks

    chunks = {c["chunk_id"]: c for c in load_chunks()}
    items, _ = amt.saved()
    old = before()
    new, done = rows("final.jsonl"), rows("judged.jsonl")

    def one(q: str) -> dict:
        src = [chunks[c] for c in old[q]["sources_sent"]]
        raw = from_latex(old[q]["raw_answer"].split("\n\nCoverage: ")[0])        # what the app shows; not wide mode's coverage list
        return {"qid": q, "before": _score(items[q], raw, resolve_citations(raw, src)[0], src),
                "after": _score(items[q], new[q]["raw_answer"], new[q]["answer"], [chunks[c] for c in new[q]["sources_sent"]])}
    with ThreadPoolExecutor(3) as pool:
        for r in pool.map(one, [q for q in QIDS if q in new and q not in done]):
            add("judged.jsonl", r)
            print(r["qid"], *(f"{w}: {r[w]['correctness']} cites {r[w]['supported']}/{r[w]['pairs']} unsupported {len(r[w]['unsupported'])}/{r[w]['checked']}"
                              for w in ("before", "after")), f"${llm.haiku_spent():.4f}", flush=True)


def drafts() -> None:
    """The effect of verify.py alone: the same new answer without it. Only answers whose text it changed."""
    from answer import normalize_citation_marks, resolve_citations
    from index import load_chunks

    chunks, (items, _) = {c["chunk_id"]: c for c in load_chunks()}, amt.saved()
    for q, r in rows("final.jsonl").items():
        raw = normalize_citation_marks(from_latex(r["draft"]))
        if raw == r["raw_answer"] or q in rows("drafts.jsonl"):
            continue
        src = [chunks[c] for c in r["sources_sent"]]
        d, a = _score(items[q], raw, resolve_citations(raw, src)[0], src), rows("judged.jsonl")[q]["after"]
        add("drafts.jsonl", {"qid": q, **d})
        print(q, *(f"{n}: {x['correctness']} cites {x['supported']}/{x['pairs']}" for n, x in (("without", d), ("with", a))), d["reason"], "||", a["reason"], flush=True)


def report() -> str:
    done = rows("judged.jsonl")
    lines = ["| Question | Type | Correctness | Citation precision | Unsupported figures and references |", "|" + " --- |" * 5]
    cell = lambda r: f"{r['supported']}/{r['pairs']}"                                # noqa: E731
    for q in [q for q in QIDS if q in done]:
        b, a = done[q]["before"], done[q]["after"]
        lines.append(f"| {q} | {KINDS[q]} | {b['correctness']:.2f} → {a['correctness']:.2f} | {cell(b)} → {cell(a)} | "
                     f"{len(b['unsupported'])} of {b['checked']} → {len(a['unsupported'])} of {a['checked']} |")
    tot = {w: {"c": amt.mean([r[w]["correctness"] for r in done.values()]), "p": sum(r[w]["supported"] for r in done.values()) / sum(r[w]["pairs"] for r in done.values()),
               "u": sum(len(r[w]["unsupported"]) for r in done.values()), "n": sum(r[w]["checked"] for r in done.values())} for w in ("before", "after")}
    b, a = tot["before"], tot["after"]
    return "\n".join([*lines, f"| **All ({len(done)})** | | **{b['c']:.2f} → {a['c']:.2f}** | **{b['p']:.2f} → {a['p']:.2f}** | **{b['u']} of {b['n']} → {a['u']} of {a['n']}** |"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "recheck":
        recheck(sys.argv[2].split(",") if len(sys.argv) > 2 else QIDS)
    elif stage == "run":
        run(sys.argv[2].split(",") if len(sys.argv) > 2 else QIDS)
    elif stage == "judge":
        judge()
    elif stage == "drafts":
        drafts()
    elif stage == "report":
        print(report())
    else:
        sys.exit(__doc__)
