"""Phase 3 - Evaluation harness: one command runs every eval question and writes
per-type metrics to a CSV (PRD "Evaluation").

Metrics per question type (single-doc, cross-doc, multi-hop, numerical) and overall:
  recall@k            share of gold source chapters that appear among the retrieved chunks
  all_gold_hit        share of questions where every gold chapter was retrieved
  correctness         LLM judge vs the official answer: 0 / 0.5 / 1
  citation_precision  share of (claim, cited chunk) pairs where the chunk supports the claim
  tokens, seconds     system cost and latency per question (judge calls excluded)

The Q&A collection is never loaded, so the official answers cannot leak into retrieval.
The judge model is fixed (config.JUDGE_MODEL) so scores stay comparable across runs.

Usage:
    python eval.py --system baseline                 # -> data/eval/runs/baseline-<time>/
    python eval.py --system baseline --limit 3       # smoke test
    python eval.py --system baseline --reviewed-only # only hand-reviewed questions
    python eval.py --rescore data/eval/runs/<run>    # recompute recall after editing gold_docs
    python eval.py --system agent --name phase4      # Phase 4 decomposition agent
    python eval.py --system agent --retrieval-only -k 12 --name phase4-k12   # recall only
    python eval.py --compare baseline phase4         # per-type deltas + Phase 4 pass check
    python eval.py --rejudge-citations baseline --all-rows   # citation judge only, all rows
    python eval.py --rejudge-correctness baseline --qids q08,q10   # after fixing official answers
"""
from __future__ import annotations

import argparse
import hashlib
import csv
import json
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import config
import llm
from eval_set import CATALOG, EVAL_DIR, EVAL_SET

RUNS_DIR = EVAL_DIR / "runs"
TYPES = ("single-doc", "cross-doc", "multi-hop", "numerical", "composed", "final-single", "final-composed", "wide")


def eval_set_path(run_dir: Path | None = None, override: Path | str | None = None) -> Path:
    """The eval set: --eval-set if given, else the one recorded in a run's config.json, else EVAL_SET."""
    if override:
        path = Path(override)
        path = path if path.is_absolute() or path.exists() else EVAL_DIR / path
        if not path.exists():
            raise SystemExit(f"eval set not found: {override}")
        return path
    cfg = Path(run_dir) / "config.json" if run_dir else None
    if cfg and cfg.exists():
        name = json.loads(cfg.read_text(encoding="utf-8")).get("eval_set")
        if name:
            return EVAL_DIR / name
    return EVAL_SET


def load_items(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

# Reason first, then score: asked for the score first, the judge committed to a number and then
# contradicted it in its own reason (q03, q26).
JUDGE_CORRECTNESS = """You grade answers to ICAI CA exam questions against the official answer.
Score 1 if the candidate reaches the same conclusion and covers the key points / final figures of the official answer.
Score 0.5 if it is partly right: correct approach or conclusion but missing key points, or a numerical answer with the right method but a wrong final figure.
Score 0 if it is wrong, mostly missing, or says it cannot answer.
Ignore citation tags and formatting. First write the reason: compare the candidate with the official answer point by point and figure by figure, naming what matches and what is missing or wrong. Then give the score that follows from that reason.
Return JSON with the keys in this order: {"reason": "<one to three sentences>", "score": 0 | 0.5 | 1}"""

JUDGE_SLOT = """You grade ONE part of an answer to a CA exam question that spans several frameworks (standards, laws, auditing standards).
You get the question, the name of one framework part, the official key for that part only, and the full candidate answer.
Score 1 if the candidate covers the key points of this part correctly. Score 0.5 if it covers this part only partly or with a material error. Score 0 if it leaves this part out, gets it wrong, or says it cannot answer.
Judge only this part: ignore whether the other parts are covered. Ignore citation tags and formatting. First write the reason: compare the candidate with the official key for this part point by point and figure by figure, naming what matches and what is missing or wrong. Then give the score that follows from that reason.
Return JSON with the keys in this order: {"reason": "<one to three sentences>", "score": 0 | 0.5 | 1}"""

JUDGE_CITATIONS = """You check citations in an answer to an exam question. For each numbered claim, decide whether the cited source text supports the claim: the claim follows from the source, possibly together with other cited sources for that same claim.
A claim that applies a definition, rule, classification or example from the source to the specific facts of the question IS supported when the source's rule covers the case (e.g. the source lists "salary paid to office staff" as an administrative overhead, and the claim says the general manager's salary is an administration cost). Mark a claim unsupported only when the source does not contain the rule or fact the claim relies on, or contradicts it. Ignore formatting (table rows, bullets) and arithmetic done on figures taken from the question.
Return JSON: {"verdicts": [{"claim": <claim number>, "source": <source number>, "supported": true | false}, ...]} with one entry per (claim, source) pair listed."""


# --------------------------------------------------------------------------
# systems under test
# --------------------------------------------------------------------------
def run_k(run_dir: Path) -> int:
    """Chunks per question of a saved run (8 before k was raised, and in configs without it)."""
    path = Path(run_dir) / "config.json"
    return int((json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}).get("k") or 8)


class SavedRetrieval:
    """Stands in for the Retriever when a run reuses another run's retrieved chunks:
    chunk text only, no BM25 / dense / reranker models (no GPU)."""
    def __init__(self, run_dir: Path):
        from index import load_chunks

        self.chunks = {c["chunk_id"]: c for c in load_chunks()}
        self.k, self.name = run_k(run_dir), run_dir.name
        rows = [json.loads(l) for l in (run_dir / "results.jsonl").open(encoding="utf-8")]
        items = {i["qid"]: i for i in load_items(eval_set_path(run_dir))}
        self.by_question = {items[r["qid"]]["question"]: r["retrieved"] for r in rows if r["qid"] in items}

    def retrieve(self, question: str, filters=None, k: int = config.FINAL_K, trace=None) -> list[dict]:
        if question not in self.by_question:
            raise KeyError("question not in the reused retrieval run")
        if k > self.k:
            raise SystemExit(f"--reuse-retrieval: {self.name} saved {self.k} chunks per question, this run needs {k}")
        return [self.chunks[c] for c in self.by_question[question][:k]]


def make_system(name: str, k: int = config.FINAL_K, retrieval_only: bool = False,
                reuse_retrieval: Path | None = None):
    if reuse_retrieval:
        if name != "baseline" or retrieval_only:
            raise SystemExit("--reuse-retrieval is for the baseline answers only")
        if config.ANSWER_PROMPT == "v4":
            raise SystemExit("--reuse-retrieval has no index to find v4's method templates in")
        from answer import answer

        retriever = SavedRetrieval(reuse_retrieval)
        return (lambda q: answer(q, None, k, retriever)), retriever

    from retrieve import Retriever

    retriever = Retriever(("study",))           # never the Q&A collection
    if name == "baseline":
        from answer import answer

        if retrieval_only:
            return (lambda q: {"retrieved": [c["chunk_id"] for c in retriever.retrieve(q, None, k)],
                               "answer": None, "raw_answer": None, "sources_sent": None,
                               "trace": {}, "tokens": 0, "seconds": 0.0}), retriever
        return (lambda q: answer(q, None, k, retriever)), retriever
    if name in ("agent", "phase5", "phase6"):
        from agent import run as agent_run      # Phase 4; phase5 adds the sufficiency loop; phase6 the router

        loop, routed = name in ("phase5", "phase6"), name == "phase6"
        return (lambda q: agent_run(q, retriever, k, answer=not retrieval_only, loop=loop, routed=routed)), retriever
    raise ValueError(name)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def chapter_key(meta: dict) -> tuple:
    """Gold-matching key: the chapter, and the unit when the doc has one (AA ch5 U1 != U4)."""
    return (meta["level"], meta["subject"], meta.get("part") or "", str(meta["chapter"]),
            str(meta.get("unit") or ""))


def retrieval_recall(gold_docs: list, retrieved: list[str], catalog: dict,
                     chunks_meta: dict) -> tuple[float, bool]:
    """Chapter-level recall. A gold slot is a doc id, or a list of doc ids that hold the
    same rule equally well (alternative gold): the slot is hit if any of them is retrieved."""
    slots = {frozenset(chapter_key(catalog[d]) for d in ([g] if isinstance(g, str) else g) if d in catalog)
             for g in gold_docs}
    slots.discard(frozenset())
    got = {chapter_key(chunks_meta[c]) for c in retrieved if c in chunks_meta}
    if not slots:
        return 0.0, False
    hit = sum(bool(slot & got) for slot in slots)
    return hit / len(slots), hit == len(slots)


def judge_correctness(item: dict, answer_text: str) -> dict:
    if item.get("key_slots"):
        return judge_slots(item, answer_text)
    user = (f"Question:\n{item['question']}\n\nOfficial answer:\n{item['official_answer']}"
            f"\n\nCandidate answer:\n{answer_text}")
    resp = llm.chat([{"role": "system", "content": JUDGE_CORRECTNESS}, {"role": "user", "content": user}],
                    model=config.JUDGE_MODEL, json_mode=True, reasoning_effort=config.JUDGE_REASONING_EFFORT, max_tokens=1000,
                    role="judge")
    out = _judge_json(resp)
    if out is None:
        return {"score": None, "reason": JUDGE_MISSING, "judge_missing": True}
    score = float(out.get("score", 0))
    return {"score": score if score in (0.0, 0.5, 1.0) else 0.0, "reason": out.get("reason", "")}


JUDGE_MISSING = "judge failed twice (cut or malformed JSON): score missing"


def _judge_json(resp: dict) -> dict | None:
    """The judge's JSON object, or None when it failed (cut / malformed after the retry): the
    score then counts as missing, excluded from the means and counted. Same for every system."""
    if resp.get("json_failed"):
        return None
    try:
        out = json.loads(resp["text"])
    except (ValueError, TypeError):
        return None
    return out if isinstance(out, dict) else None


def judge_slots(item: dict, answer_text: str) -> dict:
    """Wide questions: the key is split by framework slot; each part is judged 0 / 0.5 / 1 against
    the full candidate answer (not truncated) and the scores are averaged."""
    slots = []
    for part in item["key_slots"]:
        user = (f"Question:\n{item['question']}\n\nPart to grade: {part['slot']}\n\n"
                f"Official key for this part:\n{part['key']}\n\nCandidate answer (full):\n{answer_text or ''}")
        resp = llm.chat([{"role": "system", "content": JUDGE_SLOT}, {"role": "user", "content": user}],
                        model=config.JUDGE_MODEL, json_mode=True, reasoning_effort=config.JUDGE_REASONING_EFFORT,
                        max_tokens=1000, role="judge")
        out = _judge_json(resp)
        if out is None:                       # missing slot: left out of the average
            slots.append({"slot": part["slot"], "score": None, "reason": JUDGE_MISSING})
            continue
        score = float(out.get("score", 0))
        slots.append({"slot": part["slot"], "score": score if score in (0.0, 0.5, 1.0) else 0.0,
                      "reason": out.get("reason", "")})
    scored = [x["score"] for x in slots if x["score"] is not None]
    return {"score": round(sum(scored) / len(scored), 3) if scored else None,
            "reason": "; ".join(f"{x['slot']} {'missing' if x['score'] is None else format(x['score'], 'g')}"
                                for x in slots),
            "slots": slots, "judge_missing": len(scored) < len(slots)}


def gold_slot_hits(gold_docs: list, retrieved: list[str], catalog: dict, chunks_meta: dict) -> list[bool]:
    """Per gold slot (in eval-set order): is any of its chapters among the retrieved chunks?"""
    got = {chapter_key(chunks_meta[c]) for c in retrieved if c in chunks_meta}
    return [bool({chapter_key(catalog[d]) for d in ([g] if isinstance(g, str) else g) if d in catalog} & got)
            for g in gold_docs]


_CLAIM_RE = re.compile(r"[^.\n!?]*?(?:\[\d{1,2}\])+[^\[\n]*?(?=[.\n!?]|$)")


def citation_pairs(raw_answer: str) -> list[tuple[str, list[int]]]:
    """Split the raw answer (with [n] markers) into claims and the sources each cites."""
    claims = []
    # "... direction. [1]" -> "... direction [1]." so a trailing marker stays with its sentence
    raw_answer = re.sub(r"([.!?])((?:\s*\[\d{1,2}\])+)", r"\2\1", raw_answer)
    # A table row is one claim (its cells are split at "e.g." etc. otherwise, and the
    # trailing "| [1] |" source cell would be dropped); prose is split into sentences.
    pieces = []
    for line in raw_answer.split("\n"):
        if line.lstrip().startswith("|"):
            pieces.append(line)
        else:
            pieces += re.split(r"(?<=[.!?])\s+", line)
    for sent in pieces:
        nums = [int(n) for n in re.findall(r"\[(\d{1,2})\]", sent)]
        text = re.sub(r"\[\d{1,2}\]", "", sent).strip()
        if nums and len(text) > 15:
            claims.append((text, sorted(set(nums))))
    return claims


def parse_verdicts(verdicts) -> dict[tuple[int, int], bool]:
    """(claim, source) -> supported. Tolerates "source": [1, 2] and numbers given as strings."""
    def ints(x):
        vals = x if isinstance(x, list) else [x]
        return [int(m) for v in vals for m in re.findall(r"\d+", str(v))]

    got: dict[tuple[int, int], bool] = {}
    for v in verdicts if isinstance(verdicts, list) else []:
        if not isinstance(v, dict) or "claim" not in v or "source" not in v:
            continue
        for c in ints(v["claim"]):
            for s in ints(v["source"]):
                got[(c, s)] = bool(v.get("supported"))
    return got


def judge_citations(raw_answer: str, sources: list[dict]) -> dict:
    claims = citation_pairs(raw_answer)
    claims = [(t, [n for n in ns if 1 <= n <= len(sources)]) for t, ns in claims]
    claims = [(t, ns) for t, ns in claims if ns]
    if not claims:
        return {"pairs": 0, "supported": 0, "precision": None}
    used = sorted({n for _, ns in claims for n in ns})
    src_txt = "\n\n".join(f"Source [{n}]:\n{sources[n - 1]['text']}" for n in used)
    claim_txt = "\n".join(f"Claim {i}: {t}  (cites: {', '.join(map(str, ns))})"
                          for i, (t, ns) in enumerate(claims, 1))
    resp = llm.chat([{"role": "system", "content": JUDGE_CITATIONS},
                     {"role": "user", "content": f"{src_txt}\n\n===\n\n{claim_txt}"}],
                    model=config.JUDGE_MODEL, json_mode=True, reasoning_effort=config.JUDGE_REASONING_EFFORT, max_tokens=3000,
                    role="judge")
    out = _judge_json(resp)
    if out is None:                           # missing: 0 pairs, so it leaves the precision out
        return {"pairs": 0, "supported": 0, "precision": None, "verdicts": None, "judge_missing": True}
    verdicts = out.get("verdicts", [])
    expected = {(i, n) for i, (_, ns) in enumerate(claims, 1) for n in ns}
    got = parse_verdicts(verdicts)
    supported = sum(1 for p in expected if got.get(p, False))
    return {"pairs": len(expected), "supported": supported, "precision": supported / len(expected),
            "verdicts": [{"claim": t, "source": n, "supported": got.get((i, n), False)}
                         for i, (t, ns) in enumerate(claims, 1) for n in ns]}


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def summarize(rows: list[dict]) -> list[dict]:
    """Per-type and overall metrics, for all questions and excluding Act-mismatch ones."""
    out = []
    for subset, keep in (("all", lambda r: True),
                         ("excl_act_mismatch", lambda r: not r.get("act_mismatch"))):
        groups = defaultdict(list)
        for r in filter(keep, rows):
            groups[r["type"]].append(r)
            groups["overall"].append(r)
        for t in (*TYPES, "overall"):
            rs = groups.get(t, [])
            if not rs:
                continue
            cites = [r for r in rs if r["citation_pairs"]]
            judged = [r for r in rs if r.get("correctness") is not None]
            planned = [r for r in rs if "plan_fallback" in (r.get("trace") or {})]
            looped = [r for r in rs if "n_checks" in (r.get("trace") or {})]
            grounded = [r for r in rs if "ungrounded_refs" in (r.get("trace") or {})]
            out.append({
                "subset": subset, "type": t, "n": len(rs),
                "recall_at_k": round(sum(r["recall"] for r in rs) / len(rs), 3),
                "all_gold_hit": round(sum(r["all_gold_hit"] for r in rs) / len(rs), 3),
                "correctness": (round(sum(r["correctness"] for r in judged) / len(judged), 3)
                                if judged else None),
                "citation_precision": round(sum(r["citation_supported"] for r in cites)
                                            / max(1, sum(r["citation_pairs"] for r in cites)), 3),
                "tokens_per_q": round(sum(r["tokens"] for r in rs) / len(rs)),
                "seconds_per_q": round(sum(r["seconds"] for r in rs) / len(rs), 1),
                "cost_per_q": (round(sum(r.get("cost_usd") or 0 for r in rs) / len(rs), 5)
                               if any(r.get("cost_usd") for r in rs) else None),
                "truncation_retries": sum(bool((r.get("trace") or {}).get("retried_truncated")) for r in rs),
                "answers_truncated": sum(bool((r.get("trace") or {}).get("answer_truncated")) for r in rs),
                "judge_missing_correctness": sum(bool((r.get("judge_missing") or {}).get("correctness")) for r in rs),
                "judge_missing_citations": sum(bool((r.get("judge_missing") or {}).get("citations")) for r in rs),
                "plan_fallback_rate": (round(sum(r["trace"]["plan_fallback"] for r in planned)
                                             / len(planned), 3) if planned else None),
                "sub_questions_per_q": (round(sum(r["trace"]["n_sub_questions"] for r in planned)
                                              / len(planned), 2) if planned else None),
                "ungrounded_refs_per_q": (round(sum(len(r["trace"]["ungrounded_refs"]) for r in grounded)
                                                / len(grounded), 2) if grounded else None),
                "checks_per_q": (round(sum(r["trace"]["n_checks"] for r in looped) / len(looped), 2)
                                 if looped else None),
                "expansion_hops_per_q": (round(sum(r["trace"]["n_expansion_hops"] for r in looped)
                                               / len(looped), 2) if looped else None),
            })
    return out


def run_config(system: str, k: int = config.FINAL_K, retrieval_only: bool = False,
               reuse_retrieval: Path | None = None, eval_set: Path | None = None) -> dict:
    """Settings that must not change within a run (checked when a run is resumed).
    eval_set is recorded only when it is not the default set, so older runs resume unchanged."""
    cfg = _base_config(system)
    if eval_set and Path(eval_set).resolve() != EVAL_SET.resolve():
        if Path(eval_set).resolve().parent != EVAL_DIR.resolve():
            raise SystemExit(f"--eval-set must be a file in {EVAL_DIR}")
        cfg["eval_set"] = Path(eval_set).name
        if any(i.get("key_slots") for i in load_items(Path(eval_set))):
            cfg["slot_judge"] = hashlib.sha1(JUDGE_SLOT.encode()).hexdigest()[:10]
    if reuse_retrieval:
        cfg["reuse_retrieval"] = Path(reuse_retrieval).name
    if k != config.FINAL_K:
        cfg["k"] = k
    if retrieval_only:
        cfg["retrieval_only"] = True
    return cfg


def roles(system: str) -> dict:
    """Provider and model for every LLM role this system uses."""
    from llm import provider_of

    used = {"answer": config.LLM_MODEL, "judge": config.JUDGE_MODEL}
    if system in ("agent", "phase5", "phase6"):
        used["planner"] = config.PLANNER_MODEL
        if config.HARD_LLM_MODEL != config.LLM_MODEL:
            used["answer_hard"] = config.HARD_LLM_MODEL
    if system in ("phase5", "phase6"):
        used["sufficiency"] = config.SUFFICIENCY_MODEL
    if system == "phase6":
        used["wide_map"] = config.WIDE_MAP_MODEL
    from llm import upstream_host

    out = {}
    for role, m in used.items():
        out[role] = {"provider": provider_of(m), "model": m}
        if upstream_host(m):
            out[role]["host"] = upstream_host(m)
    return out


def answer_model(cfg: dict) -> str:
    """Answer model of a saved run config (older configs only have "llm")."""
    return (cfg.get("roles") or {}).get("answer", {}).get("model") or cfg.get("llm")


def _base_config(system: str) -> dict:
    from llm import provider_of

    cfg = {"system": system, "roles": roles(system), "llm": config.LLM_MODEL, "reasoning_effort": config.REASONING_EFFORT,
            "judge": config.JUDGE_MODEL, "judge_reasoning_effort": config.JUDGE_REASONING_EFFORT,
            "embed": config.EMBED_MODEL_HUB, "rerank": config.RERANK_MODEL_HUB, "k": config.FINAL_K,
            "rerank_max_length": config.RERANK_MAX_LENGTH,
            "prompt_token_budget": ({"sources": config.HAIKU_SOURCE_TOKEN_BUDGET}
                                    if provider_of(config.LLM_MODEL) == "anthropic"
                                    else config.PROMPT_TOKEN_BUDGET),
            "judge_text": "full",       # answers and sources used to be cut at 6000 / 3500 characters
            "judge_prompts": hashlib.sha1((JUDGE_CORRECTNESS + JUDGE_CITATIONS).encode()).hexdigest()[:10]}
    if system in ("agent", "phase5", "phase6"):
        import agent
        cfg["sub_slots"] = agent.SUB_SLOTS       # the other k - sub_slots come from the original question
    if system == "phase5":
        import agent
        cfg["agent_prompts"] = hashlib.sha1((agent.PLANNER + agent.SUFFICIENCY).encode()).hexdigest()[:10]
        cfg["max_hops"] = agent.MAX_HOPS
        cfg["loop"] = agent.LOOP_CONFIG
    if system == "phase6":
        import agent
        import wide
        cfg["agent_prompts"] = hashlib.sha1((agent.PLANNER + agent.SUFFICIENCY).encode()).hexdigest()[:10]
        cfg["router"] = {"prompt": hashlib.sha1(agent.ROUTE.encode()).hexdigest()[:10],
                         "reasoning_effort": config.ROUTER_REASONING_EFFORT,
                         "max_tokens": config.ROUTER_MAX_TOKENS, "narrow": "baseline"}
        cfg["wide_prompts"] = hashlib.sha1((wide.MAP + wide.REDUCE).encode()).hexdigest()[:10]
        cfg["max_hops"] = agent.MAX_HOPS
        cfg["loop"] = agent.LOOP_CONFIG
        cfg["wide"] = {"max_docs": config.WIDE_MAX_DOCS, "chunks_per_doc": config.WIDE_CHUNKS_PER_DOC,
                       "map_concurrency": config.WIDE_MAP_CONCURRENCY, "max_concepts": config.WIDE_MAX_CONCEPTS}
    if any(r["provider"] == "anthropic" for r in cfg["roles"].values()):     # only Haiku runs get this key
        cfg["haiku"] = {"thinking": "disabled", "role_max_tokens": config.HAIKU_ROLE_MAX_TOKENS,
                        "retry_roles": list(config.HAIKU_RETRY_ROLES),
                        "retry_max_tokens": config.HAIKU_RETRY_MAX_TOKENS,
                        "spend_cap_usd": config.HAIKU_SPEND_CAP_USD,
                        "keep_truncated_roles": list(config.HAIKU_KEEP_TRUNCATED_ROLES),
                        "json_roles_retry_2x_then_fallback": list(config.HAIKU_JSON_ROLES)}
        if config.HAIKU_ANSWER_THINKING:
            cfg["haiku"]["answer_thinking"] = {"type": "adaptive", "effort": config.HAIKU_THINKING_EFFORT,
                                               "max_tokens": config.HAIKU_THINKING_ANSWER_MAX_TOKENS,
                                               "retry_max_tokens": config.HAIKU_THINKING_RETRY_MAX_TOKENS}
        if system in ("agent", "phase5", "phase6") and provider_of(config.PLANNER_MODEL) == "anthropic":
            import agent
            cfg["haiku"]["plan_schema"] = hashlib.sha1(
                json.dumps(agent.PLAN_SCHEMA, sort_keys=True).encode()).hexdigest()[:10]
    if config.ANSWER_PROMPT != "v1":                  # v1 runs do not have this key
        import answer
        cfg["answer_prompt"] = {"version": config.ANSWER_PROMPT,
                                "hash": hashlib.sha1(answer.SYSTEM.encode()).hexdigest()[:10]}
    if config.ANSWER_PROMPT == "v4":
        import templates
        cfg["answer_step"] = {"calculator": True, "templates": templates.N_TEMPLATES,
                              "template_max_tokens": templates.MAX_TEMPLATE_TOKENS,
                              "template_min_figures": templates.MIN_FIGURES,
                              "checklist": system in ("agent", "phase5", "phase6")}
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="baseline", choices=["baseline", "agent", "phase5", "phase6"],
                    help="phase6 = phase5 + router: wide questions take the map-reduce path (wide.py)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--eval-set", type=Path, metavar="FILE",
                    help=f"questions file in {EVAL_DIR} (default {EVAL_SET.name}), e.g. eval_set_final.jsonl")
    ap.add_argument("--reviewed-only", action="store_true")
    ap.add_argument("--only-qids", help="comma-separated qids: run just these questions of the set "
                                        "(e.g. phase6 on the questions its router sends to wide)")
    ap.add_argument("--name", help="run folder name (default: <system>-<timestamp>); "
                                   "an existing folder is resumed")
    ap.add_argument("--rescore", help="run folder: recompute recall with the current gold, no LLM calls")
    ap.add_argument("-k", type=int, default=config.FINAL_K, help="chunks per question (default FINAL_K)")
    ap.add_argument("--reuse-retrieval", type=Path,
                    help="baseline only: take each question's chunks from this run folder instead of "
                         "retrieving (retrieval is LLM-independent; no GPU)")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="retrieve only: recall without answer or judge calls (agent still plans)")
    ap.add_argument("--rejudge-citations", metavar="RUN_DIR",
                    help="re-run only the citation judge on saved raw answers (no answer calls)")
    ap.add_argument("--all-rows", action="store_true",
                    help="with --rejudge-citations: re-judge every row, not only changed pairings")
    ap.add_argument("--rejudge-correctness", metavar="RUN_DIR",
                    help="re-judge correctness of saved answers against the current official answers (with --qids)")
    ap.add_argument("--qids", help="comma-separated qids for --rejudge-correctness, or all")
    ap.add_argument("--rejudge-all", metavar="RUN_DIR",
                    help="re-judge correctness + citations of every row with the current judge; resumable")
    ap.add_argument("--derive-phase4", nargs=2, metavar=("PHASE5_RUN", "NEW_RUN"),
                    help="write a retrieval-only Phase 4 run from a phase5 run's pre-loop retrieval "
                         "(same plan, no LLM calls)")
    ap.add_argument("--compare", nargs=2, metavar=("BASE_RUN", "NEW_RUN"),
                    help="per-type deltas between two run folders (names under data/eval/runs)")
    args = ap.parse_args()
    if args.rescore:
        rescore(Path(args.rescore))
        return
    if args.compare:
        compare(*args.compare)
        return
    if args.derive_phase4:
        derive_phase4(*args.derive_phase4)
        return
    if args.rejudge_all:
        rejudge_all(Path(args.rejudge_all))
        return
    if args.rejudge_correctness:
        rejudge_correctness(Path(args.rejudge_correctness), (args.qids or "").split(","))
        return
    if args.rejudge_citations:
        rejudge_citations(Path(args.rejudge_citations), everything=args.all_rows)
        return

    set_path = eval_set_path(override=args.eval_set)
    items = load_items(set_path)
    if args.reviewed_only:
        items = [i for i in items if i.get("reviewed")]
    items = items[: args.limit] if args.limit else items
    only = sorted({q.strip() for q in (args.only_qids or "").split(",") if q.strip()})
    if only:
        unknown = set(only) - {i["qid"] for i in items}
        if unknown:
            raise SystemExit(f"--only-qids not in {set_path.name}: {sorted(unknown)}")
        items = [i for i in items if i["qid"] in only]
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    run_dir = RUNS_DIR / (args.name or f"{args.system}-{datetime.now():%Y%m%d-%H%M}")
    run_dir.mkdir(parents=True, exist_ok=True)

    # Checkpointing: results.jsonl is appended one question at a time; a rerun with the
    # same --name skips finished questions, but only if the run settings are unchanged.
    cfg_path, results_path = run_dir / "config.json", run_dir / "results.jsonl"
    cfg = run_config(args.system, args.k, args.retrieval_only, args.reuse_retrieval, set_path)
    if only:
        cfg["only_qids"] = only
    if cfg_path.exists():
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        changed = {k: (saved.get(k), v) for k, v in cfg.items() if saved.get(k) != v}
        if changed:
            raise SystemExit(f"Refusing to resume {run_dir}: settings changed {changed}. "
                             f"Use a new --name.")
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    rows = [json.loads(l) for l in results_path.open(encoding="utf-8")] if results_path.exists() else []
    done = {r["qid"] for r in rows}
    todo = [i for i in items if i["qid"] not in done]
    unreviewed = sum(not i.get("reviewed") for i in items)
    print(f"{len(items)} questions ({unreviewed} with unreviewed gold, "
          f"{sum(bool(i.get('act_mismatch')) for i in items)} Act-mismatch); "
          f"{len(done)} already done, {len(todo)} to run -> {run_dir}")

    if todo:
        system, retriever = make_system(args.system, args.k, args.retrieval_only, args.reuse_retrieval)
        chunks_meta = retriever.chunks           # reuse: no second copy of the chunk data
        with results_path.open("a", encoding="utf-8") as f:
            for n, item in enumerate(todo, len(done) + 1):
                t0, c0 = time.time(), llm.COST_USD
                try:
                    res = system(item["question"])
                    sources = [chunks_meta[c] for c in res.get("sources_sent") or res["retrieved"]]
                    recall, all_hit = retrieval_recall(item["gold_docs"], res["retrieved"],
                                                       catalog, chunks_meta)
                    if args.retrieval_only:
                        corr = {"score": None, "reason": "retrieval-only run"}
                        cit = {"pairs": 0, "supported": 0, "precision": None, "verdicts": []}
                    else:
                        corr = judge_correctness(item, res["answer"])
                        cit = judge_citations(res["raw_answer"], res.get("sources") or sources)
                except Exception as exc:     # e.g. daily request limit: stop, resume later
                    print(f"\n[stopped] {item['qid']}: {type(exc).__name__}: {str(exc)[:300]}\n"
                          f"{len(rows)} questions saved. Resume with: "
                          f"python eval.py --system {args.system} --name {run_dir.name}")
                    break
                row = {
                    "qid": item["qid"], "type": item["type"], "id": item["id"],
                    "reviewed": item.get("reviewed", False),
                    "act_mismatch": bool(item.get("act_mismatch")),
                    "recall": recall, "all_gold_hit": all_hit,
                    "gold_slots_hit": gold_slot_hits(item["gold_docs"], res["retrieved"], catalog, chunks_meta),
                    "n_retrieved": len(res["retrieved"]),
                    "correctness": corr["score"], "correctness_reason": corr["reason"],
                    "correctness_slots": corr.get("slots"),
                    "citation_pairs": cit["pairs"], "citation_supported": cit["supported"],
                    "tokens": res["tokens"], "seconds": res["seconds"],
                    "seconds_with_judge": round(time.time() - t0, 1),
                    "cost_usd": round(llm.COST_USD - c0, 6) if llm.COST_USD > c0 else None,
                    "retrieved": res["retrieved"], "gold_docs": item["gold_docs"],
                    "answer": res["answer"], "raw_answer": res.get("raw_answer"),
                    "sources_sent": res.get("sources_sent"),
                    "citation_verdicts": cit.get("verdicts"), "trace": res.get("trace"),
                    "judge_missing": {"correctness": bool(corr.get("judge_missing")),
                                      "citations": bool(cit.get("judge_missing"))},
                    "judge_model": None if args.retrieval_only else config.JUDGE_MODEL,
                }
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{n}/{len(items)}] {item['qid']} {item['type']:10s} recall {recall:.2f} "
                      f"correct {corr['score']} cites {cit['supported']}/{cit['pairs']} "
                      f"({res['seconds']}s, {time.time() - t0:.0f}s with judge)")

    if rows:
        write_metrics(run_dir, rows)
    if len(rows) < len(items):
        print(f"incomplete: {len(rows)}/{len(items)} questions")


def write_metrics(run_dir: Path, rows: list[dict]) -> list[dict]:
    summary = summarize(rows)
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\nmetrics -> {run_dir / 'metrics.csv'}")
    for s in summary:
        print("  " + "  ".join(f"{k}={v}" for k, v in s.items()))
    return summary


def rescore(run_dir: Path) -> None:
    """Recompute retrieval recall from saved results using the current gold_docs and tags."""
    gold = {i["qid"]: i for i in load_items(eval_set_path(run_dir))}
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    chunks_meta = {c["chunk_id"]: c for c in _load_chunk_meta()}
    rows = [json.loads(l) for l in (run_dir / "results.jsonl").open(encoding="utf-8")]
    for r in rows:
        item = gold[r["qid"]]
        r["type"], r["gold_docs"], r["reviewed"] = item["type"], item["gold_docs"], item.get("reviewed", False)
        r["act_mismatch"] = bool(item.get("act_mismatch"))
        r["recall"], r["all_gold_hit"] = retrieval_recall(item["gold_docs"], r["retrieved"], catalog, chunks_meta)
        r["gold_slots_hit"] = gold_slot_hits(item["gold_docs"], r["retrieved"], catalog, chunks_meta)
        if r.get("raw_answer"):                  # Phase 6 grounding check: regex only, no LLM
            from answer import assumed_rules, ungrounded_references
            sent = [chunks_meta[c] for c in r.get("sources_sent") or r["retrieved"]]
            r["trace"] = {**(r.get("trace") or {}), "ungrounded_refs":
                          ungrounded_references(r["raw_answer"], sent) + assumed_rules(r["raw_answer"], sent, item["question"])}
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"rescored {len(rows)} questions ({sum(r['reviewed'] for r in rows)} with reviewed gold)")
    write_metrics(run_dir, rows)


def rejudge_citations(run_dir: Path, everything: bool = False) -> None:
    """Re-score citations from saved raw_answer + sources_sent with the current judge.
    By default only rows whose claim/source pairs changed under the current pairing."""
    run_dir = run_dir if run_dir.is_dir() else RUNS_DIR / run_dir
    chunks_meta = {c["chunk_id"]: c for c in _load_chunk_meta()}
    path = run_dir / "results.jsonl"
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    for r in rows:
        if not r.get("raw_answer"):
            print(f"  {r['qid']}: no raw_answer saved, skipped")
            continue
        sources = [chunks_meta[c] for c in r.get("sources_sent") or r["retrieved"]]
        pairs = sum(len([n for n in ns if 1 <= n <= len(sources)])
                    for _, ns in citation_pairs(r["raw_answer"]))
        if pairs == r["citation_pairs"] and not everything:
            continue                            # pairing unchanged: keep the saved verdicts
        cit = judge_citations(r["raw_answer"], sources)
        r["judge_model_citations"] = config.JUDGE_MODEL
        print(f"  {r['qid']}: cites {r['citation_supported']}/{r['citation_pairs']} -> "
              f"{cit['supported']}/{cit['pairs']}")
        r["citation_pairs"], r["citation_supported"] = cit["pairs"], cit["supported"]
        r["citation_verdicts"] = cit.get("verdicts")
        tmp = path.with_suffix(".tmp")          # rewrite after every row: safe to interrupt
        tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
        tmp.replace(path)
    write_metrics(run_dir, rows)


def rejudge_correctness(run_dir: Path, qids: list[str]) -> None:
    """Re-judge correctness of saved answers against the current official answers
    (after an official answer is corrected). Answers and retrieval are not re-run."""
    run_dir = run_dir if run_dir.is_dir() else RUNS_DIR / run_dir
    gold = {i["qid"]: i for i in load_items(eval_set_path(run_dir))}
    path = run_dir / "results.jsonl"
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    for r in rows:
        if (qids != ["all"] and r["qid"] not in qids) or not r.get("answer"):
            continue
        corr = judge_correctness(gold[r["qid"]], r["answer"])
        r["judge_model_correctness"] = config.JUDGE_MODEL
        print(f"  {r['qid']}: correct {r['correctness']} -> {corr['score']}  ({corr['reason'][:100]})")
        r["correctness"], r["correctness_reason"] = corr["score"], corr["reason"]
        r["correctness_slots"] = corr.get("slots")
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
        tmp.replace(path)
    write_metrics(run_dir, rows)


def rejudge_all(run_dir: Path) -> None:
    """Re-judge correctness and citations of every saved row with the current JUDGE_MODEL.
    Rows record their judge, so an interrupted re-judge resumes where it stopped; the run's
    config switches to the new judge only when every answered row has been re-judged."""
    run_dir = run_dir if run_dir.is_dir() else RUNS_DIR / run_dir
    path = run_dir / "results.jsonl"
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    todo_c = [r["qid"] for r in rows if r.get("answer") and r.get("judge_model_correctness") != config.JUDGE_MODEL
              and r.get("judge_model") != config.JUDGE_MODEL]
    print(f"{run_dir.name}: correctness to re-judge {len(todo_c)}")
    if todo_c:
        rejudge_correctness(run_dir, todo_c)
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    if any(r.get("raw_answer") and r.get("judge_model_citations") != config.JUDGE_MODEL
           and r.get("judge_model") != config.JUDGE_MODEL for r in rows):
        _rejudge_citations_not_by(run_dir, config.JUDGE_MODEL)
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    stale = [r["qid"] for r in rows if r.get("answer") and r.get("judge_model") != config.JUDGE_MODEL and
             (r.get("judge_model_correctness") != config.JUDGE_MODEL or
              (r.get("raw_answer") and r.get("judge_model_citations") != config.JUDGE_MODEL))]
    if stale:
        print(f"not finished: {stale} still use the old judge; run again to resume")
        return
    for r in rows:
        if r.get("answer"):
            r["judge_model"] = config.JUDGE_MODEL
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    old = {k: cfg.get(k) for k in ("judge", "judge_reasoning_effort", "judge_prompts")}
    cfg.update({"judge": config.JUDGE_MODEL, "judge_reasoning_effort": config.JUDGE_REASONING_EFFORT,
                "judge_prompts": _base_config(cfg["system"])["judge_prompts"], "roles": roles(cfg["system"]),
                "rejudged_from": old})
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"all rows re-judged with {config.JUDGE_MODEL}; config updated (old judge kept under rejudged_from)")


def _rejudge_citations_not_by(run_dir: Path, judge: str) -> None:
    chunks_meta = {c["chunk_id"]: c for c in _load_chunk_meta()}
    path = run_dir / "results.jsonl"
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    for r in rows:
        if not r.get("raw_answer") or r.get("judge_model_citations") == judge or r.get("judge_model") == judge:
            continue
        sources = [chunks_meta[c] for c in r.get("sources_sent") or r["retrieved"]]
        cit = judge_citations(r["raw_answer"], sources)
        print(f"  {r['qid']}: cites {r['citation_supported']}/{r['citation_pairs']} -> {cit['supported']}/{cit['pairs']}")
        r["citation_pairs"], r["citation_supported"] = cit["pairs"], cit["supported"]
        r["citation_verdicts"], r["judge_model_citations"] = cit.get("verdicts"), judge
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
        tmp.replace(path)
    write_metrics(run_dir, rows)


MAX_SINGLE_DOC_REGRESSIONS = 1   # Phase 4 guard: single-doc questions allowed to lose a gold doc


def phase4_verdict(composed: dict, cross: dict, single: dict) -> str:
    """Phase 4 passes if composed recall goes up, the real cross-doc questions show no net
    regression (as many or more improved as regressed, read as a list), and at most
    MAX_SINGLE_DOC_REGRESSIONS single-doc questions lose a gold doc."""
    up, down, lost = cross["improved"], cross["regressed"], single["regressed"]
    ok = ((composed["recall_at_k_delta"] or 0) > 0 and len(up) >= len(down)
          and len(lost) <= MAX_SINGLE_DOC_REGRESSIONS)
    return (f"\nPhase 4 check: composed recall {composed['recall_at_k_delta']:+} (must be > 0); "
            f"cross-doc improved {up}, regressed {down} (no net regression); "
            f"single-doc questions that lost a gold doc: {len(lost)} {lost} "
            f"(at most {MAX_SINGLE_DOC_REGRESSIONS}) -> {'PASS' if ok else 'FAIL'}")


def compare(base: str, new: str) -> list[dict]:
    """Per-type metric deltas (new - base) on the questions both runs answered."""
    def load(name):
        path = Path(name) if Path(name).is_dir() else RUNS_DIR / name
        return path, {r["qid"]: r for r in (json.loads(l) for l in (path / "results.jsonl").open(encoding="utf-8"))}

    (base_dir, a), (new_dir, b) = load(base), load(new)
    ma, mb = (answer_model(json.loads((d / "config.json").read_text(encoding="utf-8"))) for d in (base_dir, new_dir))
    if ma != mb:
        raise SystemExit(f"Refusing to compare: answer model differs ({base}: {ma}, {new}: {mb}).")
    if run_k(base_dir) != run_k(new_dir):
        raise SystemExit(f"Refusing to compare: chunks per question differ ({base}: {run_k(base_dir)}, "
                         f"{new}: {run_k(new_dir)}).")
    common = sorted(set(a) & set(b))
    sa = {(s["subset"], s["type"]): s for s in summarize([a[q] for q in common])}
    sb = {(s["subset"], s["type"]): s for s in summarize([b[q] for q in common])}
    rows = []
    for key in sb:
        if key not in sa:
            continue
        row = {"subset": key[0], "type": key[1], "n": sb[key]["n"]}
        for m in ("recall_at_k", "all_gold_hit", "correctness", "citation_precision", "tokens_per_q"):
            x, y = sa[key].get(m), sb[key].get(m)
            row[f"{m}_base"], row[f"{m}_new"] = x, y
            row[f"{m}_delta"] = round(y - x, 3) if x is not None and y is not None else None
        row["plan_fallback_rate"] = sb[key].get("plan_fallback_rate")
        row["truncation_retries_base"] = sa[key].get("truncation_retries")
        row["truncation_retries_new"] = sb[key].get("truncation_retries")
        qs = [q for q in common if key[1] in ("overall", a[q]["type"])
              and (key[0] == "all" or not a[q].get("act_mismatch"))]
        row["improved"] = sorted(q for q in qs if b[q]["recall"] > a[q]["recall"])
        row["regressed"] = sorted(q for q in qs if b[q]["recall"] < a[q]["recall"])
        rows.append(row)
    with (new_dir / f"compare_vs_{Path(base).name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(common)} common questions ({len(a)} in {base}, {len(b)} in {new})")
    for r in rows:
        print(f"  {r['subset']:17s} {r['type']:10s} n={r['n']:2d}  recall {r['recall_at_k_base']} -> "
              f"{r['recall_at_k_new']} ({r['recall_at_k_delta']:+})  all_gold {r['all_gold_hit_delta']:+}  "
              f"correct {r['correctness_delta']}  cites {r['citation_precision_delta']}  "
              f"fallback {r['plan_fallback_rate']}  retries {r['truncation_retries_base']}/{r['truncation_retries_new']}  "
              f"up {len(r['improved'])} {r['improved']}  down {len(r['regressed'])} {r['regressed']}")
    by = {(r["subset"], r["type"]): r for r in rows}
    composed, cross, single = (by.get(("all", t)) for t in ("composed", "cross-doc", "single-doc"))
    if composed and cross and single:
        print(phase4_verdict(composed, cross, single))
    return rows


def derive_phase4(src: str, dst: str) -> None:
    """Phase 4 recall from a phase5 run: its retrieval before the sufficiency loop (the same
    planner output), so phase4 vs phase5 isolates what the loop adds."""
    src_dir = Path(src) if Path(src).is_dir() else RUNS_DIR / src
    dst_dir = Path(dst) if Path(dst).is_dir() else RUNS_DIR / dst
    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg.update({"system": "agent", "derived_from": src_dir.name, "retrieval_only": True})
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    rows = []
    for r in (json.loads(l) for l in (src_dir / "results.jsonl").open(encoding="utf-8")):
        tr = dict(r.get("trace") or {})
        if "phase4_retrieved" not in tr:
            continue
        loop_keys = ("hops", "n_checks", "n_expansion_hops", "nodes_followed", "rewrites", "all_covered", "loop_tokens")
        rows.append({**r, "retrieved": tr.pop("phase4_retrieved"),
                     "trace": {k: v for k, v in tr.items() if k not in loop_keys},
                     "tokens": tr.get("plan_tokens", 0), "answer": None, "raw_answer": None,
                     "correctness": None, "citation_pairs": 0, "citation_supported": 0})
    (dst_dir / "results.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
                                          encoding="utf-8")
    rescore(dst_dir)


def _load_chunk_meta() -> list[dict]:
    with config.CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f]


if __name__ == "__main__":
    main()
