"""Phase 4 - Decomposition agent: plan sub-questions, retrieve per sub-question, answer once.

  1. Plan: the LLM splits the question into 1-4 sub-questions and picks filters for each
     (level, subjects, framework) from the subjects that exist in the corpus.
  2. Retrieve: one hybrid retrieval per sub-question. A filtered search that returns fewer
     than k chunks is topped up from an unfiltered one; a framework (AS / Ind AS) drops
     chunks of the other framework instead of filtering, so audit/law chunks survive.
  3. Select FINAL_K chunks in all (the baseline's budget): first the baseline's own top
     FINAL_K - SUB_SLOTS for the original question, so nothing it ranks there can be lost, then
     SUB_SLOTS from a round-robin over the per-sub-question rankings; deduplicated, at most
     MAX_PER_DOC chunks per doc.
  4. Answer: the baseline's answer step, unchanged, so only retrieval differs.

Phase 5 (run(..., loop=True)): after step 3, a sufficiency check marks each sub-question
covered or missing (with the technical term it needs). A missing sub-question first follows
reference nodes (refs.py) found in its chunks; if that adds nothing, its rewritten technical
query is retrieved instead. At most MAX_HOPS rounds, then the same selection and the
same answer step.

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
MAX_HOPS = 3                 # Phase 5: expansion rounds after the Phase 4 retrieval
MAX_NODES_PER_HOP = 2        # reference nodes followed per missing sub-question per hop
SUB_SLOTS = 4                # of the k final chunks; the rest are the original question's top hits
CHECK_CHUNKS = 8             # chunks shown per sufficiency check, shared by the sub-questions
# How the loop treats evidence; recorded in run_config so runs with other loop logic never mix.
LOOP_CONFIG = {"sufficiency_text": "full_chunk", "after_expansion": "rerank_union_per_sub_question"}

PLANNER = """You plan retrieval for questions about ICAI CA study material (CA Inter and CA Final).
Split the question into 1 to {max_subq} self-contained sub-questions, one per distinct concept, provision, standard or computation step the answer needs. A question about one concept stays as one sub-question; do not pad. Each sub-question must be answerable on its own: repeat the needed facts (names, amounts, the standard or section) instead of saying "it" or "the above".
For each sub-question choose search filters, only when you are confident:
- level: "CA Inter" or "CA Final", or null if unsure.
- subjects: a list of subjects from the catalog below that should contain the answer, or [] if unsure. A sub-question about an accounting standard belongs to Advanced Accounting (AS, CA Inter) or Financial Reporting (Ind AS, CA Final); about an SA or audit procedure to the auditing subject; about the Companies Act to Corporate & Other Laws; income tax to Section A Taxation / Direct Tax Laws; GST to Section B Taxation / Indirect Tax Laws.
- framework: "AS" or "Ind AS" when the sub-question is about accounting standards and the framework is clear (e.g. "AS 2" -> AS, "Ind AS 115" -> Ind AS), else null.

Subject catalog:
{catalog}

Return JSON: {{"sub_questions": [{{"query": "...", "level": ..., "subjects": [...], "framework": ...}}]}}"""


# The planner's reply shape, enforced by Haiku's structured outputs (llm.chat json_schema; other
# providers ignore it). Every key is required, so "unsure" is null / [] as the prompt says.
PLAN_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["sub_questions"],
    "properties": {"sub_questions": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["query", "level", "subjects", "framework"],
        "properties": {
            "query": {"type": "string"},
            "level": {"anyOf": [{"type": "string", "enum": list(LEVELS)}, {"type": "null"}]},
            "subjects": {"type": "array", "items": {"type": "string"}},
            "framework": {"anyOf": [{"type": "string", "enum": ["AS", "Ind AS"]}, {"type": "null"}]}}}}}}


ROUTES = ("narrow", "compositional", "chain", "wide")

# The router is its own call, before planning: it returns only the route (and, for "wide", the
# concepts). Non-wide routes then run the unchanged plan() + PLANNER, i.e. exactly the Phase 5 path.
ROUTE = """You route questions about ICAI CA study material (CA Inter and CA Final) to a retrieval strategy.
Classify the question as one route:
- "narrow": one concept, provision, standard or computation, answered from one place.
- "compositional": a few distinct concepts, each needing its own retrieval, combined in one answer.
- "chain": one step leads to the next, e.g. a scenario must first be mapped to a legal or accounting term and then that term's rule applied.
- "wide": the same concept across 3 or more frameworks, laws or standards, e.g. "related-party transactions under AS, Ind AS, the Companies Act, auditing standards, CARO and GST".
For "wide" only, also give concepts: 3 to {max_concepts} short search queries, one per framework, law or standard the answer must cover, each naming it as the study material would (e.g. "related party disclosures AS 18", "related party transactions section 188 Companies Act"). For every other route, concepts is [].
Return only JSON: {{"route": "...", "concepts": [{{"query": "..."}}]}}"""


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
                     {"role": "user", "content": question}], model=config.PLANNER_MODEL,
                    json_mode=True, max_tokens=3000, role="plan", json_schema=PLAN_SCHEMA)
    try:
        raw = json.loads(resp["text"])
    except json.JSONDecodeError:
        raw = {}
    subs = _clean_plan(raw if isinstance(raw, dict) else {}, question, catalog)
    resp["fallback"] = not _clean_plan_had_valid(raw)
    return subs, resp


WIDE_FORCED_NOTE = ('\n\n(The user chose wide mode for this question: use route "wide" and give the concepts.)')


def route(question: str, force_wide: bool = False) -> dict:
    """Router call: resp gets "route" (one of ROUTES), "concepts" (wide only), "route_raw",
    "retried_cut" and "forced". An unknown route counts as "compositional"; so does a wide route
    without concepts. force_wide (the UI's wide-mode override) asks for "wide" in the user message
    (the ROUTE prompt is unchanged) and always routes wide; with no concepts, the question is one."""
    msgs = [{"role": "system", "content": ROUTE.format(max_concepts=config.WIDE_MAX_CONCEPTS)},
            {"role": "user", "content": question + (WIDE_FORCED_NOTE if force_wide else "")}]
    kw = dict(model=config.PLANNER_MODEL, json_mode=True, reasoning_effort=config.ROUTER_REASONING_EFFORT,
              role="router")
    resp = llm.chat(msgs, max_tokens=config.ROUTER_MAX_TOKENS, token_floor=False, **kw)
    retried = resp.get("finish_reason") == "length"
    if retried:                                   # cut reply: once more with the provider's floor
        first = resp
        resp = llm.chat(msgs, max_tokens=config.ROUTER_MAX_TOKENS, **kw)
        for key in ("prompt_tokens", "completion_tokens", "seconds"):
            resp[key] = (resp.get(key) or 0) + (first.get(key) or 0)
    try:
        raw = json.loads(resp["text"])
    except json.JSONDecodeError:
        raw = {}
    raw = raw if isinstance(raw, dict) else {}
    concepts = [{"query": str(c.get("query")).strip()} for c in (raw.get("concepts") or [])
                if isinstance(c, dict) and str(c.get("query") or "").strip()][: config.WIDE_MAX_CONCEPTS]
    name = raw.get("route") if raw.get("route") in ROUTES else "compositional"
    if force_wide:
        name, concepts = "wide", concepts or [{"query": question}]
    elif name == "wide" and not concepts:
        name = "compositional"
    resp.update({"route": name, "concepts": concepts if name == "wide" else [],
                 "route_raw": raw.get("route"), "retried_cut": retried, "forced": force_wide})
    return resp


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


SUFFICIENCY = """You check whether retrieved ICAI study-material excerpts are enough to answer each sub-question of a CA exam question.
For each sub-question decide "covered": true only if its excerpts state the rule, provision, standard or method the sub-question needs (the excerpts need not contain the question's own names or figures).
When not covered, give:
- "missing": the legal or accounting concept that is needed, in the technical vocabulary the study material would use, naming the section, rule or standard when you know it (e.g. "double jeopardy - section 26 of the General Clauses Act"; "capitalisation of borrowing costs - AS 16").
- "rewrite": a short search query in that technical vocabulary, without the scenario's names or amounts.
Return JSON: {"sub_questions": [{"i": 1, "covered": true, "missing": "", "rewrite": ""}]}"""
# The app's version (checked=True): only a missing rule counts as missing, never its application.
SUFFICIENCY_CHECKED = SUFFICIENCY.replace("""decide "covered": true only if its excerpts state the rule, provision, standard or method the sub-question needs (the excerpts need not contain the question's own names or figures).""",
    """decide "covered": true if its excerpts state the governing rule, provision, standard or principle. Applying that rule to the question's facts or figures is the answer's job, so these are never missing: the computation itself, a worked example, an example with the same figures or facts, a case like the question's. Decide false only when the rule itself, or a rate, threshold or exception the sub-question turns on, is in none of its excerpts.""")
assert SUFFICIENCY_CHECKED != SUFFICIENCY


def _excerpt(c: dict) -> str:
    """The whole chunk (study chunks are at most ~1,500 tokens): a cut can hide the passage that
    answers the sub-question and make the check report it missing."""
    head = " > ".join(c.get("heading_path") or [])
    return f"({c['doc_id']}{' | ' + head if head else ''}) {c['text']}"


def check_sufficiency(question: str, subs: list[dict], rankings: list[list[dict]], show: int,
                      prompt: str = SUFFICIENCY) -> tuple[list[dict], dict]:
    """One LLM call: covered / missing + technical term, per sub-question."""
    parts = [f"Question:\n{question}\n"]
    for i, (sub, rank) in enumerate(zip(subs, rankings), 1):
        ev = "\n".join(f"  [{i}.{j}] {_excerpt(c)}" for j, c in enumerate(rank[:show], 1)) or "  (no excerpts)"
        parts.append(f"Sub-question {i}: {sub['query']}\nExcerpts:\n{ev}\n")
    try:
        resp = llm.chat([{"role": "system", "content": prompt}, {"role": "user", "content": "\n".join(parts)}],
                        model=config.SUFFICIENCY_MODEL, json_mode=True, max_tokens=3000, role="sufficiency")
    except llm.DailyLimitError:
        raise
    except Exception as exc:   # e.g. Groq 400 "Failed to generate JSON": no verdict -> covered
        status = getattr(exc, "status_code", None)
        if status not in (400, 422):
            raise
        resp = {"text": "", "prompt_tokens": 0, "completion_tokens": 0, "error": str(exc)[:200]}
    try:
        raw = json.loads(resp["text"]).get("sub_questions") or []
    except (json.JSONDecodeError, AttributeError):
        raw = None
    out = []
    for i in range(1, len(subs) + 1):
        v = next((x for x in (raw or []) if isinstance(x, dict) and x.get("i") == i), None)
        if v is None:   # unparsable or missing verdict: treat as covered, so the loop stops
            out.append({"i": i, "covered": True, "missing": "", "rewrite": "", "parsed": False})
        else:
            out.append({"i": i, "covered": bool(v.get("covered")), "missing": str(v.get("missing") or ""),
                        "rewrite": str(v.get("rewrite") or ""), "parsed": True})
    return out, resp


def _rerank_union(retriever, sub: dict, rank: list[dict], added: list[dict]) -> list[dict]:
    """Old and new chunks of a sub-question in one cross-encoder order against that sub-question:
    the best evidence leads whenever it was found, so merge()'s per-document cap and budget
    cannot drop a better earlier chunk in favour of a newer one."""
    if not added:
        return rank
    return retriever.rerank(sub["query"], [c["chunk_id"] for c in rank + added])


def expand_sub(retriever, sub: dict, rank: list[dict], verdict: dict, followed: set[str],
               show: int, keep) -> tuple[list[dict], list[str]]:
    """Follow up to MAX_NODES_PER_HOP unfollowed reference nodes found in the sub-question's
    chunks; keep expanded chunks the reranker puts above the weakest shown chunk."""
    import refs

    nodes = [n for n in refs.nodes_of([c["chunk_id"] for c in rank]) if n not in followed]
    hint = (verdict["missing"] + " " + verdict["rewrite"]).lower()
    nodes.sort(key=lambda n: n.split(" s.")[-1].split(" r.")[-1].lower() not in hint)  # named ones first
    nodes = nodes[:MAX_NODES_PER_HOP]
    if not nodes:
        return [], []
    followed.update(nodes)
    have = {c["chunk_id"] for c in rank}
    cands = [c for n in nodes for c in refs.expand(n, have)]
    shown = [c["chunk_id"] for c in rank[:show]]
    query = verdict["rewrite"] or sub["query"]
    ranked = [c for c in retriever.rerank(query, shown + cands) if keep(c)]
    cut = max((i for i, c in enumerate(ranked) if c["chunk_id"] in shown), default=len(ranked))
    added = [c for c in ranked[:cut] if c["chunk_id"] not in have][:show]
    return added, nodes


def select(base: list[dict], rankings: list[list[dict]], k: int) -> list[dict]:
    """The original question's top k - SUB_SLOTS chunks, then sub-question chunks; slots the
    sub-questions cannot fill go to the original question's next hits."""
    out = merge(rankings, k, base[: max(0, k - SUB_SLOTS)])
    return merge([base], k, out) if len(out) < k else out


def merge(rankings: list[list[dict]], k: int, start: list[dict] = ()) -> list[dict]:
    """`start`, then round-robin over the rankings, deduplicated, at most MAX_PER_DOC per doc."""
    out, seen, per_doc = list(start), {c["chunk_id"] for c in start}, {}
    for c in start:
        per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
    if len(out) >= k:
        return out[:k]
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


def _no_progress(event: dict) -> None:
    pass


def run(question: str, retriever=None, k: int = config.FINAL_K, answer: bool = True,
        loop: bool = False, progress=None, routed: bool = False, wide: bool = False,
        on_fallback=None, answer_model: str | None = None, wide_route: bool = True, checked: bool = False) -> dict:
    """answer=False stops after retrieval (planner/sufficiency calls only): for cheap recall runs.
    loop=True adds the Phase 5 sufficiency loop after the Phase 4 retrieval.
    progress(event: dict), if given, is called at each stage (the app's live progress stream).
    routed=True asks the router first (its own call): a "wide" question takes wide.run_wide, a "narrow"
    one the baseline (one search, one answer), every other route the unchanged path below (same plan(),
    loop and answer step as Phase 5).
    wide=True (manual override) always takes the wide path; the router call only supplies concepts.
    answer_model (the app) writes the final answer on every route except wide.py; without it, LLM_MODEL
    answers narrow questions and HARD_LLM_MODEL the others.
    wide_route=False (the app) sends a question routed "wide" down the Phase 5 path too, so it costs one
    call of the answer model; wide=True still forces wide.py.
    on_fallback (the app only): let Haiku answer when an optional answer model fails.
    checked (the app only): the newer sufficiency and framework rules, and verify.py after the answer."""
    from retrieve import Retriever

    emit = progress or _no_progress
    retriever = retriever or Retriever(("study",))
    t0 = time.time()
    routing = None
    if routed or wide:
        emit({"stage": "routing"})
        routing = route(question, force_wide=wide)
        emit({"stage": "route", "route": routing["route"], "concepts": routing["concepts"],
              "forced": routing.get("forced", False)})
        if routing["route"] == "wide" and (wide or wide_route):
            import wide as wide_path

            out = wide_path.run_wide(question, routing["concepts"], retriever, answer=answer, progress=emit,
                                     on_fallback=on_fallback, checked=checked)
            route_tokens = routing["prompt_tokens"] + routing["completion_tokens"]
            out["trace"].update(_route_trace(routing))
            out["tokens"] += route_tokens
            out["seconds"] = round(time.time() - t0, 2)
            return out
        if routing["route"] == "narrow":
            return _run_narrow(question, retriever, k, answer, routing, emit, t0, on_fallback, answer_model, checked)
    emit({"stage": "planning"})
    catalog = subject_catalog(retriever.chunks)
    subs, plan_resp = plan(question, catalog)
    emit({"stage": "sub_questions", "sub_questions": subs, "plan_fallback": plan_resp["fallback"]})
    base_trace: dict = {}
    base = retriever.retrieve(question, None, k, base_trace)          # exactly the baseline's search
    rankings, sub_traces, keeps = [], [], []
    for i, sub in enumerate(subs, 1):
        emit({"stage": "retrieving", "sub": i, "of": len(subs), "query": sub["query"]})
        hits, tr = retrieve_sub(retriever, sub, k)
        rankings.append(hits)
        sub_traces.append({**sub, "retrieval": tr})
        other = {"AS": "Ind AS", "Ind AS": "AS"}.get(sub["framework"])
        keeps.append(lambda c, other=other: not other or c.get("framework") != other)
    chunks = select(base, rankings, k)
    plan_tokens = plan_resp["prompt_tokens"] + plan_resp["completion_tokens"]
    trace = {"base_retrieved": [c["chunk_id"] for c in base], "plan": sub_traces, "n_sub_questions": len(subs), "plan_fallback": plan_resp["fallback"],
             "plan_tokens": plan_tokens, "plan_seconds": plan_resp["seconds"]}
    if routing:
        trace.update(_route_trace(routing))
    loop_tokens = 0
    route_tokens = routing["prompt_tokens"] + routing["completion_tokens"] if routing else 0
    if loop:
        trace["phase4_retrieved"] = [c["chunk_id"] for c in chunks]
        rankings, loop_trace, loop_tokens = sufficiency_loop(question, subs, rankings, retriever, k, keeps,
                                                             progress=emit, checked=checked)
        trace.update(loop_trace)
        chunks = select(base, rankings, k)
    if not answer:
        return {"question": question, "answer": None, "raw_answer": None, "sources_sent": None,
                "retrieved": [c["chunk_id"] for c in chunks], "trace": trace,
                "tokens": route_tokens + plan_tokens + loop_tokens, "seconds": round(time.time() - t0, 2)}
    emit({"stage": "answering", "n_sources": len(chunks)})
    out = generate(question, chunks, model=answer_model or config.HARD_LLM_MODEL, retriever=retriever,
                   checklist=[s["query"] for s in subs], on_fallback=on_fallback, checked=checked, progress=emit)
    out.update({
        "question": question,
        "retrieved": [c["chunk_id"] for c in chunks],
        "trace": {**trace, "sources_dropped": len(chunks) - len(out["sources_sent"]),
                  "retried_truncated": out["retried_truncated"],
                  "answer_truncated": out.get("answer_truncated", False),
                  "ungrounded_refs": out["ungrounded_refs"], **_check_trace(out),
                  **({"answer_step": out["answer_step"]} if out.get("answer_step") else {})},
        "tokens": route_tokens + plan_tokens + loop_tokens + out["llm"]["prompt_tokens"] + out["llm"]["completion_tokens"]
                  + out.get("check_tokens", 0),
        "seconds": round(time.time() - t0, 2),
    })
    return out


def _run_narrow(question: str, retriever, k: int, answer: bool, routing: dict, emit, t0: float,
                on_fallback=None, answer_model: str | None = None, checked: bool = False) -> dict:
    """The baseline for a question routed "narrow": its search and answer call, plus the router's trace and tokens."""
    emit({"stage": "retrieving", "sub": 1, "of": 1, "query": question})
    rtrace: dict = {}
    chunks = retriever.retrieve(question, None, k, rtrace)
    trace = {"retrieval": rtrace, **_route_trace(routing)}
    tokens = trace["route_tokens"]
    if not answer:
        return {"question": question, "answer": None, "raw_answer": None, "sources_sent": None,
                "retrieved": [c["chunk_id"] for c in chunks], "trace": trace, "tokens": tokens,
                "seconds": round(time.time() - t0, 2)}
    emit({"stage": "answering", "n_sources": len(chunks)})
    out = generate(question, chunks, model=answer_model or config.LLM_MODEL, retriever=retriever, on_fallback=on_fallback,
                   checked=checked, progress=emit)
    out.update({"question": question, "retrieved": [c["chunk_id"] for c in chunks],
                "trace": {**trace, "sources_dropped": len(chunks) - len(out["sources_sent"]),
                          "retried_truncated": out["retried_truncated"],
                          "answer_truncated": out.get("answer_truncated", False),
                          "ungrounded_refs": out["ungrounded_refs"], **_check_trace(out)},
                "tokens": tokens + out["llm"]["prompt_tokens"] + out["llm"]["completion_tokens"] + out.get("check_tokens", 0),
                "seconds": round(time.time() - t0, 2)})
    return out


def _check_trace(out: dict) -> dict:
    return {"verification": out["verification"]} if "verification" in out else {}


def _route_trace(routing: dict) -> dict:
    return {"route": routing["route"], "route_raw": routing["route_raw"], "concepts": routing["concepts"],
            "route_tokens": routing["prompt_tokens"] + routing["completion_tokens"],
            "route_seconds": routing["seconds"], "route_retried_cut": routing["retried_cut"],
            "route_forced": routing.get("forced", False)}


def sufficiency_loop(question: str, subs: list[dict], rankings: list[list[dict]], retriever, k: int,
                     keeps: list, progress=None, checked: bool = False) -> tuple[list[list[dict]], dict, int]:
    """Check -> expand/rewrite missing sub-questions, at most MAX_HOPS rounds."""
    emit = progress or _no_progress
    show = max(2, min(4, CHECK_CHUNKS // len(subs)))
    followed: set[str] = set()
    used_rewrites: set[str] = set()
    hops, tokens = [], 0
    verdicts = None
    for hop in range(1, MAX_HOPS + 1):
        emit({"stage": "sufficiency", "hop": hop, "status": "checking"})
        verdicts, resp = check_sufficiency(question, subs, rankings, show,
                                           SUFFICIENCY_CHECKED if checked else SUFFICIENCY)
        tokens += resp["prompt_tokens"] + resp["completion_tokens"]
        missing = [v for v in verdicts if not v["covered"]]
        entry = {"hop": hop, "coverage": verdicts, "actions": []}
        hops.append(entry)
        emit({"stage": "sufficiency", "hop": hop, "status": "checked",
              "covered": [v["i"] for v in verdicts if v["covered"]],
              "missing": [{"sub": v["i"], "missing": v["missing"]} for v in missing]})
        if not missing:
            break
        for v in missing:
            i = v["i"] - 1
            added, nodes = expand_sub(retriever, subs[i], rankings[i], v, followed, show, keeps[i])
            if added:
                entry["actions"].append({"sub": v["i"], "kind": "expand", "nodes": nodes,
                                         "added": [c["chunk_id"] for c in added]})
                emit({"stage": "following_refs", "hop": hop, "sub": v["i"], "nodes": nodes,
                      "added": len(added)})
            else:
                q = v["rewrite"].strip()
                if not q or q.lower() in used_rewrites:
                    entry["actions"].append({"sub": v["i"], "kind": "none", "nodes": nodes})
                    continue
                used_rewrites.add(q.lower())
                emit({"stage": "rewriting", "hop": hop, "sub": v["i"], "query": q})
                filters = {"level": subs[i]["level"]} if subs[i]["level"] else None
                have = {c["chunk_id"] for c in rankings[i]}
                hits = [c for c in retriever.retrieve(q, filters, k) if keeps[i](c) and c["chunk_id"] not in have]
                added = hits[:show]
                entry["actions"].append({"sub": v["i"], "kind": "rewrite", "query": q, "nodes": nodes,
                                         "added": [c["chunk_id"] for c in added]})
            rankings[i] = _rerank_union(retriever, subs[i], rankings[i], added)
        if not any(a.get("added") for a in entry["actions"]):
            break                                  # nothing new to check: stop early
    trace = {"hops": hops, "n_checks": len(hops),
             "n_expansion_hops": sum(bool(h["actions"]) for h in hops),
             "nodes_followed": sorted(followed),
             "rewrites": [a["query"] for h in hops for a in h["actions"] if a["kind"] == "rewrite"],
             "all_covered": bool(verdicts) and all(v["covered"] for v in verdicts) and not hops[-1]["actions"],
             "loop_tokens": tokens}
    return rankings, trace, tokens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--loop", action="store_true", help="Phase 5 sufficiency loop")
    args = ap.parse_args()
    out = run(args.question, loop=args.loop)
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
