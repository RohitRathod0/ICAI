"""Wide questions: one concept across many documents.

Example: "related-party transactions under AS 18, Ind AS 24, section 188 of the Companies Act,
SA 550, CARO and GST valuation". Such a question needs more documents than the 4-sub-question,
k = 12 path can carry, so it gets its own path (agent.run(..., routed=True) when the router says
"wide"):

  1. Breadth retrieval: for each concept, the reference nodes it names (refs.py inverted index:
     standards, Act sections, Rules) plus a hybrid search. All ranked lists are fused (RRF), the
     chunks are grouped by document, and the top WIDE_MAX_DOCS documents keep their best
     WIDE_CHUNKS_PER_DOC chunks.
  2. Map: each document is asked about its own concept only (assign_concepts), never the whole
     multi-framework question: a chapter on AS 12 looks irrelevant to a question about five laws.
     Each call turns the document's chunks into a short extract that cites them ([n] = that
     document's chunk n), or says NOT RELEVANT. WIDE_MAP_CONCURRENCY documents at a time.
  3. Reduce: one LLM call writes the answer from the extracts. Each extract's citations are
     renumbered into one source list, so the answer's [n] resolve like any other answer.
  4. Coverage: documents used (cited in the answer) and documents found but not used, with the
     reason (not relevant, not cited, ranked below the top N). It is appended to the answer.
"""
from __future__ import annotations

import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
import llm
from answer import (apply_check, citation_tag, flag_ungrounded, normalize_citation_marks, references_in,
                    resolve_citations, ungrounded_references)

RRF_K = 60
NODE_CAP = 30                 # chunks per reference node sent to the reranker
HYBRID_K = 20                 # hybrid hits per concept
MAP_CHUNK_CHARS = 6000
NOT_RELEVANT = "NOT RELEVANT"

MAP = """You read excerpts from ONE document of the ICAI CA study material and report what this document says about ONE topic.
Rules:
- Use only these excerpts. Write at most 6 short bullet points: the definitions, recognition or measurement rules, conditions, exceptions, disclosures, procedures and figures the excerpts give on the topic. Put the main rules first.
- End every bullet with the excerpt number(s) it comes from, like [1] or [2][3].
- Name the standard, Act, section or rule as the excerpt names it, also when it is not the one the topic names.
- Reply exactly NOT RELEVANT only if the excerpts say nothing about the topic. If they cover part of it, report that part."""

REDUCE = """You answer a question that spans many ICAI CA study-material documents, using ONLY the document extracts provided.
Rules:
- Every factual sentence ends with the source number(s) shown in the extracts, like [3] or [2][7]. Never cite a number that is not shown.
- Organise the answer by framework, law or standard (e.g. AS, Ind AS, Companies Act, auditing standards, GST), and point out where they differ.
- Do not use outside knowledge. If the extracts do not cover part of the question, say which part.
- Be concise and exam-oriented."""


# ---------------------------------------------------------------- breadth retrieval
def doc_label(chunk: dict) -> str:
    """'Final / Financial Reporting / Ch 8-U1' (the document, not the paragraph)."""
    tag = citation_tag(chunk)[1:-1].split(" / ")
    return " / ".join(tag[:3])


def nodes_for(text: str, index: dict[str, list[str]]) -> list[str]:
    """Reference nodes named in a concept query that exist in the refs index. A section or rule
    number is matched to nodes of every Act with that number, narrowed to the Acts the query names."""
    out = []
    low = text.lower()
    for r in references_in(text):
        if r["kind"] == "standard":
            cands = [r["key"]] if r["key"] in index else []
        elif r["kind"] == "section":
            key = f"{r['key']}({r['sub']})" if r["key"] == "2" and r["sub"] else r["key"]
            cands = [n for n in index if n.endswith(f" s.{key}")]
        else:
            cands = [n for n in index if n.endswith(f" r.{r['key']}")]
        named = [n for n in cands if n.split(" s.")[0].split(" r.")[0].lower().replace("-", " ") in low.replace("-", " ")]
        out += named or cands
    return list(dict.fromkeys(out))


def breadth_retrieve(question: str, concepts: list[dict], retriever, max_docs: int = config.WIDE_MAX_DOCS,
                     per_doc: int = config.WIDE_CHUNKS_PER_DOC, progress=None) -> tuple[list[dict], list[str], dict]:
    """-> (top documents [{doc_id, score, chunks}], every document found in score order, trace)."""
    import refs

    emit = progress or (lambda e: None)
    index = refs.load_index()
    lists, by_concept, ctrace = [], [], []
    for i, c in enumerate(concepts, 1):
        q = c["query"]
        emit({"stage": "breadth_retrieving", "concept": i, "of": len(concepts), "query": q})
        hits = [h["chunk_id"] for h in retriever.retrieve(q, None, HYBRID_K)]
        lists.append(hits)
        by_concept.append([hits])
        nodes = nodes_for(q, index)
        for n in nodes:
            ids = refs.expand(n)[:NODE_CAP]
            if ids:
                lists.append([h["chunk_id"] for h in retriever.rerank(q, ids)])
                by_concept[-1].append(lists[-1])
        ctrace.append({"query": q, "nodes": nodes, "hybrid_hits": len(hits)})

    score: dict[str, float] = defaultdict(float)
    for ranked in lists:
        for r, cid in enumerate(ranked):
            score[cid] += 1.0 / (RRF_K + r + 1)
    by_doc: dict[str, list[str]] = defaultdict(list)
    for cid in sorted(score, key=lambda x: -score[x]):
        by_doc[retriever.chunks[cid]["doc_id"]].append(cid)
    doc_score = {d: sum(score[c] for c in cids[:2]) for d, cids in by_doc.items()}
    found = sorted(by_doc, key=lambda d: -doc_score[d])
    top = [{"doc_id": d, "score": round(doc_score[d], 5),
            "chunks": [retriever.chunks[c] for c in by_doc[d][:per_doc]]} for d in found[:max_docs]]
    assign_concepts(top, [c["query"] for c in concepts], by_concept, retriever.chunks)
    return top, found, {"concepts": ctrace, "docs_found": len(found), "docs_mapped": len(top)}


def assign_concepts(docs: list[dict], queries: list[str], by_concept: list[list[list[str]]], chunks: dict) -> None:
    """Set doc["concepts"], the concept queries each document is asked about in the map step: the one it
    ranks highest for, plus every concept for which it is the best document kept."""
    per_concept = []
    for ranked_lists in by_concept:
        chunk_score: dict[str, float] = defaultdict(float)
        for ranked in ranked_lists:
            for r, cid in enumerate(ranked):
                chunk_score[cid] += 1.0 / (RRF_K + r + 1)
        doc_chunks: dict[str, list[float]] = defaultdict(list)
        for cid, s in chunk_score.items():
            doc_chunks[chunks[cid]["doc_id"]].append(s)
        per_concept.append({d: sum(sorted(s, reverse=True)[:2]) for d, s in doc_chunks.items()})
    for d in docs:
        scores = [pc.get(d["doc_id"], 0.0) for pc in per_concept]
        own = scores.index(max(scores))
        best_for = {i for i, pc in enumerate(per_concept)
                    if scores[i] and scores[i] == max(pc.get(x["doc_id"], 0.0) for x in docs)}
        d["concepts"] = [queries[i] for i in sorted({own} | best_for)]


# ---------------------------------------------------------------- map
def _map_prompt(concept: str, chunks: list[dict]) -> str:
    parts = [f"[{i}] {citation_tag(c)}\n{c['text'][:MAP_CHUNK_CHARS]}" for i, c in enumerate(chunks, 1)]
    return "Excerpts:\n\n" + "\n\n---\n\n".join(parts) + f'\n\n===\n\nWhat does this document say about "{concept}"?'


def map_doc(doc: dict) -> dict:
    """One call per concept the document is assigned (nearly always one), merged into one result."""
    parts = [_map_concept(c, doc) for c in doc["concepts"]]
    kept = [p for p in parts if p["relevant"]]
    return {"doc_id": doc["doc_id"], "extract": "\n".join(f"About {p['concept']}:\n{p['extract']}" for p in kept),
            "relevant": bool(kept), "cited": sorted({n for p in kept for n in p["cited"]}),
            "tokens": sum(p["tokens"] for p in parts), "truncated": any(p["truncated"] for p in parts),
            "concepts": [{"query": p["concept"], "relevant": p["relevant"]} for p in parts]}


def _map_concept(concept: str, doc: dict) -> dict:
    resp = llm.chat([{"role": "system", "content": MAP},
                     {"role": "user", "content": _map_prompt(concept, doc["chunks"])}],
                    model=config.WIDE_MAP_MODEL, max_tokens=1500, role="map")
    text = normalize_citation_marks((resp.get("text") or "").strip())
    relevant = bool(text) and not text.upper().startswith(NOT_RELEVANT)
    cited = sorted({int(n) for n in re.findall(r"\[(\d{1,2})\]", text) if 1 <= int(n) <= len(doc["chunks"])})
    return {"concept": concept, "extract": text if relevant else "", "relevant": relevant, "cited": cited,
            "tokens": resp.get("prompt_tokens", 0) + resp.get("completion_tokens", 0),
            "truncated": resp.get("finish_reason") == "length" or bool(resp.get("truncated"))}


def map_docs(docs: list[dict], progress=None,
             workers: int = config.WIDE_MAP_CONCURRENCY) -> list[dict]:
    """Map every document, `workers` at a time; results in the documents' order.
    A failed call marks its document as failed instead of stopping the question."""
    emit = progress or (lambda e: None)
    out: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(map_doc, d): i for i, d in enumerate(docs)}
        for done, fut in enumerate(as_completed(futs), 1):
            i = futs[fut]
            try:
                out[i] = fut.result()
            except llm.DailyLimitError:
                raise
            except Exception as exc:          # noqa: BLE001 - one document must not sink the question
                out[i] = {"doc_id": docs[i]["doc_id"], "extract": "", "relevant": False, "cited": [],
                          "tokens": 0, "truncated": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
            emit({"stage": "mapping", "done": done, "of": len(docs), "doc_id": docs[i]["doc_id"],
                  "relevant": out[i]["relevant"]})
    return [out[i] for i in range(len(docs))]


# ---------------------------------------------------------------- reduce
def build_sources(docs: list[dict], maps: list[dict]) -> tuple[list[dict], list[str]]:
    """Global source list from the relevant extracts, and each extract rewritten with global [n]."""
    sources, blocks = [], []
    for d, m in zip(docs, maps):
        if not m["relevant"]:
            continue
        local = m["cited"] or list(range(1, len(d["chunks"]) + 1))
        glob = {}
        for n in local:
            sources.append(d["chunks"][n - 1])
            glob[n] = len(sources)
        text = re.sub(r"\[(\d{1,2})\]", lambda x: f"[{glob[int(x.group(1))]}]" if int(x.group(1)) in glob else "",
                      m["extract"])
        tags = "; ".join(f"[{g}] {citation_tag(d['chunks'][n - 1])}" for n, g in glob.items())
        blocks.append(f"Document: {doc_label(d['chunks'][0])}\nSources: {tags}\n{text}")
    return sources, blocks


def reduce(question: str, docs: list[dict], maps: list[dict], on_fallback=None) -> dict:
    return llm.with_haiku_fallback(lambda m, **kw: _reduce(question, docs, maps, m, **kw),
                                   config.HARD_LLM_MODEL, on_fallback)


def _reduce(question: str, docs: list[dict], maps: list[dict], model: str, **chat_kw) -> dict:
    """Final answer from the extracts; on a truncated answer, retry once with the lower half of
    the extracts dropped (the same retry-with-fewer-sources policy as the single-shot answer)."""
    sources, blocks = build_sources(docs, maps)
    if not blocks:
        return {"raw": "The study material found for this question does not cover it.", "sources": [],
                "resp": {"prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}, "retried": False}

    def call(bl):
        user = "Document extracts:\n\n" + "\n\n---\n\n".join(bl) + f"\n\n===\n\nQuestion: {question}"
        return llm.chat([{"role": "system", "content": REDUCE}, {"role": "user", "content": user}],
                        model=model, role="reduce", **chat_kw)

    resp, retried = call(blocks), False
    if resp.get("finish_reason") == "length" and len(blocks) > 1:
        first = resp
        resp = call(blocks[: max(1, len(blocks) // 2)])
        for key in ("prompt_tokens", "completion_tokens", "seconds"):
            resp[key] = resp.get(key, 0) + first.get(key, 0)
        retried = True
    return {"raw": normalize_citation_marks(resp.get("text") or ""), "sources": sources, "resp": resp,
            "retried": retried or bool(resp.get("retried_cut"))}


# ---------------------------------------------------------------- coverage
def coverage(docs: list[dict], maps: list[dict], found: list[str], cited_chunks: set[str],
             chunk_meta: dict[str, dict]) -> dict:
    first = {}
    for cid in chunk_meta:
        first.setdefault(chunk_meta[cid]["doc_id"], chunk_meta[cid])
    label = lambda d: doc_label(first[d]) if d in first else d       # noqa: E731
    cited_docs = {chunk_meta[c]["doc_id"] for c in cited_chunks if c in chunk_meta}
    used, not_used = [], []
    for d, m in zip(docs, maps):
        entry = {"doc_id": d["doc_id"], "label": label(d["doc_id"])}
        if d["doc_id"] in cited_docs:
            used.append(entry)
        else:
            reason = ("map call failed" if m.get("error") else "not relevant to the question" if not m["relevant"]
                      else "relevant extract, not cited in the answer")
            not_used.append({**entry, "reason": reason})
    mapped = {d["doc_id"] for d in docs}
    for d in found:
        if d not in mapped:
            not_used.append({"doc_id": d, "label": label(d), "reason": f"ranked below the top {len(docs)}"})
    return {"docs_found": len(found), "docs_mapped": len(docs), "used": used, "not_used": not_used}


def coverage_note(cov: dict) -> str:
    used = "; ".join(x["label"] for x in cov["used"]) or "none"
    lines = [f"Coverage: {len(cov['used'])} of {cov['docs_found']} documents found were used: {used}."]
    if cov["not_used"]:
        lines.append(f"Found but not used ({len(cov['not_used'])}): "
                     + "; ".join(f"{x['label']} ({x['reason']})" for x in cov["not_used"]) + ".")
    return "\n\n" + "\n\n".join(lines)


# ---------------------------------------------------------------- the path
def run_wide(question: str, concepts: list[dict], retriever, answer: bool = True, progress=None,
             on_fallback=None, checked: bool = False) -> dict:
    """Breadth retrieval -> map -> reduce -> coverage. Returns the same keys as agent.run."""
    emit = progress or (lambda e: None)
    t0 = time.time()
    docs, found, btrace = breadth_retrieve(question, concepts, retriever, progress=emit)
    emit({"stage": "docs_found", "found": len(found), "mapped": len(docs)})
    retrieved = [c["chunk_id"] for d in docs for c in d["chunks"]]
    trace = {"route": "wide", "wide": btrace, "docs": [{"doc_id": d["doc_id"], "score": d["score"]} for d in docs]}
    if not answer:
        return {"question": question, "answer": None, "raw_answer": None, "sources_sent": None,
                "retrieved": retrieved, "trace": trace, "tokens": 0, "seconds": round(time.time() - t0, 2)}

    maps = map_docs(docs, progress=emit)
    emit({"stage": "reducing", "n_extracts": sum(m["relevant"] for m in maps)})
    red = reduce(question, docs, maps, on_fallback)
    sources = red["sources"]
    raw = red["raw"]
    text, citations = resolve_citations(raw, sources)
    ungrounded = [] if checked else ungrounded_references(raw, sources)
    done = {}
    if checked and sources:
        done = apply_check({"raw_answer": raw}, question, sources, retriever, emit)
        raw, text, citations, ungrounded = done["raw_answer"], done["answer"], done["citations"], done["ungrounded_refs"]
        sources = [retriever.chunks[c] for c in done["sources_sent"]]
    cov = coverage(docs, maps, found, {c["chunk_id"] for c in citations}, retriever.chunks)
    note = coverage_note(cov)
    map_tokens = sum(m["tokens"] for m in maps)
    resp = red["resp"]
    trace.update({"maps": [{k: v for k, v in m.items() if k != "extract"} for m in maps],
                  "coverage": cov, "retried_truncated": red["retried"], "ungrounded_refs": ungrounded,
                  "answer_truncated": bool(resp.get("truncated")),
                  "map_truncated": sum(m["truncated"] for m in maps),
                  **({"verification": done["verification"]} if done else {})})
    return {"question": question, "answer": (text if checked else flag_ungrounded(text, ungrounded)) + note, "raw_answer": raw + note,
            "citations": citations, "ungrounded_refs": ungrounded, "llm": resp,
            "sources_sent": [c["chunk_id"] for c in sources], "retrieved": retrieved,
            "retried_truncated": red["retried"], "trace": trace,
            "tokens": map_tokens + resp.get("prompt_tokens", 0) + resp.get("completion_tokens", 0) + done.get("check_tokens", 0),
            "seconds": round(time.time() - t0, 2)}
