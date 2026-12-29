"""Worked examples for the answer step: solved Illustrations from the study material that show the
METHOD for a computation question. They are passed apart from the numbered sources, so they are
never cited and never count toward recall.

A template is an Illustration chunk with its Solution. The chunker splits long ones, so a chunk is
extended with the next chunk of the same document while that one continues the same Illustration.
"""
from __future__ import annotations

import re
from collections import Counter

import config

N_TEMPLATES = 2
MAX_TEMPLATE_TOKENS = 2500   # per template, continuation included
MIN_FIGURES = 3
POOL = 400                   # BM25 / dense hits searched for Illustrations
RERANK_N = 20
_FIGURE = re.compile(r"(?:₹|\bRs\.?)\s*\d[\d,.]*|\b\d{1,3}(?:,\d{2,3})+\b|\b\d+(?:\.\d+)?\s*(?:%|lakhs?\b|crores?\b)")
_SOLUTION = re.compile(r"\b(?:solution|answer|computation of)\b", re.I)      # GST modules write "Answer"
_ASK = re.compile(r"\b(?:you are required to|prepare|calculate|compute|determine|ascertain|show the|pass the|"
                  r"journali[sz]e|advise|guide)\b[^.?]{10,300}", re.I)


def has_figures(text: str) -> bool:
    """At least MIN_FIGURES amounts or rates: the question (or example) is about computing."""
    return len(_FIGURE.findall(text)) >= MIN_FIGURES


def _illus(chunk: dict) -> list[str]:
    return [x for x in chunk.get("labels") or [] if x.startswith("Illustration")]


def solved_illustrations(chunks: dict[str, dict]) -> dict[str, list[str]]:
    """first chunk id -> chunk ids of a solved Illustration with figures (study material only)."""
    rows = [c for c in chunks.values() if c["doc_type"] == "study_material"]
    out = {}
    for i, c in enumerate(rows):
        if not _illus(c):
            continue
        unit, size = [c], c["n_tokens"]
        for n in rows[i + 1:]:
            if n["doc_id"] != c["doc_id"] or _illus(n)[:1] != _illus(unit[-1])[-1:] \
                    or size + n["n_tokens"] > MAX_TEMPLATE_TOKENS:
                break
            unit.append(n)
            size += n["n_tokens"]
        text = "\n".join(x["text"] for x in unit)
        if _SOLUTION.search(text) and has_figures(text):
            out[c["chunk_id"]] = [x["chunk_id"] for x in unit]
    return out


def ask_of(question: str) -> str:
    """What the question asks for ("prepare a consolidated Balance Sheet ..."), without its data. The
    tables of a long question would otherwise match any example with a similar balance sheet."""
    asks = [m.group(0).strip() for m in _ASK.finditer(re.sub(r"\s+", " ", question))]
    return ". ".join(asks) or question


def find(question: str, retriever, sources: list[dict]) -> list[list[dict]]:
    """The N_TEMPLATES best solved Illustrations for a question with figures, each as its chunks;
    [] for a question without. Same topic = the level and subject most of the question's sources
    come from (so an AS question gets no Ind AS method), then the reranker's order for the ask."""
    if not has_figures(question):
        return []
    if not hasattr(retriever, "_solved_illustrations"):
        retriever._solved_illustrations = solved_illustrations(retriever.chunks)
    solved, ask = retriever._solved_illustrations, ask_of(question)
    subject = Counter((c["level"], c["subject"]) for c in sources).most_common(1)[0][0]
    where = {"level": subject[0], "subject": subject[1]}
    fused: dict[str, float] = {}
    for ranking in (retriever._sparse(ask, where, POOL), retriever._dense(ask, where, POOL)):
        hits = [c for c in ranking if c in solved]
        for rank, cid in enumerate(hits):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (config.RRF_K + rank + 1)
    pool = sorted(fused, key=fused.get, reverse=True)[:RERANK_N]
    out, used = [], set()
    for c in retriever.rerank(ask, pool):
        unit = solved[c["chunk_id"]]
        if used.isdisjoint(unit):
            used.update(unit)
            out.append([retriever.chunks[x] for x in unit])
        if len(out) == N_TEMPLATES:
            break
    return out


def format_templates(units: list[list[dict]]) -> str:
    parts = []
    for i, unit in enumerate(units):
        c = unit[0]
        crumb = " > ".join(c.get("heading_path") or [])
        parts.append(f"METHOD TEMPLATE {'AB'[i] if i < 2 else i + 1} ({c['level']}, {c['subject']}, {crumb})\n"
                     + "\n".join(x["text"] for x in unit))
    return "\n\n---\n\n".join(parts)
