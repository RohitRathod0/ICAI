"""Phase 2c - Single-shot baseline answer: retrieve once, generate once, cite chunks.

This is the hybrid-only baseline the later phases are measured against. The model cites
sources as [n]; the code maps each [n] to its chunk id and a citation tag
[level / subject / chapter-unit / para], so citation precision can be checked later.

Usage:
    python answer.py "How is goodwill treated under AS 14 vs Ind AS 103?"
    python answer.py "..." --level "CA Inter" --json
"""
from __future__ import annotations

import argparse
import json
import re
import time

import config
import llm

SYSTEM = """You answer questions for ICAI CA Intermediate and CA Final students using ONLY the numbered sources provided.

Rules:
- Every factual sentence ends with the source number(s) it comes from, like [2] or [1][4]. Never cite a source that does not support the sentence.
- Use only the sources. If they do not cover part of the question, say exactly which part cannot be answered from the study material. Do not use outside knowledge.
- AS (CA Inter, Accounting Standards) and Ind AS (CA Final) are different frameworks. Do not mix them unless the question asks for a comparison; if you compare, label which framework each point belongs to.
- For numerical questions, show the working step by step and cite the source of every rate, threshold or limit you use.
- Be concise and exam-oriented."""


def citation_tag(c: dict) -> str:
    """[level / subject / chapter-unit / para] as required by the PRD."""
    level = c["level"].replace("CA ", "")
    subject = c["subject"] + (f" ({c['part']})" if c.get("part") else "")
    if c["doc_type"] == "study_material":
        loc = f"Ch {c['chapter']}" + (f"-U{c['unit']}" if c.get("unit") else "")
    else:
        kind = "Suggested Answers" if c["doc_type"] == "suggested_answer" else "MTP"
        loc = f"{kind} {c['exam_session'] if c['exam_session'] != 'MTP' else ''}".strip()
    para = c.get("para_no") or (c["labels"][0] if c.get("labels") else f"p{c['page_start']}")
    if para and not re.match(r"^(Illustration|Example|Question|p\d)", para):
        para = f"para {para}"
    return f"[{level} / {subject} / {loc} / {para}]"


def format_sources(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        crumb = " > ".join(c.get("heading_path") or [])
        parts.append(f"[{i}] {citation_tag(c)}\nSection: {crumb}\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def resolve_citations(text: str, chunks: list[dict]) -> tuple[str, list[dict]]:
    """Replace [n] with the chunk's citation tag; return the text and the cited chunks."""
    cited: dict[int, dict] = {}

    def sub(m):
        n = int(m.group(1))
        if 1 <= n <= len(chunks):
            cited[n] = chunks[n - 1]
            return citation_tag(chunks[n - 1])
        return m.group(0)

    out = re.sub(r"\[(\d{1,2})\]", sub, text)
    citations = [{"n": n, "chunk_id": c["chunk_id"], "tag": citation_tag(c)}
                 for n, c in sorted(cited.items())]
    return out, citations


def _n_tokens(text: str) -> int:
    import tiktoken
    return len(tiktoken.get_encoding(config.TOKENIZER).encode(text))


def build_user_prompt(question: str, chunks: list[dict],
                      budget: int = config.PROMPT_TOKEN_BUDGET) -> tuple[str, list[dict]]:
    """Drop the lowest-ranked chunks until system + user prompt fit the budget (keeps >= 1)."""
    chunks = list(chunks)
    while True:
        user = f"Sources:\n\n{format_sources(chunks)}\n\n===\n\nQuestion: {question}"
        if len(chunks) <= 1 or _n_tokens(SYSTEM) + _n_tokens(user) <= budget:
            return user, chunks
        chunks.pop()


def generate(question: str, chunks: list[dict], model: str = config.LLM_MODEL) -> dict:
    user, sent = build_user_prompt(question, chunks)
    resp = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                    model=model)
    retried = False
    if resp.get("finish_reason") == "length" and len(sent) > 1:
        # Output cut (the TPM cap left too little room after a long prompt): retry once
        # with fewer sources so the answer has RETRY_OUTPUT_TOKENS of room.
        budget = config.LLM_TPM_LIMIT - config.TPM_MARGIN - config.RETRY_OUTPUT_TOKENS
        user2, sent2 = build_user_prompt(question, sent, budget)
        if len(sent2) < len(sent):
            first = resp
            resp = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user2}],
                            model=model, max_tokens=config.RETRY_OUTPUT_TOKENS)
            for key in ("prompt_tokens", "completion_tokens", "seconds"):
                resp[key] += first[key]
            sent, retried = sent2, True
    chunks = sent
    raw = normalize_citation_marks(resp["text"])
    answer, citations = resolve_citations(raw, chunks)
    return {"answer": answer, "raw_answer": raw, "citations": citations, "llm": resp,
            "llm_seconds": resp["seconds"], "sources_sent": [c["chunk_id"] for c in chunks],
            "retried_truncated": retried}


def normalize_citation_marks(text: str) -> str:
    """gpt-oss sometimes writes 【2】 or 【2†L5】 (often inside tables): rewrite as [2]."""
    text = re.sub(r"【\s*(\d{1,2})(?:\s*†[^】]*)?\s*】", r"[\1]", text)
    return re.sub(r"\[(\d{1,2})(?:\s*,\s*(\d{1,2}))+\]",                 # [1, 3] -> [1][3]
                  lambda m: "".join(f"[{n}]" for n in re.findall(r"\d{1,2}", m.group(0))), text)


def answer(question: str, filters: dict | None = None, k: int = config.FINAL_K,
           retriever=None) -> dict:
    from retrieve import Retriever

    retriever = retriever or Retriever(("study",))
    t0 = time.time()
    trace: dict = {}
    chunks = retriever.retrieve(question, filters, k, trace)
    out = generate(question, chunks)
    out.update({
        "question": question,
        "retrieved": [c["chunk_id"] for c in chunks],
        "trace": {"retrieval": trace,
                  "sources_dropped": len(chunks) - len(out["sources_sent"]),
                  "retried_truncated": out["retried_truncated"]},
        "tokens": out["llm"]["prompt_tokens"] + out["llm"]["completion_tokens"],
        "seconds": round(time.time() - t0, 2),
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=config.FINAL_K)
    ap.add_argument("--level")
    ap.add_argument("--subject")
    ap.add_argument("--framework", choices=["AS", "Ind AS"])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = answer(args.question, {"level": args.level, "subject": args.subject,
                                 "framework": args.framework}, args.k)
    if args.json:
        res.pop("llm", None)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    print(res["answer"])
    print(f"\n-- {len(res['citations'])} sources cited, {res['tokens']} tokens, {res['seconds']}s")
    for c in res["citations"]:
        print(f"   {c['tag']}  {c['chunk_id']}")


if __name__ == "__main__":
    main()
