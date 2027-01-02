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

import calc
import config
import llm
from plain_text import from_latex
from templates import find as find_templates
from templates import format_templates

SYSTEM = """You answer questions for ICAI CA Intermediate and CA Final students using ONLY the numbered sources provided.

Rules:
- Every factual sentence ends with the source number(s) it comes from, like [2] or [1][4]. Never cite a source that does not support the sentence.
- Use only the sources. If they do not cover part of the question, say exactly which part cannot be answered from the study material. Do not use outside knowledge.
- AS (CA Inter, Accounting Standards) and Ind AS (CA Final) are different frameworks. Do not mix them unless the question asks for a comparison; if you compare, label which framework each point belongs to.
- For numerical questions, show the working step by step and cite the source of every rate, threshold or limit you use.
- Be concise and exam-oriented."""
SYSTEM_V2_RULES = """
- Work out every computation and journal entry in full; never refuse to compute.
- Cite only facts/rules taken from the sources; don't cite your own calculations or method statements."""
# v3 separates RULES (sources only; the only thing that may be "not in the material") from
# ARITHMETIC (always done). v1/v2 mixed the two, and Haiku declined to compute.
SYSTEM_V3 = """You answer questions for ICAI CA Intermediate and CA Final students from the numbered sources provided.

Rules:
- Legal and accounting rules, rates, thresholds and limits must come from the sources, never from memory. If a rule, rate or threshold the question needs is not in the sources, name that missing rule in one sentence and answer everything else.
- Arithmetic on the question's own figures must ALWAYS be completed in full, step by step, down to the final figures and any journal entries asked for. The sources do not need to contain the same example or the question's figures. If a fact is open or a treatment has more than one reading, state your assumption explicitly ("Assumption: ...") and finish the computation on it.
- Every sentence that states a rule or fact taken from the sources ends with the source number(s) it comes from, written exactly like [2] or [1][4]. Cite the source of every rate, threshold or limit you use. Never cite a source that does not support the sentence, and do not cite your own calculations, assumptions or method statements.
- AS (CA Inter, Accounting Standards) and Ind AS (CA Final) are different frameworks. Do not mix them unless the question asks for a comparison; if you compare, label which framework each point belongs to.
- Be concise and exam-oriented."""
# v4 = v3 + a calculator (calc.py works out the CALC blocks) + method templates (templates.py) +
# one section per checklist item (Phase 5 passes its sub-questions).
SYSTEM_V4 = SYSTEM_V3.replace("\n- Be concise and exam-oriented.", """
- Never do arithmetic yourself. Write EVERY computation as named steps in a CALC block, one step per line, and a calculator fills in the results:
<CALC>
net_assets = 5,40,000 + 60,000 - 30,000   # Net assets acquired [2]
nci = net_assets * 20%   # Non-controlling interest
</CALC>
  A step may use only numbers, the names of earlier steps, + - * / %, parentheses and round(x, decimals): no words, units, conditions or functions. Do not write the result of a step. Everywhere else (sentences, tables, journal entries, totals) put a computed figure as {{name}}, e.g. "NCI is {{nci}}", never as a number you worked out. You do not see the results, so where the sign decides the wording write both, e.g. "Goodwill / (capital reserve)". Every balancing figure and final total is a step too, never the words "balancing figure". Put the CALC blocks before the tables that use them, never inside a table.
- METHOD TEMPLATES, if given, are solved examples from the study material. Pick the one that fits the question and follow its method, order of steps and presentation. Never use their figures or names, and never cite them: they have no source number.
- If a CHECKLIST is given, write one section per item, in its order, headed with the item's number and a short title. Then add anything the question asks that the checklist leaves out. Do not mention the templates, the checklist or the calculator in the answer.
- Be concise and exam-oriented.""")
SYSTEMS = {"v1": SYSTEM, "v2": SYSTEM + SYSTEM_V2_RULES, "v3": SYSTEM_V3, "v4": SYSTEM_V4}
if config.ANSWER_PROMPT not in SYSTEMS:
    raise RuntimeError(f"ANSWER_PROMPT must be one of {sorted(SYSTEMS)}, not {config.ANSWER_PROMPT!r}")
# Gemini and NVIDIA models only: they write LaTeX, which the page cannot show. plain_text.py cleans up what still slips through.
NO_LATEX = ("\n- Write formulas and figures as plain text, e.g. 1,03,500 x 15/115 = 13,500. "
            "Never use LaTeX commands or $ signs around a formula.")
SYSTEM_V1 = SYSTEM
SYSTEM = SYSTEMS[config.ANSWER_PROMPT]
# The app's prompt (checked=True): the framework follows from the question's level instead of being left open.
_FRAMEWORKS = re.compile(r"- AS \(CA Inter, .*")
FRAMEWORK_RULE = """- AS (CA Inter, Accounting Standards) and Ind AS (CA Final) are different frameworks. Never mix them. Take the framework from the question: AS when it is a CA Inter question, names an AS or says the entity follows AS; Ind AS when it is a CA Final question, names an Ind AS or says Ind AS applies. If an accounting question does not show which one, or asks for a comparison, state both briefly, each labelled, as far as the sources cover them. If the sources cover only one, say which one the answer follows."""
SYSTEM_CHECKED = _FRAMEWORKS.sub(lambda _: FRAMEWORK_RULE, SYSTEM)


def citation_parts(c: dict) -> tuple[str, str, str, str]:
    """(level, subject, chapter-unit, para) of a chunk."""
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
    return level, subject, loc, para


def citation_tag(c: dict) -> str:
    """[level / subject / chapter-unit / para] as required by the PRD."""
    return "[" + " / ".join(citation_parts(c)) + "]"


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


def build_user_prompt(question: str, chunks: list[dict], budget: int | None = None,
                      model: str = config.LLM_MODEL, extra: str = "") -> tuple[str, list[dict]]:
    """Drop the lowest-ranked chunks until the prompt fits (keeps >= 1). For Haiku, Gemini and
    NVIDIA the sources may take HAIKU_SOURCE_TOKEN_BUDGET; for the others system + user must fit PROMPT_TOKEN_BUDGET, or
    `budget` if given. extra (templates, checklist) goes between the sources and the question."""
    chunks = list(chunks)
    tail = f"\n\n===\n\n{extra}" if extra else ""
    if budget is None and llm.provider_of(model) in ("anthropic", *llm.FALLBACK_PROVIDERS):
        while len(chunks) > 1 and _n_tokens(format_sources(chunks)) > config.HAIKU_SOURCE_TOKEN_BUDGET:
            chunks.pop()
        return f"Sources:\n\n{format_sources(chunks)}{tail}\n\n===\n\nQuestion: {question}", chunks
    budget = budget or config.PROMPT_TOKEN_BUDGET
    while True:
        user = f"Sources:\n\n{format_sources(chunks)}{tail}\n\n===\n\nQuestion: {question}"
        if len(chunks) <= 1 or _n_tokens(SYSTEM) + _n_tokens(user) <= budget:
            return user, chunks
        chunks.pop()


def _extra_prompt(units: list[list[dict]], checklist: list[str]) -> str:
    parts = []
    if units:
        parts.append("METHOD TEMPLATES (for the method only; not sources, never cite):\n\n" + format_templates(units))
    if checklist:
        parts.append("CHECKLIST (one section per item):\n" + "\n".join(f"{i}. {q}" for i, q in enumerate(checklist, 1)))
    return "\n\n===\n\n".join(parts)


def generate(question: str, chunks: list[dict], model: str = config.LLM_MODEL, retriever=None,
             checklist: list[str] | None = None, on_fallback=None, checked: bool = False, progress=None) -> dict:
    """retriever (to look up method templates) and checklist (Phase 5's sub-questions) are used by
    the v4 prompt only. on_fallback: see llm.with_haiku_fallback; the prompt is built again for Haiku,
    which has its own source budget. checked (the app): verify.py checks the answer's figures and references and
    repairs the parts it calls uncovered, in place of the string-match warnings; progress gets its stages."""
    out = llm.with_haiku_fallback(
        lambda m, **kw: _generate(question, chunks, m, retriever, checklist, checked=checked, **kw), model, on_fallback)
    if checked:
        by_id = {c["chunk_id"]: c for c in chunks}
        apply_check(out, question, [by_id[i] for i in out["sources_sent"]], retriever, progress)
    return out


def apply_check(out: dict, question: str, sources: list[dict], retriever, progress=None) -> dict:
    """verify.finish on an answer (generate's or wide.py's result), written back into it."""
    import verify

    done = verify.finish(question, out["raw_answer"] or "", sources, retriever, progress)
    text, citations = resolve_citations(done["raw"], done["chunks"])
    out.update({"raw_answer": done["raw"], "answer": text, "citations": citations, "ungrounded_refs": done["flagged"],
                "sources_sent": [c["chunk_id"] for c in done["chunks"]], "verification": done["report"],
                "check_tokens": done["tokens"]})
    return out


def _generate(question: str, chunks: list[dict], model: str, retriever, checklist: list[str] | None,
              checked: bool = False, **chat_kw) -> dict:
    v4 = config.ANSWER_PROMPT == "v4"
    units = find_templates(question, retriever, chunks) if v4 and retriever is not None else []
    checklist = (checklist or []) if v4 else []
    extra = _extra_prompt(units, checklist)
    user, sent = build_user_prompt(question, chunks, model=model, extra=extra)
    optional = llm.provider_of(model) in llm.FALLBACK_PROVIDERS          # Gemini or NVIDIA: one call per question
    base = SYSTEM_CHECKED if checked else SYSTEM
    system = base + (NO_LATEX if optional else "")
    resp = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                    model=model, role="answer", **chat_kw)
    retried = False
    if resp.get("finish_reason") == "length" and len(sent) > 1 and not optional:
        # Output cut (the TPM cap left too little room after a long prompt): retry once
        # with fewer sources so the answer has RETRY_OUTPUT_TOKENS of room.
        budget = config.LLM_TPM_LIMIT - config.TPM_MARGIN - config.RETRY_OUTPUT_TOKENS
        user2, sent2 = build_user_prompt(question, sent, budget, extra=extra)
        if len(sent2) < len(sent):
            first = resp
            resp = llm.chat([{"role": "system", "content": base}, {"role": "user", "content": user2}],
                            model=model, max_tokens=config.RETRY_OUTPUT_TOKENS, role="answer", **chat_kw)
            for key in ("prompt_tokens", "completion_tokens", "seconds"):
                resp[key] += first[key]
            sent, retried = sent2, True
    chunks = sent
    text, calc_stats = calc.render(resp["text"]) if v4 else (resp["text"], None)
    raw = normalize_citation_marks(from_latex(text))
    answer, citations = resolve_citations(raw, chunks)
    ungrounded = [] if checked else ungrounded_references(raw, chunks)
    answer = flag_ungrounded(answer, ungrounded)
    # Listed in unverified_refs only, not appended to the answer text the judge reads.
    ungrounded = ungrounded + ([] if checked else assumed_rules(raw, chunks, question))
    step = {"calc": calc_stats, "templates": [[c["chunk_id"] for c in u] for u in units],
            "checklist": checklist, "model_text": resp["text"]} if v4 else None
    return {"answer": answer, "raw_answer": raw, "citations": citations, "llm": resp,
            "ungrounded_refs": ungrounded, "answer_step": step,
            "llm_seconds": resp["seconds"], "sources_sent": [c["chunk_id"] for c in chunks],
            "retried_truncated": retried or bool(resp.get("retried_cut")),
            "answer_truncated": bool(resp.get("truncated"))}


# ---------------------------------------------------------------------------- Phase 6 grounding
# A reference in the answer is grounded when at least one chunk it cites contains it.
#   standards (AS n, Ind AS n, SA n, SQC/SRE/SAE/SRS n): same standard named in a cited chunk
#   sections: "Section n(x)" / "u/s n" / bare "under 40A(2)"; with a subsection, the cited chunk
#   must contain n(x); without one, a section ref with that number (any Act)
#   rules: "Rule n" named in a cited chunk
_BARE_SEC_RE = re.compile(r"\b(?:under|u/s\.?|as per)\s+(?P<n>\d{1,3}[A-Z]{1,3})(?P<sub>(?:\s?\([0-9A-Za-z]{1,5}\))*)")


def _first_sub(sub: str) -> str:
    m = re.match(r"\s?\(([0-9A-Za-z]{1,5})\)", sub or "")
    return m.group(1) if m else ""


def references_in(text: str) -> list[dict]:
    """[{label, kind, key, sub}] for every standard / section / rule reference in text."""
    import refs

    out = []
    for m in refs._STD_RE.finditer(text):
        if m.group("ind"):
            key = f"Ind AS {int(m.group('ind_n'))}"
        elif m.group("as_n"):
            key = f"AS {int(m.group('as_n'))}"
        else:
            key = f"{m.group('std')} {int(m.group('std_n'))}"
        out.append({"label": key, "kind": "standard", "key": key, "sub": ""})
    for rx in (refs._SEC_RE, _BARE_SEC_RE):
        for m in rx.finditer(text):
            more = m.groupdict().get("more") or ""
            for i, n in enumerate(refs._expand_more(m.group("n"), more)):
                sub = _first_sub(m.group("sub")) if i == 0 else ""
                out.append({"label": f"Section {n}" + (f"({sub})" if sub else ""), "kind": "section",
                            "key": n, "sub": sub})
    for m in refs._RULE_RE.finditer(text):
        out.append({"label": f"Rule {m.group('n')}", "kind": "rule", "key": m.group("n"), "sub": ""})
    seen, uniq = set(), []
    for r in out:
        if (r["kind"], r["key"], r["sub"]) not in seen:
            seen.add((r["kind"], r["key"], r["sub"]))
            uniq.append(r)
    return uniq


def ungrounded_references(raw_answer: str, chunks: list[dict]) -> list[str]:
    """Labels of references in the answer that no cited chunk contains."""
    cited = sorted({int(n) for n in re.findall(r"\[(\d{1,2})\]", raw_answer) if 1 <= int(n) <= len(chunks)})
    texts = [chunks[n - 1]["text"] for n in cited]
    have = [references_in(t) for t in texts]
    missing = []
    for r in references_in(raw_answer):
        if r["kind"] == "section" and r["sub"]:
            pat = re.compile(rf"(?<![0-9A-Za-z]){re.escape(r['key'])}\s?\({re.escape(r['sub'])}\)")
            ok = any(pat.search(t) for t in texts)
        else:
            ok = any(h["kind"] == r["kind"] and h["key"] == r["key"] for hs in have for h in hs)
        if not ok:
            missing.append(r["label"])
    return missing


# A rule from memory passed off as an assumption: "Assumption: CA fees attract reverse charge",
# "standard treatment: ...". Assumptions about the question's facts are fine and are not flagged.
_ASSUMED = re.compile(r"\bassum(?:e|ed|es|ing|ption|ptions)\b|\b(?:standard|usual|normal|customary|general|common)\s+(?:\w+\s+)?"
                      r"(?:treatments?|practice|rules?|methods?|approach|adjustments?|order)\b", re.I)
_RULE_WORD = re.compile(r"\b(?:rules?|treatments?|practice|taxable|exempt\w*|reverse[- ]charge|rcm|liable|set[- ]off|capitalis\w+|"
                        r"credited to|debited to|transferred to|written off|deductib\w+|disallow\w+|"
                        r"eligible|ineligible|adjusting event|extraordinary|nature of (?:purchase|merger)|methods?|approach|adjustments|"
                        r"excluded from|included in the (?:cost|value)|is a supply)\b", re.I)
_RATE_WORD = re.compile(r"\b(?:rates?|gst|cgst|sgst|igst|tds|tcs|tax|cess|surcharge|depreciation)\b", re.I)
_ABOUT_ASSUMPTIONS = re.compile(r"\b(?:those|these|the|key|several|under|stated) assumptions\b|state (?:an|the|my) assumption", re.I)
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|per\s?cent)", re.I)
_PLAIN_WORDS = set("assumption assumptions assumed assume assuming standard usual normal customary general common treatment "
                   "treatments practice rule rules approach therefore because since where which that this these those with from "
                   "into would should have been being each other than then they their there question sources source state "
                   "stated given does not amount total following shown below above basis applied apply taken only also".split())


def _word_stems(text: str) -> set[str]:
    return {w[:6] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _PLAIN_WORDS}


def assumed_rules(raw_answer: str, chunks: list[dict], question: str) -> list[str]:
    """Sentences that label a rule or rate "assumption" / "standard treatment" when no source sent
    to the model has it. In a source = a rate that appears there (or in the question), and one
    passage of three lines holding most of the sentence's words that are not from the question.
    A word test, so it can miss or over-flag. Sentences citing a source are left to the citation check."""
    passages = []
    for c in chunks:
        lines = [ln for ln in c["text"].splitlines() if ln.strip()]
        passages += [_word_stems(" ".join(lines[i:i + 3])) for i in range(len(lines))]
    rates = {float(x) for t in [question, *(c["text"] for c in chunks)] for x in _PCT.findall(t)}
    asked, out = _word_stems(question), []
    for s in re.split(r"\n+|(?<=[.;])\s+(?=[A-Z(*\[])", raw_answer):
        if not _ASSUMED.search(s) or _ABOUT_ASSUMPTIONS.search(s) or re.search(r"\[\d{1,2}\]", s):
            continue
        new_rate = _RATE_WORD.search(s) and any(float(x) not in rates for x in _PCT.findall(s.split("=")[0]))
        words = _word_stems(s) - asked
        rule = _RULE_WORD.search(s) and len(words) >= 2
        found = rule and max((len(words & p) / len(words) for p in passages), default=0) >= 0.6
        if new_rate or (rule and not found):
            text = re.sub(r"\s+", " ", s).strip(" -*|#•")
            out.append("Assumed, not in the sources: " + (text if len(text) <= 160 else text[:157] + "..."))
    return out


def flag_ungrounded(answer_text: str, labels: list[str]) -> str:
    return answer_text + "".join(f"\n\nUnverified reference: {x}" for x in labels)


_SOURCE_MARK = re.compile(
    r"\[\s*sources?\s*(\d{1,2}(?![\d.(])(?:\s*(?:,|;|&|and)\s*(?:sources?\s*)?\d{1,2}(?![\d.(]))*)([^\[\]]*)\]", re.I)


def normalize_citation_marks(text: str) -> str:
    """Rewrite other citation styles as [2]: gpt-oss's 【2】 / 【2†L5】 (often inside tables) and
    Haiku's [Source 2], [Sources 1, 2], [Source 1, Source 2], [Source 5 & question]. Only the
    leading source numbers count: a paragraph number later in the bracket is not a source."""
    text = re.sub(r"【\s*(\d{1,2})(?:\s*†[^】]*)?\s*】", r"[\1]", text)
    def source_mark(m):
        tail = m.group(2).strip()                # "[Source 1 shows X]": keep a real remark as text
        return "".join(f"[{n}]" for n in re.findall(r"\d+", m.group(1))) + \
            (f" ({tail})" if len(tail.split()) > 3 else "")

    text = _SOURCE_MARK.sub(source_mark, text)
    return re.sub(r"\[(\d{1,2})(?:\s*,\s*(\d{1,2}))+\]",                 # [1, 3] -> [1][3]
                  lambda m: "".join(f"[{n}]" for n in re.findall(r"\d{1,2}", m.group(0))), text)


def answer(question: str, filters: dict | None = None, k: int = config.FINAL_K,
           retriever=None) -> dict:
    from retrieve import Retriever

    retriever = retriever or Retriever(("study",))
    t0 = time.time()
    trace: dict = {}
    chunks = retriever.retrieve(question, filters, k, trace)
    out = generate(question, chunks, retriever=retriever)
    out.update({
        "question": question,
        "retrieved": [c["chunk_id"] for c in chunks],
        "trace": {"retrieval": trace,
                  "sources_dropped": len(chunks) - len(out["sources_sent"]),
                  "retried_truncated": out["retried_truncated"],
                  "answer_truncated": out.get("answer_truncated", False),
                  "ungrounded_refs": out["ungrounded_refs"],
                  **({"answer_step": out["answer_step"]} if out.get("answer_step") else {})},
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
