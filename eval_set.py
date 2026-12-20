"""Build the evaluation set from the official Suggested Answers (PRD "Evaluation").

Steps:
  extract  - parse every Suggested Answers file into question/answer pairs at sub-part
             level ("May 24 | Advanced Accounting | Q2(b)"), skipping MCQ case scenarios
             and the examiners' comments section.  -> data/eval/candidates.jsonl
  propose  - shortlist candidates per question type with heuristics, then ask the LLM to
             classify each and propose gold source chapters from the chapter catalog
             (titles only: the retriever under test is NOT used, to avoid biasing gold).
             Picks 8 single-doc, 10 cross-doc, 10 multi-hop, 8 numerical.
             -> data/eval/eval_set.jsonl + data/eval/eval_set_review.md for hand review

Gold sources must be checked by hand: edit `gold_docs` in eval_set.jsonl
(list of doc_ids from data/eval/catalog.json) and set "reviewed": true.

Usage:
    python eval_set.py extract
    python eval_set.py propose [--seed 11]
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict

import config
from chunk import canonical_paper, clean_pages

EVAL_DIR = config.DATA_DIR / "eval"
CANDIDATES = EVAL_DIR / "candidates.jsonl"
CATALOG = EVAL_DIR / "catalog.json"
EVAL_SET = EVAL_DIR / "eval_set.jsonl"
REVIEW = EVAL_DIR / "eval_set_review.md"
TARGETS = {"single-doc": 8, "cross-doc": 10, "multi-hop": 10, "numerical": 8}

_Q_RE = re.compile(r"^question\s*(?:no\.?)?\s*(\d+)\s*$", re.I)
_A_RE = re.compile(r"^answers?\s*$", re.I)
_COMMENT_RE = re.compile(r"^question\s*\d+\s*\.?\s*\([a-z]\)\s+\w", re.I)   # examiners' comments
_STOP_RE = re.compile(r"^(part\s*i\b(?!i)|case scenario|multiple choice|answer key)", re.I)
_PAPER_RE = re.compile(r"^PAPER\s*[–\-:]?\s*(\w+)\s*[:–\-]\s*(.+)$", re.I)
_SECTION_RE = re.compile(r"^SECTION\s*[–\-]?\s*([AB])\s*[:–\-]\s*(.+)$", re.I)
_SUB_RE = re.compile(r"^\(([a-e])\)\s*")
_MARKS_RE = re.compile(r"\((\d+)\s*Marks?\)", re.I)


# --------------------------------------------------------------------------
# extract
# --------------------------------------------------------------------------
def _split_subparts(lines: list[str]) -> dict[str, str]:
    parts: dict[str, list[str]] = defaultdict(list)
    cur, skipping = "", False
    for l in lines:
        m = _SUB_RE.match(l)
        if m and (m.group(1) == "a" or (cur and ord(m.group(1)) == ord(cur) + 1)):
            cur, skipping = m.group(1), False
            l = l[m.end():]
        elif l.strip().upper() == "OR":
            skipping = True          # alternative question: the answer covers the first one
            continue
        if not skipping:
            parts[cur].append(l)
    return {k: "\n".join(v).strip() for k, v in parts.items() if "\n".join(v).strip()}


def extract() -> list[dict]:
    docs: dict[str, list[dict]] = defaultdict(list)
    with config.PAGES_PATH.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["doc_type"] == "suggested_answer":
                docs[r["doc_id"]].append(r)

    items = []
    for doc_id, pages in docs.items():
        pages.sort(key=lambda r: r["page"])
        session = pages[0]["exam_session"]
        subject, part = canonical_paper(pages[0]["subject"])
        cleaned = clean_pages([p["text"] for p in pages])
        state = {"q": None, "mode": None, "qlines": [], "alines": [], "page": None}

        def flush():
            if state["q"] and state["alines"]:
                qs, ans = _split_subparts(state["qlines"]), _split_subparts(state["alines"])
                for sub in sorted(set(qs) | set(ans)) or [""]:
                    q, a = qs.get(sub) or qs.get(""), ans.get(sub) or ans.get("")
                    # A shared scenario before "(a)" belongs to every sub-part.
                    if sub and qs.get("") and qs.get(sub):
                        q = f"{qs['']}\n{qs[sub]}"
                    if not q or not a or len(a.split()) < 20:
                        continue
                    marks = _MARKS_RE.search(q)
                    items.append({
                        "id": f"{session} | {subject}{' ' + part if part else ''} | Q{state['q']}{sub}",
                        "source_doc": doc_id, "page": state["page"], "exam_session": session,
                        "subject": subject, "part": part, "level": pages[0]["level"],
                        "question": _MARKS_RE.sub("", q).strip(), "official_answer": a,
                        "marks": int(marks.group(1)) if marks else None,
                    })
            state.update(q=None, mode=None, qlines=[], alines=[])

        for page, lines in zip(pages, cleaned):
            for raw in lines:
                s = re.sub(r"\s+", " ", raw).strip()
                if not s:
                    continue
                m = _PAPER_RE.match(s)
                if m and s.isupper():
                    flush()
                    subject, part = canonical_paper(m.group(2))
                    continue
                m = _SECTION_RE.match(s)
                if m and s.isupper():
                    flush()
                    name = m.group(2).lower()
                    if subject in ("Taxation", "Section A Taxation", "Section B Taxation"):
                        subject = f"Section {m.group(1).upper()} Taxation"
                    elif "financial management" in name:
                        part = "FM"
                    elif "strategic management" in name:
                        part = "SM"
                    continue
                if _COMMENT_RE.match(s) or _STOP_RE.match(s):
                    flush()
                    continue
                m = _Q_RE.match(s)
                if m:
                    flush()
                    state.update(q=int(m.group(1)), mode="q", page=page["page"])
                    continue
                if _A_RE.match(s) and state["q"]:
                    state["mode"] = "a"
                    continue
                if state["mode"] == "q":
                    state["qlines"].append(s)
                elif state["mode"] == "a":
                    state["alines"].append(s)
        flush()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with CANDIDATES.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    by = Counter(it["subject"] + (f" ({it['part']})" if it["part"] else "") for it in items)
    print(f"{len(items)} Q/A pairs from {len(docs)} files -> {CANDIDATES}")
    for k, v in by.most_common():
        print(f"  {v:4d}  {k}")
    return items


# --------------------------------------------------------------------------
# propose
# --------------------------------------------------------------------------
_TITLE_SKIP_RE = re.compile(r"^(C\s*H\s*A\s*P\s*T\s*E\s*R|[\d.\s]+)$", re.I)
_TITLE_STOP_RE = re.compile(r"^(learning outcomes|chapter overview|the section numbers|after studying)", re.I)


def page_one_title(text: str) -> str | None:
    """Chapter title = leading caps lines of page 1, after "CHAPTER" and the number."""
    from chunk import is_caps_heading

    parts = []
    for raw in text.splitlines():
        s = re.sub(r"\s+", " ", raw).strip()
        if not s or _TITLE_SKIP_RE.match(s):
            continue
        if _TITLE_STOP_RE.match(s) or not is_caps_heading(s.rstrip(",&")):
            if parts:
                break
            continue            # stray glyphs before the title ("f 14", "IT")
        parts.append(s)
    title = " ".join(parts)
    m = re.search(r"\bUNIT\s*[-–]?\s*\w+\s*[:–-]\s*", title)
    title = title[m.end():] if m else title              # drop "ADVANCED ACCOUNTING UNIT 2:"
    title = re.sub(r"^C\s*H\s*A\s*P\s*T\s*E\s*R\s*", "", title).strip(" :")
    return title[:110] or None


def build_catalog() -> dict[str, dict]:
    """doc_id -> {level, subject, part, chapter, unit, title} for study material."""
    first_page: dict[str, str] = {}
    with config.PAGES_PATH.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["doc_type"] == "study_material" and r["page"] == 1:
                first_page[r["doc_id"]] = r["text"]
    cat: dict[str, dict] = {}
    with config.CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["doc_type"] != "study_material" or c["doc_id"] in cat:
                continue
            title = page_one_title(first_page.get(c["doc_id"], ""))
            if not title:   # fall back to the first long breadcrumb entry
                title = next((h for h in c["heading_path"] if len(h) > 12), None) or c["text"][:80]
                title = re.sub(r"^(CHAP\s*TER|UNIT\s*\d*)\s*", "", title).strip()[:110]
            cat[c["doc_id"]] = {k: c[k] for k in ("level", "subject", "part", "chapter", "unit")}
            cat[c["doc_id"]]["title"] = title
    CATALOG.write_text(json.dumps(cat, ensure_ascii=False, indent=1), encoding="utf-8")
    return cat


_REF_RE = re.compile(r"\b(Ind AS|AS|SA|SQC|SRE|SAE|SRS)\s?\d{1,4}\b|\bsection\s+\d+[A-Z]*|\bschedule\s+[IVX]+\b", re.I)


def act_mismatch(it: dict) -> bool:
    """Income-tax Q&A (all sessions, May 24 to May 26) is on the Income-tax Act, 1961; the
    Inter study material is on the Income-tax Act, 2025 (new section numbers, "tax year").
    Tagged so metrics can be reported with and without these questions."""
    return it["subject"] == "Section A Taxation"


def heuristic_type(it: dict) -> str:
    a, q = it["official_answer"], it["question"]
    numbers = len(re.findall(r"\d[\d,]{3,}", a))
    refs = len(set(m.group(0).lower() for m in _REF_RE.finditer(a + " " + q)))
    if numbers >= 6:
        return "numerical"
    if refs >= 2:
        return "multi-hop"
    if len(a.split()) > 250:
        return "cross-doc"
    return "single-doc"


PROPOSE_SYSTEM = """You help build a retrieval benchmark over ICAI CA study material.
Given an exam question, its official answer, and a catalog of study-material documents, return JSON:
{"type": one of "single-doc" | "cross-doc" | "multi-hop" | "numerical",
 "gold_docs": [doc_id, ...],   // 1-4 catalog doc_ids a student would need to read to write the official answer
 "reason": "<one sentence>"}
Type definitions:
- single-doc: one concept from one chapter.
- cross-doc: needs two different chapters or subjects (e.g. auditing + Companies Act).
- multi-hop: the answer depends on a specific referenced standard or section (AS/SA/section of an Act) that must be looked up.
- numerical: a computation with rates, thresholds or limits.
Only use doc_ids that appear in the catalog."""


def propose(seed: int) -> None:
    import llm

    items = [json.loads(l) for l in CANDIDATES.open(encoding="utf-8")]
    cat = build_catalog()
    rng = random.Random(seed)

    # Shortlist ~2x the target per heuristic type, spread over subjects and sessions.
    pools: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        pools[heuristic_type(it)].append(it)
    shortlist = []
    for t, n in TARGETS.items():
        pool = pools[t][:]
        rng.shuffle(pool)
        picked, per_subject = [], Counter()
        for it in pool:
            if per_subject[it["subject"]] < max(2, (2 * n) // 5):
                picked.append(it)
                per_subject[it["subject"]] += 1
            if len(picked) >= 2 * n:
                break
        shortlist += picked
    print(f"shortlist: {len(shortlist)} candidates; asking {config.LLM_MODEL} for type + gold")

    level_cat = {}
    for doc_id, d in cat.items():
        level_cat.setdefault(d["level"], []).append(
            f"{doc_id} | {d['subject']}{' (' + d['part'] + ')' if d['part'] else ''} | "
            f"ch {d['chapter']}{' u' + d['unit'] if d['unit'] else ''} | {d['title']}")

    proposed = []
    for n, it in enumerate(shortlist, 1):
        catalog_txt = "\n".join(level_cat[it["level"]])
        user = (f"Catalog ({it['level']}):\n{catalog_txt}\n\n===\nPaper: {it['subject']}\n"
                f"Question:\n{it['question'][:3000]}\n\nOfficial answer:\n{it['official_answer'][:3000]}")
        try:
            resp = llm.chat([{"role": "system", "content": PROPOSE_SYSTEM},
                             {"role": "user", "content": user}], json_mode=True,
                            reasoning_effort="low", max_tokens=1500)
            out = json.loads(resp["text"])
        except Exception as exc:
            print(f"  [{n}] {it['id']}: failed ({exc})")
            continue
        gold = [d for d in out.get("gold_docs", []) if d in cat]
        if not gold:
            continue
        proposed.append({**it, "type": out.get("type"), "heuristic_type": heuristic_type(it),
                         "gold_docs": gold, "gold_reason": out.get("reason", ""),
                         "act_mismatch": act_mismatch(it), "reviewed": False})
        print(f"  [{n}/{len(shortlist)}] {out.get('type'):10s} {it['id']}  -> {gold}")

    # Final pick per LLM type, spread over subjects.
    final = []
    for t, n in TARGETS.items():
        pool = [p for p in proposed if p["type"] == t]
        per_subject, picked = Counter(), []
        for p in sorted(pool, key=lambda p: rng.random()):
            if per_subject[p["subject"]] < 3:
                picked.append(p)
                per_subject[p["subject"]] += 1
            if len(picked) == n:
                break
        if len(picked) < n:
            print(f"[warn] only {len(picked)}/{n} {t} questions")
        final += picked

    with EVAL_SET.open("w", encoding="utf-8") as f:
        for i, p in enumerate(final, 1):
            p["qid"] = f"q{i:02d}"
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    write_review(final, cat)
    print(f"\n{len(final)} questions -> {EVAL_SET}\nreview sheet -> {REVIEW}")
    print(Counter(p["type"] for p in final))


def write_review(final: list[dict], cat: dict) -> None:
    with REVIEW.open("w", encoding="utf-8") as f:
        f.write("# Eval set: gold-source review\n\n"
                "For each question, check the proposed gold chapters. Fix `gold_docs` in "
                "`eval_set.jsonl` and set `reviewed: true`. Doc ids are listed in `catalog.json`.\n\n")
        for p in final:
            f.write(f"## {p['qid']} · {p['type']} · {p['id']}\n\n")
            f.write(f"**Question:** {p['question'][:1200]}\n\n")
            f.write(f"**Official answer (start):** {p['official_answer'][:600]}…\n\n")
            f.write("**Proposed gold:**\n")
            for d in p["gold_docs"]:
                c = cat[d]
                f.write(f"- `{d}`: {c['subject']} ch {c['chapter']}"
                        f"{' u' + c['unit'] if c['unit'] else ''}, {c['title']}\n")
            f.write(f"\n_Why:_ {p['gold_reason']}\n\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["extract", "propose"])
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    extract() if args.step == "extract" else propose(args.seed)


if __name__ == "__main__":
    main()
