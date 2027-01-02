"""After the answer: check its figures and references, and repair the parts it calls "not covered".

  1. check(): code lists every rate, amount, period, date and section / rule / standard number in the answer that is
     not in the question (claims()), and one Haiku call says for each which source states it, in which words. Code
     then confirms that the numbers really are in that source. Results of the answer's own calculations pass.
       in a source the answer cites    nothing to do
       in another source it was given  the missing citation is added
       in no source                    the sentence is rewritten to say the material does not give it; when that
                                       would break a calculation, it is marked "not confirmed by the sources"
  2. repair(), only with COVERAGE_REPAIR=1 (off by default): for each part of the question the answer says the sources do not cover: one targeted search. Then
     one Haiku call rewrites only the sentences that depend on those parts. Their figures go through check() too.

The sentences are numbered, so a change always lands on the sentence it is meant for; everything else in the
answer stays as the answer model wrote it. If a call fails, the answer stays as it is and is marked unchecked.

    finish(question, raw_answer, chunks, retriever, progress) -> {raw, chunks, flagged, report, tokens}
"""
from __future__ import annotations

import json
import re
from datetime import datetime

import config
import llm

MAX_REPAIRS = 5              # parts searched for per answer, one search each
REPAIR_CHUNKS = 3            # new chunks per part
MAX_ITEMS = 60               # figures and references checked per answer

CHECK = """You check an answer to an ICAI CA exam question against the numbered study-material sources it was written from. The answer is split into numbered sentences (S1, S2, ...). ITEMS lists the figures and references in it (C1, C2, ...), each with its sentences. Fill in three lists.

1. items: exactly one entry for EVERY item of ITEMS, in order:
- c: the item's number.
- about: what the answer uses it for, in a few words, e.g. "cap on buy-back by board resolution".
- kind: "rule" when the answer states it as law, standard or study-material fact, also when it "assumes" a rate or rule; "question" when the question gives it, in its text, tables or notes; "calculated" when the answer worked it out from other figures or counted it between two dates; "other" for anything else, e.g. a number in a sentence that says the sources do not give it.
- source: for kind "rule", the number of the source that states it for the same rule. Read all the sources before giving 0 = no source states it. Wording may differ (10% = 10 per cent = one-tenth; Rs. 1 lakh = 1,00,000). The same number in a source about a different rule does not count.
- quote: the exact words of that source that state it, at most 12 words; "" when source is 0.
2. fixes: one entry for every sentence that states an item with kind "rule" and source 0:
- sentence: its number.
- rewrite: the sentence without that item, saying that the study material found does not give it. Keep everything else in the sentence, its [n] marks and its formatting. Add no new fact or number. Give "" when a calculation in the answer uses the item.
3. not_covered: every part of the QUESTION for which the answer says the sources do not give or cover the rule it needs, one entry per missing rule. [] when the answer says no such thing, or says it only about something the question does not ask. An assumption about facts that the question leaves open does not belong here, nor does a rule the answer states or applies.
- sentences: the numbers of the sentences that say so, or that assume something because of it.
- part: the missing part as one self-contained question, without the scenario's names.
- query: a short search query for it in the technical words the study material would use."""

_INTS = {"type": "array", "items": {"type": "integer"}}


def _list_of(**props) -> dict:
    return {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}}


_STR, _INT = {"type": "string"}, {"type": "integer"}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items", "fixes", "not_covered"], "properties": {
    "items": _list_of(c=_INT, about=_STR, kind={"type": "string", "enum": ["rule", "question", "calculated", "other"]}, source=_INT, quote=_STR),
    "fixes": _list_of(sentence=_INT, rewrite=_STR),
    "not_covered": _list_of(sentences=_INTS, part=_STR, query=_STR)}}

REPAIR = """You complete an answer to an ICAI CA exam question. The answer is split into numbered sentences (S1, S2, ...). It says the sources do not cover some parts of the question. A new search has added sources for those parts. Fill in two lists.

1. findings: one entry for each part, in order:
- part: its number (P1 = 1).
- source: the number of the source that states the rule this part needs; 0 when none does.
- quote: the exact words of that source that state the rule, at most 25 words; "" when source is 0.
- result: the rule applied to the very thing the question asks about, and the outcome. What a source says about another thing does not decide this one.
2. changes: the sentences that must change now, in line with the findings. Rewrite ONLY those.
Rules:
- If the sources now state the rule a part needs, replace the sentences that say it is not covered: state the rule, apply it to the question's facts, and finish any arithmetic it needs, step by step, in plain text. Also replace every other sentence whose figure, total or conclusion changes because of it, with the corrected figure.
- Use only the numbered sources. End every sentence that states a rule or fact with its source number(s), like [2]. Never cite a source that does not support the sentence.
- A sentence that also covers other parts keeps what it says about them. A sentence that is a table row stays one table row with the same columns.
- If the sources still do not state the rule for a part, change nothing for that part. The answer must not contradict itself: text and table say the same.
- Only add and correct: never remove a calculation, table, amount or conclusion, and never replace one with "not determined" or "not covered".
- Nothing about the search, and no sentence that needs no change.
Return JSON: {"findings": [...], "changes": [{"sentence": <number>, "text": "<the new text of that sentence; empty to remove it>"}]}. No change at all: "changes": []."""
REPAIR_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["findings", "changes"], "properties": {
    "findings": _list_of(part=_INT, source=_INT, quote=_STR, result=_STR), "changes": _list_of(sentence=_INT, text=_STR)}}


# ---------------------------------------------------------------- sentences
# a sentence ends at . ! ? (and its citation marks) before a capital, a digit, a bullet or a quote; never after "Rs." and the like
_END = re.compile(r"(?<=[.!?])(?:\s*\[\d{1,2}\])*\s+(?=[\"'(*₹A-Z0-9])")
_ABBR = re.compile(r"(?:\b(?:Rs|No|Nos|Sec|Sch|Ch|Art|Cl|Ltd|Pvt|Co|vs|v|viz|i\.e|e\.g|etc|Mr|Mrs|Ms|Dr|M/s|para|approx)|\b[A-Z]|(?:^|\s)\(?\d{1,2})\.$")


def split(raw: str) -> list[str]:
    """Pieces that join back to exactly raw. A line of a table, list or heading starts its own piece."""
    out = []
    for line in raw.splitlines(keepends=True):
        if line.lstrip().startswith("|"):
            out.append(line)
            continue
        start = 0
        for m in _END.finditer(line):
            if not _ABBR.search(line[start:m.start()]):
                out.append(line[start:m.end()])
                start = m.end()
        out.append(line[start:])
    return [x for x in out if x]


def _numbered(pieces: list[str]) -> str:
    return "\n".join(f"S{i}: {p.strip()}" for i, p in enumerate(pieces, 1) if p.strip())


# ---------------------------------------------------------------- evidence
_NUM = re.compile(r"\d+(?:\.\d+)?[A-Z]{0,3}(?![A-Za-z0-9])")
_UNITS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                                          "sixteen seventeen eighteen nineteen".split())}
_TENS = {w: str(i * 10) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}


def numbers(text: str) -> set[str]:
    """The numbers in a text, as digits: 1,00,000 = 1 lakh, 40A, ten = 10, one-tenth = 10."""
    t = re.sub(r"\[\d{1,2}\]", " ", text)
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    out = set()
    for m in _NUM.finditer(t):
        n = m.group(0)
        out.add(n.rstrip("0").rstrip(".") if "." in n else n)
        scale = re.match(r"\s*(lakhs?|lacs?|crores?|thousand)\b", t[m.end():], re.I)
        if scale and re.fullmatch(r"[\d.]+", n):
            unit = {"l": 100_000, "c": 10_000_000, "t": 1000}[scale.group(1)[0].lower()]
            out.add(f"{float(n) * unit:.0f}")
    both = re.compile(rf"\b({'|'.join(_TENS)})[ -]({'|'.join(list(_UNITS)[1:10])})\b")       # forty-five = 45, not 40 and 5
    out |= {str(int(_TENS[a]) + int(_UNITS[b])) for a, b in both.findall(t.lower())}
    for w in re.findall(r"[a-z]+", both.sub(" ", t.lower())):
        out |= {_UNITS[w]} if w in _UNITS else {_TENS[w]} if w in _TENS else set()
    if re.search(r"one[- ]tenth", t, re.I):
        out.add("10")
    return out


def _plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _states(chunk: dict, item: str, quote: str) -> bool:
    """The source has the quote (or nearly all its words: quotes come shortened) and the item's numbers; or it has all
    the item's numbers."""
    text = " > ".join(chunk.get("heading_path") or []) + "\n" + chunk["text"]
    need, words = numbers(item), _plain(quote).split()
    if need and need <= numbers(text):
        return True
    have = set(_plain(text).split())
    return bool(words) and (_plain(quote) in _plain(text) or sum(w in have for w in words) >= 0.9 * len(words) >= 4) \
        and bool(numbers(quote) & need or not need)


_WORDS = "(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ])?(?:one|two|three|four|five|six|seven|eight|nine)|ten|eleven|twelve|fifteen|eighteen|twenty|thirty|forty|sixty|ninety"
_MONTH = "Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
_CLAIM = re.compile(rf"""
    (?P<pct>\b\d+(?:\.\d+)?\s*(?:%|per\s?cent\b))
  | (?P<ref>\b(?:sections?|sec\.|u/s|rules?|regulations?|schedule|article|notification\s+no\.?|(?-i:Ind\s?AS|ICDS|AS|SA|SQC|SRE|SAE)|para(?:graph)?s?)
            \s*(?:\d+[A-Z]{{0,3}}(?:\.\d+)*|[IVX]+\b)(?:\s?\([0-9A-Za-z]{{1,5}}\))*)
  | (?P<date>\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH})\b(?:,?\s+\d{{4}})?)
  | (?P<time>\b(?:\d+|{_WORDS})\s+(?:working\s+)?(?:days?|weeks?|months?|years?|hours?)\b)
  | (?P<share>\b(?:one|two|three)[- ](?:half|thirds?|fourths?|fifths?|tenths?)\b)
  | (?P<amt>(?:₹|\bRs\.?)\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakhs?|crores?)\b)?|\b\d[\d,]*(?:\.\d+)?\s*(?:lakhs?|crores?)\b)
""", re.X | re.I)


def _found(text: str) -> dict[tuple, str]:
    """The figures and references in a text: {(kind, number): the words}. 10% = 10 per cent, but not 10 years."""
    out = {}
    for m in _CLAIM.finditer(text):
        kind, words = m.lastgroup, re.sub(r"\s+", " ", m.group(0)).strip()
        if kind == "ref":
            head, num = re.match(r"(.*?)\s*(\d.*|[IVX]+\b.*)$", words).groups()
            head = re.sub(r"[^a-z]", "", head.lower())
            key = (kind, "sec" if head == "us" else head[:5] if head.startswith(("ind", "not")) else head[:3], num.replace(" ", "").upper())
        elif kind == "amt":
            key = (kind, max(numbers(words), key=float, default=""))
        elif kind == "date":
            key = (kind, re.match(r"\d+", words).group(0), re.search(r" ([A-Za-z]{3})", words).group(1).lower())
        else:
            key = (kind, *sorted(numbers(words)), re.sub(r"[^a-z]", "", words.lower().split()[-1]).rstrip("s") if kind in ("time", "share") else "")
        out.setdefault(key, words)
    return out


def _next_to_given(key: tuple, given: dict) -> bool:
    """A date one day from a date of the question: 1 April after a year that ends on 31 March."""
    def day(k):
        try:
            return datetime.strptime(f"{k[1]} {k[2]} 2001", "%d %b %Y").timetuple().tm_yday
        except ValueError:                            # 29 February, or not a date
            return None
    days = {day(k) for k in given if k[0] == "date"} - {None}
    return key[0] == "date" and day(key) is not None and any((day(key) - d) % 365 in (1, 364) for d in days)


_STANDARD = re.compile(r"(?:Ind\s?AS|ICDS|AS|SA|SQC|SRE|SAE)\s*\d+[A-Z]?")


def _names_standard(chunk: dict, item: str) -> bool:
    """A standard's number belongs to one standard only, so a source that names it confirms it."""
    text = " > ".join(chunk.get("heading_path") or []) + "\n" + chunk["text"]
    text = re.sub(r"Indian Accounting Standards?(?:\s*\(Ind AS\))?\s*(?=\d)", "Ind AS ", text, flags=re.I)
    text = re.sub(r"(?<!Indian )Accounting Standards?(?:\s*\(AS\))?\s*(?=\d)", "AS ", text, flags=re.I)
    return bool(_STANDARD.fullmatch(item)) and next(iter(_found(item))) in _found(text)


def claims(pieces: list[str], question: str) -> list[dict]:
    """[{item, sentences}]: what there is to check. Not listed: what the question itself gives, periods counted between
    two dates, and amounts inside
    the working (a line with "=", or a table row without a source)."""
    given, out = _found(question), {}
    for s, p in enumerate(pieces, 1):
        working = "=" in p or (p.lstrip().startswith("|") and not re.search(r"\[\d{1,2}\]", p))
        for key, words in _found(p).items():
            if key in given or _next_to_given(key, given) or (key[0] == "amt" and (working or not re.search(r"\[\d{1,2}\]", p))):
                continue
            if key[0] == "time" and len(re.findall(rf"\b(?:{_MONTH})\b", p)) > 1:
                continue                              # counted from one date to another
            out.setdefault(key, {"item": words, "sentences": []})["sentences"].append(s)
    return list(out.values())[:MAX_ITEMS]


def cited_in(text: str, n_sources: int) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d{1,2})\]", text) if 1 <= int(n) <= n_sources}


# ---------------------------------------------------------------- the check
def _sources(chunks: list[dict], cited: set[int]) -> str:
    from answer import citation_tag

    def block(ns):
        return "\n\n".join(f"[{n}] {citation_tag(c)}\nSection: {' > '.join(c.get('heading_path') or [])}\n{c['text']}"
                           for n, c in ((n, chunks[n - 1]) for n in ns)) or "(none)"
    others = [n for n in range(1, len(chunks) + 1) if n not in cited]
    return f"Sources the answer cites:\n\n{block(sorted(cited))}\n\n===\n\nOther sources it was given but does not cite:\n\n{block(others)}"


_SRC = r"(?:(?<!at )sources?|excerpts?|extracts?|(?:study |provided |given )material|chunks?)"
_NOT = r"(?:not|no|nor|cannot|missing|lacks?|lacking|absent|without|silent|insufficient)"
_GAP = re.compile(rf"\b{_SRC}\b[^.]{{0,100}}\b{_NOT}\b|\b{_NOT}\b[^.]{{0,140}}\b{_SRC}\b", re.I)


def says_gap(piece: str) -> bool:
    """The sentence says that the sources do not give something."""
    return bool(_GAP.search(re.sub(r"\[\d{1,2}\]", "", piece)))


def check(question: str, pieces: list[str], chunks: list[dict]) -> dict:
    """{items: [{item, about, sentences, kind, source, quote, status}], fixes, not_covered, tokens}. status: supported
    (by a cited source), uncited (by another one), unsupported, unchecked (no verdict), or the kind when not a rule."""
    cited, todo = cited_in("".join(pieces), len(chunks)), claims(pieces, question)
    listed = "\n".join(f"C{i}: {c['item']} ({', '.join(f'S{s}' for s in c['sentences'])})" for i, c in enumerate(todo, 1)) or "(none)"
    resp = llm.chat([{"role": "system", "content": CHECK},
                     {"role": "user", "content": f"{_sources(chunks, cited)}\n\n===\n\nQuestion:\n{question}\n\n===\n\nAnswer:\n{_numbered(pieces)}"
                                                 f"\n\n===\n\nITEMS:\n{listed}"}],
                    model=config.VERIFY_MODEL, json_mode=True, role="verify", json_schema=SCHEMA)
    out = json.loads(resp["text"])                    # a reply that failed twice is empty: ValueError, "not checked"
    verdicts, items = {v["c"]: v for v in out["items"]}, []
    for i, c in enumerate(todo, 1):
        v = verdicts.get(i)
        if v is None:
            items.append({**c, "about": "", "kind": "rule", "source": 0, "quote": "", "status": "unchecked"})
            continue
        n = v["source"]
        if v["kind"] == "rule" and n and not (1 <= n <= len(chunks) and _states(chunks[n - 1], c["item"], v["quote"])):
            # the quote may be from another source than the number given
            n = next((j for j, x in enumerate(chunks, 1) if v["quote"] and _plain(v["quote"]) in _plain(x["text"])), 0)
        if v["kind"] == "rule" and not n:             # the bare name of a standard needs no citation of its own
            named = [j for j, x in enumerate(chunks, 1) if _names_standard(x, c["item"])]
            if named:
                items.append({**c, "about": v["about"], "kind": "rule", "source": min(named, key=lambda j: j not in cited), "quote": "", "status": "supported"})
                continue
        status = v["kind"] if v["kind"] != "rule" else "supported" if n in cited else "uncited" if n else "unsupported"
        items.append({**c, "about": v["about"], "kind": v["kind"], "source": n, "quote": v["quote"], "status": status})
    ok = range(1, len(pieces) + 1)
    return {"items": items, "fixes": {f["sentence"]: f["rewrite"].strip() for f in out["fixes"] if f["sentence"] in ok},
            "not_covered": [{**p, "sentences": [s for s in p["sentences"] if s in ok]} for p in out["not_covered"]
                            if p["query"].strip() and any(s in ok and says_gap(pieces[s - 1]) for s in p["sentences"])],
            "tokens": resp["prompt_tokens"] + resp["completion_tokens"]}


_LIST_MARK = re.compile(r"\s*(?:#{1,4}\s+|[-*\u2022]\s+|\d{1,2}[.)]\s+)?")


def _put(old: str, new: str) -> str:
    """new in the place of old: with the white space around old, so that the pieces still join, and its list mark."""
    mark, new = _LIST_MARK.match(old).group(0), new.strip()
    if not new:
        return "\n" if old.endswith("\n") else ""
    if mark.strip() and _LIST_MARK.match(new).group(0).strip():
        mark = mark[: len(mark) - len(mark.lstrip())]
    return mark + new + old[len(old.rstrip()):]


def _usable(old: str, new: str) -> bool:
    """A rewrite may take things out of a sentence, not put any in."""
    marks = lambda t: set(re.findall(r"\[\d{1,2}\]", t))                # noqa: E731
    return (bool(new) and "\n" not in new.strip() and len(new) <= 2 * len(old) + 120 and numbers(new) <= numbers(old) and marks(new) <= marks(old)
            and old.lstrip().startswith("|") == new.startswith("|") and old.count("|") == new.count("|"))


def _before_end(piece: str, mark: str) -> str:
    """Insert mark at the end of a sentence, before its full stop; in a table row, in the last cell that has text."""
    body, tail = piece.rstrip(), piece[len(piece.rstrip()):]
    if body.lstrip().startswith("|"):
        cells = body.split("|")
        i = max((i for i, c in enumerate(cells) if c.strip()), default=None)
        if i is None or re.fullmatch(r"[\s:|-]*", body):
            return piece
        cells[i] = cells[i].rstrip() + mark + " "
        return "|".join(cells) + tail
    m = re.search(r"(?<!\*)[.:;]?$", body)
    return body[: m.start()] + mark + body[m.start():] + tail


def apply(pieces: list[str], found: dict) -> tuple[list[str], list[dict], dict]:
    """Returns (pieces, the unsupported items still in them, counts)."""
    out, flagged = list(pieces), []
    counts = {"checked": sum(i["kind"] == "rule" for i in found["items"]), "cited_added": 0, "rewritten": 0, "flagged": 0}
    for it in found["items"]:
        if it["status"] == "uncited":
            for s in it["sentences"]:
                if f"[{it['source']}]" not in out[s - 1] and pieces[s - 1].strip()[:1] != "#":
                    out[s - 1] = _before_end(out[s - 1], f" [{it['source']}]")
                    counts["cited_added"] += 1
    for it in found["items"]:
        if it["status"] != "unsupported":
            continue
        left = []                                     # sentences that still state the item
        for s in it["sentences"]:
            new = found["fixes"].get(s, "")
            if out[s - 1] == pieces[s - 1] and _usable(pieces[s - 1], new):
                out[s - 1] = _put(pieces[s - 1], new)
                counts["rewritten"] += 1
            if numbers(it["item"]) <= numbers(out[s - 1]):
                left.append(s)
        if left:
            flagged.append(it)
            s = left[0]
            if out[s - 1] == pieces[s - 1] and not pieces[s - 1].lstrip().startswith(("|", "#")):
                out[s - 1] = _before_end(out[s - 1], " (not confirmed by the sources)")
    counts["flagged"] = len(flagged)
    return out, flagged, counts


# ---------------------------------------------------------------- repair
def repair(question: str, pieces: list[str], parts: list[dict], chunks: list[dict], retriever, emit) -> dict:
    """One search per part, then one call that rewrites the sentences that change.
    -> {pieces, chunks, flagged, counts, items, searches, tokens}"""
    from answer import format_sources, normalize_citation_marks

    chunks, searches, asked, old_n = list(chunks), [], [], len(chunks)
    for i, part in enumerate(parts, 1):
        emit({"stage": "repairing", "part": part["part"], "query": part["query"]})
        have = {c["chunk_id"] for c in chunks}
        hits = [c for c in retriever.retrieve(part["query"], None, config.FINAL_K) if c["chunk_id"] not in have][:REPAIR_CHUNKS]
        chunks += hits
        searches.append({"part": part["part"], "query": part["query"], "added": [c["chunk_id"] for c in hits]})
        asked.append(f"P{i}: {part['part']} (not covered according to {', '.join(f'S{s}' for s in part['sentences'])})")
    emit({"stage": "completing", "parts": len(parts)})
    out = {"pieces": pieces, "chunks": chunks, "flagged": [], "counts": {}, "items": [], "searches": searches, "changed": [], "tokens": 0}
    if not any(s["added"] for s in searches):
        return out
    user = (f"Sources:\n\n{format_sources(chunks)}\n\n===\n\nQuestion:\n{question}\n\n===\n\nAnswer:\n{_numbered(pieces)}\n\n===\n\n"
            "Parts the answer calls not covered:\n" + "\n".join(asked)
            + "\nThese sentences say that something is not covered. Give one entry for each of them, with its old text if that is still so: " + ", ".join(f"S{i}" for i, p in enumerate(pieces, 1) if says_gap(p)))
    resp = llm.chat([{"role": "system", "content": REPAIR}, {"role": "user", "content": user}], model=config.VERIFY_MODEL, json_mode=True,
                    role="repair", json_schema=REPAIR_SCHEMA)
    out["tokens"] += resp["prompt_tokens"] + resp["completion_tokens"]
    reply, changes = json.loads(resp["text"]), {}
    found = [f for f in reply["findings"] if 1 <= f["source"] <= len(chunks) and _plain(f["quote"]) and _states(chunks[f["source"] - 1], "", f["quote"])]
    out["findings"] = reply["findings"]
    if not found:                                     # no part has a rule that is really in its source
        return out
    for c in reply["changes"]:
        s, text = c["sentence"], normalize_citation_marks(c["text"]).strip()
        if s not in range(1, len(pieces) + 1) or text == pieces[s - 1].strip():
            continue
        row = pieces[s - 1].lstrip().startswith("|")
        if row and text and ("\n" in text or text.count("|") != pieces[s - 1].count("|")):
            continue
        if text and says_gap(pieces[s - 1]) and says_gap(text) and not any(n > old_n for n in cited_in(text, len(chunks))):
            continue                                  # the gap in other words
        changes[s] = text
    if not changes or not cited_in(" ".join(changes.values()), len(chunks)):
        return out
    # a repair completes the answer: one that takes something away or finds new gaps is not used at all
    if any((not text and not says_gap(pieces[s - 1])) or (not says_gap(pieces[s - 1]) and (says_gap(text) or re.search(r"\bnot (?:yet )?(?:determined|allocated|computed|available)\b", text, re.I)))
           for s, text in changes.items()):
        return {**out, "dropped": True}
    new = {s: split(_put(pieces[s - 1], text)) for s, text in changes.items()}
    flat = [p for s in sorted(new) for p in new[s]]
    if flat:
        checked = check(question, flat, chunks)
        out["tokens"] += checked["tokens"]
        flat, out["flagged"], out["counts"] = apply(flat, checked)
        out["items"] = [{**i, "repair": True} for i in checked["items"]]
    done, at = list(pieces), 0
    for s in sorted(new):
        done[s - 1] = "".join(flat[at:at + len(new[s])])
        at += len(new[s])
    return {**out, "pieces": done, "changed": sorted(changes)}


def _names(items: list[dict]) -> list[str]:
    return list(dict.fromkeys(i["item"] + (f" ({i['about']})" if i["about"] else "") for i in items))


def finish(question: str, raw: str, chunks: list[dict], retriever=None, progress=None) -> dict:
    """The checked and repaired answer. chunks: the sources the answer was given, in their [n] order."""
    emit = progress or (lambda e: None)
    result = {"raw": raw, "chunks": list(chunks), "flagged": [], "report": {}, "tokens": 0}
    if not raw.strip() or not chunks:
        return result
    try:
        emit({"stage": "verifying"})
        pieces = split(raw)
        found = check(question, pieces, chunks)
        pieces, flagged, counts = apply(pieces, found)
        result["tokens"] += found["tokens"]
        result.update(raw="".join(pieces), flagged=_names(flagged),
                      report={**counts, "items": found["items"], "not_covered": [p["part"] for p in found["not_covered"]], "repairs": []})
    except Exception as exc:                          # the answer stands, marked as unchecked
        print(f"[verify] not checked: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        result["report"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        return result
    parts = found["not_covered"][:MAX_REPAIRS]
    if parts and retriever is not None and config.APP_COVERAGE_REPAIR:
        report = result["report"]
        try:
            fixed = repair(question, pieces, parts, result["chunks"], retriever, emit)
            result["tokens"] += fixed["tokens"]
            report["repairs"], report["repaired_sentences"] = fixed["searches"], len(fixed["changed"])
            report["repair_dropped"], report["findings"] = fixed.get("dropped", False), fixed.get("findings", [])
            if fixed["changed"]:
                text = "".join(fixed["pieces"])
                still = [f for f in flagged if f["item"] in text]
                result.update(raw=text, chunks=fixed["chunks"], flagged=_names(still + fixed["flagged"]))
                for k, v in fixed["counts"].items():
                    report[k] += v
                report["flagged"] = len(result["flagged"])
                report["items"] += fixed["items"]
        except Exception as exc:                      # no GPU, limit, error: the answer keeps its "not covered" sentence
            report["repair_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            print(f"[verify] repair failed: {report['repair_error']}", flush=True)
    return result
