"""Phase 5 reference graph: regex-extract statute and standard references from study chunks.

Nodes (strings):
    "AS 16", "Ind AS 116", "SA 560", "SQC 1", "SRE 2400", "SAE 3400", "SRS 4400"
    "<act> s.<section>"   e.g. "Companies Act s.68", "IT-2025 s.80C", "Companies Act s.2(42)"
    "<rules> r.<rule>"    e.g. "CGST Rules r.86B"
A section node is keyed by (act, section): the subsection is dropped (68(1) and 68(2) are
one node), except for the definitions section 2, which keeps its clause (2(42) != 2(85)).
The Act comes from the text within 60 characters (after the reference first, then before,
except for a bracketed "[Section n]"); otherwise from the document's default (subject, or the chapter for single-Act chapters).

Outputs (study collection only, never Q&A docs):
    data/refs.jsonl       one line per chunk: chunk_id, nodes, refs (node, act_source, text)
    data/refs_index.json  node -> [chunk_id, ...]

Usage:
    python refs.py               # build both files and print stats
    python refs.py --sample 50   # print random section refs with their act, for checking
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache

import config

REFS_PATH = config.DATA_DIR / "refs.jsonl"
INDEX_PATH = config.DATA_DIR / "refs_index.json"
WINDOW = 60
RULES_WINDOW = 100   # rule-book names are long: "Companies (Prospectus and Allotment of Securities) Rules"

# ---------------------------------------------------------------------------
# Acts and rules named in text
# ---------------------------------------------------------------------------
_ACTS = [  # (pattern, act); for "Income-tax Act" without a year see _act_in()
    (r"Income[- ]?tax Act,?\s*1961", "IT-1961"),
    (r"Income[- ]?tax Act,?\s*2025", "IT-2025"),
    (r"Income[- ]?tax Act", "IT"),
    (r"\bCGST Act|Central Goods and Services Tax Act", "CGST"),
    (r"\bIGST Act|Integrated Goods and Services Tax Act", "IGST"),
    (r"\bUTGST Act|Union Territory Goods and Services Tax Act", "UTGST"),
    (r"\bSGST Act|State Goods and Services Tax Act", "SGST"),
    (r"Customs (Tariff )?Act", "Customs"),
    (r"Companies Act,?\s*1956", "Companies Act 1956"),
    (r"Companies Act", "Companies Act"),
    (r"Limited Liability Partnership Act|\bLLP Act", "LLP Act"),
    (r"General Clauses Act", "General Clauses Act"),
    (r"Foreign Exchange Management Act|\bFEMA\b", "FEMA"),
    (r"Indian Contract Act|\bContract Act", "Contract Act"),
    (r"Micro,? Small and Medium Enterprises Development Act|\bMSMED Act", "MSMED Act"),
    (r"Insolvency and Bankruptcy Code|\bIBC\b", "IBC"),
    (r"Chartered Accountants Act", "CA Act"),
    (r"Securities and Exchange Board of India Act|\bSEBI Act", "SEBI Act"),
    (r"Banking Regulation Act", "Banking Regulation Act"),
    (r"Reserve Bank of India Act|\bRBI Act", "RBI Act"),
    (r"Indian Partnership Act|\bPartnership Act", "Partnership Act"),
    (r"Negotiable Instruments Act", "NI Act"),
    (r"Sale of Goods Act", "Sale of Goods Act"),
    (r"Prevention of Money Laundering Act|\bPMLA\b", "PMLA"),
    (r"Black Money", "Black Money Act"),
    (r"Finance Act", "Finance Act"),
]
_ACT_RE = re.compile("|".join(f"(?P<a{i}>{p})" for i, (p, _) in enumerate(_ACTS)))

_RULES_RE = re.compile(
    r"(?P<cgst>CGST Rules|Central Goods and Services Tax Rules)"
    r"|(?P<igst>IGST Rules)"
    r"|(?P<co>Companies \((?P<co_name>[A-Za-z ,&]{3,60})\) Rules)"
    r"|(?P<it>Income[- ]?tax Rules)"
    r"|(?P<llp>Limited Liability Partnership Rules|LLP Rules)")

# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------
_STD_RE = re.compile(
    r"\b(?P<ind>Ind\s?AS)[\s-]?(?P<ind_n>\d{1,3})\b"
    r"|(?<!Ind )(?<!Ind)\bAS[\s-]?(?P<as_n>\d{1,2})(?![\d,])"
    r"|\b(?P<std>SA|SQC|SRE|SAE|SRS)[\s-]?(?P<std_n>\d{1,4})\b")
_SEC_RE = re.compile(
    r"(?<![Ss]ub-)(?<![Ss]ub )\b(?:[Ss]ections?|[Ss]ecs?\.|u/s\.?)\s*"
    r"(?P<n>\d{1,3}[A-Z]{0,3})(?P<sub>(?:\s?\([0-9A-Za-z]{1,5}\))*)"
    r"(?P<more>(?:\s*(?:,|and|to|&)\s*\d{1,3}[A-Z]{0,3}(?:\([0-9A-Za-z]{1,5}\))*)*)")
_RULE_RE = re.compile(r"(?<![Ss]ub-)\b[Rr]ules?\s+(?P<n>\d{1,3}[A-Z]{0,2})(?P<sub>(?:\s?\([0-9A-Za-z]{1,4}\))*)")
_MORE_RE = re.compile(r"(,|and|to|&)\s*(\d{1,3}[A-Z]{0,3})")
_INT_RE = re.compile(r"\d+")

DIRECT_TAX = ("Section A Taxation", "Direct Tax Laws & International Taxation")
INDIRECT_TAX = ("Section B Taxation", "Indirect Tax Laws")


def default_act(meta: dict) -> str | None:
    """The Act a bare 'section n' refers to in this document."""
    doc, subject = meta.get("doc_id", ""), meta.get("subject", "")
    if "part-2-other-laws-chapter-3" in doc:
        return "FEMA"
    if "part-2-other-laws" in doc:
        return "General Clauses Act"
    if "corporate-other-laws-chapter-12" in doc:
        return "LLP Act"
    if subject in DIRECT_TAX:
        return "IT-2025"
    if subject in INDIRECT_TAX:
        return "CGST"
    if subject in ("Corporate & Other Laws", "Auditing & Ethics",
                   "Advanced Auditing, Assurance and Professional Ethics",
                   "Advanced Accounting", "Financial Reporting"):
        return "Companies Act"
    return None


def default_rules(meta: dict) -> str | None:
    subject = meta.get("subject", "")
    if subject in INDIRECT_TAX:
        return "CGST Rules"
    if subject in DIRECT_TAX:
        return "Income-tax Rules"
    return None


def _act_in(window: str, meta: dict, last: bool) -> str | None:
    hits = list(_ACT_RE.finditer(window))
    if not hits:
        return None
    m = hits[-1] if last else hits[0]
    act = _ACTS[int(m.lastgroup[1:])][1]
    if act == "IT":   # no year given: the study material's own Act in tax papers
        act = "IT-2025" if meta.get("subject") in DIRECT_TAX else "IT-1961"
    return act


def _rules_in(window: str, last: bool) -> str | None:
    hits = list(_RULES_RE.finditer(window))
    if not hits:
        return None
    m = hits[-1] if last else hits[0]
    if m.group("co"):
        return "Companies (" + re.sub(r"\s+", " ", m.group("co_name")).strip() + ") Rules"
    return {"cgst": "CGST Rules", "igst": "IGST Rules", "it": "Income-tax Rules",
            "llp": "LLP Rules"}[m.lastgroup]


def _section_key(n: str, sub: str) -> str:
    if n == "2" and sub:
        first = re.match(r"\s?\(([0-9A-Za-z]{1,5})\)", sub)
        return f"2({first.group(1)})" if first else "2"
    return n


def _expand_more(n: str, more: str) -> list[str]:
    out = [n]
    prev = n
    for sep, m in _MORE_RE.findall(more):
        if sep == "to" and prev.isdigit() and m.isdigit() and 0 < int(m) - int(prev) <= 30:
            out += [str(i) for i in range(int(prev) + 1, int(m) + 1)]
        else:
            out.append(m)
        prev = m
    return out


def extract(text: str, meta: dict) -> list[dict]:
    """All references in one chunk: [{node, kind, act_source, text}]"""
    refs = []
    for m in _STD_RE.finditer(text):
        if m.group("ind"):
            node = f"Ind AS {int(m.group('ind_n'))}"
        elif m.group("as_n"):
            node = f"AS {int(m.group('as_n'))}"
        else:
            node = f"{m.group('std')} {int(m.group('std_n'))}"
        refs.append({"node": node, "kind": "standard", "act_source": None, "text": m.group(0)})
    for m in _SEC_RE.finditer(text):
        after, before = text[m.end():m.end() + WINDOW], text[max(0, m.start() - WINDOW):m.start()]
        act, src = _act_in(after, meta, last=False), "text"
        if act is None and not before.rstrip().endswith("["):
            # a bracketed "[Section n]" cites the chapter's own Act, never an Act named just before it
            act = _act_in(before, meta, last=True)
        if act is None:
            act, src = default_act(meta), "default"
        if act is None:
            continue
        nums = _expand_more(m.group("n"), m.group("more") or "")
        for i, n in enumerate(nums):
            key = _section_key(n, m.group("sub") if i == 0 else "")
            refs.append({"node": f"{act} s.{key}", "kind": "section", "act_source": src,
                         "text": m.group(0).strip()})
    for m in _RULE_RE.finditer(text):
        after = text[m.end():m.end() + RULES_WINDOW]
        before = text[max(0, m.start() - RULES_WINDOW):m.start()]
        rules, src = _rules_in(after, last=False), "text"
        if rules is None:
            rules = _rules_in(before, last=True)
        if rules is None:
            rules, src = default_rules(meta), "default"
        if rules is None:
            continue
        refs.append({"node": f"{rules} r.{m.group('n')}", "kind": "rule", "act_source": src,
                     "text": m.group(0).strip()})
    return refs


# ---------------------------------------------------------------------------
# Build and query
# ---------------------------------------------------------------------------
def build() -> dict:
    index: dict[str, list[str]] = defaultdict(list)
    kinds, srcs, n_chunks, n_with = Counter(), Counter(), 0, 0
    with config.CHUNKS_PATH.open(encoding="utf-8") as f, REFS_PATH.open("w", encoding="utf-8") as out:
        for line in f:
            c = json.loads(line)
            if c.get("doc_type") != "study_material":
                continue
            n_chunks += 1
            refs = extract(c["text"], c)
            nodes = list(dict.fromkeys(r["node"] for r in refs))
            n_with += bool(nodes)
            for r in refs:
                kinds[r["kind"]] += 1
                if r["act_source"]:
                    srcs[r["act_source"]] += 1
            for node in nodes:
                index[node].append(c["chunk_id"])
            out.write(json.dumps({"chunk_id": c["chunk_id"], "nodes": nodes, "refs": refs},
                                 ensure_ascii=False) + "\n")
    INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    stats = {"study_chunks": n_chunks, "chunks_with_refs": n_with, "nodes": len(index),
             "refs_by_kind": dict(kinds), "act_source": dict(srcs),
             "largest_nodes": [(k, len(v)) for k, v in sorted(index.items(), key=lambda x: -len(x[1]))[:10]]}
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return stats


@lru_cache(maxsize=1)
def load_index() -> dict[str, list[str]]:
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_chunk_nodes() -> dict[str, list[str]]:
    with REFS_PATH.open(encoding="utf-8") as f:
        return {r["chunk_id"]: r["nodes"] for r in map(json.loads, f)}


def nodes_of(chunk_ids: list[str]) -> list[str]:
    """Reference nodes found in these chunks, in first-seen order."""
    cn = load_chunk_nodes()
    return list(dict.fromkeys(n for c in chunk_ids for n in cn.get(c, [])))


def expand(node: str, exclude: set[str] = frozenset()) -> list[str]:
    """Study chunk ids that mention this node, minus `exclude`."""
    return [c for c in load_index().get(node, []) if c not in exclude]


def sample(n: int, seed: int = 7) -> None:
    rows = []
    texts = {}
    with config.CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c.get("doc_type") == "study_material":
                texts[c["chunk_id"]] = c["text"]
    with REFS_PATH.open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            rows += [(r["chunk_id"], x) for x in r["refs"] if x["kind"] == "section"]
    random.Random(seed).shuffle(rows)
    for i, (cid, x) in enumerate(rows[:n], 1):
        t = texts[cid]
        j = t.find(x["text"])
        ctx = re.sub(r"\s+", " ", t[max(0, j - 70):j + len(x["text"]) + 70])
        print(f"{i:2d}. {x['node']:28s} [{x['act_source']:7s}] {cid}\n      …{ctx}…")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int)
    args = ap.parse_args()
    if args.sample:
        sample(args.sample)
    else:
        build()


if __name__ == "__main__":
    main()
