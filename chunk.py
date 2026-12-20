"""Phase 1b - Structure-aware chunking: pages.jsonl -> chunks.jsonl.

Pipeline per document:
  1. clean    - drop running headers/footers, page numbers and the copyright line;
                map the ICAI rupee glyph (`) to the rupee sign and private-use bullets to "•".
  2. tables   - detect table regions from the layout text (cells separated by 3+ spaces,
                at least two numeric rows) and render rows as "cell | cell | cell".
  3. segment  - split on structure: numbered/caps headings, "Section N" lines, paragraphs,
                and atomic blocks: Illustration+Solution, Question+Answer, tables.
  4. pack     - greedily pack segments into 300-800 token chunks. Atomic blocks are never
                split unless they exceed CHUNK_HARD_MAX_TOKENS, and then only at safe points
                (sub-parts, Solution/Answer, Working Notes), never inside a table.

Each chunk inherits page metadata and adds heading_path (breadcrumb) and para_no.

Usage:
    python chunk.py                       # data/pages.jsonl -> data/chunks.jsonl
    python chunk.py --doc final-financial-reporting-chapter-2   # debug one doc, print chunks
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import tiktoken

import config

_ENC = tiktoken.get_encoding(config.TOKENIZER)


def ntok(text: str) -> int:
    return len(_ENC.encode(text, disallowed_special=()))


# ==========================================================================
# 1. Cleaning
# ==========================================================================
_PUA_RE = re.compile(r"[\uf000-\uf8ff]")
_COPYRIGHT_RE = re.compile(r"©\s*the\s+institute\s+of\s+chartered\s+accountants\s+of\s+india", re.I)
_PAGENUM_RE = re.compile(r"^[\d.\s\-–]+$")
_BLOCK_START_WORDS = re.compile(r"^(question|answer|illustration|solution|example)\b", re.I)


def normalize_chars(line: str) -> str:
    line = _PUA_RE.sub("•", line)
    line = line.replace("`", "₹")  # ICAI material renders the rupee sign as a backtick
    return line.replace("\u00a0", " ").rstrip()


def _hf_key(line: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d", "", line)).strip().lower()


def find_running_lines(pages: list[list[str]], edge: int = 3) -> set[str]:
    """Keys of lines that repeat in the top/bottom `edge` lines of many pages."""
    if len(pages) < 4:
        return set()
    counts: Counter[str] = Counter()
    for lines in pages:
        nonblank = [l for l in lines if l.strip()]
        keys = {_hf_key(l) for l in nonblank[:edge] + nonblank[-edge:]}
        counts.update(k for k in keys if k)
    threshold = max(3, 0.3 * len(pages))
    return {
        k for k, c in counts.items()
        if c >= threshold and len(k) >= 4 and not _BLOCK_START_WORDS.match(k)
    }


def clean_pages(pages: list[str]) -> list[list[str]]:
    """Return per-page lists of cleaned lines (layout spacing preserved)."""
    raw = [[normalize_chars(l) for l in p.splitlines()] for p in pages]
    running = find_running_lines(raw)
    out = []
    for lines in raw:
        nonblank_idx = [i for i, l in enumerate(lines) if l.strip()]
        edge_idx = set(nonblank_idx[:3] + nonblank_idx[-3:])
        kept = []
        for i, l in enumerate(lines):
            s = l.strip()
            if _COPYRIGHT_RE.search(s):
                continue
            if i in edge_idx and (_PAGENUM_RE.match(s) or _hf_key(l) in running):
                continue
            kept.append(l)
        out.append(kept)
    return out


# ==========================================================================
# 2. Table detection
# ==========================================================================
_NUM_CELL_RE = re.compile(
    r"[₹\s(\[\-–]*\d[\d,]*(\.\d+)?\s*%?\s*[)\]]?\s*(lakhs?|crores?|cr\.?)?", re.I
)


def split_cells(raw: str) -> list[str]:
    return [c for c in re.split(r"\s{3,}", raw.strip()) if c]


def is_numeric_cell(cell: str) -> bool:
    return bool(_NUM_CELL_RE.fullmatch(cell.strip()))


def classify_line(raw: str) -> str:
    """N = numeric table row, C = non-numeric candidate row, B = blank, O = other."""
    if not raw.strip():
        return "B"
    cells = split_cells(raw)
    tokens = raw.split()
    numeric = sum(bool(re.fullmatch(r"[(₹]?-?\d[\d,]*(\.\d+)?%?\)?", t)) for t in tokens)
    if numeric >= 3 and numeric * 2 >= len(tokens) and len(raw.strip()) <= 100:
        return "N"  # narrow-column numeric row ("MPS 185 MPS 210 MPS 252")
    if len(cells) < 2:
        return "O"
    if any(is_numeric_cell(c) for c in cells[1:]):
        return "N"
    if any(c.strip() in ("₹", "%", "Rs.", "$", "(₹)", "₹ in lakhs", "Amount") for c in cells):
        return "C"  # header row with a currency/unit column
    words_per_cell = sum(len(c.split()) for c in cells) / len(cells)
    if len(cells) > 8 or (len(cells) >= 4 and words_per_cell <= 1.5):
        return "O"  # justified prose: many one-word "cells"
    return "C"


MAX_BLANK_GAP = 4


def find_tables(lines: list[str]) -> list[tuple[int, int]]:
    """Return [start, end) line ranges that form tables."""
    kinds = [classify_line(l) for l in lines]
    tables, i, n = [], 0, len(lines)
    while i < n:
        if kinds[i] not in "NC":
            i += 1
            continue
        j = i
        last_row = i
        while j < n:
            k = kinds[j]
            if k in "NC":
                last_row = j
                j += 1
                continue
            # Allow a short gap if another row follows: one wrapped cell, or up to
            # MAX_BLANK_GAP blank lines (a table continuing across a page break, whose
            # running header/footer was removed). After blanks only a numeric row continues.
            nxt, blanks, wraps = j, 0, 0
            while nxt < n and blanks <= MAX_BLANK_GAP and wraps <= 1:
                kk = kinds[nxt]
                if kk == "B":
                    blanks += 1
                elif kk == "O" and len(lines[nxt].strip()) <= 50 and lines[nxt].startswith(" " * 8):
                    wraps += 1
                else:
                    break
                nxt += 1
            ok = nxt < n and blanks <= MAX_BLANK_GAP and wraps <= 1 and (
                kinds[nxt] == "N" or (kinds[nxt] == "C" and blanks <= 1))
            if ok and nxt > j:
                j = nxt
                continue
            break
        end = last_row + 1
        if sum(1 for k in kinds[i:end] if k == "N") >= 2:
            tables.append((i, end))
        i = end
    return tables


def render_table(lines: list[str]) -> str:
    rows = []
    for l in lines:
        if not l.strip():
            continue
        cells = split_cells(l)
        rows.append(" | ".join(cells) if len(cells) > 1 else cells[0])
    return "\n".join(rows)


# ==========================================================================
# 3. Segmentation
# ==========================================================================
_NUM_HEADING_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s+([A-Z(‘'\"].{1,110})$")
_NUM1_CAPS_HEADING_RE = re.compile(r"^(\d{1,2})\.?\s+([A-Z][A-Z\s,&\-–()/'’:]{3,100})$")
_UNIT_RE = re.compile(r"^UNIT\s*[–\-:]?\s*(\d+|[IVX]+)\b", re.I)
_PAPER_RE = re.compile(r"^PAPER\s*[–\-:]?\s*(\w+)\s*[:–\-]\s*(.+)$", re.I)
_ILLUS_RE = re.compile(r"^(illustration)\s*[-–:]?\s*(\d+)\b|^(example)\s+(\d+)\s*[:.]?$", re.I)
_QUESTION_RE = re.compile(r"^question\s*(?:no\.?)?\s*(\d+)\b(?!.*\b(compulsory|any\s+\w+\s+questions?)\b)", re.I)
# Q&A docs (MTP answers) number questions "1.", "2. (a)" instead of "Question N".
_QA_NUM_RE = re.compile(r"^(\d{1,2})\.\s+(?!The question paper|Part I)(\S)")
_MTP_RE = re.compile(r"^(answers?\s+(?:of|to)\s+)?model\s+test\s+paper\s*[–\-]?\s*(\d+)\b", re.I)
_TAX_SECTION_RE = re.compile(r"^SECTION\s*[–\-]?\s*([AB])\s*[:–\-]", re.I)


def canonical_paper(name: str) -> tuple[str, str | None]:
    """Map an exam paper title to (corpus subject folder, part)."""
    n = name.lower().strip()
    if "advanced accounting" in n:
        return "Advanced Accounting", None
    if "corporate" in n:
        return "Corporate & Other Laws", None
    if "cost" in n:
        return "Cost and Management Accounting", None
    if "audit" in n:
        return "Auditing & Ethics", None
    if "goods and services" in n or re.search(r"\bgst\b", n):
        return "Section B Taxation", None
    if "income tax" in n or "income-tax" in n:
        return "Section A Taxation", None
    if "taxation" in n:
        return "Taxation", None                  # refined by a later SECTION A/B line
    fm, sm = "financial management" in n, "strategic management" in n
    if fm and (sm or n.endswith((" and", "&"))):
        return "Financial Management and Strategic Management", None
    if fm:
        return "Financial Management and Strategic Management", "FM"
    if sm:
        return "Financial Management and Strategic Management", "SM"
    return name.strip().title(), None
_SECTION_LINE_RE = re.compile(r"^section\s+\d+[A-Z]*(\(\w+\))*\b", re.I)
_SAFE_SPLIT_RE = re.compile(
    r"^(\(?[a-z]{1,4}\)|\(?[ivx]{1,5}\)|solution|answer|working\s+notes?|statement\s+showing|note\s*\d*[:.])",
    re.I,
)
# Caps labels that close an atomic block even when inside one.
_MAJOR_LABEL_RE = re.compile(
    r"^(learning outcomes|chapter overview|summary|test your knowledge|"
    r"theoretical questions|practical questions|multiple choice questions|answers to)\b",
    re.I,
)


def is_caps_heading(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    if len(letters) < 4 or len(line) > 100 or line.endswith((".", ",", ";")):
        return False
    if len(line.split()) > 14:
        return False
    return sum(c.isupper() for c in letters) / len(letters) >= 0.85


@dataclass
class Segment:
    kind: str                     # heading | para | table | illus | qa
    lines: list[str]
    page_start: int
    page_end: int
    heading_path: list[str]
    para_no: str | None = None
    label: str | None = None      # "Illustration 2", "Question 3"
    paper: str | None = None      # Q&A docs: subject folder of the paper
    paper_part: str | None = None # Q&A docs: FM / SM
    table_ids: list[str] = field(default_factory=list)
    table_texts: list[str] = field(default_factory=list)
    _tokens: int | None = None

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def tokens(self) -> int:
        if self._tokens is None:
            self._tokens = ntok(self.text)
        return self._tokens

    @property
    def atomic(self) -> bool:
        return self.kind in ("table", "illus", "qa")


class Segmenter:
    def __init__(self, doc_id: str, doc_type: str = "study_material"):
        self.doc_id = doc_id
        self.is_qa_doc = doc_type in ("suggested_answer", "mtp")
        self.paper_part: str | None = None
        self.last_q = 0
        self.pending_no: tuple[str, int] | None = None
        self.segments: list[Segment] = []
        self.path: list[tuple[int, str]] = []   # (depth, title)
        self.section_no: str | None = None
        self.paper: str | None = None
        self.cur: Segment | None = None
        self.n_tables = 0

    # -- heading path ------------------------------------------------------
    def _push_heading(self, depth: int, title: str) -> None:
        self.path = [(d, t) for d, t in self.path if d < depth]
        self.path.append((depth, title))

    def _breadcrumb(self) -> list[str]:
        return [t for _, t in self.path]

    # -- segment lifecycle -------------------------------------------------
    def _close(self) -> None:
        if self.cur and any(l.strip() for l in self.cur.lines):
            while self.cur.lines and not self.cur.lines[-1].strip():
                self.cur.lines.pop()
            self.segments.append(self.cur)
        self.cur = None

    def _open(self, kind: str, page: int, label: str | None = None) -> None:
        self._close()
        self.cur = Segment(kind, [], page, page, self._breadcrumb(),
                           para_no=label or self.section_no, label=label, paper=self.paper, paper_part=self.paper_part)

    def _add(self, text: str, page: int, kind: str = "para") -> None:
        if self.cur is None:
            if not text.strip():
                return
            self._open(kind, page)
        self.cur.lines.append(text)
        self.cur.page_end = page

    def _heading(self, title: str, depth: int, page: int, number: str | None) -> None:
        self._close()
        prev = self.segments[-1] if self.segments else None
        # Merge multi-line headings (caps continuation lines right after a heading).
        if (prev is not None and prev.kind == "heading" and number is None
                and not _MAJOR_LABEL_RE.match(title) and not _UNIT_RE.match(title)
                and not _MAJOR_LABEL_RE.match(prev.lines[0])):
            prev.lines[0] = f"{prev.lines[0]} {title}"
            if self.path:
                d, t = self.path[-1]
                self.path[-1] = (d, f"{t} {title}")
            prev.heading_path = self._breadcrumb()
            prev.page_end = page
            return
        if number:
            self.section_no = number
            # Numbered sections are not children of labels like LEARNING OUTCOMES.
            self.path = [(d, t) for d, t in self.path if not _MAJOR_LABEL_RE.match(t)]
        elif _MAJOR_LABEL_RE.match(title):
            self.section_no = None
        self._push_heading(depth, f"{number} {title}" if number else title)
        self.segments.append(Segment("heading", [f"{number} {title}" if number else title],
                                     page, page, self._breadcrumb(), para_no=self.section_no,
                                     paper=self.paper, paper_part=self.paper_part))

    # -- main loop ---------------------------------------------------------
    def feed(self, lines: list[tuple[str, int]]) -> list[Segment]:
        raw = [l for l, _ in lines]
        pages = [p for _, p in lines]
        table_at = {s: e for s, e in find_tables(raw)}
        i = 0
        while i < len(raw):
            if i in table_at:
                end = table_at[i]
                self.n_tables += 1
                tid = f"{self.doc_id}#t{self.n_tables}"
                table_text = render_table(raw[i:end])
                if self.cur is not None and self.cur.kind in ("illus", "qa"):
                    self.cur.lines.append(table_text)
                    self.cur.page_end = pages[end - 1]
                    self.cur.table_ids.append(tid)
                    self.cur.table_texts.append(table_text)
                else:
                    self._close()
                    self.cur = Segment("table", [table_text], pages[i], pages[end - 1],
                                       self._breadcrumb(), para_no=self.section_no,
                                       paper=self.paper, paper_part=self.paper_part, table_ids=[tid],
                                       table_texts=[table_text])
                    self._close()
                i = end
                continue
            self._line(raw[i], pages[i])
            i += 1
        self._close()
        return self.segments

    def _line(self, raw: str, page: int) -> None:
        s = re.sub(r"\s+", " ", raw).strip()
        # A section number alone on its line ("1.2") is joined to a caps heading that follows.
        if re.fullmatch(r"\d{1,2}(\.\d{1,2}){1,3}\.?", s):
            self.pending_no = (s.rstrip("."), page)
            return
        if self.pending_no and s:
            number, npage = self.pending_no
            self.pending_no = None
            if is_caps_heading(s):
                s = f"{number} {s}"
            else:
                self._add(number, npage)        # not a heading: keep the number as text
        in_atomic = self.cur is not None and self.cur.kind in ("illus", "qa")
        if not s:
            if self.cur is not None and self.cur.kind == "para":
                self._close()                       # blank line ends a paragraph
            elif in_atomic and self.cur.lines and self.cur.lines[-1] != "":
                self.cur.lines.append("")
            return

        m_paper = _PAPER_RE.match(s)
        if m_paper and is_caps_heading(s):
            self.paper, self.paper_part = canonical_paper(m_paper.group(2))
            self.path = []
            self.section_no = None
            self.last_q = 0
            self._heading(s, 0, page, None)
            return
        if self.is_qa_doc:
            m = _TAX_SECTION_RE.match(s)
            if m and self.paper in ("Taxation", "Section A Taxation", "Section B Taxation"):
                self.paper = f"Section {m.group(1).upper()} Taxation"
                self._heading(s, 1, page, None)
                return
            if _MTP_RE.match(s) and len(s) <= 50:
                self.last_q = 0
                self.path = [(d, t) for d, t in self.path if d == 0]
                self._heading(s.upper(), 1, page, None)
                return
            m = _QA_NUM_RE.match(s)
            if m and int(m.group(1)) in (1, self.last_q + 1):
                self.last_q = int(m.group(1))
                self._open("qa", page, f"Question {self.last_q}")
                self._add(s, page)
                return
        m = _ILLUS_RE.match(s)
        if m and len(s) <= 60:
            label = f"{(m.group(1) or m.group(3)).title()} {m.group(2) or m.group(4)}"
            self._open("illus", page, label)
            self._add(s, page)
            return
        m = _QUESTION_RE.match(s)
        if m and len(s) <= 60:
            self.last_q = int(m.group(1))
            self._open("qa", page, f"Question {m.group(1)}")
            self._add(s, page)
            return
        m = _NUM_HEADING_RE.match(s)
        if m and not s.endswith((".", ";", ",", ":")) and len(m.group(2).split()) <= 16:
            number = m.group(1)
            self._heading(m.group(2).strip(), number.count(".") + 1, page, number)
            return
        m = _NUM1_CAPS_HEADING_RE.match(s)
        if m:
            self._heading(m.group(2).strip(), 1, page, m.group(1))
            return
        if _UNIT_RE.match(s) and len(s) <= 40:
            self.path = []
            self.section_no = None
            self._heading(s.upper(), 0, page, None)
            return
        if is_caps_heading(s) and (not in_atomic or _MAJOR_LABEL_RE.match(s)):
            # Unnumbered caps headings sit one level below the deepest numbered heading
            # (replacing any earlier caps sibling); major labels reset to the top level.
            numbered = [d for d, t in self.path if t[:1].isdigit()]
            depth = 1 if _MAJOR_LABEL_RE.match(s) else (max(numbered) + 1 if numbered else 1)
            self._heading(s, depth, page, None)
            return
        if in_atomic:
            self._add(s, page)
            return
        if _SECTION_LINE_RE.match(s) and self.cur is not None:
            self._close()                           # "Section N" starts a new paragraph
        self._add(s, page)


# ==========================================================================
# 4. Packing
# ==========================================================================
def _split_lines_to_fit(seg: Segment, limit: int, safe_only: bool) -> list[Segment]:
    """Split a segment into pieces of <= limit tokens at line boundaries.

    With safe_only, only break before lines matching _SAFE_SPLIT_RE (table rows are whole
    elements of seg.lines, so a table is never broken). Falls back to any line boundary
    for pieces that have no safe point.
    """
    pieces: list[list[str]] = []
    cur: list[str] = []
    cur_tok = 0
    for line in seg.lines:
        t = ntok(line) + 1
        can_break = (not safe_only) or bool(_SAFE_SPLIT_RE.match(line.strip()))
        if cur and cur_tok + t > limit and (can_break or cur_tok > limit * 1.5):
            pieces.append(cur)
            cur, cur_tok = [], 0
        cur.append(line)
        cur_tok += t
    if cur:
        pieces.append(cur)
    out = []
    for n, lines in enumerate(pieces):
        if n and seg.label:
            lines = [f"[{seg.label} (contd.)]"] + lines
        out.append(Segment(seg.kind, lines, seg.page_start, seg.page_end, seg.heading_path,
                           para_no=seg.para_no, label=seg.label, paper=seg.paper))
    # Each table id goes to the piece holding that table's text (seg.table_texts is
    # aligned with seg.table_ids; a table is one element of seg.lines, so never split).
    for tid, ttext in zip(seg.table_ids, seg.table_texts):
        for p in out:
            if ttext in p.lines:
                p.table_ids.append(tid)
                p.table_texts.append(ttext)
                break
    return out


def pack(segments: list[Segment]) -> list[list[Segment]]:
    lo, hi, hard = config.CHUNK_MIN_TOKENS, config.CHUNK_MAX_TOKENS, config.CHUNK_HARD_MAX_TOKENS
    chunks: list[list[Segment]] = []
    cur: list[Segment] = []

    def tok(segs):
        return sum(s.tokens for s in segs)

    def content(segs):
        return [s for s in segs if s.kind != "heading"]

    def flush():
        nonlocal cur
        if content(cur):
            chunks.append(cur)
            cur = []
        # a chunk of only headings is carried forward into the next chunk

    # Pre-split oversized paragraphs and oversized atomic blocks.
    expanded: list[Segment] = []
    for s in segments:
        if s.kind == "para" and s.tokens > hi:
            expanded.extend(_split_lines_to_fit(s, hi // 2, safe_only=False))
        elif s.atomic and s.tokens > hard:
            expanded.extend(_split_lines_to_fit(s, hi, safe_only=True))
        else:
            expanded.append(s)

    for s in expanded:
        cur_tok = tok(cur)
        if s.kind == "heading":
            if tok(content(cur)) >= lo:
                flush()
            cur.append(s)
            continue
        if cur_tok + s.tokens <= hi:
            cur.append(s)
        elif s.atomic and tok(content(cur)) < lo and cur_tok + s.tokens <= hard:
            cur.append(s)                    # small lead-in merges with the atomic block
        else:
            flush()
            cur.append(s)
    flush()
    if cur and chunks:                       # trailing headings only
        chunks[-1].extend(cur)

    # Merge a tiny final chunk into its predecessor.
    if len(chunks) >= 2 and tok(chunks[-1]) < 100 and tok(chunks[-2]) + tok(chunks[-1]) <= hard:
        chunks[-2].extend(chunks.pop())
    return chunks


# ==========================================================================
# Document driver
# ==========================================================================
_META_KEYS = ("doc_id", "path", "level", "subject", "part", "chapter", "unit",
              "doc_type", "exam_session", "framework")


def chunk_document(pages: list[dict]) -> list[dict]:
    pages = sorted(pages, key=lambda r: r["page"])
    meta = {k: pages[0].get(k) for k in _META_KEYS}
    cleaned = clean_pages([p["text"] for p in pages])
    lines = [(l, p["page"]) for p, ls in zip(pages, cleaned) for l in ls]
    segs = Segmenter(meta["doc_id"], meta["doc_type"]).feed(lines)
    out = []
    for n, group in enumerate(pack(segs), 1):
        first = next((s for s in group if s.kind != "heading"), group[0])
        lead = group[0] if group[0].kind == "heading" else first
        first_paper = next((s for s in group if s.paper), None)
        paper = first_paper.paper if first_paper else None
        text = "\n\n".join(s.text for s in group)
        rec = {
            "chunk_id": f"{meta['doc_id']}#{n:04d}",
            **meta,
            "page_start": min(s.page_start for s in group),
            "page_end": max(s.page_end for s in group),
            "heading_path": lead.heading_path,
            "para_no": first.label or lead.para_no,
            "labels": list(dict.fromkeys(s.label for s in group if s.label)),
            "block_types": sorted({s.kind for s in group}),
            "table_ids": [t for s in group for t in s.table_ids],
            "paper": paper,
            "n_tokens": ntok(text),
            "text": text,
        }
        # Group-level Q&A files: refine subject to the paper the chunk belongs to.
        if meta["doc_type"] in ("suggested_answer", "mtp"):
            if paper:
                rec["subject"], rec["part"] = paper, first_paper.paper_part
            else:  # single-paper files name the subject in the file name
                rec["subject"], rec["part"] = canonical_paper(meta["subject"])
        out.append(rec)
    return out


def load_pages(path: Path) -> dict[str, list[dict]]:
    docs: dict[str, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            docs[r["doc_id"]].append(r)
    return docs


def run(pages_path: Path, out_path: Path) -> dict:
    docs = load_pages(pages_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sizes, n_chunks, over = [], 0, 0
    with out_path.open("w", encoding="utf-8") as f:
        for doc_id, pages in docs.items():
            for rec in chunk_document(pages):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sizes.append(rec["n_tokens"])
                n_chunks += 1
                over += rec["n_tokens"] > config.CHUNK_HARD_MAX_TOKENS
    stats = {
        "docs": len(docs), "chunks": n_chunks,
        "tokens_median": statistics.median(sizes) if sizes else 0,
        "tokens_p10": sorted(sizes)[len(sizes) // 10] if sizes else 0,
        "tokens_p90": sorted(sizes)[len(sizes) * 9 // 10] if sizes else 0,
        "share_in_300_800": round(sum(config.CHUNK_MIN_TOKENS <= s <= config.CHUNK_MAX_TOKENS
                                      for s in sizes) / max(1, len(sizes)), 3),
        "over_hard_max": over,
    }
    print(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=Path, default=config.PAGES_PATH)
    ap.add_argument("--out", type=Path, default=config.CHUNKS_PATH)
    ap.add_argument("--doc", help="chunk one doc_id and print its chunks instead of writing")
    args = ap.parse_args()
    if args.doc:
        docs = load_pages(args.pages)
        for rec in chunk_document(docs[args.doc]):
            print(f"===== {rec['chunk_id']}  p{rec['page_start']}-{rec['page_end']}  "
                  f"{rec['n_tokens']} tok  {rec['block_types']}  para={rec['para_no']}")
            print("path:", " > ".join(rec["heading_path"]))
            print(rec["text"])
        return
    run(args.pages, args.out)


if __name__ == "__main__":
    main()
