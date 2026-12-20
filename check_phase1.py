"""Phase 1 acceptance test (PRD "Build phases" 1).

Checks:
  1. all corpus PDFs produce pages (and non-empty text)
  2. OCR runs on every page with no text layer (< OCR_MIN_CHARS extracted characters)
  3. every chunk has level and subject, plus chapter (study material) or
     exam_session (suggested answers / MTP)
  4. no table is split across chunks (automated: every table id lands in exactly one
     chunk) + a 20-chunk sample written to data/phase1_table_sample.md for manual review

Usage:  python check_phase1.py [--seed 7]
Exit code is non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict

import config
from ingest import discover_pdfs

KNOWN_GAPS = [
    "CA Final/Financial Reporting/Chapter 13/Chapter 13 Unit 2.pdf",
    "CA Inter/Financial Management and Strategic Management/FM/Chapter 9/Chapter 9 unit 3.pdf",
]
SAMPLE_PATH = config.DATA_DIR / "phase1_table_sample.md"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    pages = read_jsonl(config.PAGES_PATH)
    chunks = read_jsonl(config.CHUNKS_PATH)
    results: list[tuple[str, bool, str]] = []

    # 1. every file produces pages
    expected = {rel for _, rel in discover_pdfs(config.CORPUS_ROOTS)}
    words = Counter()
    for p in pages:
        words[p["path"]] += len(p["text"].split())
    missing = sorted(expected - set(words))
    empty = sorted(path for path in expected & set(words) if words[path] == 0)
    results.append((
        f"all {len(expected)} files produce pages",
        not missing and not empty and len(expected) == 244,
        f"{len(set(words))} files with pages, {len(pages)} pages; missing={missing[:5]} empty={empty[:5]}",
    ))

    # 2. OCR on every page without a text layer
    no_layer = [p for p in pages if p.get("ocr_attempted")]
    skipped = [f"{p['path']} p{p['page']}" for p in pages
               if not p.get("ocr_attempted") and len(p["text"].strip()) < config.OCR_MIN_CHARS]
    n_pages = Counter(p["path"] for p in pages)
    gap = "; ".join(f"{f.split('/')[-1]}: {n_pages[f]} page(s), {words[f]} words" for f in KNOWN_GAPS)
    results.append((
        "OCR runs on every page with no text layer",
        "ocr_attempted" in pages[0] and not skipped,
        f"{len(no_layer)} pages without a text layer, all OCR'd ({sum(p['ocr'] for p in pages)} gained text); "
        f"known data gap (truncated source PDFs, re-download from ICAI BoS): {gap}",
    ))

    # 3. required metadata
    def has_meta(c):
        where = "chapter" if c["doc_type"] == "study_material" else "exam_session"
        return all(c.get(k) for k in ("level", "subject", where))
    bad = [c["chunk_id"] for c in chunks if not has_meta(c)]
    qa_with_chapter = [c["chunk_id"] for c in chunks if c["doc_type"] != "study_material" and c["chapter"]]
    bad += qa_with_chapter
    results.append((
        "every chunk has level, subject, chapter (or exam_session for Q&A docs)",
        not bad,
        f"{len(chunks)} chunks, {len(bad)} missing metadata {bad[:5]}",
    ))

    # 4. tables not split
    table_home = defaultdict(list)
    for c in chunks:
        for t in c["table_ids"]:
            table_home[t].append(c["chunk_id"])
    split = {t: cs for t, cs in table_home.items() if len(cs) != 1}
    results.append((
        "no table split across chunks (all tables)",
        not split,
        f"{len(table_home)} tables, {len(split)} split",
    ))

    # Missed tables can't be caught by table ids; flag chunk boundaries where the lines on
    # both sides look like table rows (ending in an amount), as a watch metric.
    rowlike = re.compile(r"(\d[\d,]*(\.\d+)?\s*%?\)?|[-–—])\s*$")

    def edge_line(text, last):
        ls = [l for l in text.split("\n") if l.strip()]
        return ls[-1] if last else ls[0]
    suspicious, boundaries = [], 0
    for a, b in zip(chunks, chunks[1:]):
        if a["doc_id"] != b["doc_id"]:
            continue
        boundaries += 1
        x, y = edge_line(a["text"], True), edge_line(b["text"], False)
        if b["labels"] and b["text"].lstrip().lower().startswith(b["labels"][0].split()[0].lower()):
            continue  # next chunk opens a new Illustration / Question: a clean boundary
        if rowlike.search(x) and rowlike.search(y) and not x.rstrip().endswith("."):
            suspicious.append(a["chunk_id"])
    print(f"watch: {len(suspicious)} of {boundaries} chunk boundaries have row-like lines on both "
          f"sides (possible missed-table splits), e.g. {suspicious[:3]}")

    rng = random.Random(args.seed)
    with_tables = [c for c in chunks if c["table_ids"]]
    sample = rng.sample(with_tables, min(20, len(with_tables)))
    with SAMPLE_PATH.open("w", encoding="utf-8") as f:
        f.write("# Phase 1 manual table check: 20 random chunks that contain tables\n\n")
        f.write("For each chunk, confirm the table starts and ends inside the chunk.\n\n")
        for c in sample:
            f.write(f"## {c['chunk_id']}  (p{c['page_start']}-{c['page_end']}, {c['n_tokens']} tok)\n\n")
            f.write(f"`{c['level']} / {c['subject']} / ch {c['chapter'] or c['exam_session']}"
                    f"{' / unit ' + c['unit'] if c['unit'] else ''}` - "
                    f"{' > '.join(c['heading_path'])} - para {c['para_no']}\n\n")
            f.write("```text\n" + c["text"] + "\n```\n\n")
    results.append(("20-chunk table sample written for manual review", True, str(SAMPLE_PATH)))

    # size distribution (informational)
    sizes = sorted(c["n_tokens"] for c in chunks)
    in_range = sum(config.CHUNK_MIN_TOKENS <= s <= config.CHUNK_MAX_TOKENS for s in sizes) / len(sizes)
    by_type = Counter(c["doc_type"] for c in chunks)
    print(f"chunks: {len(chunks)} {dict(by_type)}; tokens median {sizes[len(sizes)//2]}, "
          f"p10 {sizes[len(sizes)//10]}, p90 {sizes[len(sizes)*9//10]}, max {sizes[-1]}; "
          f"{in_range:.0%} within {config.CHUNK_MIN_TOKENS}-{config.CHUNK_MAX_TOKENS}\n")

    ok = True
    for name, passed, info in results:
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name}\n        {info}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
