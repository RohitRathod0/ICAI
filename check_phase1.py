"""Phase 1 acceptance test (PRD "Build phases" 1).

Checks:
  1. all corpus PDFs produce pages (and non-empty text)
  2. both OCR-flagged files return more than 500 words
  3. every chunk has level, subject, chapter
  4. no table is split across chunks (automated: every table id lands in exactly one
     chunk) + a 20-chunk sample written to data/phase1_table_sample.md for manual review

Usage:  python check_phase1.py [--seed 7]
Exit code is non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict

import config
from ingest import discover_pdfs

OCR_FILES = [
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

    # 2. OCR files
    ocr_pages = sum(p["ocr"] for p in pages)
    n_pages = Counter(p["path"] for p in pages)
    detail = "; ".join(f"{f.split('/')[-1]}: {words[f]} words / {n_pages[f]} page(s)" for f in OCR_FILES)
    results.append((
        "both OCR-flagged files return > 500 words",
        all(words[f] > 500 for f in OCR_FILES),
        f"{detail}; OCR'd pages corpus-wide: {ocr_pages}",
    ))

    # 3. required metadata
    bad = [c["chunk_id"] for c in chunks if not all(c.get(k) for k in ("level", "subject", "chapter"))]
    results.append((
        "every chunk has level, subject, chapter",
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

    rng = random.Random(args.seed)
    with_tables = [c for c in chunks if c["table_ids"]]
    sample = rng.sample(with_tables, min(20, len(with_tables)))
    with SAMPLE_PATH.open("w", encoding="utf-8") as f:
        f.write("# Phase 1 manual table check: 20 random chunks that contain tables\n\n")
        f.write("For each chunk, confirm the table starts and ends inside the chunk.\n\n")
        for c in sample:
            f.write(f"## {c['chunk_id']}  (p{c['page_start']}-{c['page_end']}, {c['n_tokens']} tok)\n\n")
            f.write(f"`{c['level']} / {c['subject']} / ch {c['chapter']}"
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
