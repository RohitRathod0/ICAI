"""Chunk coverage check: how much page text never reaches a chunk.

For each document, every non-blank page line is normalised (lowercase, letters and
digits only) and looked up in the doc's chunk texts joined together. A line that is
not found is "missing". Missing lines are split into:
  edge     - removed on purpose by clean_pages (running header/footer, page number, copyright)
  content  - everything else: text the chunker dropped

Usage:
    python check_coverage.py                 # summary by doc_type + worst docs
    python check_coverage.py --doc DOC_ID    # list the missing content lines of one doc
"""
import argparse
import json
import re
from collections import defaultdict

import config
from chunk import clean_pages, load_pages, normalize_chars

_KEY_RE = re.compile(r"[^0-9a-z₹]+")
MIN_KEY = 4          # shorter lines ("(a)", "•", "1.") are not counted


def key(line: str) -> str:
    return _KEY_RE.sub("", normalize_chars(line).lower())


def doc_coverage(pages: list[dict], chunk_text: str) -> dict:
    pages = sorted(pages, key=lambda r: r["page"])
    hay = key(chunk_text)
    cleaned = clean_pages([p["text"] for p in pages])
    total = edge = content = 0
    missing = []
    for p, kept in zip(pages, cleaned):
        kept_keys = {key(l) for l in kept}
        for line in p["text"].splitlines():
            k = key(line)
            if len(k) < MIN_KEY:
                continue
            total += len(k)
            if k in hay:
                continue
            if k not in kept_keys:
                edge += len(k)
            else:
                content += len(k)
                missing.append((p["page"], line.strip()))
    return {"chars": total, "edge": edge, "content": content, "missing": missing}


def load_chunks() -> dict[str, list[str]]:
    by_doc = defaultdict(list)
    with config.CHUNKS_PATH.open(encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            by_doc[r["doc_id"]].append((r["chunk_id"], r["text"]))
    return {d: [t for _, t in sorted(cs)] for d, cs in by_doc.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    docs = load_pages(config.PAGES_PATH)
    chunks = load_chunks()
    if args.doc:
        r = doc_coverage(docs[args.doc], "\n".join(chunks.get(args.doc, [])))
        print(f"{args.doc}: content missing {r['content'] / max(1, r['chars']):.2%}, edge {r['edge'] / max(1, r['chars']):.2%}")
        for page, line in r["missing"]:
            print(f"  p{page}: {line[:160]}")
        return
    per_type = defaultdict(lambda: [0, 0, 0, 0])
    rows = []
    for doc_id, pages in docs.items():
        r = doc_coverage(pages, "\n".join(chunks.get(doc_id, [])))
        t = per_type[pages[0].get("doc_type")]
        t[0] += r["chars"]; t[1] += r["edge"]; t[2] += r["content"]; t[3] += 1
        rows.append((r["content"] / max(1, r["chars"]), doc_id, r))
    print("doc_type            docs   chars      edge%   content%")
    for dt, (c, e, m, n) in sorted(per_type.items(), key=lambda x: str(x[0])):
        print(f"{str(dt):18s} {n:5d} {c:10d}   {e / c:6.2%}   {m / c:6.2%}")
    print(f"\nworst {args.top} docs by content missing:")
    for frac, doc_id, r in sorted(rows, reverse=True)[:args.top]:
        print(f"  {frac:6.2%}  {len(r['missing']):4d} lines  {doc_id}")


if __name__ == "__main__":
    main()
