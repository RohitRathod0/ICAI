"""Phase 1a - Ingestion: PDFs -> pages.jsonl (one record per page).

Text is extracted with PyMuPDF in layout-preserving order (sort=True keeps table
columns separated by runs of spaces, which chunk.py relies on to detect tables).
Pages with fewer than OCR_MIN_CHARS characters are rendered and OCR'd with Tesseract.

Usage:
    python ingest.py                      # all configured corpus roots
    python ingest.py --root "D:/corpus"   # one or more explicit roots
    python ingest.py --limit 5 --workers 4
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import config

_CHAPTER_RE = re.compile(r"\bchapter\s*(\d+)\b", re.I)
_UNIT_RE = re.compile(r"\bunit\s*(\d+)\b", re.I)
_PAPER_FILE_RE = re.compile(r"^paper\s*\w+\s*-\s*(.+)$", re.I)


# --------------------------------------------------------------------------
# Path -> metadata
# --------------------------------------------------------------------------
def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def parse_path(rel_path: str) -> dict:
    """Parse metadata from a path relative to the folder that holds the level folder.

    rel_path looks like "CA Final/Financial Reporting/Chapter 13/Chapter 13 Unit 2.pdf".
    Returns level, subject, part, chapter, unit, doc_type, exam_session, framework, doc_id.
    """
    parts = list(PurePosixPath(rel_path.replace("\\", "/")).parts)
    if len(parts) < 3 or parts[0] not in config.LEVELS:
        raise ValueError(f"Unexpected corpus path: {rel_path}")
    level, top, *middle = parts[:-1]
    stem = PurePosixPath(parts[-1]).stem

    meta = {
        "level": level,
        "subject": top,
        "part": None,
        "chapter": None,
        "unit": None,
        "doc_type": "study_material",
        "exam_session": None,
        "framework": config.SUBJECT_FRAMEWORK.get((level, top)),
    }

    if top.lower() == "suggested answers":
        meta["doc_type"] = "suggested_answer"
        meta["exam_session"] = middle[0] if middle else None
        m = _PAPER_FILE_RE.match(stem)
        # Single-paper files name the subject; group files are refined per chunk.
        meta["subject"] = m.group(1).strip() if m else stem
        meta["framework"] = None
    elif top.lower() == "model test paper":
        meta["doc_type"] = "mtp"
        meta["exam_session"] = "MTP"
        meta["subject"] = stem
        meta["framework"] = None
    else:
        # Sub-folders that are not "Chapter N" are paper parts (FM / SM / Part 2 Other Laws).
        non_chapter = [d for d in middle if not _CHAPTER_RE.search(d)]
        if non_chapter:
            meta["part"] = "/".join(non_chapter)
        chapter = None
        for piece in [*middle, stem]:
            m = _CHAPTER_RE.search(piece)
            if m:
                chapter = m.group(1)
        u = _UNIT_RE.search(stem)
        if chapter is None:
            meta["chapter"] = stem                       # e.g. "Annexure"
        else:
            meta["chapter"] = chapter
            if u:
                meta["unit"] = u.group(1)
            elif not re.fullmatch(r"chapter\s*\d+", stem, re.I):
                # "Chapter 11 Annexure", "Comprehensive Illustrations"
                leftover = _CHAPTER_RE.sub("", stem).strip(" -_")
                meta["unit"] = leftover or stem

    no_ext = str(PurePosixPath(rel_path.replace("\\", "/")).with_suffix(""))
    meta["doc_id"] = slugify(no_ext.replace("CA Final", "final").replace("CA Inter", "inter"))
    return meta


def discover_pdfs(roots: list[Path]) -> list[tuple[Path, str]]:
    """Return (absolute path, path relative to the level folder's parent) pairs."""
    found: dict[str, Path] = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            print(f"[warn] corpus root not found: {root}", file=sys.stderr)
            continue
        for pdf in root.rglob("*.pdf"):
            parts = pdf.parts
            idx = next((i for i, p in enumerate(parts) if p in config.LEVELS), None)
            if idx is None:
                print(f"[warn] skipping file outside a level folder: {pdf}", file=sys.stderr)
                continue
            rel = "/".join(parts[idx:])
            found.setdefault(rel, pdf)
    return sorted(((p, rel) for rel, p in found.items()), key=lambda x: x[1])


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------
def _ocr_page(page) -> str:
    import pytesseract
    from PIL import Image

    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
    pix = page.get_pixmap(dpi=config.OCR_DPI)
    img = Image.frombytes("RGB" if pix.n < 4 else "RGBA", (pix.width, pix.height), pix.samples)
    # psm 6 keeps rows of a table on one line, which matches the layout text format.
    return pytesseract.image_to_string(img, lang="eng", config="--psm 6")


def extract_file(pdf_path: str, rel_path: str) -> list[dict]:
    import pymupdf

    meta = parse_path(rel_path)
    records = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text", sort=True)
            ocr = False
            ocr_attempted = len(text.strip()) < config.OCR_MIN_CHARS
            if ocr_attempted:
                try:
                    ocr_text = _ocr_page(page)
                    if len(ocr_text.strip()) > len(text.strip()):
                        text, ocr = ocr_text, True
                except Exception as exc:  # OCR failure must not kill the run
                    print(f"[warn] OCR failed {rel_path} p{i + 1}: {exc}", file=sys.stderr)
            records.append({
                "doc_id": meta["doc_id"],
                "path": rel_path,
                **{k: v for k, v in meta.items() if k != "doc_id"},
                "page": i + 1,
                "text": text,
                "ocr": ocr,
                "ocr_attempted": ocr_attempted,
            })
    return records


def run(roots: list[Path], out_path: Path, workers: int, limit: int | None) -> dict:
    pdfs = discover_pdfs(roots)
    if limit:
        pdfs = pdfs[:limit]
    print(f"Found {len(pdfs)} PDFs")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: dict[str, list[dict]] = {}
    failures: dict[str, str] = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(extract_file, str(p), rel): rel for p, rel in pdfs}
        for n, fut in enumerate(as_completed(futs), 1):
            rel = futs[fut]
            try:
                results[rel] = fut.result()
            except Exception as exc:
                failures[rel] = repr(exc)
                print(f"[error] {rel}: {exc}", file=sys.stderr)
            if n % 20 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)} files  ({time.time() - t0:.0f}s)")

    n_pages = n_ocr = n_words = 0
    with out_path.open("w", encoding="utf-8") as f:
        for _, rel in pdfs:  # deterministic order
            for rec in results.get(rel, []):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_pages += 1
                n_ocr += rec["ocr"]
                n_words += len(rec["text"].split())
    stats = {
        "files": len(pdfs), "files_ok": len(results), "failures": failures,
        "pages": n_pages, "ocr_pages": n_ocr, "words": n_words,
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", type=Path, help="corpus root (repeatable)")
    ap.add_argument("--out", type=Path, default=config.PAGES_PATH)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N files (debug)")
    args = ap.parse_args()
    run(args.root or config.CORPUS_ROOTS, args.out, args.workers, args.limit)


if __name__ == "__main__":
    main()
