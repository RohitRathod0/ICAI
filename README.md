# ICAI

Question answering over ICAI CA Inter and CA Final study material: agentic RAG over hybrid retrieval with a regex-built reference graph. The full spec is in `ICAI multi-doc RAG PRD.md`.

## Status

| Phase | Modules | State |
| --- | --- | --- |
| 1. Ingest and chunk | `ingest.py`, `chunk.py`, `check_phase1.py` | Built; OCR check blocked (see below) |
| 2. Hybrid baseline | `index.py`, `retrieve.py`, `answer.py` | Not started |

## Setup

Python 3.12, plus Tesseract at `C:\Program Files\Tesseract-OCR` (or set `TESSERACT_CMD`).

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
```

The corpus location defaults to the two unzipped Drive downloads in `~/Downloads`. To point elsewhere, set `ICAI_CORPUS_ROOTS` to one or more folders (separated by `;`) that contain `CA Final` / `CA Inter`.

## Phase 1

```bash
python ingest.py         # 244 PDFs -> data/pages.jsonl  (~50 s, 10 workers)
python chunk.py          # -> data/chunks.jsonl          (~45 s)
python check_phase1.py   # acceptance test; writes data/phase1_table_sample.md
python -m pytest tests
python chunk.py --doc inter-advanced-accounting-chapter-2-chapter-2   # print one doc's chunks
```

Each chunk record has `chunk_id, doc_id, path, level, subject, part, chapter, unit, doc_type, exam_session, framework, page_start, page_end, heading_path, para_no, labels, block_types, table_ids, paper, n_tokens, text`.

Known issue: the two files the PRD lists for OCR (`FR Ch 13 Unit 2`, `FM Ch 9 unit 3`) are one-page PDFs whose other pages were removed from the file. They already have a text layer, so OCR adds nothing. The full units need to be downloaded again from the ICAI BoS site.
