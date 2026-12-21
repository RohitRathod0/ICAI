# ICAI

Question answering over ICAI CA Inter and CA Final study material: agentic RAG over hybrid retrieval with a regex-built reference graph. The full spec is in `ICAI multi-doc RAG PRD.md`.

## Status

| Phase | Modules | State |
| --- | --- | --- |
| 1. Ingest and chunk | `ingest.py`, `chunk.py`, `check_phase1.py` | Built; OCR check blocked (see below) |
| 2. Hybrid baseline | `index.py`, `retrieve.py`, `answer.py` | Built; baseline run waits on gold review |
| 3. Eval harness | `eval_set.py`, `eval.py` | Built (checkpointing, Act-mismatch subsets) |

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

## Known gaps

- **Truncated source PDFs.** `FR Ch 13 Unit 2` and `FM Ch 9 unit 3` are one-page PDFs whose other pages were removed from the file. They already have a text layer, so OCR adds nothing. Download them again from the ICAI BoS site.
- **Income-tax Act mismatch.** The CA Inter Income-tax study material follows the Income-tax Act, 2025 (new section numbers, "tax year"). Every Suggested Answer and MTP (May 24 to May 26) follows the Income-tax Act, 1961. Eval questions from that paper are tagged `act_mismatch`, and metrics are reported with and without them.
- **No old-to-new section crosswalk.** The material has no correlation table, only 6 inline mentions ("Erstwhile section 44AD", "Corresponding to section 10(37A)") covering 5 sections. Too sparse for a graph edge type, and no crosswalk is built by hand.
- **Eval covers CA Inter only.** The corpus has Suggested Answers and MTPs for CA Inter only, so CA Final and the AS vs Ind AS separation are not covered by the benchmark.
- **Groq free tier.** 100 requests/day and 8,000 tokens/minute per model. Eval runs checkpoint per question (`--name` resumes). One reasoning effort (`config.REASONING_EFFORT`) is used for every phase.

## Planned checks (from eval findings)

- **Phase 5, query rewrite:** q18 (an overloaded truck charged under two laws) misses at
  baseline because the key term, "double jeopardy" / section 26 of the General Clauses Act,
  is only in the answer. The sufficiency loop should rewrite a scenario into legal terms and
  retrieve again; q18 is the test case.
- **Phase 6, grounded references:** every section or standard number in an answer must
  appear in at least one cited chunk (regex check). Baseline q09 cited "40A(2)" from the
  model's memory; the corpus uses 2025-Act section numbers.
- **Comparability:** both systems use the same answer step, including the retry of a
  truncated answer with fewer sources; `metrics.csv` and `--compare` report the retry
  count for each system.
