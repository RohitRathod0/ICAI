# ICAI multi-doc RAG PRD

Dec 20, 2026 · @Rathod Saab

Build a question-answering system over ICAI CA Inter and CA Final study material. It must answer multi-document, multi-hop questions with a citation for every claim. The architecture is agentic RAG over hybrid retrieval (BM25 + dense + reranker), plus a regex-built reference graph. Full GraphRAG is out of scope.

## Problem and goals

The previous system (Riko) used single-shot hybrid retrieval. It failed on mixed questions: one query vector for a two-concept question lands between them, and top-k fills from one document. The fix is to retrieve once per sub-question and follow explicit cross-references.

Goals:

- Answer single-doc, cross-doc, multi-hop and numerical questions from the corpus.
- Cite every claim with level, subject, chapter/unit and paragraph or section.
- Never mix frameworks: AS (Inter) and Ind AS (Final) stay separate unless the question asks to compare them.
- Measurably beat the hybrid-only baseline on cross-doc and multi-hop questions.

## Corpus facts

The corpus is 244 PDFs (471 MB), about 4.6M words of text after extraction. These numbers come from a regex scan of that text.

| Signal | Count | Design consequence |
| --- | --- | --- |
| Section references | \~12,100 in 124 files | Main cross-doc link type |
| Section refs naming the Act within the same line | \~1,770 | Most refs are ambiguous; infer the Act from the subject |
| Ind AS references | \~3,060 in 59 files (top: 109, 116, 103, 115, 16) | Graph nodes |
| AS references (old standards) | \~1,770 | Used by Inter; keep apart from Ind AS |
| SA references | \~1,190 in 35 files | Graph nodes |
| SQC / SRE / SAE / SRS references | \~118 | Graph nodes |
| “Refer chapter / unit” links | 39 | Too few; no chapter-level edges |
| Near-empty text files | 2 | Need OCR |

Folder layout gives metadata for free: `CA Inter|CA Final / <subject> / Chapter N / Unit M`.

Q&A sources: Suggested Answers (May 24, May 25, Sep 25, Jan 26, May 26) and Model Test Papers. These hold official questions and answers and become the eval set.

Files needing OCR:

- `CA Final/Financial Reporting/Chapter 13/Chapter 13 Unit 2.pdf`
- `CA Inter/Financial Management and Strategic Management/FM/Chapter 9/Chapter 9 unit 3.pdf`

## Architecture overview

*Diagram: Every question is split, retrieved per part, and checked before answering (system architecture · offline indexing and online agent loop)*

Indexing runs once over the corpus. At query time, the planner splits the question, retrieval runs per sub-question, and the loop follows reference links until every part has evidence or 3 hops are used.

## Module specs

Each module is one file with its own CLI or test entry point, and it can be run without the modules after it.

### 1. Ingestion (`ingest.py`)

- Input: the root folder. Output: `pages.jsonl`, one record per page.
- Extract text with PyMuPDF. If a page has fewer than 50 characters, OCR it with Tesseract.
- Record fields: `doc_id, path, level, subject, chapter, unit, page, text, ocr`.
- `level`, `subject`, `chapter` and `unit` are parsed from the folder path.
- Tag `doc_type`: `study_material`, `suggested_answer` or `mtp`.

### 2. Chunking (`chunk.py`)

- Split on structure: headings, numbered paragraphs, `Section N`, `Illustration`, `Question`/`Answer` blocks.
- Target 300–800 tokens. Never split a table or an illustration with its solution.
- Each chunk inherits the page metadata, plus `heading_path` (breadcrumb) and `para_no` when present.

### 3. Reference extraction (`refs.py`)

- Regex patterns: `Ind AS n`, `AS n`, `SA nnn`, `SQC/SRE/SAE/SRS nnnn`, `Section n(x)`, `Rule n`, `Schedule n`.
- Node key for sections is `(act, section)`. The act comes from the text within 60 characters if named; otherwise from the subject map below.
- Output: `refs.jsonl` with `chunk_id → [node_key]`, and an inverted index `node_key → [chunk_id]`.

| Subject folder | Default Act |
| --- | --- |
| Section A Taxation, Direct Tax Laws | Income-tax Act |
| Section B Taxation, Indirect Tax Laws | CGST Act |
| Corporate & Other Laws | Companies Act |
| Auditing folders | Companies Act |

### 4. Indexing (`index.py`)

- BM25 over chunk text plus `heading_path`.
- Dense embeddings in a local vector store (e.g. Chroma or Qdrant) with metadata filters.
- Keep `suggested_answer` and `mtp` chunks in a separate collection so they can be left out at eval time.

### 5. Retrieval (`retrieve.py`)

- `retrieve(query, filters, k)` runs BM25 and dense, fuses with reciprocal rank fusion, then reranks with a cross-encoder.
- Filters: `level`, `subject`, `framework` (AS or Ind AS).
- Diversity: at most 3 chunks per `doc_id` in the final top-k.
- `expand(node_key)` returns chunks linked to a reference node.

### 6. Agent (`agent.py`)

1. **Plan:** the LLM splits the question into 1–4 sub-questions and sets filters for each.
2. **Retrieve:** call `retrieve` once per sub-question.
3. **Check sufficiency:** the LLM marks each sub-question as covered or missing.
4. **Expand:** for missing ones, follow reference nodes found in retrieved chunks, or rewrite the query.
5. **Stop:** when all sub-questions are covered or after 3 hops.

Every step is logged to a trace (sub-questions, queries, chunk ids, hop count).

### 7. Answer (`answer.py`)

- Generate only from retrieved chunks. Each claim carries `[level / subject / chapter-unit / para]`.
- If a sub-question stays uncovered, say which part could not be answered.
- Show working for numerical questions, with the source of each rate or threshold.

## Evaluation

The benchmark is 30–40 official questions from the Suggested Answers and MTP files, run with those Q&A docs left out of the index.

| Question type | Target count | Example shape |
| --- | --- | --- |
| Single-doc | 8 | One concept, one chapter |
| Cross-doc | 10 | Two subjects or chapters, e.g. audit + Companies Act |
| Multi-hop | 10 | Answer needs a referenced standard or section |
| Numerical | 8 | Tax or accounting computation with rates and thresholds |

Metrics, reported per question type:

- **Retrieval recall@k:** are the gold source chapters in the retrieved set? Gold sources are tagged by hand.
- **Answer correctness:** LLM judge against the official answer, scored 0 / 0.5 / 1, with a 10-question human spot-check.
- **Citation precision:** share of cited chunks that support the claim.
- **Cost and latency:** tokens and seconds per question.

Every phase is compared with the Phase 2 baseline on the same question set.

## Build phases

Build one phase at a time. A phase starts only after the previous one passes its acceptance test.

1. **Ingest and chunk** (`ingest.py`, `chunk.py`)
   - Pass: all 244 files produce pages; both OCR files return more than 500 words; every chunk has `level`, `subject`, `chapter`; no table split across chunks in a 20-chunk manual sample.
2. **Hybrid baseline** (`index.py`, `retrieve.py`, a simple single-shot `answer.py`)
   - Pass: baseline scores recorded on the full eval set, broken down by question type.
3. **Eval harness** (`eval.py`)
   - Pass: one command runs all questions and writes per-type metrics to a CSV.
4. **Decomposition** (`agent.py`, plan + per-sub-question retrieval only)
   - Pass: cross-doc recall@k beats the baseline.
5. **Reference graph and agent loop** (`refs.py`, sufficiency check, expansion, hop cap)
   - Pass: multi-hop correctness beats Phase 4; on a 50-ref sample, the section-to-Act mapping is at least 90% correct.
6. **Citations and API** (final `answer.py`, FastAPI `/ask` returning answer, citations and trace)
   - Pass: citation precision at least 0.8 on the eval set.

## Non-goals and risks

Non-goals:

- Full GraphRAG with LLM entity extraction or community summaries. It would mean an LLM pass over \~6M tokens for links that regex already finds.
- Chapter-to-chapter edges (only 39 such references exist).
- A UI beyond the API, and answering from outside the corpus.

| Risk | Mitigation |
| --- | --- |
| A section ref is mapped to the wrong Act | Text-first Act detection, subject default second, 50-ref accuracy check in Phase 5 |
| AS and Ind AS answers get mixed | `framework` filter set by the planner; mixing only when the question compares them |
| Eval leakage from Q&A docs in the index | Separate collection, excluded during eval runs |
| Agent loops cost too much | Hop cap of 3 and at most 4 sub-questions; cost tracked per question |
| Tables and computations lost in extraction | Layout-preserving extraction; tables kept whole in chunks |

Open question: which LLM and embedding model the assignment allows or expects.
