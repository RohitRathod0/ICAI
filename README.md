# ICAI multi-doc RAG

Question answering over ICAI CA Intermediate and CA Final study material. Answers come only from the study material, and every claim cites its source as `[level / paper / chapter-unit / para]`. The full spec is in `ICAI multi-doc RAG PRD.md`.

## The problem

CA exam questions rarely sit inside one chapter. A typical question mixes:

- **several documents**, for example AS 14 (CA Inter Accounting) against Ind AS 103 (CA Final Financial Reporting), or a company-law provision plus its tax treatment;
- **a scenario instead of the term the material uses**: "an overloaded truck charged under two laws" is a question about *double jeopardy, section 26 of the General Clauses Act*, but those words appear only in the official answer;
- **computations** whose rates, thresholds and exceptions sit in different units.

Single-shot hybrid RAG (retrieve once with the whole question, answer once) handles one-chapter questions well. It fails on the rest. In the baseline run, recall@8 is 0.95 on single-doc questions, but only **14% of multi-hop and 33% of cross-doc questions get all their gold documents**. One query embeds a blend of concepts, the top 8 fill up with whichever concept dominates, and a scenario-worded question never reaches the technical term at all.

## Architecture

```mermaid
flowchart TD
    Q[Question] --> P[Planner LLM<br/>1-4 sub-questions<br/>+ level / subject / framework filters]
    P --> R1[Hybrid retrieval per sub-question]
    subgraph Retrieval [Hybrid retrieval, local GPU]
        B[BM25<br/>pipe-free text] --> F[RRF fusion]
        D[bge-m3 dense<br/>Chroma] --> F
        F --> X[bge-reranker-v2-m3<br/>cross-encoder]
    end
    R1 --> Retrieval
    Retrieval --> M[Select 12 chunks<br/>original question's top 8<br/>+ 4 from sub-questions,<br/>at most 3 per doc]
    M --> S{Sufficiency check LLM<br/>one call per hop,<br/>all sub-questions}
    S -- missing --> G[Follow reference nodes<br/>refs.py graph: AS / Ind AS / SA,<br/>Act sections, Rules]
    G -- nothing new --> W[Rewrite in technical terms<br/>and retrieve again]
    G --> M
    W --> M
    S -- covered or 3 hops --> A[Answer LLM<br/>numbered sources, cite every claim]
    A --> C[Citation mapping<br/>n -> level / paper / chapter / para]
    C --> V[Grounding check<br/>every section / standard in the answer<br/>must be in a cited chunk]
    V --> O[Answer + citations<br/>+ Unverified reference warnings]
```

| Phase | Modules | What it does |
| --- | --- | --- |
| 1. Ingest and chunk | `ingest.py`, `chunk.py` | PDF text, with OCR for scanned pages; heading-aware chunks of 300-800 tokens with level / subject / chapter / unit / para metadata |
| 2. Hybrid baseline | `index.py`, `retrieve.py`, `answer.py` | BM25 + bge-m3 fused with RRF, then a cross-encoder rerank; single-shot answer with citations |
| 3. Eval harness | `eval_set.py`, `eval.py` | 50 hand-reviewed questions; recall, correctness and citation judges; per-question checkpointing |
| 4. Decomposition agent | `agent.py` | Planner with filters, retrieval per sub-question, merge |
| 5. Reference graph + sufficiency loop | `refs.py`, `agent.py` | At most 3 hops: follow cited sections and standards, else rewrite the query |
| 6. Citations, grounding, app | `answer.py`, `app.py`, `static/index.html` | Unverified-reference check, FastAPI with live progress (SSE), single-page UI |
| Wide questions | `agent.py` (router), `wide.py` | A separate router call (route + concepts only) classifies each question as narrow / compositional / chain / wide; non-wide routes run the unchanged Phase 5 path, wide ones (the same concept across 3 or more frameworks / laws / standards) take breadth retrieval over the top 20 documents, a map call per document (3 at a time), a reduce call, and a coverage report. The page's wide-mode checkbox forces this path |

## Corpus

| | |
| --- | --- |
| PDFs | 244: 223 study-material chapters, 18 Suggested Answers, 3 MTPs |
| Levels | CA Inter (Accounting, Law, Taxation, Costing, Audit, FM-SM) and CA Final (FR, AFM, Audit, DT, IDT) |
| Chunks | 9,739: 8,229 study material (CA Inter 4,329, CA Final 3,900) and 1,510 Q&A (Suggested Answers and MTPs) |
| Index collections | `study` (searched) and `qa` (kept apart: the eval answers come from it) |
| Reference graph | 1,480 nodes (standards, Act sections, Rules), extracted by regex from the study chunks |
| Eval set | 50 questions from CA Inter Suggested Answers and MTPs: 22 single-doc, 6 cross-doc, 7 multi-hop, 8 numerical, 7 composed. 24 need 1 gold document, 21 need 2, 5 need 3. 3 are tagged Act-mismatch |

The ICAI PDFs and everything derived from them (`data/`) stay out of the repository.

## How to run

**1. Environment.** Python 3.12 and an NVIDIA GPU (the models run in fp16 and fit in 6 GB). Always use the project's own venv:

```bash
python -m venv .venv
.venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/pip install -r requirements.txt
```

Tesseract is needed only for ingest (OCR of scanned pages), at `C:\Program Files\Tesseract-OCR` or wherever `TESSERACT_CMD` points.

**2. API keys.** Put them in `.env`, which is gitignored. You only need the key for the provider the models in step 4 use:

```
GROQ_API_KEY=...
NVIDIA_API_KEY=...
OPENROUTER_API_KEY=...   # optional
MISTRAL_API_KEY=...      # optional
GEMINI_API_KEY=...       # optional
```

**3. Build the data and indexes**, once. The corpus defaults to the two unzipped Drive downloads in `~/Downloads`; to use other folders, set `ICAI_CORPUS_ROOTS` (separated by `;`).

```bash
.venv/Scripts/python ingest.py          # 244 PDFs -> data/pages.jsonl   (~50 s)
.venv/Scripts/python chunk.py           # -> data/chunks.jsonl           (~45 s)
.venv/Scripts/python models.py export   # fp16 copies of bge-m3 and the reranker
.venv/Scripts/python index.py           # BM25 + Chroma for both collections
.venv/Scripts/python refs.py            # reference graph: data/refs.jsonl, data/refs_index.json
```

**4. Run the app.**

```bash
.venv/Scripts/python -m uvicorn app:app --port 8000
# open http://localhost:8000
```

Environment settings:

| Variable | Default | Meaning |
| --- | --- | --- |
| `SYSTEM` | `phase5` | `baseline`, `phase4` or `phase5` |
| `REASONING_EFFORT` | `medium` | the effort used for every LLM role |
| `ROUTER` | `0` | `1` turns the router on (`SYSTEM=phase5` + router = eval system `phase6`); it stays off unless the router pass and the phase6 regression check pass. The wide-mode checkbox works either way |
| `LLM_MODEL`, `PLANNER_MODEL`, `SUFFICIENCY_MODEL` | Groq models (`config.py`) | e.g. `nvidia/nemotron-3.5-super-vl-120b-a12b` for all three; the provider follows from the model name |

API:

- `POST /ask {"question": "...", "wide": false}` returns `{answer, citations: [{n, label, chunk_id, snippet}], unverified_refs, trace, seconds}`. `answer` carries the labels inline, e.g. `[Final / FR / Ch 13-U2 / para 5.5]`.
- `GET /ask/stream?question=...&wide=false` sends Server-Sent Events as the question runs: `started`, `planning`, `route`, `sub_questions`, `retrieving`, `sufficiency`, `following_refs` or `rewriting`, `answering`, then `done` (with the `/ask` payload) or `error`. A wide question streams `breadth_retrieving` (per concept), `docs_found`, `mapping` (document i of N) and `reducing` instead, and its payload carries `coverage`: the documents used and those found but not used, with the reason.
- `GET /health`.

The retrieval models load once at startup. Questions run one at a time, because they share the GPU.

**5. Tests and eval.**

```bash
.venv/Scripts/python -m pytest tests           # no LLM calls, no models
.venv/Scripts/python eval.py --system baseline --name baseline
.venv/Scripts/python eval.py --system phase5 --retrieval-only --name phase5-retrieval
.venv/Scripts/python eval.py --derive-phase4 phase5-retrieval phase4
.venv/Scripts/python eval.py --system phase5 --name phase5
.venv/Scripts/python make_report.py            # rewrites the Evaluation section below
```

## Evaluation

<!-- EVAL:START -->

<!-- Generated by make_report.py; edit that script, not this section. -->

Runs: baseline: `baseline-nv` (50/50); phase4: `phase4-nv` pending (0/50); phase5: `phase5-nv` pending (0/50).

Models: answer: `nvidia/nemotron-3.5-super-vl-120b-a12b`; judge: `qwen/qwen4-35b-a3b`. Reasoning effort `medium`.

Recall is chapter level at k = 8 (a gold document counts as found when a chunk from its chapter/unit is retrieved). Correctness is judged 0 / 0.5 / 1 against the official answer; citation precision is the share of (claim, cited source) pairs the judge finds supported. Phase 4 is derived from Phase 5's pre-loop retrieval (same plan), so it has recall only.

### All 50 questions, per type

Questions per type: single-doc 22, cross-doc 6, multi-hop 7, numerical 8, composed 7, overall 50.

**Recall@8 (chapter level)**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.95 | 0.67 | 0.57 | 0.56 | 0.69 | 0.77 |
| Phase 4 (decomposition) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| Phase 5 (+ refs / sufficiency loop) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

**All gold docs found**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.95 | 0.33 | 0.14 | 0.25 | 0.43 | 0.58 |
| Phase 4 (decomposition) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| Phase 5 (+ refs / sufficiency loop) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

**Answer correctness (judge, 0-1)**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.77 | 0.67 | 0.64 | 0.50 | 0.64 | 0.68 |
| Phase 4 (decomposition) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| Phase 5 (+ refs / sufficiency loop) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

**Citation precision**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.96 | 0.96 | 0.86 | 0.94 | 0.93 | 0.94 |
| Phase 4 (decomposition) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| Phase 5 (+ refs / sufficiency loop) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

### Excluding the 3 Act-mismatch questions

Questions per type: single-doc 20, cross-doc 6, multi-hop 6, numerical 8, composed 7, overall 47.

**Recall@8 (chapter level)**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.95 | 0.67 | 0.58 | 0.56 | 0.69 | 0.76 |
| Phase 4 (decomposition) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| Phase 5 (+ refs / sufficiency loop) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

**All gold docs found**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.95 | 0.33 | 0.17 | 0.25 | 0.43 | 0.57 |
| Phase 4 (decomposition) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| Phase 5 (+ refs / sufficiency loop) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

**Answer correctness (judge, 0-1)**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.80 | 0.67 | 0.67 | 0.50 | 0.64 | 0.69 |
| Phase 4 (decomposition) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| Phase 5 (+ refs / sufficiency loop) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

**Citation precision**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.96 | 0.96 | 0.88 | 0.94 | 0.93 | 0.94 |
| Phase 4 (decomposition) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| Phase 5 (+ refs / sufficiency loop) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

### By number of gold documents

Recall@8 / all-gold-found, by how many documents the gold answer needs:

| System | 1 gold doc | 2 gold docs | 3+ gold docs |
| --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.96 / 0.96 (n=24) | 0.64 / 0.29 (n=21) | 0.37 / 0.00 (n=5) |
| Phase 4 (decomposition) | _pending_ | _pending_ | _pending_ |
| Phase 5 (+ refs / sufficiency loop) | _pending_ | _pending_ | _pending_ |

### Key questions

| Question | Baseline (hybrid, single shot) | Phase 4 (decomposition) | Phase 5 (+ refs / sufficiency loop) |
| --- | --- | --- | --- |
| q18: overloaded truck, two laws: needs the double-jeopardy term | recall 0.00, correct 0.0 | _pending_ | _pending_ |
| q14: long numerical answer (truncation case) | recall 0.50, correct 0.0 | _pending_ | _pending_ |
| q26: multi-hop chain | recall 0.50, correct 1.0 | _pending_ | _pending_ |

### Improved / regressed questions (recall)

| vs baseline | Improved (recall up) | Regressed (recall down) |
| --- | --- | --- |
| Phase 4 (decomposition) | _pending_ | _pending_ |
| Phase 5 (+ refs / sufficiency loop) | _pending_ | _pending_ |

### Cost and latency

| Run | Seconds per question | Tokens per question | Truncation retries | Planner fallback rate | Sufficiency checks per question |
| --- | --- | --- | --- | --- | --- |
| `baseline-nv` | 111 | 11217 | 1 | n/a | n/a |

<!-- EVAL:END -->

## Known gaps

- **Income-tax Act 2025 vs 1961.** The CA Inter Income-tax study material follows the Income-tax Act, 2025 (new section numbers, "tax year"). Every Suggested Answer and MTP (May 24 to May 26) follows the Income-tax Act, 1961. The 3 eval questions affected (q01, q09, q27) are tagged `act_mismatch`, and every metric is reported with and without them. The material has no old-to-new crosswalk: there are only 6 inline mentions, covering 5 sections, so none is built.
- **Two truncated source PDFs.** `FR Ch 13 Unit 2` and `FM Ch 9 Unit 3` are one-page PDFs whose other pages were removed from the file; OCR cannot recover them. Download them again from the ICAI BoS site.
- **Latency on free-tier endpoints.** The reasoning models think for thousands of tokens before each short JSON reply, and free endpoints are slow. On NVIDIA's free endpoint, a Phase 5 question takes about 6 minutes on average: 1 planner call plus about 2.7 sufficiency checks, at about 1.5 minutes each. Local retrieval takes seconds. The app streams progress so the page is never blank. Options are lower effort for the planner and the sufficiency check, or a paid endpoint.
- **Wide questions (10+ files).** A question that needs many documents (for example related-party treatment across AS 18, Ind AS 24, section 188, SA 550, CARO and GST valuation) does not fit a plan of at most 4 sub-questions and k = 12 sources. `wide.py` adds a map-reduce path for questions the router marks "wide" (eval system `phase6`), or that the user sends with wide mode on. Router check (`router_pass.py`, route vs question type over every eval question): the first pass used "more than 4 documents" as the wide threshold and routed only 3 of 5 wide questions wide (0 of 61 others), the two misses having 3 and 4 framework slots. The threshold was revised once, to "the same concept across 3 or more frameworks / laws / standards" (with "a few distinct concepts" as compositional), and re-checked with 3 held-out wide questions written after the revision and not used for tuning.
- **Eval covers CA Inter only.** Suggested Answers and MTPs exist for CA Inter only, so CA Final and the AS vs Ind AS separation are not covered by the benchmark.
