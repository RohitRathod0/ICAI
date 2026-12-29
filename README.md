# ICAI multi-doc RAG

Question answering over ICAI CA Intermediate and CA Final study material. Answers come only from the study material, and every claim cites its source as `[level / paper / chapter-unit / para]`. The full spec is in `ICAI multi-doc RAG PRD.md`.

## The problem

CA exam questions rarely sit inside one chapter. A typical question mixes:

- **several documents**, for example AS 14 (CA Inter Accounting) against Ind AS 103 (CA Final Financial Reporting), or a company-law provision plus its tax treatment;
- **a scenario instead of the term the material uses**: "an overloaded truck charged under two laws" is a question about *double jeopardy, section 26 of the General Clauses Act*, but those words appear only in the official answer;
- **computations** whose rates, thresholds and exceptions sit in different units.

Single-shot hybrid RAG (retrieve once with the whole question, answer once) handles one-chapter questions well. It fails on the rest. In the baseline run, recall@12 is 0.95 on single-doc questions, but only **29% of multi-hop and 33% of cross-doc questions get all their gold documents**. One query embeds a blend of concepts, the top 12 fill up with whichever concept dominates, and a scenario-worded question never reaches the technical term at all.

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
| Eval set | 50 questions from CA Inter Suggested Answers and MTPs: 22 single-doc, 6 cross-doc, 7 multi-hop, 8 numerical, 7 composed. 24 need 1 gold document, 21 need 2, 5 need 3. 3 are tagged Act-mismatch. Plus 11 CA Final questions and 8 wide questions (5 + 3 held out) |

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
ANTHROPIC_API_KEY=...    # the evaluation below runs on claude-haiku-5-5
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

Runs: baseline: `baseline-haiku-k12` (50/50); phase4: `phase4-haiku-k12` (50/50); phase5: `phase5-haiku-k12` (50/50).

Models: answer: `claude-haiku-5-5`; judge: `claude-haiku-5-5`; planner: `claude-haiku-5-5`; sufficiency: `claude-haiku-5-5`. Reasoning effort `medium`.

Every system gets the same budget of 12 chunks per question. Recall is chapter level at k = 12 (a gold document counts as found when a chunk from its chapter/unit is retrieved). Correctness is judged 0 / 0.5 / 1 against the official answer; citation precision is the share of (claim, cited source) pairs the judge finds supported. Phase 4 is derived from Phase 5's pre-loop retrieval (same plan), so it has recall only.

### How to read this

- **Correctness, Phase 5 minus baseline:** +0.07 on the 50 Inter questions, -0.14 on the 11 Final questions, +0.03 on all 61 (better on 7, worse on 5). That is too small a gap, on too few questions, to call a real difference.
- Each system ran once. The answers vary from run to run, and one question can move an Inter type average by up to 0.17.
- One small model (Claude Haiku 5.5) writes, plans and judges, so it grades its own answers. On 24 earlier answers its judge gave the same score as a gpt-oss judge on 19, and was within half a point on all 24.

### All 50 questions, per type

Questions per type: single-doc 22, cross-doc 6, multi-hop 7, numerical 8, composed 7, overall 50.

**Recall@12 (chapter level)**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.95 | 0.67 | 0.68 | 0.72 | 0.76 | 0.82 |
| Phase 4 (decomposition) | 1.00 | 0.92 | 0.64 | 0.66 | 0.88 | 0.87 |
| Phase 5 (+ refs / sufficiency loop) | 1.00 | 0.92 | 0.64 | 0.66 | 0.95 | 0.88 |

**All gold docs found**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.95 | 0.33 | 0.29 | 0.50 | 0.57 | 0.66 |
| Phase 4 (decomposition) | 1.00 | 0.83 | 0.29 | 0.38 | 0.71 | 0.74 |
| Phase 5 (+ refs / sufficiency loop) | 1.00 | 0.83 | 0.29 | 0.38 | 0.86 | 0.76 |

**Answer correctness (judge, 0-1)**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.73 | 0.58 | 0.57 | 0.44 | 0.64 | 0.63 |
| Phase 4 (decomposition) | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ |
| Phase 5 (+ refs / sufficiency loop) | 0.80 | 0.58 | 0.57 | 0.62 | 0.71 | 0.70 |

**Citation precision**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.88 | 0.69 | 0.69 | 0.66 | 0.68 | 0.77 |
| Phase 4 (decomposition) | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ |
| Phase 5 (+ refs / sufficiency loop) | 0.87 | 0.78 | 0.80 | 0.79 | 0.68 | 0.80 |

### Excluding the 3 Act-mismatch questions

Questions per type: single-doc 20, cross-doc 6, multi-hop 6, numerical 8, composed 7, overall 47.

**Recall@12 (chapter level)**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.95 | 0.67 | 0.67 | 0.72 | 0.76 | 0.81 |
| Phase 4 (decomposition) | 1.00 | 0.92 | 0.67 | 0.66 | 0.88 | 0.87 |
| Phase 5 (+ refs / sufficiency loop) | 1.00 | 0.92 | 0.67 | 0.66 | 0.95 | 0.88 |

**All gold docs found**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.95 | 0.33 | 0.33 | 0.50 | 0.57 | 0.66 |
| Phase 4 (decomposition) | 1.00 | 0.83 | 0.33 | 0.38 | 0.71 | 0.74 |
| Phase 5 (+ refs / sufficiency loop) | 1.00 | 0.83 | 0.33 | 0.38 | 0.86 | 0.77 |

**Answer correctness (judge, 0-1)**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.78 | 0.58 | 0.58 | 0.44 | 0.64 | 0.65 |
| Phase 4 (decomposition) | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ |
| Phase 5 (+ refs / sufficiency loop) | 0.85 | 0.58 | 0.67 | 0.62 | 0.71 | 0.73 |

**Citation precision**

| System | single-doc | cross-doc | multi-hop | numerical | composed | overall |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.87 | 0.69 | 0.75 | 0.66 | 0.68 | 0.77 |
| Phase 4 (decomposition) | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ | _retrieval only_ |
| Phase 5 (+ refs / sufficiency loop) | 0.87 | 0.78 | 0.82 | 0.79 | 0.68 | 0.80 |

### By number of gold documents

Recall@12 / all-gold-found, by how many documents the gold answer needs:

| System | 1 gold doc | 2 gold docs | 3+ gold docs |
| --- | --- | --- | --- |
| Baseline (hybrid, single shot) | 0.96 / 0.96 (n=24) | 0.71 / 0.43 (n=21) | 0.57 / 0.20 (n=5) |
| Phase 4 (decomposition) | 1.00 / 1.00 (n=24) | 0.81 / 0.62 (n=21) | 0.48 / 0.00 (n=5) |
| Phase 5 (+ refs / sufficiency loop) | 1.00 / 1.00 (n=24) | 0.83 / 0.67 (n=21) | 0.48 / 0.00 (n=5) |

### Key questions

| Question | Baseline (hybrid, single shot) | Phase 4 (decomposition) | Phase 5 (+ refs / sufficiency loop) |
| --- | --- | --- | --- |
| q18: overloaded truck, two laws: needs the double-jeopardy term | recall 0.00, correct 0.0 | recall 1.00 | recall 1.00, correct 1.0 |
| q14: long numerical answer (truncation case) | recall 0.50, correct 0.0 | recall 1.00 | recall 1.00, correct 0.0 |
| q26: multi-hop chain | recall 0.50, correct 0.5 | recall 0.50 | recall 0.50, correct 1.0 |

### Improved / regressed questions (recall)

| vs baseline | Improved (recall up) | Regressed (recall down) |
| --- | --- | --- |
| Phase 4 (decomposition) | q14, q18, q37, q43, q46, q51 | q27, q32 |
| Phase 5 (+ refs / sufficiency loop) | q14, q18, q37, q43, q46, q48, q51 | q27, q32 |

### Correctness, question by question

Phase 5 vs baseline on 50 questions: better on 6 (q18, q22, q26, q29, q31, q48), worse on 1 (q27), equal on 43.

### Cost and latency

| Run | Seconds per question | Tokens per question | Answers cut and retried | Planner fallback rate | Sufficiency checks per question | USD per question (with judging) |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline-haiku-k12` | 10 | 17637 | 5 | n/a | n/a | 0.0033 |
| `phase5-haiku-k12` | 26 | 39026 | 3 | 0.00 | 2.14 | 0.0058 |

### Wide questions (5, one concept across 3-6 chapters)

Recall is over every chunk the system scored: the 12 sent to the answer step for baseline / Phase 5, every chunk sent to the map step for the wide path. Correctness is judged per framework slot (0 / 0.5 / 1 each) and averaged.

| System | Chunks scored per q | Recall | All gold found | Slots covered | Correctness (slot avg) | Citation precision | Seconds per q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) `baseline-haiku-k12-wide` | 12 | 0.84 | 0.40 | 18/22 | 0.60 | 0.87 | 24 |
| Phase 5 (+ refs / sufficiency loop) `phase5-haiku-k12-wide` | 12 | 0.89 | 0.60 | 19/22 | 0.70 | 0.97 | 43 |
| Phase 6 (router + wide map-reduce) `phase6-haiku-k12-wide` (routes: w01 wide, w02 wide, w03 wide, w04 wide, w05 wide) | 51 | 1.00 | 1.00 | 22/22 | 0.52 | 0.87 | 38 |

Per question (gold slots found, slot-averaged correctness):

| Question | Baseline (hybrid, single shot) | Phase 5 (+ refs / sufficiency loop) | Phase 6 (router + wide map-reduce) |
| --- | --- | --- | --- |
| w01 | 4/6 slots, correct 0.50 | 4/6 slots, correct 0.33 | 6/6 slots, correct 0.42 |
| w02 | 3/3 slots, correct 0.67 | 3/3 slots, correct 0.67 | 3/3 slots, correct 0.33 |
| w03 | 3/4 slots, correct 0.50 | 4/4 slots, correct 1.00 | 4/4 slots, correct 0.75 |
| w04 | 4/5 slots, correct 0.60 | 4/5 slots, correct 0.60 | 5/5 slots, correct 0.70 |
| w05 | 4/4 slots, correct 0.75 | 4/4 slots, correct 0.88 | 4/4 slots, correct 0.38 |

### Wide questions, held out (3)

Written after the router prompt was fixed and not used for tuning. Their keys were not reviewed by a person.

| System | Chunks scored per q | Recall | All gold found | Slots covered | Correctness (slot avg) | Citation precision | Seconds per q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) `baseline-haiku-k12-wide-heldout` | 12 | 1.00 | 1.00 | 9/9 | 0.56 | 0.82 | 32 |
| Phase 5 (+ refs / sufficiency loop) `phase5-haiku-k12-wide-heldout` | 12 | 0.89 | 0.67 | 8/9 | 0.50 | 0.81 | 47 |
| Phase 6 (router + wide map-reduce) `phase6-haiku-k12-wide-heldout` (routes: h01 wide, h02 wide, h03 wide) | 47 | 1.00 | 1.00 | 9/9 | 0.50 | 0.85 | 52 |

Per question (gold slots found, slot-averaged correctness):

| Question | Baseline (hybrid, single shot) | Phase 5 (+ refs / sufficiency loop) | Phase 6 (router + wide map-reduce) |
| --- | --- | --- | --- |
| h01 | 3/3 slots, correct 0.50 | 3/3 slots, correct 0.50 | 3/3 slots, correct 0.33 |
| h02 | 3/3 slots, correct 0.50 | 2/3 slots, correct 0.33 | 3/3 slots, correct 0.50 |
| h03 | 3/3 slots, correct 0.67 | 3/3 slots, correct 0.67 | 3/3 slots, correct 0.67 |

Over all 31 wide slots, the Phase 6 map step marked the right chapter "NOT RELEVANT" for 12. Those slots score 0.17 on average, the other 19 score 0.74. So the wide path finds the chapters but drops part of them before the answer is written. The likely cause is the map prompt: it shows one document with the whole multi-framework question. This is not fixed yet.

### CA Final (11 questions, k = 12)

| System | Type | n | Recall | All gold found | Correctness | Citation precision |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) | final-single | 8 | 1.00 | 1.00 | 0.94 | 0.57 |
| Baseline (hybrid, single shot) | final-composed | 3 | 1.00 | 1.00 | 0.83 | 0.60 |
| Baseline (hybrid, single shot) | overall | 11 | 1.00 | 1.00 | 0.91 | 0.58 |
| Phase 5 (+ refs / sufficiency loop) | final-single | 8 | 1.00 | 1.00 | 0.81 | 0.69 |
| Phase 5 (+ refs / sufficiency loop) | final-composed | 3 | 1.00 | 1.00 | 0.67 | 0.64 |
| Phase 5 (+ refs / sufficiency loop) | overall | 11 | 1.00 | 1.00 | 0.77 | 0.67 |

Correctness. Phase 5 vs baseline on 11 questions: better on 1 (f10), worse on 4 (f04, f08, f09, f11), equal on 6.

### Router

Route chosen vs question type, over every eval question (Inter, Final, wide, held out). Only the wide route changes what the system does.

Router pass `router-pass-haiku`: 69/69 questions, planner `claude-haiku-5-5`.

| Question type | narrow | compositional | chain | wide | n |
| --- | --- | --- | --- | --- | --- |
| single-doc | 7 | 9 | 6 | 0 | 22 |
| cross-doc | 0 | 2 | 4 | 0 | 6 |
| multi-hop | 2 | 2 | 3 | 0 | 7 |
| numerical | 0 | 2 | 6 | 0 | 8 |
| composed | 0 | 1 | 6 | 0 | 7 |
| final-single | 0 | 1 | 7 | 0 | 8 |
| final-composed | 0 | 0 | 3 | 0 | 3 |
| wide | 0 | 0 | 0 | 8 | 8 |
| all | 9 | 17 | 35 | 8 | 69 |

Wide -> wide: 8/8 (missed: none). Non-wide -> wide: 0/61 (target <= 2; none). Target MET.

Seconds per route call: mean 1.1, median 0.7, max 24.1; completion tokens mean 38; cut replies retried 0.

### What we tried

Tried and left out: a calculator, worked-example templates and a per-sub-question checklist in the answer step (`ANSWER_PROMPT=v4`). On a 7-question pilot correctness did not improve (baseline 0.50 to 0.43, Phase 5 0.43 to 0.29). 97 of the 105 sums written out in the earlier answers were already right: the errors are method errors (a wrong figure or step chosen), which a calculator does not fix. The model also writes the steps without seeing their results, so it cannot notice a balance sheet that does not balance. The three parts were tested together, so their separate effects are unknown. The code stays in `calc.py` and `templates.py`, off by default. The runs above use `ANSWER_PROMPT=v3`.

<!-- EVAL:END -->

## Known gaps

- **Income-tax Act 2025 vs 1961.** The CA Inter Income-tax study material follows the Income-tax Act, 2025 (new section numbers, "tax year"). Every Suggested Answer and MTP (May 24 to May 26) follows the Income-tax Act, 1961. The 3 eval questions affected (q01, q09, q27) are tagged `act_mismatch`, and every metric is reported with and without them. The material has no old-to-new crosswalk: there are only 6 inline mentions, covering 5 sections, so none is built.
- **Two truncated source PDFs.** `FR Ch 13 Unit 2` and `FM Ch 9 Unit 3` are one-page PDFs whose other pages were removed from the file; OCR cannot recover them. Download them again from the ICAI BoS site.
- **Latency.** On Claude Haiku 5.5 a Phase 5 question takes about 26 seconds, against 10 for the baseline. On NVIDIA's free endpoint it took about 6 minutes, because the reasoning models there think for thousands of tokens before each short JSON reply. The app streams progress so the page is never blank.
- **Wide questions (one concept across many chapters).** The router recognises them (8 of 8, with none of the other 61 questions sent there), and the map-reduce path in `wide.py` finds every gold chapter. Its answers are still not better than Phase 5's: the map step marks many of the right chapters "NOT RELEVANT", so their content never reaches the answer (see Evaluation). The router therefore stays off by default. The router prompt's definition of "wide" was revised once after an earlier pass; the 3 held-out questions were written after that.
- **Multi-hop recall.** Phase 5 does not beat the baseline here (0.64 against 0.68 on 7 questions), and no system finds all documents for most questions that need 3 or more.
- **Small eval set.** 50 CA Inter questions, 11 CA Final and 8 wide. One run per system, so small differences are noise. The AS vs Ind AS separation is only touched by the wide questions.
