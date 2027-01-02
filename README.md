# ICAI multi-doc RAG

Question answering over ICAI CA Intermediate and CA Final study material. Answers come only from the study material, and every claim cites its source as `[level / paper / chapter-unit / para]`. The full spec is in `ICAI multi-doc RAG PRD.md`.

## Deployment

**https://huggingface.co/spaces/rohit21789/icai-tutor** (access code shared separately)

The app runs on a free Hugging Face ZeroGPU Space: the same FastAPI app, page and retrieval models as on the laptop. On 20 evaluation questions the Space found the same 12 chunks as the laptop every time.

- **Daily GPU quota:** the search uses the visitor's own free ZeroGPU time, which is limited in minutes (5 a day when signed in to a free Hugging Face account, 2 without) and in the number of runs. **Sign in and use the link above**, not the bare `hf.space` address: only the page on huggingface.co tells the app's GPU calls who is signed in. The line under the Ask button says whether you were recognised, without using any GPU time. A question takes one GPU run, from its first search to its last. Only the optional repair (`QUALITY_PASS=1` with `COVERAGE_REPAIR=1`) needs a second, short run.
- **When ZeroGPU refuses,** the same models run on a [Modal](https://modal.com) T4 instead (`modal_gpu.py`), if it is set up. If that fails too, the page says "Temporarily busy"; there is no lower-quality answer without reranking. The Space's log has one `[gpu]` line per question: path, signed in or not, runs and seconds.
- **Gemini:** the 20 free calls a day are shared by everyone; after that Claude Haiku answers.
- **Time per question:** 72 to 121 s in the live test, of which routing, planning and searching took 2.5 to 4 s. The rest is Gemini writing the answer.
- **Sleep:** an unused Space goes to sleep after about two days. The next visit wakes it up; loading the models took about 20 s.
- **Data:** the index is in a private dataset and the spend and Gemini counters are in a private bucket. The laptop and the Space share the counters, so one `HAIKU_SPEND_CAP_USD` covers both.

To deploy your own (`HF_TOKEN` with write access in `.env`, account older than 30 days with a verified email):

1. `python deploy_space.py setup`, then `index`, then `code`.
2. In the Space's settings, add the secrets `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `APP_ACCESS_CODE` and `HAIKU_SPEND_CAP_USD`. Until the first three are there, the Space serves only a page that names the missing ones.
3. Set `COUNTERS_BUCKET=<you>/icai-tutor-counters` in the laptop's `.env` and run `python counters.py`. The Space makes no Haiku calls before it can read the laptop's total. Run it again after an evaluation on the laptop.
4. Optional, the second GPU: make a [Modal](https://modal.com) account (Starter plan: $30 of compute free each month; it needs a card, so set a workspace budget). Run `python -m modal setup` and `python -m modal deploy modal_gpu.py`, then add the secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` to the Space.

`space_app.py` is the Space's entry point; `space_gradio.py` puts the questions through Gradio, whose own browser client is how Hugging Face recognises a visitor; `space/` holds its settings and package list.

## Backup: laptop + ngrok

**https://music-familiar-baton.ngrok-free.dev** (same access code)

The first visit shows ngrok's own notice page; press "Visit Site", then enter the access code. The demo runs on a laptop behind an ngrok tunnel, so the link works only while that laptop is on. Questions are answered one at a time.

To run the same thing yourself: follow [How to run](#how-to-run), open `http://localhost:8000`, and leave `APP_ACCESS_CODE` empty if only you use it. To share it through your own link:

1. Install ngrok (`winget install Ngrok.Ngrok`) and run `ngrok config add-authtoken <your token>` once.
2. In `.env`, set `APP_ACCESS_CODE` and `NGROK_DOMAIN` (your free static domain from dashboard.ngrok.com).
3. Start `run_demo.bat`. It starts the app on port 8000 and the tunnel, and starts either one again if it crashes. The models load once, at the start. Ctrl+C stops both.

`/ask` and `/ask/stream` answer 401 without the code, and 10 wrong codes from one address block it for 10 minutes. The app stops calling Claude Haiku when the total in `data/haiku_spend.json` reaches `HAIKU_SPEND_CAP_USD` ($2.00 by default); the total survives restarts.

## The problem

CA exam questions rarely sit inside one chapter. A typical question mixes:

- **several documents**, for example AS 14 (CA Inter Accounting) against Ind AS 103 (CA Final Financial Reporting), or a company-law provision plus its tax treatment;
- **a scenario instead of the term the material uses**: "an overloaded truck charged under two laws" is a question about *double jeopardy, section 26 of the General Clauses Act*, but those words appear only in the official answer;
- **computations** whose rates, thresholds and exceptions sit in different units.

Single-shot hybrid RAG (retrieve once with the whole question, answer once) handles one-chapter questions well. It fails on the rest. In the baseline run, recall@12 is 0.95 on single-doc questions, but only **29% of multi-hop and 33% of cross-doc questions get all their gold documents**. One query embeds a blend of concepts, the top 12 fill up with whichever concept dominates, and a scenario-worded question never reaches the technical term at all.

## Architecture

```mermaid
flowchart TD
    Q[Question] --> RT{Router LLM}
    Q -. wide-mode checkbox .-> WD
    RT -- narrow --> N[One hybrid search<br/>top 12 chunks]
    N --> A
    WD[wide.py on Haiku: breadth search,<br/>each chapter asked about its own concept,<br/>extracts combined into one answer]
    WD --> C
    RT -- compositional / chain / wide --> P[Planner LLM<br/>1-4 sub-questions<br/>+ level / subject / framework filters]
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
    S -- covered or 3 hops --> A[Gemini Helium, one call<br/>numbered sources, cite every claim]
    A -. any error, or no reply in 120 s .-> AH[Claude Haiku answers<br/>from the same sources]
    AH --> C
    A --> C[Citation mapping<br/>n -> level / paper / chapter / para]
    C --> V[Grounding check<br/>every section / standard in the answer<br/>must be in a cited chunk]
    V --> O[Answer + citations<br/>+ Unverified reference warnings]
    C -. only with QUALITY_PASS=1 .-> QP[Haiku checks figures and references<br/>against the sources instead]
    QP -.-> O
```

| Phase | Modules | What it does |
| --- | --- | --- |
| 1. Ingest and chunk | `ingest.py`, `chunk.py` | PDF text, with OCR for scanned pages; heading-aware chunks of 300-800 tokens with level / subject / chapter / unit / para metadata |
| 2. Hybrid baseline | `index.py`, `retrieve.py`, `answer.py` | BM25 + bge-m3 fused with RRF, then a cross-encoder rerank; single-shot answer with citations |
| 3. Eval harness | `eval_set.py`, `eval.py` | 50 hand-reviewed questions; recall, correctness and citation judges; per-question checkpointing |
| 4. Decomposition agent | `agent.py` | Planner with filters, retrieval per sub-question, merge |
| 5. Reference graph + sufficiency loop | `refs.py`, `agent.py` | At most 3 hops: follow cited sections and standards, else rewrite the query |
| 6. Citations, grounding, app | `answer.py`, `app.py`, `static/index.html` | Unverified-reference check, FastAPI with live progress (SSE), single-page UI |
| Optional quality pass, off by default | `verify.py`, `agent.py`, `answer.py` | See [Optional quality pass](#optional-quality-pass-added-after-the-evaluation) |
| Router and wide questions | `agent.py` (router), `wide.py` | A small router call labels each question. In the app, narrow questions take the Phase 2 baseline and all others Phase 5. The page's wide-mode checkbox forces the map-reduce path instead, for one concept across 3 or more frameworks, laws or standards (the evaluation's "routed" rows send wide questions there on their own): find documents for every concept, ask each document only about its own concept, combine the extracts, and report which documents were used |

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

**2. API keys.** Copy `.env.example` to `.env` (gitignored) and fill in two keys. The file lists every other setting with its default.

```
GEMINI_API_KEY=...       # writes the final answer; without it Claude Haiku answers
ANTHROPIC_API_KEY=...    # Claude Haiku: router, planner, sufficiency check, fallback answers
```

**3. Build the data and indexes**, once. The ICAI PDFs are not in this repository: get the "CA Final" and "CA Inter" folders of the corpus and unzip them, keeping their folder structure (`CA Final/Financial Reporting/Chapter 13/Chapter 13 Unit 2.pdf`), which is where level, paper and chapter come from. The default location is the two unzipped Drive downloads in `~/Downloads`; for other folders set `ICAI_CORPUS_ROOTS` in `.env` (separated by `;` on Windows). The first run also downloads the two retrieval models from Hugging Face (about 4.5 GB).

```bash
.venv/Scripts/python ingest.py          # 244 PDFs -> data/pages.jsonl   (~50 s)
.venv/Scripts/python chunk.py           # -> data/chunks.jsonl           (~45 s)
.venv/Scripts/python models.py export   # fp16 copies of bge-m3 and the reranker
.venv/Scripts/python index.py           # BM25 + Chroma for both collections
.venv/Scripts/python refs.py            # reference graph: data/refs.jsonl, data/refs_index.json
```

**4. Run the app.** One command serves the page and the API:

```bash
.venv/Scripts/python -m uvicorn app:app --port 8000
# open http://localhost:8000
```

Who does what: **Gemini Helium writes the final answer** on every route, in one call. The router, planner and sufficiency check run on Claude Haiku 5.5. A Gemini 503 is tried once more after 10 seconds, but only while fewer than 14 of the day's calls are used. If Gemini fails in any other way, or again (daily limit, 503, no reply within 120 seconds, bad key, empty or cut-off answer), Haiku answers from the same sources. The page says who answered and why, and its footer counts today's Gemini calls. Google's free tier allows 20 a day and resets at midnight Pacific time; the count covers this project's own calls. Gemini's answers get one extra prompt rule, no LaTeX, and `plain_text.py` turns any formula that still arrives as LaTeX into plain text.

On Gemini's free tier, Google may use the questions and the study-material excerpts sent with them to improve its products. Use a paid key, or set `APP_ANSWER_MODEL=claude-haiku-5-5`, if that is not acceptable.

Environment settings (the main ones; `.env.example` has all of them):

| Variable | Default | Meaning |
| --- | --- | --- |
| `SYSTEM` | `phase5` | `baseline`, `phase4` or `phase5` |
| `REASONING_EFFORT` | `medium` | the effort used for every LLM role |
| `APP_ANSWER_MODEL` | `gemini-helium` | Writes the final answer in the app. `claude-haiku-5-5`: no Gemini at all |
| `APP_ACCESS_CODE` | empty | Visitors must enter this code. Empty: no gate |
| `APP_ANSWER_TIMEOUT_S` | `120` | No reply after this many seconds: Haiku answers |
| `GEMINI_DAILY_LIMIT` | `20` | The limit the footer shows; `0` for a paid key |
| `HAIKU_SPEND_CAP_USD` | `2.0` | Total Anthropic spend over the life of `data/haiku_spend.json`. Calls stop when it is reached |
| `ROUTER` | `1` | Routes each question: narrow to the baseline, everything else to `SYSTEM`. `0` sends everything to `SYSTEM`. The page's wide-mode checkbox forces `wide.py` either way; that path runs on Haiku alone |
| `QUALITY_PASS` | `0` | `0`: the app works as evaluated. `1`: the optional check after the answer, with the newer sufficiency and framework rules |
| `COVERAGE_REPAIR` | `0` | With `QUALITY_PASS=1`: `1` also makes the app search again for the parts an answer calls not covered, and rewrite those sentences |
| `PLANNER_MODEL`, `SUFFICIENCY_MODEL` | `claude-haiku-5-5` | The planner's model also routes. The provider follows from the model name |
| `LLM_MODEL`, `HARD_LLM_MODEL`, `JUDGE_MODEL` | `claude-haiku-5-5` | Evaluation runs only: answer model, answer model for every route except narrow, judge |
| `ANSWER_PROMPT` | `v3` | Answer prompt version |

API (with `APP_ACCESS_CODE` set, send the code as the header `X-Access-Code`; the page uses a cookie from `POST /access {"code": "..."}`):

- `POST /ask {"question": "...", "wide": false}` returns `{answer, citations: [{n, label, source, chunk_id, snippet}], unverified_refs, coverage, trace, seconds, fallback, answered_by}`. `answered_by` is `{model, name}`; `fallback` is null, or `{from, to, reason}` when Haiku had to step in. `source` is the label in parts: `{level, subject, chapter_unit, para}`. `answer` carries the labels inline, e.g. `[Final / FR / Ch 13-U2 / para 5.5]`; two sources with the same label get `(part 1)`, `(part 2)`. `unverified_refs` lists the sections and standards that no cited source names, and rules the answer assumed; with `QUALITY_PASS=1` it lists the figures and references that no source confirms, and `trace.verification` has the whole check.
- `GET /ask/stream?question=...&wide=false` sends Server-Sent Events as the question runs: `started`, `routing`, `route`, `planning`, `sub_questions`, `retrieving`, `sufficiency`, `following_refs` or `rewriting`, `answering`, then `done` (with the `/ask` payload) or `error` (`title` and `hint` in plain words, `message` with the technical detail). `fallback` comes in between when Haiku takes over. With `QUALITY_PASS=1`, `verifying` follows the answer, and with `COVERAGE_REPAIR=1` also `repairing` and `completing`. With wide mode on, the stream has `breadth_retrieving` (per concept), `docs_found`, `mapping` (document i of N) and `reducing` instead, and the payload carries `coverage`: the documents used and those found but not used, with the reason.
- `GET /health` returns `access` (`ok` or `code needed`) and, with the code, the system, the model per role, `quality_pass` and `coverage_repair` (0 or 1) and `gemini_quota`: `{model, used, limit, resets_at}`.

The Haiku fallback exists only in the app. In an evaluation run an error stops the run, so its results never mix models.

`python ui_screenshots.py` checks the page in Chrome with a fake LLM and sample text (no model, no API call) and saves screenshots in `docs/screenshots/`. It needs Google Chrome.

The retrieval models load once at startup. Questions run one at a time, because they share the GPU.

**5. Tests and eval.**

```bash
.venv/Scripts/python -m pytest tests           # no LLM calls, no models, no data files

# the eval sets hold ICAI text, so they are not in this repository (data/eval/); these commands need them
.venv/Scripts/python eval.py --system baseline --name baseline
.venv/Scripts/python eval.py --system phase5 --retrieval-only --name phase5-retrieval
.venv/Scripts/python eval.py --derive-phase4 phase5-retrieval phase4
.venv/Scripts/python eval.py --system phase5 --name phase5
.venv/Scripts/python make_report.py            # rewrites the Evaluation section below
```

## Models tried

The same questions, the same retrieved chunks and the same answer prompt went to each model; only the answer model changes (Sonnet and Nemotron also got one line asking for no LaTeX). Claude Haiku 5.5 judged every answer.

| Answer model | Questions | Correctness | Haiku on the same questions | Citation precision (Haiku) | Seconds per answer | Result |
| --- | --- | --- | --- | --- | --- | --- |
| **Claude Haiku 5.5**, thinking off | all 69 | 0.70 | | 0.81 | 28 for the whole question | The full evaluation below. Cheap ($0.006 per question with judging) and fast |
| **Gemini Helium** | 20 of all types | **0.80** | 0.59 | 0.84 (0.78) | 42 (10 to 97) | Better on 10, equal on 9, worse on 1. LaTeX in 6 of 20 answers |
| Claude Sonnet 5.5, thinking off | 6 hard | 0.33 | 0.25 | 0.86 (0.60) | not measured (batch) | Helium scored 0.58 on these 6. One answer was cut off, one had no citations |
| Gemini 3.8 Flash | 5 hard | 0.40 | 0.20 | 0.74 (0.60) | 202 | Helium scored 0.60 on these 5, in 55 seconds each |
| NVIDIA Nemotron 3.5 Super 120B | 15 | 0.40 | 0.60 | 0.80 (0.74, 11 questions) | 146, on 11 questions | Only 8 usable answers (0.75 on those): 4 questions stalled, 3 replies came back empty |

**Caveats**

- **Small, chosen subsets.** The 20 questions were picked to cover every type, and the 5 and 6 are the ones Haiku did badly on, so Haiku's own score there is low by selection. One question moves a 5-question average by up to 0.20. Rows with different questions cannot be compared with each other.
- **Thinking differs.** Haiku and Sonnet ran with thinking off, Sonnet with at most 2,500 output tokens. Gemini and Nemotron think before they answer, and that cannot be turned off for Gemini; both had up to 16,000 tokens. Part of Helium's lead may come from that.
- **The judge is Haiku**, a smaller model than those it judges here, and it also judges its own answers. Each model answered once.
- **Free tiers.** Gemini Helium and 3.8 Flash allow 20 requests a day each, and 503 "high demand" errors are common; Google may use free-tier content to improve its products. NVIDIA's free endpoint stalls. At paid prices a Helium answer costs about $0.05, about eight times a whole Haiku question.
- **The app differs a little from this test.** It adds a "no LaTeX" rule to Gemini's prompt, and it gives narrow questions the baseline's chunks. Neither was scored.

**Conclusion.** Retrieval is solid: 0.90 recall at 12 chunks over all 69 questions. The answer model is the bottleneck: on identical chunks a stronger one lifts correctness from 0.59 to 0.80. The demo therefore uses Gemini Helium by default, with Claude Haiku as the fallback.

## Evaluation

These runs use Claude Haiku 5.5 for every role, the answer included. The app's default answer model, Gemini Helium, was tested only on the 20 questions above.

<!-- EVAL:START -->

<!-- Generated by make_report.py; edit that script, not this section. -->

Runs: baseline: `baseline-haiku-k12` (50/50); phase4: `phase4-haiku-k12` (50/50); phase5: `phase5-haiku-k12` (50/50).

Models: answer: `claude-haiku-5-5`; judge: `claude-haiku-5-5`; planner: `claude-haiku-5-5`; sufficiency: `claude-haiku-5-5`. Reasoning effort `medium`.

Baseline, Phase 4 and Phase 5 get the same budget of 12 chunks per question; only the wide path (Phase 6) reads more, up to 60. Recall is chapter level at k = 12 (a gold document counts as found when a chunk from its chapter/unit is retrieved). Correctness is judged 0 / 0.5 / 1 against the official answer; citation precision is the share of (claim, cited source) pairs the judge finds supported. Phase 4 is derived from Phase 5's pre-loop retrieval (same plan), so it has recall only.

### Baseline vs Phase 5 vs routed

The routed system sends each question where the router says: narrow to the baseline, compositional and chain to Phase 5, wide to Phase 6 (after the map fix). It is put together from the saved rows of those runs. **This rule was chosen after seeing the results**, and the map fix was made after seeing how all 8 wide questions failed, so the routed numbers are a fit to this eval set, not a clean test.

Over all 69 questions the routed system scores +0.004 against Phase 5 and +0.038 against the baseline. The narrow route changes no score, it only saves time and cost; the whole difference to Phase 5 comes from the wide questions.

| Questions | System | Correctness | Recall | All gold found | Citation precision | Seconds per q | USD per q (with judging) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Inter (50) | Baseline | 0.630 | 0.82 | 0.66 | 0.77 | 10 | 0.0033 |
| Inter (50) | Phase 5 | 0.700 | 0.88 | 0.76 | 0.80 | 26 | 0.0058 |
| Inter (50) | Routed | 0.700 | 0.88 | 0.76 | 0.80 | 24 | 0.0056 |
| Final (11) | Baseline | 0.909 | 1.00 | 1.00 | 0.58 | 14 | 0.0028 |
| Final (11) | Phase 5 | 0.773 | 1.00 | 1.00 | 0.67 | 28 | 0.0052 |
| Final (11) | Routed | 0.773 | 1.00 | 1.00 | 0.67 | 28 | 0.0052 |
| Wide (8) | Baseline | 0.586 | 0.90 | 0.62 | 0.85 | 27 | 0.0055 |
| Wide (8) | Phase 5 | 0.622 | 0.89 | 0.62 | 0.90 | 44 | 0.0081 |
| Wide (8) | Routed | 0.660 | 1.00 | 1.00 | 0.88 | 52 | 0.0185 |
| **All (69)** | Baseline | 0.669 | 0.86 | 0.71 | 0.77 | 12 | 0.0035 |
| **All (69)** | Phase 5 | 0.703 | 0.90 | 0.78 | 0.81 | 28 | 0.0060 |
| **All (69)** | Routed | 0.707 | 0.91 | 0.83 | 0.81 | 28 | 0.0070 |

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
| Phase 6 (wide map-reduce), before the map fix `phase6-haiku-k12-wide` (routes: w01 wide, w02 wide, w03 wide, w04 wide, w05 wide) | 51 | 1.00 | 1.00 | 22/22 | 0.52 | 0.87 | 38 |
| Phase 6, after the map fix (dev) `phase6-haiku-k12-wide-mapfix` (routes: w01 wide, w02 wide, w03 wide, w04 wide, w05 wide) | 50 | 1.00 | 1.00 | 22/22 | 0.62 | 0.89 | 47 |

Per question (gold slots found, slot-averaged correctness):

| Question | Baseline (hybrid, single shot) | Phase 5 (+ refs / sufficiency loop) | Phase 6 (wide map-reduce), before the map fix | Phase 6, after the map fix (dev) |
| --- | --- | --- | --- | --- |
| w01 | 4/6 slots, correct 0.50 | 4/6 slots, correct 0.33 | 6/6 slots, correct 0.42 | 6/6 slots, correct 0.67 |
| w02 | 3/3 slots, correct 0.67 | 3/3 slots, correct 0.67 | 3/3 slots, correct 0.33 | 3/3 slots, correct 0.50 |
| w03 | 3/4 slots, correct 0.50 | 4/4 slots, correct 1.00 | 4/4 slots, correct 0.75 | 4/4 slots, correct 0.50 |
| w04 | 4/5 slots, correct 0.60 | 4/5 slots, correct 0.60 | 5/5 slots, correct 0.70 | 5/5 slots, correct 0.70 |
| w05 | 4/4 slots, correct 0.75 | 4/4 slots, correct 0.88 | 4/4 slots, correct 0.38 | 4/4 slots, correct 0.75 |

### Wide questions, held out (3)

Written after the router prompt was fixed. Their keys were not reviewed by a person. **The clean test result is the row before the map fix.** The fix was made after seeing these questions fail, so the row after it is a development result.

| System | Chunks scored per q | Recall | All gold found | Slots covered | Correctness (slot avg) | Citation precision | Seconds per q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (hybrid, single shot) `baseline-haiku-k12-wide-heldout` | 12 | 1.00 | 1.00 | 9/9 | 0.56 | 0.82 | 32 |
| Phase 5 (+ refs / sufficiency loop) `phase5-haiku-k12-wide-heldout` | 12 | 0.89 | 0.67 | 8/9 | 0.50 | 0.81 | 47 |
| Phase 6 (wide map-reduce), before the map fix `phase6-haiku-k12-wide-heldout` (routes: h01 wide, h02 wide, h03 wide) | 47 | 1.00 | 1.00 | 9/9 | 0.50 | 0.85 | 52 |
| Phase 6, after the map fix (dev) `phase6-haiku-k12-wide-heldout-mapfix` (routes: h01 wide, h02 wide, h03 wide) | 47 | 1.00 | 1.00 | 9/9 | 0.72 | 0.87 | 60 |

Per question (gold slots found, slot-averaged correctness):

| Question | Baseline (hybrid, single shot) | Phase 5 (+ refs / sufficiency loop) | Phase 6 (wide map-reduce), before the map fix | Phase 6, after the map fix (dev) |
| --- | --- | --- | --- | --- |
| h01 | 3/3 slots, correct 0.50 | 3/3 slots, correct 0.50 | 3/3 slots, correct 0.33 | 3/3 slots, correct 0.67 |
| h02 | 3/3 slots, correct 0.50 | 2/3 slots, correct 0.33 | 3/3 slots, correct 0.50 | 3/3 slots, correct 0.67 |
| h03 | 3/3 slots, correct 0.67 | 3/3 slots, correct 0.67 | 3/3 slots, correct 0.67 | 3/3 slots, correct 0.83 |

**The map fix.** Before it, every map call saw one chapter and the whole multi-framework question, and marked the right chapter "NOT RELEVANT" for 12 of 31 slots. Those slots scored 0.17 on average, the other 19 scored 0.74. Now each call asks only what the chapter says about its own concept. After it, 1 of 31 slots are lost that way, and the average over all slots went from 0.52 to 0.66.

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

## Optional quality pass, added after the evaluation

**Off by default: the submitted app uses the evaluated prompts, search loop and warnings.** `QUALITY_PASS=1` turns the pass on. It came after the runs above and `eval.py` never uses it. Retrieval and models are unchanged.

**Result: no measurable gain in correctness on 10 development questions** (0.82 without the pass, 0.77 with everything on, 0.72 without the repair; the differences are within the noise, see below). Unsupported figures went from 1 to 0. That is why the pass is off. The repair (2) has its own switch, because of its extra time and GPU quota and because it can leave a table that contradicts the text.

1. **Check of figures and references** (`verify.py`). Code lists the rates, periods, dates, cited amounts and section, rule or standard numbers that are in the answer but not in the question. Amounts without a citation and the working of calculations are not checked. One Haiku call names the source that states each of them, and code confirms that the number is really there. An item that no source gives is taken out of its sentence, which then says so, or is marked "not confirmed by the sources". This replaces the string-match warnings.
2. **Repair of missing parts** (only with `COVERAGE_REPAIR=1` as well). When the answer says that the sources do not cover a part, one search is made for that part. Haiku must quote the rule it found, code confirms the quote, and only the sentences about that part are rewritten. A repair that would remove something else is not used. Gemini is not called again, because of its 20 calls a day.
3. **Sufficiency.** A sub-question counts as covered when the governing rule is in the excerpts. A worked example with other numbers is no longer "missing".
4. **Framework by level.** Inter questions are answered under AS, Final questions under Ind AS, unclear ones briefly under both.

**Before and after on 10 development questions, with the repair on** (`quality_dev.py`, Haiku as judge, judged once):

| Question | Type | Correctness | Citation precision | Unsupported figures and references |
| --- | --- | --- | --- | --- |
| q03 | simple | 1.00 → 0.50 | 18/24 → 20/27 | 0 of 0 → 0 of 0 |
| q29 | numerical | 1.00 → 0.50 | 3/4 → 3/4 | 0 of 1 → 0 of 1 |
| q35 | numerical | 1.00 → 1.00 | 1/3 → 2/3 | 0 of 1 → 0 of 1 |
| q24 | multi-hop | 1.00 → 1.00 | 1/2 → 0/0 | 0 of 0 → 0 of 0 |
| q14 | cross-doc | 0.50 → 1.00 | 8/8 → 6/12 | 0 of 1 → 0 of 1 |
| q46 | composed | 0.50 → 0.50 | 11/12 → 14/24 | 1 of 4 → 0 of 0 |
| q51 | composed | 0.50 → 0.50 | 11/15 → 11/17 | 0 of 2 → 0 of 4 |
| f02 | Final | 1.00 → 1.00 | 6/8 → 6/8 | 0 of 0 → 0 of 0 |
| f09 | Final, composed | 1.00 → 1.00 | 19/23 → 26/30 | 0 of 2 → 0 of 2 |
| w01 | wide | 0.75 → 0.67 | 59/64 → 57/64 | 0 of 18 → 0 of 19 |
| **All (10)** | | **0.82 → 0.77** | **0.84 → 0.77** | **1 of 29 → 0 of 28** |

**With `QUALITY_PASS=1` alone (no repair):** correctness 0.72, citation precision 0.79, unsupported 0 of 28. Only q14 and q51 differ from the table: q14 stays at 0.50 and q51 is 0.50 either way.

**There is no measurable gain.** The differences are within the noise of 10 questions judged once, which also means that a small loss cannot be ruled out:

- w01's two answers are the same text and got 0.75 and 0.67. q29 has the same figures and the same assumption in both answers and got 1.00 and 0.50. In q03 the new Gemini draft words one row differently. The check changed nothing in these three.
- Citation precision fell, mostly in q14 and q46. Both have new drafts and a partly different set of sources, so the cause is not separated.
- On the same draft, the check alone changed none of the 10 answers, and the repair changed 2: q14 went from 0.50 to 1.00 (the two missing GST exemptions were found) and q51 stayed at 0.50.
- The one unsupported figure before was a rate in q46 (10.8%). It is not in the new draft, so the check did not have to remove it. The same checker finds and counts these, so the count is not an independent measure.

How the numbers were made: "before" is the saved Gemini answer from the 20-question test above, "after" a new Gemini answer with the same plan. f02 (new answer lost in a crash) and w01 (wide mode, answered by Haiku) use the saved answer with the check applied. The checker was corrected while reading these same questions, so they are not a clean test. The check adds one Haiku call, about $0.002 and 1 to 6 seconds; a repair would bring that to about $0.01 and 10 to 40 seconds.

**Haiku cost per question in the app**, worked out from the saved log of real calls: about $0.003 for a usual one (router, planner, 2.1 sufficiency checks), $0.005 when Haiku also writes the answer because Gemini cannot, and $0.009 in wide mode. A narrow question costs almost nothing while Gemini answers. With `QUALITY_PASS=1` a usual question costs about $0.004 and a wide one $0.015.

## Known gaps

- **Conflicting sources in the corpus.** The study material is not equally up to date everywhere, and the system does not notice when two chapters disagree. Example: the penalty for the company under section 124(7) of the Companies Act (unpaid dividend). CA Inter Advanced Accounting Ch 11 Unit 1 still has the older text, a fine of ₹5 lakh to ₹25 lakh; Corporate and Other Laws Ch 8 has the current one, a penalty of ₹1 lakh plus ₹500 a day, at most ₹10 lakh. An answer can cite the outdated text, and the citation is then correct for its source. Planned fix: prefer the law's own chapter and show both texts when they differ.
- **Audit procedures are found less reliably.** For a sub-question on how to audit an item, such as the verification steps in Auditing and Ethics Ch 5, the search can miss the passage, and the answer then says that the sources do not cover it or leaves steps out.
- **Repairs are written by the small model** (only with `COVERAGE_REPAIR=1`). In one of the test runs a repair of q14 drew the wrong conclusion from a correct rule; since then it has to quote the rule and apply it first. A table row can keep its "not in sources" note although the text below it was completed.
- **Income-tax Act 2025 vs 1961.** The CA Inter Income-tax study material follows the Income-tax Act, 2025 (new section numbers, "tax year"). Every Suggested Answer and MTP (May 24 to May 26) follows the Income-tax Act, 1961. The 3 eval questions affected (q01, q09, q27) are tagged `act_mismatch`, and every metric is reported with and without them. The material has no old-to-new crosswalk: there are only 6 inline mentions, covering 5 sections, so none is built.
- **Two truncated source PDFs.** `FR Ch 13 Unit 2` and `FM Ch 9 Unit 3` are one-page PDFs whose other pages were removed from the file; OCR cannot recover them. Download them again from the ICAI BoS site.
- **Method errors by the small model.** This is why the app lets Gemini Helium answer; it still applies when Haiku steps in. Claude Haiku 5.5 mostly gets its sums right but picks the wrong step or figure in long problems: correctness on numerical questions is 0.62 with Phase 5 and 0.44 with the baseline. A calculator does not fix this (see "What we tried").
- **The judge is the same small model.** Haiku grades Haiku's answers, so the scores can be too kind or too harsh. Treat them as a comparison between systems, not as exam marks.
- **One run per system, small sets.** 50 CA Inter questions, 11 CA Final and 8 wide. Small differences are noise. The lead of the routed system over Phase 5 is far below what one more run could change.
- **CA Final.** The baseline scored higher than Phase 5 there (0.91 against 0.77 on 11 questions). Both found every gold chapter, so the extra retrieval had nothing to add. The router does not catch this: it sent all 11 to Phase 5.
- **Multi-hop recall.** Phase 5 does not beat the baseline here (0.64 against 0.68 on 7 questions), and no system finds all documents for most questions that need 3 or more.
- **Wide answers vary.** The router words its own search concepts, so two runs of one question can read different chapters. In a live test one answer said the material has nothing on the income-tax treatment of leases, although it does; the next run of the same question covered it.
- **Two-column tables.** Some tables are flattened when the PDF is read, and the model can mix up the columns. In a live test it attached the private-company quorum (two members) to public companies, next to the correct figures.
- **Latency.** In the app, Gemini Helium's answer alone took 42 seconds on average, up to 97; the search before it comes on top. On Haiku 5.5 a baseline question takes about 10 seconds, Phase 5 about 26 and a wide question about 52. On NVIDIA's free endpoint Phase 5 took about 6 minutes.

## Upgrade path

- **Pay for Gemini Helium.** The free 20 answers a day are the app's main limit. With a paid key set `GEMINI_DAILY_LIMIT=0`; nothing else changes.
- **Try another answer model.** Set `APP_ANSWER_MODEL` for the app. For an evaluation run set `LLM_MODEL` (or `HARD_LLM_MODEL`, which leaves narrow questions on `LLM_MODEL`), and for Gemini or NVIDIA also `ALLOW_GEMINI_ANSWER=1` or `ALLOW_NVIDIA_ANSWER=1`: `llm.py` refuses both by default, and allows them for the answer step only. `eval.py` records the models in the run's config.
- **Run all 69 questions on Helium.** The 20-question result is promising but small. The free tier needs four days for it.
- **A bigger Claude model** needs a change in `llm.py`: it refuses every Claude model except Haiku 5.5 on purpose, and its spend cap uses Haiku's prices.
