"""Shared paths and constants for the ICAI multi-doc RAG pipeline.

Every value can be overridden with an environment variable so the code never
needs editing to point at a different corpus location.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
try:                                        # before the first setting is read; .env.example lists them all
    from dotenv import load_dotenv
    load_dotenv(PROJECT_DIR / ".env")
except ImportError:
    pass
DATA_DIR = Path(os.environ.get("ICAI_DATA_DIR", PROJECT_DIR / "data"))
ON_SPACE = bool(os.environ.get("SPACE_ID"))     # set by Hugging Face inside a Space
# The spend and Gemini counters. The laptop and the Hugging Face Space use the same keys, so each copy writes
# its own files and adds the other copy's: together they stay under one cap. On the Space both folders are in
# the mounted bucket; the laptop exchanges them with the bucket (counters.py). No other folder: one copy only.
COUNTERS_DIR = Path(os.environ.get("ICAI_COUNTERS_DIR", DATA_DIR))
COUNTERS_BUCKET = os.environ.get("COUNTERS_BUCKET", "")
_SPACE_COUNTERS = DATA_DIR / "space_counters"
OTHER_COUNTERS_DIR = (Path(os.environ["ICAI_OTHER_COUNTERS_DIR"]) if os.environ.get("ICAI_OTHER_COUNTERS_DIR")
                      else _SPACE_COUNTERS if COUNTERS_BUCKET or _SPACE_COUNTERS.exists() else None)

# Corpus roots: folders that contain a "CA Final" or "CA Inter" folder (or are one).
# Separate several roots with os.pathsep (";" on Windows).
_DEFAULT_ROOTS = [
    Path.home() / "Downloads" / "CA Final-20261218T122933Z-1-001",
    Path.home() / "Downloads" / "CA Inter-20261218T122937Z-1-001",
]
CORPUS_ROOTS = [
    Path(p) for p in os.environ.get("ICAI_CORPUS_ROOTS", "").split(os.pathsep) if p
] or _DEFAULT_ROOTS

PAGES_PATH = DATA_DIR / "pages.jsonl"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"

# --- Ingestion -------------------------------------------------------------
OCR_MIN_CHARS = 50          # pages with fewer extracted characters are OCR'd
OCR_DPI = 300
TESSERACT_CMD = os.environ.get(
    "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

LEVELS = ("CA Final", "CA Inter")

# Framework tag used by the retrieval filter (PRD: never mix AS and Ind AS).
SUBJECT_FRAMEWORK = {
    ("CA Final", "Financial Reporting"): "Ind AS",
    ("CA Inter", "Advanced Accounting"): "AS",
}

# --- Indexing / retrieval ----------------------------------------------------
INDEX_DIR = DATA_DIR / "index"
CHROMA_DIR = INDEX_DIR / "chroma"
MODELS_DIR = DATA_DIR / "models"
EMBED_MODEL_HUB = "BAAI/bge-m3"
RERANK_MODEL_HUB = "BAAI/bge-reranker-v2-m3"
EMBED_MODEL_LOCAL = MODELS_DIR / "bge-m3-fp16"              # written by `python models.py export`
RERANK_MODEL_LOCAL = MODELS_DIR / "bge-reranker-v2-m3-fp16"
EMBED_MODEL = os.environ.get("EMBED_MODEL") or (
    str(EMBED_MODEL_LOCAL) if EMBED_MODEL_LOCAL.exists() else EMBED_MODEL_HUB)
EMBED_MAX_SEQ = 2048            # bge-m3 allows 8192; chunks stay under ~1,600 tokens
RERANK_MODEL = os.environ.get("RERANK_MODEL") or (
    str(RERANK_MODEL_LOCAL) if RERANK_MODEL_LOCAL.exists() else RERANK_MODEL_HUB)
RERANK_MAX_LENGTH = 1024        # chunks reach ~1,500 tokens; 512 would cut off their lower half
# Study material and the Q&A docs (suggested answers, MTPs) live in separate collections
# so the Q&A docs, which are the eval set, can be left out at eval time.
COLLECTIONS = {
    "study": ("study_material",),
    "qa": ("suggested_answer", "mtp"),
}
SPARSE_TOP_N = 50
DENSE_TOP_N = 50
RRF_K = 60
RERANK_TOP_N = 40               # fused candidates sent to the cross-encoder
MAX_PER_DOC = 3                 # diversity: at most 3 chunks per doc_id in the final top-k
FINAL_K = 12                    # chunks per answer, the same for every single-shot system
# Answer prompt budget (system + sources + question, cl100k tokens). Groq's free tier
# rejects a request whose prompt plus expected output passes 8,000 tokens/minute, so the
# lowest-ranked sources are dropped until the prompt fits. Same budget for every system.
PROMPT_TOKEN_BUDGET = 6000
# Haiku, Gemini and NVIDIA answers have no such squeeze: the budget covers the sources only (cl100k
# tokens); the system prompt and the question come on top. The 6,000 total stays for the others.
HAIKU_SOURCE_TOKEN_BUDGET = 12_000
# Groq counts prompt + max_tokens against tokens-per-minute: max_tokens is shrunk so the
# request fits (llm.fit_max_tokens). 0 disables. MARGIN covers chat-template overhead
# and tokenizer differences (Groq's count ran ~170 above cl100k on q13).
LLM_TPM_LIMIT = int(os.environ.get("LLM_TPM_LIMIT", "8000"))
# Per-model overrides read from Groq's x-ratelimit-limit-tokens header (2026-12-22) and the
# models API context_window; a model not listed uses LLM_TPM_LIMIT. "limit" is the smaller of
# tokens-per-minute and context window: both cap prompt + max_tokens.
GROQ_TOKEN_LIMITS = {"allam-2-7b": 4096,                       # TPM 6000, context 4096
                     "openai/gpt-oss-safeguard-20b": 2000}     # TPM 2000
TPM_MARGIN = 400
MIN_OUTPUT_TOKENS = 1500
RETRY_OUTPUT_TOKENS = 5000      # a truncated answer is retried with sources trimmed to leave this
                                # (q23 ran out of output in reasoning even at 4,096)

# --- LLM (Groq, OpenAI-compatible) -------------------------------------------
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY", "")
GEMINI_BASE_URL = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# Gemini and NVIDIA models are refused by llm.chat unless their flag is set, and then only for the answer
# role. app.py (for APP_ANSWER_MODEL) and answer_model_test.py set it for their own process; evaluation
# runs leave it off.
ALLOW_GEMINI_ANSWER = os.environ.get("ALLOW_GEMINI_ANSWER", "0") == "1"
ALLOW_NVIDIA_ANSWER = os.environ.get("ALLOW_NVIDIA_ANSWER", "0") == "1"
# Gemini's thinking cannot be turned off and counts as output, so an answer gets at least this much room.
GEMINI_MIN_MAX_TOKENS = 16_000
# Free tier: requests per day and model, reset at midnight Pacific time. llm.py counts this project's own
# calls in GEMINI_USAGE; the app shows the count.
GEMINI_DAILY_LIMIT = int(os.environ.get("GEMINI_DAILY_LIMIT", "20"))
GEMINI_USAGE = COUNTERS_DIR / "gemini_usage.json"
NVIDIA_BASE_URL = os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
NVIDIA_TIMEOUT_S = 600
# Routed to NVIDIA: every "nvidia/*" model plus these (names that would otherwise go to Groq).
NVIDIA_OTHER_MODELS = {"qwen/qwen4-35b-a3b", "z-ai/glm-5.3-flash", "moonshotai/kimi-k3.1-pro",
                       "minimaxai/minimax-m3.1-flash"}
NVIDIA_MIN_INTERVAL = float(os.environ.get("NVIDIA_MIN_INTERVAL", "1.5"))     # s between calls
# NVIDIA's reasoning models think before answering (lightning used 520 reasoning tokens on a
# one-line prompt at effort "low" and ran past 6000 on a citation check): max_tokens is raised to at least this, or the reply is empty.
NVIDIA_MIN_MAX_TOKENS = 16000
MISTRAL_BASE_URL = os.environ.get("MISTRAL_BASE_URL", "https://api.mistral.ai/v1")
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "")
MISTRAL_MIN_INTERVAL = float(os.environ.get("MISTRAL_MIN_INTERVAL", "1.0"))   # s between calls (per-second limit)
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
# OpenRouter: a model named "or:<model>" goes through OpenRouter, pinned to ONE upstream host
# (provider.order=[host], allow_fallbacks=False), so every call of a run hits the same host.
OPENROUTER_HOSTS = {"openai/gpt-oss-120b": os.environ.get("OR_HOST_120B", "groq"),
                    "openai/gpt-oss-20b": os.environ.get("OR_HOST_20B", "groq")}
# Anthropic: only claude-haiku-5-5 is allowed (any other claude-* model is refused, no fallback).
# Thinking disabled; max_tokens per role; a hard spend cap over a ledger kept across processes;
# no prompt above HAIKU_MAX_PROMPT_TOKENS (Haiku's price is 5x above 100K).
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
HAIKU_MODEL = "claude-haiku-5-5"
HAIKU_PRICE_IN = 0.10 / 1e6          # USD per input token, prompts up to 100K
HAIKU_PRICE_OUT = 0.50 / 1e6
HAIKU_LONG_PRICE_FACTOR = 5          # both rates above 100K input tokens
HAIKU_MAX_PROMPT_TOKENS = 100_000
HAIKU_PROMPT_EST_FACTOR = 1.3        # cl100k count x this = Haiku token estimate before a call
HAIKU_SPEND_CAP_USD = float(os.environ.get("HAIKU_SPEND_CAP_USD", "2.0"))
HAIKU_LEDGER = COUNTERS_DIR / "haiku_spend.json"
# claude-sonnet-5-5 is reachable only through llm.sonnet_batch (Message Batches, half price), and only
# with this flag, which answer_model_test.py sets for its own process. llm.chat always refuses it.
ALLOW_SONNET_BATCH = os.environ.get("ALLOW_SONNET_BATCH", "0") == "1"
SONNET_MODEL = "claude-sonnet-5-5"
SONNET_BATCH_PRICE_IN = 1.00 / 1e6   # USD per token: $2 / $10 per 1M at 50% off
SONNET_BATCH_PRICE_OUT = 5.00 / 1e6
SONNET_BATCH_MAX_TOKENS = 2500
HAIKU_CALL_LOG = COUNTERS_DIR / "haiku_calls.jsonl"
HAIKU_ROLE_MAX_TOKENS = {"answer": 2500, "reduce": 4000, "plan": 2500, "sufficiency": 1200,
                         "judge": 1000, "router": 300, "map": 600, "verify": 3500, "repair": 2500}
HAIKU_RETRY_ROLES = ("answer", "reduce", "map")   # a cut reply is retried once at HAIKU_RETRY_MAX_TOKENS
HAIKU_RETRY_MAX_TOKENS = 4000
# HAIKU_ANSWER_THINKING=1: adaptive thinking for the answer role only (every other role keeps it
# off). Haiku 5.5 has no thinking budget (budget_tokens is a 400), so max_tokens caps thinking +
# answer together; thinking runs at HAIKU_THINKING_EFFORT; a cut reply is retried once.
HAIKU_ANSWER_THINKING = os.environ.get("HAIKU_ANSWER_THINKING", "0") == "1"
HAIKU_THINKING_EFFORT = "low"
HAIKU_THINKING_ANSWER_MAX_TOKENS = 8000
HAIKU_THINKING_RETRY_MAX_TOKENS = 12000
# An answer still cut after its retry is kept as truncated (trace flag answer_truncated), judged
# as-is, and the run goes on. Same for the wide path's extracts (map) and final answer (reduce).
HAIKU_KEEP_TRUNCATED_ROLES = ("answer", "reduce", "map")
# JSON roles: a cut-off or malformed reply is retried once at 2x the cap; a second failure makes
# the caller fall back (planner: bare question; sufficiency: covered; router: non-wide; judge:
# score missing, excluded from the means and counted). Only API errors, refusals and the spend
# cap stop a run.
HAIKU_JSON_ROLES = ("plan", "sufficiency", "router", "judge", "verify", "repair")
# ANSWER_PROMPT=v2 adds two rules to the answer prompt (compute in full; cite only source facts).
# v3 = rules/rates/thresholds from the sources only, arithmetic always completed (answer.SYSTEM_V3).
# v4 = v3 + calculator (calc.py) + method templates (templates.py) + checklist (answer.SYSTEM_V4).
# v3 is the default and the one the README's evaluation used; recorded in run_config.
ANSWER_PROMPT = os.environ.get("ANSWER_PROMPT", "v3")
# Model per role. The provider follows from the model name (llm.provider_of). The defaults are the ones the
# README's evaluation used. eval.py records provider + model for every role per run.
LLM_MODEL = os.environ.get("LLM_MODEL", HAIKU_MODEL)                 # answer in eval runs; the app: APP_ANSWER_MODEL
# answer model of the agent and wide paths (everything but the baseline / narrow route), for a bigger model there
HARD_LLM_MODEL = os.environ.get("HARD_LLM_MODEL") or LLM_MODEL
PLANNER_MODEL = os.environ.get("PLANNER_MODEL", HAIKU_MODEL)         # Phase 4/5 planner and the router
SUFFICIENCY_MODEL = os.environ.get("SUFFICIENCY_MODEL", HAIKU_MODEL)  # Phase 5 check
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", HAIKU_MODEL)             # fixed for all runs
# One reasoning effort for every phase (baseline answer, planner, sufficiency check, final
# answer), so phase-to-phase gains are not partly an effort change. eval.py records it and
# refuses to resume a run under a different value.
REASONING_EFFORT = os.environ.get("REASONING_EFFORT", "medium")
JUDGE_REASONING_EFFORT = "low"

# --- App (app.py) ----------------------------------------------------------
APP_SYSTEM = os.environ.get("SYSTEM", "phase5")       # baseline | phase4 | phase5
# Writes the final answer on every route (wide mode excepted). A Gemini or NVIDIA model gets one try of at
# most APP_ANSWER_TIMEOUT_S; on any error Haiku answers instead. claude-haiku-5-5 here: Haiku only.
APP_ANSWER_MODEL = os.environ.get("APP_ANSWER_MODEL", "gemini-helium")
# Exception: a Gemini 503 is tried once more after GEMINI_RETRY_WAIT_S, while fewer than GEMINI_RETRY_BELOW calls are used today.
GEMINI_RETRY_WAIT_S = 10
GEMINI_RETRY_BELOW = 14
# Code that opens the app for others (the public link). Empty: no gate, for use on this machine only.
APP_ACCESS_CODE = os.environ.get("APP_ACCESS_CODE", "").strip()
ACCESS_MAX_WRONG, ACCESS_WINDOW_S = 10, 600           # wrong codes per address before it has to wait
APP_ANSWER_TIMEOUT_S = float(os.environ.get("APP_ANSWER_TIMEOUT_S", "120"))
# On the Space, the pass that lets a request use the GPU ends 60 s after the request came in. One that
# waited longer than this for its turn is told to come again ("renew"), so its searches fit in the pass.
SPACE_MAX_WAIT_S = 10
GPU_PASS_WAIT_S = 8                                   # the page's reply when a late search needs a new pass
APP_SNIPPET_CHARS = 600                               # source text shown when a citation chip opens
ROUTER_REASONING_EFFORT = "low"     # route(): one small JSON {route, concepts}
ROUTER_MAX_TOKENS = 4000            # below the NVIDIA floor on purpose; a cut reply retries once with it
# app: route each question: narrow -> baseline, everything else -> SYSTEM (wide.py only with the page's
# wide-mode checkbox). ROUTER=0: always SYSTEM.
APP_ROUTER = os.environ.get("ROUTER", "1") == "1"
# app, QUALITY_PASS=1 only: check every answer's figures and references (verify.py), and use the newer sufficiency and framework rules. Off by default:
# the app then is the system as evaluated, which is what eval.py runs.
APP_QUALITY_PASS = os.environ.get("QUALITY_PASS", "0") == "1"
# app, with QUALITY_PASS=1: also search again for the parts the answer calls "not covered" and rewrite those sentences. Off:
# on the Space it takes a second GPU run, and a table can keep saying "not in sources" above the completed text.
APP_COVERAGE_REPAIR = os.environ.get("COVERAGE_REPAIR", "0") == "1"
VERIFY_MODEL = HAIKU_MODEL

# --- Wide questions (wide.py) ----------------------------------------------
WIDE_MAX_DOCS = 20              # documents kept after breadth retrieval
WIDE_CHUNKS_PER_DOC = 3         # best chunks per document sent to its map call
WIDE_MAP_CONCURRENCY = 3        # map calls in flight at once
WIDE_MAX_CONCEPTS = 8           # concepts the router may give a wide question
WIDE_MAP_MODEL = os.environ.get("WIDE_MAP_MODEL") or LLM_MODEL

# --- Chunking --------------------------------------------------------------
TOKENIZER = "cl100k_base"
CHUNK_MIN_TOKENS = 300
CHUNK_MAX_TOKENS = 800
# An atomic block (table, illustration + solution, question + answer) may exceed
# CHUNK_MAX_TOKENS rather than be split. Above this cap it is split, but only at
# safe points (sub-part / solution / working-note boundaries), never inside a table.
CHUNK_HARD_MAX_TOKENS = 1500
