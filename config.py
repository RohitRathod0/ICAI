"""Shared paths and constants for the ICAI multi-doc RAG pipeline.

Every value can be overridden with an environment variable so the code never
needs editing to point at a different corpus location.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("ICAI_DATA_DIR", PROJECT_DIR / "data"))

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

# --- Chunking --------------------------------------------------------------
TOKENIZER = "cl100k_base"
CHUNK_MIN_TOKENS = 300
CHUNK_MAX_TOKENS = 800
# An atomic block (table, illustration + solution, question + answer) may exceed
# CHUNK_MAX_TOKENS rather than be split. Above this cap it is split, but only at
# safe points (sub-part / solution / working-note boundaries), never inside a table.
CHUNK_HARD_MAX_TOKENS = 1500
