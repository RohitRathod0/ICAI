"""Offline unit tests for ingest.py path parsing and chunk.py structure rules."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

import chunk
from ingest import parse_path


@pytest.mark.parametrize("path, expect", [
    ("CA Final/Financial Reporting/Chapter 13/Chapter 13 Unit 2.pdf",
     dict(level="CA Final", subject="Financial Reporting", chapter="13", unit="2",
          doc_type="study_material", framework="Ind AS", part=None)),
    ("CA Inter/Financial Management and Strategic Management/FM/Chapter 9/Chapter 9 unit 3.pdf",
     dict(subject="Financial Management and Strategic Management", part="FM", chapter="9", unit="3")),
    ("CA Inter/Corporate & Other Laws/Part 2 Other Laws/Chapter 1.pdf",
     dict(part="Part 2 Other Laws", chapter="1", unit=None)),
    ("CA Inter/Advanced Accounting/Chapter 11/Chapter 11 Annexure.pdf",
     dict(chapter="11", unit="Annexure", framework="AS")),
    ("CA Final/Financial Reporting/Annexure.pdf", dict(chapter="Annexure", unit=None)),
    ("CA Inter/Suggested Answers/May 25/Paper 3B - GST.pdf",
     dict(doc_type="suggested_answer", subject="GST", exam_session="May 25", chapter=None)),
    ("CA Inter/Model Test Paper/Group 1 Paper.pdf", dict(doc_type="mtp", exam_session="MTP", chapter=None)),
])
def test_parse_path(path, expect):
    meta = parse_path(path)
    for k, v in expect.items():
        assert meta[k] == v, (k, meta[k])


def test_doc_ids_unique_for_part_folders():
    a = parse_path("CA Inter/Corporate & Other Laws/Chapter 1.pdf")["doc_id"]
    b = parse_path("CA Inter/Corporate & Other Laws/Part 2 Other Laws/Chapter 1.pdf")["doc_id"]
    assert a != b


def test_canonical_paper():
    assert chunk.canonical_paper("FINANCIAL MANAGEMENT AND") == (
        "Financial Management and Strategic Management", None)
    assert chunk.canonical_paper("Strategic Management")[1] == "SM"
    assert chunk.canonical_paper("GOODS AND SERVICES TAX")[0] == "Section B Taxation"


def test_cleaning_drops_running_headers_and_maps_rupee():
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    pages = [f"2.{i}\nFRAMEWORK\n" + "\n".join(f"{w} {words[(i + j) % 8]} costs ` 500" for j, w in enumerate(words))
             + "\n© The Institute of Chartered Accountants of India" for i in range(1, 9)]
    cleaned = chunk.clean_pages(pages)
    flat = [l.strip() for p in cleaned for l in p if l.strip()]
    assert "FRAMEWORK" not in flat
    assert not any("Institute of Chartered" in l for l in flat)
    assert "alpha beta costs ₹ 500" in flat


TABLE = [
    "   Liabilities                          ₹     Assets                     ₹",
    "   Capital                         60,000     Stock                 30,000",
    "   10% Loan                        35,000     Bank                   5,000",
    "                                 1,30,000                         1,30,000",
]


def test_table_detection_and_rendering():
    lines = ["Some intro text."] + TABLE + ["", "After the table."]
    tables = chunk.find_tables(lines)
    assert len(tables) == 1
    s, e = tables[0]
    assert "Capital | 60,000 | Stock | 30,000" in chunk.render_table(lines[s:e])


def test_justified_prose_is_not_a_table():
    prose = ["Different        transactions            and       other       events        generate",
             "income          and      expenses            with      different"]
    assert chunk.find_tables(prose) == []


def _doc(lines, doc_type="study_material"):
    pages = [{"doc_id": "d", "path": "p", "level": "CA Inter", "subject": "S", "part": None,
              "chapter": "1", "unit": None, "doc_type": doc_type, "exam_session": None,
              "framework": None, "page": 1, "text": "\n".join(lines)}]
    return chunk.chunk_document(pages)


def test_illustration_and_solution_stay_together():
    filler = ["This is a sentence of explanatory study material text."] * 120
    lines = (["1.1 INTRODUCTION"] + filler + ["", "Illustration 1", "Compute the profit."]
             + TABLE + ["", "Solution", "Profit is ₹ 25,000 as shown below."] + TABLE
             + ["", "1.2 NEXT TOPIC"] + filler)
    chunks = _doc(lines)
    holders = [c for c in chunks if "Illustration 1" in c["text"]]
    assert len(holders) == 1
    assert "Solution" in holders[0]["text"] and "Profit is ₹ 25,000" in holders[0]["text"]
    assert "Illustration 1" in holders[0]["labels"]
    assert all(c["n_tokens"] <= 1500 for c in chunks)


def test_heading_path_and_para_no():
    chunks = _doc(["2.1 OBJECTIVES OF REPORTING", "Text about objectives."] * 1)
    assert chunks[0]["heading_path"] == ["2.1 OBJECTIVES OF REPORTING"]
    assert chunks[0]["para_no"] == "2.1"


def test_compulsory_line_is_not_a_question():
    chunks = _doc(["Question No. 1 is compulsory.", "Answer any four questions.",
                   "Question 1", "(a) What is AS 16?", "Answer", "(a) Borrowing costs."],
                  doc_type="suggested_answer")
    labels = [l for c in chunks for l in c["labels"]]
    assert labels == ["Question 1"]


def test_table_continues_across_page_break():
    lines = (TABLE + ["", "", "", ""] +
             ["   Trade payables                  10,000     Receivables          20,000"])
    assert chunk.find_tables(lines) == [(0, len(lines))]


def test_narrow_column_numeric_rows_form_a_table():
    lines = ["Spot rate", "2 months swap points 70 90", "3 months swap points 160 186"]
    assert chunk.find_tables(lines) == [(1, 3)]


def test_orphan_section_number_joins_caps_heading():
    pad = [f"Line {w} of body text." for w in "abcd"]   # keep "1.2" off the page edges
    chunks = _doc(["1.1 INTRODUCTION"] + pad + ["1.2", "OBJECTIVES OF AS 21",
                   "Text about the objectives."] + pad)
    assert "1.2 OBJECTIVES OF AS 21" in chunks[0]["text"]


def test_numbered_section_drops_major_label_from_path():
    lines = ["UNIT 4: ACCOUNTING STANDARD 16", "LEARNING OUTCOMES", "Understand.",
             "4.7 GENERAL BORROWINGS", "Text."]
    segs = chunk.Segmenter("d").feed([(l, 1) for l in lines])
    assert segs[-1].heading_path == ["UNIT 4: ACCOUNTING STANDARD 16", "4.7 GENERAL BORROWINGS"]


def test_split_subparts_skips_either_or_alternative():
    from eval_set import _split_subparts
    lines = ["(a) Place of supply of travel insurance?", "Or",
             "(a) Is GST payable on advances?", "(b) Explain composition levy."]
    parts = _split_subparts(lines)
    assert parts["a"] == "Place of supply of travel insurance?"
    assert parts["b"] == "Explain composition levy."
