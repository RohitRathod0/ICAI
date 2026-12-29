"""Offline tests for Phase 2 helpers (no models, no network)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from answer import citation_tag, resolve_citations
from index import bm25_tokens, clean_text
from retrieve import _chroma_where, _matches

STUDY = {"chunk_id": "final-fr-ch2#0003", "doc_id": "final-fr-ch2", "level": "CA Final",
         "subject": "Financial Reporting", "part": None, "chapter": "13", "unit": "2",
         "doc_type": "study_material", "exam_session": None, "framework": "Ind AS",
         "para_no": "5.5", "labels": [], "page_start": 31,
         "heading_path": ["5 ELEMENTS", "5.5 DEFINITION OF EQUITY"],
         "text": "Gross | Margin | (₹) | 65,34,000\nEquity is the residual interest."}
QA = {**STUDY, "chunk_id": "inter-sa#0010", "level": "CA Inter", "subject": "Section A Taxation",
      "chapter": None, "unit": None, "doc_type": "suggested_answer", "exam_session": "May 24",
      "para_no": "Question 3", "labels": ["Question 3"], "framework": None}


def test_clean_text_drops_pipes_and_keeps_breadcrumb():
    t = clean_text(STUDY)
    assert "|" not in t
    assert "gross margin" in " ".join(bm25_tokens(t))
    assert t.startswith("5 ELEMENTS > 5.5 DEFINITION OF EQUITY")


def test_citation_tags():
    assert citation_tag(STUDY) == "[Final / Financial Reporting / Ch 13-U2 / para 5.5]"
    assert citation_tag(QA) == "[Inter / Section A Taxation / Suggested Answers May 24 / Question 3]"


def test_resolve_citations_maps_numbers_to_chunks():
    text, cites = resolve_citations("Equity is residual [1]. Tax rate is 30% [2][9].", [STUDY, QA])
    assert "[Final / Financial Reporting / Ch 13-U2 / para 5.5]" in text
    assert "[9]" in text                       # out of range: left as is
    assert [c["chunk_id"] for c in cites] == ["final-fr-ch2#0003", "inter-sa#0010"]


def test_filters():
    assert _matches(STUDY, {"level": "CA Final", "framework": "Ind AS", "subject": None})
    assert not _matches(STUDY, {"framework": "AS"})
    assert _matches(STUDY, {"subject": ["Financial Reporting", "Advanced Accounting"]})
    assert _chroma_where({"level": "CA Final", "subject": None}) == {"level": "CA Final"}
    assert _chroma_where({"level": "CA Final", "subject": ["A", "B"]}) == {
        "$and": [{"level": "CA Final"}, {"subject": {"$in": ["A", "B"]}}]}
    assert _chroma_where({}) is None


def test_normalize_citation_marks():
    from answer import normalize_citation_marks
    assert normalize_citation_marks("Variable【3】 | Fixed【2†L4-L9】 and [1, 4].") == \
        "Variable[3] | Fixed[2] and [1][4]."


def test_normalize_source_word_marks():
    from answer import normalize_citation_marks as norm
    assert norm("a [Source 12]. b [source 3]") == "a [12]. b [3]"
    assert norm("[Sources 1, 2] [Source 1, Source 2] [Source 1 and Source 4]") == "[1][2] [1][2] [1][4]"
    assert norm("[Source 5 & question]") == "[5]"
    assert norm("[Source 5, para 10]") == "[5]"                     # a paragraph is not a source
    assert norm("[Source 1 shows the account credited.]") == "[1] (shows the account credited.)"
    for same in ("[Source: question data]", "[not in sources]", "[7 approach]", "[3]"):
        assert norm(same) == same


def test_prompt_budget_drops_lowest_ranked_sources():
    from answer import build_user_prompt
    chunks = [{"chunk_id": f"c{i}", "doc_type": "study_material", "level": "CA Inter",
               "subject": "Auditing & Ethics", "chapter": 1, "unit": None, "part": None,
               "para_no": None, "page_start": 1, "heading_path": ["H"], "text": "word " * 400} for i in range(8)]
    user, kept = build_user_prompt("What is audit?", chunks, budget=1500)
    assert 1 <= len(kept) < 8 and [c["chunk_id"] for c in kept] == [f"c{i}" for i in range(len(kept))]
    _, all_kept = build_user_prompt("What is audit?", chunks, budget=100_000)
    assert len(all_kept) == 8


def test_generate_retries_truncated_answer_with_fewer_sources(monkeypatch):
    import answer, llm
    chunks = [{"chunk_id": f"c{i}", "doc_type": "study_material", "level": "CA Inter",
               "subject": "Auditing & Ethics", "chapter": 1, "unit": None, "part": None,
               "para_no": None, "page_start": 1, "heading_path": ["H"], "text": "word " * 700}
              for i in range(8)]
    calls = []

    def fake_chat(messages, model=None, **kw):
        calls.append(messages[1]["content"])
        cut = len(calls) == 1
        return {"text": "" if cut else "Answer [1].", "prompt_tokens": 100, "completion_tokens": 50,
                "seconds": 1.0, "model": "m", "finish_reason": "length" if cut else "stop"}

    monkeypatch.setattr(llm, "chat", fake_chat)
    out = answer.generate("Q?", chunks)
    assert len(calls) == 2 and out["retried_truncated"]
    assert len(calls[1]) < len(calls[0]) and out["raw_answer"] == "Answer [1]."
    assert out["llm"]["prompt_tokens"] == 200 and len(out["sources_sent"]) < 8
