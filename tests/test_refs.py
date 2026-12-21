"""Offline tests for refs.py reference extraction."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from refs import extract

CORP = {"doc_id": "inter-corporate-other-laws-chapter-4", "subject": "Corporate & Other Laws"}
GST = {"doc_id": "inter-section-b-taxation-chapter-5", "subject": "Section B Taxation"}
TAX = {"doc_id": "inter-section-a-taxation-chapter-3", "subject": "Section A Taxation"}
GCA = {"doc_id": "inter-corporate-other-laws-part-2-other-laws-chapter-1", "subject": "Corporate & Other Laws"}


def nodes(text, meta):
    return [r["node"] for r in extract(text, meta)]


def test_standards():
    got = nodes("As per AS 16 and Ind AS 116, and SA 560; also SQC 1 and SRE 2400.", CORP)
    assert got == ["AS 16", "Ind AS 116", "SA 560", "SQC 1", "SRE 2400"]


def test_ind_as_is_not_also_as():
    assert nodes("Ind AS 16 applies", CORP) == ["Ind AS 16"]


def test_section_act_from_text_beats_default():
    assert nodes("section 26 of the General Clauses Act, 1897", CORP) == ["General Clauses Act s.26"]
    assert nodes("section 36(1)(iii) of Income-tax Act 1961", TAX) == ["IT-1961 s.36"]


def test_section_default_by_subject_and_chapter():
    assert nodes("as per section 68(2)(b)", CORP) == ["Companies Act s.68"]
    assert nodes("under section 15(2)(c)", GST) == ["CGST s.15"]
    assert nodes("under section 80C", TAX) == ["IT-2025 s.80C"]
    assert nodes("section 13 deals with gender", GCA) == ["General Clauses Act s.13"]


def test_definitions_section_keeps_clause():
    assert nodes("Section 2(42) defines foreign company; section 2(85) small company", CORP) == [
        "Companies Act s.2(42)", "Companies Act s.2(85)"]


def test_sub_section_is_not_a_section_ref():
    assert nodes("as per sub-section (1) of section 147", CORP) == ["Companies Act s.147"]


def test_ranges_and_lists():
    assert nodes("Sections 380 to 383 and 392", CORP) == [
        "Companies Act s.380", "Companies Act s.381", "Companies Act s.382", "Companies Act s.383",
        "Companies Act s.392"]


def test_bracketed_section_ignores_act_named_before():
    assert nodes("not leviable to tax under the IGST Act [Section 2(78)]", GST) == ["CGST s.2(78)"]


def test_rules():
    assert nodes("rule 88C of the CGST Rules, 2017", GST) == ["CGST Rules r.88C"]
    assert nodes("Rule 8(3) of the Companies (Corporate Social Responsibility Policy) Rules", CORP) == [
        "Companies (Corporate Social Responsibility Policy) Rules r.8"]
    assert nodes("Rule 86B restricts credit use", GST) == ["CGST Rules r.86B"]
