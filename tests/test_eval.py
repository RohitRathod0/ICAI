"""Offline tests for eval.py metric helpers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import citation_pairs, retrieval_recall, summarize

CAT = {
    "inter-aa-ch2": {"level": "CA Inter", "subject": "Advanced Accounting", "part": None, "chapter": "2", "unit": None},
    "inter-aa-ch10-u1": {"level": "CA Inter", "subject": "Advanced Accounting", "part": None, "chapter": "10", "unit": "1"},
    "inter-law-ch1": {"level": "CA Inter", "subject": "Corporate & Other Laws", "part": None, "chapter": "1", "unit": None},
}
CHUNKS = {
    "inter-aa-ch10-u2#0001": {**CAT["inter-aa-ch10-u1"], "unit": "2"},   # same chapter, other unit
    "inter-aa-ch2#0003": CAT["inter-aa-ch2"],
}


def test_recall_is_chapter_level():
    r, all_hit = retrieval_recall(["inter-aa-ch10-u1", "inter-law-ch1"], ["inter-aa-ch10-u2#0001"], CAT, CHUNKS)
    assert r == 0.5 and not all_hit
    r, all_hit = retrieval_recall(["inter-aa-ch2"], ["inter-aa-ch2#0003"], CAT, CHUNKS)
    assert r == 1.0 and all_hit


def test_citation_pairs():
    claims = citation_pairs("Borrowing costs are capitalised [1][3]. Hello.\nThe rate is 12% per annum [2].")
    assert claims == [("Borrowing costs are capitalised .", [1, 3]), ("The rate is 12% per annum .", [2])]


def test_summarize_per_type():
    rows = [
        {"type": "numerical", "recall": 1.0, "all_gold_hit": True, "correctness": 1.0,
         "citation_pairs": 4, "citation_supported": 3, "tokens": 100, "seconds": 2.0},
        {"type": "cross-doc", "recall": 0.5, "all_gold_hit": False, "correctness": 0.5,
         "citation_pairs": 0, "citation_supported": 0, "tokens": 300, "seconds": 4.0},
    ]
    s = {r["type"]: r for r in summarize(rows)}
    assert s["numerical"]["citation_precision"] == 0.75
    assert s["overall"]["n"] == 2 and s["overall"]["recall_at_k"] == 0.75


def test_summarize_reports_with_and_without_act_mismatch():
    base = {"recall": 1.0, "all_gold_hit": True, "citation_pairs": 1, "citation_supported": 1,
            "tokens": 10, "seconds": 1.0, "type": "single-doc"}
    rows = [{**base, "correctness": 1.0, "act_mismatch": False},
            {**base, "correctness": 0.0, "act_mismatch": True}]
    s = {(r["subset"], r["type"]): r for r in summarize(rows)}
    assert s[("all", "overall")]["correctness"] == 0.5
    assert s[("excl_act_mismatch", "overall")]["correctness"] == 1.0
    assert s[("excl_act_mismatch", "overall")]["n"] == 1


def test_parse_verdicts_tolerates_lists_and_strings():
    from eval import parse_verdicts
    got = parse_verdicts([{"claim": 1, "source": [1, 2], "supported": True},
                          {"claim": "2", "source": "3", "supported": False}, "junk"])
    assert got == {(1, 1): True, (1, 2): True, (2, 3): False}


def test_citation_pairs_marker_after_full_stop():
    claims = citation_pairs("- **Common purpose** – it creates unanimity of purpose. [1]  \n- It guides resource allocation in the firm. [2][3]")
    assert [ns for _, ns in claims] == [[1], [2, 3]]
