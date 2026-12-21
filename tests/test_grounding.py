"""Phase 6 grounding check (answer.ungrounded_references): regex only, no LLM."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from answer import flag_ungrounded, references_in, ungrounded_references


def _c(text):
    return {"chunk_id": "x", "text": text}


def test_references_in_answer():
    labels = [r["label"] for r in references_in(
        "As per AS 16 and SA 560, Section 68(2) and section 2(42) apply; disallowed under 40A(2); Rule 86B.")]
    assert labels == ["AS 16", "SA 560", "Section 68(2)", "Section 2(42)", "Section 40A(2)", "Rule 86B"]


def test_section_with_subsection_must_appear_in_a_cited_chunk():
    chunks = [_c("Expenditure on payments in cash is disallowed under section 40A(3)."), _c("AS 16 text")]
    raw = "Cash payment to transporter is disallowed under 40A(2) [1]. Borrowing costs per AS 16 [2]."
    assert ungrounded_references(raw, chunks) == ["Section 40A(2)"]
    assert flag_ungrounded("ans", ["Section 40A(2)"]).endswith("Unverified reference: Section 40A(2)")


def test_only_cited_chunks_count():
    chunks = [_c("nothing relevant"), _c("as per section 40A(2) of the Act")]
    assert ungrounded_references("disallowed under 40A(2) [1].", chunks) == ["Section 40A(2)"]
    assert ungrounded_references("disallowed under 40A(2) [2].", chunks) == []


def test_section_without_subsection_matches_any_section_ref():
    chunks = [_c("Section 68 of the Companies Act permits buy-back.")]
    assert ungrounded_references("Buy-back is allowed under section 68 [1].", chunks) == []
    assert ungrounded_references("See section 135 [1].", chunks) == ["Section 135"]


RUN = Path(__file__).resolve().parents[1] / "data" / "eval" / "runs" / "baseline" / "results.jsonl"


@pytest.mark.skipif(not RUN.exists(), reason="needs the local baseline run (data/ is not in the repo)")
def test_q09_40A2_is_flagged():
    row = next(r for r in map(json.loads, RUN.open(encoding="utf-8")) if r["qid"] == "q09")
    import config
    meta = {}
    with config.CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["chunk_id"] in row["sources_sent"]:
                meta[c["chunk_id"]] = c
    chunks = [meta[c] for c in row["sources_sent"]]
    assert "Section 40A(2)" in ungrounded_references(row["raw_answer"], chunks)
