"""verify.py: the check of figures and references, and the repair of uncovered parts. Fake LLM and search."""
import json
import os
import subprocess
import sys

import pytest

import config
import llm
import verify


def _chunk(cid, text):
    return {"chunk_id": cid, "doc_id": cid, "level": "CA Inter", "subject": "Corporate & Other Laws", "part": "", "doc_type": "study_material",
            "chapter": "1", "unit": "", "para_no": "1", "labels": [], "page_start": 1, "exam_session": "", "framework": None,
            "heading_path": ["Meetings"], "text": text}


A = _chunk("a", "Notice of a general meeting: not less than twenty-one days. Section 101 applies.")
B = _chunk("b", "The board may approve a buy-back up to 10 per cent of paid-up capital and free reserves.")
C = _chunk("c", "Default: a penalty of Rs. 1 lakh under section 118(11).")


class Search:
    def __init__(self, hits=(C,)):
        self.hits, self.queries = list(hits), []

    def retrieve(self, query, filters=None, k=12, trace=None):
        self.queries.append(query)
        return self.hits[:k]


@pytest.fixture(autouse=True)
def repair_on(no_access_code, monkeypatch):
    monkeypatch.setattr(config, "APP_COVERAGE_REPAIR", True)


def fake(monkeypatch, *checks, repair=None, rule="a penalty of Rs. 1 lakh"):
    """checks: one reply per check() call, given as {item text: (kind, source, quote)}, fixes, not_covered."""
    seen, todo = [], list(checks)

    def chat(messages, model=None, role=None, **kw):
        user = messages[1]["content"]
        seen.append((role, user))
        assert model == config.HAIKU_MODEL
        if role == "repair":
            text = json.dumps({"findings": [{"part": 1, "source": 2, "quote": rule, "result": ""}], "changes": repair})
        else:
            items, fixes, missing = todo.pop(0)
            listed = dict(line.split(": ", 1) for line in user.split("ITEMS:\n")[1].splitlines() if ": " in line)
            out = []
            for c, rest in listed.items():
                name = rest.rsplit(" (", 1)[0]
                if name in items:
                    kind, source, quote = items[name]
                    out.append({"c": int(c[1:]), "about": "", "kind": kind, "source": source, "quote": quote})
            text = json.dumps({"items": out, "fixes": [{"sentence": s, "rewrite": r} for s, r in fixes.items()], "not_covered": missing})
        return {"text": text, "prompt_tokens": 10, "completion_tokens": 5, "seconds": 0.0, "finish_reason": "stop"}
    monkeypatch.setattr(llm, "chat", chat)
    return seen


@pytest.mark.parametrize("text", ["Fee is Rs. 500. [1] See Sec. 5. Next.\n\n| a | b. C |\n|---|---|\n- **One.** Two!\n", "x", "a\n\n\nb. C\n"])
def test_pieces_join_back_to_the_answer(text):
    assert "".join(verify.split(text)) == text


def test_numbers_are_compared_as_values():
    assert {"100000", "1"} <= verify.numbers("Rs. 1 lakh") and verify.numbers("Rs. 1,00,000 [3]") == {"100000"}
    assert verify.numbers("forty-five days") == {"45"} and verify.numbers("one-tenth") >= {"10"} and "40A" in verify.numbers("s. 40A(2)")


def test_claims_leave_out_the_question_and_the_working():
    pieces = verify.split("The cap is 10% [2]. Tax at 30% is given. Notice: twenty-one days under Section 101 [1]. 5,000 x 12% = Rs. 600. A fine of Rs. 1 lakh [3].")
    got = [c["item"] for c in verify.claims(pieces, "The tax rate is 30 per cent.")]
    assert got == ["10%", "twenty-one days", "Section 101", "12%", "Rs. 1 lakh"]


def test_supported_and_uncited_items(monkeypatch):
    fake(monkeypatch, ({"10%": ("rule", 2, "up to 10 per cent"), "Section 101": ("rule", 1, "Section 101 applies")}, {}, []))
    out = verify.finish("q", "The cap is 10%. Notice follows Section 101 [1].", [A, B])
    assert out["raw"] == "The cap is 10% [2]. Notice follows Section 101 [1]." and out["flagged"] == []
    assert out["report"]["checked"] == 2 and out["report"]["cited_added"] == 1


def test_a_source_that_does_not_have_the_number_is_not_believed(monkeypatch):
    fake(monkeypatch, ({"Section 129": ("rule", 1, "")}, {}, []))
    out = verify.finish("q", "It follows Section 129 [1].", [A])
    assert out["flagged"] == ["Section 129"] and out["raw"] == "It follows Section 129 [1] (not confirmed by the sources)."


def test_a_standard_named_in_a_source_is_confirmed_without_the_model(monkeypatch):
    """A standard's number belongs to one standard; a section number does not, so there the model decides."""
    d = _chunk("d", "As per Indian Accounting Standard (Ind AS) 103 and AS 14, section 7 of the Act.")
    raw = "AS 14 governs this. Ind AS 103 does not. AS 103 is unknown. Section 7 bars it."
    fake(monkeypatch, ({n: ("rule", 0, "") for n in ("AS 14", "Ind AS 103", "AS 103", "Section 7")}, {}, []))
    got = verify.check("Q", verify.split(raw), [A, d])["items"]
    assert [(i["item"], i["status"]) for i in got] == [("AS 14", "supported"), ("Ind AS 103", "supported"), ("AS 103", "unsupported"), ("Section 7", "unsupported")]


def test_unsupported_item_is_rewritten_or_flagged(monkeypatch):
    raw = "The fine is Rs. 5 lakh [1].\n- GST at 18% is assumed. Tax = 1,000 x 18% = 180.\n"
    fake(monkeypatch, ({"Rs. 5 lakh": ("rule", 0, ""), "18%": ("rule", 0, "")}, {1: "The study material found does not give the fine.", 2: ""}, []))
    out = verify.finish("q", raw, [A])
    assert out["raw"] == ("The study material found does not give the fine.\n- GST at 18% is assumed (not confirmed by the sources). Tax = 1,000 x 18% = 180.\n")
    assert out["flagged"] == ["18%"] and (out["report"]["rewritten"], out["report"]["flagged"]) == (1, 1)


@pytest.mark.parametrize("rewrite", ["The fine is Rs. 7 lakh [1].", "The fine is not given [2].", "Two\nlines."])
def test_a_rewrite_that_adds_something_is_refused(monkeypatch, rewrite):
    fake(monkeypatch, ({"Rs. 5 lakh": ("rule", 0, "")}, {1: rewrite}, []))
    out = verify.finish("q", "The fine is Rs. 5 lakh [1].", [A, B])
    assert out["raw"] == "The fine is Rs. 5 lakh [1] (not confirmed by the sources)."


GAP = [{"sentences": [2], "part": "What is the penalty?", "query": "penalty minutes section 118"}]
RAW = "Notice is twenty-one days [1]. The sources do not give the penalty. That is all.\n"


def test_an_uncovered_part_gets_one_search_and_only_its_sentence_changes(monkeypatch):
    seen = fake(monkeypatch, ({"twenty-one days": ("rule", 1, "twenty-one days")}, {}, GAP),
                ({"Rs. 1 lakh": ("rule", 2, "a penalty of Rs. 1 lakh")}, {}, []),
                repair=[{"sentence": 2, "text": "The penalty is Rs. 1 lakh [2]."}])
    search, stages = Search(), []
    out = verify.finish("q", RAW, [A], search, lambda e: stages.append(e["stage"]))
    assert out["raw"] == "Notice is twenty-one days [1]. The penalty is Rs. 1 lakh [2]. That is all.\n"
    assert search.queries == ["penalty minutes section 118"] and [c["chunk_id"] for c in out["chunks"]] == ["a", "c"]
    assert stages == ["verifying", "repairing", "completing"] and [r for r, _ in seen] == ["verify", "repair", "verify"]
    assert out["report"]["repairs"][0]["added"] == ["c"] and out["report"]["repaired_sentences"] == 1


@pytest.mark.parametrize("hits,repair,calls", [([A], None, 1), ([C], [], 2), ([C], [{"sentence": 2, "text": "It is high."}], 2)])
def test_nothing_changes_when_the_search_does_not_help(monkeypatch, hits, repair, calls):
    seen = fake(monkeypatch, ({}, {}, GAP), repair=repair)
    out = verify.finish("q", RAW, [A], Search(hits))
    assert out["raw"] == RAW and [c["chunk_id"] for c in out["chunks"]] == ["a"] and len(seen) == calls


@pytest.mark.parametrize("text, gap", [
    ("The sources do not state the penalty.", True), ("| Rent | [Rule not in sources] |", True), ("**Missing rule in sources:** steps.", True),
    ("This cannot be decided from the excerpts [2].", True), ("The study material found gives no figure.", True),
    ("Assumption: payment dates are not given.", False), ("The fine is not payable [2].", False), ("No tax at source is due.", False)])
def test_a_gap_is_a_sentence_about_the_sources(text, gap):
    assert verify.says_gap(text) is gap


def test_counted_months_and_the_word_as_are_no_claims():
    got = verify.claims(["Issued as 9% shares.", "It runs 3 months (October to December).", "Keep books for 8 years under AS 9."], "Q")
    assert [c["item"] for c in got] == ["9%", "8 years", "AS 9"]


def test_a_gap_in_other_words_is_no_repair(monkeypatch):
    raw = "The sources do not state the penalty."
    parts = [{"sentences": [1], "part": "p", "query": "q"}]
    fake(monkeypatch, ({}, {}, parts), repair=[{"sentence": 1, "text": "The penalty is not set out in the sources [1]."}])
    assert verify.finish("Q", raw, [A], Search())["raw"] == raw
    new = "The penalty is Rs. 1 lakh [2]; the sources do not say who pays it."
    seen = fake(monkeypatch, ({}, {}, parts), ({}, {}, []), repair=[{"sentence": 1, "text": new}])
    assert verify.finish("Q", raw, [A], Search())["raw"] == new and "if that is still so: S1" in seen[1][1]


def test_an_assumption_starts_no_search(monkeypatch):
    fake(monkeypatch, ({}, {}, [{"sentences": [1], "part": "p", "query": "q"}]))
    s = Search()
    assert verify.finish("Q", "Payment dates are not given, so a full year is assumed.", [A], s)["report"]["not_covered"] == [] == s.queries


@pytest.mark.parametrize("change", [{"sentence": 1, "text": ""}, {"sentence": 1, "text": "The sources do not give the allocation."},
                                    {"sentence": 1, "text": "Building: not determined."}])
def test_a_repair_that_takes_something_away_is_dropped_whole(monkeypatch, change):
    raw = "Building: 15 x 90 / 356. The sources do not state the penalty."
    fake(monkeypatch, ({}, {}, [{"sentences": [2], "part": "p", "query": "q"}]), repair=[change, {"sentence": 2, "text": "The penalty is Rs. 1 lakh [2]."}])
    out = verify.finish("Q", raw, [A], Search())
    assert out["raw"] == raw and out["report"]["repair_dropped"] is True


def test_with_the_repair_off_the_answer_keeps_its_gap_and_nothing_is_searched(monkeypatch):
    monkeypatch.setattr(config, "APP_COVERAGE_REPAIR", False)
    raw, s, stages = "The fee is 12%. The sources do not state the penalty.", Search(), []
    seen = fake(monkeypatch, ({"12%": ("rule", 0, "")}, {}, [{"sentences": [2], "part": "p", "query": "q"}]))
    out = verify.finish("Q", raw, [A], s, lambda e: stages.append(e["stage"]))
    assert out["raw"] == raw.replace("12%.", "12% (not confirmed by the sources).") and out["flagged"] == ["12%"]      # the check still runs
    assert s.queries == [] and [r for r, _ in seen] == ["verify"] and stages == ["verifying"]
    assert out["report"]["not_covered"] == ["p"] and out["report"]["repairs"] == []


@pytest.mark.parametrize("value, on", [(None, "False"), ("0", "False"), ("1", "True")])
def test_the_pass_and_the_repair_are_off_unless_asked_for(value, on):
    names = ("QUALITY_PASS", "COVERAGE_REPAIR")
    env = {k: v for k, v in os.environ.items() if k not in names} | ({n: value for n in names} if value else {})
    code = ("import dotenv; dotenv.load_dotenv = lambda *a, **k: False\n"                 # the defaults, not the developer's .env
            "import config; print(config.APP_QUALITY_PASS, config.APP_COVERAGE_REPAIR)")
    got = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=config.PROJECT_DIR)
    assert got.stdout.split() == [on, on], got.stderr


def test_a_repair_without_a_real_quote_is_not_used(monkeypatch):
    raw = "The sources do not state the penalty."
    fake(monkeypatch, ({}, {}, [{"sentences": [1], "part": "p", "query": "q"}]), repair=[{"sentence": 1, "text": "The penalty is Rs. 2 lakh [2]."}],
         rule="imprisonment for three years or a fine of two lakh rupees")
    assert verify.finish("Q", raw, [A], Search())["raw"] == raw


def test_a_date_next_to_one_in_the_question_is_not_a_claim():
    got = verify.claims(["Depreciation from 1 January, not from 1 April or 5 May."], "Completed on 31 December 20X1; year end 31st March.")
    assert [c["item"] for c in got] == ["5 May"]


def test_a_table_row_stays_a_table_row(monkeypatch):
    raw = "| Point | Rule |\n|---|---|\n| Penalty | not in the sources |\n"
    gap = [{**GAP[0], "sentences": [3]}]
    for text, ok in (("| Penalty | Rs. 1 lakh [2] |", True), ("Penalty: Rs. 1 lakh [2]", False)):
        fake(monkeypatch, ({}, {}, gap), ({"Rs. 1 lakh": ("rule", 2, "Rs. 1 lakh")}, {}, []), repair=[{"sentence": 3, "text": text}])
        out = verify.finish("q", raw, [A], Search())
        assert out["raw"] == (raw.replace("not in the sources", "Rs. 1 lakh [2]") if ok else raw)


def test_a_failed_search_or_check_keeps_the_answer(monkeypatch):
    class NoGpu:
        def retrieve(self, *a, **k):
            raise RuntimeError("no GPU")
    fake(monkeypatch, ({}, {}, GAP))
    out = verify.finish("q", RAW, [A], NoGpu())
    assert out["raw"] == RAW and "no GPU" in out["report"]["repair_error"]
    monkeypatch.setattr(llm, "chat", lambda *a, **k: {"text": "", "prompt_tokens": 1, "completion_tokens": 0})
    out = verify.finish("q", RAW, [A], Search())
    assert out["raw"] == RAW and "error" in out["report"]
