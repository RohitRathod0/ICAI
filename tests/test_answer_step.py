"""The v4 answer step: method templates, checklist, calculator and the assumed-rule check. No API calls."""
import importlib

import pytest

import answer
import config
import templates


def _c(cid, text="text", labels=(), subject="Advanced Accounting", doc="d1", doc_type="study_material", n=100):
    return {"chunk_id": cid, "doc_id": doc, "level": "CA Inter", "subject": subject, "part": None, "chapter": "1",
            "unit": None, "doc_type": doc_type, "para_no": "1", "labels": list(labels), "heading_path": ["H"],
            "text": text, "n_tokens": n, "page_start": 1, "framework": None}


FIG = "₹ 1,00,000 and ₹ 2,00,000 at 18%"
Q = f"Compute the total from {FIG}."


def test_has_figures():
    assert templates.has_figures(Q) and templates.has_figures("5% of 4 lakhs and 12,500")
    assert not templates.has_figures("Explain section 135 of the Companies Act, 2013 as on 31.03.2025.")


def test_solved_illustrations_join_split_ones_and_skip_the_rest():
    rows = [_c("a", f"Illustration 1 {FIG}", ["Illustration 1"]), _c("b", "Solution ...", ["Illustration 1"]),
            _c("c", f"Illustration 2 {FIG}", ["Illustration 2"]),                      # no solution
            _c("d", "Illustration 3 Solution words only", ["Illustration 3"]),            # no figures
            _c("e", f"Solution {FIG}"),                                                   # not an Illustration
            _c("q", f"Illustration 9 Solution {FIG}", ["Illustration 9"], doc_type="suggested_answer"),
            _c("f", f"Illustration 4 Solution {FIG}", ["Illustration 4"], n=2400),
            _c("g", "more", ["Illustration 4"], n=200)]                                   # over the size cap
    assert templates.solved_illustrations({c["chunk_id"]: c for c in rows}) == {"a": ["a", "b"], "f": ["f"]}


class FakeRetriever:
    def __init__(self, rows):
        self.chunks = {c["chunk_id"]: c for c in rows}

    def _sparse(self, q, f, n):
        return [k for k, c in self.chunks.items() if c["level"] == f["level"] and c["subject"] == f["subject"]]

    _dense = _sparse

    def rerank(self, q, ids):
        return [self.chunks[i] for i in ids]


def _bank():
    return [_c(x, f"Illustration {i} Solution {FIG}", [f"Illustration {i}"], doc=f"d{i}", subject=s)
            for i, (x, s) in enumerate([("t0", "Audit"), ("t1", "Advanced Accounting"), ("t2", "Advanced Accounting"),
                                        ("t3", "Advanced Accounting")])]


def test_ask_leaves_the_data_out():
    q = "Balance Sheet of A Ltd.\nCash | 5,00,000\nPlant | 9,00,000\nYou are required to\nprepare the Cash Flow Statement."
    assert templates.ask_of(q) == "You are required to prepare the Cash Flow Statement"
    assert templates.ask_of("How much is 5% of 100?") == "How much is 5% of 100?"


def test_find_top_two_of_the_same_subject_and_only_for_figures():
    r, src = FakeRetriever(_bank()), [_c("s1")]
    assert [[c["chunk_id"] for c in u] for u in templates.find(Q, r, src)] == [["t1"], ["t2"]]
    assert templates.find("Explain the maxim.", r, src) == []


@pytest.fixture
def v4(monkeypatch):
    monkeypatch.setattr(config, "ANSWER_PROMPT", "v4")
    yield importlib.reload(answer)
    monkeypatch.setattr(config, "ANSWER_PROMPT", "v1")
    importlib.reload(answer)


def _fake_llm(monkeypatch, text):
    seen = []

    def chat(messages, **kw):
        seen.append(messages)
        return {"text": text, "prompt_tokens": 1, "completion_tokens": 1, "seconds": 0.0, "finish_reason": "stop"}
    monkeypatch.setattr(answer.llm, "chat", chat)
    return seen


def test_v4_generate(v4, monkeypatch):
    seen = _fake_llm(monkeypatch, "<CALC>\ntax = 1,00,000 * 18%  # GST [1]\n</CALC>\nTax is {{tax}} [Source 1].")
    out = v4.generate(Q, [_c("s1")], retriever=FakeRetriever(_bank()), checklist=["Find the rate", "Find the tax"])
    system, user = seen[0][0]["content"], seen[0][1]["content"]
    assert "<CALC>" in system and "must come from the sources" in system
    assert user.index("Sources:") < user.index("METHOD TEMPLATE A") < user.index("CHECKLIST") < user.index("Question:")
    assert "1. Find the rate\n2. Find the tax" in user
    assert out["raw_answer"] == "- Tax = 1,00,000 × 18% = 18,000 (GST [1])\nTax is 18,000 [1]."
    assert out["sources_sent"] == ["s1"] and [c["chunk_id"] for c in out["citations"]] == ["s1"]   # no templates
    assert out["answer_step"]["templates"] == [["t1"], ["t2"]] and out["answer_step"]["calc"]["calcs"] == 1


def test_older_prompts_get_no_templates_checklist_or_calculator(monkeypatch):
    seen = _fake_llm(monkeypatch, "{{x}}")
    out = answer.generate(Q, [_c("s1")], retriever=FakeRetriever(_bank()), checklist=["a"])
    assert "TEMPLATE" not in seen[0][1]["content"] and "CHECKLIST" not in seen[0][1]["content"]
    assert out["raw_answer"] == "{{x}}" and out["answer_step"] is None


def test_assumed_rules():
    src = [_c("s1", "Services by an advocate are taxable under reverse charge.\nGST at 18% applies.")]
    q = "Compute GST on fees of ₹ 2,00,000 paid to a CA and a delivery charge."
    flag = lambda s: answer.assumed_rules(s, src, q)
    assert len(flag("Assumption: chartered accountant fees attract reverse charge under a notification.")) == 1
    assert len(flag("Assumption: the GST rate is 28%.")) == 1
    assert len(flag("As per usual treatment the surplus is credited to Capital Reduction Account.")) == 1
    assert flag("Assumption: advocate services are taxable under reverse charge.") == []       # in the source
    assert flag("Assumption: the GST rate is 18%.") == []
    assert flag("Assumption: all goods remain in closing inventory.") == []                    # a fact, not a rule
    assert flag("Assumption: Art holds 80%, so the rest is 20%.") == []
    assert flag("The result depends on the assumptions above and the rules on supply.") == []
    assert flag("Chartered accountant fees attract reverse charge.") == []                     # not labelled


def test_assumed_rules_reach_unverified_refs_but_not_the_answer_text(monkeypatch):
    _fake_llm(monkeypatch, "Assumption: partnership drawings are exempt under notification twelve.")
    out = answer.generate("Q?", [_c("s1")])
    assert len(out["ungrounded_refs"]) == 1 and out["ungrounded_refs"][0].startswith("Assumed, not in the sources")
    assert "Unverified" not in out["answer"]
