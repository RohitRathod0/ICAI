"""answer_model_test.py and the Gemini guard, with fake LLM calls and saved rows in a temp folder."""
import json

import pytest

import answer as answer_mod
import answer_model_test as amt
import config
import llm

CHUNK = {"level": "CA Inter", "subject": "S", "chapter": 1, "unit": None, "doc_type": "study_material",
         "page_start": 1, "heading_path": ["H"], "text": "AS 2 rule."}


def test_gemini_refused_by_default_and_for_every_role_but_answer(monkeypatch):
    monkeypatch.setattr(llm, "client", lambda provider: pytest.fail("a call was made"))
    msg = [{"role": "user", "content": "x"}]
    assert config.ALLOW_GEMINI_ANSWER is False and config.ALLOW_NVIDIA_ANSWER is False
    for model in ("nvidia/x", "moonshotai/kimi-k3.1-pro"):
        with pytest.raises(RuntimeError, match="Refusing nvidia"):
            llm.chat(msg, model=model, role="answer")
    with pytest.raises(RuntimeError, match="Refusing gemini"):
        llm.chat(msg, model="gemini-x", role="answer")
    monkeypatch.setattr(config, "ALLOW_GEMINI_ANSWER", True)
    for role in ("judge", "plan", None):
        with pytest.raises(RuntimeError, match="Refusing gemini"):
            llm.chat(msg, model="gemini-x", role=role)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import index

    monkeypatch.setattr(config, "ALLOW_GEMINI_ANSWER", False)          # restored after run_answers sets it
    monkeypatch.setattr(config, "ALLOW_NVIDIA_ANSWER", False)
    monkeypatch.setattr(config, "NVIDIA_TIMEOUT_S", 600)
    monkeypatch.setattr(config, "ANSWER_PROMPT", "v3")
    monkeypatch.setattr(amt, "OUT", tmp_path)
    monkeypatch.setattr(amt, "MIN_GAP_S", 0.0)
    monkeypatch.setattr(index, "load_chunks", lambda: [{**CHUNK, "chunk_id": c} for c in ("c1", "c2")])
    items = {q: {"qid": q, "question": f"Q {q}?", "official_answer": "A"} for q in ("q04", "w01")}
    rows = {q: {"qid": q, "type": t, "sources_sent": ["c1", "c2"], "correctness": 0.5, "raw_answer": "h [1]",
                "citation_pairs": 2, "citation_supported": 1} for q, t in (("q04", "single-doc"), ("w01", "wide"))}
    monkeypatch.setattr(amt, "saved", lambda: (items, rows))
    return tmp_path


def test_answers_saved_one_by_one_resume_after_daily_limit(setup, monkeypatch):
    calls = []

    def chat(messages, **kw):
        calls.append((messages, kw))
        if len(calls) == 2:
            raise llm.DailyLimitError("quota 20")
        return {"text": "Rule [Source 2].", "served_model": "gemini-real", "finish_reason": "stop", "call_seconds": 3.0,
                "attempts": 1, "prompt_tokens": 10, "completion_tokens": 5}

    monkeypatch.setattr(llm, "chat", chat)
    assert amt.run_answers("gemini-x", ["q04", "w01"]) is False
    assert amt.run_answers("gemini-x", ["q04", "w01"]) is True
    assert len(calls) == 3                                                 # q04 once, w01 failed then done
    saved = amt.load_jsonl(setup / "gemini-x.answers.jsonl")
    assert [r["qid"] for r in saved] == ["q04", "w01"] and saved[0]["raw_answer"] == "Rule [2]."
    assert calls[0][1]["role"] == "answer" and calls[0][0][0]["content"] == answer_mod.SYSTEM
    haiku_user, _ = answer_mod.build_user_prompt("Q q04?", [{**CHUNK, "chunk_id": c} for c in ("c1", "c2")],
                                                 model=config.HAIKU_MODEL)
    assert calls[0][0][1]["content"] == haiku_user                          # the prompt Haiku got


def test_judge_once_per_answer_and_report(setup, monkeypatch):
    monkeypatch.setattr(config, "JUDGE_MODEL", config.HAIKU_MODEL)
    with (setup / "gemini-x.answers.jsonl").open("w", encoding="utf-8") as f:
        for q in ("q04", "w01"):
            f.write(json.dumps({"qid": q, "answer": "a", "raw_answer": "a [1]", "sources_sent": ["c1", "c2"], "seconds": 4,
                                "finish_reason": "stop"}) + "\n")
    n = []
    monkeypatch.setattr(amt.ev, "judge_correctness", lambda item, a: n.append(item["qid"]) or {"score": 1.0, "reason": ""})
    monkeypatch.setattr(amt.ev, "judge_citations", lambda raw, src: {"pairs": 1, "supported": 1, "verdicts": []})
    amt.run_judge("gemini-x")
    amt.run_judge("gemini-x")
    assert n == ["q04", "w01"]
    out = amt.report("gemini-x")
    assert "| q04 | single-doc | 0.50 | 1.00 | 1/2 | 1/1 | 4 | ok | ok |" in out
    assert "| all | 2 | 0.50 | 1.00 | 0.50 | 1.00 | 4 |" in out and "better on 2 (q04, w01)" in out


def test_format_breaks():
    assert amt.format_breaks("Fine [1].", 2) == []
    assert amt.format_breaks("", 2, "content_filter") == ["empty reply (content_filter)"]
    assert amt.format_breaks("No marks", 2, "length") == ["finish: length", "no citations"]
    assert amt.format_breaks("Bad [9] \\frac{1}{2}", 2) == ["cites a source that does not exist", "LaTeX"]
    assert amt.format_breaks("Cost is $5 [1]", 2) == []


def test_wrong_prompt_or_judge_is_refused(setup, monkeypatch):
    monkeypatch.setattr(config, "ANSWER_PROMPT", "v1")
    with pytest.raises(SystemExit):
        amt.run_answers("gemini-x", ["q04"])
    monkeypatch.setattr(config, "JUDGE_MODEL", "other")
    with pytest.raises(SystemExit):
        amt.run_judge("gemini-x")


class _Http(Exception):
    def __init__(self, status):
        self.status_code = status


class APITimeoutError(Exception):
    pass


def test_nvidia_stalls_are_logged_retried_and_two_failed_questions_stop(setup, monkeypatch):
    monkeypatch.setattr(amt.time, "sleep", lambda s: None)
    ok = {"text": "Rule [1].", "served_model": "m", "finish_reason": "stop", "call_seconds": 3.0, "attempts": 1,
          "prompt_tokens": 10, "completion_tokens": 5}
    script, seen = [APITimeoutError(), ok, _Http(503), _Http(503), _Http(503)], []

    def chat(messages, **kw):
        seen.append((messages[0]["content"], kw["retries"]))
        x = script.pop(0)
        if isinstance(x, Exception):
            raise x
        return x

    monkeypatch.setattr(llm, "chat", chat)
    model = "moonshotai/kimi-k3.1-pro"
    assert amt.run_answers(model, ["q04", "w01"]) is False                  # w01 unanswered
    assert [r["qid"] for r in amt.load_jsonl(setup / "moonshotai_kimi-k3.1-pro.answers.jsonl")] == ["q04"]
    ev = amt.load_jsonl(setup / "moonshotai_kimi-k3.1-pro.events.jsonl")
    assert [(e["qid"], e["kind"], e["status"]) for e in ev] == [("q04", "stall", None)] + [("w01", "_Http", 503)] * 3
    assert seen[0] == (answer_mod.SYSTEM + amt.NO_LATEX, 1) and config.NVIDIA_TIMEOUT_S == amt.STALL_S
    script[:] = [_Http(404)]
    assert amt.run_answers(model, ["w01"]) is False and not script          # unknown model: no retry
