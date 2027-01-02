"""Haiku provider: model guard, thinking off, role max_tokens, cut-off retry, refusal, spend cap,
prompt-size guard. A fake client stands in for the API: no network."""
from types import SimpleNamespace as NS

import pytest

import config
import llm


class FakeMessages:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def create(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def reply(text="ok", stop="end_turn", inp=1000, out=200):
    return NS(content=[NS(type="text", text=text)], stop_reason=stop, stop_details=None,
              model=config.HAIKU_MODEL,
              usage=NS(input_tokens=inp, output_tokens=out, cache_creation_input_tokens=0,
                       cache_read_input_tokens=0))


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HAIKU_LEDGER", tmp_path / "spend.json")
    monkeypatch.setattr(config, "HAIKU_CALL_LOG", tmp_path / "calls.jsonl")
    monkeypatch.setattr(config, "HAIKU_SPEND_CAP_USD", 2.0)

    def install(*replies):
        msgs = FakeMessages(replies)
        monkeypatch.setitem(llm._clients, "anthropic", NS(messages=msgs))
        return msgs
    return install


MSG = [{"role": "system", "content": "You answer."}, {"role": "user", "content": "Q?"}]


def test_provider_and_model_guard(fake):
    assert llm.provider_of("claude-haiku-5-5") == "anthropic"
    msgs = fake(reply())
    for other in ("claude-sonnet-5-6", "claude-opus-5-6", "claude-fable-5-2"):
        with pytest.raises(llm.HaikuStop):
            llm.chat(MSG, model=other, role="answer")
    assert msgs.calls == []


def test_request_shape(fake):
    msgs = fake(reply('```json\n{"a": 1}\n```'))
    r = llm.chat(MSG, model="claude-haiku-5-5", json_mode=True, reasoning_effort="low", role="judge",
                 max_tokens=9999)
    kw = msgs.calls[0]
    assert kw["model"] == "claude-haiku-5-5"
    assert kw["thinking"] == {"type": "disabled"}
    assert kw["output_config"] == {"effort": "low"}
    assert kw["max_tokens"] == 1000                   # role cap, not the caller's 9999
    assert kw["system"] == "You answer."
    assert kw["messages"] == [{"role": "user", "content": "Q?"}]
    assert "temperature" not in kw and "top_p" not in kw
    assert r["text"] == '{"a": 1}' and r["provider"] == "anthropic"


@pytest.mark.parametrize("role,cap", list(config.HAIKU_ROLE_MAX_TOKENS.items()))
def test_role_caps(fake, role, cap):
    msgs = fake(reply())
    llm.chat(MSG, model="claude-haiku-5-5", role=role)
    assert msgs.calls[0]["max_tokens"] == cap


def test_unknown_role_and_high_effort_refused(fake):
    msgs = fake(reply())
    with pytest.raises(llm.HaikuStop):
        llm.chat(MSG, model="claude-haiku-5-5")
    with pytest.raises(llm.HaikuStop):
        llm.chat(MSG, model="claude-haiku-5-5", role="answer", reasoning_effort="xhigh")
    assert msgs.calls == []


def test_answer_cut_retried_once_at_4000(fake):
    msgs = fake(reply(stop="max_tokens", out=2500), reply("full", out=3000))
    r = llm.chat(MSG, model="claude-haiku-5-5", role="answer")
    assert [c["max_tokens"] for c in msgs.calls] == [2500, 4000]
    assert r["text"] == "full" and r["retried_cut"] and r["completion_tokens"] == 5500


def test_refusal_and_api_error_stop(fake):
    fake(reply(stop="refusal"))
    with pytest.raises(llm.HaikuStop, match="refused"):
        llm.chat(MSG, model="claude-haiku-5-5", role="answer")
    fake(RuntimeError("overloaded"))
    with pytest.raises(llm.HaikuStop, match="API error"):
        llm.chat(MSG, model="claude-haiku-5-5", role="answer")


def test_haikustop_is_reraised_by_broad_handlers():
    assert issubclass(llm.HaikuStop, llm.DailyLimitError)


def test_cost_and_ledger(fake):
    fake(reply(inp=10_000, out=1_000), reply(inp=10_000, out=1_000))
    llm.chat(MSG, model="claude-haiku-5-5", role="answer")
    llm.chat(MSG, model="claude-haiku-5-5", role="answer")
    assert llm.haiku_spent() == pytest.approx(2 * (10_000 * 0.10 + 1_000 * 0.50) / 1e6)
    assert len(config.HAIKU_CALL_LOG.read_text().splitlines()) == 2


def test_long_prompt_price():
    u = NS(input_tokens=150_000, output_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0)
    assert llm.haiku_cost(u) == pytest.approx(150_000 * 0.50 / 1e6)


def test_spend_cap_blocks_before_call(fake, monkeypatch):
    config.HAIKU_LEDGER.write_text('{"usd": 1.999}')
    msgs = fake(reply())
    with pytest.raises(llm.HaikuStop, match="spend cap"):
        llm.chat(MSG, model="claude-haiku-5-5", role="answer")
    assert msgs.calls == []


def test_spend_cap_reached_after_call_stops(fake, monkeypatch):
    # worst-case pre-check passes (max_tokens 1), but the usage reported pushes the total past the cap
    monkeypatch.setattr(config, "HAIKU_SPEND_CAP_USD", 0.0015)
    monkeypatch.setattr(config, "HAIKU_ROLE_MAX_TOKENS", {**config.HAIKU_ROLE_MAX_TOKENS, "router": 1})
    fake(reply(inp=1000, out=3000))
    with pytest.raises(llm.HaikuStop, match="cap reached"):
        llm.chat(MSG, model="claude-haiku-5-5", role="router")


def test_prompt_size_guard(fake):
    msgs = fake(reply())
    big = [{"role": "user", "content": "word " * 90_000}]      # ~90K cl100k x 1.3 > 100K
    with pytest.raises(llm.HaikuStop, match="estimate"):
        llm.chat(big, model="claude-haiku-5-5", role="answer")
    assert msgs.calls == []


def test_server_reported_large_prompt_stops(fake):
    fake(reply(inp=120_000, out=10))
    with pytest.raises(llm.HaikuStop, match="100K"):
        llm.chat(MSG, model="claude-haiku-5-5", role="answer")


def test_other_providers_ignore_role(monkeypatch):
    seen = {}

    class C:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    seen.update(kw)
                    return NS(usage=NS(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                              choices=[NS(finish_reason="stop", message=NS(content="x"))])
    monkeypatch.setitem(llm._clients, "nvidia", C)
    monkeypatch.setattr(config, "ALLOW_NVIDIA_ANSWER", True)
    monkeypatch.setattr(llm, "_pace", lambda p: None)
    llm.chat(MSG, model="qwen/qwen4-35b-a3b", role="answer", max_tokens=1000)
    assert seen["max_tokens"] == config.NVIDIA_MIN_MAX_TOKENS and "role" not in seen


def test_thinking_on_for_answer_only(fake, monkeypatch):
    monkeypatch.setattr(config, "HAIKU_ANSWER_THINKING", True)
    msgs = fake(reply(), reply(), reply(stop="max_tokens"), reply())
    llm.chat(MSG, model="claude-haiku-5-5", role="judge")
    llm.chat(MSG, model="claude-haiku-5-5", role="plan")
    r = llm.chat(MSG, model="claude-haiku-5-5", role="answer")
    j, p, a1, a2 = msgs.calls
    assert j["thinking"] == p["thinking"] == {"type": "disabled"}
    assert a1["thinking"] == a2["thinking"] == {"type": "adaptive"}
    assert "budget_tokens" not in str(a1)
    assert (a1["max_tokens"], a2["max_tokens"]) == (8000, 12000) and r["thinking"]
    assert a1["output_config"] == {"effort": "low"} and j["output_config"] == {"effort": "medium"}


def test_thinking_off_by_default(fake):
    msgs = fake(reply())
    llm.chat(MSG, model="claude-haiku-5-5", role="answer")
    assert msgs.calls[0]["thinking"] == {"type": "disabled"} and msgs.calls[0]["max_tokens"] == 2500


def test_raised_caps():
    assert config.HAIKU_ROLE_MAX_TOKENS["plan"] == 2500 and config.HAIKU_ROLE_MAX_TOKENS["judge"] == 1000
    assert config.HAIKU_ROLE_MAX_TOKENS["sufficiency"] == 1200


def test_answer_prompt_v2(monkeypatch):
    import importlib
    import answer
    monkeypatch.setattr(config, "ANSWER_PROMPT", "v2")
    v2 = importlib.reload(answer).SYSTEM
    monkeypatch.setattr(config, "ANSWER_PROMPT", "v1")
    v1 = importlib.reload(answer).SYSTEM
    assert "never refuse to compute" in v2 and "don't cite your own calculations" in v2
    assert "never refuse" not in v1 and v2.startswith(v1)


def test_answer_prompt_v3(monkeypatch):
    import importlib
    import answer
    monkeypatch.setattr(config, "ANSWER_PROMPT", "v3")
    v3 = importlib.reload(answer).SYSTEM
    monkeypatch.setattr(config, "ANSWER_PROMPT", "v1")
    importlib.reload(answer)
    assert "must come from the sources" in v3 and "ALWAYS be completed in full" in v3
    assert "Assumption:" in v3 and "missing rule" in v3
    assert "cannot be answered" not in v3 and "Use only the sources" not in v3     # the old conflict


def test_plan_schema_sent_on_both_tries_and_only_for_plan(fake):
    import agent
    msgs = fake(reply("{bad"), reply('{"sub_questions": []}'), reply("ok"))
    r = llm.chat(MSG, model="claude-haiku-5-5", json_mode=True, role="plan", json_schema=agent.PLAN_SCHEMA)
    assert not r["json_failed"] and len(msgs.calls) == 2
    for kw in msgs.calls:
        assert kw["output_config"]["format"] == {"type": "json_schema", "schema": agent.PLAN_SCHEMA}
        assert kw["thinking"] == {"type": "disabled"}
    llm.chat(MSG, model="claude-haiku-5-5", role="answer")
    assert "format" not in msgs.calls[2]["output_config"]


def test_answer_cut_after_retry_kept_as_truncated(fake):
    msgs = fake(reply("part", stop="max_tokens"), reply("longer part", stop="max_tokens"))
    r = llm.chat(MSG, model="claude-haiku-5-5", role="answer")
    assert len(msgs.calls) == 2 and r["truncated"] and r["text"] == "longer part"
    assert r["finish_reason"] == "stop"          # no fewer-sources retry in answer.py


def test_truncated_answer_flag_reaches_trace(fake, monkeypatch):
    import answer
    fake(reply("x [1]", stop="max_tokens"), reply("x [1]", stop="max_tokens"))
    monkeypatch.setattr(answer.generate, "__defaults__", ("claude-haiku-5-5", *answer.generate.__defaults__[1:]))   # default bound at import
    monkeypatch.setattr(llm, "client", lambda *a, **k: (_ for _ in ()).throw(AssertionError("non-Haiku call")))
    chunk = {"chunk_id": "c1", "text": "t", "level": "CA Inter", "subject": "Accounts", "part": None,
             "doc_type": "study_material", "chapter": 1, "unit": None, "para_no": "1", "labels": [],
             "page_start": 1, "doc_id": "d"}

    class R:
        def retrieve(self, q, f, k, trace):
            return [chunk]
    out = answer.answer("Q?", None, 8, R())
    assert out["trace"]["answer_truncated"] is True


def test_refusal_still_stops_answer(fake):
    fake(reply(stop="refusal"))
    with pytest.raises(llm.HaikuStop):
        llm.chat(MSG, model="claude-haiku-5-5", role="answer")


# ------------------------------------------------------------ JSON roles: retry 2x, then fall back
@pytest.mark.parametrize("role", ["plan", "sufficiency", "router", "judge"])
@pytest.mark.parametrize("bad", ["cut", "malformed"])
def test_json_role_retried_at_double_cap(fake, role, bad):
    first = reply('{"a": 1', stop="max_tokens") if bad == "cut" else reply('{"a": "x" "b"}')
    msgs = fake(first, reply('{"a": 2}'))
    r = llm.chat(MSG, model="claude-haiku-5-5", json_mode=True, role=role)
    cap = config.HAIKU_ROLE_MAX_TOKENS[role]
    assert [c["max_tokens"] for c in msgs.calls] == [cap, 2 * cap]
    assert r["text"] == '{"a": 2}' and not r["json_failed"]


@pytest.mark.parametrize("role", ["plan", "sufficiency", "router", "judge"])
def test_json_role_twice_bad_falls_back(fake, role):
    msgs = fake(reply("not json"), reply('{"a": 1', stop="max_tokens"))
    r = llm.chat(MSG, model="claude-haiku-5-5", json_mode=True, role=role)
    assert len(msgs.calls) == 2 and r["json_failed"] and r["text"] == ""


def test_json_role_refusal_on_retry_stops(fake):
    fake(reply("not json"), reply(stop="refusal"))
    with pytest.raises(llm.HaikuStop, match="refused"):
        llm.chat(MSG, model="claude-haiku-5-5", json_mode=True, role="judge")


def test_json_role_api_error_stops(fake):
    fake(reply("not json"), RuntimeError("500"))
    with pytest.raises(llm.HaikuStop, match="API error"):
        llm.chat(MSG, model="claude-haiku-5-5", json_mode=True, role="plan")


FAILED = {"text": "", "json_failed": True, "prompt_tokens": 1, "completion_tokens": 1, "seconds": 0.0,
          "finish_reason": "stop"}


def test_fallbacks_at_callers(monkeypatch):
    import agent
    import eval as ev
    monkeypatch.setattr(llm, "chat", lambda *a, **k: dict(FAILED))
    subs, resp = agent.plan("What is AS 1?", {"CA Inter": {"Accounting"}})
    assert resp["fallback"] and subs[0]["query"] == "What is AS 1?"          # bare question
    verdicts, _ = agent.check_sufficiency("Q", [{"query": "Q"}], [[]], 3)
    assert verdicts[0]["covered"] and not verdicts[0]["parsed"]             # counts as covered
    assert agent.route("Q")["route"] != "wide"                               # non-wide
    c = ev.judge_correctness({"question": "Q", "official_answer": "A"}, "ans")
    assert c["score"] is None and c["judge_missing"]                         # score missing
    s = ev.judge_slots({"question": "Q", "key_slots": [{"slot": "AS", "key": "k"}]}, "ans")
    assert s["score"] is None and s["judge_missing"]
    cit = ev.judge_citations("Revenue is recognised when control passes to the buyer [1].\n", [{"text": "src"}])
    assert cit["judge_missing"] and cit["pairs"] == 0


def test_partial_slot_missing_averages_the_rest(monkeypatch):
    import eval as ev
    replies = iter([dict(FAILED), {**FAILED, "json_failed": False, "text": '{"score": 1, "reason": "ok"}'}])
    monkeypatch.setattr(llm, "chat", lambda *a, **k: next(replies))
    s = ev.judge_slots({"question": "Q", "key_slots": [{"slot": "AS", "key": "k"},
                                                       {"slot": "Ind AS", "key": "k"}]}, "ans")
    assert s["score"] == 1.0 and s["judge_missing"]


def test_missing_scores_excluded_and_counted():
    import eval as ev
    base = {"type": "single-doc", "recall": 1.0, "all_gold_hit": True, "tokens": 1, "seconds": 1.0,
            "citation_pairs": 2, "citation_supported": 1, "trace": {}}
    rows = [{**base, "correctness": 1.0, "judge_missing": {"correctness": False, "citations": False}},
            {**base, "correctness": None, "citation_pairs": 0, "citation_supported": 0,
             "judge_missing": {"correctness": True, "citations": True}}]
    m = next(x for x in ev.summarize(rows) if x["subset"] == "all" and x["type"] == "overall")
    assert m["correctness"] == 1.0 and m["citation_precision"] == 0.5
    assert m["judge_missing_correctness"] == 1 and m["judge_missing_citations"] == 1


def _chunks(n, words):
    return [{"chunk_id": f"c{i}", "text": "tax " * words, "level": "CA Inter", "subject": "Accounts", "part": None,
             "doc_type": "study_material", "chapter": 1, "unit": None, "para_no": "1", "labels": [],
             "page_start": 1, "doc_id": "d", "heading_path": []} for i in range(n)]


def test_haiku_source_budget():
    """12 chunks of ~700 tokens all fit; oversized sources are trimmed to 12,000 tokens, lowest rank
    first; a long question does not cost sources. Other providers keep the 6,000 total."""
    import answer
    m = "claude-haiku-5-5"
    assert len(answer.build_user_prompt("Q " * 3000, _chunks(12, 700), model=m)[1]) == 12
    user, sent = answer.build_user_prompt("Q?", _chunks(20, 1500), model=m)
    assert [c["chunk_id"] for c in sent] == [f"c{i}" for i in range(7)]
    assert answer._n_tokens(user) < 12_100
    user, sent = answer.build_user_prompt("Q?", _chunks(12, 700), model="openai/gpt-oss-120b")
    assert len(sent) < 12 and answer._n_tokens(answer.SYSTEM) + answer._n_tokens(user) <= 6000


def test_run_config_records_the_budget_in_use(monkeypatch):
    import eval as ev
    monkeypatch.setattr(config, "LLM_MODEL", "claude-haiku-5-5")
    assert ev._base_config("baseline")["prompt_token_budget"] == {"sources": 12_000}
    monkeypatch.setattr(config, "LLM_MODEL", "openai/gpt-oss-120b")
    assert ev._base_config("baseline")["prompt_token_budget"] == 6000


def test_cut_map_and_reduce_are_kept_not_a_stop(fake):
    for role in ("map", "reduce"):
        msgs = fake(reply("part", stop="max_tokens"), reply("longer", stop="max_tokens"))
        r = llm.chat(MSG, model="claude-haiku-5-5", role=role)
        assert len(msgs.calls) == 2 and r["truncated"] and r["text"] == "longer"


def test_a_missing_or_damaged_ledger_never_resets_the_spend(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HAIKU_LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(config, "HAIKU_CALL_LOG", tmp_path / "calls.jsonl")
    assert llm.haiku_spent() == 0.0                                       # a fresh start: neither file exists
    assert llm._record_haiku({"role": "plan"}, 1.5) == 1.5 and llm.haiku_spent() == 1.5
    with config.HAIKU_CALL_LOG.open("a", encoding="utf-8") as f:
        f.write('{"time": "cut off')
    config.HAIKU_LEDGER.write_text('{"us', encoding="utf-8")
    assert llm.haiku_spent() == 1.5
    config.HAIKU_LEDGER.unlink()
    assert llm.haiku_spent() == 1.5
    config.HAIKU_LEDGER.write_text("", encoding="utf-8")
    config.HAIKU_CALL_LOG.unlink()
    with pytest.raises(llm.HaikuStop):                                       # unknown spend: stop, do not guess 0
        llm.haiku_spent()
