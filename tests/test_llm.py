"""llm.chat retry behaviour, with a fake client (no network)."""
import types

import pytest

import llm


class FakeErr(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status_code = status
        self.response = types.SimpleNamespace(headers={})


def _client(errors):
    calls = []

    def create(**kw):
        calls.append(kw)
        if errors:
            raise errors.pop(0)
        usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        msg = types.SimpleNamespace(content="ok")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)

    fake = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    return fake, calls


GROQ = "openai/gpt-oss-120b"


def test_tpm_413_waits_and_retries(monkeypatch):
    fake, calls = _client([FakeErr(413, "Request too large ... on tokens per minute (TPM): Limit 8000")])
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert llm.chat([{"role": "user", "content": "hi"}], model=GROQ)["text"] == "ok"
    assert len(calls) == 2


def test_other_413_raises(monkeypatch):
    fake, _ = _client([FakeErr(413, "Request too large: context length exceeded")])
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(FakeErr):
        llm.chat([{"role": "user", "content": "hi"}], model=GROQ)


def test_tpm_413_gives_up_after_two_waits(monkeypatch):
    errs = [FakeErr(413, "tokens per minute") for _ in range(3)]
    fake, calls = _client(errs)
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(FakeErr):
        llm.chat([{"role": "user", "content": "hi"}], model=GROQ)
    assert len(calls) == 3


def test_fit_max_tokens_keeps_request_under_tpm(monkeypatch):
    import config
    monkeypatch.setattr(config, "LLM_TPM_LIMIT", 8000)
    small = [{"role": "user", "content": "hi"}]
    assert llm.fit_max_tokens(small, 4096) == 4096
    big = [{"role": "user", "content": "word " * 6000}]      # ~6000 tokens
    got = llm.fit_max_tokens(big, 4096)
    assert config.MIN_OUTPUT_TOKENS <= got < 4096
    assert llm._prompt_tokens(big) + got <= 8000 - config.TPM_MARGIN or got == config.MIN_OUTPUT_TOKENS


# ---------------------------------------------------------------- Gemini provider
import pytest

import llm

_GEMINI_429 = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": (
    "You exceeded your current quota.\n"
    "* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
    "limit: 20, model: gemini-3.8-flash, description: Generate content requests per day limit exceeded on Free Tier.\n"
    "Please retry in 12h51m20.46s."),
    "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
        {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}
_GEMINI_429_MIN = {"error": {"code": 429, "message": (
    "* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
    "limit: 5, model: gemini-3.8-flash, description: Generate content requests per minute limit exceeded on Free Tier."),
    "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}]}}


class _Resp:
    def __init__(self, body):
        self.body = body

    def json(self):
        return [self.body]          # Gemini wraps the error in a list


class _Err(Exception):
    def __init__(self, status, body=None):
        self.status_code, self.response = status, _Resp(body or {})


def test_provider_of():
    assert llm.provider_of("gemini-3.8-flash") == "gemini"
    assert llm.provider_of("openai/gpt-oss-120b") == "groq"


def test_parse_gemini_quota_reads_limit_and_period():
    q = llm.parse_gemini_quota(_GEMINI_429["error"])
    assert q == [{"metric": "generate_content_free_tier_requests",
                  "quota_id": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                  "limit": 20, "model": "gemini-3.8-flash", "per": "day"}]


def test_gemini_daily_quota_raises_and_minute_quota_waits(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "LIMITS_LOG", tmp_path / "limits.jsonl")
    with pytest.raises(llm.DailyLimitError):
        llm._handle_gemini_error(_Err(429, _GEMINI_429), 0, 6)
    assert llm._handle_gemini_error(_Err(429, _GEMINI_429_MIN), 0, 6) == 37.0
    assert len((tmp_path / "limits.jsonl").read_text().splitlines()) == 2   # both quotas logged


def test_gemini_503_backs_off_and_400_raises():
    assert llm._handle_gemini_error(_Err(503), 1, 6) == 30.0
    with pytest.raises(_Err):
        llm._handle_gemini_error(_Err(400), 0, 6)


def test_fit_max_tokens_uses_per_model_limit(monkeypatch):
    import config
    monkeypatch.setattr(config, "GROQ_TOKEN_LIMITS", {"small-model": 4096})
    msg = [{"role": "user", "content": "word " * 2000}]
    got = llm.fit_max_tokens(msg, 3000, "small-model")
    assert llm._prompt_tokens(msg) + got <= 4096 - config.TPM_MARGIN
    assert llm.fit_max_tokens(msg, 3000, "other") == 3000          # falls back to LLM_TPM_LIMIT


def test_400_is_not_retried(monkeypatch):
    fake, calls = _client([FakeErr(400, "Failed to generate JSON")])
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(FakeErr):
        llm.chat([{"role": "user", "content": "x"}], model="allam-2-7b", json_mode=True)
    assert len(calls) == 1


# ---------------------------------------------------------------- OpenRouter provider
def _or_client(provider_name="Groq", cost=0.0012, errors=None):
    calls, errors = [], list(errors or [])

    def create(**kw):
        calls.append(kw)
        if errors:
            raise errors.pop(0)
        usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15, cost=cost)
        msg = types.SimpleNamespace(content='{"ok": 1}')
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")],
                                     usage=usage, provider=provider_name)
    return types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))), calls


def test_openrouter_pins_host_without_fallback_and_tracks_cost(monkeypatch):
    import config
    monkeypatch.setattr(config, "OPENROUTER_HOSTS", {"openai/gpt-oss-120b": "groq"})
    fake, calls = _or_client()
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    monkeypatch.setattr(llm, "COST_USD", 0.0)
    out = llm.chat([{"role": "user", "content": "x"}], model="or:openai/gpt-oss-120b", json_mode=True)
    kw = calls[0]
    assert kw["model"] == "openai/gpt-oss-120b" and kw["response_format"] == {"type": "json_object"}
    assert kw["extra_body"]["provider"] == {"order": ["groq"], "allow_fallbacks": False, "require_parameters": True}
    assert kw["extra_body"]["reasoning"] == {"effort": config.REASONING_EFFORT} and "reasoning_effort" not in kw
    assert out["provider"] == "openrouter" and out["host"] == "Groq" and out["cost_usd"] == 0.0012
    assert llm.COST_USD == 0.0012


def test_openrouter_refuses_a_different_host(monkeypatch):
    import config
    monkeypatch.setattr(config, "OPENROUTER_HOSTS", {"openai/gpt-oss-120b": "groq"})
    fake, _ = _or_client(provider_name="DeepInfra")
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    with pytest.raises(RuntimeError, match="not the pinned"):
        llm.chat([{"role": "user", "content": "x"}], model="or:openai/gpt-oss-120b")


def test_openrouter_402_stops_and_429_retries(monkeypatch):
    import config
    monkeypatch.setattr(config, "OPENROUTER_HOSTS", {"openai/gpt-oss-20b": "groq"})
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    fake, calls = _or_client(errors=[FakeErr(429, "rate limited")])
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    assert llm.chat([{"role": "user", "content": "x"}], model="or:openai/gpt-oss-20b")["text"] == '{"ok": 1}'
    assert len(calls) == 2
    fake, _ = _or_client(errors=[FakeErr(402, "Insufficient credits")])
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    with pytest.raises(llm.DailyLimitError):
        llm.chat([{"role": "user", "content": "x"}], model="or:openai/gpt-oss-20b")


def test_roles_record_the_pinned_host(monkeypatch):
    import config, eval as ev
    monkeypatch.setattr(config, "OPENROUTER_HOSTS", {"openai/gpt-oss-120b": "groq", "openai/gpt-oss-20b": "groq"})
    monkeypatch.setattr(config, "LLM_MODEL", "or:openai/gpt-oss-120b")
    monkeypatch.setattr(config, "JUDGE_MODEL", "or:openai/gpt-oss-20b")
    r = ev.roles("baseline")
    assert r["answer"] == {"provider": "openrouter", "model": "or:openai/gpt-oss-120b", "host": "groq"}
    assert r["judge"]["host"] == "groq"


# ---------------------------------------------------------------- Mistral provider
def test_mistral_routing_json_mode_and_429_backoff(monkeypatch):
    import config
    monkeypatch.setattr(config, "MISTRAL_MIN_INTERVAL", 0.0)
    slept = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: slept.append(s))
    err = FakeErr(429, "Requests rate limit exceeded")
    fake, calls = _client([err])
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    out = llm.chat([{"role": "user", "content": "x"}], model="mistral-large-latest", json_mode=True)
    assert llm.provider_of("mistral-small-latest") == "mistral" and out["provider"] == "mistral"
    assert len(calls) == 2 and calls[1]["response_format"] == {"type": "json_object"}
    assert "reasoning_effort" not in calls[1] and slept and slept[0] > 0


def test_mistral_no_plan_and_monthly_cap_stop(monkeypatch):
    import config
    monkeypatch.setattr(config, "MISTRAL_MIN_INTERVAL", 0.0)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    for err in (FakeErr(402, "You need a subscription"), FakeErr(403, "not available in your tier")):
        fake, calls = _client([err])
        monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
        with pytest.raises(llm.DailyLimitError):
            llm.chat([{"role": "user", "content": "x"}], model="mistral-small-latest")
        assert len(calls) == 1
    month = FakeErr(429, "monthly limit")
    month.response.headers["x-ratelimit-remaining-tokens-month"] = "0"
    fake, calls = _client([month])
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    with pytest.raises(llm.DailyLimitError):
        llm.chat([{"role": "user", "content": "x"}], model="mistral-small-latest")


# ---------------------------------------------------------------- NVIDIA provider
def test_nvidia_routing_effort_and_token_floor(monkeypatch):
    import config
    monkeypatch.setattr(config, "NVIDIA_MIN_INTERVAL", 0.0)
    monkeypatch.setattr(config, "ALLOW_NVIDIA_ANSWER", True)
    fake, calls = _client([])
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    assert llm.provider_of("nvidia/nemotron-3.5-lightning-30b-a3b") == "nvidia"
    assert llm.provider_of("qwen/qwen4-35b-a3b") == "nvidia" and llm.provider_of("qwen/qwen3.8-27b") == "groq"
    llm.chat([{"role": "user", "content": "x"}], model="nvidia/nemotron-3.5-lightning-30b-a3b", role="answer",
             json_mode=True, reasoning_effort="low", max_tokens=1000)
    kw = calls[0]
    assert kw["reasoning_effort"] == "low" and kw["response_format"] == {"type": "json_object"}
    assert kw["max_tokens"] == config.NVIDIA_MIN_MAX_TOKENS


def test_nvidia_429_retries_and_logs_402_stops(monkeypatch, tmp_path):
    import config
    monkeypatch.setattr(config, "NVIDIA_MIN_INTERVAL", 0.0)
    monkeypatch.setattr(config, "ALLOW_NVIDIA_ANSWER", True)
    monkeypatch.setattr(llm, "LIMITS_LOG", tmp_path / "limits.jsonl")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    fake, calls = _client([FakeErr(429, "Too Many Requests")])
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    llm.chat([{"role": "user", "content": "x"}], model="nvidia/nemotron-3.5-super-vl-120b-a12b", role="answer")
    assert len(calls) == 2 and (tmp_path / "limits.jsonl").exists()
    fake, calls = _client([FakeErr(402, "Payment required: out of credits")])
    monkeypatch.setattr(llm, "client", lambda provider="groq": fake)
    with pytest.raises(llm.DailyLimitError):
        llm.chat([{"role": "user", "content": "x"}], model="nvidia/nemotron-3.5-super-vl-120b-a12b", role="answer")
    assert len(calls) == 1
