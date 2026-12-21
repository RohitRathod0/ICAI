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


def test_tpm_413_waits_and_retries(monkeypatch):
    fake, calls = _client([FakeErr(413, "Request too large ... on tokens per minute (TPM): Limit 8000")])
    monkeypatch.setattr(llm, "client", lambda: fake)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert llm.chat([{"role": "user", "content": "hi"}])["text"] == "ok"
    assert len(calls) == 2


def test_other_413_raises(monkeypatch):
    fake, _ = _client([FakeErr(413, "Request too large: context length exceeded")])
    monkeypatch.setattr(llm, "client", lambda: fake)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(FakeErr):
        llm.chat([{"role": "user", "content": "hi"}])


def test_tpm_413_gives_up_after_two_waits(monkeypatch):
    errs = [FakeErr(413, "tokens per minute") for _ in range(3)]
    fake, calls = _client(errs)
    monkeypatch.setattr(llm, "client", lambda: fake)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(FakeErr):
        llm.chat([{"role": "user", "content": "hi"}])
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
