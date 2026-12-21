"""Thin OpenAI-compatible chat client (Groq) that records tokens and latency per call."""
from __future__ import annotations

import time

import config

_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI

        if not config.LLM_API_KEY:
            raise RuntimeError("No LLM key: set GROQ_API_KEY (or LLM_API_KEY) in .env")
        _client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    return _client


def _prompt_tokens(messages: list[dict]) -> int:
    import tiktoken
    enc = tiktoken.get_encoding(config.TOKENIZER)
    return sum(len(enc.encode(m.get("content") or "")) + 8 for m in messages)


def fit_max_tokens(messages: list[dict], max_tokens: int) -> int:
    """Groq counts prompt + max_tokens against the per-minute limit, so shrink max_tokens
    to keep the request under it (never below MIN_OUTPUT_TOKENS)."""
    if not config.LLM_TPM_LIMIT:
        return max_tokens
    room = config.LLM_TPM_LIMIT - _prompt_tokens(messages) - config.TPM_MARGIN
    return max(config.MIN_OUTPUT_TOKENS, min(max_tokens, room))


def chat(messages: list[dict], model: str = config.LLM_MODEL, json_mode: bool = False,
         reasoning_effort: str = config.REASONING_EFFORT, max_tokens: int = 4096, retries: int = 6) -> dict:
    """Return {"text", "prompt_tokens", "completion_tokens", "seconds", "model", "finish_reason"}."""
    max_tokens = fit_max_tokens(messages, max_tokens)
    kwargs = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = reasoning_effort
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    t0 = time.time()
    for attempt in range(retries):
        try:
            resp = client().chat.completions.create(**kwargs)
            break
        except Exception as exc:  # rate limits / transient errors: back off and retry
            status = getattr(exc, "status_code", None)
            # Groq returns 413 "tokens per minute" when this request plus the last minute's
            # usage passes the TPM limit; the same request succeeds once the minute has
            # passed, so wait it out (twice at most). Any other 413 is a real size error.
            tpm_413 = status == 413 and "tokens per minute" in str(exc) and attempt < 2
            if attempt == retries - 1 or (status == 413 and not tpm_413):
                raise
            if tpm_413:
                print("[llm] 413 tokens-per-minute: waiting 65s for the window to clear")
                time.sleep(65)
                continue
            # Rate limits: honour Retry-After when the server sends it, else back off.
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            try:
                retry_after = float(headers.get("retry-after", 0))
            except ValueError:
                retry_after = 0.0
            if retry_after > 120:                         # daily cap: waiting won't help
                raise
            wait = min(retry_after or 10.0 * 2 ** attempt, 90.0)
            print(f"[llm] {type(exc).__name__}: retrying in {wait}s")
            time.sleep(wait)
    usage = resp.usage
    finish = getattr(resp.choices[0], "finish_reason", None)
    if finish == "length":
        print(f"[llm] output cut at max_tokens={max_tokens} ({model})")
    return {
        "finish_reason": finish,
        "max_tokens": max_tokens,
        "text": resp.choices[0].message.content or "",
        "prompt_tokens": getattr(usage, "prompt_tokens", 0),
        "completion_tokens": getattr(usage, "completion_tokens", 0),
        "seconds": round(time.time() - t0, 2),
        "model": model,
    }
