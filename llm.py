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


def chat(messages: list[dict], model: str = config.LLM_MODEL, json_mode: bool = False,
         reasoning_effort: str = "medium", max_tokens: int = 4096, retries: int = 6) -> dict:
    """Return {"text", "prompt_tokens", "completion_tokens", "seconds", "model"}."""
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
            if attempt == retries - 1:
                raise
            # Rate limits: honour Retry-After when the server sends it, else back off.
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            try:
                wait = min(90.0, float(headers.get("retry-after", 0))) or 10.0 * 2 ** attempt
            except ValueError:
                wait = 10.0 * 2 ** attempt
            wait = min(wait, 90.0)
            print(f"[llm] {type(exc).__name__}: retrying in {wait}s")
            time.sleep(wait)
    usage = resp.usage
    return {
        "text": resp.choices[0].message.content or "",
        "prompt_tokens": getattr(usage, "prompt_tokens", 0),
        "completion_tokens": getattr(usage, "completion_tokens", 0),
        "seconds": round(time.time() - t0, 2),
        "model": model,
    }
