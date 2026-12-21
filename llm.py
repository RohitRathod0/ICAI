"""Thin OpenAI-compatible chat client for Groq and Gemini that records tokens and latency.

The provider follows from the model name: "gemini-*" / "gemma-*" go to Gemini's
OpenAI-compatible endpoint, everything else to Groq. Same chat() interface for both.

Rate limits:
  Groq   - 413 "tokens per minute": wait out the minute; 429 with retry-after > 120 s is the
           daily cap: raise. Groq counts prompt + max_tokens against TPM, so max_tokens is
           shrunk to fit (fit_max_tokens).
  Gemini - 429 RESOURCE_EXHAUSTED lists the violated quotas (per minute / per day) with their
           limit values: every one seen is logged to data/llm_limits.jsonl. A per-day quota
           raises DailyLimitError; a per-minute one waits for the server's retry delay.
           503 UNAVAILABLE (high demand) backs off and retries.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime

import config

_clients: dict[str, object] = {}
LIMITS_LOG = config.DATA_DIR / "llm_limits.jsonl"


class DailyLimitError(RuntimeError):
    """A per-day quota is used up: retrying today will not help."""


def provider_of(model: str) -> str:
    return "gemini" if model.startswith(("gemini", "gemma")) else "groq"


def client(provider: str = "groq"):
    if provider not in _clients:
        from openai import OpenAI

        if provider == "gemini":
            if not config.GEMINI_API_KEY:
                raise RuntimeError("No Gemini key: set GEMINI_API_KEY in .env")
            # max_retries=0: the SDK's silent retries would hide 429/503 from our handling
            _clients[provider] = OpenAI(api_key=config.GEMINI_API_KEY, base_url=config.GEMINI_BASE_URL,
                                        max_retries=0, timeout=300)
        else:
            if not config.LLM_API_KEY:
                raise RuntimeError("No LLM key: set GROQ_API_KEY (or LLM_API_KEY) in .env")
            _clients[provider] = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    return _clients[provider]


def _prompt_tokens(messages: list[dict]) -> int:
    import tiktoken
    enc = tiktoken.get_encoding(config.TOKENIZER)
    return sum(len(enc.encode(m.get("content") or "")) + 8 for m in messages)


def fit_max_tokens(messages: list[dict], max_tokens: int, model: str | None = None) -> int:
    """Groq counts prompt + max_tokens against the per-minute limit, so shrink max_tokens
    to keep the request under it (or under the model's context window, if smaller). Never
    below MIN_OUTPUT_TOKENS, or a quarter of the limit for small-limit models."""
    limit = config.GROQ_TOKEN_LIMITS.get(model, config.LLM_TPM_LIMIT)
    if not limit:
        return max_tokens
    room = limit - _prompt_tokens(messages) - config.TPM_MARGIN
    return max(min(config.MIN_OUTPUT_TOKENS, limit // 4), min(max_tokens, room))


# ---------------------------------------------------------------------------- Gemini errors
_LIMIT_LINE_RE = re.compile(r"Quota exceeded for metric: (?P<metric>[^,]+), limit: (?P<limit>\d+), "
                            r"model: (?P<model>[^,]+), description: (?P<desc>[^\n]*)")
_RETRY_IN_RE = re.compile(r"retry in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", re.I)


def _error_body(exc) -> dict:
    resp = getattr(exc, "response", None)
    try:
        body = resp.json() if resp is not None else {}
    except ValueError:
        return {}
    if isinstance(body, list):
        body = body[0] if body else {}
    return body.get("error", body) if isinstance(body, dict) else {}


def parse_gemini_quota(err: dict) -> list[dict]:
    """Violated quotas from a Gemini 429 body: [{metric, quota_id, limit, model, per}]."""
    msg = err.get("message", "")
    ids = [v.get("quotaId", "") for d in err.get("details", [])
           if d.get("@type", "").endswith("QuotaFailure") for v in d.get("violations", [])]
    out = []
    for i, m in enumerate(_LIMIT_LINE_RE.finditer(msg)):
        desc = m.group("desc")
        per = "day" if "per day" in desc else "minute" if "per minute" in desc else "?"
        out.append({"metric": m.group("metric").split("/")[-1], "quota_id": ids[i] if i < len(ids) else "",
                    "limit": int(m.group("limit")), "model": m.group("model").strip(), "per": per})
    return out


def _gemini_retry_delay(err: dict) -> float:
    for d in err.get("details", []):
        if d.get("@type", "").endswith("RetryInfo"):
            try:
                return float(str(d.get("retryDelay", "0")).rstrip("s"))
            except ValueError:
                pass
    m = _RETRY_IN_RE.search(err.get("message", ""))
    if m:
        h, mi, s = (float(x) if x else 0.0 for x in m.groups())
        return h * 3600 + mi * 60 + s
    return 0.0


def _log_limits(quotas: list[dict]) -> None:
    with LIMITS_LOG.open("a", encoding="utf-8") as f:
        for q in quotas:
            f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **q}) + "\n")
            print(f"[llm] gemini quota hit: {q['metric']} per {q['per']} limit={q['limit']} model={q['model']}")


def _handle_gemini_error(exc, attempt: int, retries: int) -> float:
    """Seconds to wait before retrying, or raise."""
    status = getattr(exc, "status_code", None)
    if status == 429:
        err = _error_body(exc)
        quotas = parse_gemini_quota(err)
        _log_limits(quotas)
        delay = _gemini_retry_delay(err)
        if any(q["per"] == "day" for q in quotas) or delay > 120:
            raise DailyLimitError(f"Gemini daily quota used up: {quotas}") from exc
        return min(max(delay, 5.0), 90.0)
    if status in (500, 502, 503, 504) or status is None:     # overload / transient / network
        return min(15.0 * 2 ** attempt, 120.0)
    raise exc


# ---------------------------------------------------------------------------- chat
def chat(messages: list[dict], model: str = config.LLM_MODEL, json_mode: bool = False,
         reasoning_effort: str = config.REASONING_EFFORT, max_tokens: int = 4096, retries: int = 6) -> dict:
    """Return {"text", "prompt_tokens", "completion_tokens", "seconds", "model", "provider",
    "finish_reason", "max_tokens"}."""
    provider = provider_of(model)
    if provider == "groq":
        max_tokens = fit_max_tokens(messages, max_tokens, model)
    kwargs = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if model.startswith("openai/gpt-oss") or provider == "gemini":
        kwargs["reasoning_effort"] = reasoning_effort
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    t0 = time.time()
    for attempt in range(retries):
        try:
            resp = client(provider).chat.completions.create(**kwargs)
            break
        except DailyLimitError:
            raise
        except Exception as exc:  # rate limits / transient errors: back off and retry
            if attempt == retries - 1:
                raise
            if provider == "gemini":
                wait = _handle_gemini_error(exc, attempt, retries)
                print(f"[llm] gemini {getattr(exc, 'status_code', type(exc).__name__)}: retrying in {wait:.0f}s")
                time.sleep(wait)
                continue
            status = getattr(exc, "status_code", None)
            # Groq returns 413 "tokens per minute" when this request plus the last minute's
            # usage passes the TPM limit; the same request succeeds once the minute has
            # passed, so wait it out (twice at most). Any other 413 is a real size error.
            tpm_413 = status == 413 and "tokens per minute" in str(exc) and attempt < 2
            if status == 413 and not tpm_413:
                raise
            if status in (400, 401, 403, 404, 422):     # same request fails again at temperature 0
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
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    total = getattr(usage, "total_tokens", 0) or 0
    if provider == "gemini" and total > prompt + completion:
        completion = total - prompt          # Gemini reports thinking tokens only in the total
    return {
        "finish_reason": finish,
        "max_tokens": max_tokens,
        "text": resp.choices[0].message.content or "",
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "seconds": round(time.time() - t0, 2),
        "model": model,
        "provider": provider,
    }
