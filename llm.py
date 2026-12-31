"""Thin OpenAI-compatible chat client for Groq, Gemini and OpenRouter that records tokens,
latency and (OpenRouter) cost.

The provider follows from the model name: "nvidia/*" (and config.NVIDIA_OTHER_MODELS) go to
NVIDIA's API catalog, paced NVIDIA_MIN_INTERVAL apart; "mistral-*" / "ministral-*" / "magistral-*" go to
Mistral (calls paced MISTRAL_MIN_INTERVAL apart for its per-second limit); "or:<model>" goes to OpenRouter pinned to the host
in config.OPENROUTER_HOSTS with fallbacks disabled; "gemini-*" / "gemma-*" go to Gemini's
OpenAI-compatible endpoint; everything else to Groq. Same chat() interface for all.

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
import os
import re
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import config

_clients: dict[str, object] = {}
LIMITS_LOG = config.DATA_DIR / "llm_limits.jsonl"


class DailyLimitError(RuntimeError):
    """A per-day quota is used up: retrying today will not help."""


class ProviderRefused(RuntimeError):
    """The guard in chat(): this provider is not switched on for this role."""


COST_USD = 0.0          # running OpenRouter cost of this process (eval.py reads it per question)


class HaikuStop(DailyLimitError):
    """Haiku run must stop: spend cap, prompt too large, cut-off reply, refusal, API error or a
    non-Haiku Claude model. A DailyLimitError, so every broad handler re-raises it."""


def provider_of(model: str) -> str:
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith("or:"):
        return "openrouter"
    if model.startswith("nvidia/") or model in config.NVIDIA_OTHER_MODELS:
        return "nvidia"
    if model.startswith(("mistral-", "ministral-", "magistral-")):
        return "mistral"
    return "gemini" if model.startswith(("gemini", "gemma")) else "groq"


def upstream_host(model: str) -> str | None:
    """The pinned OpenRouter host for an "or:" model, else None."""
    if not model.startswith("or:"):
        return None
    name = model[3:]
    if name not in config.OPENROUTER_HOSTS:
        raise RuntimeError(f"No pinned OpenRouter host for {name}: add it to config.OPENROUTER_HOSTS")
    return config.OPENROUTER_HOSTS[name]


def client(provider: str = "groq"):
    if provider not in _clients:
        from openai import OpenAI

        if provider == "nvidia":
            if not config.NVIDIA_API_KEY:
                raise RuntimeError("No NVIDIA key: set NVIDIA_API_KEY in .env")
            _clients[provider] = OpenAI(api_key=config.NVIDIA_API_KEY, base_url=config.NVIDIA_BASE_URL,
                                        max_retries=0, timeout=config.NVIDIA_TIMEOUT_S)
        elif provider == "mistral":
            if not config.MISTRAL_API_KEY:
                raise RuntimeError("No Mistral key: set MISTRAL_API_KEY in .env")
            _clients[provider] = OpenAI(api_key=config.MISTRAL_API_KEY, base_url=config.MISTRAL_BASE_URL,
                                        max_retries=0, timeout=300)
        elif provider == "openrouter":
            if not config.OPENROUTER_API_KEY:
                raise RuntimeError("No OpenRouter key: set OPENROUTER_API_KEY in .env")
            _clients[provider] = OpenAI(api_key=config.OPENROUTER_API_KEY, base_url=config.OPENROUTER_BASE_URL,
                                        max_retries=0, timeout=300)
        elif provider == "gemini":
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


# --------------------------------------------------------------------------- Mistral
_last_call: dict[str, float] = {}
_pace_lock = threading.Lock()


def _pace(provider: str) -> None:
    """Keep this process's calls to a provider MISTRAL_/NVIDIA_MIN_INTERVAL apart, also when
    several threads call at once (wide.py's map step)."""
    gap = config.MISTRAL_MIN_INTERVAL if provider == "mistral" else config.NVIDIA_MIN_INTERVAL
    with _pace_lock:
        wait = _last_call.get(provider, 0.0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[provider] = time.time()


def _handle_nvidia_error(exc, attempt: int) -> float:
    """Seconds to wait before retrying, or raise. 402/403 = credits used up or no access;
    404/410 = model unknown or end-of-life: none is helped by waiting. Every 429 is logged
    (status, retry-after, body) so the real limit can be read off it."""
    status = getattr(exc, "status_code", None)
    if status in (402, 403):
        raise DailyLimitError(f"NVIDIA {status} (credits or access): {str(exc)[:200]}") from exc
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    if status == 429:
        _append_limit_log({"provider": "nvidia", "status": 429, "retry_after": headers.get("retry-after"),
                           "headers": {k: v for k, v in headers.items() if "limit" in k.lower() or "remaining" in k.lower()},
                           "body": str(exc)[:500]})
        if "credit" in str(exc).lower():
            raise DailyLimitError(f"NVIDIA credits used up: {str(exc)[:200]}") from exc
        try:
            retry_after = float(headers.get("retry-after", 0))
        except ValueError:
            retry_after = 0.0
        return min(retry_after or 5.0 * 2 ** attempt, 120.0)
    if status in (408, 500, 502, 503, 504) or status is None:
        return min(5.0 * 2 ** attempt, 120.0)
    raise exc


def _append_limit_log(rec: dict) -> None:
    rec = {"time": datetime.now().isoformat(timespec="seconds"), **rec}
    with LIMITS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _handle_mistral_error(exc, attempt: int) -> float:
    """Seconds to wait before retrying, or raise. 402 (no API plan / budget) and 403 (model
    not in this tier) are account settings: waiting won't help. A 429 that names the
    monthly token limit is the monthly cap: stop."""
    status = getattr(exc, "status_code", None)
    if status in (402, 403):
        raise DailyLimitError(f"Mistral {status}: {str(exc)[:200]}") from exc
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    if status == 429:
        if headers.get("x-ratelimit-remaining-tokens-month") == "0":
            raise DailyLimitError(f"Mistral monthly token limit used up: {str(exc)[:200]}") from exc
        try:
            retry_after = float(headers.get("retry-after", 0))
        except ValueError:
            retry_after = 0.0
        return min(retry_after or 2.0 * 2 ** attempt, 90.0)
    if status in (500, 502, 503, 504) or status is None:
        return min(5.0 * 2 ** attempt, 90.0)
    raise exc


# ------------------------------------------------------------------------ OpenRouter errors
def _handle_openrouter_error(exc, attempt: int) -> float:
    """Seconds to wait before retrying, or raise. 402 = out of credits; 404 with fallbacks
    off = the pinned host can't serve the request: neither is helped by waiting."""
    status = getattr(exc, "status_code", None)
    if status == 402:
        raise DailyLimitError(f"OpenRouter: out of credits ({str(exc)[:200]})") from exc
    if status == 429 or status in (408, 500, 502, 503, 504) or status is None:
        headers = getattr(getattr(exc, "response", None), "headers", None) or {}
        try:
            retry_after = float(headers.get("retry-after", 0))
        except ValueError:
            retry_after = 0.0
        return min(retry_after or 5.0 * 2 ** attempt, 120.0)
    raise exc


# ---------------------------------------------------------------------------- Gemini: quota count and errors
_usage_lock = threading.Lock()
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


def _pacific_now() -> datetime:
    return datetime.now(ZoneInfo("America/Los_Angeles"))


def _gemini_usage(path=None) -> dict[str, int]:
    """Calls per model today; empty after midnight Pacific time, when Google resets the free quota."""
    try:
        rec = json.loads((path or config.GEMINI_USAGE).read_text(encoding="utf-8"))
        return dict(rec["calls"]) if rec.get("day") == _pacific_now().date().isoformat() else {}
    except (FileNotFoundError, ValueError, KeyError):
        return {}


def _count_gemini_call(model: str, used_up: bool = False) -> None:
    """Add one request (a failed one counts against the quota too), or mark the day as used up."""
    with _usage_lock:
        calls = _gemini_usage()
        n = calls.get(model, 0)
        calls[model] = max(n, config.GEMINI_DAILY_LIMIT) if used_up else n + 1
        config.GEMINI_USAGE.parent.mkdir(parents=True, exist_ok=True)
        config.GEMINI_USAGE.write_text(json.dumps({"day": _pacific_now().date().isoformat(), "calls": calls}),
                                       encoding="utf-8")


def gemini_quota(model: str) -> dict:
    """{model, used, limit, resets_at}: this project's own count for today. Calls made elsewhere with the
    same key are not in it until Google says the day is used up. The other copy of the app is counted in."""
    used = _gemini_usage().get(model, 0)
    if config.OTHER_COUNTERS_DIR:
        used += _gemini_usage(config.OTHER_COUNTERS_DIR / config.GEMINI_USAGE.name).get(model, 0)
    limit = config.GEMINI_DAILY_LIMIT
    midnight = (_pacific_now() + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return {"model": model, "used": min(used, limit) if limit else used, "limit": limit,
            "resets_at": midnight.isoformat()}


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


# ---------------------------------------------------------------------------- Anthropic (Haiku)
_ledger_lock = threading.Lock()
_ALLOWED_EFFORT = ("low", "medium", "high")     # thinking "disabled" is allowed only at high or below


def haiku_spent() -> float:
    """Total USD spent on Haiku so far: this copy of the app plus the other one (laptop / Space)."""
    return _own_spent() + _other_spent()


def _other_spent() -> float:
    """What the other copy has spent. Unreadable: no Haiku calls, or the two together could pass the cap."""
    if config.OTHER_COUNTERS_DIR is None:
        return 0.0
    path = config.OTHER_COUNTERS_DIR / config.HAIKU_LEDGER.name
    try:
        return float(json.loads(path.read_text(encoding="utf-8"))["usd"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HaikuStop(f"Cannot read what the other copy of the app has spent ({path}): no Haiku calls until it "
                        "can be read") from exc


def _own_spent() -> float:
    """USD spent by this copy, over every process and restart (the ledger file). A missing or
    damaged ledger is read back from the call log, never taken as 0: that would lift the spend cap."""
    try:
        return float(json.loads(config.HAIKU_LEDGER.read_text(encoding="utf-8"))["usd"])
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    try:
        lines = config.HAIKU_CALL_LOG.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    for line in reversed(lines):
        try:
            return float(json.loads(line)["total_usd"])
        except (ValueError, KeyError, TypeError):
            continue                                    # a half-written last line
    if config.HAIKU_LEDGER.exists() or lines:
        raise HaikuStop(f"Cannot read the spend so far from {config.HAIKU_LEDGER.name}: no Haiku calls until it is repaired")
    return 0.0


def haiku_cost(usage) -> float:
    """USD of one response from its usage block (cache writes 1.25x, reads 0.1x input)."""
    g = lambda k: getattr(usage, k, 0) or 0                       # noqa: E731
    cache_w, cache_r = g("cache_creation_input_tokens"), g("cache_read_input_tokens")
    inp = g("input_tokens") + cache_w + cache_r
    factor = config.HAIKU_LONG_PRICE_FACTOR if inp > config.HAIKU_MAX_PROMPT_TOKENS else 1
    return factor * ((g("input_tokens") + 1.25 * cache_w + 0.1 * cache_r) * config.HAIKU_PRICE_IN
                     + g("output_tokens") * config.HAIKU_PRICE_OUT)


def _record_haiku(rec: dict, usd: float) -> float:
    """Add one call's cost to this copy's ledger and call log; returns the new total over both copies."""
    with _ledger_lock:
        total = _own_spent() + usd
        led = {"usd": round(total, 6), "updated": datetime.now().isoformat(timespec="seconds")}
        tmp = config.HAIKU_LEDGER.with_suffix(".tmp")            # replaced in one step: a crash cannot leave half a file
        tmp.write_text(json.dumps(led), encoding="utf-8")
        os.replace(tmp, config.HAIKU_LEDGER)
        with config.HAIKU_CALL_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": led["updated"], **rec, "usd": round(usd, 6),
                                "total_usd": led["usd"]}) + "\n")
    global COST_USD
    COST_USD += usd
    return total + _other_spent()


def extract_json(text: str) -> str:
    """The JSON object of a reply: code fences stripped, first '{' to last '}'."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    i, j = t.find("{"), t.rfind("}")
    return t[i:j + 1] if i != -1 and j > i else t


def _haiku_client():
    if "anthropic" not in _clients:
        import anthropic
        if not config.ANTHROPIC_API_KEY:
            raise HaikuStop("No Anthropic key: set ANTHROPIC_API_KEY in .env")
        # max_retries=0: any API error stops the run (no silent retries, no other model)
        _clients["anthropic"] = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY, max_retries=0,
                                                    timeout=300)
    return _clients["anthropic"]


def _haiku_once(system: str, msgs: list[dict], max_tokens: int, effort: str, role: str,
                est_tokens: int, thinking: bool = False, json_schema: dict | None = None):
    worst = est_tokens * config.HAIKU_PRICE_IN + max_tokens * config.HAIKU_PRICE_OUT
    spent = haiku_spent()
    if spent + worst >= config.HAIKU_SPEND_CAP_USD:
        raise HaikuStop(f"Haiku spend cap: ${spent:.4f} spent, this call could reach "
                        f"${spent + worst:.4f} >= ${config.HAIKU_SPEND_CAP_USD:.2f}")
    kwargs = {"model": config.HAIKU_MODEL, "max_tokens": max_tokens, "messages": msgs,
              "thinking": {"type": "adaptive" if thinking else "disabled"}, "output_config": {"effort": effort}}
    if json_schema:
        kwargs["output_config"]["format"] = {"type": "json_schema", "schema": json_schema}
    if system:
        kwargs["system"] = system
    try:
        resp = _haiku_client().messages.create(**kwargs)
    except HaikuStop:
        raise
    except Exception as exc:
        raise HaikuStop(f"Haiku API error ({role}): {type(exc).__name__}: {str(exc)[:300]}") from exc
    usd = haiku_cost(resp.usage)
    total = _record_haiku({"role": role, "model": getattr(resp, "model", None), "max_tokens": max_tokens,
                           "effort": effort, "thinking": thinking, "input_tokens": resp.usage.input_tokens,
                           "output_tokens": resp.usage.output_tokens, "est_input": est_tokens,
                           "stop_reason": resp.stop_reason}, usd)
    if resp.usage.input_tokens > config.HAIKU_MAX_PROMPT_TOKENS:
        raise HaikuStop(f"Haiku prompt was {resp.usage.input_tokens} tokens (> 100K, 5x price)")
    if total >= config.HAIKU_SPEND_CAP_USD:
        raise HaikuStop(f"Haiku spend cap reached: ${total:.4f}")
    return resp


def _chat_haiku(messages: list[dict], model: str, json_mode: bool, effort: str, role: str | None,
                json_schema: dict | None = None) -> dict:
    if model != config.HAIKU_MODEL:
        raise HaikuStop(f"Refusing Claude model {model}: only {config.HAIKU_MODEL} is allowed")
    if role not in config.HAIKU_ROLE_MAX_TOKENS:
        raise HaikuStop(f"Haiku call without a known role ({role!r}): no max_tokens for it")
    if effort not in _ALLOWED_EFFORT:
        raise HaikuStop(f"Haiku effort {effort!r} not allowed with thinking disabled")
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
    est = int(_prompt_tokens(messages) * config.HAIKU_PROMPT_EST_FACTOR)
    if est > config.HAIKU_MAX_PROMPT_TOKENS:
        raise HaikuStop(f"Haiku prompt estimate {est} tokens > {config.HAIKU_MAX_PROMPT_TOKENS} ({role})")
    thinking = role == "answer" and config.HAIKU_ANSWER_THINKING       # every other role: off
    if thinking:
        effort = config.HAIKU_THINKING_EFFORT
    max_tokens = config.HAIKU_THINKING_ANSWER_MAX_TOKENS if thinking else config.HAIKU_ROLE_MAX_TOKENS[role]
    retry_tokens = config.HAIKU_THINKING_RETRY_MAX_TOKENS if thinking else config.HAIKU_RETRY_MAX_TOKENS
    t0 = time.time()
    resp = _haiku_once(system, msgs, max_tokens, effort, role, est, thinking, json_schema)
    _haiku_refusal_check(resp, role)
    prompt, completion, retried = resp.usage.input_tokens, resp.usage.output_tokens, False

    def again(cap):
        nonlocal resp, prompt, completion, max_tokens, retried
        max_tokens, retried = cap, True
        resp = _haiku_once(system, msgs, max_tokens, effort, role, est, thinking, json_schema)
        _haiku_refusal_check(resp, role)
        prompt += resp.usage.input_tokens
        completion += resp.usage.output_tokens

    out = {"cost_usd": None, "host": None, "finish_reason": "stop", "provider": "anthropic", "model": model,
           "thinking": thinking, "truncated": False, "json_failed": False}
    if role in config.HAIKU_JSON_ROLES and json_mode:
        # cut-off or malformed JSON: once more at 2x the cap; a second failure returns empty text
        # with json_failed=True and the caller falls back (planner: bare question; sufficiency:
        # covered; router: non-wide; judge: score missing). Never a stop.
        if not _json_ok(resp):
            why = "cut" if resp.stop_reason == "max_tokens" else "malformed JSON"
            print(f"[llm] haiku {role} {why} at {max_tokens}: retrying once at {2 * max_tokens}")
            again(2 * max_tokens)
            if not _json_ok(resp):
                print(f"[llm] haiku {role} failed again at {max_tokens}: caller falls back")
                out["json_failed"] = True
    else:
        if resp.stop_reason == "max_tokens" and role in config.HAIKU_RETRY_ROLES:
            print(f"[llm] haiku {role} cut at {max_tokens}: retrying once at {retry_tokens}")
            again(retry_tokens)
        out["truncated"] = (resp.stop_reason == "max_tokens" and retried
                            and role in config.HAIKU_KEEP_TRUNCATED_ROLES)
        if out["truncated"]:
            print(f"[llm] haiku {role} still cut at {max_tokens} after the retry: kept as truncated")
        elif resp.stop_reason == "max_tokens":
            raise HaikuStop(f"Haiku {role} reply cut at max_tokens={max_tokens}"
                            + (" (after the retry)" if retried else ""))
        elif resp.stop_reason not in ("end_turn", "stop_sequence"):
            raise HaikuStop(f"Haiku stop_reason {resp.stop_reason!r} ({role})")
    text = "" if out["json_failed"] else _haiku_text(resp)
    out.update({"max_tokens": max_tokens, "text": extract_json(text) if json_mode else text,
                "prompt_tokens": prompt, "completion_tokens": completion,
                "seconds": round(time.time() - t0, 2), "retried_cut": retried})
    return out


# ---------------------------------------------------------------------------- Sonnet (one batch test)
def _sonnet_params(messages: list[dict], effort: str) -> dict:
    if not config.ALLOW_SONNET_BATCH:
        raise HaikuStop(f"Refusing Claude model {config.SONNET_MODEL}: only {config.HAIKU_MODEL} is allowed "
                        "(ALLOW_SONNET_BATCH is off)")
    # Sonnet 5.5 rejects thinking "disabled"; "between_tools" is its off setting (no thinking before the reply)
    return {"model": config.SONNET_MODEL, "system": "\n\n".join(m["content"] for m in messages if m["role"] == "system"),
            "messages": [m for m in messages if m["role"] != "system"],
            "thinking": {"type": "between_tools"}, "output_config": {"effort": effort}}


def sonnet_count(messages: list[dict], effort: str) -> int:
    """Exact input tokens of one request (count_tokens: free)."""
    return _haiku_client().messages.count_tokens(**_sonnet_params(messages, effort)).input_tokens


def sonnet_batch_cost(input_tokens: int, output_tokens: int) -> float:
    return input_tokens * config.SONNET_BATCH_PRICE_IN + output_tokens * config.SONNET_BATCH_PRICE_OUT


def sonnet_batch_submit(requests: dict[str, list[dict]], effort: str, worst_usd: float, reserve_usd: float) -> str:
    """Submit one batch {custom_id: messages}; returns its id. worst_usd goes into the ledger first, so no
    other process can spend it; sonnet_batch_settle corrects it to the real cost. reserve_usd: for the judge."""
    params = [{"custom_id": k, "params": {**_sonnet_params(m, effort), "max_tokens": config.SONNET_BATCH_MAX_TOKENS}}
              for k, m in requests.items()]
    spent = haiku_spent()
    if spent + worst_usd + reserve_usd > config.HAIKU_SPEND_CAP_USD:
        raise HaikuStop(f"Spend cap: ${spent:.4f} spent + ${worst_usd:.4f} batch + ${reserve_usd:.4f} judge "
                        f"> ${config.HAIKU_SPEND_CAP_USD:.2f}")
    _record_haiku({"role": "answer-batch-reserved", "model": config.SONNET_MODEL}, worst_usd)
    return _haiku_client().messages.batches.create(requests=params).id


def sonnet_batch_settle(reserved_usd: float, input_tokens: int, output_tokens: int) -> float:
    """Replace the reserved cost by the real one from the usage blocks; returns the real cost."""
    usd = sonnet_batch_cost(input_tokens, output_tokens)
    _record_haiku({"role": "answer-batch-settled", "model": config.SONNET_MODEL, "input_tokens": input_tokens,
                   "output_tokens": output_tokens, "reserved_usd": round(reserved_usd, 6)}, usd - reserved_usd)
    return usd


def _haiku_text(resp) -> str:
    return "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")


def _haiku_refusal_check(resp, role: str) -> None:
    if resp.stop_reason == "refusal":
        raise HaikuStop(f"Haiku refused ({role}): {getattr(resp, 'stop_details', None)}")


def _json_ok(resp) -> bool:
    """A JSON-role reply is usable: it ended normally and its JSON object parses."""
    if resp.stop_reason not in ("end_turn", "stop_sequence"):
        return False
    try:
        json.loads(extract_json(_haiku_text(resp)))
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------- fallback (the app only)
FALLBACK_PROVIDERS = ("gemini", "nvidia")       # the optional answer models


class NoAnswer(RuntimeError):
    """The optional answer model replied, but with no text or a cut-off answer."""


def fallback_reason(exc: Exception) -> str:
    """Why Haiku answers instead: "limit", "timeout", "unavailable", "key", "not_enabled", "no_answer" or
    "error" (anything else)."""
    status, name, msg = getattr(exc, "status_code", None), type(exc).__name__, str(exc)
    if isinstance(exc, ProviderRefused):
        return "not_enabled"
    if isinstance(exc, NoAnswer):
        return "no_answer"
    if isinstance(exc, DailyLimitError) or status == 429:
        return "limit"
    if name == "APITimeoutError" or status in (408, 504):
        return "timeout"
    if status in (500, 502, 503) or name == "APIConnectionError":
        return "unavailable"
    if status in (401, 403) or re.search(r"No \w+ key|API key", msg):      # Google sends 400 for a bad key
        return "key"
    return "error"


def _retry_gemini(exc: Exception, model: str) -> bool:
    """503 only, and only while fewer than GEMINI_RETRY_BELOW of today's calls are used (the failed one included)."""
    if provider_of(model) != "gemini" or getattr(exc, "status_code", None) != 503:
        return False
    q = gemini_quota(model)
    return not q["limit"] or q["used"] < config.GEMINI_RETRY_BELOW


def with_haiku_fallback(call, model: str, on_fallback=None):
    """call(model, **chat_kwargs), and call(HAIKU_MODEL) if an optional answer model fails in any way:
    limit, error, no reply within APP_ANSWER_TIMEOUT_S, empty or cut-off answer. Only when on_fallback is
    given (the app passes it): evaluation runs leave it None, so a run never mixes models. The optional
    model gets one try, plus one more after a Gemini 503 while enough of the day's calls are left.
    on_fallback({"from", "to", "reason"}) is called before Haiku starts."""
    if on_fallback is None or provider_of(model) not in FALLBACK_PROVIDERS:
        return call(model)
    try:
        try:
            out = call(model, retries=1, timeout=config.APP_ANSWER_TIMEOUT_S)
        except Exception as exc:
            if not _retry_gemini(exc, model):
                raise
            print(f"[llm] {model}: 503, one more try in {config.GEMINI_RETRY_WAIT_S} s")
            time.sleep(config.GEMINI_RETRY_WAIT_S)
            out = call(model, retries=1, timeout=config.APP_ANSWER_TIMEOUT_S)
        resp = out.get("llm") or out.get("resp") or {}
        if not (resp.get("text") or "").strip() or resp.get("finish_reason") not in ("stop", None):
            raise NoAnswer(f"finish_reason {resp.get('finish_reason')!r}, {len(resp.get('text') or '')} characters")
        return out
    except Exception as exc:
        reason = fallback_reason(exc)
        print(f"[llm] {model}: {reason} ({type(exc).__name__}: {str(exc)[:200]}); {config.HAIKU_MODEL} answers instead")
        on_fallback({"from": model, "to": config.HAIKU_MODEL, "reason": reason})
    return call(config.HAIKU_MODEL)


# ---------------------------------------------------------------------------- chat
def chat(messages: list[dict], model: str = config.LLM_MODEL, json_mode: bool = False,
         reasoning_effort: str = config.REASONING_EFFORT, max_tokens: int = 4096, retries: int = 6,
         token_floor: bool = True, role: str | None = None,
         json_schema: dict | None = None, timeout: float | None = None) -> dict:
    """Return {"text", "prompt_tokens", "completion_tokens", "seconds", "model", "provider",
    "finish_reason", "max_tokens"}. token_floor=False skips the NVIDIA output floor, for small
    fixed-size replies (the router) whose caller handles a cut reply. role names the call
    (answer, reduce, plan, sufficiency, judge, router, map): Haiku takes its max_tokens from it;
    other providers ignore it. json_schema: Haiku must reply in this shape (structured outputs);
    other providers ignore it. timeout: seconds to wait for this reply instead of the client's own
    limit (not for Haiku)."""
    provider = provider_of(model)
    if provider == "anthropic":
        return _chat_haiku(messages, model, json_mode, reasoning_effort, role, json_schema)
    allowed = {"gemini": config.ALLOW_GEMINI_ANSWER, "nvidia": config.ALLOW_NVIDIA_ANSWER}
    if provider in allowed and not (allowed[provider] and role == "answer"):
        raise ProviderRefused(f"Refusing {provider} model {model} for role {role!r}: allowed only for answers "
                           f"with ALLOW_{provider.upper()}_ANSWER=1")
    if provider == "groq":
        max_tokens = fit_max_tokens(messages, max_tokens, model)
    if provider == "nvidia" and token_floor:
        max_tokens = max(max_tokens, config.NVIDIA_MIN_MAX_TOKENS)
    if provider == "gemini":
        max_tokens = max(max_tokens, config.GEMINI_MIN_MAX_TOKENS)
    host = upstream_host(model)
    kwargs = {"model": model[3:] if host else model, "messages": messages, "temperature": 0,
              "max_tokens": max_tokens}
    if host:
        # One pinned host, no fallback; require_parameters: the host must honour json_mode
        # and reasoning rather than silently drop them. usage.include returns the cost.
        kwargs["extra_body"] = {"provider": {"order": [host], "allow_fallbacks": False,
                                             "require_parameters": True},
                                "reasoning": {"effort": reasoning_effort},
                                "usage": {"include": True}}
    elif model.startswith("openai/gpt-oss") or provider in ("gemini", "nvidia"):
        kwargs["reasoning_effort"] = reasoning_effort
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    t0 = time.time()
    for attempt in range(retries):
        try:
            if provider in ("mistral", "nvidia"):
                _pace(provider)
            t_call = time.time()
            api = client(provider)
            if timeout:
                api = api.with_options(timeout=timeout)
            if provider == "gemini":
                _count_gemini_call(model)
            resp = api.chat.completions.create(**kwargs)
            break
        except DailyLimitError:
            raise
        except Exception as exc:  # rate limits / transient errors: back off and retry
            if provider == "gemini" and getattr(exc, "status_code", None) == 429 and any(
                    q["per"] == "day" for q in parse_gemini_quota(_error_body(exc))):
                _count_gemini_call(model, used_up=True)
            if attempt == retries - 1:
                raise
            if provider == "nvidia":
                wait = _handle_nvidia_error(exc, attempt)
                print(f"[llm] nvidia {getattr(exc, 'status_code', type(exc).__name__)}: retrying in {wait:.0f}s")
                time.sleep(wait)
                continue
            if provider == "mistral":
                wait = _handle_mistral_error(exc, attempt)
                print(f"[llm] mistral {getattr(exc, 'status_code', type(exc).__name__)}: retrying in {wait:.0f}s")
                time.sleep(wait)
                continue
            if provider == "openrouter":
                wait = _handle_openrouter_error(exc, attempt)
                print(f"[llm] openrouter {getattr(exc, 'status_code', type(exc).__name__)}: retrying in {wait:.0f}s")
                time.sleep(wait)
                continue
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
    cost, served_by = None, None
    if host:
        global COST_USD
        cost = float(getattr(usage, "cost", None) or (getattr(usage, "model_extra", None) or {}).get("cost") or 0)
        COST_USD += cost
        served_by = getattr(resp, "provider", None) or (getattr(resp, "model_extra", None) or {}).get("provider")
        if served_by and served_by.split("/")[0].lower() != host.split("/")[0].lower():
            raise RuntimeError(f"OpenRouter served {model} from {served_by}, not the pinned {host}")
    return {
        "cost_usd": cost,
        "host": served_by or host,
        "finish_reason": finish,
        "max_tokens": max_tokens,
        "text": resp.choices[0].message.content or "",
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "seconds": round(time.time() - t0, 2),
        "call_seconds": round(time.time() - t_call, 2),      # the successful call alone, no retry waits
        "attempts": attempt + 1,
        "served_model": getattr(resp, "model", None),        # retired Gemini names are routed to other models
        "model": model,
        "provider": provider,
    }
