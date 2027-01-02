"""The laptop's side of the shared counters (see config.COUNTERS_DIR).

The laptop and the Hugging Face Space spend from the same Anthropic and Gemini keys. Each writes only its own
files, <bucket>/laptop/ and <bucket>/space/, so neither can overwrite the other. The Space has the bucket
mounted; the laptop calls sync() before and after each question. Needs COUNTERS_BUCKET and HF_TOKEN.

    python counters.py          # sync once and print both totals (run it after an evaluation on the laptop)
"""
from __future__ import annotations

import os

import config

FILES = (config.HAIKU_LEDGER.name, config.GEMINI_USAGE.name)
_api = None


def sync() -> bool:
    """Upload this laptop's counters and fetch the Space's. A failure is printed, not raised: the last fetched
    copy stays in use, and without any copy llm.haiku_spent() refuses to go on."""
    global _api
    if config.ON_SPACE or not config.COUNTERS_BUCKET:
        return False
    try:
        if _api is None:
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            from huggingface_hub import HfApi
            _api = HfApi(token=os.environ.get("HF_TOKEN"))
        own = [config.COUNTERS_DIR / f for f in FILES]
        _api.batch_bucket_files(config.COUNTERS_BUCKET, add=[(p, f"laptop/{p.name}") for p in own if p.exists()])
        config.OTHER_COUNTERS_DIR.mkdir(parents=True, exist_ok=True)
        _api.download_bucket_files(config.COUNTERS_BUCKET,
                                   [(f"space/{f}", config.OTHER_COUNTERS_DIR / f"{f}.new") for f in FILES])
        for f in FILES:               # in one step: another run on this laptop may be reading the file now
            new = config.OTHER_COUNTERS_DIR / f"{f}.new"
            if new.exists():
                os.replace(new, config.OTHER_COUNTERS_DIR / f)
        return True
    except Exception as exc:          # the hub is down or the token is wrong: say so and keep the last copy
        print(f"[counters] not synced with {config.COUNTERS_BUCKET}: {type(exc).__name__}: {str(exc)[:200]}")
        return False


if __name__ == "__main__":
    import llm

    ok = sync()
    print(f"synced: {ok}; laptop ${llm._own_spent():.4f} + Space ${llm._other_spent():.4f} "
          f"= ${llm.haiku_spent():.4f} of ${config.HAIKU_SPEND_CAP_USD:.2f}")
    print(llm.gemini_quota(config.APP_ANSWER_MODEL))
