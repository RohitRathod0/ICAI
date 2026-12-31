"""Check the page in a real browser and take the demo screenshots: no model, no network, no API key.

Starts the real app on a free port with a fake retriever and a fake LLM (invented sample text, not
ICAI text), drives static/index.html with Playwright and saves PNGs in docs/screenshots/. It also
fails on: browser errors, sideways scrolling, a request to another host, dead citation chips, a wrong
"copy answer" text, or a missing fallback notice / error card.

Usage (needs Google Chrome; for Playwright's own browser: playwright install chromium, --channel chromium):
    python ui_screenshots.py [--out docs/screenshots] [--channel chrome]
"""
from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from pathlib import Path

import uvicorn

import app as app_mod
import config
import llm
import refs

QUESTION = ("How is goodwill treated after an amalgamation under AS 14 and after a business combination "
            "under Ind AS 103? Work out the yearly charge on goodwill of Rs. 50 lakh.")
CODE = "demo-code"
DESKTOP, MOBILE = {"width": 1280, "height": 800}, {"width": 390, "height": 844}


def _chunk(cid, level, subject, chapter, unit, para, text):
    return {"chunk_id": cid, "doc_id": cid.split("#")[0], "level": level, "subject": subject, "part": "",
            "doc_type": "study_material", "chapter": chapter, "unit": unit, "para_no": para, "labels": [],
            "page_start": 1, "exam_session": "", "framework": None, "heading_path": [], "text": text}


CHUNKS = {c["chunk_id"]: c for c in (
    _chunk("sample-aa-ch05#01", "CA Inter", "Advanced Accounting", "5", "", "3.1",
           "Sample text for the demo. AS 14: goodwill that arises on an amalgamation in the nature of purchase is written "
           "off to income on a systematic basis over its useful life. The period should not be longer than five "
           "years unless a longer one can be justified."),
    _chunk("sample-fr-ch13#02", "CA Final", "Financial Reporting", "13", "2", "5.5",
           "Sample text for the demo. Ind AS 103: goodwill recognised in a business combination is not amortised. It is "
           "allocated to cash-generating units and tested for impairment every year, and more often when there is "
           "a sign that it may be impaired."),
    _chunk("sample-fr-ch07#04", "CA Final", "Financial Reporting", "7", "3", "2.4",
           "Sample text for the demo. An impairment loss recognised for goodwill is not reversed in a later period."),
)}

ANSWER = """**The two frameworks differ: AS 14 writes goodwill off over time, while Ind AS 103 keeps it and tests it for impairment.**

| Point | AS 14 | Ind AS 103 |
|---|---|---|
| Yearly treatment | Written off over its useful life, normally up to 5 years [1] | Not amortised [2] |
| Impairment | Reviewed with other assets | Tested at least once a year [2] |
| Reversal of a loss | Follows the general rule | Never reversed for goodwill [3] |

### Yearly charge on Rs. 50 lakh

1. Under AS 14, spread the goodwill over five years [1]:
   - Rs. 50 lakh / 5 = **Rs. 10 lakh a year**
   - Share of the goodwill: $\\frac{10}{50} \\times 100 = \\mathbf{20\\%}$
2. Under Ind AS 103 there is no yearly charge. A loss is booked only if the impairment test shows one [2].

### Conclusion

Profit falls by Rs. 10 lakh a year under AS 14. Under Ind AS 103 it changes only in a year with an impairment loss, and that loss stays [3]."""

SUBS = [{"query": "Goodwill on amalgamation under AS 14", "level": "CA Inter", "subjects": ["Advanced Accounting"], "framework": "AS"},
        {"query": "Goodwill in a business combination under Ind AS 103", "level": "CA Final",
         "subjects": ["Financial Reporting"], "framework": "Ind AS"}]


class FakeRetriever:
    chunks = CHUNKS

    def retrieve(self, query, filters=None, k=8, trace=None):
        if trace is not None:
            trace["query"] = query
        want = "sample-fr-ch07#04" if "reversal" in query else None
        ids = [want] if want else ["sample-aa-ch05#01", "sample-fr-ch13#02"]
        return [CHUNKS[i] for i in ids][:k]

    def rerank(self, query, ids):
        return [CHUNKS[i] for i in dict.fromkeys(ids)]


class FakeLLM:
    """mode: "ok" (Gemini answers), "gemini_limit" (it is at its daily limit, Haiku answers) or "error"."""
    mode = "ok"
    checks = 0

    def __call__(self, messages, model=None, role=None, **kw):
        text = ""
        if role == "router":
            text = json.dumps({"route": "compositional", "concepts": []})
        elif role == "plan":
            self.checks = 0
            text = json.dumps({"sub_questions": SUBS})
        elif role == "sufficiency":
            self.checks += 1
            miss = {"i": 2, "covered": self.checks > 1, "missing": "reversal of an impairment loss on goodwill",
                    "rewrite": "reversal of impairment loss goodwill"}
            text = json.dumps({"sub_questions": [{"i": 1, "covered": True}, miss]})
        elif self.mode == "error":
            raise llm.HaikuStop("Haiku API error (answer): APIConnectionError: Connection error.")
        elif self.mode == "gemini_limit" and str(model).startswith("gemini"):
            raise llm.DailyLimitError("Gemini daily quota used up")
        else:
            time.sleep(1.2)          # long enough to see the running state
            text = ANSWER
        return {"text": text, "prompt_tokens": 10, "completion_tokens": 5, "seconds": 0.0, "finish_reason": "stop"}


def start_app(fake: FakeLLM) -> tuple[uvicorn.Server, str]:
    def no_client(*a, **kw):
        raise AssertionError("ui_screenshots.py must never build a real LLM client")
    llm.chat, llm.client, llm._haiku_client = fake, no_client, no_client
    llm.gemini_quota = lambda model: {"model": model, "used": 20 if fake.mode == "gemini_limit" else 6, "limit": 20,
                                      "resets_at": "2027-01-01T00:00:00-08:00"}
    config.APP_ANSWER_MODEL = "gemini-helium"
    config.APP_ACCESS_CODE = CODE
    refs.nodes_of = lambda ids: []
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app_mod.create_app(FakeRetriever(), "phase5", router=True),
                                           host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return server, f"http://127.0.0.1:{port}"


def run(out: Path, channel: str) -> list[Path]:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    fake, saved, problems = FakeLLM(), [], []
    server, url = start_app(fake)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=channel)

        def new_page(viewport, scheme="light", gate_shot=None):
            ctx = browser.new_context(viewport=viewport, color_scheme=scheme, device_scale_factor=2,
                                      has_touch=viewport is MOBILE, is_mobile=viewport is MOBILE)
            ctx.grant_permissions(["clipboard-read", "clipboard-write"], origin=url)
            page = ctx.new_page()
            page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
            page.on("console", lambda m: problems.append(f"console: {m.text}") if m.type == "error" else None)
            page.on("request", lambda r: None if r.url.startswith((url, "data:")) else problems.append(f"outside request: {r.url}"))
            page.goto(url)
            page.wait_for_selector("#gate", state="visible")
            expect(not page.is_visible("#askCard"), "the question card shows before the code is entered")
            if gate_shot:
                page.fill("#code", "wrong")
                page.click("#unlock")
                page.wait_for_function("document.getElementById('gateStatus').textContent.includes('not right')")
                shot(page, gate_shot, full=False)
                problems[:] = [p for p in problems if "401" not in p]        # the browser logs the refused code itself
            page.fill("#code", CODE)
            page.click("#unlock")
            page.wait_for_selector("#quota", state="visible")
            expect(not page.is_visible("#gate"), "the gate stayed open after the right code")
            return page

        def shot(page, name, full=True):
            over = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            if over > 0:
                problems.append(f"{name}: page scrolls sideways by {over}px")
            page.evaluate("window.scrollTo(0, 0)")
            page.mouse.move(0, 0)
            saved.append(out / f"{name}.png")
            page.screenshot(path=saved[-1], full_page=full)

        def ask(page, wait_for="#answerCard"):
            page.fill("#q", QUESTION)
            page.click("#ask")
            page.wait_for_selector(wait_for, state="visible", timeout=20_000)

        def expect(ok, what):
            if not ok:
                problems.append(what)

        for size, viewport in (("desktop", DESKTOP), ("mobile", MOBILE)):
            page = new_page(viewport, gate_shot=f"{size}-access-code")
            shot(page, f"{size}-empty", full=False)
            ask(page)
            chips = page.locator("#answer .chip")
            expect(not page.locator(".note").count(), f"{size}: unexpected notice on a clean answer")
            expect(page.inner_text("#by") == "Answered by: Gemini Helium", f"{size}: wrong 'answered by'")
            expect("6 of 20 used" in page.inner_text("#quota"), f"{size}: no Gemini count in the footer")
            body = page.inner_text("#answer")
            expect("10/50 × 100 = 20%" in body and "\\" not in body and "$" not in body, f"{size}: LaTeX on the page")
            expect(chips.count() == 7, f"{size}: {chips.count()} chips, expected 7")
            for i in range(chips.count()):                       # every chip opens and closes its source
                chips.nth(i).click()
                expect(page.locator(".snippet").count() == 1, f"{size}: chip {i} did not open one source")
                chips.nth(i).click()
                expect(page.locator(".snippet").count() == 0, f"{size}: chip {i} did not close")
            page.click("#copy")
            page.wait_for_function("document.getElementById('copy').textContent === 'Copied'")
            text = page.evaluate("navigator.clipboard.readText()")
            expect("normally up to 5 years [1]" in text and
                   "2. Final / Financial Reporting / Ch 13-U2 / para 5.5" in text, f"{size}: wrong copied text")
            page.wait_for_function("document.getElementById('copy').textContent === 'Copy answer'")
            page.locator("#answer li .chip").last.click()
            page.click("#traceDetails summary")
            shot(page, f"{size}-answer-trace")
            page.context.close()

        page = new_page(DESKTOP, "dark")
        ask(page)
        page.locator("#sources .src").first.click()
        shot(page, "desktop-answer-dark")
        page.click("#theme")
        expect(page.evaluate("document.documentElement.dataset.theme") == "light", "theme button did not switch")
        page.reload()
        expect(page.inner_text("#theme") == "Dark mode", "the chosen theme was not kept after a reload")
        page.context.close()

        fake.mode = "gemini_limit"
        page = new_page(DESKTOP)
        ask(page)
        expect("Haiku stepped in" in page.inner_text("#notices"), "no fallback notice")
        expect(page.inner_text("#by") == "Answered by: Claude Haiku", "fallback: wrong 'answered by'")
        expect("20 of 20 used" in page.inner_text("#quota"), "fallback: the footer does not show the used-up quota")
        expect(not page.is_visible("#errorCard"), "fallback shown as an error")
        shot(page, "desktop-haiku-fallback", full=False)
        page.context.close()

        fake.mode = "error"
        page = new_page(MOBILE)
        ask(page, "#errorCard")
        shot(page, "mobile-error", full=False)
        fake.mode = "ok"
        page.click("#retry")
        page.wait_for_selector("#answerCard", state="visible", timeout=20_000)
        expect(not page.is_visible("#errorCard"), "the error stayed after a successful retry")
        page.context.close()
        browser.close()
    server.should_exit = True
    if problems:
        raise SystemExit("UI problems:\n  " + "\n  ".join(problems))
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "docs" / "screenshots")
    ap.add_argument("--channel", default="chrome")
    args = ap.parse_args()
    for path in run(args.out, args.channel):
        print(path)
    print("UI checks passed")


if __name__ == "__main__":
    main()
