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
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import uvicorn

import app as app_mod
import config
import llm
import refs

sys.path.append(str(Path(__file__).parent / "tests"))
import fake_check  # noqa: E402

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


GAP = {"sentences": [1], "part": "When may goodwill be reversed?", "query": "late search"}


class FakeRetriever:
    chunks = CHUNKS
    gpu = SimpleNamespace(fresh_pass=None, **{k: lambda *a: None for k in ("reset", "stage", "close", "summary")})
    passes: list = []                 # per late search on the Space: did the page send a new GPU pass

    def retrieve(self, query, filters=None, k=8, trace=None):
        if query == GAP["query"] and self.gpu.fresh_pass:
            self.passes.append(self.gpu.fresh_pass() is not None)
        if trace is not None:
            trace["query"] = query
        want = "sample-fr-ch07#04" if "reversal" in query else None
        ids = [want] if want else ["sample-aa-ch05#01", "sample-fr-ch13#02"]
        return [CHUNKS[i] for i in ids][:k]

    def rerank(self, query, ids):
        return [CHUNKS[i] for i in dict.fromkeys(ids)]


class FakeLLM:
    """mode: "ok" (Gemini answers), "gemini_limit" (it is at its daily limit, Haiku answers), "ungrounded" (it names a
    standard that no source has); with the optional quality pass: "gap" (the check after the
    answer finds a part that is not covered and a standard no source gives), "unchecked" (that check fails) or "error"."""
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
        elif role == "verify" and self.mode != "unchecked":
            return fake_check.reply(messages, ["Ind AS 36"] if self.mode == "gap" else [], [GAP] if self.mode == "gap" else [])
        elif self.mode == "error" or role == "verify":
            raise llm.HaikuStop("Haiku API error (answer): APIConnectionError: Connection error.")
        elif self.mode == "gemini_limit" and str(model).startswith("gemini"):
            raise llm.DailyLimitError("Gemini daily quota used up")
        else:
            time.sleep(1.2)          # long enough to see the running state
            text = "The sources do not say when goodwill may be reversed.\n\n" + ANSWER if self.mode == "gap" else ANSWER
            text += " See Ind AS 36." if self.mode in ("gap", "ungrounded") else ""
        return {"text": text, "prompt_tokens": 10, "completion_tokens": 5, "seconds": 0.0, "finish_reason": "stop"}


def start_app(fake: FakeLLM, wrap=lambda web: web) -> tuple[uvicorn.Server, str]:
    def no_client(*a, **kw):
        raise AssertionError("ui_screenshots.py must never build a real LLM client")
    llm.chat, llm.client, llm._haiku_client = fake, no_client, no_client
    llm.gemini_quota = lambda model: {"model": model, "used": 20 if fake.mode == "gemini_limit" else 6, "limit": 20,
                                      "resets_at": "2027-01-01T00:00:00-08:00"}
    config.APP_ANSWER_MODEL = "gemini-helium"
    config.APP_ACCESS_CODE = CODE
    config.APP_QUALITY_PASS, config.APP_COVERAGE_REPAIR = False, True    # the pass is on for the modes that test it only
    config.COUNTERS_BUCKET = ""          # no sync of the real counters
    refs.nodes_of = lambda ids: []
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(wrap(app_mod.create_app(FakeRetriever(), "phase5", router=True)),
                                           host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return server, f"http://127.0.0.1:{port}"


HF_PAGE = """<iframe src="https://demo.hf.space/" style="width:900px;height:900px"></iframe><script>
addEventListener("message", (e) => {
  if (e.origin !== "https://demo.hf.space") return;
  if (e.data === "supports-zerogpu-headers") e.source.postMessage("supports-zerogpu-headers", e.origin);
  if (e.data === "zerogpu-headers") e.ports[0].postMessage(location.search ? {"x-zerogpu-uuid": "u1"} : {"x-zerogpu-token": "visitor-token", "x-zerogpu-uuid": "u1"});
});</script>"""


def hf_frame(browser, fake: FakeLLM, expect) -> None:
    """The Space's page inside a stand-in for huggingface.co: Gradio's client must ask that page who is signed in and send
    the answer with the question, and the progress must arrive. Both sites are answered here, nothing goes out."""
    import space_gradio

    config.ON_SPACE = True
    seen = {"token": ""}
    server, url = start_app(fake, lambda web: space_gradio.mount(web, lambda: "user" if seen["token"] else "anonymous"))

    def serve(route):
        if "/queue/join" in route.request.url:
            seen["token"] = route.request.all_headers().get("x-zerogpu-token", "")
        route.fulfill(response=route.fetch(url=route.request.url.replace("https://demo.hf.space", url), max_redirects=0, headers={
            **route.request.all_headers(), "host": "demo.hf.space", "x-forwarded-proto": "https"}))
    # not through serve(): it passes on whole responses, and this needs the stream while the answer is still running
    config.ON_SPACE, config.APP_QUALITY_PASS, fake.mode = False, True, "gap"
    page = browser.new_page()
    page.goto(url)
    page.fill("#code", CODE)
    page.click("#unlock")
    page.wait_for_selector("#askCard", state="visible")
    page.fill("#q", QUESTION)
    page.click("#ask")
    page.wait_for_selector("#answerCard", state="visible", timeout=25_000)
    expect(FakeRetriever.passes == [True], f"no new GPU pass from the page for the late search: {FakeRetriever.passes}")
    page.close()
    config.ON_SPACE, config.APP_QUALITY_PASS, fake.mode = True, False, "ok"
    for query, signed_in in (("", True), ("?signed-out", False)):
        ctx = browser.new_context()
        ctx.route("https://huggingface.co/**", lambda r: r.fulfill(body=HF_PAGE, content_type="text/html"))
        ctx.route("https://demo.hf.space/**", serve)
        page = ctx.new_page()
        outside = []
        page.on("request", lambda r: None if r.url.startswith(("https://demo.hf.space", "https://huggingface.co/spaces/demo", "data:"))
                else outside.append(r.url))
        page.goto("https://huggingface.co/spaces/demo" + query)
        frame = page.frame_locator("iframe")
        frame.locator("#code").fill(CODE)
        frame.locator("#unlock").click()
        frame.locator("#account").wait_for(state="visible", timeout=20_000)
        text = frame.locator("#account").inner_text()
        expect(("your Hugging Face account" in text) == signed_in, f"framed: wrong account line: {text}")
        if signed_in:
            seen["token"] = ""
            frame.locator("#q").fill(QUESTION)
            frame.locator("#ask").click()
            frame.locator("#answerCard").wait_for(state="visible", timeout=20_000)
            expect(seen["token"] == "visitor-token", "framed: the visitor's token was not sent with the question")
            steps = frame.locator("#progress > *").count()
            expect(steps >= 8, f"framed: only {steps} progress steps arrived")
        expect(not outside, f"framed: outside requests: {outside}")
        ctx.close()
    server.should_exit = True
    config.ON_SPACE = False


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
            shot(page, f"{size}-empty")
            expect(page.locator(".example").count() == 5, f"{size}: not 5 example questions")
            page.locator(".example").nth(1).click()
            expect("overloads a truck" in page.input_value("#q"), f"{size}: the example did not fill the question box")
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

        fake.mode = "ungrounded"
        page = new_page(DESKTOP)
        ask(page)
        expect("Unverified reference: Ind AS 36 is not stated in any source the answer cites" in page.inner_text("#notices"), "no warning for an unverified reference")
        expect("not confirmed" not in page.inner_text("#answer").lower(), "the default app changed the answer")
        page.click("#traceDetails summary")
        expect("Check against the sources" not in page.inner_text("#traceDetails"), "the default app shows the optional check")
        odd = page.evaluate("""refText("Assumed, not in the sources: the rate is 12%", {trace: {}}).join(" ")""")
        expect(odd.startswith("Unverified assumption: the rate is 12%. This was not found"), f"wrong assumption warning: {odd}")
        page.context.close()

        config.APP_QUALITY_PASS, fake.mode = True, "gap"
        page = new_page(DESKTOP)
        ask(page)
        expect("Not confirmed: Ind AS 36 was not found" in page.inner_text("#notices"), "no notice for an unconfirmed reference")
        expect("Ind AS 36 (not confirmed by the sources)." in page.inner_text("#answer"), "the sentence is not marked")
        page.click("#traceDetails summary")
        expect("Searched again: " + GAP["part"] in page.inner_text("#traceDetails"), "the trace does not show the repair search")
        shot(page, "desktop-not-confirmed")
        page.context.close()

        fake.mode = "unchecked"
        page = new_page(MOBILE)
        ask(page)
        expect("Not checked." in page.inner_text("#notices") and page.is_visible("#answer"), "no notice when the check failed")
        page.context.close()

        config.APP_QUALITY_PASS, fake.mode = False, "error"
        page = new_page(MOBILE)
        ask(page, "#errorCard")
        rows = page.locator("#progress > *")
        expect(rows.count() > 3 and all(len(r.strip().split("\n")) >= 2 for r in rows.all_inner_texts()), "error: empty progress rows")
        expect(not page.locator("ol#progress").count() and page.is_visible("#progress"), "error: progress is numbered or hidden")
        expect(not page.is_visible("#examples"), "the examples stayed after a question")
        shot(page, "mobile-error")
        fake.mode = "ok"
        page.click("#retry")
        page.wait_for_selector("#answerCard", state="visible", timeout=20_000)
        expect(not page.is_visible("#errorCard"), "the error stayed after a successful retry")
        page.context.close()
        hf_frame(browser, fake, expect)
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
