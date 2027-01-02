"""The Space's way in through Gradio: what makes ZeroGPU charge the visitor's own account.

Hugging Face recognises a visitor only on the requests of Gradio's own client, so on the Space the page asks its
questions with that client (static/gradio_client.js, @gradio/client 2.9.0, ISC licence) instead of /ask/stream.
Same page, same pipeline, same progress events.

    /gradio, endpoint /ask       -> the events of /ask/stream, one {n, event, data} at a time
    /gradio, endpoint /gpu_pass  -> the page's reply to a "gpu_pass" event: a later search runs in this new request
    /gradio, endpoint /account   -> {"visitor": "user" | "anonymous" | ...}: whose GPU time a question would use.
                                    Takes no GPU, so it can be checked as often as needed.

Everything here needs the access code, like /ask. No `from __future__ import annotations` in this file: Gradio
reads the return types.
"""
import contextvars
import os
from collections.abc import Callable
from pathlib import Path

import gradio as gr
from fastapi import FastAPI
from fastapi.responses import FileResponse

PATH = "/gradio"
CLIENT = Path(__file__).resolve().parent / "static" / "gradio_client.js"
LAST = ("done", "error", "renew")


def mount(web: FastAPI, visitor: Callable[[], str]) -> FastAPI:
    """Add the two endpoints to the app of app.create_app. visitor() is called in the context of the request."""
    def ask(question: str, wide: bool, request: gr.Request) -> dict:
        question = str(question or "").strip()[:4000]
        if not question:
            raise gr.Error("question is empty")
        events = web.state.start_question(question, bool(wide), page=True)    # its thread runs in a copy of this context
        n, event = 0, ""
        while event not in LAST:
            event, data = events.get()
            n += 1
            yield {"n": n, "event": event, "data": data}

    def gpu_pass(id: str, request: gr.Request) -> dict:
        waiting = web.state.passes.get(str(id))
        if waiting is not None:
            print(f"[gpu] new pass: visitor={visitor()}", flush=True)
            waiting.put(contextvars.copy_context())
        return {"used": waiting is not None}

    def account(request: gr.Request) -> dict:
        names = sorted(k.lower() for k in dict(request.headers) if k.lower().startswith(("x-zerogpu", "x-ip")))
        who = visitor()
        print(f"[gpu] account check: visitor={who} headers={','.join(names) or 'none'}", flush=True)
        return {"visitor": who, "space": os.environ.get("SPACE_ID", "")}

    with gr.Blocks(analytics_enabled=False) as blocks:
        # no limit here: the app lets one question run at a time itself, and asks the page to come again after a long wait
        gr.api(ask, api_name="ask", concurrency_limit=None)
        gr.api(gpu_pass, api_name="gpu_pass", concurrency_limit=None)
        gr.api(account, api_name="account", concurrency_limit=None)

    @web.get("/gradio_client.js")
    def client() -> FileResponse:
        return FileResponse(CLIENT, media_type="text/javascript")

    # by attribute: on ZeroGPU the spaces package has replaced this function with its own
    gr.mount_gradio_app(web, blocks, PATH, ssr_mode=False, mcp_server=False, run_history=False, enable_monitoring=False,
                        footer_links=[], auth_dependency=lambda request: "visitor" if web.state.gate.is_open(request) else None)
    web.state.gradio = True
    return web
