"""Run the public demo: the app plus its ngrok tunnel, each started again if it stops. Started by run_demo.bat.

The app listens on this machine only (127.0.0.1); others reach it through the tunnel and need APP_ACCESS_CODE.
The models load once, when the app starts, and the tunnel opens after that. Ctrl+C stops both.

    run_demo.bat                (or: .venv/Scripts/python run_demo.py)
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

import config

PORT = 8000
DOMAIN = os.environ.get("NGROK_DOMAIN", "music-familiar-baton.ngrok-free.dev")
if os.environ.get("HF_TOKEN"):          # one spend cap with the Hugging Face Space (counters.py)
    os.environ.setdefault("COUNTERS_BUCKET", "rohit21789/icai-tutor-counters")
NGROK_LOG = config.DATA_DIR / "ngrok.log"
STARTUP_S = 300                 # the models load before the app answers /health
STABLE_S = 60                   # a program that ran this long starts again without a longer wait


class Service:
    """One child process that is started again when it stops: after 2 s, then 4, 8 ... at most 60."""

    def __init__(self, name: str, command: list[str], log=None, ready=None):
        self.name, self.command, self.log, self.ready = name, command, log, ready
        self.process, self.wait, self.next_start, self.started = None, 2, 0.0, 0.0

    def start(self) -> None:
        print(f"[demo] starting {self.name}", flush=True)
        self.started = time.time()
        if self.log:
            with open(self.log, "w", encoding="utf-8") as out:
                self.process = subprocess.Popen(self.command, cwd=config.PROJECT_DIR, stdout=out, stderr=subprocess.STDOUT)
        else:
            self.process = subprocess.Popen(self.command, cwd=config.PROJECT_DIR)
        if self.ready and self.ready(self.process):
            print(f"[demo] {self.name} is ready after {time.time() - self.started:.0f} s", flush=True)

    def check(self) -> None:
        """Called every second: notices a stop, waits, starts again."""
        if self.process is not None:
            code = self.process.poll()
            if code is None:
                return
            self.wait = 2 if time.time() - self.started > STABLE_S else min(self.wait * 2, 60)
            print(f"[demo] {self.name} stopped (exit code {code}); starting it again in {self.wait} s", flush=True)
            if self.log:
                print("       " + "       ".join(last_errors(self.log)), flush=True)
            self.process, self.next_start = None, time.time() + self.wait
        if time.time() >= self.next_start:
            self.start()

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()


def last_errors(path, n: int = 3) -> list[str]:
    with open(path, encoding="utf-8", errors="replace") as f:
        return [line for line in f if "lvl=eror" in line or "ERR_NGROK" in line or "ERROR" in line][-n:]


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def app_ready(process) -> bool:
    """Wait until /health answers; False when the app stopped or took too long (check() deals with a stop)."""
    end = time.time() + STARTUP_S
    while time.time() < end and process.poll() is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                return r.status == 200
        except OSError:
            time.sleep(1)
    return False


def main() -> None:
    if not config.APP_ACCESS_CODE:
        sys.exit("APP_ACCESS_CODE is empty: set it in .env first. Without it anyone with the link could spend your API credit.")
    ngrok = shutil.which("ngrok")
    if not ngrok:
        sys.exit("ngrok was not found: install it (winget install Ngrok.Ngrok) and run: ngrok config add-authtoken <your token>")
    if port_in_use(PORT):
        sys.exit(f"Port {PORT} is in use. Close the program that uses it (perhaps the app from an earlier run), then start again.")
    services = [Service("the app", [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(PORT)], ready=app_ready),
                Service("ngrok", [ngrok, "http", f"127.0.0.1:{PORT}", f"--url=https://{DOMAIN}", "--log=stdout", "--log-format=logfmt"], log=NGROK_LOG)]
    print(f"[demo] https://{DOMAIN} (Ctrl+C stops the demo; keep this window open and the laptop awake)", flush=True)
    try:
        while True:
            for s in services:
                s.check()
            time.sleep(1)
    except KeyboardInterrupt:
        print("[demo] stopping", flush=True)
    finally:
        for s in reversed(services):
            s.stop()


if __name__ == "__main__":
    main()
