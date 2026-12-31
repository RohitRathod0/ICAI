"""run_demo.py: restarts what stops, and refuses to open a tunnel without an access code."""
import sys
import time

import pytest

import config
import run_demo


def test_a_stopped_program_is_started_again_and_stop_ends_it(tmp_path, monkeypatch):
    now = [time.time()]
    monkeypatch.setattr(run_demo.time, "time", lambda: now[0])
    log = tmp_path / "log.txt"
    s = run_demo.Service("x", [sys.executable, "-c", "print('ERROR boom')"], log=log)
    s.check()
    first = s.process
    first.wait(20)
    s.check()                                        # notices the stop: 4 s wait after a short run
    assert s.process is None and run_demo.last_errors(log) == ["ERROR boom\n"]
    s.command = [sys.executable, "-c", "import time; time.sleep(60)"]
    s.check()
    assert s.process is None
    now[0] += 5
    s.check()
    assert s.process.pid != first.pid and s.process.poll() is None
    s.stop()
    assert s.process.poll() is not None


@pytest.mark.parametrize("code, ngrok, busy, message", [
    ("", "ngrok", False, "APP_ACCESS_CODE"), ("x", None, False, "ngrok was not found"), ("x", "ngrok", True, "Port 8000 is in use")])
def test_it_refuses_to_start_when_something_is_missing(monkeypatch, code, ngrok, busy, message):
    monkeypatch.setattr(config, "APP_ACCESS_CODE", code)
    monkeypatch.setattr(run_demo.shutil, "which", lambda name: ngrok)
    monkeypatch.setattr(run_demo, "port_in_use", lambda port: busy)
    monkeypatch.setattr(run_demo.subprocess, "Popen", lambda *a, **kw: pytest.fail("started something"))
    with pytest.raises(SystemExit, match=message):
        run_demo.main()
