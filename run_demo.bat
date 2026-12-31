@echo off
rem The public demo: the app and its ngrok tunnel, restarted if they crash (see run_demo.py).
title ICAI RAG demo
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo No .venv here: follow "How to run" in README.md first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -u run_demo.py
if errorlevel 1 pause
