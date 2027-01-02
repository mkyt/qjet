@echo off
rem start.cmd of the Windows package (scripts/windows/package.ps1): qjet.toml next to it, then the download of the
rem chosen model's weights if they are missing and the server in this window, with the OpenAI / Anthropic API and the web UI on http://127.0.0.1:8000/ui.
rem docs/configuration.md, "Windows package".
setlocal
cd /d "%~dp0"
python\python.exe app\scripts\start_package.py
if errorlevel 1 pause
