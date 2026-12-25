@echo off
setlocal
cd /d "%~dp0"

if exist "dist\Helios\Helios.exe" (
    start "" "dist\Helios\Helios.exe" %*
    exit /b 0
)

if not exist ".venv\Scripts\python.exe" (
    echo [Helios] Creating virtual environment...
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install -e ".[raw]"
)

set PYTHONPATH=%~dp0src;%PYTHONPATH%
start "" ".venv\Scripts\pythonw.exe" -m helios.app %*
