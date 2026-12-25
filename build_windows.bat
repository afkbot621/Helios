@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo [Helios] Setting up Windows virtual environment...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -e ".[raw,dev]"

where gcc >nul 2>nul
if %errorlevel%==0 (
    echo [Helios] Compiling native C acceleration kernel (_fast_kernels.dll)...
    gcc -O3 -shared src\helios\engine\_fast_kernels.c -o src\helios\engine\_fast_kernels.dll -lm
) else (
    echo [Helios] GCC not found; using optimized NumPy/OpenCV fallback.
)

echo [Helios] Running tests...
set QT_QPA_PLATFORM=offscreen
pytest -q
if %errorlevel% neq 0 exit /b %errorlevel%

echo [Helios] Building standalone Windows bundle...
pyinstaller --clean --noconfirm HeliosAstro_Windows.spec
if %errorlevel% neq 0 exit /b %errorlevel%

echo [Helios] Done! Output: dist\Helios\Helios.exe
