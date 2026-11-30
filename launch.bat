@echo off
cd /d "%~dp0"

if not exist ".venv" (
    echo [ClipForge] .venv not found. Please run setup.bat first.
    pause
    exit /b 1
)

where wt >nul 2>&1
if %errorlevel% == 0 (
    wt -d "%~dp0" pwsh -NoExit -File "%~dp0launch.ps1" %*
) else (
    call ".venv\Scripts\activate.bat"
    python -m clipforge %*
)
