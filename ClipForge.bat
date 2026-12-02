@echo off
setlocal
cd /d "%~dp0"

set "NO_PAUSE=0"
for %%A in (%*) do (
    if /I "%%~A"=="--no-launch" set "NO_PAUSE=1"
    if /I "%%~A"=="--check" set "NO_PAUSE=1"
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"

if %EXIT_CODE% neq 0 (
    echo(
    echo [ClipForge] Startup failed (code %EXIT_CODE%^). Check logs\bootstrap.log for details.
    if "%NO_PAUSE%"=="0" pause
    exit /b %EXIT_CODE%
)
exit /b 0
