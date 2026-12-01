@echo off
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"

if %EXIT_CODE% neq 0 (
    echo.
    echo [ClipForge] Startup failed (code %EXIT_CODE%). Check logs\bootstrap.log for details.
    echo %* | findstr /I /C:"--no-launch" /C:"--check" >nul
    if errorlevel 1 pause
    exit /b %EXIT_CODE%
)
exit /b 0
