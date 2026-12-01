@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    call "%~dp0ClipForge.bat" %*
    exit /b %ERRORLEVEL%
)

".venv\Scripts\python.exe" -m clipforge %*
