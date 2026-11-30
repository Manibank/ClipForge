@echo off
:: ClipForge first-run setup
:: Creates venv, installs dependencies, downloads binaries and models.
cd /d "%~dp0"

echo [ClipForge Setup] Checking Python 3.11+...
python --version 2>&1 | findstr /R "3\.1[1-9]\|3\.[2-9][0-9]" >nul
if %errorlevel% neq 0 (
    echo ERROR: Python 3.11+ required. Please install from https://python.org
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [ClipForge Setup] Creating virtual environment...
    python -m venv .venv
)

echo [ClipForge Setup] Activating venv and installing dependencies...
call ".venv\Scripts\activate.bat"
pip install --upgrade pip -q
pip install -r requirements.txt

echo [ClipForge Setup] Creating required directories...
for %%d in (bin\ffmpeg bin\llama bin\whisper models\qwen models\whisper projects cache\tmp logs eval\golden) do (
    if not exist "%%d" mkdir "%%d"
)

echo.
echo [ClipForge Setup] NEXT STEPS:
echo.
echo   1. Download ffmpeg (with h264_amf support for AMD GPU):
echo      https://www.gyan.dev/ffmpeg/builds/ (ffmpeg-release-full)
echo      Extract ffmpeg.exe and ffprobe.exe into: bin\ffmpeg\
echo.
echo   2. Download llama-server (Vulkan or CPU build):
echo      https://github.com/ggerganov/llama.cpp/releases
echo      Extract llama-server.exe into: bin\llama\
echo.
echo   3. Download whisper-cli (whisper.cpp):
echo      https://github.com/ggerganov/whisper.cpp/releases
echo      Extract whisper-cli.exe into: bin\whisper\
echo.
echo   4. Download Qwen model (GGUF) + mmproj:
echo      See models\manifest.yaml for guidance.
echo      Place files in: models\qwen\
echo.
echo   5. Run: launch.bat --doctor
echo      to verify your setup.
echo.
echo [ClipForge Setup] Complete. Run launch.bat to start.
pause
