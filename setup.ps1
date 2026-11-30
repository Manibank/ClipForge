# ClipForge first-run setup (PowerShell version)
param()

$Root = $PSScriptRoot
Set-Location $Root

Write-Host "[ClipForge Setup] Checking Python 3.11+..." -ForegroundColor Cyan
$version = python --version 2>&1
if ($version -notmatch "3\.(1[1-9]|[2-9]\d)") {
    Write-Host "ERROR: Python 3.11+ required. Got: $version" -ForegroundColor Red
    Write-Host "Install from: https://python.org" -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path ".venv")) {
    Write-Host "[ClipForge Setup] Creating virtual environment..." -ForegroundColor Cyan
    python -m venv .venv
}

Write-Host "[ClipForge Setup] Installing dependencies..." -ForegroundColor Cyan
& ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
& ".venv\Scripts\python.exe" -m pip install -r requirements.txt

Write-Host "[ClipForge Setup] Creating directories..." -ForegroundColor Cyan
@("bin\ffmpeg","bin\llama","bin\whisper","models\qwen","models\whisper",
  "projects","cache\tmp","logs","eval\golden") | ForEach-Object {
    New-Item -ItemType Directory -Force -Path $_ | Out-Null
}

Write-Host ""
Write-Host "[ClipForge Setup] Setup complete!" -ForegroundColor Green
Write-Host "Next: download ffmpeg, llama-server, whisper-cli, and models." -ForegroundColor Yellow
Write-Host "See setup.bat for detailed instructions, or run: launch.bat --doctor"
