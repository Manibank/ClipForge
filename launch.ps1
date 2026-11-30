# ClipForge launcher (PowerShell)
# Activates venv and starts the app. Called by launch.bat or directly.

$Root = $PSScriptRoot
Set-Location $Root

$venv = Join-Path $Root ".venv"
if (-not (Test-Path $venv)) {
    Write-Host "[ClipForge] .venv not found. Please run setup.bat first." -ForegroundColor Red
    exit 1
}

# Activate venv
$activate = Join-Path $venv "Scripts\Activate.ps1"
if (Test-Path $activate) {
    & $activate
} else {
    $activateBat = Join-Path $venv "Scripts\activate.bat"
    if (Test-Path $activateBat) {
        cmd /c $activateBat
    }
}

Write-Host "[ClipForge] Starting..." -ForegroundColor Cyan
python -m clipforge @args
