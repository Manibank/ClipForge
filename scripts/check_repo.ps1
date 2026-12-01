# Pre-push repository hygiene check for ClipForge
# Fails if any tracked/staged file > 50 MB or any hardcoded absolute/user path is found.
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

$gitCmd = Get-Command git -ErrorAction SilentlyContinue
if (-not $gitCmd -and (Test-Path "C:\Program Files\Git\cmd\git.exe")) {
    $env:PATH += ";C:\Program Files\Git\cmd"
}

$failed = $false
$maxBytes = 50 * 1024 * 1024

Write-Host "[check_repo] Checking tracked/staged file sizes (limit: 50 MB)..." -ForegroundColor Cyan
$files = @((git ls-files) + (git diff --cached --name-only)) | Select-Object -Unique
foreach ($f in $files) {
    if (Test-Path $f) {
        $size = (Get-Item $f).Length
        if ($size -gt $maxBytes) {
            Write-Host "FAIL: Tracked file exceeds 50 MB: $f ($([math]::Round($size / 1MB, 2)) MB)" -ForegroundColor Red
            $failed = $true
        }
    }
}

Write-Host "[check_repo] Checking for hardcoded user/absolute paths..." -ForegroundColor Cyan
$pattern = '([A-Za-z]:\\Users\\|/Users/|/home/|d:\\Clipforge|D:\\Clipforge)'
$matches = git grep -n -E $pattern -- ':!scripts/check_repo.ps1' ':!docs/*' ':!tests/*' 2>$null
if ($matches) {
    Write-Host "FAIL: Hardcoded absolute/user paths found:" -ForegroundColor Red
    $matches | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    $failed = $true
}

Write-Host "[check_repo] Checking for committed .env or private keys..." -ForegroundColor Cyan
$secrets = git grep -n -E '(BEGIN (RSA|OPENSSH|EC) PRIVATE KEY|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})' -- ':!scripts/check_repo.ps1' 2>$null
if ($secrets) {
    Write-Host "FAIL: Potential secret detected:" -ForegroundColor Red
    $secrets | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    $failed = $true
}
if ($files -contains ".env") {
    Write-Host "FAIL: .env is tracked in git! Commit .env.example only." -ForegroundColor Red
    $failed = $true
}

if ($failed) {
    Write-Host "[check_repo] FAILED." -ForegroundColor Red
    exit 1
}

Write-Host "[check_repo] PASS — repo is clean and safe to push." -ForegroundColor Green
exit 0
