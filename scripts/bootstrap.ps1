<#
ClipForge Bootstrap & Launcher (Windows 10/11)
Idempotent, resumable provisioner:
  1. Ensures Python 3.10-3.12 (uses existing, installs via winget, or embeddable in tools/python)
  2. Creates .venv and syncs requirements.lock when lockfile hash changes
  3. Provisions FFmpeg, llama.cpp (Vulkan w/ CPU fallback), whisper.cpp, and Qwen3.5+Whisper models
  4. Runs quick self-test (`clipforge doctor --quick`)
  5. Launches ClipForge terminal UI (unless --no-launch or --check)
#>

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

# Parse flags
$NoLaunch = $false
$CheckOnly = $false
$RepairMode = $false
$ForwardArgs = @()

foreach ($a in $args) {
    switch ($a) {
        "--no-launch" { $NoLaunch = $true }
        "--check"     { $CheckOnly = $true; $NoLaunch = $true }
        "--repair"    { $RepairMode = $true }
        default       { $ForwardArgs += $a }
    }
}

# Logging setup
$LogsDir = Join-Path $Root "logs"
$CacheDir = Join-Path $Root "cache"
New-Item -ItemType Directory -Force -Path $LogsDir, $CacheDir | Out-Null
$LogFile = Join-Path $LogsDir "bootstrap.log"

function Write-Log {
    param([string]$Msg, [string]$Color = "White")
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    Add-Content -Path $LogFile -Value "[$ts] $Msg" -Encoding UTF8
    Write-Host $Msg -ForegroundColor $Color
}

function Fail-Step {
    param([string]$Hint)
    Write-Log "ERROR: $Hint" "Red"
    exit 1
}

# Isolate HuggingFace cache inside repo
$env:HF_HOME = Join-Path $CacheDir "hf"
$env:PYTHONUTF8 = "1"

Write-Log "=== ClipForge Bootstrap started (root: $Root) ===" "Cyan"

# ---------------------------------------------------------------------------
# 1. Locate or provision Python 3.10 - 3.12
# ---------------------------------------------------------------------------
function Test-PythonExe {
    param([string]$Exe, [string[]]$ExtraArgs = @())
    try {
        $ver = & $Exe @ExtraArgs -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
        if ($LASTEXITCODE -eq 0 -and $ver -match '^3\.(10|11|12)$') {
            return $true
        }
    } catch {}
    return $false
}

function Find-ValidPython {
    # 1. Local tools\python
    $localPy = Join-Path $Root "tools\python\python.exe"
    if ((Test-Path $localPy) -and (Test-PythonExe $localPy)) {
        return @{ Exe = $localPy; Args = @(); Embeddable = $true }
    }
    # 2. Windows py launcher
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in @("-3.12", "-3.11", "-3.10")) {
            if (Test-PythonExe "py" @($v)) {
                $exePath = (& py $v -c "import sys; print(sys.executable)" 2>$null).Trim()
                if ($exePath -and (Test-Path $exePath)) {
                    return @{ Exe = $exePath; Args = @(); Embeddable = $false }
                }
            }
        }
    }
    # 3. Standard install locations (handles post-winget without PATH refresh)
    $candidates = @(
        "$env:LocalAppData\Programs\Python\Python312\python.exe",
        "$env:LocalAppData\Programs\Python\Python311\python.exe",
        "$env:LocalAppData\Programs\Python\Python310\python.exe",
        "C:\Program Files\Python312\python.exe",
        "C:\Program Files\Python311\python.exe"
    )
    foreach ($c in $candidates) {
        if ((Test-Path $c) -and (Test-PythonExe $c)) {
            return @{ Exe = $c; Args = @(); Embeddable = $false }
        }
    }
    # 4. python on PATH
    $pathPy = Get-Command python -ErrorAction SilentlyContinue
    if ($pathPy -and (Test-PythonExe $pathPy.Source)) {
        return @{ Exe = $pathPy.Source; Args = @(); Embeddable = $false }
    }
    return $null
}

$pyInfo = Find-ValidPython
if (-not $pyInfo) {
    Write-Log "[1/5] Python 3.10-3.12 not found. Installing automatically..." "Yellow"
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        try {
            & winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements 2>&1 | Out-Null
            $pyInfo = Find-ValidPython
        } catch {}
    }
    if (-not $pyInfo) {
        Write-Log "Downloading standalone Python 3.12 embeddable into tools/python..." "Cyan"
        $pyDir = Join-Path $Root "tools\python"
        New-Item -ItemType Directory -Force -Path $pyDir | Out-Null
        $pyZip = Join-Path $pyDir "python-embed.zip"
        $getPip = Join-Path $pyDir "get-pip.py"
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.8/python-3.12.8-embed-amd64.zip" -OutFile $pyZip -UseBasicParsing
            Expand-Archive -Path $pyZip -DestinationPath $pyDir -Force
            Remove-Item $pyZip -Force -ErrorAction SilentlyContinue
            # Enable site-packages in python312._pth
            $pthFile = Join-Path $pyDir "python312._pth"
            if (Test-Path $pthFile) {
                $pth = Get-Content $pthFile -Raw
                $pth = $pth -replace '#import site', 'import site'
                Set-Content -Path $pthFile -Value $pth -Encoding ASCII
            }
            Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPip -UseBasicParsing
            $localPy = Join-Path $pyDir "python.exe"
            & $localPy $getPip --no-warn-script-location 2>&1 | Out-File -Append -FilePath $LogFile
            & $localPy -m pip install --no-warn-script-location virtualenv 2>&1 | Out-File -Append -FilePath $LogFile
            Remove-Item $getPip -Force -ErrorAction SilentlyContinue
            $pyInfo = Find-ValidPython
        } catch {
            Fail-Step "Could not install Python 3.10-3.12 automatically. Install Python 3.12 from python.org and re-run ClipForge.bat."
        }
    }
}
if (-not $pyInfo) {
    Fail-Step "Python 3.10-3.12 provisioning failed. See logs/bootstrap.log."
}
Write-Log "[1/5] Python ready: $($pyInfo.Exe)" "Green"

# ---------------------------------------------------------------------------
# 2. Virtual environment (.venv) + requirements.lock
# ---------------------------------------------------------------------------
$VenvDir = Join-Path $Root ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$FreshVenv = $false

if (-not (Test-Path $VenvPy)) {
    Write-Log "[2/5] Creating virtual environment (.venv)..." "Cyan"
    try {
        if ($pyInfo.Embeddable) {
            & $pyInfo.Exe -m virtualenv $VenvDir 2>&1 | Out-File -Append -FilePath $LogFile
        } else {
            & $pyInfo.Exe -m venv $VenvDir 2>&1 | Out-File -Append -FilePath $LogFile
        }
        $FreshVenv = $true
    } catch {
        Fail-Step "Failed to create .venv. Delete .venv folder and re-run ClipForge.bat."
    }
}

$LockFile = Join-Path $Root "requirements.lock"
$ReqFile = if (Test-Path $LockFile) { $LockFile } else { Join-Path $Root "requirements.txt" }
$LockHashMarker = Join-Path $CacheDir ".reqs_lock.sha256"
$CurrentLockHash = (Get-FileHash -Path $ReqFile -Algorithm SHA256).Hash.ToLower()
$SavedLockHash = if (Test-Path $LockHashMarker) { (Get-Content $LockHashMarker -Raw).Trim().ToLower() } else { "" }

if ($FreshVenv -or ($CurrentLockHash -ne $SavedLockHash)) {
    Write-Log "[2/5] Installing Python dependencies from $(Split-Path $ReqFile -Leaf)..." "Cyan"
    & $VenvPy -m pip install --upgrade pip --no-cache-dir -q 2>&1 | Out-File -Append -FilePath $LogFile
    & $VenvPy -m pip install --no-cache-dir -r $ReqFile 2>&1 | Out-File -Append -FilePath $LogFile
    if ($LASTEXITCODE -ne 0) {
        Fail-Step "pip install failed. Check internet connection and logs/bootstrap.log."
    }
    Set-Content -Path $LockHashMarker -Value $CurrentLockHash -Encoding ASCII
    Write-Log "[2/5] Python dependencies synced." "Green"
} else {
    Write-Log "[2/5] .venv dependencies already satisfied (skipping)." "Green"
}

# ---------------------------------------------------------------------------
# 3-5. Provision binaries & models (FFmpeg, llama.cpp, whisper.cpp, Qwen3.5)
# ---------------------------------------------------------------------------
Write-Log "[3/5] Checking binaries and models against models/manifest.json..." "Cyan"
$bootArgs = @("-m", "clipforge.bootstrap")
if ($RepairMode) { $bootArgs += "--repair" }
& $VenvPy @bootArgs
if ($LASTEXITCODE -ne 0) {
    Fail-Step "Binary/model provisioning failed. Re-run ClipForge.bat to resume."
}

# ---------------------------------------------------------------------------
# 6. Quick self-test (`clipforge doctor --quick`)
# ---------------------------------------------------------------------------
Write-Log "[4/5] Running quick self-test (clipforge doctor --quick)..." "Cyan"
& $VenvPy -m clipforge doctor --quick
if ($LASTEXITCODE -ne 0) {
    Fail-Step "Quick self-test reported failures above. Run `python -m clipforge repair` or check fix hints."
}
Write-Log "[4/5] Quick self-test passed." "Green"

# ---------------------------------------------------------------------------
# 7. Launch terminal UI
# ---------------------------------------------------------------------------
if ($NoLaunch) {
    Write-Log "[5/5] Provisioning & checks complete (--no-launch)." "Green"
    exit 0
}

Write-Log "[5/5] Launching ClipForge..." "Cyan"
& $VenvPy -m clipforge @ForwardArgs
exit $LASTEXITCODE
