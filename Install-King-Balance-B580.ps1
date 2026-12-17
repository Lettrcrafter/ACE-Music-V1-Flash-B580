<#
.SYNOPSIS
    Installs the optional `longyu1315/king-balance-preview` community LM fine-tune for ACE Music v1 Flash on B580.
.DESCRIPTION
    Downloads ONLY the updated `lm/` weights (~3.93 GB) from Hugging Face (`longyu1315/king-balance-preview`)
    and links your existing `dit/`, `decoder/`, and `drafter/` directories via Windows directory junctions so
    you save ~6 GB of disk space and keep your base ACE Music v1 Flash weights completely untouched.
#>
param(
    [string]$TargetDir = "",
    [string]$BaseModelsDir = ""
)

$ErrorActionPreference = "Stop"
$RepoDir = $PSScriptRoot
$VenvPy  = Join-Path $RepoDir ".venv-xpu\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    throw "Could not find .venv-xpu at $VenvPy. Run .\Setup-ACE-Music-B580.ps1 first."
}

if (-not $BaseModelsDir) {
    $BaseModelsDir = Join-Path $RepoDir "models"
}
if (-not (Test-Path (Join-Path $BaseModelsDir "dit")) -or -not (Test-Path (Join-Path $BaseModelsDir "decoder"))) {
    throw "Base ACE Music models not found in '$BaseModelsDir' (expected dit/ and decoder/). Launch base ACE Music once to download them first, or pass -BaseModelsDir."
}

if (-not $TargetDir) {
    $TargetDir = Join-Path $RepoDir "models-king-balance"
}
New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null

Write-Host "=== Installing longyu1315/king-balance-preview (LM-only overlay) ===" -ForegroundColor Cyan
Write-Host "Base models dir : $BaseModelsDir"
Write-Host "Target model dir: $TargetDir"

# Ensure huggingface_hub is available in .venv-xpu
& $VenvPy -c "import huggingface_hub" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing huggingface_hub into .venv-xpu..." -ForegroundColor Cyan
    & $VenvPy -m pip install --upgrade huggingface_hub
    if ($LASTEXITCODE -ne 0) { throw "Failed to install huggingface_hub" }
}

# Download only config.json + lm/* (~3.93 GB) directly into $TargetDir
$dlScript = @'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

dst = Path(sys.argv[1])
print(f"Downloading longyu1315/king-balance-preview (lm/* + config.json) into {dst} ...", flush=True)
snapshot_download(
    repo_id="longyu1315/king-balance-preview",
    local_dir=str(dst),
    allow_patterns=["config.json", "lm/*", "lm/**/*"],
)
assert (dst / "lm" / "model.safetensors").exists(), "Missing lm/model.safetensors after download!"
assert (dst / "lm" / "loop" / "weights.safetensors").exists(), "Missing lm/loop/weights.safetensors after download!"
print("Download verified cleanly!", flush=True)
'@

$dlScript | & $VenvPy - $TargetDir
if ($LASTEXITCODE -ne 0) { throw "Failed downloading longyu1315/king-balance-preview" }

# Create zero-copy Windows directory junctions to shared dit/, decoder/, drafter/
foreach ($sub in @("dit", "decoder", "drafter")) {
    $srcSub = Join-Path $BaseModelsDir $sub
    $dstSub = Join-Path $TargetDir $sub
    if ((Test-Path $srcSub) -and -not (Test-Path $dstSub)) {
        Write-Host "Linking shared $sub/ -> $srcSub" -ForegroundColor Green
        cmd /c mklink /J "`"$dstSub`"" "`"$srcSub`"" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Failed creating junction for $sub" }
    }
}

Write-Host "`nKing Balance Preview installed!" -ForegroundColor Green
Write-Host "Launch with:" -ForegroundColor Yellow
Write-Host "  .\Launch-ACE-Music-B580.ps1 -Mode xpu -Bits 4 -Model king-balance -Restart"
Write-Host "  (Or double-click Launch-ACE-Music-B580-KingBalance.bat)"
Write-Host "Tip: king-balance-preview was fine-tuned for no-abc mode; keep ABC Score OFF in Compose." -ForegroundColor Cyan
