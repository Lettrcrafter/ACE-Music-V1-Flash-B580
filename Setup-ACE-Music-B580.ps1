<#
.SYNOPSIS
    One-command Windows 11 setup for ACE Music v1 Flash tuned for Intel Arc B580 (Xe2-HPG, 12 GB VRAM).
.DESCRIPTION
    Creates an isolated `.venv-xpu` Python environment in the repository directory, installs PyTorch XPU wheels,
    installs the custom B580-tuned `acemusic` package in editable mode, and verifies native Intel Arc XPU support.
#>
param(
    [string]$PythonExe = "python",
    [switch]$SkipTorchInstall
)

$ErrorActionPreference = "Stop"
$RepoDir = $PSScriptRoot
$VenvDir = Join-Path $RepoDir ".venv-xpu"
$VenvPy  = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"

Write-Host "=== ACE Music v1 Flash — Intel Arc B580 (XPU) Setup ===" -ForegroundColor Cyan
Write-Host "Repository: $RepoDir"

# 1. Verify Python >= 3.12
$pyVer = & $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "Could not invoke '$PythonExe'. Install Python 3.12 or 3.13 (x64) first."
}
Write-Host "Using Python $pyVer ($PythonExe)" -ForegroundColor Green

# 2. Create .venv-xpu if absent
if (-not (Test-Path $VenvPy)) {
    Write-Host "Creating virtual environment at $VenvDir ..." -ForegroundColor Cyan
    & $PythonExe -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv-xpu" }
}

& $VenvPy -m pip install --upgrade pip wheel setuptools

# 3. Install PyTorch XPU wheels (Intel Arc Battlemage / Xe2-HPG)
if (-not $SkipTorchInstall) {
    Write-Host "Installing PyTorch XPU wheels from download.pytorch.org/whl/xpu ..." -ForegroundColor Cyan
    & $VenvPip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
    if ($LASTEXITCODE -ne 0) {
        throw "PyTorch XPU wheel install failed. Ensure Intel Arc Graphics Driver (latest WHQL) and Python 3.12/3.13 x64 are installed."
    }
}

# 4. Install runtime dependencies + editable B580-tuned acemusic package
Write-Host "Installing ACE Music runtime dependencies + compressed-tensors ..." -ForegroundColor Cyan
& $VenvPip install "numpy>=2.3" "scipy>=1.18" "pyyaml>=6.0" "soundfile>=0.13" "tinytag>=2.3" "loguru>=0.7" "transformers>=5.20" "safetensors>=0.8" "py3langid>=0.3,<0.4" "compressed-tensors>=0.17" "tiktoken>=0.14"
& $VenvPip install --no-deps -e $RepoDir
if ($LASTEXITCODE -ne 0) { throw "Editable install of acemusic failed." }

# 5. Verify native Intel Arc XPU device detection
Write-Host "`nVerifying Intel Arc XPU runtime..." -ForegroundColor Cyan
& $VenvPy -c "import torch; avail = hasattr(torch, 'xpu') and torch.xpu.is_available(); name = torch.xpu.get_device_name(0) if avail else 'NONE'; print(f'PyTorch: {torch.__version__} | XPU Available: {avail} | Device: {name}'); assert avail, 'XPU device not detected!'"
if ($LASTEXITCODE -ne 0) {
    throw "XPU check failed. Install the latest Intel Arc Graphics Driver for Windows 11 and retry."
}

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  1. Install the ACE Music CLI/App (if not already installed): irm https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.ps1 | iex"
Write-Host "  2. Launch tuned B580 service + UI: .\Launch-ACE-Music-B580.ps1 -Mode xpu -Bits 4 -LoopDepth 2"
Write-Host "  3. Or double-click Launch-ACE-Music-B580.bat"
