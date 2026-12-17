param(
    [ValidateSet("xpu", "xpu-lowvram", "xpu-int8", "xpu-staged", "xpu-staged-int8", "hybrid", "vulkan")]
    [string]$Mode = "xpu",

    [ValidateSet(4, 8, 16)]
    [int]$Bits = 4,

    [ValidateSet(1, 2, 3)]
    [int]$LoopDepth = 2,

    [ValidateSet("flash", "king-balance")]
    [string]$Model = "flash",

    [string]$ModelsDir = "",

    [switch]$Restart,
    [switch]$WebOnly,
    [switch]$ServiceOnly
)

$ErrorActionPreference = "Stop"

$RepoDir = $PSScriptRoot
if (-not $ModelsDir) {
    if ($Model -eq "king-balance") {
        $ModelsDir = @(
            $env:ACEMUSIC_KING_BALANCE_DIR,
            (Join-Path $RepoDir "models-king-balance"),
            (Join-Path $env:USERPROFILE ".cache\acemusic_king_balance")
        ) | Where-Object { $_ -and (Test-Path (Join-Path $_ "lm\model.safetensors")) } | Select-Object -First 1
        if (-not $ModelsDir) {
            throw "King Balance model weights not found. Run .\Install-King-Balance-B580.ps1 first (or pass -ModelsDir)."
        }
    } else {
        $ModelsDir = Join-Path $RepoDir "models"
    }
}
$OutDir = Join-Path $RepoDir "outputs"
$AcemusicExe = @(
    (Join-Path $env:USERPROFILE ".local\bin\acemusic.exe"),
    (Join-Path $RepoDir ".venv-xpu\Scripts\acemusic.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $AcemusicExe) {
    $cmdFound = Get-Command acemusic -ErrorAction SilentlyContinue
    if ($cmdFound) { $AcemusicExe = $cmdFound.Source }
}
if (-not $AcemusicExe) {
    throw "Could not find acemusic.exe. Run .\Setup-ACE-Music-B580.ps1 or install the ACE Music Windows app first."
}

if (-not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}

# Core Intel Arc B580 (Xe2-HPG) & Windows WDDM runtime configuration
$env:ACEMUSIC_PYTHON = Join-Path $RepoDir ".venv-xpu\Scripts\python.exe"
$env:ACEMUSIC_CPP_DIR = Join-Path $env:USERPROFILE ".local\share\acemusic\cpp"
$env:VK_LOADER_LAYERS_DISABLE = "~implicit~"
$env:TRITON_CACHE_DIR = Join-Path $RepoDir ".triton-cache"
$env:ACEMUSIC_XPU_KERNELS = "1"
$env:ACEMUSIC_NANOVLLM_SPLIT_KV = "1"
$env:ACEMUSIC_DECODER_GRAPH = "0"
$env:ACEMUSIC_DECODER_CHUNK = "64"
$env:ACEMUSIC_BATCHED_CFG = "1"
$env:ACEMUSIC_PARK_ENCODERS = "1"
$env:ACEMUSIC_ENCODER_BITS = "8"
$env:ACEMUSIC_NANOVLLM_SPLIT_VOCAB = "1"
$env:ACEMUSIC_LM_CONTEXT = "24576"
$env:ACEMUSIC_CAPTION_MODE = "hybrid"
$env:ACEMUSIC_VOCAL_PROMPT_BLEND = "0.20"
$env:ACEMUSIC_LOOP_DEPTH = "$LoopDepth"
$env:ACEMUSIC_DEFAULT_ABC = if ($Model -eq "king-balance") { "0" } else { "1" }

switch ($Mode) {
    "xpu" {
        $env:ACEMUSIC_LOW_VRAM = "0"
        $env:ACEMUSIC_AUDIO_VRAM_GIB = "5.8"
        $env:ACEMUSIC_LM_VRAM_GIB = if ($Bits -eq 8) { "3.7" } else { "2.9" }
        $ServiceArgs = @("--backend", "pytorch", "--audio-device", "xpu", "--lm-backend", "nanovllm", "--lm-device", "xpu", "--bits", "$Bits")
    }
    "xpu-lowvram" {
        $env:ACEMUSIC_LOW_VRAM = "1"
        $env:ACEMUSIC_AUDIO_VRAM_GIB = "4.8"
        $env:ACEMUSIC_LM_VRAM_GIB = "2.9"
        $ServiceArgs = @("--backend", "pytorch", "--audio-device", "xpu", "--lm-backend", "nanovllm", "--lm-device", "xpu", "--bits", "$Bits")
    }
    "xpu-int8" {
        $env:ACEMUSIC_LOW_VRAM = "1"
        $env:ACEMUSIC_AUDIO_VRAM_GIB = "4.5"
        $env:ACEMUSIC_LM_VRAM_GIB = "3.4"
        $ServiceArgs = @("--backend", "pytorch", "--audio-device", "xpu", "--lm-backend", "nanovllm", "--lm-device", "xpu", "--bits", "8")
    }
    "xpu-staged" {
        $env:ACEMUSIC_LOW_VRAM = "0"
        $env:ACEMUSIC_AUDIO_VRAM_GIB = "8.5"
        $env:ACEMUSIC_LM_VRAM_GIB = if ($Bits -eq 8) { "7.5" } else { "6.5" }
        $ServiceArgs = @("--backend", "pytorch", "--audio-device", "xpu", "--lm-backend", "nanovllm", "--lm-device", "xpu", "--staged", "--bits", "$Bits")
    }
    "xpu-staged-int8" {
        $env:ACEMUSIC_LOW_VRAM = "0"
        $env:ACEMUSIC_AUDIO_VRAM_GIB = "8.5"
        $env:ACEMUSIC_LM_VRAM_GIB = "7.5"
        $ServiceArgs = @("--backend", "pytorch", "--audio-device", "xpu", "--lm-backend", "nanovllm", "--lm-device", "xpu", "--staged", "--bits", "8")
    }
    "hybrid" {
        $env:ACEMUSIC_LOW_VRAM = "1"
        $env:ACEMUSIC_AUDIO_VRAM_GIB = "4.8"
        Remove-Item Env:ACEMUSIC_LM_VRAM_GIB -ErrorAction SilentlyContinue
        $ServiceArgs = @("--backend", "pytorch", "--audio-device", "xpu", "--lm-backend", "cpp", "--bits", "$Bits")
    }
    "vulkan" {
        Remove-Item Env:ACEMUSIC_LOW_VRAM -ErrorAction SilentlyContinue
        Remove-Item Env:ACEMUSIC_AUDIO_VRAM_GIB -ErrorAction SilentlyContinue
        Remove-Item Env:ACEMUSIC_LM_VRAM_GIB -ErrorAction SilentlyContinue
        $ServiceArgs = @("--backend", "cpp")
    }
}

$ServiceUrl = "http://127.0.0.1:23765"
$Running = $false
try {
    $null = Invoke-RestMethod -Uri "$ServiceUrl/api/info" -TimeoutSec 2
    $Running = $true
} catch {
    $Running = $false
}

$EffectiveBits = if ($Mode -in @("xpu-int8", "xpu-staged-int8")) { 8 } else { $Bits }
if ($Running -and $Restart) {
    Write-Host "Stopping existing ACE Music service to switch configuration (Model=$Model, Mode=$Mode)..." -ForegroundColor Yellow
    & $AcemusicExe service stop | Out-Null
    Start-Sleep -Seconds 2
    $Running = $false
}
if (-not $Running) {
    Write-Host "Starting ACE Music B580 service (Model=$Model, Mode=$Mode, Bits=$EffectiveBits, ModelsDir=$ModelsDir)..." -ForegroundColor Cyan
    if ($Model -eq "king-balance") {
        Write-Host "  Note: king-balance-preview is tuned for no-abc mode (keep ABC Score OFF in Compose)." -ForegroundColor Yellow
    }
    $cmd = @("service", "start") + $ServiceArgs + @("--models", $ModelsDir, "--out", $OutDir)
    & $AcemusicExe @cmd
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to start ACE Music service (exit $LASTEXITCODE)."
    }
} else {
    Write-Host "ACE Music service is already running at $ServiceUrl (pass -Restart to switch Model/Mode)" -ForegroundColor Green
}

if ($ServiceOnly) {
    return
}

$DesktopExe = @(
    (Join-Path $env:LOCALAPPDATA "ACE Music\acemusic-desktop.exe"),
    (Join-Path $env:LOCALAPPDATA "Programs\ACE Music\acemusic-desktop.exe"),
    (Join-Path $env:LOCALAPPDATA "ACE Music\ACE Music.exe"),
    (Join-Path $env:LOCALAPPDATA "Programs\ACE Music\ACE Music.exe"),
    (Join-Path $env:ProgramFiles "ACE Music\acemusic-desktop.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $DesktopExe) {
    $found = Get-ChildItem -Path $env:LOCALAPPDATA -Filter "acemusic-desktop.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { $DesktopExe = $found.FullName }
}

if ($WebOnly -or -not $DesktopExe) {
    Write-Host "Opening Web UI at $ServiceUrl ..." -ForegroundColor Cyan
    Start-Process $ServiceUrl
} else {
    Write-Host "Launching ACE Music Desktop App ($DesktopExe)..." -ForegroundColor Cyan
    Start-Process -FilePath $DesktopExe
}
