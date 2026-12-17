<h1 align="center">ACE Music V1 Flash â€” Intel Arc B580 (XPU) Tuning & Instrumental Production Guide</h1>
<h3 align="center">Up to 5.57Ã— Faster Than Vulkan (2.76Ã— Real-Time) on a $249 Intel Arc B580 12 GB â€” Built for Local 48 kHz Instrumental Production</h3>

> **Disclaimer â€” Focused on Instrumental Music:** This repository, its B580 tuning presets, and its production guide are **specifically focused on generating studio-grade instrumental music**. While ACE Music v1 Flash excels at 48 kHz lossless instrumentals, **AI-generated vocals still contain noticeable AI artifacts** (high-frequency fuzz, sibilant buzz, and synthetic phrasing quirks). For release-quality vocal songs, export clean lossless `.flac` instrumentals and track real human vocals or dedicated vocal stems in your DAW.

> **Upstream Attribution:** This repository is an **Intel Arc B580 (`Xe2-HPG / XPU`) optimization fork** of **[ACE-Music/ACE-Music-V1-Flash (`v0.2.0`)](https://github.com/ACE-Music/ACE-Music-V1-Flash)** (Apache-2.0). All base model architecture, weights, and original CLI/Desktop software belong to the ACE Music team. The original upstream README is archived at [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md).

---

## Intel Arc B580 Benchmarks (Windows 11, 12 GB GDDR6)

Out of the box on Windows, stock Vulkan (`--backend cpp`) stalls at **36â€“38 s per audio decoder window** (`0.50Ã—` real-time). Our custom Intel Arc B580 fork adds native **PyTorch XPU kernels** (`acemusic/backend/pytorch/xpu_kernels.py`), **on-the-fly INT4/INT8 NanoVLLM quantization on XPU**, **split-KV/split-vocab attention**, **64-frame chunked XPU audio decoding**, **batched CFG**, **8-bit parked text encoders**, and **Windows WDDM VRAM cliff guardrails**:

| Mode (Intel Arc B580 12 GB) | Song Length | Generation Time | Speed vs. Real-Time | vs. Vulkan | Peak Dedicated VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stock Vulkan (`--backend cpp`) | 30 s | `50.33 s` | `0.60Ã—` | `1.00Ã—` | `10.76 GiB` |
| Stock Vulkan (`--backend cpp`) | 90 s | `181.04 s` | `0.50Ã—` | `1.00Ã—` | `10.76 GiB` |
| **B580 XPU INT4 Resident (`-Mode xpu`)** | **30 s** | **`12.94 s`** | **`2.32Ã—`** | **`3.89Ã— faster`** | **`10.11 GiB`** |
| **B580 XPU INT4 Resident (`-Mode xpu`)** | **90 s** | **`32.48 s`** | **`2.76Ã—`** | **`5.57Ã— faster`** | **`10.19 GiB`** |
| **B580 XPU INT4 Resident (`-Mode xpu`)** | **6 m 30 s (`390 s`)** | **`158.57 s`** | **`2.46Ã—`** | **Flat VRAM** | **`10.08 GiB`** |
| B580 XPU Low-VRAM (`-Mode xpu-lowvram`) | 90 s | `40.19 s` | `2.22Ã—` | `4.50Ã— faster` | **`6.14 GiB`** |
| B580 XPU Staged (`-Mode xpu-staged`) | 90 s | `67.07 s` | `1.34Ã—` | `2.70Ã— faster` | `7.39 GiB` |

---

## Quick Start (Windows 11 + Intel Arc B580)

```powershell
# 1. Clone this B580-tuned repository
git clone https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580.git
cd ACE-Music-V1-Flash-B580

# 2. Install the ACE Music Windows app / CLI (downloads base models on first run)
irm https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.ps1 | iex

# 3. Create the isolated PyTorch XPU environment (.venv-xpu) and verify your B580
.\Setup-ACE-Music-B580.ps1

# 4. Launch tuned B580 service + Desktop/Web UI (2.76x real-time, INT4)
.\Launch-ACE-Music-B580.ps1 -Mode xpu -Bits 4 -LoopDepth 2
# (Or double-click Launch-ACE-Music-B580.bat â€” stop anytime with Stop-ACE-Music.bat)
```

---

## Optional Model Swap: `king-balance-preview`

Want stronger spatial soundstage, richer instrumental texture, and ~2Ã— higher within-prompt stylistic diversity? This fork includes one-command support for the community ACE Music v1 Flash LM fine-tune **[`longyu1315/king-balance-preview`](https://huggingface.co/longyu1315/king-balance-preview)** (`ace-music-v1-flash-community-license`):

```powershell
# 1. Download ONLY the updated lm/ weights (~3.93 GB) and link shared dit/decoder weights (saves ~6 GB)
.\Install-King-Balance-B580.ps1

# 2. Launch with King Balance active (keep ABC Score OFF in Compose; API/CLI defaults to no-abc)
.\Launch-ACE-Music-B580.ps1 -Mode xpu -Bits 4 -Model king-balance -Restart
# (Or double-click Launch-ACE-Music-B580-KingBalance.bat)
```

---

## Guides & Included Tools

- âš¡ **[Intel Arc B580 Tuning & Engineering Guide](docs/B580_TUNING_GUIDE.md)** â€” Every hardware optimization, all 7 launch modes (`xpu`, `xpu-lowvram`, `xpu-int8`, `xpu-staged`, `xpu-staged-int8`, `hybrid`, `vulkan`), environment variable reference, King Balance setup, and Windows WDDM troubleshooting.
- ðŸŽ¹ **[Studio Instrumental Music Production Guide](docs/INSTRUMENTAL_PRODUCTION_GUIDE.md)** â€” How to prevent phantom vocalizations (`[Instrumental]` + section tags), the 7-part studio prompt formula, `LoopDepth` tuning, ABC chord/melody locking, and 48 kHz `.flac` DAW mixing tips.
- ðŸŽ›ï¸ **[8-Genre Instrumental Starter Presets](presets/instrumental_starter_presets.json)** â€” Ready-to-use prompts for Indie Synth-Pop, Cinematic Hybrid Score, Nordic Melodic Metal, Lo-Fi Rhodes, Liquid DnB, Tokyo City Pop, Acoustic Fingerstyle Folk, and Darksynth.
- ðŸ› ï¸ **Portable Windows Scripts:** [`Setup-ACE-Music-B580.ps1`](Setup-ACE-Music-B580.ps1), [`Launch-ACE-Music-B580.ps1`](Launch-ACE-Music-B580.ps1), [`Launch-ACE-Music-B580.bat`](Launch-ACE-Music-B580.bat), [`Install-King-Balance-B580.ps1`](Install-King-Balance-B580.ps1), [`Launch-ACE-Music-B580-KingBalance.bat`](Launch-ACE-Music-B580-KingBalance.bat), and [`Stop-ACE-Music.bat`](Stop-ACE-Music.bat).

---

## What Changed vs. Upstream `ACE-Music/ACE-Music-V1-Flash`

- **28 modified/added backend Python files** (`+3,607 / -376` lines) enabling native Intel Arc B580 (`xpu`) kernels (`xpu_kernels.py`), on-the-fly INT4/INT8 NanoVLLM quantization (`nanovllm/quant.py`, `lm_nanovllm.py`), chunked XPU audio decoding (`audio_decoder.py`), batched CFG (`dit.py`, `dit_model.py`), WDDM VRAM budgeting (`host/accelerator.py`), and `ACEMUSIC_DEFAULT_ABC` (`options.py`) for `king-balance-preview`.
- **License:** Code follows upstream [Apache License 2.0](LICENSE). Model weights follow their respective upstream model licenses (`ACE-Music/ACE-Music-V1-Flash` and `longyu1315/king-balance-preview`). See [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) for full upstream documentation.
