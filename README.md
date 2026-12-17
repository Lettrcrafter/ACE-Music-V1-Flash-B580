<h1 align="center">ACE Music V1 Flash — Intel Arc B580 (XPU) Tuning & Instrumental Production Guide</h1>
<h3 align="center">Up to 5.57× Faster Than Vulkan (2.76× Real-Time) on an Intel Arc B580 12 GB — Built for Local 48 kHz Instrumental Production (v0.3.1)</h3>

> **Disclaimer — Focused on Instrumental Music:** This repository, its B580 tuning presets, and its production guide are **specifically focused on generating studio-grade instrumental music**. While ACE Music v1 Flash excels at 48 kHz lossless instrumentals, **AI-generated vocals still contain noticeable AI artifacts** (high-frequency fuzz, sibilant buzz, and synthetic phrasing quirks). For release-quality vocal songs, export clean lossless `.flac` instrumentals and track real human vocals or dedicated vocal stems in your DAW.

> **Upstream Attribution:** This repository is an **Intel Arc B580 (`Xe2-HPG / XPU`) optimization fork** of **[ACE-Music/ACE-Music-V1-Flash (`v0.3.1`)](https://github.com/ACE-Music/ACE-Music-V1-Flash)** (Apache-2.0). All base model architecture, weights, and original CLI/Desktop software belong to the ACE Music team. The original upstream README is archived at [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md).

---

## Intel Arc B580 Benchmarks (Windows 11, 12 GB GDDR6)

Out of the box on Windows, stock Vulkan (`--backend cpp`) stalls at **36–38 s per audio decoder window** (`0.50×` real-time). Our custom Intel Arc B580 fork adds native **PyTorch XPU kernels** (`acemusic/backend/pytorch/xpu_kernels.py`), **on-the-fly INT4/INT8 NanoVLLM quantization on XPU**, **split-KV/split-vocab attention**, **64-frame chunked XPU audio decoding**, **batched CFG**, **8-bit parked text encoders**, and **Windows WDDM VRAM cliff guardrails**:

| Mode (Intel Arc B580 12 GB) | Song Length | Generation Time | Speed vs. Real-Time | vs. Vulkan | Peak Dedicated VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stock Vulkan (`--backend cpp`) | 30 s | `50.33 s` | `0.60×` | `1.00×` | `10.76 GiB` |
| Stock Vulkan (`--backend cpp`) | 90 s | `181.04 s` | `0.50×` | `1.00×` | `10.76 GiB` |
| **B580 XPU INT4 Resident (`-Mode xpu`)** | **30 s** | **`12.94 s`** | **`2.32×`** | **`3.89× faster`** | **`10.11 GiB`** |
| **B580 XPU INT4 Resident (`-Mode xpu`)** | **90 s** | **`32.48 s`** | **`2.76×`** | **`5.57× faster`** | **`10.19 GiB`** |
| **B580 XPU INT4 Resident (`-Mode xpu`)** | **6 m 30 s (`390 s`)** | **`158.57 s`** | **`2.46×`** | **Flat VRAM** | **`10.08 GiB`** |
| B580 XPU Low-VRAM (`-Mode xpu-lowvram`) | 90 s | `40.19 s` | `2.22×` | `4.50× faster` | **`6.14 GiB`** |
| B580 XPU Staged (`-Mode xpu-staged`) | 90 s | `67.07 s` | `1.34×` | `2.70× faster` | `7.39 GiB` |

---

## ACE Music V1 Flash vs. King Balance Preview — 5-Genre Video Comparisons

Using the **exact same prompts, structure tags, seeds, `no-abc` mode, and Intel Arc B580 (`v0.3.1`, XPU INT4, `LoopDepth=2`)**, we benchmarked official **ACE Music v1 Flash (Base)** head-to-head against **[`longyu1315/king-balance-preview`](https://huggingface.co/longyu1315/king-balance-preview)** across 5 contrasting instrumental genres.

**Key Measurement:** Across all 5 identical prompts/seeds, **King Balance Preview increased macro dynamic range (Loudness Range / LRA) on 5 out of 5 genres — averaging `7.60 LU` vs. `4.66 LU` (+63% wider musical dynamics)** at virtually identical **~1.9×–2.0× real-time** generation speed on the Intel Arc B580.

Click any thumbnail or video link below to watch/download the **1920×1080 60-second A/B visualizer comparison (30 s Base Flash → 30 s King Balance)** with live 48-band spectrum, dual waveforms, and real DSP telemetry:

| # | Genre & Seed | Dynamic Range (LRA) Flash → King | Stereo Width Flash → King | B580 Speed (75 s) | 1080p A/B Visualizer Video |
| :-: | :--- | :---: | :---: | :---: | :---: |
| **1** | **Gothenburg Melodic Death Metal** (`168 BPM`, `D min`, seed `4101`) | `2.62 LU` → **`3.09 LU`** (`+0.47`) | `31.0%` → **`34.7%`** | `1.97×` / **`2.05× RT`** | [Watch / Download MP4 (11.7 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/01_melodic_death_metal_Flash_vs_KingBalance.mp4) |
| **2** | **Modern Progressive Metal / Djent** (`126 BPM`, `F# min`, seed `4202`) | `4.00 LU` → **`6.41 LU`** (`+2.41`) | `23.3%` → `20.3%` | `1.98×` / `1.91× RT` | [Watch / Download MP4 (11.8 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/02_prog_metal_djent_Flash_vs_KingBalance.mp4) |
| **3** | **Cinematic Hybrid Orchestral** (`110 BPM`, `D min`, seed `4303`) | `9.23 LU` → **`17.62 LU`** (`+8.39`) | `32.5%` → `25.7%` | `2.04×` / `1.92× RT` | [Watch / Download MP4 (9.9 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/03_cinematic_orchestral_Flash_vs_KingBalance.mp4) |
| **4** | **Cyberpunk Darksynth / Synthwave** (`112 BPM`, `C min`, seed `4404`) | `3.04 LU` → **`6.01 LU`** (`+2.97`) | `21.8%` → `16.5%` | `1.80×` / **`1.90× RT`** | [Watch / Download MP4 (10.8 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/04_cyberpunk_synthwave_Flash_vs_KingBalance.mp4) |
| **5** | **Late-Night Lo-Fi Neo-Soul / Rhodes** (`86 BPM`, `Eb maj`, seed `4505`) | `4.42 LU` → **`4.85 LU`** (`+0.43`) | `4.0%` → **`6.3%`** | `1.84×` / **`1.85× RT`** | [Watch / Download MP4 (7.7 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/05_lofi_neosoul_rhodes_Flash_vs_KingBalance.mp4) |

<p align="center">
  <a href="https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/01_melodic_death_metal_Flash_vs_KingBalance.mp4">
    <img src="docs/media/01_melodic_death_metal_Flash_vs_KingBalance.png" width="48%" alt="Melodic Death Metal Flash vs King Balance Visualizer" />
  </a>
  <a href="https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/03_cinematic_orchestral_Flash_vs_KingBalance.mp4">
    <img src="docs/media/03_cinematic_orchestral_Flash_vs_KingBalance.png" width="48%" alt="Cinematic Orchestral Flash vs King Balance Visualizer" />
  </a>
</p>

> **Full breakdown, all 5 visual previews, exact prompts, and King Balance `no-abc` tips:** See **[`docs/FLASH_VS_KING_BALANCE_AND_BUSINESS_GUIDE.md`](docs/FLASH_VS_KING_BALANCE_AND_BUSINESS_GUIDE.md)**.

---

## Business & Content Creation Use Cases (Audio-Only Examples)

Running **ACE Music v0.3.1 + King Balance** locally on an Intel Arc B580 12 GB (`$249` MSRP / `~$600–$800` current street) lets podcasters, YouTubers, agencies, and indie studios generate unlimited custom **48 kHz lossless** beds in **22–34 seconds** — zero stock-music subscription fees, zero per-track licensing waits, and complete control over BPM, key, and duration:

| Business Use Case | Generated On B580 | Broadcast Metrics | Why It Works | Audio-Only Example (320k MP3) |
| :--- | :---: | :---: | :--- | :---: |
| **1. Podcast Intro & Show Bumper** | `45 s` in `23.4 s` (`1.92× RT`) | `-15.4 LUFS` · `17.1 dB` crest | Crisp instant hook & clean resolving button outro for host voice-in | [Listen / Download MP3](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/01_podcast_intro_bumper.mp3) |
| **2. Talk-Over / Voiceover Bed** | `60 s` in `32.6 s` (`1.84× RT`) | `-15.6 LUFS` · **`184 Hz` centroid** | Warm low-mid Rhodes bed with uncluttered `500 Hz–3 kHz` vocal pocket | [Listen / Download MP3](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/02_talkover_voiceover_bed.mp3) |
| **3. Product Launch / B-Roll Commercial** | `45 s` in `22.7 s` (`1.98× RT`) | `-15.5 LUFS` · `6.2 LU` LRA | Sleek rhythmic synth pluck build + crisp hit points for video cuts | [Listen / Download MP3](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/03_product_launch_commercial_broll.mp3) |
| **4. YouTube Documentary Underscore** | `60 s` in `34.0 s` (`1.75× RT`) | `-15.6 LUFS` · **`156 Hz` centroid** | Subtle felt piano & cello pulse that sustains focus behind narration | [Listen / Download MP3](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/04_youtube_documentary_underscore.mp3) |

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
# (Or double-click Launch-ACE-Music-B580.bat — stop anytime with Stop-ACE-Music.bat)
```

---

## Optional Model Swap: `king-balance-preview`

Want stronger dynamic arcs (`+63%` average LRA), punchier transients, and richer instrumental texture? This fork includes one-command support for the community ACE Music v1 Flash LM fine-tune **[`longyu1315/king-balance-preview`](https://huggingface.co/longyu1315/king-balance-preview)** (`ace-music-v1-flash-community-license`):

```powershell
# 1. Download ONLY the updated lm/ weights (~3.93 GB) and link shared dit/decoder weights (saves ~6 GB)
.\Install-King-Balance-B580.ps1

# 2. Launch with King Balance active (IMPORTANT: use Audio Only / ABC Score OFF in Compose)
.\Launch-ACE-Music-B580.ps1 -Mode xpu -Bits 4 -Model king-balance -Restart
# (Or double-click Launch-ACE-Music-B580-KingBalance.bat)
```

> **Important `king-balance-preview` Rule:** `king-balance-preview` was fine-tuned exclusively in **`no-abc` (Audio Only)** mode. Always keep **ABC Score OFF** in the Web UI when generating with King Balance—enabling Score + Audio causes the LM to loop indefinitely in the ABC stage. Switch back to `-Model flash` whenever you want ABC Score + Audio generation.

---

## Guides & Included Tools

- **[Flash vs. King Balance Comparison & Business Use-Case Playbook](docs/FLASH_VS_KING_BALANCE_AND_BUSINESS_GUIDE.md)** — All 5 A/B visualizer video comparisons, full DSP telemetry tables, all 4 business/creator audio-only examples, and exact copy-paste prompts.
- **[Intel Arc B580 Tuning & Engineering Guide](docs/B580_TUNING_GUIDE.md)** — Every hardware optimization, all 7 launch modes (`xpu`, `xpu-lowvram`, `xpu-int8`, `xpu-staged`, `xpu-staged-int8`, `hybrid`, `vulkan`), environment variable reference, King Balance setup, and Windows WDDM troubleshooting.
- **[Studio Instrumental Music Production Guide](docs/INSTRUMENTAL_PRODUCTION_GUIDE.md)** — How to prevent phantom vocalizations (`[Instrumental]` + section tags), the 7-part studio prompt formula, `LoopDepth` tuning, ABC chord/melody locking, and 48 kHz `.flac` DAW mixing tips.
- **[Starter & Comparison Presets](presets/)** — [`instrumental_starter_presets.json`](presets/instrumental_starter_presets.json) + [`flash_vs_king_balance_and_business_presets.json`](presets/flash_vs_king_balance_and_business_presets.json).
- **Portable Windows Scripts:** [`Setup-ACE-Music-B580.ps1`](Setup-ACE-Music-B580.ps1), [`Launch-ACE-Music-B580.ps1`](Launch-ACE-Music-B580.ps1), [`Launch-ACE-Music-B580.bat`](Launch-ACE-Music-B580.bat), [`Install-King-Balance-B580.ps1`](Install-King-Balance-B580.ps1), [`Launch-ACE-Music-B580-KingBalance.bat`](Launch-ACE-Music-B580-KingBalance.bat), and [`Stop-ACE-Music.bat`](Stop-ACE-Music.bat).

---

## What Changed vs. Upstream `ACE-Music/ACE-Music-V1-Flash`

- **Native Intel Arc B580 (`xpu`) Acceleration on `v0.3.1`:** Custom XPU kernels (`xpu_kernels.py`), on-the-fly INT4/INT8 NanoVLLM quantization (`nanovllm/quant.py`, `lm_nanovllm.py`), 64-frame chunked XPU audio decoding (`audio_decoder.py`), batched CFG (`dit.py`, `dit_model.py`), WDDM VRAM budgeting (`host/accelerator.py`), and `ACEMUSIC_DEFAULT_ABC` (`options.py`) for `king-balance-preview`.
- **License:** Code follows upstream [Apache License 2.0](LICENSE). Model weights follow their respective upstream model licenses (`ACE-Music/ACE-Music-V1-Flash` and `longyu1315/king-balance-preview`). See [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) for full upstream documentation.
