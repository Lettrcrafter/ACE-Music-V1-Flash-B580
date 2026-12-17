# Intel Arc B580 (Xe2-HPG, 12 GB) — Tuning & Optimization Guide

This guide documents every hardware-level optimization, Windows WDDM VRAM guardrail, and launch mode built into this **Intel Arc B580 (`xpu`) fork of ACE Music v1 Flash (`v0.3.1`)**.

> **TL;DR:** Out of the box on Windows, running ACE Music v1 Flash via the Vulkan (`cpp`) backend hits a **36–38 s per-window audio decoder bottleneck** (`0.50×` real-time on a 90 s song). With our native PyTorch XPU kernels, INT4 NanoVLLM quantization, split-KV/split-vocab attention, and 64-frame chunked XPU audio decoding, an Intel Arc B580 generates **48 kHz lossless stereo songs at up to `2.76×` real-time (`5.57×` faster than Vulkan)** with **zero WDDM shared-RAM spill**—even on full **6 m 30 s (`390 s`)** tracks.

---

## 1. Verified Intel Arc B580 Benchmarks (Windows 11, 12 GB GDDR6)

All measurements below were captured end-to-end on a stock **Intel Arc B580 12 GB** (`Xe2-HPG`, Windows 11 WDDM) generating 48 kHz stereo FLAC audio:

| Backend / Tuning Mode | Song Length | Generation Time | Speed vs. Real-Time | Speedup vs. Vulkan | Peak Dedicated VRAM | Decoder Window |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock Vulkan (`--backend cpp`) | 30 s | `50.33 s` | `0.60×` (`RTF 1.678`) | `1.00×` | `10.76 GiB` | `36.30 s` |
| Stock Vulkan (`--backend cpp`) | 90 s | `181.04 s` | `0.50×` (`RTF 2.014`) | `1.00×` | `10.76 GiB` | `38.09 s` |
| B580 XPU `v1` INT4 Resident | 30 s | `14.12 s` | `2.12×` (`RTF 0.471`) | `3.56×` | `8.63 GiB` | `1.87 s` |
| B580 XPU `v1` INT4 Resident | 90 s | `35.15 s` | `2.54×` (`RTF 0.393`) | `5.15×` | `8.63 GiB` | `2.64 s` |
| **B580 XPU `v2` INT4 Resident (`xpu`)** | **30 s** | **`12.94 s`** | **`2.32×` (`RTF 0.431`)** | **`3.89×`** | **`10.11 GiB`** | **`1.85 s`** |
| **B580 XPU `v2` INT4 Resident (`xpu`)** | **90 s** | **`32.48 s`** | **`2.76×` (`RTF 0.362`)** | **`5.57×`** | **`10.19 GiB`** | **`2.99 s`** |
| **B580 XPU `v2` INT4 Resident (`xpu`)** | **390 s (6 m 30 s)** | **`158.57 s`** | **`2.46×` (`RTF 0.407`)** | **—** | **`10.08 GiB`** | **`3.39 s`** |
| B580 XPU Low-VRAM (`xpu-lowvram`, INT4) | 90 s | `40.19 s` | `2.22×` (`RTF 0.450`) | `4.50×` | **`6.14 GiB`** | `1.90 s` |
| B580 XPU Staged (`xpu-staged`, INT4) | 90 s | `67.07 s` | `1.34×` (`RTF 0.749`) | `2.70×` | `7.39 GiB` | `2.70 s` |
| Hybrid (Vulkan LM + XPU Audio, INT4) | 90 s | `37.13 s` | `2.42×` (`RTF 0.413`) | `4.88×` | `6.35 GiB` | `2.73 s` |

> **Key takeaway:** Notice dedicated VRAM stays flat at **`10.08–10.19 GiB`** all the way from a 30-second sketch to a **6-minute-30-second** epic (`delta_shr_mib ≈ 232–239 MiB`, `wddm_cliff_detected = false`).

---

## 2. What Was Tuned Under the Hood for Battlemage (`Xe2-HPG`)

1. **Native XPU Kernel Suite (`acemusic/backend/pytorch/xpu_kernels.py`)**:
   - Dedicated Intel Arc XPU fast paths for attention, fused gated-delta/recurrence steps, normalization, and runtime synchronization (`torch.xpu.synchronize()`), avoiding CPU fallbacks on unsupported CUDA-only ops.
2. **NanoVLLM INT4 / INT8 Quantized LM on XPU (`acemusic/backend/pytorch/nanovllm/quant.py`, `lm_nanovllm.py`)**:
   - Unpacks `compressed-tensors` INT4/INT8 weights natively onto XPU with split-KV attention (`ACEMUSIC_NANOVLLM_SPLIT_KV=1`) and split-vocab projection (`ACEMUSIC_NANOVLLM_SPLIT_VOCAB=1`), achieving **`~74–82 plan tok/s`** and **`~154 music tok/s`** without overflowing 12 GB VRAM.
3. **19.6× Faster Chunked Audio Decoding (`ACEMUSIC_DECODER_CHUNK=64`, `ACEMUSIC_DECODER_GRAPH=0`)**:
   - Replaces Vulkan's 36–38 s per-window decode stall with chunked XPU ConvNeXt/waveform decoding (`1.85–2.99 s` per window), disabling CUDA-graph capture (`DECODER_GRAPH=0`) which is unsupported on Windows WDDM XPU.
4. **Batched CFG + 8-Bit Parked Text Encoders (`ACEMUSIC_BATCHED_CFG=1`, `ACEMUSIC_PARK_ENCODERS=1`, `ACEMUSIC_ENCODER_BITS=8`)**:
   - Batches unconditional + conditional DiT diffusion passes for higher Xe2 matrix-engine utilization while parking quantized 8-bit text encoders off the GPU once conditioning embeddings are computed—saving ~`700 MiB` of dedicated VRAM.
5. **Windows WDDM Cliff Guardrails (`ACEMUSIC_AUDIO_VRAM_GIB`, `ACEMUSIC_LM_VRAM_GIB`)**:
   - On Windows 11, exceeding ~10.8 GiB of dedicated VRAM on a 12 GB card triggers WDDM shared-system-RAM paging, causing an immediate 5–10× slowdown. Explicit per-stage VRAM caps keep resident `xpu` mode locked inside `10.1–10.2 GiB` peak dedicated VRAM.
6. **Clean Implicit Vulkan Layer Bypass (`VK_LOADER_LAYERS_DISABLE=~implicit~`)**:
   - Prevents Windows overlay/capture Vulkan layers (OBS, RTSS, Discord, vendor overlays) from crashing or stalling Vulkan/hybrid launches.

---

## 3. Launch Modes (`Launch-ACE-Music-B580.ps1`)

Run from PowerShell inside the repo root (or double-click `Launch-ACE-Music-B580.bat` for the default `xpu` INT4 mode):

```powershell
# Recommended daily driver (2.76x real-time, ~10.2 GiB peak VRAM)
.\Launch-ACE-Music-B580.ps1 -Mode xpu -Bits 4 -LoopDepth 2

# Browser-only (skip desktop app) or background API service only
.\Launch-ACE-Music-B580.ps1 -Mode xpu -Bits 4 -WebOnly
.\Launch-ACE-Music-B580.ps1 -Mode xpu -Bits 4 -ServiceOnly
```

| `-Mode` | LM Backend | Audio Backend | Quant | Peak VRAM | When to Use |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`xpu`** *(Default)* | NanoVLLM XPU | PyTorch XPU | INT4 (`-Bits 4`) | `~10.1 GiB` | **Fastest overall (`2.3–2.8×` RT)** when desktop/browser GPU usage is modest. |
| **`xpu-lowvram`** | NanoVLLM XPU | PyTorch XPU | INT4 | `~6.1 GiB` | Best if running games, DAWs, OBS, or heavy dual-monitor Chrome tabs alongside generation (`2.22×` RT). |
| **`xpu-int8`** | NanoVLLM XPU | PyTorch XPU | INT8 | `~6.6 GiB` | Higher LM precision while staying under `7 GiB` dedicated VRAM. |
| **`xpu-staged`** | NanoVLLM XPU | PyTorch XPU | INT4 | `~7.4 GiB` | Unloads LM before DiT/decoder—zero WDDM cliff risk on very long songs. |
| **`xpu-staged-int8`** | NanoVLLM XPU | PyTorch XPU | INT8 | `~7.4 GiB` | Highest precision staged mode (`INT8` LM + full XPU DiT/Decoder) safely under 8 GiB. |
| **`hybrid`** | Vulkan `cpp` | PyTorch XPU | INT4 | `~6.4 GiB` | Great fallback if you want Vulkan LM speed + fast XPU audio decoding (`2.42×` RT). |
| **`vulkan`** | Vulkan `cpp` | Vulkan `cpp` | GGUF | `~10.8 GiB` | Stock upstream baseline for A/B benchmarking. |

Stop the background service cleanly anytime with:
```powershell
.\Stop-ACE-Music.bat
```

---

## 4. Environment Variable Reference

| Variable | Value (B580 Default) | Effect |
| :--- | :---: | :--- |
| `ACEMUSIC_XPU_KERNELS` | `1` | Enables custom Intel Arc Xe2-HPG PyTorch XPU kernels. |
| `ACEMUSIC_NANOVLLM_SPLIT_KV` | `1` | Splits KV-cache attention blocks for Xe2 SRAM efficiency. |
| `ACEMUSIC_NANOVLLM_SPLIT_VOCAB` | `1` | Chunks large logits projection to avoid VRAM spikes. |
| `ACEMUSIC_DECODER_CHUNK` | `64` | 64-frame chunked audio decoding (prevents OOM on 6–10 min songs). |
| `ACEMUSIC_DECODER_GRAPH` | `0` | Disables CUDA-only graph capture on Windows WDDM XPU. |
| `ACEMUSIC_BATCHED_CFG` | `1` | Fuses conditional/unconditional DiT CFG forward passes. |
| `ACEMUSIC_PARK_ENCODERS` | `1` | Offloads text encoders to CPU RAM immediately after encoding. |
| `ACEMUSIC_ENCODER_BITS` | `8` | Runs text encoders in 8-bit precision (~700 MiB VRAM saved). |
| `ACEMUSIC_LM_CONTEXT` | `24576` | Full long-form song planning context window (up to 10 min songs). |
| `ACEMUSIC_LOOP_DEPTH` | `2` (`1`–`3`) | Looped-transformer recurrence depth (`1`=sketch, `2`=balanced, `3`=max coherence). |
| `ACEMUSIC_AUDIO_VRAM_GIB` | `5.8` (resident) | Dedicated VRAM cap for DiT + audio decoder stage. |
| `ACEMUSIC_LM_VRAM_GIB` | `2.9` (INT4) | Dedicated VRAM cap for NanoVLLM LM stage. |
| `VK_LOADER_LAYERS_DISABLE` | `~implicit~` | Prevents implicit Windows overlays from breaking Vulkan/hybrid paths. |

---

## 5. Optional Community Model Swap: `king-balance-preview`

This fork also supports dropping in **[`longyu1315/king-balance-preview`](https://huggingface.co/longyu1315/king-balance-preview)** (`ace-music-v1-flash-community-license`), a community LM fine-tune of ACE Music v1 Flash trained with a multimodal preference-distribution objective for stronger spatial soundstage, richer instrumental texture, and ~2× higher within-prompt stylistic diversity.

Because `king-balance-preview` only updates the `lm/` weights (`~3.93 GB`), the included installer links your existing `dit/`, `decoder/`, and `drafter/` directories via Windows junctions (saving ~6 GB of disk space) and runs through the same on-the-fly INT4/INT8 B580 XPU path:

```powershell
# 1. Download LM-only overlay (~3.93 GB) and link shared dit/decoder weights
.\Install-King-Balance-B580.ps1

# 2. Launch with King Balance active (defaults API/CLI to no-abc mode; keep ABC Score OFF in Compose)
.\Launch-ACE-Music-B580.ps1 -Mode xpu -Bits 4 -Model king-balance -Restart
# (Or double-click Launch-ACE-Music-B580-KingBalance.bat)
```

---

## 6. Troubleshooting on Windows 11 + Intel Arc B580

- **`torch.xpu.is_available()` returns `False`**: Update to the latest Intel Arc Graphics WHQL driver for Windows 11, then re-run `.\Setup-ACE-Music-B580.ps1`.
- **Sudden slowdown mid-song (WDDM shared-RAM cliff)**: Check Task Manager → Performance → GPU → Dedicated GPU Memory. If Chrome, Discord, or a game is consuming >`2.5 GiB` VRAM, switch from `-Mode xpu` to `-Mode xpu-lowvram` (`6.14 GiB` peak) or `-Mode xpu-staged` (`7.39 GiB` peak).
- **First launch takes ~45–60 s**: Normal cold startup while models load and Triton/XPU kernels warm up (cached in `.triton-cache/`). Subsequent songs generate immediately at `2.3–2.8×` real-time.
- **Custom model directory**: Pass `--models <path>` directly to `acemusic service start`, or place downloaded weights in `./models/`.
