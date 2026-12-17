# ACE Music V1 Flash vs. King Balance Preview — Multi-Genre Video Comparisons & Business Use-Case Playbook

> **Hardware & Runtime:** All 14 audio tracks (10 A/B comparison tracks + 4 business use-case beds) were generated locally on an **Intel Arc B580 12 GB** (`$249` launch MSRP / `~$600–$800` street) running **ACE Music `v0.3.1`** with our B580 PyTorch XPU fork (`Mode=xpu`, `INT4`, `LoopDepth=2`, `sampler=midpoint`, `steps=16`, `no-abc` mode).
>
> **Scope Reminder:** All benchmarks and examples below focus strictly on **48 kHz lossless instrumental production**. AI vocals still carry noticeable high-frequency artifacts; export clean `.flac` instrumentals for real human tracking or standalone creator beds.

---

## Part 1: ACE Music V1 Flash (Base) vs. King Balance Preview — Head-to-Head A/B Benchmark

Every pair below used the **exact same prompt, structure tags, BPM, key, duration (`75 s`), and RNG seed** in **`no-abc` (Audio Only)** mode so you can evaluate pure musical, dynamic, and spatial differences between:
- **Model A:** Official **`ACE-Music/ACE-Music-V1-Flash`** base LM
- **Model B:** Community fine-tune **[`longyu1315/king-balance-preview`](https://huggingface.co/longyu1315/king-balance-preview)** LM drop-in (`3.93 GB` LM weights sharing the identical DiT & 48 kHz Audio Decoder)

### Quantitative DSP Summary (All 5 Genres)

| # | Genre | Base Flash LRA | King Balance LRA | LRA Gain | Crest Factor (Flash → King) | Stereo Width (Flash → King) | B580 Speed (Flash / King) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Gothenburg Melodic Death Metal** | `2.62 LU` | **`3.09 LU`** | **`+0.47 LU`** | `16.45` → **`16.54 dB`** | `31.0%` → **`34.7%`** | `1.97×` / **`2.05× RT`** |
| **2** | **Modern Progressive Metal / Djent** | `4.00 LU` | **`6.41 LU`** | **`+2.41 LU`** | `17.59` → `16.03 dB` | `23.3%` → `20.3%` | `1.98×` / `1.91× RT` |
| **3** | **Cinematic Hybrid Orchestral** | `9.23 LU` | **`17.62 LU`** | **`+8.39 LU`** | `16.24` → **`16.70 dB`** | `32.5%` → `25.7%` | `2.04×` / `1.92× RT` |
| **4** | **Cyberpunk Darksynth / Synthwave** | `3.04 LU` | **`6.01 LU`** | **`+2.97 LU`** | `15.67` → **`18.14 dB`** | `21.8%` → `16.5%` | `1.80×` / **`1.90× RT`** |
| **5** | **Late-Night Lo-Fi Neo-Soul / Rhodes** | `4.42 LU` | **`4.85 LU`** | **`+0.43 LU`** | `16.61` → `16.38 dB` | `4.0%` → **`6.3%`** | `1.84×` / **`1.85× RT`** |
| — | **5-Genre Average** | **`4.66 LU`** | **`7.60 LU`** | **`+63% wider`** | **`16.51` → `16.76 dB`** | `22.5%` → `20.7%` | **`1.93×` / `1.93× RT`** |

### Key Takeaways: When to Use Which Model
1. **Pick `king-balance-preview` (Audio Only / `no-abc`)** when you want **bigger macro dynamic contrast** (quiet clean intros slamming into full-band drops, theatrical orchestral crescendos, punchier synthwave kick/snare transients) and higher stylistic variety per prompt — with **zero speed penalty** on the B580 (`1.93× RT` average).
2. **Pick Base `ACE Music v1 Flash`** when you want **ABC Score + Audio** mode (`--abc` / exporting editable MIDI & MusicXML scores) or tight, evenly compressed loudness across a track.
3. **Critical Rule for `king-balance-preview`:** Because `king-balance-preview` was trained exclusively in `no-abc` mode, **always turn ABC Score OFF** in the Compose UI. Enabling Score + Audio on King Balance causes the LM to loop indefinitely inside ABC score generation.

---

## Part 2: Watch the 5 A/B Visualizer Comparison Videos (1080p)

Each 60-second `1920×1080` video plays **30 seconds of Base Flash (A)** followed immediately by **30 seconds of King Balance Preview (B)** with a live 48-band log spectrum, dual waveform envelopes, oscilloscope, and real-time DSP telemetry cards. Click any preview image to open/download the full `.mp4`:

### #1 — Gothenburg Melodic Death Metal (`168 BPM` · `D minor` · Seed `4101`)
[![Melodic Death Metal Flash vs King Balance](media/01_melodic_death_metal_Flash_vs_KingBalance.png)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/01_melodic_death_metal_Flash_vs_KingBalance.mp4)
- **Download 1080p Comparison Video:** [`01_melodic_death_metal_Flash_vs_KingBalance.mp4` (11.7 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/01_melodic_death_metal_Flash_vs_KingBalance.mp4)
- **What Changed:** King Balance widened stereo guitar spread (`31.0% → 34.7%`), lifted upper-mid guitar bite (`576 Hz → 811 Hz` centroid), and widened macro dynamic range (`2.62 → 3.09 LU`) while finishing in `34.1 s` (`2.05× RT`).
- **Prompt:**
  > Instrumental Gothenburg-style melodic death metal track at 168 BPM in D minor with wide dynamic range and punchy modern Scandinavian studio mix. Opens briefly with a melancholic clean electric and steel-string acoustic arpeggio, then erupts into razor-tight dual-tracked high-gain rhythm guitars panned hard left and right with percussive palm-muted gallops, articulate picked bass, and crisp uncompressed studio metal drums with rapid double-kick bursts and snappy natural snare crack. Soaring twin harmonized lead guitars carry an emotional minor-key chorus theme with clear stereo separation and high headroom, strictly instrumental, no vocals, no growls, no screaming.

---

### #2 — Modern Progressive Metal / Djent (`126 BPM` · `F# minor` · Seed `4202`)
[![Prog Metal Djent Flash vs King Balance](media/02_prog_metal_djent_Flash_vs_KingBalance.png)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/02_prog_metal_djent_Flash_vs_KingBalance.mp4)
- **Download 1080p Comparison Video:** [`02_prog_metal_djent_Flash_vs_KingBalance.mp4` (11.8 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/02_prog_metal_djent_Flash_vs_KingBalance.mp4)
- **What Changed:** King Balance delivered **`+2.41 LU` wider loudness range** (`4.00 → 6.41 LU`, +60% stronger quiet-clean vs. heavy-chug contrast) and heavier low-end 7-string weight (`+1.7 dB` deeper bass/mid anchor).
- **Prompt:**
  > Instrumental modern progressive metal and melodic djent track at 126 BPM in F# minor with huge dynamic contrast and surgical studio clarity. Begins spacious and delicate with shimmering ambient clean electric guitar seventh chords, stereo tape delay, and soft ghost-note snare grooves, then slams into tight syncopated low-tuned 7-string palm-muted polyrhythmic riffs locked with clanky percussive modern metal bass and punchy acoustic drums. Transitions into soaring lyrical legato lead guitar melodies backed by lush subtle analog synth pads, wide 3D stereo soundstage, crisp transient punch, strictly instrumental, no vocals, no singing, no screaming.

---

### #3 — Cinematic Hybrid Orchestral Score (`110 BPM` · `D minor` · Seed `4303`)
[![Cinematic Orchestral Flash vs King Balance](media/03_cinematic_orchestral_Flash_vs_KingBalance.png)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/03_cinematic_orchestral_Flash_vs_KingBalance.mp4)
- **Download 1080p Comparison Video:** [`03_cinematic_orchestral_Flash_vs_KingBalance.mp4` (9.9 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/03_cinematic_orchestral_Flash_vs_KingBalance.mp4)
- **What Changed:** Massive theatrical breakthrough — King Balance nearly **doubled the macro orchestral dynamic arc** from `9.23 LU` to **`17.62 LU` (`+8.39 LU`)**, letting the intimate felt-piano opening genuinely whisper before the strings, taiko, and brass erupt.
- **Prompt:**
  > Instrumental widescreen cinematic hybrid orchestral score at 110 BPM in D minor with dramatic quiet-to-loud dynamic arc. Opens with an intimate close-miked felt piano ostinato and warm solo cello resonance in a wide concert hall, gradually swelling into sweeping legato string ensembles, deep thunderous taiko percussion, noble low brass swells, and a subtle modular analog sub-pulse. Grand spacious reverb, uncompressed orchestral headroom, emotional triumphant climax, purely instrumental, no choir, no vocals, no singing.

---

### #4 — Cyberpunk Darksynth / Synthwave (`112 BPM` · `C minor` · Seed `4404`)
[![Cyberpunk Synthwave Flash vs King Balance](media/04_cyberpunk_synthwave_Flash_vs_KingBalance.png)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/04_cyberpunk_synthwave_Flash_vs_KingBalance.mp4)
- **Download 1080p Comparison Video:** [`04_cyberpunk_synthwave_Flash_vs_KingBalance.mp4` (10.8 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/04_cyberpunk_synthwave_Flash_vs_KingBalance.mp4)
- **What Changed:** King Balance boosted both **transient drum punch (`+2.47 dB` crest factor: `15.67 → 18.14 dB`)** and **section dynamics (`+2.97 LU` LRA: `3.04 → 6.01 LU`)**, giving the LinnDrum kicks/snare real slam instead of squashed brickwall flatness.
- **Prompt:**
  > Instrumental retro-futuristic cyberpunk darksynth and synthwave track at 112 BPM in C minor with punchy analog transients and wide stereo imaging. Opens with atmospheric neon Prophet synth pads and filtered analog pulse, then drops into a driving 16th-note Moog bass arpeggio, huge punchy LinnDrum kick and crisp gated reverb snare, soaring expressive distorted analog saw lead melody, and shimmering stereo synth hooks. Clean high-headroom 1980s studio warmth with modern low-end definition, strictly instrumental, no vocals, no singing.

---

### #5 — Late-Night Lo-Fi Neo-Soul / Rhodes (`86 BPM` · `Eb major` · Seed `4505`)
[![Lo-Fi Neo-Soul Flash vs King Balance](media/05_lofi_neosoul_rhodes_Flash_vs_KingBalance.png)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/05_lofi_neosoul_rhodes_Flash_vs_KingBalance.mp4)
- **Download 1080p Comparison Video:** [`05_lofi_neosoul_rhodes_Flash_vs_KingBalance.mp4` (7.7 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/05_lofi_neosoul_rhodes_Flash_vs_KingBalance.mp4)
- **What Changed:** King Balance expanded stereo Rhodes tremolo width (`4.0% → 6.3%`, `+2.0 dB` richer side-to-mid shimmer) and nudged macro dynamics up (`4.42 → 4.85 LU`) while keeping the cozy warm `145 Hz` centroid.
- **Prompt:**
  > Instrumental warm late-night lo-fi neo-soul groove at 86 BPM in Eb major with lush stereo warmth and natural acoustic breathing room. Features expressive Rhodes Mark I electric piano jazz seventh chords with gentle stereo tremolo, swung dusty boom-bap brushed snare and mellow deep kick pocket, smooth round upright bass, subtle clean muted neo-soul electric guitar fills, warm analog tape saturation, and intimate studio room tone. Wide organic dynamics, zero mud, purely instrumental, no vocals, no singing, no spoken words.

---

## Part 3: 4 Business & Content Creation Use Cases (Audio-Only Examples)

You don't need cloud credits, monthly stock-library fees, or third-party stems to score podcasts, YouTube videos, client explainers, or product launches. On a single **Intel Arc B580 12 GB**, **ACE Music `v0.3.1` + King Balance** generates broadcast-ready (`~-15.5 LUFS`, `16–17 dB` crest headroom, `48 kHz` stereo FLAC) instrumental beds in **22–34 seconds each**.

### Use Case 1: Podcast Intro & Show Bumper Music
- **Audio-Only Example (320k MP3):** [`01_podcast_intro_bumper.mp3` (1.7 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/01_podcast_intro_bumper.mp3)
- **Specs:** `44.9 s` generated in **`23.4 s` (`1.92× RT`)** · `-15.4 LUFS` · `17.1 dB` crest · `2.5 LU` LRA (`114 BPM`, `A minor`)
- **Production Workflow:** Generate 4–5 seeds in under 2 minutes, pick your favorite hook, cut bars 1–4 as a **7-second cold-open stinger**, loop the main groove underneath your episode intro at **`-18 dB` ducked behind host voice**, and drop the clean resolving button bar at your segment transitions.
- **Exact Prompt:**
  > Instrumental upbeat modern podcast intro and creator show bumper music at 114 BPM in A minor, crisp tight studio drums with snappy clap-snare backbeat, bouncy warm bass guitar groove, bright muted clean funk electric guitar riff, polished warm analog synth chords, energetic confident broadcast-ready studio mix that builds cleanly and resolves smoothly on the final bar, strictly instrumental, no vocals, no talking, no singing.

---

### Use Case 2: Talk-Over / Voiceover Background Bed (Podcasts, Explainers, Livestreams)
- **Audio-Only Example (320k MP3):** [`02_talkover_voiceover_bed.mp3` (2.3 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/02_talkover_voiceover_bed.mp3)
- **Specs:** `60.0 s` generated in **`32.6 s` (`1.84× RT`)** · `-15.6 LUFS` · `16.5 dB` crest · **`184 Hz` spectral centroid** (`88 BPM`, `C major`)
- **Why It Works Behind Speech:** The biggest mistake creators make with AI talk-over beds is prompting lead guitars, bright pianos, or busy synth hooks that clash directly with human speech (`500 Hz–3.5 kHz`). Prompting **warm sustained Rhodes chords, subdued brushed rhythm, and explicitly forbidding lead melodies** naturally shifts energy down to a `184 Hz` centroid — just pull the bed down `-16` to `-20 dB` under your mic and dialogue sits effortlessly on top.
- **Exact Prompt:**
  > Instrumental minimalist calm background talk-over music bed for spoken voiceover and podcast commentary at 88 BPM in C major. Gentle warm Rhodes electric piano sustained chords, soft understated brushed hi-hat and subdued round kick pulse, subtle deep smooth sub-bass, no busy lead melodies, open uncluttered midrange specifically leaving space for human speech, consistent relaxed broadcast loudness, warm clean studio polish, strictly instrumental, no vocals, no singing, no spoken words.

---

### Use Case 3: Product Launch & B-Roll Commercial Cut (SaaS, Ads, Reels, X/LinkedIn Demos)
- **Audio-Only Example (320k MP3):** [`03_product_launch_commercial_broll.mp3` (1.7 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/03_product_launch_commercial_broll.mp3)
- **Specs:** `45.0 s` generated in **`22.7 s` (`1.98× RT`)** · `-15.5 LUFS` · `17.1 dB` crest · `6.2 LU` LRA (`122 BPM`, `G major`)
- **Production Workflow:** Match the exact duration of your reel or launch video (`30 s`, `45 s`, or `60 s`) in ACE Music's duration field and use section tags (`[Intro Pulse] -> [Build] -> [Main Commercial Drop] -> [Final Hit Outro]`). Because `122 BPM` gives a crisp beat every `0.49 s`, video editors can snap B-roll cuts and feature reveal text cards straight to the kick/clap transients.
- **Exact Prompt:**
  > Instrumental sleek modern tech commercial and product launch soundtrack at 122 BPM in G major, crisp plucked analog synth arpeggios, punchy four-on-the-floor electronic-acoustic hybrid kick and tight claps, warm driving bassline, uplifting clean electric guitar harmonics, smooth dynamic build into a bright inspiring main groove with crisp edit-friendly rhythmic accents, clean wide commercial studio master, strictly instrumental, no vocals, no singing.

---

### Use Case 4: YouTube Documentary & Long-Form Video Essay Underscore
- **Audio-Only Example (320k MP3):** [`04_youtube_documentary_underscore.mp3` (2.3 MB)](https://github.com/Lettrcrafter/ACE-Music-V1-Flash-B580/releases/download/v0.3.1-b580-showcase/04_youtube_documentary_underscore.mp3)
- **Specs:** `59.5 s` generated in **`34.0 s` (`1.75× RT`)** · `-15.6 LUFS` · `16.1 dB` crest · `5.2 LU` LRA · **`156 Hz` spectral centroid** (`94 BPM`, `E minor`)
- **Production Workflow:** Long-form YouTube documentaries and deep-dive essays need emotional momentum without distracting from dense narration. Using King Balance's wide stereo depth (`23.7%` width) with a dark, supportive `156 Hz` spectral balance (felt piano + soft modular pulse + legato cello) lets you generate 3–4 minute continuous narrative chapters locally (`~100–120 s` generation time on B580) with seamless tonal consistency across an entire video.
- **Exact Prompt:**
  > Instrumental thoughtful modern documentary and YouTube video essay underscore at 94 BPM in E minor, intimate soft felt piano repeating arpeggiated motif, subtle muted modular analog pulse, warm legato solo cello and soft low string harmonics entering gently midway, sparse soft muffled percussion pulse, refined cinematic atmosphere that stays supportive underneath narration without overpowering speech, wide clean headroom, strictly instrumental, no vocals, no choir, no singing.

---

## Reproducing All Presets Locally

All 5 multi-genre A/B comparison prompts and all 4 business use-case recipes are saved as structured JSON in [`presets/flash_vs_king_balance_and_business_presets.json`](../presets/flash_vs_king_balance_and_business_presets.json). Remember to launch with `Launch-ACE-Music-B580-KingBalance.bat` (and keep **ABC Score OFF**) for the King Balance versions.
