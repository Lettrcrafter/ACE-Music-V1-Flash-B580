# Producing Studio-Grade Instrumental Music with ACE Music v1 Flash on Intel Arc B580

> **Disclaimer — Instrumental Focus:** This guide and our B580 tuning presets are **specifically focused on instrumental music production**. While ACE Music v1 Flash generates impressive studio-grade instrumentals, **AI-generated singing vocals still exhibit audible AI artifacts** (high-frequency fuzz, sibilant buzz, and synthetic phrasing quirks). For release-quality songs, we recommend exporting clean 48 kHz lossless `.flac` instrumentals and tracking live human vocals or dedicated vocal stems over them in your DAW.

A practical, creator-tested workflow for generating clean, structured, **48 kHz lossless stereo instrumental tracks** locally on an **Intel Arc B580 12 GB**—fast enough (`~13 s` for a 30 s sketch, `~32 s` for a 90 s arrangement, `~2.6 min` for a 6 m 30 s epic) to iterate like a real studio session.

---

## 1. Quick Start: Launch & Generate Your First Instrumental

1. **Start the tuned B580 service + Web UI**:
   ```powershell
   .\Launch-ACE-Music-B580.ps1 -Mode xpu -Bits 4 -LoopDepth 2
   ```
   Open **http://127.0.0.1:23765** (or use the ACE Music Desktop App automatically launched by the script).

2. **CLI one-liner for a pure 90-second lossless `.flac` instrumental**:
   ```powershell
   acemusic run "Instrumental upbeat indie synth-pop groove at 96 BPM in A minor, punchy acoustic-electronic pocket drums with crisp snare backbeats on 2 and 4, warm electric bassline, stereo Juno analog polysynth pads, subtle clean muted electric guitar arpeggios, wide studio headroom, no vocals, no singing." `
     --lyrics "[Instrumental]`n`n[Intro]`n`n[Verse]`n`n[Chorus]`n`n[Bridge]`n`n[Chorus]`n`n[Outro]" `
     --duration 90 `
     -o midnight_pocket.flac
   ```

---

## 2. How to Guarantee Pure Instrumentals (Zero Phantom Vocals)

One of the most common mistakes with modern song-generation models is leaving the lyrics box completely empty *without* structural cues—which can occasionally let the model invent hummed vocalizations ("oohs/aahs") or wander aimlessly without section changes.

Use **both** of these habits together:
1. **Prompt Guardrails (Caption Box)**:
   - Open with **`Instrumental ...`** and close with **`..., strictly instrumental, no vocals, no singing.`**
   - For cinematic scores, also add **`no choir`** if you don't want vocal pads.
2. **Structural Arrangement Tags (Lyrics Box)**:
   - Always begin with `[Instrumental]` followed by explicit section headers separated by blank lines:
     ```text
     [Instrumental]

     [Intro]

     [Verse]

     [Chorus]

     [Bridge]

     [Guitar Solo]

     [Chorus]

     [Outro]
     ```
   - Those section tags tell the looped-transformer planner *exactly* when to build tension, drop the drums in, shift harmony for the chorus, solo, and resolve cleanly at the outro!

---

## 3. The 7-Part Studio Instrumental Prompt Formula

Every strong instrumental prompt answers seven musical questions in one tight paragraph (`40–75 words` is the sweet spot—too vague causes generic muzak; too many conflicting genres creates chaotic drum fills):

1. **Format & Genre/Era**: `"Instrumental 1980s Japanese city pop and jazz-funk..."`
2. **Tempo (BPM) & Feel**: `"...at 116 BPM with a tight swung groove..."`
3. **Key / Mode**: `"...in G major..."` (or `"D harmonic minor"`, `"F# minor"`)
4. **Rhythm Pocket (Drums + Bass)**: `"...crisp gated studio snare on 2 and 4, bouncy slap electric bass..."`
5. **Lead Instrument(s)**: `"...bright chorus-drenched clean Stratocaster rhythm comping and brass stabs..."`
6. **Harmonic Bed / Texture**: `"...glossy Yamaha DX7 bell electric piano, warm analog pads..."`
7. **Mix Aesthetic & Anti-Vocal Tag**: `"...clean studio headroom, wide stereo separation, purely instrumental, no vocals."`

> **Pro tip on keeping drums clean & danceable:** Specify the exact pocket you want (`"straightforward 4/4 kick on 1 and 3, snare on 2 and 4, steady 8th-note closed hi-hat, minimal drum fills"`). Leaving drums unspecified on upbeat prompts often makes the model overplay busy snare fills.

---

## 4. Choosing `LoopDepth`, Duration, and Precision on the B580

Because the B580 renders at **`2.3–2.8×` real-time**, treat generation as a **two-stage studio workflow**:

### Stage A — Rapid Idea Sketching (`30 s`, `LoopDepth=2`, `~13 s/take`)
- Audition **4–6 seeds** at `30 seconds` (`~13 s` per seed on B580 `-Mode xpu -Bits 4`) to dial in your exact groove, drum pocket, synth tone, and harmonic color.
- Keep your favorite seed + prompt once the tone locks in.

### Stage B — Full Arrangement Master (`90 s – 6 m 30 s`, `LoopDepth=2` or `3`)
- **`-LoopDepth 1`**: Fastest draft mode; good for quick loop beds, slightly less macro-structure cohesion.
- **`-LoopDepth 2` *(Recommended Default)***: Best speed-to-musicality balance (`32.5 s` for a 90 s track).
- **`-LoopDepth 3`**: Maximum long-range arrangement coherence for complex cinematic scores, prog/metal epics, or 4–6 minute tracks where motifs return across choruses and outros.
- **Want extra LM fidelity on your final keeper take?** Launch with `.\Launch-ACE-Music-B580.ps1 -Mode xpu-staged-int8` (`7.4 GiB` peak VRAM, zero WDDM spill) for 8-bit LM precision!

---

## 5. Locking Exact Melodies & Chords with ABC Notation

ACE Music v1 Flash natively supports **ABC score planning** and **cover-from-score** (`v0.2.0`):
- In the Web UI (**Compose**), inspect the generated **ABC score** after a sketch finishes.
- Edit the chord symbols (`"Am"`, `"G"`, `"F"`, `"C"`), time signature (`M:4/4`, `M:7/8`), tempo (`Q:1/4=96`), or lead melody notes directly in ABC notation, then re-render so the audio follows your exact harmonic chart.
- This is huge for **DAW producers and film/game composers** who need an AI backing track locked to an existing key, bar count, and chord progression.

---

## 6. Copy-Pasteable Multi-Genre Starter Recipes

Ready-to-use JSON presets are included in [`presets/instrumental_starter_presets.json`](../presets/instrumental_starter_presets.json). Here are four favorites to try right away:

### A. Upbeat Synth-Pop Pocket (`96 BPM`, `A minor`)
> **Caption:** `Instrumental upbeat modern indie synth-pop groove at 96 BPM in A minor, tight punchy acoustic-electronic pocket drums with crisp snare backbeats on 2 and 4, warm round electric bassline, lush stereo Juno analog polysynth pads, subtle clean rhythmic muted electric guitar arpeggios, wide studio headroom, no vocals, no singing.`
> **Lyrics:** `[Instrumental] / [Intro] / [Verse] / [Chorus] / [Bridge] / [Chorus] / [Outro]`

### B. Cinematic Hybrid Orchestral Score (`110 BPM`, `D minor`, `LoopDepth 3`)
> **Caption:** `Instrumental widescreen cinematic hybrid orchestral score at 110 BPM in D minor, intimate felt piano ostinato opening into sweeping legato cellos and violas, deep taiko percussion and brass swells, subtle modular analog sub-pulse, grand concert hall reverb, dramatic dynamic arc from quiet tension to triumphant climax, purely instrumental, no choir, no vocals.`

### C. Nordic Melodic Metal Shred (`168 BPM`, `D harmonic minor`)
> **Caption:** `Instrumental melodic death metal / neoclassical shred track at 168 BPM in D minor, razor-tight dual-tracked high-gain rhythm guitars with palm-muted gallops, soaring twin harmonized lead guitar melodies, fast double-kick studio metal drums, articulate picked bass, subtle atmospheric winter synth pad in chorus, crisp modern Scandinavian metal mix, strictly instrumental, no vocals.`

### D. Late-Night Rhodes & Vinyl Chillhop (`82 BPM`, `E♭ major`)
> **Caption:** `Instrumental warm late-night lo-fi neo-soul beat at 82 BPM in E flat major, lush Rhodes Mark I electric piano jazz seventh chords with subtle tremolo, swung dusty boom-bap brushed snare and mellow kick pocket, deep smooth upright bass, soft warm tape saturation and faint vinyl crackle, intimate dry living-room warmth, purely instrumental, no vocals.`

---

## 7. DAW Finishing & Mixing Tips (Reaper / Ableton / FL Studio / Logic)

1. **Always export 48 kHz `.flac` (lossless)**: Avoid MP3 intermediate exports before editing or stem separation.
2. **Grid Alignment in Your DAW**: Drop the `.flac` onto your DAW timeline at the prompted BPM, zoom into Beat 1 / Beat 2 snare transients, and nudge start offset by `10–30 ms` if needed so bar lines lock cleanly for MIDI overdubs or live vocals.
3. **Carving Space for Live Instruments or Vocals**:
   - If you record vocals, guitar, or synth leads over your generated instrumental, either apply a gentle dynamic EQ cut (`-2.5 to -3.5 dB` around `1.2–3.8 kHz`) triggered by your lead track, **or** split the track into `drums / bass / other` stems and carve `1.2–4.0 kHz` *only* out of the `other` stem so your kick and snare keep 100% of their snap!
4. **Master Headroom**: Apply a gentle sub-`30 Hz` high-pass filter, mild bus glue (`1.5–2 dB` gain reduction), and a true-peak limiter at `-1.0 dBTP` before publishing to X, YouTube, or streaming.
