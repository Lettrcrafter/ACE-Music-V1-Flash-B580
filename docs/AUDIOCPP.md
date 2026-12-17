# Optional audio.cpp backend

The recommended automatic backend stays selected until you change it. Use [audio.cpp](https://github.com/0xShug0/audio.cpp) for local text-to-audio models. The composer groups installed models by task. Choose a model and confirm the restart when the service is idle. Only one model runs at a time.

| Task | Example | Composer |
| --- | --- | --- |
| Music | Flash Q4 | Description, lyrics if supported, sampling and streaming controls |
| Text to speech | Supertonic 3 | Text, voice, speed and steps |
| Sound effects | MOSS-SoundEffect v2 | Sound description, exclusions, steps, guidance and length |

The app keeps drafts separate by task. The library and export formats are shared. The adapter converts audio to 48 kHz stereo. For covers, LoRA, editable scores and retakes, switch back to the appropriate native model. Transcription, separation and voice cloning need different inputs and are outside this adapter.

## Desktop setup

Setup offers Metal on Apple silicon and a portable CPU engine on Windows and Linux. Install a separate compatible build for CUDA. The app checks the engine against the SHA-256 in its distribution. The engine and model weights have separate licenses. [Model packages and licenses](catalog/models.md)

Follow the [model guide](MODELS.md#install-and-switch) to install a model from its card. Setup shows the combined size when known. For other repositories it checks the files when you start the download. If a lookup fails, check access to Hugging Face and click **Retry**. The source build below is optional.

## Install from the project checkout

Use Python 3.11 or newer, Git, CMake 3.20 or newer, Ninja and a C++ toolchain for your GPU. Point `--models` at the folder in Settings. For NVIDIA, change `metal` to `cuda` and install the CUDA development tools. Each `--add` is optional. Review the model licenses and [download sizes](../src/tools/audiocpp/catalog.json) first.

~~~sh
python3 src/tools/audiocpp/install.py --backend metal --models "$HOME/Downloads/ace_music_weights" --add flash-q4 --add supertonic --add moss-sfx
~~~

The installer compiles the [pinned revision](https://github.com/0xShug0/audio.cpp/commit/97ec89001d49c9b51e4f15d659e5175195c04af7), checks model SHA-256 hashes and preserves existing recipes. Flash also has `flash-q8` and `flash-f16`. The bundled Supertonic recipe uses CPU. An opt-in [Flash patch](../src/tools/audiocpp/natural-duration.patch) lets the model plan and end a full song when you leave duration blank. Builds without this capability require an explicit Flash duration. Other families have their own defaults.

## Update or roll back

Set `COMMIT` to a trusted full 40-character upstream Git commit. Building a revision runs third-party code. The app never fetches an update to this engine automatically.

~~~sh
python3 src/tools/audiocpp/install.py --backend metal --revision "$COMMIT"
~~~

Builds live side by side in `~/.local/share/acemusic/audiocpp/<first 12 characters>`. In Settings, expand **Advanced → Inference backend**, choose **audio.cpp**, then expand **audio.cpp version**. Select the build and model, save and restart. To roll back, select `97ec89001d49`. Use `--build-id` for a second configuration of a revision. A custom build must support the model, its device, `/v1/models?include_params=true` and the requested task endpoint. Missing capabilities can limit available controls.

## Add a compatible model

Create `MODELS/audio.cpp/<id>.json`. Use 1–64 ASCII letters, digits, hyphens or underscores for the ID. Paths are relative to the recipe directory or absolute. The local file may point to a GGUF or a model folder. Use `--families` at build time for a custom comma-separated list of upstream family IDs.

~~~json
{
  "family": "moss_soundeffect",
  "kind": "sfx",
  "backend": "metal",
  "path": "moss-soundeffect-v2-q8_0.gguf"
}
~~~

Use `kind` of `music`, `tts` or `sfx` and `mode` of `offline` (default) or `streaming`. For a family supporting several tasks, create one recipe per task. Only text-input models compatible with the server request format work. The UI exposes a validated subset of the model's parameters. A new family may need its own input mapping.

## CLI and API

~~~sh
acemusic serve --models "$HOME/Downloads/ace_music_weights" --audiocpp flash-q4
~~~

`--audiocpp-version ID` selects a build. A launch flag locks the model picker for that service. For a trusted external build, set `ACEMUSIC_AUDIOCPP_SERVER` to its absolute executable path. It takes precedence over the installed versions. Query `GET /api/info` for `audio_kind`, `audiocpp_fields` and capabilities. For a service running `moss-sfx`, send this to `POST /api/sessions`.

~~~json
{"caption":"Rain on a wooden roof","audiocpp_options":{"num_steps":100,"negative_prompt":"voices"}}
~~~

The service owns a private child process. Streaming recipes use the event endpoint even when live playback is off. Pausing discards the child process. Resuming replays the seed and checks the previous samples before appending. If a build or model produces different audio, start a new generation.
