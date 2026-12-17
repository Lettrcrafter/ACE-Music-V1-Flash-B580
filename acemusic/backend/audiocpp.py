"""Text-to-audio adapters for a private, supervised audio.cpp server.

Only a local recipe chooses the executable's model, weights and device. Web
requests can change a small set of generation controls, never paths or routes.
"""

import base64
from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from ..process import NO_WINDOW
from .whole_song import WholeSong, assignment, audio_options

MODEL = "audiocpp"
KINDS = {"music", "tts", "sfx"}
# Bounds supplement incomplete upstream schemas. Do not forward arbitrary options,
# especially the file inputs and artifact outputs supported by some families.
NUMBERS = {
    "speed": (0.5, 2),
    "num_steps": (1, 150),
    "loop_depth": (1, 3),
    "num_inference_steps": (1, 100),
    "temperature": (0, 5),
    "top_k": (1, 1024),
    "guidance_scale": (0, 30),
    "stream_frames_per_event": (32, 768),
}
CHOICES = {"language", "voice_id", "sampler_mode", "stream_chunk_policy", "generate_score", "enable_thinking"}
MAX_REPLY = 256 * 1024 * 1024


def recipe(root, name):
    """The same short ID is used in settings, CLI and model revision checks."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("Invalid audio.cpp model ID")
    directory = Path(root) / "audio.cpp"
    config = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    if not re.fullmatch(r"[a-z0-9_]{1,80}", config["family"]) or config.get("kind", "music") not in KINDS:
        raise ValueError("Choose an audio.cpp music, tts or sfx recipe")
    if config["backend"] not in {"metal", "cuda", "vulkan", "cpu", "hip"}:
        raise ValueError("Unsupported audio.cpp device")
    if config.get("mode", "offline") not in ("offline", "streaming"):
        raise ValueError("Expected offline or streaming")
    path = (directory / config["path"]).resolve(strict=True)
    if not path.is_dir() and (not path.is_file() or path.suffix != ".gguf"):
        raise ValueError("Choose a local GGUF file or model directory")
    config["path"] = str(path)
    return config


def controls(params, streaming):
    """Only expose options declared by this server for this particular model."""
    result = {}
    for key, item in params.items():
        if key.startswith("stream_") and not streaming:
            continue
        kind = item["type"]
        field = {"type": kind, "default": item.get("default")}
        if key in NUMBERS and kind in ("int", "float"):
            low, high = NUMBERS[key]
            field.update(min=max(low, item.get("min", low)), max=min(high, item.get("max", high)))
        elif key in CHOICES and kind == "enum" and item.get("values"):
            field["values"] = item["values"]
        elif key in {"negative_prompt", "instruct", "language"} and kind == "string":
            field["max_length"] = 512
        elif key not in CHOICES or kind != "bool":
            continue
        result[key] = field
    return result


def checked_options(values, fields):
    if not isinstance(values, dict):
        raise ValueError("audio.cpp options must be an object")
    result = {}
    for key, value in values.items():
        if key not in fields:
            raise ValueError(f"Unsupported audio.cpp parameter: {key}")
        spec = fields[key]
        kind = spec["type"]
        if kind == "string":
            valid = isinstance(value, str) and len(value) <= spec["max_length"]
        elif kind == "bool":
            valid = isinstance(value, bool)
        elif kind == "enum":
            valid = isinstance(value, str) and value in spec["values"]
        else:
            valid = type(value) in (int, float) and spec["min"] <= value <= spec["max"]
            valid = valid and (kind != "int" or isinstance(value, int))
        if not valid:
            raise ValueError(f"Invalid audio.cpp parameter: {key}")
        result[key] = value
    return result


def samples(encoded):
    """Normalize mono and non-48 kHz offline models to the library PCM format."""
    import soundfile as sf

    with sf.SoundFile(BytesIO(base64.b64decode(encoded, validate=True))) as audio:
        rate = audio.samplerate
        if not 8000 <= rate <= 192000 or audio.channels not in (1, 2) or not 0 < len(audio) <= 601 * rate:
            raise ValueError("Invalid audio.cpp audio format or length")
        pcm = audio.read(dtype="float32", always_2d=True)
    if not np.isfinite(pcm).all():
        raise ValueError("Non-finite audio.cpp samples")
    if rate != 48000:
        from scipy.signal import resample_poly

        unit = math.gcd(rate, 48000)
        pcm = resample_poly(pcm, 48000 // unit, rate // unit, axis=0)
    return np.repeat(pcm, 2, axis=1) if pcm.shape[1] == 1 else pcm


class LocalConnection(HTTPConnection):
    """Use a private Unix socket where available. Never follow redirects or proxies."""

    def connect(self):
        if not self.host.startswith("unix:"):
            return super().connect()
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.host[5:])


def server_environment(family, folder):
    """Pass the managed phonemizer only to the server, preserving explicit overrides."""
    env = os.environ.copy()
    if family == "kokoro_tts":
        try:
            import espeakng_loader
        except ImportError:
            # External Python installations may already provide eSpeak NG.
            return env
        env.setdefault("AUDIOCPP_ESPEAK_LIBRARY", espeakng_loader.get_library_path())
        if not env.get("AUDIOCPP_ESPEAK_DATA"):
            # eSpeak silently falls back to the build machine's path when
            # the managed venv path is too long. Use the server's private
            # short-lived directory, keeping the required basename intact.
            data = Path(espeakng_loader.get_data_path())
            alias = folder / "espeak-ng-data"
            try:
                alias.symlink_to(data, target_is_directory=True)
            except OSError:
                # Windows installations can lack permission to create links.
                shutil.copytree(data, alias)
            env["AUDIOCPP_ESPEAK_DATA"] = str(alias)
    return env


class Server:
    def __init__(self, config):
        # Rust resolves the selected build. Never search cwd or PATH for executables.
        self.binary = Path(os.environ.get("ACEMUSIC_AUDIOCPP_SERVER", ""))
        if not self.binary.is_absolute() or not self.binary.is_file():
            raise ValueError("Install audiocpp_server or set ACEMUSIC_AUDIOCPP_SERVER")
        self.config = config
        self.child = None
        self.temp = None

    @contextmanager
    def request(self, route, body=None):
        # Timeouts here are socket inactivity limits, not generated song durations.
        conn = LocalConnection(self.host, self.port, timeout=1800 if body else 5)
        try:
            payload = json.dumps(body).encode() if body is not None else None
            conn.request("POST" if body else "GET", route, payload, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                reason = response.read(2048).decode(errors="replace")
                raise RuntimeError(f"audio.cpp HTTP {response.status}: {reason}")
            yield response
        finally:
            conn.close()

    def start(self):
        self.close()
        self.temp = TemporaryDirectory(prefix="ace-")
        folder = Path(self.temp.name)
        self.port = 8080
        if os.name == "nt":
            self.host = "127.0.0.1"
            with socket.socket() as probe:
                probe.bind((self.host, 0))
                self.port = probe.getsockname()[1]
        else:
            self.host = "unix:" + str(folder / "s")
        entry = {k: self.config[k] for k in ("family", "mode", "path", "session_options") if k in self.config}
        kind = self.config.get("kind", "music")
        # MiniMax-H3 uses the generation API even for spoken prompts.
        speech = kind == "tts" and entry["family"] != "minimax_h3"
        entry.update(id="output", task="tts" if speech else "gen")
        config = dict(
            host=self.host, port=self.port, backend=self.config["backend"], threads=4, lazy_load=False, models=[entry]
        )
        spec = self.binary.parent / "model_specs" / (entry["family"] + ".json")
        # Tauri seals the model specifications under Contents/Resources.
        if not spec.is_file() and self.binary.parent.name == "MacOS":
            spec = self.binary.parent.parent / "Resources" / "audiocpp" / "model_specs" / spec.name
        if spec.is_file():
            entry["model_spec_override"] = str(spec)
        path = folder / "server.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        try:
            self.child = subprocess.Popen(
                [str(self.binary), "--config", str(path), "--no-ui"],
                cwd=folder,
                env=server_environment(entry["family"], folder),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                creationflags=NO_WINDOW,
            )
            until = time.monotonic() + 600
            while self.child.poll() is None and time.monotonic() < until:
                try:
                    with self.request("/v1/models?include_params=true&include_spec=true") as response:
                        (model,) = json.loads(response.read(1024 * 1024))["data"]
                    if model["id"] != "output" or model["family"] != entry["family"] or "params" not in model:
                        raise ValueError("Incompatible audio.cpp server or missing model spec")
                    spec = model.get("spec") or {}
                    tasks = spec.get("tasks", [])
                    modes = spec.get("modes", [])
                    if modes and entry.get("mode", "offline") not in modes:
                        raise ValueError(f"Unsupported audio.cpp delivery mode for {model['family']}")
                    if tasks and kind not in tasks:
                        raise ValueError(f"audio.cpp {model['family']} does not declare {kind} support")
                    return {field["name"]: field for field in model["params"]}
                except (ConnectionRefusedError, FileNotFoundError):
                    time.sleep(0.15)
            raise RuntimeError("audio.cpp failed to load the selected model. Check the service log")
        except BaseException:
            self.close()
            raise

    def interrupt(self):
        # Stop only the server started by this executor. A new request reloads it.
        if self.child is not None and self.child.poll() is None:
            self.child.kill()

    def close(self):
        self.interrupt()
        if self.child is not None:
            self.child.wait()
            self.child = None
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None

    def audio(self, request, streaming):
        body = {"model": "output", "request": request}
        if not streaming:
            with self.request("/v1/tasks/run", body) as response:
                packet = response.read(MAX_REPLY + 1)
                if len(packet) > MAX_REPLY:
                    raise ValueError("Oversized audio.cpp response")
                result = json.loads(packet)
                del packet
                yield samples(result["audio"])
            return
        body["stream_format"] = "sse"
        with self.request("/v1/tasks/stream", body) as response:
            # The done event repeats the entire recording. Drain it in bounded
            # blocks without base64 decoding or appending the samples twice.
            while line := response.readline(1024 * 1024):
                if not line.startswith(b"data: "):
                    if line.strip() and not line.startswith(b":"):
                        raise ValueError("Invalid audio.cpp stream")
                    continue
                done = b'"task.stream.done"' in line[:100]
                size = len(line)
                parts = [line]
                while not line.endswith(b"\n"):
                    line = response.readline(1024 * 1024)
                    size += len(line)
                    if not line or size > MAX_REPLY:
                        raise ValueError("Truncated or oversized audio.cpp event")
                    if not done:
                        parts.append(line)
                if done:
                    return
                message = json.loads(b"".join(parts)[6:])
                if message.get("type") != "task.stream.event":
                    raise RuntimeError(f"audio.cpp stream failed: {str(message)[:500]}")
                if audio := message["event"].get("audio"):
                    yield samples(audio)
        raise RuntimeError("audio.cpp stream closed before completion")


class Pipeline(WholeSong):
    backend = MODEL

    def __init__(self, args):
        self.name = args.audiocpp
        config = recipe(args.models, self.name)
        self.device = config["backend"]
        self.family = config["family"]
        self.kind = config.get("kind", "music")
        self.version = os.environ.get("ACEMUSIC_AUDIOCPP_VERSION", "external")
        self.streaming = config.get("mode") == "streaming"
        self.server = Server(config)
        self.params = self.server.start()
        try:
            self.fields = controls(self.params, self.streaming)
            # Pocket TTS embeds different speakers in each language package.
            if self.family in {"pocket_tts", "pocket_tts_small"} and config.get("voices"):
                voices = config["voices"]
                if not isinstance(voices, list) or not all(
                    isinstance(v, str) and re.fullmatch(r"[\w-]+", v) for v in voices
                ):
                    raise ValueError("Invalid Pocket TTS voice list")
                self.fields["voice_id"] = dict(type="enum", values=voices, default=voices[0])
        except Exception:
            self.server.close()
            raise
        # A changed recipe must not resume the previous model's audio.
        self.revision = hashlib.sha256(json.dumps([config, self.version], sort_keys=True).encode()).hexdigest()

    def describe(self):
        duration = self.params.get("duration_sec", {})
        return dict(
            audiocpp=self.name,
            family=self.family,
            streaming=self.streaming,
            audio_kind=self.kind,
            audiocpp_version=self.version,
            duration_default=duration.get("default") if self.family != "ace_music" else None,
            duration_max=min(600, duration.get("max", 600)),
            supports_lyrics="lyrics" in self.params,
            supports_duration="duration_sec" in self.params,
            audiocpp_fields=self.fields,
        )

    def normalize(self, values):
        if values.get("max_duration") not in (None, ""):
            raise ValueError("audio.cpp does not support a separate maximum duration")
        ceiling = min(600, self.params.get("duration_sec", {}).get("max", 600))
        options = audio_options(values, 1, ceiling, streaming=self.streaming and values.get("streaming", True))
        if options["seed"] > 0xFFFFFFFF:
            raise ValueError("audio.cpp seed must fit an unsigned 32-bit integer")
        if options["lyrics"] and "lyrics" not in self.params:
            raise ValueError("This audio.cpp model does not accept lyrics")
        needs_lyrics = self.params.get("lyrics", {}).get("required") or self.family in ("heartmula", "yue2")
        if not options["lyrics"] and needs_lyrics:
            raise ValueError("This audio.cpp model requires lyrics")
        if options["duration"] is not None:
            if "duration_sec" not in self.params:
                raise ValueError("This audio.cpp model does not accept duration")
            if options["duration"] < self.params["duration_sec"].get("min", 0):
                raise ValueError("Duration below the audio.cpp model minimum")
        if self.family == "ace_music" and options["duration"] is None and "natural_duration" not in self.params:
            raise ValueError(
                "This audio.cpp build defaults to 30 seconds. Install the natural-duration build or set a duration"
            )
        extra = checked_options(values.get("audiocpp_options", {}), self.fields)
        options["audiocpp_options"] = extra
        # Never record Flash's default midpoint sampler for a different solver.
        for key, field in (("steps", "num_inference_steps"), ("sampler", "sampler_mode")):
            if field == "num_inference_steps" and "num_steps" in self.fields:
                field = "num_steps"
            options[key] = extra.get(field, self.fields.get(field, {}).get("default"))
        return assignment(
            options,
            values.get("batch"),
            model=MODEL,
            audiocpp=self.name,
            family=self.family,
            recipe_hash=self.revision,
            audio_kind=self.kind,
            audiocpp_version=self.version,
        )

    def request(self, options):
        caption, lyrics = options["caption"], options["lyrics"]
        fields = checked_options(options["audiocpp_options"], self.fields)
        if "seed" in self.params:
            fields["seed"] = options["seed"]
        if lyrics:
            fields["lyrics"] = lyrics
        if options["duration"] is not None:
            fields["duration_sec"] = options["duration"]
        elif self.family == "ace_music":
            fields["natural_duration"] = True
        if self.family == "stable_audio":
            fields["prompt"] = caption
        if self.family == "minimax_h3":
            fields.update(height=32, width=32, return_video=False)
        if self.family in ("heartmula", "yue2"):
            fields["tags" if self.family == "heartmula" else "style"] = caption
            caption = lyrics
        request = {"text": caption, "options": fields}
        if self.family in {"pocket_tts", "pocket_tts_small"} and "voice_id" in self.fields:
            # The generic task endpoint reads this before preparing the session.
            request["voice_id"] = fields.pop("voice_id", self.fields["voice_id"]["default"])
        return request

    def render(self, session):
        options = session.options
        if options["audiocpp"] != self.name or options["recipe_hash"] != self.revision:
            raise ValueError("Select the original audio.cpp recipe before resuming")
        if session.cancelled.is_set():
            raise InterruptedError
        # A cancelled server has no reusable KV state. Replay with the saved
        # seed and check the exact published prefix before committing new audio.
        offset = 0
        session.on_cancel = self.server.interrupt
        try:
            if session.cancelled.is_set():
                raise InterruptedError
            if self.server.child is None or self.server.child.poll() is not None:
                if self.server.start() != self.params:
                    raise RuntimeError("audio.cpp capabilities changed. Restart the service")
            if session.cancelled.is_set():
                raise InterruptedError
            request = self.request(options)
            with session.pcm.open("rb") as previous:
                for pcm in self.server.audio(request, self.streaming):
                    if session.cancelled.is_set():
                        raise InterruptedError
                    skip = min(len(pcm), session.timeline.committed - offset)
                    if skip and previous.read(skip * 8) != pcm[:skip].astype("<f4").tobytes():
                        raise ValueError("audio.cpp replay differs from saved audio. Start a new song")
                    offset += len(pcm)
                    if offset > 601 * 48000:
                        raise ValueError("audio.cpp returned too much audio")
                    if skip < len(pcm):
                        session.append(session.timeline.committed, pcm[skip:])
                        session.timeline.committed = offset
                        session.music_progress(offset // 1920, None)
            if offset < session.timeline.committed:
                raise ValueError("audio.cpp replay ended before the saved audio")
        except Exception:
            self.close()
            if session.cancelled.is_set():
                raise InterruptedError from None
            raise
        finally:
            session.on_cancel = None

    def close(self):
        self.server.close()
