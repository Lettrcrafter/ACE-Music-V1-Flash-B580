"""ACE-Step 1.5 adapter for the resident service."""

import gc
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from ...lm.conditions import dit_language
from ...timeline import FRAME_RATE
from ...host.loading import model_load, report_model_loads
from .cover import cover_codes, source_seconds
from .lm import MusicTokens, plan_duration
from .streaming import FIRST, OUTPUT_GAIN, CodeStream, Decoder, LiveCodes, StepTimeline
from ..whole_song import WholeSong, assignment, audio_options
from .. import step15

MODEL = "ace-step-1.5"


def normalize(values, lm, dit, root=None, *, vae="official"):
    if "reference_id" in values:
        seconds = source_seconds(root, values["reference_id"])
        if values.get("duration") in ("", None) or float(values["duration"]) == -1:
            values = dict(values, duration=seconds)
    options = audio_options(values, 10, 600, streaming=values.get("streaming", False))
    if "reference_id" in values:
        if options["duration"] > seconds:
            raise ValueError("Cover duration exceeds the reference song")
        options["reference_id"] = values["reference_id"]
        # Keep the same noise level on every window and after a pause.
        options["cover_noise_strength"] = 0.20
    params = step15.sampling_params(step15.DIT_RELEASES[dit]["variant"] == "turbo")
    options.update(steps=params["num_inference_steps"], cfg_scale=params["guidance_scale"], sampler="flow_match_euler")
    if options["timesignature"]:
        meter = options["timesignature"].split("/")[0]
        if not meter.isdigit() or not 1 <= int(meter) <= 32:
            raise ValueError("Invalid beats per bar")
    options["sampling"] = {"music": dict(step15.LM_SAMPLING, penalty=1.0, window=0)}
    return assignment(options, values.get("batch"), model=MODEL, step_lm=lm, step_dit=dit, step_vae=vae)


def decode_request(session):
    """Keep the source array out of JSON and share it with both decoder modes."""
    strength = session.options.get("cover_noise_strength", 0)
    if not strength:
        return session.state
    source = session.cover_latent
    if (
        source is None
        or source.shape != (session.options["duration"] * FRAME_RATE, 64)
        or not np.isfinite(source).all()
    ):
        raise ValueError("Missing or invalid cover latent")
    return dict(session.state, source_latent=source, cover_noise_strength=strength)


class StepStream(LiveCodes):
    def __init__(self, session, pipe, params):
        super().__init__(session, session.state["metadata"]["duration"] * step15.RATE)
        request = dict(decode_request(session), seed=session.options["seed"])
        decoder_class = getattr(pipe, "decoder_class", Decoder)
        decoder = decoder_class(pipe, params, request, session.cancelled.is_set, progress=session.dit_progress)
        self.windows = CodeStream(self.total, StepTimeline(), decoder, self.packet)
        self.decode_seconds = 0

    def packet(self, window, offset, pcm):
        self.publish(offset, np.clip(pcm * OUTPUT_GAIN, -1, 1))

    def consume(self, code):
        start = perf_counter()
        self.windows.push(code)
        self.decode_seconds += perf_counter() - start

    def finish(self, codes):
        super().finish(codes)
        self.windows.finish()


class LiveMusic(MusicTokens):
    def __init__(self, prompt, allowed, stream, session):
        super().__init__(prompt, allowed)
        self.stream = stream
        self.session = session
        self.total = session.state["metadata"]["duration"] * step15.RATE

    def on_codes(self, codes):
        self.session.music_progress(len(self.tokens), self.total, FIRST * step15.RATE)
        if self.stream:
            for code in codes:
                self.stream.push(code)


class StepPipeline(WholeSong):
    def __init__(self, args, on_load):
        from ...host.accelerator import enable_gpu_compatibility

        if getattr(args, "backend", None) == "mlx":
            import mlx.core as mx

            mx.set_cache_limit(2 * 1024**3)
            self.backend = "mlx"
            self.device = self.lm_device = "gpu"
            self.bits = args.bits or 4
        else:
            enable_gpu_compatibility()
            from ..pytorch.worker import select_device

            self.device = str(select_device(args.audio_device))
            self.lm_device = args.lm_device or self.device
            self.backend = args.lm_backend or "transformers"

        self.on_load = on_load
        self.root = args.models / "step15"
        self.path = self.root / f"acestep-5Hz-lm-{args.step_lm}"
        self.dit = args.step_dit
        self.vae = getattr(args, "step_vae", "official")
        self.staged = args.staged
        self.tokenizer = step15.load_tokenizer(self.path)
        self.allowed = step15.audio_ids(self.tokenizer)
        self.lm = self.pipe = None
        if self.staged:
            if self.backend == "vllm":
                raise ValueError("Staged generation requires Transformers")
            step15.recipe(step15.audio_path(self.root, self.dit), self.dit)
            if getattr(args, "lora", None):
                # Validate against the actual DiT before confirming a model switch.
                # Release it again before the LM uses this memory.
                self.load_audio()
                self.close()
        else:
            self.load_lm(args)
            self.load_audio()

    def load_lm(self, args=None):
        with report_model_loads(self.on_load, self.backend), model_load("Language model", self.path):
            if self.backend == "mlx":
                from ..mlx.weights import Qwen

                self.lm = Qwen(self.path, self.bits)
                return
            if self.backend != "vllm":
                self.lm = step15.load_lm(self.path, self.lm_device)
                return
            import torch
            from ..vllm_budget import budget

            # Use one ordinary causal request, with room left for the DiT and VAE.
            if not torch.cuda.is_available() or self.lm_device not in ("cuda", "cuda:0"):
                raise ValueError("ACE-Step vLLM requires a GPU. Use Transformers for CPU inference.")
            cache, share = budget(torch.cuda.get_device_properties(0).total_memory)
            self.lm = step15.load_vllm(
                self.path,
                16384,
                kv_cache_memory_bytes=args.kv_cache_memory_bytes or cache,
                gpu_memory_utilization=args.gpu_memory_utilization or share,
            )

    def load_audio(self):
        path = step15.audio_path(self.root, self.dit)
        if self.backend == "mlx":
            from .mlx import Audio

            with report_model_loads(self.on_load, "mlx"), model_load("DiT + decoder", path):
                self.pipe = Audio(self.root, self.dit, staged=self.staged, vae=self.vae)
                self.params = self.pipe.params
            return
        with report_model_loads(self.on_load, "pytorch"), model_load("DiT + decoder", path):
            self.pipe, self.params = step15.load_audio(self.root, self.dit, self.device, vae=self.vae)
        self.pipe.set_progress_bar_config(disable=True)

    def close(self):
        self.lm = self.pipe = None
        gc.collect()
        if self.backend == "mlx":
            import mlx.core as mx

            mx.clear_cache()
            return
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def write_codes(self, session):
        options = session.options
        lyrics = options["lyrics"] or "[Instrumental]"
        meta = dict(caption=options["caption"], duration=options["duration"], language=dit_language(None, lyrics))
        if meta["language"] == "zxx":
            meta["language"] = "unknown"
        for key in ("bpm", "keyscale"):
            if options[key] is not None:
                meta[key] = options[key]
        if options["timesignature"]:
            meta["timesignature"] = int(options["timesignature"].split("/")[0])
        if meta["duration"] is None:
            # A resumed stream must use exactly the plan that produced its prefix.
            meta["duration"] = (session.state or {}).get("metadata", {}).get("duration")
            if meta["duration"] is None:
                if self.lm is None:
                    self.load_lm()
                meta["duration"] = plan_duration(
                    self.tokenizer,
                    self.lm,
                    self.backend,
                    meta,
                    lyrics,
                    options["max_duration"],
                    session.cancelled.is_set,
                )
        session.emit("metadata", metadata=meta)
        if options.get("reference_id"):
            # A cover uses the source's 5 Hz codes instead of composing a new
            # sequence with the LM. Persist them before the first audio window.
            if self.pipe is None:
                self.load_audio()
            start = perf_counter()
            codes = cover_codes(session, self.pipe, self.backend)
            session.state = dict(format=step15.FORMAT, metadata=meta, lyrics=lyrics, codes=codes)
            step15.validate(session.state)
            session.emit("stage_end", stage="music", seconds=perf_counter() - start, tokens=len(codes), reason="cover")
            session.save()
            return None

        prompt = step15.prompt_ids(self.tokenizer, options["caption"], lyrics, meta)
        if self.lm is None:
            self.load_lm()
        session.state = dict(session.state or {}, format=step15.FORMAT, metadata=meta, lyrics=lyrics)
        live = None
        if options["streaming"] and not self.staged:
            live = StepStream(session, self.pipe, self.params)
        start = perf_counter()
        tokens = step15.sample(
            SimpleNamespace(backend=self.backend, seed=options["seed"]),
            prompt,
            self.allowed,
            meta["duration"] * step15.RATE,
            model=self.lm,
            streamer=LiveMusic(prompt, self.allowed, live, session),
            cancelled=session.cancelled.is_set,
        )
        if session.cancelled.is_set():
            raise InterruptedError
        data = dict(format=step15.FORMAT, metadata=meta, lyrics=lyrics, codes=[i - self.allowed.start for i in tokens])
        step15.validate(data)
        # A paused DiT can reuse the exact 5 Hz sequence, independent of Flash's timeline.
        elapsed = perf_counter() - start - (live.decode_seconds if live else 0)
        session.emit("stage_end", stage="music", seconds=elapsed, tokens=len(tokens), reason="length")
        session.state = data
        session.save()
        return live

    def render(self, session):
        live = None
        if not session.state or "codes" not in session.state:
            live = self.write_codes(session)
            if self.staged and not session.options.get("reference_id"):
                self.close()
        if self.pipe is None:
            self.load_audio()
        if session.options["streaming"]:
            live = live or StepStream(session, self.pipe, self.params)
            live.finish(session.state["codes"])
            return None
        request = decode_request(session)
        if self.backend == "mlx":
            return self.pipe.offline(
                request, session.options["seed"], session.cancelled.is_set, progress=session.dit_progress
            )
        return step15.decode(
            self.pipe, self.params, request, session.options["seed"], session.cancelled.is_set,
            progress=session.dit_progress,
        )
