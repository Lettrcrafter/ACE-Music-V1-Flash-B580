"""Generate a complete song with the official YuE2 pipeline."""

from dataclasses import replace
import re

import numpy as np

from . import TAIL, load_yue2
from ..whole_song import WholeSong, assignment, audio_options
from ...timeline import FRAME_RATE, SAMPLES_PER_FRAME

MODEL = "yue2"


def normalize(values):
    # An external score conditions YuE2 AR and NAR. It is never a request
    # for a separate Flash score track or for a new symbolic plan.
    score = values.get("score")
    mode = values.get("yue2_cot", "melody" if score else "full")
    if mode not in ("full", "melody", "off"):
        raise ValueError("YuE2 planning must be full, melody or off")
    if score:
        if mode == "off":
            raise ValueError("A reference score requires full or melody planning")
        from ...lm.stages import completed_abc_prefix

        if not isinstance(score, str) or not completed_abc_prefix(score):
            raise ValueError("The musical score needs a K: header and at least one complete bar")
        values = dict(values, abc=False, score=None)
    options = audio_options(values, 1, 360)
    options["yue2_cot"] = mode
    if score:
        options["score"] = score.strip()
    if any(options.get(key) is not None for key in ("bpm", "keyscale", "timesignature")):
        raise ValueError("For native YuE2, include tempo, key and meter in the description")
    # Sampling settings are defined by the native YuE2 package.
    options.pop("sampling")
    return assignment(options, values.get("batch"), model=MODEL)


def song_request(options):
    from yue2.protocol import SongRequest

    mode = options.get("yue2_cot", "full")
    score = options.get("score")
    if score and mode == "melody":
        # SheetSage2 and library scores can include quoted guitar chords.
        # Keep the original ABC in the request history for reuse in full mode.
        score = re.sub(r'"[A-G](?:[#b])?[^"\n]*"', "", score)
    return SongRequest(
        options["caption"],
        options["lyrics"] or "[Instrumental]",
        seed=options["seed"],
        cot=mode,
        abc=score,
    )


def semantic_sampling(options, defaults, prefix):
    from yue2.protocol import CONTEXT as max_tokens

    # For an automatic song the native MUSIC_END token chooses the final frame.
    seconds = options["duration"]
    limit = (seconds or options.get("max_duration") or 360) * FRAME_RATE
    if len(prefix) + limit > max_tokens:
        raise ValueError("YuE2 context exceeded. Shorten the score, lyrics or duration.")
    minimum = limit if seconds else min(defaults.min_tokens, limit)
    return replace(defaults, min_tokens=minimum, max_tokens=limit)


def report_codes(session, count, sampling, *, finished=False):
    target = sampling.max_tokens if session.options["duration"] else None
    session.music_progress(count, target, finished=finished)


def finish_codes(session, codes, sampling):
    if session.cancelled.is_set():
        raise InterruptedError
    if not sampling.min_tokens <= len(codes) <= sampling.max_tokens:
        raise ValueError("Unexpected YuE2 semantic length")
    report_codes(session, len(codes), sampling, finished=True)
    session.state["codes"] = codes
    session.emit("metadata", metadata=dict(caption=session.options["caption"], duration=len(codes) / FRAME_RATE))
    session.save()


class NativePipeline(WholeSong):
    backend = "pytorch"

    def __init__(self, args):
        from ...host.accelerator import default_gpu_device, enable_gpu_compatibility

        enable_gpu_compatibility()
        root = args.models / "yue2"
        load_yue2(root)
        import torch
        from yue2.pipeline import YuE2Pipeline
        from yue2.protocol import GenerationConfig

        target_device = args.audio_device or default_gpu_device()
        cuda = torch.cuda.is_available() if target_device == "auto" else str(target_device).split(":")[0] == "cuda"
        # YuE2 0.1.5's CUDA graph checks the ATen schema, which is present even
        # on builds without the kernel. Eager decoding uses SDPA on the same GPU.
        backend = "torch"
        if cuda and not torch.backends.cuda.is_flash_attention_available():
            backend = "torch-eager"

        self.pipe = YuE2Pipeline(
            root,
            root / "vae",
            device=target_device,
            backend=backend,
            generation_config=GenerationConfig(ode_steps=16),
            progress=False,
        )
        self.device = str(self.pipe.device)
        if getattr(args, "lora", None):
            from ...lora import merge_torch

            # The pinned YuE2 wheel lazily creates one shared AR/NAR model.
            merge_torch(MODEL, self.pipe._load_model())

    def close(self):
        self.pipe.close()

    def render(self, session):
        from yue2.pipeline import SemanticResult, SymbolicPlan

        options = session.options
        request = song_request(options)
        cancelled = session.cancelled.is_set
        if not session.state:
            plan = self.pipe.plan(request=request, cancelled=cancelled)
            # The release closes the prefix at the ABC budget and continues
            # with those exact IDs. Preserve that decision across a pause.
            session.state = dict(
                prefix=plan.prefix, abc_ids=plan.abc_ids, abc=plan.abc, abc_truncated=plan.truncated
            )
            session.save()
        state = session.state
        sampling = semantic_sampling(options, self.pipe.generation_config.semantic, state["prefix"])
        plan = SymbolicPlan(
            request, state["abc"], state["abc_ids"], state["prefix"], truncated=state.get("abc_truncated", False)
        )
        if "codes" not in state:
            from yue2.protocol import CODEC_OFFSET, CODEC_SIZE, MUSIC_END

            count = 0

            def on_token(phase, token):
                nonlocal count
                if phase != "semantic" or token == MUSIC_END:
                    return
                if not CODEC_OFFSET <= token < CODEC_OFFSET + CODEC_SIZE:
                    raise ValueError("Unexpected YuE2 semantic token")
                count += 1
                report_codes(session, count, sampling)

            result = self.pipe.generate_semantic(
                plan, sampling=sampling, cancelled=cancelled, on_token=on_token
            )
            finish_codes(session, result.tokens, sampling)
        semantic = SemanticResult(plan, state["codes"], {}, False)
        latent = self.pipe.synthesize(semantic, cancelled=cancelled)
        if cancelled():
            raise InterruptedError
        pcm = self.pipe.decode(latent)
        if (
            pcm.shape != (len(state["codes"]) * SAMPLES_PER_FRAME - TAIL, 2)
            or not np.isfinite(pcm).all()
            or not np.any(pcm)
        ):
            raise ValueError("Invalid YuE2 audio")
        return pcm
