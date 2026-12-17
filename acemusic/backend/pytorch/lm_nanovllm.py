"""Flash Loop 2 on a hand-written Qwen3.5 backbone, with a captured HIP decode graph.

This runtime exists because the portable path (`lm_transformers.py`) decodes one token at a
time through Transformers' generic cache, paying a Python and kernel-launch cost per layer
visit. Here the decode step is one captured graph: the 32 visits, the 8 full-attention
layers, the 24 gated delta rule layers and the output head replay with a single launch.

What it keeps from the other runtimes, because the sampler must not drift:

* the released sampling recipe: window repetition penalty, top-k with ties by id, then top-p
  (imported from `lm_transformers.py` rather than copied);
* the stage mask of the music stage and the stop tokens of every stage;
* the loop layout and the learned injection, which `model.py` mirrors from
  `lm_transformers.Boundary` and `lm_loop_rocm.loop_forward`.

What it deliberately does not have yet: batching (``max_batch`` is one) and the host-side split
of the embedding table. The DSpark drafter is implemented and verified (`nanovllm/dspark.py`,
`nanovllm/speculative.py`) but not wired in: a verification block of nine rows measured 150 ms
against 21 ms for one captured token here, because the delta-rule layers update their state once
per position, so a round of three tokens costs what fourteen do. It needs a block kernel for the
recurrence before it can be enabled; the numbers are in the backend README.
"""

import argparse
import os
from pathlib import Path
from time import perf_counter, sleep

from ...host.accelerator import (
    default_gpu_device,
    enable_gpu_compatibility,
    ensure_xpu_triton_env,
    gpu_set_memory_fraction,
    gpu_total_memory,
    is_gpu_type,
    is_xpu_type,
)

# Moore Threads: the compatibility layer must precede the first ``import torch`` below.
enable_gpu_compatibility()

import torch

from ...lm import contract
from ...lm.loop_config import DraftCheckpoint
from ...lm.stages import LMStages, Paused, serve
from ...host.logging_setup import get_logger
from .lm_transformers import SAMPLES, penalize, truncate
from .nanovllm import NanoVLLMRunner
from .nanovllm.speculative import (
    DSparkDrafter,
    embed_for_drafter,
    sampled_round,
    tap_buffer,
    tap_features,
    validate_drafter_compatibility,
)

try:
    import triton
    import triton.language as tl
except ImportError:  # the worker keeps the counting chain on a build without Triton
    triton = None

# gfx1200 is outside PyTorch's default ROCm flash list; without this the AOTriton prefill
# kernels are never used. Set before the first CUDA call, which is why it is module level.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")


if triton is not None:

    @triton.jit
    def _penalty_kernel(logits_ptr, ring_ptr, table_ptr, WINDOW, W: tl.constexpr):
        """Scale one row of logits by the window repetition penalty.

        One program per entry of the window: it counts how often its row appears among the
        window's last ``WINDOW`` entries and skips itself when an earlier entry already
        carries that row, so a row is written exactly once with its total count — which is
        what counting the window in Python and writing each distinct row once produces.
        ``table[count]`` is ``float(penalty) ** count``, rounded once in double precision, so
        the factor is the reference's to the bit.
        """
        lane = tl.program_id(0)
        offsets = tl.arange(0, W)
        window = tl.load(ring_ptr + offsets, mask=offsets < WINDOW, other=-1)
        row = tl.load(ring_ptr + lane, mask=lane < WINDOW, other=-1)
        mine = window == row
        count = tl.sum(mine.to(tl.int32), axis=0)
        earlier = tl.sum((mine & (offsets < lane)).to(tl.int32), axis=0)
        # A row the head does not score is stored as -1 and never written back.
        apply = (lane < WINDOW) & (row >= 0) & (earlier == 0)
        address = tl.where(apply, row, 0)
        value = tl.load(logits_ptr + address, mask=apply, other=0.0)
        factor = tl.load(table_ptr + count, mask=apply, other=1.0)
        # Triton's default division can miss PyTorch's float32 quotient by one ULP on CUDA.
        scaled = tl.where(value < 0, value * factor, tl.div_rn(value, factor))
        tl.store(logits_ptr + address, scaled, mask=apply)


log = get_logger("lm/nanovllm")

# Opt-in late-horizon anti-drift sampling stabilization defaults (music stage).
# 6000 music tokens = 4:00 at 25 tok/s; 1500 tokens = 1:00 smoothstep ramp (4:00 -> 5:00).
LATE_START_TOKEN_DEFAULT = 6000
LATE_RAMP_TOKENS_DEFAULT = 1500
LATE_TEMP_TARGET_DEFAULT = 0.88
LATE_WINDOW_DEFAULT = 96

# Opt-in DSpark speculative decoding defaults (only active when ACEMUSIC_DSPARK=1 or --drafter).
# count=8 measured fastest on B580 XPU (79.1 tok/s, 87.5% accept rate, 8.00 tok/round).
DSPARK_DEFAULT_DRAFT_MUSIC = 8
DSPARK_DEFAULT_DRAFT_TEXT = 4


def _env_truthy(env, key: str) -> bool:
    return str(env.get(key, "")).strip().lower() in ("1", "true", "yes", "on")


def effective_music_sampling(recipe: dict, music_token_index: int, *, stage: str = "music", env=None) -> dict:
    """Optional late-horizon sampling stabilization for long music generations.

    Backward-compatible by default: returns ``recipe`` unchanged unless opted in via
    ``ACEMUSIC_LATE_TEMP_COOL=1`` or sampling recipe fields (``late_temp_cool``,
    ``late_temperature``, ``late_window``).

    Past ``start_token`` (default 6000 / 4:00 at 25 tok/s), smoothly cools temperature
    (default 1.0 -> 0.88) and optionally widens the repetition-penalty window
    (default 50 -> 96) over ``ramp_tokens`` (default 1500 / 1:00) using C1 smoothstep
    to suppress late-song GDN pulsing-bass attractors.
    """
    if stage != "music":
        return recipe
    env_map = os.environ if env is None else env
    recipe_flag = recipe.get("late_temp_cool")
    if recipe_flag is False:
        return recipe
    has_recipe_targets = ("late_temperature" in recipe) or ("late_window" in recipe)
    enabled = bool(recipe_flag) or has_recipe_targets or _env_truthy(env_map, "ACEMUSIC_LATE_TEMP_COOL")
    if not enabled:
        return recipe

    def _opt_int(rkey, ekey, default):
        val = recipe.get(rkey)
        if val is not None and val != "":
            return int(val)
        raw = str(env_map.get(ekey, "")).strip()
        return int(raw) if raw else default

    def _opt_float(rkey, ekey, default):
        val = recipe.get(rkey)
        if val is not None and val != "":
            return float(val)
        raw = str(env_map.get(ekey, "")).strip()
        return float(raw) if raw else default

    start_token = _opt_int("late_start_token", "ACEMUSIC_LATE_START_TOKEN", LATE_START_TOKEN_DEFAULT)
    ramp_tokens = _opt_int("late_ramp_tokens", "ACEMUSIC_LATE_RAMP_TOKENS", LATE_RAMP_TOKENS_DEFAULT)
    target_temp = _opt_float("late_temperature", "ACEMUSIC_LATE_TEMP_TARGET", LATE_TEMP_TARGET_DEFAULT)
    target_window = _opt_int("late_window", "ACEMUSIC_LATE_WINDOW", LATE_WINDOW_DEFAULT)

    idx = int(music_token_index)
    if ramp_tokens <= 0:
        if idx < start_token:
            return recipe
        alpha = 1.0
    elif idx <= start_token:
        return recipe
    elif idx >= start_token + ramp_tokens:
        alpha = 1.0
    else:
        u = (idx - start_token) / float(ramp_tokens)
        alpha = u * u * (3.0 - 2.0 * u)

    base_temp = float(recipe["temperature"])
    eff_target_temp = min(base_temp, max(target_temp, 1e-5))
    new_temp = base_temp + alpha * (eff_target_temp - base_temp)

    base_window = int(recipe.get("window", 0) or 0)
    base_penalty = float(recipe.get("penalty", 1.0) or 1.0)
    if base_window > 0 and base_penalty != 1.0 and target_window > base_window:
        new_window = int(round(base_window + alpha * (target_window - base_window)))
    else:
        new_window = base_window

    if new_temp == base_temp and new_window == base_window:
        return recipe
    updated = dict(recipe)
    updated["temperature"] = new_temp
    updated["window"] = new_window
    return updated


def resolve_dspark_config(
    checkpoint: Path | str,
    *,
    drafter=None,
    draft_music=None,
    draft_text=None,
    env=None,
) -> dict:
    """Resolve opt-in DSpark speculative decoding configuration (default disabled)."""
    env_map = os.environ if env is None else env
    raw_env_dir = str(env_map.get("ACEMUSIC_DSPARK_DRAFTER", "")).strip()
    enabled = _env_truthy(env_map, "ACEMUSIC_DSPARK") or drafter is not None or bool(raw_env_dir)
    if not enabled:
        return {"enabled": False, "drafter": None, "draft_music": 0, "draft_text": 0}

    drafter_path = Path(drafter) if drafter is not None else (Path(raw_env_dir) if raw_env_dir else Path(checkpoint).parent / "drafter")

    def _parse_len(arg_val, env_key, default_val):
        if arg_val is not None:
            return max(0, int(arg_val))
        raw = str(env_map.get(env_key, "")).strip()
        if raw:
            return max(0, int(raw))
        return default_val

    m_len = _parse_len(draft_music, "ACEMUSIC_DSPARK_DRAFT_MUSIC", DSPARK_DEFAULT_DRAFT_MUSIC)
    t_len = _parse_len(draft_text, "ACEMUSIC_DSPARK_DRAFT_TEXT", DSPARK_DEFAULT_DRAFT_TEXT)
    if m_len == 0 and t_len == 0:
        return {"enabled": False, "drafter": None, "draft_music": 0, "draft_text": 0}
    return {
        "enabled": True,
        "drafter": drafter_path,
        "draft_music": m_len,
        "draft_text": t_len,
    }


def apply_min_duration_eos_guard(
    pick_logits: torch.Tensor,
    stop_rows_t: torch.Tensor | None,
    generated_music_tokens: int,
    min_music_tokens: int,
    streak_hi: int,
    streak_mid: int,
    *,
    hi_prob: float = 0.65,
    hi_need: int = 3,
    mid_prob: float = 0.35,
    mid_need: int = 8,
    min_escape_tokens: int = 750,
) -> tuple[torch.Tensor, int, int, bool]:
    """Suppress premature mid-song EOS while allowing genuine post-outro fade-outs to stop cleanly."""
    if stop_rows_t is None or generated_music_tokens >= min_music_tokens:
        return pick_logits, 0, 0, False
    probs = torch.softmax(pick_logits, dim=-1)
    p_stop = float(probs[stop_rows_t].sum().item())
    next_hi = (streak_hi + 1) if p_stop >= hi_prob else 0
    next_mid = (streak_mid + 1) if p_stop >= mid_prob else 0
    if generated_music_tokens >= min(min_music_tokens, min_escape_tokens) and (
        next_hi >= hi_need or next_mid >= mid_need
    ):
        return pick_logits, next_hi, next_mid, True
    guarded = pick_logits.clone()
    guarded[stop_rows_t] = float("-inf")
    return guarded, next_hi, next_mid, False


class AceMusicFlashNanoVLLMLM(LMStages):
    """Serve the shared stage protocol from the captured-graph runner."""

    # One sequence, one graph: the runner keeps a single KV cache and a single recurrence.
    max_batch = 1

    def __init__(
        self,
        checkpoint,
        *,
        device=None,
        dtype="bfloat16",
        context=None,
        eager=None,
        drafter=None,
        draft_music=None,
        draft_text=None,
    ):
        from transformers import AutoTokenizer

        checkpoint = Path(checkpoint)
        dspark_cfg = resolve_dspark_config(
            checkpoint, drafter=drafter, draft_music=draft_music, draft_text=draft_text
        )
        self.dtype = SAMPLES[dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, extra_special_tokens={})
        self.first, self.last = contract.validate_music_tokenizer(self.tokenizer)
        self.think_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.text_limit = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.stops = contract.stop_token_ids(self.tokenizer)
        self.cot_stops = contract.cot_stop_token_ids(self.tokenizer)
        log.info("building the Flash loop from {}", checkpoint)
        resolved_device = torch.device(device or default_gpu_device())
        if is_xpu_type(resolved_device.type) and (
            os.environ.get("ACEMUSIC_LM_VRAM_GIB") is not None or gpu_total_memory(resolved_device) <= 13 * 2**30
        ):
            default_budget = "4.2" if dspark_cfg["enabled"] else "3.1"
            lm_budget_gib = float(os.environ.get("ACEMUSIC_LM_VRAM_GIB", default_budget))
            total_bytes = gpu_total_memory(resolved_device)
            gpu_set_memory_fraction(min(1.0, (lm_budget_gib * 2**30) / total_bytes), resolved_device)
            log.info("nanovllm VRAM cap: {:.2f} GiB on {}", lm_budget_gib, resolved_device)
        if context is None:
            env_ctx = os.environ.get("ACEMUSIC_LM_CONTEXT")
            if env_ctx:
                context = int(env_ctx)
            elif is_xpu_type(resolved_device.type) and gpu_total_memory(resolved_device) <= 13 * 2**30:
                context = 24576
            else:
                context = 24576
        self.runner = NanoVLLMRunner(checkpoint, device=device, dtype=dtype, context=context, eager=eager)
        self.loop_depth = (len(self.runner.model.layout) - 16) // 8
        self.config = self.runner.config
        self.weight_precision = self.runner.weight_precision
        # A packed layer keeps its weights as buffers, so both lists have to be counted; the
        # caches and rotary tables are buffers too, and they are part of what the card holds.
        extra = [self.runner._plan_head] if getattr(self.runner, "_plan_head", None) is not None else []
        weights = sum(
            tensor.numel() * tensor.element_size()
            for mod in (self.runner.model, *extra)
            for tensor in (*mod.parameters(), *mod.buffers())
        )
        log.info(
            "language model ready: {} logical visits over {} physical layers, {}, "
            "{:.2f} GiB of weights on {}, context {}",
            len(self.runner.model.layout),
            24,
            self.weight_precision,
            weights / 2**30,
            self.runner.device,
            self.runner.context,
        )
        if is_xpu_type(self.runner.device.type):
            ensure_xpu_triton_env()
        self.masks = {}
        self.ids = {}
        # ``row_of[token id]`` is that id's position among the scored rows, or missing when the
        # stage cannot emit it; ``None`` while the head scores the whole table.
        self.row_of = None
        # The repetition penalty's window and its powers, kept on the card: see ``penalize``.
        self.ring = None
        self.ring_len = 0
        self.ring_at = 0
        self.factor_table = None
        self.factor_key = None
        self._init_drafter(checkpoint, dspark_cfg)

    def _init_drafter(self, checkpoint: Path, dspark_cfg: dict) -> None:
        """Load the opt-in DSpark drafter if enabled and compatible; otherwise fall back cleanly."""
        self.dspark_config = dict(dspark_cfg)
        self.drafter = None
        self._draft_checkpoint = None
        self._drafter_full_markov_w2 = None
        self._drafter_music_markov_w2 = None
        self._drafter_music_rows = None
        if not dspark_cfg.get("enabled"):
            return
        drafter_dir = Path(dspark_cfg["drafter"])
        if (
            not drafter_dir.is_dir()
            or not (drafter_dir / "config.json").is_file()
            or not (drafter_dir / "model.safetensors").is_file()
        ):
            log.warning(
                "ACEMUSIC_DSPARK requested but drafter checkpoint is absent at {}; falling back to standard decode",
                drafter_dir,
            )
            return
        embed = embed_for_drafter(self.runner)
        if embed is None:
            log.warning(
                "ACEMUSIC_DSPARK requested but runner exposes no embedding table; falling back to standard decode"
            )
            return
        try:
            draft_view = DraftCheckpoint(checkpoint, drafter_dir, self.loop_depth)
            if draft_view.path is None:
                log.warning(
                    "DSpark drafter at {} is incompatible with loop_depth={}; falling back to standard decode",
                    drafter_dir,
                    self.loop_depth,
                )
                return
            self._draft_checkpoint = draft_view
            can_draft_text = dspark_cfg["draft_text"] > 0 and not getattr(self.runner, "split_vocab", False)
            music_ids = self.stage_ids("music")
            music_rows_t = torch.tensor(music_ids, dtype=torch.int64, device=self.runner.device)
            init_rows = None if can_draft_text else music_rows_t
            env_ctx = os.environ.get("ACEMUSIC_DSPARK_CONTEXT", "").strip()
            drafter_context = int(env_ctx) if env_ctx else self.runner.context
            drafter = DSparkDrafter(
                draft_view.path,
                embed=embed,
                head=None,
                rows=init_rows,
                device=self.runner.device,
                dtype=self.runner.dtype,
                context=drafter_context,
                count=max(dspark_cfg["draft_music"], dspark_cfg["draft_text"]),
            )
            validate_drafter_compatibility(
                drafter,
                layout_len=len(self.runner.model.layout),
                hidden_size=self.config.hidden_size,
            )
            self.drafter = drafter
            self._drafter_music_rows = music_rows_t
            if can_draft_text:
                self._drafter_full_markov_w2 = drafter.markov_w2.detach().to("cpu").contiguous()
                self._drafter_music_markov_w2 = (
                    self._drafter_full_markov_w2[music_rows_t.cpu()]
                    .to(device=self.runner.device, dtype=self.runner.dtype)
                    .contiguous()
                )
            else:
                self._drafter_music_markov_w2 = drafter.markov_w2
            log.info(
                "DSpark speculative drafter ready from {} (taps={}, block={}, draft_music={}, draft_text={})",
                drafter_dir,
                drafter.taps,
                drafter.block_size,
                dspark_cfg["draft_music"],
                dspark_cfg["draft_text"] if can_draft_text else 0,
            )
        except Exception as error:
            log.warning(
                "DSpark drafter failed to initialize from {} ({}: {}); falling back to standard decode",
                drafter_dir,
                type(error).__name__,
                error,
            )
            if self._draft_checkpoint is not None:
                self._draft_checkpoint.close()
                self._draft_checkpoint = None
            self.drafter = None

    def _prepare_stage_drafter(self, stage: str) -> int:
        """Bind ``self.drafter`` to the active stage's head and scored rows; return draft length or 0."""
        if getattr(self, "drafter", None) is None:
            return 0
        draft_count = self.dspark_config["draft_music"] if stage == "music" else self.dspark_config["draft_text"]
        if draft_count <= 0:
            return 0
        head = getattr(self.runner, "_head", None)
        if not isinstance(head, torch.Tensor):
            return 0
        if stage == "music":
            if self._drafter_music_rows is None or self._drafter_music_markov_w2 is None:
                return 0
            if head.shape[0] != self._drafter_music_rows.shape[0]:
                return 0
            self.drafter.rows = self._drafter_music_rows
            self.drafter.markov_w2 = self._drafter_music_markov_w2
        else:
            if self._drafter_full_markov_w2 is None or head.shape[0] != self._drafter_full_markov_w2.shape[0]:
                return 0
            self.drafter.rows = None
            if self.drafter.markov_w2.shape[0] != self._drafter_full_markov_w2.shape[0]:
                self.drafter.markov_w2 = self._drafter_full_markov_w2.to(
                    device=self.runner.device, dtype=self.runner.dtype
                ).contiguous()
        self.drafter.head = head
        return min(int(draft_count), int(self.drafter.block_size))

    def mask(self, stage):
        """Tokens a text stage may emit, as a boolean row of forbidden ids.

        As on MLX and C++: the plan may write any token but a music token (it ends with
        ``</think>``, a control token above the text limit), the ABC stage only text. The
        music stage needs none: its head scores just its own rows, which is the same
        restriction without paying to mask 280 845 values every token.
        """
        if stage not in self.masks:
            allowed = torch.ones(self.config.vocab_size, dtype=torch.bool)
            if stage == "plan":
                allowed[self.first : self.last + 1] = False
            elif stage == "abc":
                allowed[self.text_limit :] = False
            self.masks[stage] = (~allowed).to(self.runner.device)
        return self.masks[stage]

    def stage_ids(self, stage):
        """The token ids the head scores in this stage, sorted; ``None`` for the whole table.

        The music stage may only emit music codes and its stop tokens, so its head multiplies
        the hidden row by 32 770 of the 280 845 embedding rows: 134 MiB of weights per token
        instead of 1.07 GiB. The distribution over those rows is the one masking produces.
        """
        if stage != "music":
            return None
        if "music" not in self.ids:
            self.ids["music"] = sorted({*range(self.first, self.last + 1), *self.stops})
        return self.ids["music"]

    def stage_probs(self, logits, stage, recipe, history, *, stateless=False):
        """Truncated stage distribution: float32 cast, mask, window penalty, temperature, top-k/top-p."""
        logits = logits.float()
        if stage == "abc":
            logits = logits.masked_fill(self.mask(stage), float("-inf"))
        if stateless:
            logits = self.penalize_stateless(logits, history, recipe["penalty"], recipe["window"])
        else:
            logits = self.penalize(logits, history, recipe["penalty"], recipe["window"])
        logits = logits / max(float(recipe["temperature"]), 1e-5)
        probs = torch.softmax(logits, dim=-1)
        return truncate(probs, top_p=recipe["top_p"], top_k=recipe["top_k"])

    def pick(self, logits, stage, recipe, history, generator):
        """One row from the stage distribution: mask, window penalty, top-k, top-p.

        Returns a device scalar, so the caller can turn it into a token id and read that back
        in one round trip instead of stopping twice per token.
        """
        probs = self.stage_probs(logits, stage, recipe, history, stateless=False)
        return torch.multinomial(probs, 1, generator=generator)[0]

    def penalize_stateless(self, logits, history, penalty, window):
        """Exact window repetition penalty without mutating the persistent ring buffer.

        Used by speculative verification slots where tentative tokens may be rejected.
        Arithmetic is bit-identical to ``penalize`` and ``lm_transformers.penalize``.
        """
        if not window or penalty == 1 or not history:
            return logits
        counts = {}
        if self.row_of is None:
            for token in history[-window:]:
                idx = int(token)
                counts[idx] = counts.get(idx, 0) + 1
        else:
            for token in history[-window:]:
                row = self.row_of.get(int(token))
                if row is not None:
                    counts[row] = counts.get(row, 0) + 1
        if not counts:
            return logits
        out = logits if logits.dtype == torch.float32 else logits.float()
        rows = torch.tensor(list(counts), dtype=torch.long, device=out.device)
        factors = torch.tensor([float(penalty) ** c for c in counts.values()], dtype=torch.float32, device=out.device)
        values = out[rows]
        return out.index_put((rows,), torch.where(values < 0, values * factors, values / factors))

    def penalize(self, logits, history, penalty, window):
        """The window repetition penalty over the scored rows, counted on the card.

        ``lm_transformers.penalize`` works on the full vocabulary; here the rows are a subset,
        so the history is mapped to row indices first (``self.row_of``, built once per stage)
        and ids outside it are dropped, which is what masking them to minus infinity does in
        the reference.

        The reference counts the window in Python and then hands the (row, factor) pairs to
        the device once per token. On this ROCm build those two small host-to-device copies
        cost about 0.9 ms of a 19 ms token — most of the sampler — so the window instead lives
        in device memory here, and a stage extends it by the single row it just emitted with
        one element store. That keeps the reference's arithmetic: a token's logit is scaled by
        ``penalty`` once per occurrence among the last ``window`` of them, negative logits up
        and positive ones down.
        """
        if not window or penalty == 1 or not history:
            return logits
        ring = self._penalty_window(history, window)
        table = self._penalty_factors(penalty, window)
        # A device scalar leaves the row's own dtype alone; ``pick`` hands in float32.
        out = logits if logits.dtype == torch.float32 else logits.float()
        if triton is None or not is_gpu_type(out.device.type) or not out.is_contiguous():
            # Without Triton the whole-vocabulary case is the reference function itself; a
            # narrowed head has to map ids to rows first, which is what ``_penalty_rows``
            # does with the same window.
            if self.row_of is None:
                return penalize(out, history, penalty, window)
            return self._penalty_rows(out, ring, table, window)
        out = out.clone()
        _penalty_kernel[(triton.next_power_of_2(window),)](
            out, ring, table, window, W=triton.next_power_of_2(window), num_warps=1
        )
        return out

    @staticmethod
    def _penalty_rows(out, ring, table, window):
        """The same arithmetic in library kernels, for a build without Triton."""
        device = ring.device
        same = ring[:, None] == ring[None, :]
        counts = same.sum(dim=1)
        # One write per distinct row: repeated occurrences all carry the same total count.
        first = same.to(torch.uint8).argmax(dim=1)
        keep = (torch.arange(window, device=device) == first) & (ring >= 0)
        rows = ring[keep]
        if rows.numel() == 0:
            return out
        factor = table[counts[keep]]
        values = out[rows]
        return out.index_put((rows,), torch.where(values < 0, values * factor, values / factor))

    def _penalty_factors(self, penalty, window):
        """``penalty ** count`` for every count the window can produce.

        Built once per stage in double precision and rounded to float32, which is the value
        ``float(penalty) ** count`` produces in the reference count; a float32 ``torch.pow``
        of the same numbers differs in the last bit for the larger exponents.
        """
        key = (float(penalty), window)
        if self.factor_key != key:
            self.factor_table = torch.tensor(
                [float(penalty) ** count for count in range(window + 1)], dtype=torch.float32, device=self.runner.device
            )
            self.factor_key = key
        return self.factor_table

    def _penalty_window(self, history, window):
        """The last ``window`` scored rows of the stage, as one device buffer.

        ``history`` is the stage's own tokens and only ever grows, so the buffer is extended by
        whatever arrived since the last call. A new stage — or a stage resumed with a longer
        history — refills it in one go.
        """
        device = self.runner.device
        if self.ring is None or self.ring.numel() != window or len(history) < self.ring_len:
            self.ring = torch.full((window,), -1, dtype=torch.int64, device=device)
            self.ring_len, self.ring_at = 0, 0
        tail = history[self.ring_len :]
        if not tail:
            return self.ring
        if len(tail) > window:
            tail = tail[-window:]
        if self.row_of is None:
            rows = [int(token) for token in tail]
        else:
            # An id the head does not score cannot be penalised, which is what masking it to
            # minus infinity does; -1 marks it in the buffer and is never written back.
            rows = [self.row_of.get(int(token), -1) for token in tail]
        if len(rows) >= window:
            self.ring.copy_(torch.tensor(rows[-window:], dtype=torch.int64, device=device))
            self.ring_at = 0
        elif len(rows) == 1:
            # The steady case: a device-side element store, no host-to-device copy.
            self.ring[self.ring_at].fill_(rows[0])
            self.ring_at = (self.ring_at + 1) % window
        else:
            places = (self.ring_at + torch.arange(len(rows), device=device)) % window
            self.ring.index_copy_(0, places, torch.tensor(rows, dtype=torch.int64, device=device))
            self.ring_at = (self.ring_at + len(rows)) % window
        self.ring_len = len(history)
        return self.ring

    def _emit_stage_token(self, token: int, stage: str, state: dict, history: list[int], emit):
        """Record one committed token, emit its delta event, and return ``(done, reason, stop_val)``."""
        history.append(token)
        state["ids"].append(token)
        if stage == "music":
            codes = contract.raw_music_tokens_from_ids(
                [token], music_token_id_offset=self.first, music_token_id_max=self.last
            )
            state["music_tokens"].extend(codes)
            emit("delta", stage=stage, ids=[token], music_tokens=codes)
            if token in self.stops:
                return True, "stop", token
            return False, None, None
        text = self.decode(state["ids"])
        if stage == "abc":
            if "</abc>" in text:
                emit("delta", stage=stage, ids=[token], text=text)
                return True, "stop", "</abc>"
            emit("delta", stage=stage, ids=[token], text=text.removesuffix("</abc>"))
            if token in self.cot_stops:
                return True, "stop", token
            return False, None, None
        emit("delta", stage=stage, ids=[token], text=text)
        if token in self.cot_stops:
            return True, "stop", token
        return False, None, None

    def _sample_speculative(
        self,
        state: dict,
        *,
        stage: str,
        prefix: list[int],
        remaining: int,
        recipe: dict,
        history: list[int],
        generator: torch.Generator,
        vocabulary,
        draft_count: int,
        cancel: Path,
        emit,
    ):
        """Decode a stage with DSpark draft proposals verified over Triton chunked GDN."""
        drafter_max_ctx = int(self.drafter.cache[0][0].shape[0])
        taps = tap_buffer(self.drafter.taps)
        started = perf_counter()
        logits = self.runner.prefill(prefix, taps=taps)
        prefill = perf_counter() - started
        self.drafter.reset()
        self.drafter.append(tap_features(taps, self.drafter.taps))
        log.info(
            "stage {} (DSpark count={}): prefilled {} tokens in {:.2f} s ({:.1f} tok/s), {} tokens to generate",
            stage,
            draft_count,
            len(prefix),
            prefill,
            len(prefix) / prefill if prefill > 0 else 0.0,
            remaining,
        )
        emit("cache", stage=stage, candidate=len(prefix), hit=None, enabled=False)

        min_music_tokens = int(state.get("min_music_tokens") or 0) if stage == "music" else 0
        stop_rows_t = None
        if stage == "music" and min_music_tokens > 0 and self.row_of is not None:
            stop_rows = [self.row_of[s] for s in self.stops if s in self.row_of]
            if stop_rows:
                stop_rows_t = torch.tensor(stop_rows, dtype=torch.long, device=self.runner.device)
        eos_streak_hi = 0
        eos_streak_mid = 0
        eos_escaped = False

        while self.controls.hold.is_set() and not cancel.exists():
            sleep(0.01)
        if cancel.exists():
            raise Paused

        pick_logits = logits.float()
        if not eos_escaped and stop_rows_t is not None and len(state["music_tokens"]) < min_music_tokens:
            pick_logits, eos_streak_hi, eos_streak_mid, escaped_now = apply_min_duration_eos_guard(
                pick_logits,
                stop_rows_t,
                len(state["music_tokens"]),
                min_music_tokens,
                eos_streak_hi,
                eos_streak_mid,
            )
            if escaped_now:
                eos_escaped = True
        step_recipe = effective_music_sampling(recipe, len(state["music_tokens"]), stage=stage)
        first_probs = self.stage_probs(pick_logits, stage, step_recipe, history, stateless=True)
        first_row = torch.multinomial(first_probs, 1, generator=generator)[0]
        anchor = int(first_row) if vocabulary is None else int(vocabulary[first_row])
        done, reason, stop_val = self._emit_stage_token(anchor, stage, state, history, emit)
        if done:
            return reason, stop_val
        generated = 1

        total_accepted = 0
        total_drafted = 0
        rounds = 0
        spec_start = perf_counter()

        def _log_stats():
            if rounds > 0:
                dt = max(perf_counter() - spec_start, 1e-6)
                rate = total_accepted / max(1, total_drafted)
                log.info(
                    "stage {} DSpark: {} rounds, accept {:.1%} ({}/{}), mean {:.2f} tok/round, {:.1f} tok/s",
                    stage,
                    rounds,
                    rate,
                    total_accepted,
                    total_drafted,
                    (generated - 1) / rounds,
                    generated / dt,
                )

        def draw(probs_row):
            return torch.multinomial(probs_row, 1, generator=generator)[0]

        while generated < remaining:
            while self.controls.hold.is_set() and not cancel.exists():
                sleep(0.01)
            if cancel.exists():
                raise Paused

            drafter_cap = drafter_max_ctx - self.drafter.context - 1
            runner_cap = self.runner.context - self.runner.position - 1
            rem_cap = remaining - generated - 1
            round_count = min(draft_count, rem_cap, runner_cap, drafter_cap)
            if round_count <= 0:
                logits = self.runner.decode(anchor)
                pick_logits = logits.float()
                if not eos_escaped and stop_rows_t is not None and len(state["music_tokens"]) < min_music_tokens:
                    pick_logits, eos_streak_hi, eos_streak_mid, escaped_now = apply_min_duration_eos_guard(
                        pick_logits,
                        stop_rows_t,
                        len(state["music_tokens"]),
                        min_music_tokens,
                        eos_streak_hi,
                        eos_streak_mid,
                    )
                    if escaped_now:
                        eos_escaped = True
                step_recipe = effective_music_sampling(recipe, len(state["music_tokens"]), stage=stage)
                fallback_probs = self.stage_probs(pick_logits, stage, step_recipe, history, stateless=True)
                row = draw(fallback_probs)
                anchor = int(row) if vocabulary is None else int(vocabulary[row])
                done, reason, stop_val = self._emit_stage_token(anchor, stage, state, history, emit)
                generated += 1
                if done:
                    _log_stats()
                    return reason, stop_val
                continue

            base_music_count = len(state["music_tokens"])

            def slot_probs(row_logits, slot_idx, extra_tokens):
                slot_logits = row_logits.float()
                cur_music_idx = base_music_count + slot_idx
                if not eos_escaped and stop_rows_t is not None and cur_music_idx < min_music_tokens:
                    slot_logits = slot_logits.clone()
                    slot_logits[stop_rows_t] = float("-inf")
                slot_recipe = effective_music_sampling(recipe, cur_music_idx, stage=stage)
                slot_history = history if not extra_tokens else (history + list(extra_tokens))
                return self.stage_probs(slot_logits, stage, slot_recipe, slot_history, stateless=True)

            committed, accepted, drafted = sampled_round(
                self.runner,
                self.drafter,
                anchor,
                slot_probs=slot_probs,
                sample=draw,
                count=round_count,
                taps=taps,
                generator=generator,
            )
            total_accepted += accepted
            total_drafted += drafted
            rounds += 1
            for tok in committed:
                done, reason, stop_val = self._emit_stage_token(tok, stage, state, history, emit)
                generated += 1
                if done:
                    _log_stats()
                    return reason, stop_val
                if generated >= remaining:
                    _log_stats()
                    return "length", None
            anchor = committed[-1]

        _log_stats()
        return "length", None

    def sample(self, state: dict, *, seed: int, limit: int, cancel: Path, emit):
        """Prefill the stage's prefix once, capture, then replay one token per step."""
        stage = state["stage"]
        prefix = state["prefix"] + state["ids"]
        remaining = min(limit - len(state["ids"]), self.runner.context - len(prefix))
        if remaining <= 0:
            return "length", None
        recipe = self.sampling[stage]
        # The penalty window covers the stage's own tokens, including those of a resumed stage.
        history = list(state["ids"])
        generator = torch.Generator(device=self.runner.device).manual_seed(int(seed))
        ids = self.stage_ids(stage)
        vocabulary = self.runner.set_vocabulary(ids)
        self.row_of = None if vocabulary is None else {int(token): row for row, token in enumerate(ids)}
        # Reset the per-stage penalty ring so full-vocab IDs from an earlier stage can never
        # leak into a narrowed-vocabulary stage (or speculative fallback).
        self.ring = None
        self.ring_len = 0
        self.ring_at = 0

        draft_count = self._prepare_stage_drafter(stage)
        if draft_count > 0 and len(prefix) + 2 < int(self.drafter.cache[0][0].shape[0]):
            return self._sample_speculative(
                state,
                stage=stage,
                prefix=prefix,
                remaining=remaining,
                recipe=recipe,
                history=history,
                generator=generator,
                vocabulary=vocabulary,
                draft_count=draft_count,
                cancel=cancel,
                emit=emit,
            )

        started = perf_counter()
        logits = self.runner.prefill(prefix)
        prefill = perf_counter() - started
        log.info(
            "stage {}: prefilled {} tokens in {:.2f} s ({:.1f} tok/s), {} tokens to generate",
            stage,
            len(prefix),
            prefill,
            len(prefix) / prefill if prefill > 0 else 0.0,
            remaining,
        )
        emit("cache", stage=stage, candidate=len(prefix), hit=None, enabled=False)
        self.runner.capture()
        min_music_tokens = int(state.get("min_music_tokens") or 0) if stage == "music" else 0
        stop_rows_t = None
        if stage == "music" and min_music_tokens > 0 and self.row_of is not None:
            stop_rows = [self.row_of[s] for s in self.stops if s in self.row_of]
            if stop_rows:
                stop_rows_t = torch.tensor(stop_rows, dtype=torch.long, device=self.runner.device)
        eos_streak_hi = 0
        eos_streak_mid = 0
        eos_escaped = False
        for index in range(remaining):
            while self.controls.hold.is_set() and not cancel.exists():
                sleep(0.01)
            if cancel.exists():
                raise Paused
            pick_logits = logits.float()
            if not eos_escaped and stop_rows_t is not None and len(state["music_tokens"]) < min_music_tokens:
                pick_logits, eos_streak_hi, eos_streak_mid, escaped_now = apply_min_duration_eos_guard(
                    pick_logits,
                    stop_rows_t,
                    len(state["music_tokens"]),
                    min_music_tokens,
                    eos_streak_hi,
                    eos_streak_mid,
                )
                if escaped_now:
                    eos_escaped = True
                    log.info(
                        "stage music: allowing natural post-outro EOS at {} / {} tokens (hi_streak={}, mid_streak={})",
                        len(state["music_tokens"]),
                        min_music_tokens,
                        eos_streak_hi,
                        eos_streak_mid,
                    )
            step_recipe = effective_music_sampling(recipe, len(state["music_tokens"]), stage=stage)
            row = self.pick(pick_logits, stage, step_recipe, history, generator)
            token = int(row) if vocabulary is None else int(vocabulary[row])
            done, reason, stop_val = self._emit_stage_token(token, stage, state, history, emit)
            if done:
                return reason, stop_val
            if index + 1 < remaining:
                logits = self.runner.decode(token)
        return "length", None

    def close(self):
        """Release the graph, the caches and the weights."""
        log.info("releasing the language model weights")
        if getattr(self, "drafter", None) is not None:
            self.drafter.release()
            self.drafter = None
        if getattr(self, "_draft_checkpoint", None) is not None:
            self._draft_checkpoint.close()
            self._draft_checkpoint = None
        self._drafter_full_markov_w2 = None
        self._drafter_music_markov_w2 = None
        self._drafter_music_rows = None
        self.ring = None
        self.ring_len = 0
        self.ring_at = 0
        self.factor_table = None
        self.factor_key = None
        self.runner.release()
        self.config = None


def main():
    """Start the resident captured-graph language model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", help="Torch device; defaults to cuda, then cpu")
    parser.add_argument("--dtype", choices=tuple(SAMPLES), default="bfloat16")
    parser.add_argument(
        "--context", type=int, default=None, help="KT cache length and loop state table; defaults to 24576"
    )
    parser.add_argument("--eager", action="store_true", help="decode without a captured graph, for A/B comparisons")
    parser.add_argument(
        "--bits",
        type=int,
        choices=(4, 8, 16),
        default=None,
        help="pack the linears of a bfloat16 checkpoint to this width; a "
        "pack-quantized checkpoint runs at the width it was written with. "
        "Defaults to 4, where a decode step reads the fewest bytes",
    )
    parser.add_argument("--dspark", action="store_true", help="enable opt-in DSpark speculative decoding")
    parser.add_argument("--drafter", type=Path, default=None, help="optional DSpark draft model directory")
    parser.add_argument("--draft-music", type=int, default=None, help="DSpark draft length for music stage")
    parser.add_argument("--draft-text", type=int, default=None, help="DSpark draft length for plan/abc stages")
    args = parser.parse_args()
    # The runner reads the width from the environment, which is also how the service passes
    # it. Leaving it unset lets the checkpoint's own scheme (W4A16/W8A16) decide, and a
    # bfloat16 checkpoint keep the four-bit default.
    if args.bits is not None:
        os.environ["ACEMUSIC_NANOVLLM_BITS"] = str(args.bits)
    if args.dspark:
        os.environ["ACEMUSIC_DSPARK"] = "1"
    serve(
        lambda: AceMusicFlashNanoVLLMLM(
            args.checkpoint,
            device=args.device,
            dtype=args.dtype,
            context=args.context,
            eager=args.eager,
            drafter=args.drafter,
            draft_music=args.draft_music,
            draft_text=args.draft_text,
        ),
        args.checkpoint,
        backend="nanovllm",
    )


if __name__ == "__main__":
    main()
