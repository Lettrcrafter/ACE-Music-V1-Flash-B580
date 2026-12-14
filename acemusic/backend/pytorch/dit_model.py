"""Inference components of the DiT flow model.

The release takes one music token per audio frame, two text embeddings and the
learned null vocal reference. The solver calls the same conditional forward
for a complete song or for the valid portion of a streaming window.
"""

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .dit_tower import _refiner_layer


def pad_and_stack_text(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Pad two ``[1, L, D]`` text condition tensors to equal length and stack into ``[2, max_L, D]``."""
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != 1 or b.shape[0] != 1 or a.shape[2] != b.shape[2]:
        raise ValueError(f"Expected [1, L, D] tensors with matching width, got {tuple(a.shape)} and {tuple(b.shape)}")
    la, lb = int(a.shape[1]), int(b.shape[1])
    b_cast = b.to(device=a.device, dtype=a.dtype)
    if la == lb:
        return torch.cat((a, b_cast), dim=0), (la, lb)
    out = a.new_zeros((2, max(la, lb), a.shape[2]))
    out[0, :la] = a[0]
    out[1, :lb] = b_cast[0]
    return out, (la, lb)


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_dim: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self._freqs = None

    def freqs(self, device: torch.device, max_period: int = 10000) -> torch.Tensor:
        """Cached sinusoidal frequencies on ``device`` (same CPU-computed bits as the reference)."""
        cached = self._freqs
        if cached is not None and cached.device == device and max_period == 10000:
            return cached
        half = self.frequency_embedding_size // 2
        computed = torch.exp(
            -torch.log(torch.tensor(max_period)) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=device)
        if max_period == 10000 and not torch.compiler.is_compiling():
            self._freqs = computed
        return computed

    @staticmethod
    def timestep_embedding(
        t: torch.Tensor, dim: int, max_period: int = 10000, freqs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        half = dim // 2
        if freqs is None:
            freqs = torch.exp(
                -torch.log(torch.tensor(max_period)) * torch.arange(start=0, end=half, dtype=torch.float32) / half
            ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: [N] or [N, T] — values in [0, 1] for GRN signal ratio.
        Returns:
            [..., hidden_dim] embedding.
        """
        # Flatten leading dims so we can run the sinusoid uniformly
        original_shape = t.shape
        t_flat = t.reshape(-1)
        t_freq = self.timestep_embedding(t_flat, self.frequency_embedding_size, freqs=self.freqs(t_flat.device))
        t_freq = t_freq.to(dtype=self.mlp[0].weight.dtype)
        t_emb = self.mlp(t_freq)
        # Restore leading dims
        return t_emb.reshape(*original_shape, -1)


def pack_per_sample_flat_audio_optional_t(
    prompt_h: torch.Tensor,
    lyric_h: torch.Tensor,
    vocal_ref_h: Optional[torch.Tensor],
    t_h: Optional[torch.Tensor],
    audio_h_flat: torch.Tensor,
    prompt_lens: torch.Tensor,
    lyric_lens: torch.Tensor,
    audio_lens_patched: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack `[prompt, lyric, optional vocal-ref, optional t-token, audio]` per sample.

    Args:
        prompt_h: ``[1, sum(prompt_lens), H]`` packed prompt hidden states.
        lyric_h: ``[1, sum(lyric_lens), H]`` packed lyric hidden states.
        vocal_ref_h: ``[N, V, H]`` per-sample vocal-reference tokens, or None.
        t_h: ``[N, T, H]`` per-sample timestep tokens, or None (block_adaln).
        audio_h_flat: ``[sum(audio_lens_patched), H]`` packed audio patches.
        prompt_lens, lyric_lens, audio_lens_patched: ``[N]`` per-sample lengths.

    Returns:
        ``(packed [1, total_len, H], position_ids [1, total_len])``; position ids
        restart at 0 for each sample, which is how packed attention finds the
        sample boundaries.
    """
    device = audio_h_flat.device
    prompt_lens = prompt_lens.to(device=device, dtype=torch.long)
    lyric_lens = lyric_lens.to(device=device, dtype=torch.long)
    audio_lens_patched = audio_lens_patched.to(device=device, dtype=torch.long)
    num_vocal_tokens = 0 if vocal_ref_h is None else vocal_ref_h.shape[1]
    num_t_tokens = 0 if t_h is None else t_h.shape[1]

    # Step 1: per-output-position sample id and position relative to that sample's start.
    sample_lens = prompt_lens + lyric_lens + audio_lens_patched + num_vocal_tokens + num_t_tokens
    sample_starts = torch.cumsum(sample_lens, dim=0) - sample_lens
    prompt_starts = torch.cumsum(prompt_lens, dim=0) - prompt_lens
    lyric_starts = torch.cumsum(lyric_lens, dim=0) - lyric_lens
    audio_starts = torch.cumsum(audio_lens_patched, dim=0) - audio_lens_patched

    total_len = int(sample_lens.sum().item())
    positions = torch.arange(total_len, device=device)
    sample_ids = torch.bucketize(positions, sample_starts[1:], right=True)
    rel_pos = positions - sample_starts[sample_ids]

    # Step 2: classify every output position into its segment.
    p_len = prompt_lens[sample_ids]
    l_len = lyric_lens[sample_ids]
    text_end = p_len + l_len
    vocal_end = text_end + num_vocal_tokens
    t_end = vocal_end + num_t_tokens

    is_prompt = rel_pos < p_len
    is_lyric = (rel_pos >= p_len) & (rel_pos < text_end)
    is_vocal = (rel_pos >= text_end) & (rel_pos < vocal_end)
    is_t = (rel_pos >= vocal_end) & (rel_pos < t_end)
    is_audio = rel_pos >= t_end

    # Step 3: concatenate all sources into one table and compute a gather index into it,
    # so the whole packing is a single vectorized gather (no per-sample Python loop).
    vocal_flat = (
        audio_h_flat.new_empty((0, audio_h_flat.shape[-1]))
        if vocal_ref_h is None
        else vocal_ref_h.reshape(-1, vocal_ref_h.shape[-1])
    )
    t_flat = audio_h_flat.new_empty((0, audio_h_flat.shape[-1])) if t_h is None else t_h.reshape(-1, t_h.shape[-1])
    source = torch.cat([prompt_h[0], lyric_h[0], vocal_flat, t_flat, audio_h_flat], dim=0)
    prompt_offset = 0
    lyric_offset = prompt_h.shape[1]
    vocal_offset = lyric_offset + lyric_h.shape[1]
    t_offset = vocal_offset + vocal_flat.shape[0]
    audio_offset = t_offset + t_flat.shape[0]

    source_idx = torch.empty(total_len, device=device, dtype=torch.long)
    source_idx[is_prompt] = prompt_offset + prompt_starts[sample_ids[is_prompt]] + rel_pos[is_prompt]
    source_idx[is_lyric] = lyric_offset + lyric_starts[sample_ids[is_lyric]] + rel_pos[is_lyric] - p_len[is_lyric]
    if vocal_ref_h is not None:
        source_idx[is_vocal] = (
            vocal_offset + sample_ids[is_vocal] * num_vocal_tokens + rel_pos[is_vocal] - text_end[is_vocal]
        )
    if t_h is not None:
        source_idx[is_t] = t_offset + sample_ids[is_t] * num_t_tokens + rel_pos[is_t] - vocal_end[is_t]
    source_idx[is_audio] = audio_offset + audio_starts[sample_ids[is_audio]] + rel_pos[is_audio] - t_end[is_audio]

    packed = source[source_idx].unsqueeze(0)
    position_ids = rel_pos.unsqueeze(0)
    return packed, position_ids


def extract_audio_segments_flat(
    packed_out: torch.Tensor,
    prompt_lens: torch.Tensor,
    lyric_lens: torch.Tensor,
    audio_lens_patched: torch.Tensor,
    num_pt_tokens: int = 1,
    num_vocal_tokens: int = 0,
) -> torch.Tensor:
    """Inverse of pack_per_sample_flat_audio; returns [Total_audio_patches, hidden].

    Vectorized: assigns each packed position to its sample via `bucketize` on sample start offsets,
    then keeps the positions after that sample's prompt, lyric, vocal and pt tokens.
    `num_vocal_tokens` must match the number of vocal-reference tokens packed before pt (default 0).
    """
    device = packed_out.device
    prompt_lens = prompt_lens.to(device=device, dtype=torch.long)
    lyric_lens = lyric_lens.to(device=device, dtype=torch.long)
    audio_lens_patched = audio_lens_patched.to(device=device, dtype=torch.long)
    sample_lens = prompt_lens + lyric_lens + audio_lens_patched + num_vocal_tokens + num_pt_tokens
    sample_starts = torch.cumsum(sample_lens, dim=0) - sample_lens
    total_len = int(sample_lens.sum().item())
    if total_len == 0:
        return packed_out.new_empty((0, packed_out.shape[-1]))
    positions = torch.arange(total_len, device=device)
    sample_ids = torch.bucketize(positions, sample_starts[1:], right=True)
    rel_pos = positions - sample_starts[sample_ids]
    audio_start = prompt_lens[sample_ids] + lyric_lens[sample_ids] + num_vocal_tokens + num_pt_tokens
    is_audio = rel_pos >= audio_start
    return packed_out[0, positions[is_audio]]


class FlowText2Music(nn.Module):
    """The in-context timestep, final-norm, patch-one path used by Flash."""

    def __init__(self, hidden, text_width, state):
        super().__init__()
        self.target_proj = nn.Linear(128, hidden)
        self.src_proj = nn.Linear(128, hidden)
        self.proj_in = nn.Conv1d(4 * hidden, hidden, 1)
        self.proj_out = nn.ConvTranspose1d(hidden, hidden, 1)
        self.prompt_proj = nn.Linear(text_width, hidden)
        self.lyric_proj = nn.Linear(text_width, hidden)
        self.flow_head = nn.Linear(hidden, 128)
        self.t_embed = TimestepEmbedding(hidden)
        self.embeddings = nn.Module()
        for name in ("mask_embed", "time_embed", "ace_music_token_embed"):
            size, width = state[f"embeddings.{name}.weight"].shape
            setattr(self.embeddings, name, nn.Embedding(size, width))
        music_width = self.embeddings.ace_music_token_embed.embedding_dim
        self.embeddings.ace_music_token_proj = nn.Linear(music_width, hidden, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.empty(1, 1, hidden))

    def build_vocal_token(
        self,
        prompt: torch.Tensor,
        *,
        vocal_seed: Optional[int] = None,
        vocal_spread: float = 0.0,
        vocal_prompt_blend: float = 0.0,
        neg_prompt: Optional[torch.Tensor] = None,
        neg_vocal_weight: float = 0.0,
    ) -> torch.Tensor:
        """Return a norm-preserving hyperspherical vocal-reference token around ``null_token``."""
        base = self.vocal_ref_encoder.null_token.float()
        if vocal_spread <= 0.0 and vocal_prompt_blend <= 0.0:
            return base.to(self.proj_in.weight.dtype)

        target_norm = base.norm()
        b_unit = F.normalize(base, dim=-1)
        delta = torch.zeros_like(base)

        if vocal_prompt_blend > 0.0:
            with torch.no_grad():
                p_dir = self.prompt_proj(prompt).float().mean(dim=1, keepdim=True)
            p_orth = p_dir - (p_dir * b_unit).sum(dim=-1, keepdim=True) * b_unit
            p_orth = F.normalize(p_orth, dim=-1)
            if neg_prompt is not None and neg_vocal_weight > 0.0:
                with torch.no_grad():
                    n_dir = self.prompt_proj(neg_prompt).float().mean(dim=1, keepdim=True)
                n_orth = n_dir - (n_dir * b_unit).sum(dim=-1, keepdim=True) * b_unit
                n_orth = F.normalize(n_orth, dim=-1)
                p_orth = F.normalize(p_orth - float(neg_vocal_weight) * n_orth, dim=-1)
            delta = delta + float(vocal_prompt_blend) * p_orth

        if vocal_spread > 0.0 and vocal_seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(vocal_seed) & 0x7FFFFFFF)
            rand_dir = torch.randn(base.shape, generator=gen, dtype=torch.float32).to(base.device)
            r_orth = rand_dir - (rand_dir * b_unit).sum(dim=-1, keepdim=True) * b_unit
            r_orth = F.normalize(r_orth, dim=-1)
            delta = delta + float(vocal_spread) * r_orth

        angle = delta.norm().clamp_max(1.35)
        if angle > 1e-6:
            tangent_unit = delta / delta.norm().clamp_min(1e-8)
            rotated = (torch.cos(angle) * b_unit + torch.sin(angle) * tangent_unit) * target_norm
        else:
            rotated = base
        return rotated.to(self.proj_in.weight.dtype)

    def can_batch_cfg(self, prompt_lens=None, lyric_lens=None) -> bool:
        """Return whether the attached transformer tower can cleanly run a batched CFG forward."""
        tower = getattr(self, "transformer", None)
        if tower is None:
            return False
        has_padding = False
        if prompt_lens is not None or lyric_lens is not None:
            p_lens = [int(x) for x in prompt_lens] if prompt_lens is not None else [0, 0]
            l_lens = [int(x) for x in lyric_lens] if lyric_lens is not None else [0, 0]
            if len(p_lens) != len(l_lens) or len(p_lens) < 2:
                return False
            totals = [p + l for p, l in zip(p_lens, l_lens)]
            has_padding = len(set(totals)) > 1
        if not has_padding:
            return True
        # Left-padded batching requires SDPA attention masking and direct access to tower layers & rotary.
        return (
            hasattr(tower, "layers")
            and hasattr(tower, "rotary")
            and hasattr(tower, "norm")
            and getattr(tower, "attention", "sdpa") == "sdpa"
        )

    def _run_tower_padded(
        self,
        hidden: torch.Tensor,
        positions: Tuple[torch.Tensor, torch.Tensor],
        attn_mask: torch.Tensor,
        reverse: torch.Tensor,
        audio_start: int,
        padded_rows: Tuple[Tuple[int, int], ...],
    ) -> torch.Tensor:
        """Run a left-padded batch through ``self.transformer``, keeping left-pad rows strictly zero.

        With left-padding rows held at zero before every layer:
        - Even GDN layers (forward causal conv1d + GDN scan, zero bias) see zeros before token 0,
          leaving recurrent state S == 0 at token 0 (exact match to batch=1).
        - Odd GDN layers (reverse scan via full flip) process valid tokens strictly BEFORE left-pad
          tokens in the causal scan, so valid outputs are exact; zeroing left-pad rows in-place
          restores the zero invariant for the next layer without allocating full-batch copies.
        - Self-attention layers mask left-pad keys via ``attn_mask`` and use per-sample shifted
          rotary ``positions``; zeroing left-pad rows in-place restores the invariant.
        - Refiner layers 18..23 attend only on ``audio_start = seq_len - length``, which aligns
          every batch element's audio segment identically.
        """
        tower = self.transformer
        has_refiner = bool(getattr(tower, "has_refiner", False))
        bidirectional = bool(getattr(tower, "bidirectional", True))
        attention = getattr(tower, "attention", "sdpa")
        if has_refiner and audio_start is None:
            raise ValueError("Refiner DiT layers require the native audio start position")
        for index, layer in enumerate(tower.layers):
            if has_refiner and index >= 18:
                direction = reverse if index % 2 and hasattr(layer, "linear_attn") else None
                hidden = _refiner_layer(layer, hidden, positions, attn_mask, direction, audio_start, attention)
                if hasattr(layer, "self_attn") or direction is not None:
                    for b, pad in padded_rows:
                        hidden[b, :pad].zero_()
            elif hasattr(layer, "self_attn"):
                hidden = layer(hidden, position_embeddings=positions, attention_mask=attn_mask)
                for b, pad in padded_rows:
                    hidden[b, :pad].zero_()
            elif bidirectional and index % 2:
                hidden = layer(hidden[:, reverse], position_embeddings=positions)[:, reverse]
                for b, pad in padded_rows:
                    hidden[b, :pad].zero_()
            else:
                hidden = layer(hidden, position_embeddings=positions)
        return tower.norm(hidden)

    def _forward_batched(
        self,
        value,
        source,
        chunk_mask,
        music_tokens,
        time,
        prompt,
        lyric,
        *,
        vocal_override=None,
        prompt_lens=None,
        lyric_lens=None,
    ):
        """Run a batched forward (e.g. batch=2 for cond + uncond APG CFG) with optional variable text lengths."""
        dtype = self.proj_in.weight.dtype
        batch, length, _ = value.shape
        device = value.device
        if (
            source.shape[:2] != (batch, length)
            or chunk_mask.shape != (batch, length)
            or music_tokens.shape != (batch, length)
        ):
            raise ValueError("Batched audio inputs must share [B, L] leading dimensions")
        if prompt.ndim != 3 or prompt.shape[0] != batch or lyric.ndim != 3 or lyric.shape[0] != batch:
            raise ValueError("Batched prompt and lyric tensors must have shape [B, T, D]")

        pos = torch.arange(length, device=device)
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        target_emb = self.target_proj(value.to(dtype))
        src_emb = self.src_proj(source.to(dtype))
        mask_emb = self.embeddings.mask_embed(chunk_mask)
        time_emb = table(marks).unsqueeze(0).expand(batch, -1, -1)
        audio_4d = torch.cat([target_emb, src_emb, mask_emb, time_emb], dim=-1)
        audio_h = F.linear(audio_4d, self.proj_in.weight[:, :, 0], self.proj_in.bias)
        music_h = self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(music_tokens))
        audio_h = audio_h + music_h

        prompt_h = self.prompt_proj(prompt.to(dtype))
        lyric_h = self.lyric_proj(lyric.to(dtype))
        if vocal_override is None:
            vocal = self.vocal_ref_encoder.null_token.expand(batch, -1, -1).to(prompt_h.dtype)
        else:
            vocal = vocal_override.to(device=device, dtype=prompt_h.dtype)
            if vocal.shape[0] == 1 and batch > 1:
                vocal = vocal.expand(batch, -1, -1)
        if time.ndim == 1 and time.shape[0] == 1 and batch > 1:
            time = time.expand(batch)
        time_h = self.t_embed(time).unsqueeze(1).to(prompt_h.dtype)

        p_max = prompt_h.shape[1]
        l_max = lyric_h.shape[1]
        p_lens = [p_max] * batch if prompt_lens is None else [int(x) for x in prompt_lens]
        l_lens = [l_max] * batch if lyric_lens is None else [int(x) for x in lyric_lens]
        if len(p_lens) != batch or len(l_lens) != batch:
            raise ValueError("prompt_lens and lyric_lens must have one entry per batch element")
        for p_len, l_len in zip(p_lens, l_lens):
            if not (0 <= p_len <= p_max) or not (0 <= l_len <= l_max):
                raise ValueError("prompt_lens/lyric_lens out of bounds for padded text tensor")

        sample_lens = [p_len + l_len + 2 + length for p_len, l_len in zip(p_lens, l_lens)]
        seq_len = max(sample_lens)
        pads = [seq_len - s_len for s_len in sample_lens]
        has_padding = any(pad > 0 for pad in pads)
        audio_start = seq_len - length
        reverse = torch.arange(seq_len - 1, -1, -1, device=device)

        if not has_padding:
            if all(p == p_max for p in p_lens) and all(l == l_max for l in l_lens):
                packed = torch.cat([prompt_h, lyric_h, vocal, time_h, audio_h], dim=1)
            else:
                packed = prompt_h.new_empty((batch, seq_len, prompt_h.shape[-1]))
                packed[:, audio_start:] = audio_h
                for b, (p_len, l_len) in enumerate(zip(p_lens, l_lens)):
                    if p_len:
                        packed[b, :p_len] = prompt_h[b, :p_len]
                    if l_len:
                        packed[b, p_len : p_len + l_len] = lyric_h[b, :l_len]
                    packed[b, p_len + l_len] = vocal[b, 0]
                    packed[b, p_len + l_len + 1] = time_h[b, 0]
            positions = self.transformer.positions(seq_len, packed.dtype)
            hidden = self.transformer(packed, positions, reverse=reverse, audio_start=audio_start)
        else:
            if not self.can_batch_cfg(p_lens, l_lens):
                raise ValueError("Attached transformer does not support variable-length padded batching")
            packed = prompt_h.new_zeros((batch, seq_len, prompt_h.shape[-1]))
            packed[:, audio_start:] = audio_h
            for b, (pad, p_len, l_len) in enumerate(zip(pads, p_lens, l_lens)):
                cur = pad
                if p_len:
                    packed[b, cur : cur + p_len] = prompt_h[b, :p_len]
                    cur += p_len
                if l_len:
                    packed[b, cur : cur + l_len] = lyric_h[b, :l_len]
                    cur += l_len
                packed[b, cur] = vocal[b, 0]
                packed[b, cur + 1] = time_h[b, 0]

            ar = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, seq_len)
            pad_t = torch.tensor(pads, device=device, dtype=torch.long).unsqueeze(1)
            valid_2d = ar >= pad_t
            padded_rows = tuple((b, pad) for b, pad in enumerate(pads) if pad > 0)
            pos_ids = (ar - pad_t).clamp_min(0)
            positions = self.transformer.rotary(torch.empty(0, device=device, dtype=packed.dtype), pos_ids)
            attn_mask = packed.new_zeros((batch, 1, 1, seq_len)).masked_fill(~valid_2d[:, None, None, :], float("-inf"))
            hidden = self._run_tower_padded(packed, positions, attn_mask, reverse, audio_start, padded_rows)

        audio_out = hidden[:, audio_start:]
        depatched = F.linear(audio_out, self.proj_out.weight[:, :, 0].T, self.proj_out.bias)
        return self.flow_head(depatched)

    def prepare_window(self, source, chunk_mask, music_tokens, prompt, lyric, *, vocal_override=None):
        """Precompute the ODE-invariant projections, embeddings, RoPE and reverse index once per window."""
        dtype = self.proj_in.weight.dtype
        length = len(source)
        device = source.device
        pos = torch.arange(length, device=device)
        # Each call starts at the training silence prefix. Time IDs mark every fifth frame.
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        src_emb = self.src_proj(source.to(dtype))
        mask_emb = self.embeddings.mask_embed(chunk_mask)
        time_emb = table(marks)
        static_tail = torch.cat([src_emb, mask_emb, time_emb], dim=-1)
        music_h = self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(music_tokens))

        prompt_h = self.prompt_proj(prompt)
        lyric_h = self.lyric_proj(lyric)
        vocal = (self.vocal_ref_encoder.null_token if vocal_override is None else vocal_override).to(prompt_h.dtype)
        prefix_h = torch.cat([prompt_h, lyric_h, vocal], dim=1)
        total_len = prefix_h.shape[1] + 1 + length
        positions = self.transformer.positions(total_len, prefix_h.dtype)
        reverse = torch.arange(total_len - 1, -1, -1, device=device, dtype=torch.long)
        self.t_embed.freqs(device)
        return prefix_h, static_tail, music_h, positions, reverse

    def forward(
        self,
        value,
        source,
        chunk_mask,
        music_tokens,
        time,
        prompt,
        lyric,
        *,
        vocal_override=None,
        prompt_lens=None,
        lyric_lens=None,
        prepared=None,
    ):
        """Run the forward at one ODE time on one song (2D) or a batch of songs (3D)."""
        if value.ndim == 3:
            return self._forward_batched(
                value,
                source,
                chunk_mask,
                music_tokens,
                time,
                prompt,
                lyric,
                vocal_override=vocal_override,
                prompt_lens=prompt_lens,
                lyric_lens=lyric_lens,
            )
        if prepared is None:
            prepared = self.prepare_window(
                source, chunk_mask, music_tokens, prompt, lyric, vocal_override=vocal_override
            )
        prefix_h, static_tail, music_h, positions, reverse = prepared
        dtype = self.proj_in.weight.dtype
        length = value.shape[0]
        target_emb = self.target_proj(value.to(dtype))
        audio_4d_flat = torch.cat([target_emb, static_tail], dim=-1)
        # These are the patch_size == 1 branches of the native patchifier and depatchifier.
        audio_h = F.linear(audio_4d_flat, self.proj_in.weight[:, :, 0], self.proj_in.bias) + music_h
        time_h = self.t_embed(time).unsqueeze(1).to(prefix_h.dtype)
        # Single-sample packing and extraction avoid two .item() GPU-CPU sync stalls per ODE step
        # and are bit-identical to pack_per_sample_flat_audio_optional_t / extract_audio_segments_flat.
        packed = torch.cat([prefix_h, time_h, audio_h.unsqueeze(0)], dim=1)
        hidden = self.transformer(packed, positions, reverse=reverse, audio_start=packed.shape[1] - length)
        audio_out = hidden[0, -length:]
        depatched = F.linear(audio_out, self.proj_out.weight[:, :, 0].T, self.proj_out.bias)
        return self.flow_head(depatched)
