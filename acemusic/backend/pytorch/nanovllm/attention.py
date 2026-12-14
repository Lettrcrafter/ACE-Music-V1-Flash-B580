"""Attention for the two kinds of call the Flash loop makes: a prefill and a decode step.

Prefill hands a whole prefix to PyTorch's fused SDPA, which on this ROCm build reaches
AOTriton's flash kernels only when ``TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`` is set
(gfx1200 is not in PyTorch's default enable list). Decode cannot use SDPA: flash rejects a
non-null ``attn_mask``, and the mask is exactly what a cache needs. It also cannot slice the
cache to the exact length, because a captured graph has a frozen shape. The Triton kernel
below therefore reads the live sequence length from device memory and loops ``while start <
ctx``, which was measured to capture and replay correctly through ``torch.cuda.CUDAGraph``
(cosine 0.999999 against a float32 reference for every length from 1 to 8 192).

``ACEMUSIC_NANOVLLM_DECODE_ATTN=sdpa`` selects a masked SDPA decode instead; it is slower
and restricts the graph to one padded length, so it exists only to isolate a Triton fault.
"""

import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from ....host.accelerator import gpu_synchronize, is_gpu_type

BLOCK = 128
SPLIT_KV_SPLITS = int(os.environ.get("ACEMUSIC_NANOVLLM_KV_SPLITS", "16"))
SPLIT_KV_BLOCK = 64


@triton.jit
def _decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    ctx_ptr,
    stride_kb,
    stride_kt,
    stride_vb,
    stride_vt,
    scale,
    D: tl.constexpr,
    GQA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One query row per program; online softmax over ``ctx[0]`` keys of one KV head."""
    head = tl.program_id(0)
    kv_head = head // GQA
    ctx = tl.load(ctx_ptr)
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + head * D + offs_d).to(tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)
    m_i = -float("inf")
    l_i = 0.0
    start = 0
    while start < ctx:
        offs_t = start + tl.arange(0, BLOCK)
        mask_t = offs_t < ctx
        # Row-major tiles: a column-major load compiles without error on this ROCm build but
        # returns garbage (cosine 0.015 in the probe), so keep ``offs_t[:, None]`` first.
        k = tl.load(
            k_ptr + kv_head * stride_kb + offs_t[:, None] * stride_kt + offs_d[None, :], mask=mask_t[:, None], other=0.0
        ).to(tl.float32)
        s = tl.sum(k * q[None, :], axis=1) * scale
        s = tl.where(mask_t, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(
            v_ptr + kv_head * stride_vb + offs_t[:, None] * stride_vt + offs_d[None, :], mask=mask_t[:, None], other=0.0
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
        m_i = m_new
        start += BLOCK
    tl.store(o_ptr + head * D + offs_d, (acc / l_i).to(tl.bfloat16))


@triton.jit
def _decode_splitk_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    part_o_ptr,
    part_m_ptr,
    part_l_ptr,
    ctx_ptr,
    stride_kb,
    stride_kt,
    stride_vb,
    stride_vt,
    scale,
    D: tl.constexpr,
    GQA: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Split-KV Stage 1: each program processes one (head, split) chunk of the KV cache."""
    head = tl.program_id(0)
    split = tl.program_id(1)
    kv_head = head // GQA
    ctx = tl.load(ctx_ptr)

    # Evenly partition [0, ctx) across SPLITS splits, aligned to BLOCK where possible
    per_split = tl.cdiv(ctx, SPLITS)
    split_start = split * per_split
    split_end = tl.minimum(split_start + per_split, ctx)

    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + head * D + offs_d).to(tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)
    m_i = -float("inf")
    l_i = 0.0

    start = split_start
    while start < split_end:
        offs_t = start + tl.arange(0, BLOCK)
        mask_t = offs_t < split_end
        k = tl.load(
            k_ptr + kv_head * stride_kb + offs_t[:, None] * stride_kt + offs_d[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.float32)
        s = tl.sum(k * q[None, :], axis=1) * scale
        s = tl.where(mask_t, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - m_new), 0.0)
        p = tl.where(mask_t, tl.exp(s - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(
            v_ptr + kv_head * stride_vb + offs_t[:, None] * stride_vt + offs_d[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
        m_i = m_new
        start += BLOCK

    slot = head * SPLITS + split
    tl.store(part_o_ptr + slot * D + offs_d, acc)
    tl.store(part_m_ptr + slot, m_i)
    tl.store(part_l_ptr + slot, l_i)


@triton.jit
def _decode_splitk_reduce_kernel(
    part_o_ptr,
    part_m_ptr,
    part_l_ptr,
    o_ptr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Split-KV Stage 2: exact online-softmax reduction across SPLITS partial results."""
    head = tl.program_id(0)
    offs_s = tl.arange(0, SPLITS)
    offs_d = tl.arange(0, D)

    base_s = head * SPLITS + offs_s
    m_s = tl.load(part_m_ptr + base_s)
    l_s = tl.load(part_l_ptr + base_s)
    m_global = tl.max(m_s, axis=0)
    valid = l_s > 0.0
    scale_s = tl.where(valid, tl.exp(m_s - m_global), 0.0)
    l_global = tl.sum(l_s * scale_s, axis=0)

    o_tiles = tl.load(part_o_ptr + (base_s[:, None] * D) + offs_d[None, :])
    acc = tl.sum(o_tiles * scale_s[:, None], axis=0)
    tl.store(o_ptr + head * D + offs_d, (acc / l_global).to(OUT_DTYPE))


def decode_attention(query, cache, slot, scale, out):
    """Attention for one token; ``query`` is ``[heads, head_dim]`` and ``out`` is reused.

    ``cache.k[slot]`` / ``cache.v[slot]`` are the layer's ``[max_seq, kv_heads, head_dim]``
    rows and ``cache.ctx`` the device-side length, which already includes this token.
    """
    keys = cache.k_layer(slot)
    values = cache.v_layer(slot)
    heads, dim = query.shape
    kv_heads = keys.shape[1]
    split_default = "1" if query.device.type == "xpu" else "0"
    use_splitk = os.environ.get("ACEMUSIC_NANOVLLM_SPLIT_KV", split_default) == "1" and (SPLIT_KV_SPLITS & (SPLIT_KV_SPLITS - 1)) == 0
    if use_splitk:
        part_o, part_m, part_l = cache.splitk_buffers(heads, SPLIT_KV_SPLITS)
        _decode_splitk_kernel[(heads, SPLIT_KV_SPLITS)](
            query,
            keys,
            values,
            part_o,
            part_m,
            part_l,
            cache.ctx,
            keys.stride(1),
            keys.stride(0),
            values.stride(1),
            values.stride(0),
            scale,
            D=dim,
            GQA=heads // kv_heads,
            SPLITS=SPLIT_KV_SPLITS,
            BLOCK=SPLIT_KV_BLOCK,
            num_warps=2,
        )
        _decode_splitk_reduce_kernel[(heads,)](
            part_o,
            part_m,
            part_l,
            out,
            D=dim,
            SPLITS=SPLIT_KV_SPLITS,
            OUT_DTYPE=tl.bfloat16 if out.dtype is torch.bfloat16 else tl.float16,
            num_warps=2,
        )
        return out
    _decode_kernel[(heads,)](
        query,
        keys,
        values,
        out,
        cache.ctx,
        keys.stride(1),
        keys.stride(0),
        values.stride(1),
        values.stride(0),
        scale,
        D=dim,
        GQA=heads // kv_heads,
        BLOCK=BLOCK,
    )
    return out


def masked_decode_attention(query, cache, slot, scale, length, out):
    """The escape hatch: masked SDPA over ``length`` padded keys, one fixed length per graph.

    ``length`` must be a constant of the captured graph, so the caller passes the whole
    cache when it selects this mode; the mask still reads the live ``ctx`` on the device.
    """
    dim = query.shape[-1]
    heads = query.shape[0]
    keys = cache.k_layer(slot)[:length].permute(1, 0, 2).unsqueeze(0)
    values = cache.v_layer(slot)[:length].permute(1, 0, 2).unsqueeze(0)
    mask = torch.arange(length, device=query.device)[None, None, None, :] < cache.ctx
    result = torch.nn.functional.scaled_dot_product_attention(
        query.view(1, heads, 1, dim), keys, values, attn_mask=mask, enable_gqa=True
    )
    out.copy_(result.view(heads, dim))
    return out


def extend_attention(queries, cache, slot, scale):
    """A block of ``K`` new rows attending causally over the cache they were just written to.

    This is the verification step of speculative decoding: the block's own rows are already in
    the cache and ``ctx`` already counts them, so query ``i`` may read keys up to
    ``ctx - K + i``. That mask is what keeps it causal, and it is the reason this path cannot
    use fused flash attention — flash rejects a non-null mask — so it runs SDPA with an
    explicit mask over the whole cache. It is a per-round step of a few rows, not the per-token
    decode, which keeps the fast Triton kernel.
    """
    rows = queries.shape[0]
    valid = int(cache.ctx.item())
    keys = cache.k_layer(slot)[:valid]
    values = cache.v_layer(slot)[:valid]
    positions = torch.arange(valid, device=queries.device)
    limit = valid - rows + 1 + torch.arange(rows, device=queries.device)
    mask = (positions[None, :] < limit[:, None])[None, None]  # [1, 1, rows, valid]
    result = torch.nn.functional.scaled_dot_product_attention(
        queries.transpose(0, 1).unsqueeze(0),  # [1, heads, rows, dim]
        keys.transpose(0, 1).unsqueeze(0),  # [1, kv, max_seq, dim]
        values.transpose(0, 1).unsqueeze(0),
        attn_mask=mask,
        enable_gqa=True,
        scale=scale,
    )
    return result[0].transpose(0, 1)  # [rows, heads, dim]


def prefill_context(flash):
    """Use AOTriton for the prefill when the probe found it, else let PyTorch choose."""
    if flash is None:
        return nullcontext()
    from torch.nn.attention import sdpa_kernel

    return sdpa_kernel(flash)


def probe_flash(device, dtype):
    """Whether fused flash attention runs here; the answer is logged by the runner.

    PyTorch asks for ``TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`` before its ROCm flash
    path accepts an architecture outside the default list. The probe runs the same call the
    prefill makes, so a missing image (or a build without AOTriton) is reported once at
    start-up instead of silently falling back to the math kernel mid-song.
    """
    if not is_gpu_type(device.type):
        return None
    enabled = os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "").lower()
    if enabled not in ("1", "true", "yes", "on"):
        return None
    from torch.nn.attention import SDPBackend, sdpa_kernel

    heads, kv_heads, dim, length = 8, 2, 256, 16
    try:
        q = torch.zeros(1, heads, length, dim, device=device, dtype=dtype)
        k = torch.zeros(1, kv_heads, length, dim, device=device, dtype=dtype)
        v = torch.zeros(1, kv_heads, length, dim, device=device, dtype=dtype)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        gpu_synchronize(device)
    except Exception:
        return None
    return SDPBackend.FLASH_ATTENTION


def decode_mode():
    """``triton`` (default) or ``sdpa`` from ``ACEMUSIC_NANOVLLM_DECODE_ATTN``."""
    value = os.environ.get("ACEMUSIC_NANOVLLM_DECODE_ATTN", "triton").strip().lower()
    if value not in ("triton", "sdpa"):
        raise ValueError(f"ACEMUSIC_NANOVLLM_DECODE_ATTN={value!r} is not 'triton' or 'sdpa'")
    return value


__all__ = [
    "decode_attention",
    "extend_attention",
    "masked_decode_attention",
    "prefill_context",
    "probe_flash",
    "decode_mode",
    "BLOCK",
]
