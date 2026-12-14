"""Custom Triton-XPU kernels tuned for Intel Arc B580 (BMG-G21, Xe2) and PyTorch XPU.

Provides drop-in accelerated kernels for:
1. ``triton_causal_conv1d_update``: single-launch graph-capturable 4-tap depthwise conv update + SiLU.
2. ``triton_causal_conv1d_fn``: full-sequence depthwise causal conv1d + optional bias + SiLU.
3. ``triton_chunk_gated_delta_rule``: fused Triton UT-solve + register-resident state chunk scan
   eliminating ``torch.linalg.solve_triangular`` and per-chunk Python loops in DiT / GDN prefill.
4. ``triton_snake_beta``: single-pass ``x + sin(x * alpha)^2 * inverse_beta`` for SpecDecoder.
"""

from __future__ import annotations

import threading

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


_TRIU_MASK_CACHE: dict[tuple[int, str, int], torch.Tensor] = {}
_TRIU_LOCK = threading.Lock()


if triton is not None:

    @triton.jit
    def _causal_conv1d_update_k4_kernel(
        x_ptr,
        state_ptr,
        weight_ptr,
        bias_ptr,
        out_ptr,
        C,
        stride_xb,
        stride_xc,
        stride_sb,
        stride_sc,
        stride_w,
        stride_ob,
        stride_oc,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_C: tl.constexpr,
        INPUT_DTYPE: tl.constexpr,
    ):
        """Shift 3-slot conv_state left, insert new x, convolve with k=4 weights, apply SiLU."""
        b = tl.program_id(0)
        cb = tl.program_id(1)
        c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = c < C

        s_base = state_ptr + b * stride_sb + c * stride_sc
        s0 = tl.load(s_base + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + 2, mask=mask, other=0.0).to(tl.float32)
        xn = tl.load(x_ptr + b * stride_xb + c * stride_xc, mask=mask, other=0.0).to(tl.float32)

        # Shift conv_state in place: [s1, s2, xn]
        tl.store(s_base + 0, s1.to(INPUT_DTYPE), mask=mask)
        tl.store(s_base + 1, s2.to(INPUT_DTYPE), mask=mask)
        tl.store(s_base + 2, xn.to(INPUT_DTYPE), mask=mask)

        w_base = weight_ptr + c * stride_w
        w0 = tl.load(w_base + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3, mask=mask, other=0.0).to(tl.float32)

        acc = s0 * w0 + s1 * w1 + s2 * w2 + xn * w3
        if HAS_BIAS:
            acc += tl.load(bias_ptr + c, mask=mask, other=0.0).to(tl.float32)
        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + b * stride_ob + c * stride_oc, acc.to(INPUT_DTYPE), mask=mask)

    @triton.jit
    def _causal_conv1d_fn_k4_kernel(
        x_ptr,
        weight_ptr,
        bias_ptr,
        out_ptr,
        C,
        T,
        stride_xb,
        stride_xc,
        stride_xt,
        stride_w,
        stride_ob,
        stride_oc,
        stride_ot,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_T: tl.constexpr,
        OUT_DTYPE: tl.constexpr,
    ):
        """Full-sequence depthwise causal conv1d (kernel_size=4) + optional bias + SiLU."""
        b = tl.program_id(0)
        cb = tl.program_id(1)
        tb = tl.program_id(2)

        c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        t = tb * BLOCK_T + tl.arange(0, BLOCK_T)
        c_mask = c < C
        t_mask = t < T

        w_base = weight_ptr + c * stride_w
        w0 = tl.load(w_base + 0, mask=c_mask, other=0.0).to(tl.float32)[:, None]
        w1 = tl.load(w_base + 1, mask=c_mask, other=0.0).to(tl.float32)[:, None]
        w2 = tl.load(w_base + 2, mask=c_mask, other=0.0).to(tl.float32)[:, None]
        w3 = tl.load(w_base + 3, mask=c_mask, other=0.0).to(tl.float32)[:, None]

        x_base = x_ptr + b * stride_xb + c[:, None] * stride_xc
        t0 = t - 3
        t1 = t - 2
        t2 = t - 1
        x0 = tl.load(x_base + t0[None, :] * stride_xt, mask=c_mask[:, None] & (t0[None, :] >= 0) & (t0[None, :] < T), other=0.0).to(tl.float32)
        x1 = tl.load(x_base + t1[None, :] * stride_xt, mask=c_mask[:, None] & (t1[None, :] >= 0) & (t1[None, :] < T), other=0.0).to(tl.float32)
        x2 = tl.load(x_base + t2[None, :] * stride_xt, mask=c_mask[:, None] & (t2[None, :] >= 0) & (t2[None, :] < T), other=0.0).to(tl.float32)
        x3 = tl.load(x_base + t[None, :] * stride_xt, mask=c_mask[:, None] & t_mask[None, :], other=0.0).to(tl.float32)

        acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
        if HAS_BIAS:
            acc += tl.load(bias_ptr + c, mask=c_mask, other=0.0).to(tl.float32)[:, None]
        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)

        o_base = out_ptr + b * stride_ob + c[:, None] * stride_oc + t[None, :] * stride_ot
        tl.store(o_base, acc.to(OUT_DTYPE), mask=c_mask[:, None] & t_mask[None, :])

    @triton.jit
    def _gdn_solve_tril_kernel(
        ut_ptr,
        inv_ptr,
        stride_b,
        stride_r,
        stride_c,
        C: tl.constexpr,
    ):
        """Invert unit lower-triangular [C, C] matrix per (batch, head, chunk) in registers."""
        pid = tl.program_id(0)
        base_in = ut_ptr + pid * stride_b
        base_out = inv_ptr + pid * stride_b

        cols = tl.arange(0, C)
        rows = tl.arange(0, C)
        # Start with A_inv = I; build row i from rows 0..i-1 via forward substitution.
        A = tl.where(rows[:, None] == cols[None, :], 1.0, 0.0).to(tl.float32)
        for i in range(1, C):
            # Broadcast row i of -L_tile across columns and dot with A
            l_row = tl.load(base_in + i * stride_r + cols * stride_c, mask=cols < i, other=0.0).to(tl.float32)
            # contrib[j] = -sum_k l_row[k] * A[k, j]
            contrib = -tl.sum(l_row[:, None] * A, axis=0)
            is_row_i = rows[:, None] == i
            is_col_lt = cols[None, :] < i
            A = tl.where(is_row_i & is_col_lt, contrib[None, :], A)

        tl.store(base_out + rows[:, None] * stride_r + cols[None, :] * stride_c, A)

    @triton.jit
    def _gdn_chunk_scan_kernel(
        q_ptr,
        k_ptr,
        w_ptr,
        u_ptr,
        intra_ptr,
        cd_ptr,
        state_ptr,
        out_ptr,
        final_state_ptr,
        B,
        H,
        NC,
        C: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BV: tl.constexpr,
        HAS_INIT: tl.constexpr,
        SAVE_FINAL: tl.constexpr,
        stride_qb,
        stride_qh,
        stride_qn,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kt,
        stride_kd,
        stride_wb,
        stride_wh,
        stride_wn,
        stride_wt,
        stride_wd,
        stride_ub,
        stride_uh,
        stride_un,
        stride_ut,
        stride_ud,
        stride_ib,
        stride_ih,
        stride_in,
        stride_ir,
        stride_ic,
        stride_cdb,
        stride_cdh,
        stride_cdn,
        stride_sb,
        stride_sh,
        stride_sk,
        stride_sv,
    ):
        """Sequential chunk scan over NC chunks with [KD, BV] state resident in registers."""
        bh = tl.program_id(0)
        vb = tl.program_id(1)
        b = bh // H
        h = bh % H

        offs_c = tl.arange(0, C)
        offs_k = tl.arange(0, KD)
        offs_v = vb * BV + tl.arange(0, BV)
        v_mask = offs_v < VD

        if HAS_INIT:
            S = tl.load(
                state_ptr + b * stride_sb + h * stride_sh + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
                mask=v_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            S = tl.zeros([KD, BV], dtype=tl.float32)

        q_bh = q_ptr + b * stride_qb + h * stride_qh
        k_bh = k_ptr + b * stride_kb + h * stride_kh
        w_bh = w_ptr + b * stride_wb + h * stride_wh
        u_bh = u_ptr + b * stride_ub + h * stride_uh
        i_bh = intra_ptr + b * stride_ib + h * stride_ih
        cd_bh = cd_ptr + b * stride_cdb + h * stride_cdh

        for n in range(0, NC):
            w_tile = tl.load(w_bh + n * stride_wn + offs_c[:, None] * stride_wt + offs_k[None, :] * stride_wd).to(tl.float32)
            u_tile = tl.load(
                u_bh + n * stride_un + offs_c[:, None] * stride_ut + offs_v[None, :] * stride_ud,
                mask=v_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            # v_new = u - w @ S  ([C, KD] @ [KD, BV] -> [C, BV])
            v_new = u_tile - tl.dot(w_tile, S, input_precision="tf32")

            q_tile = tl.load(q_bh + n * stride_qn + offs_c[:, None] * stride_qt + offs_k[None, :] * stride_qd).to(tl.float32)
            intra_tile = tl.load(i_bh + n * stride_in + offs_c[:, None] * stride_ir + offs_c[None, :] * stride_ic).to(tl.float32)

            inter_attn = tl.dot(q_tile, S, input_precision="tf32")
            intra_attn = tl.dot(intra_tile, v_new, input_precision="tf32")
            out_tile = inter_attn + intra_attn

            tl.store(
                out_ptr + b * stride_ub + h * stride_uh + n * stride_un + offs_c[:, None] * stride_ut + offs_v[None, :] * stride_ud,
                out_tile,
                mask=v_mask[None, :],
            )

            k_tile = tl.load(k_bh + n * stride_kn + offs_c[:, None] * stride_kt + offs_k[None, :] * stride_kd).to(tl.float32)
            cd_val = tl.load(cd_bh + n * stride_cdn).to(tl.float32)
            S = S * cd_val + tl.dot(tl.trans(k_tile), v_new, input_precision="tf32")

        if SAVE_FINAL:
            tl.store(
                final_state_ptr + b * stride_sb + h * stride_sh + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
                S,
                mask=v_mask[None, :],
            )

    @triton.jit
    def _snake_beta_kernel(
        x_ptr,
        a_ptr,
        b_ptr,
        out_ptr,
        N,
        C,
        F_DIM,
        IS_1D: tl.constexpr,
        IS_NHWC: tl.constexpr,
        BLOCK: tl.constexpr,
        DTYPE: tl.constexpr,
    ):
        """Single-pass fused ``x + sin(x * alpha)^2 * inverse_beta``."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if IS_1D:
            idx = (offs // F_DIM) % C
        elif IS_NHWC:
            idx = (offs // C) % F_DIM
        else:
            idx = offs % F_DIM
        alpha = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        inv_beta = tl.load(b_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        s = tl.sin(x * alpha)
        y = x + (s * s) * inv_beta
        tl.store(out_ptr + offs, y.to(DTYPE), mask=mask)


def triton_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
) -> torch.Tensor:
    """Single-launch graph-capturable depthwise causal conv1d update (kernel_size=4)."""
    squeeze_last = x.ndim == 2
    x_in = x.unsqueeze(-1) if squeeze_last else x
    B, C, L = x_in.shape
    if (
        triton is None
        or L != 1
        or weight.ndim != 2
        or weight.shape[1] != 4
        or conv_state.shape[-1] != 3
        or conv_state.stride(-1) != 1
        or weight.stride(-1) != 1
        or conv_state.dtype != x_in.dtype
        or (bias is not None and bias.stride(0) != 1)
        or activation not in (None, "silu")
        or x_in.device.type not in ("xpu", "cuda")
    ):
        joined = torch.cat([conv_state, x_in], dim=-1).to(weight.dtype)
        conv_state.copy_(joined[:, :, -conv_state.shape[-1] :])
        out = F.conv1d(joined, weight.unsqueeze(1), bias, groups=C)[:, :, -1:]
        if activation == "silu":
            out = F.silu(out)
        out = out.to(x.dtype)
        return out.squeeze(-1) if squeeze_last else out

    out = torch.empty_like(x_in)
    BLOCK_C = 128
    dtype_map = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}
    in_dtype = dtype_map[x_in.dtype]
    _causal_conv1d_update_k4_kernel[(B, triton.cdiv(C, BLOCK_C))](
        x_in,
        conv_state,
        weight,
        bias if bias is not None else weight,
        out,
        C,
        x_in.stride(0),
        x_in.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        weight.stride(0),
        out.stride(0),
        out.stride(1),
        HAS_BIAS=bias is not None,
        APPLY_SILU=(activation == "silu"),
        BLOCK_C=BLOCK_C,
        INPUT_DTYPE=in_dtype,
        num_warps=4,
    )
    return out.squeeze(-1) if squeeze_last else out


def triton_causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    dilation: int = 1,
) -> torch.Tensor:
    """Full-sequence depthwise causal conv1d (kernel_size=4) + optional bias + SiLU."""
    if (
        triton is None
        or dilation != 1
        or weight.ndim != 2
        or weight.shape[1] != 4
        or weight.stride(-1) != 1
        or (bias is not None and bias.stride(0) != 1)
        or activation not in (None, "silu")
        or x.device.type not in ("xpu", "cuda")
    ):
        B, C, T = x.shape
        padding = (weight.shape[-1] - 1) * dilation
        out = F.conv1d(x.to(weight.dtype), weight.unsqueeze(1), bias=bias, padding=padding, groups=C, dilation=dilation)
        out = out[:, :, :T]
        if activation == "silu":
            out = F.silu(out)
        return out.to(x.dtype)

    B, C, T = x.shape
    out = torch.empty_like(x)
    BLOCK_C = 32
    BLOCK_T = 64
    dtype_map = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}
    out_dtype = dtype_map[x.dtype]
    _causal_conv1d_fn_k4_kernel[(B, triton.cdiv(C, BLOCK_C), triton.cdiv(T, BLOCK_T))](
        x,
        weight,
        bias if bias is not None else weight,
        out,
        C,
        T,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        weight.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        HAS_BIAS=bias is not None,
        APPLY_SILU=(activation == "silu"),
        BLOCK_C=BLOCK_C,
        BLOCK_T=BLOCK_T,
        OUT_DTYPE=out_dtype,
        num_warps=4,
    )
    return out


def triton_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 16,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused Triton-XPU chunked gated delta rule tuned for Intel Arc B580 Xe2 XMX."""
    # C=16, BV=16, num_warps=4 with tf32 XMX tl.dot avoids register spills and saturates 20 Xe2 cores.
    if query.device.type == "xpu" and chunk_size > 16:
        chunk_size = 16
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    if (
        triton is None
        or query.device.type not in ("xpu", "cuda")
        or chunk_size not in (16, 32, 64)
        or k_head_dim < 16
        or (k_head_dim & (k_head_dim - 1)) != 0
    ):
        # Fallback to exact reference implementation
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

        return torch_chunk_gated_delta_rule(
            query,
            key,
            value,
            g,
            beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    decay = g
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    query, key, value, beta, decay = (
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    )
    if use_qk_l2norm_in_kernel:
        query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)
    query = query * (k_head_dim**-0.5)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size:
        query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
        beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

    total_len = sequence_length + pad_size
    num_chunks = total_len // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = (
        x.reshape(batch_size, num_v_heads, num_chunks, chunk_size, x.shape[-1])
        for x in (query, key, k_beta, v_beta)
    )
    decay = decay.reshape(batch_size, num_v_heads, num_chunks, chunk_size)

    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    mask_key = (chunk_size, query.device.type, query.device.index or 0)
    with _TRIU_LOCK:
        strictly_upper_mask = _TRIU_MASK_CACHE.get(mask_key)
        if strictly_upper_mask is None:
            strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
            _TRIU_MASK_CACHE[mask_key] = strictly_upper_mask
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf")).exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    # Solve L * X = Y via Triton forward substitution (avoids MKL/CPU solve_triangular fallback)
    ut_flat = ut_system.reshape(-1, chunk_size, chunk_size).contiguous()
    inv_flat = torch.empty_like(ut_flat)
    _gdn_solve_tril_kernel[(ut_flat.shape[0],)](
        ut_flat,
        inv_flat,
        ut_flat.stride(0),
        ut_flat.stride(1),
        ut_flat.stride(2),
        C=chunk_size,
        num_warps=2,
    )
    a_inv = inv_flat.view_as(ut_system)
    new_values = a_inv @ v_beta
    k_cumdecay = a_inv @ decayed_k_beta

    query = (query * cum_decay.exp().unsqueeze(-1)).contiguous()
    key = (key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)).contiguous()
    chunk_decay = cum_decay[..., -1].exp().contiguous()
    intra_chunk_attn = intra_chunk_attn.contiguous()
    k_cumdecay = k_cumdecay.contiguous()
    new_values = new_values.contiguous()

    core_attn_out = torch.empty_like(new_values)
    final_state = (
        torch.empty((batch_size, num_v_heads, k_head_dim, v_head_dim), dtype=torch.float32, device=query.device)
        if output_final_state
        else query
    )
    init_arg = initial_state.to(torch.float32).contiguous() if initial_state is not None else query

    BV = 16
    _gdn_chunk_scan_kernel[(batch_size * num_v_heads, triton.cdiv(v_head_dim, BV))](
        query,
        key,
        k_cumdecay,
        new_values,
        intra_chunk_attn,
        chunk_decay,
        init_arg,
        core_attn_out,
        final_state,
        batch_size,
        num_v_heads,
        num_chunks,
        C=chunk_size,
        KD=k_head_dim,
        VD=v_head_dim,
        BV=BV,
        HAS_INIT=(initial_state is not None),
        SAVE_FINAL=output_final_state,
        stride_qb=query.stride(0),
        stride_qh=query.stride(1),
        stride_qn=query.stride(2),
        stride_qt=query.stride(3),
        stride_qd=query.stride(4),
        stride_kb=key.stride(0),
        stride_kh=key.stride(1),
        stride_kn=key.stride(2),
        stride_kt=key.stride(3),
        stride_kd=key.stride(4),
        stride_wb=k_cumdecay.stride(0),
        stride_wh=k_cumdecay.stride(1),
        stride_wn=k_cumdecay.stride(2),
        stride_wt=k_cumdecay.stride(3),
        stride_wd=k_cumdecay.stride(4),
        stride_ub=new_values.stride(0),
        stride_uh=new_values.stride(1),
        stride_un=new_values.stride(2),
        stride_ut=new_values.stride(3),
        stride_ud=new_values.stride(4),
        stride_ib=intra_chunk_attn.stride(0),
        stride_ih=intra_chunk_attn.stride(1),
        stride_in=intra_chunk_attn.stride(2),
        stride_ir=intra_chunk_attn.stride(3),
        stride_ic=intra_chunk_attn.stride(4),
        stride_cdb=chunk_decay.stride(0),
        stride_cdh=chunk_decay.stride(1),
        stride_cdn=chunk_decay.stride(2),
        stride_sb=final_state.stride(0) if output_final_state else (init_arg.stride(0) if initial_state is not None else 1),
        stride_sh=final_state.stride(1) if output_final_state else (init_arg.stride(1) if initial_state is not None else 1),
        stride_sk=final_state.stride(2) if output_final_state else (init_arg.stride(2) if initial_state is not None else 1),
        stride_sv=final_state.stride(3) if output_final_state else (init_arg.stride(3) if initial_state is not None else 1),
        num_warps=4,
    )

    core_attn_out = core_attn_out.reshape(batch_size, num_v_heads, total_len, v_head_dim)[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core_attn_out, (final_state if output_final_state else None)


def triton_snake_beta(
    x: torch.Tensor,
    alpha: torch.Tensor,
    inverse_beta: torch.Tensor,
    *,
    is_1d: bool = False,
) -> torch.Tensor:
    """Single-pass fused ``x + sin(x * alpha)^2 * inverse_beta`` in Triton."""
    is_nchw = x.is_contiguous()
    is_nhwc = (not is_1d) and (x.ndim == 4) and x.is_contiguous(memory_format=torch.channels_last)
    if triton is None or x.device.type not in ("xpu", "cuda") or (not is_nchw and not is_nhwc):
        shape = (1, -1, 1) if is_1d else (1, 1, 1, -1)
        y = x * alpha.view(shape)
        torch.sin(y, out=y)
        y.mul_(y).mul_(inverse_beta.view(shape)).add_(x)
        return y
    out = torch.empty_like(x)
    N = x.numel()
    C = x.shape[1]
    F_DIM = x.shape[2] if is_1d else x.shape[3]
    BLOCK = 256
    dtype_map = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}
    _snake_beta_kernel[(triton.cdiv(N, BLOCK),)](
        x,
        alpha,
        inverse_beta,
        out,
        N,
        C,
        F_DIM,
        IS_1D=is_1d,
        IS_NHWC=is_nhwc and not is_nchw,
        BLOCK=BLOCK,
        DTYPE=dtype_map[x.dtype],
        num_warps=4,
    )
    return out
