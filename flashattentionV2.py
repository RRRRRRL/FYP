"""
====================================================================
FLASH ATTENTION IMPLEMENTATION - FINAL YEAR PROJECT
====================================================================
Forward + Backward pass implementation comparing Standard Attention
vs Flash Attention on NVIDIA RTX 5060.

Includes:
    1. Standard Attention (forward, autograd-differentiable)
    2. Flash Attention forward kernel (Triton) - tiling + online softmax
    3. Flash Attention backward kernel (Triton) - tiling + recomputation
    4. Custom autograd.Function wiring fwd/bwd together
    5. Correctness verification (forward outputs + backward gradients)
    6. Benchmarking (forward-only latency/memory + forward+backward)
    7. Visualization (plots for report)

Reference:
    Dao et al., "FlashAttention: Fast and Memory-Efficient Exact
    Attention with IO-Awareness", 2022. https://arxiv.org/abs/2205.14135
    (Algorithm 1: forward, Algorithm 2: backward)

Author: <Your Name>
Course: <Your Course / FYP Title>
====================================================================
"""

import math
import argparse

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tabulate import tabulate


# ====================================================================
# SECTION 1: STANDARD ATTENTION (fully differentiable via PyTorch autograd)
# ====================================================================

def standard_attention(Q, K, V, mask=None):
    """
    Standard scaled dot-product attention: Softmax(QK^T / sqrt(d)) V

    Materializes the full (N x N) attention matrix -> O(N^2) memory.
    Backward pass is handled automatically by PyTorch autograd since
    this is built entirely from differentiable torch ops.
    """
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    attn_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, V)
    return output


def standard_attention_with_memory_tracking(Q, K, V, mask=None):
    torch.cuda.reset_peak_memory_stats()
    output = standard_attention(Q, K, V, mask)
    torch.cuda.synchronize()
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return output, peak_mem


# ====================================================================
# SECTION 2: FLASH ATTENTION - FORWARD KERNEL (Triton)
# ====================================================================

@triton.jit
def _flash_attn_fwd_kernel(
    Q, K, V, O,
    L,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    Z, H, N_CTX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    scale,
):
    """
    Flash Attention forward kernel using tiling + online softmax.
    Streams over K/V blocks without ever materializing the full
    N x N score matrix. Stores L = logsumexp per row for use in
    the backward pass (avoids recomputing normalization there).
    """
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    Q += off_z * stride_qb + off_h * stride_qh
    K += off_z * stride_kb + off_h * stride_kh
    V += off_z * stride_vb + off_h * stride_vh
    O += off_z * stride_ob + off_h * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    q_ptrs = Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full([BLOCK_M], value=-float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        cur_offs_n = start_n + offs_n

        k_ptrs = K + cur_offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=cur_offs_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, tl.trans(k)) * scale
        mask = cur_offs_n[None, :] < N_CTX
        qk = tl.where(mask, qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)

        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = V + cur_offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=cur_offs_n[:, None] < N_CTX, other=0.0)

        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    acc = acc / l_i[:, None]

    o_ptrs = O + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N_CTX)

    # L = logsumexp(S_i) -- required for the backward pass recomputation
    l_ptrs = L + off_hz * N_CTX + offs_m
    tl.store(l_ptrs, m_i + tl.log(l_i), mask=offs_m < N_CTX)


def flash_attention_forward(Q, K, V, block_m=64, block_n=64):
    """
    Flash Attention forward pass. Returns both the output AND the
    logsumexp tensor L (needed if you plan to call backward()).
    """
    B, H, N, D = Q.shape
    assert D in (16, 32, 64, 128), "head_dim should be a power of 2 (16/32/64/128)"

    O = torch.empty_like(Q)
    L = torch.empty((B * H, N), device=Q.device, dtype=torch.float32)

    scale = 1.0 / math.sqrt(D)
    grid = (triton.cdiv(N, block_m), B * H)

    _flash_attn_fwd_kernel[grid](
        Q, K, V, O, L,
        Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
        K.stride(0), K.stride(1), K.stride(2), K.stride(3),
        V.stride(0), V.stride(1), V.stride(2), V.stride(3),
        O.stride(0), O.stride(1), O.stride(2), O.stride(3),
        B, H, N,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_DMODEL=D,
        scale=scale,
    )
    return O, L


def flash_attention(Q, K, V, block_m=64, block_n=64):
    """Convenience wrapper: forward-only, no grad tracking, returns just O."""
    O, _ = flash_attention_forward(Q, K, V, block_m, block_n)
    return O


def flash_attention_with_memory_tracking(Q, K, V, block_m=64, block_n=64):
    torch.cuda.reset_peak_memory_stats()
    output = flash_attention(Q, K, V, block_m, block_n)
    torch.cuda.synchronize()
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return output, peak_mem


# ====================================================================
# SECTION 3: FLASH ATTENTION - BACKWARD KERNEL (Triton)
# ====================================================================
#
# Algorithm (Dao et al., 2022 - Algorithm 2):
#
#   Preprocessing:
#       D_i = rowsum(dO_i ⊙ O_i)      -- precomputed once per row
#
#   For each K_j, V_j block (this kernel's grid axis 0):
#       for each Q_i, dO_i block (inner loop over full sequence):
#           S_ij   = scale * Q_i @ K_j^T
#           P_ij   = exp(S_ij - L_i)                (L_i cached from fwd)
#           dV_j  += P_ij^T @ dO_i
#           dP_ij  = dO_i @ V_j^T
#           dS_ij  = P_ij ⊙ (dP_ij - D_i) * scale
#           dK_j  += dS_ij^T @ Q_i
#           dQ_i  += dS_ij @ K_j            (atomic add: accumulated
#                                             across all j-blocks)
#
# NOTE: This is a teaching/reference implementation of the FlashAttention
# algorithm intended to demonstrate correctness and the IO-aware tiling
# strategy. It is not as heavily optimized as the official CUDA
# FlashAttention-2 kernels (no warp specialization, atomics used for dQ
# accumulation instead of sequence-parallel reduction), but it is
# numerically exact and demonstrates the same asymptotic memory savings.
# ====================================================================

@triton.jit
def _flash_attn_bwd_kernel(
    Q, K, V, sm_scale,
    DO,
    DQ, DK, DV,
    L, Delta,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    Z, H, N_CTX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
):
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H
    start_n = tl.program_id(0) * BLOCK_N

    Q += off_z * stride_qb + off_h * stride_qh
    K += off_z * stride_kb + off_h * stride_kh
    V += off_z * stride_vb + off_h * stride_vh
    DO += off_z * stride_qb + off_h * stride_qh   # DO shares Q's layout
    DQ += off_z * stride_qb + off_h * stride_qh   # DQ shares Q's layout
    DK += off_z * stride_kb + off_h * stride_kh
    DV += off_z * stride_vb + off_h * stride_vh

    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    k_ptrs = K + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
    v_ptrs = V + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
    k = tl.load(k_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)
    v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

    dk = tl.zeros([BLOCK_N, BLOCK_DMODEL], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_DMODEL], dtype=tl.float32)

    col_valid = offs_n[None, :] < N_CTX  # mask for K/V positions beyond N_CTX

    for start_m in range(0, N_CTX, BLOCK_M):
        start_m = tl.multiple_of(start_m, BLOCK_M)
        offs_m = start_m + tl.arange(0, BLOCK_M)

        q_ptrs = Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

        # Recompute attention probabilities (no N x N matrix ever stored)
        qk = tl.dot(q, tl.trans(k)) * sm_scale

        l_i = tl.load(L + off_hz * N_CTX + offs_m, mask=offs_m < N_CTX, other=0.0)
        p = tl.exp(qk - l_i[:, None])
        p = tl.where(col_valid, p, 0.0)  # zero-out padded K/V columns

        do_ptrs = DO + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        do = tl.load(do_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

        # dV_j += P_ij^T @ dO_i
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)

        delta_i = tl.load(Delta + off_hz * N_CTX + offs_m, mask=offs_m < N_CTX, other=0.0)

        # dP_ij = dO_i @ V_j^T
        dp = tl.dot(do, tl.trans(v))

        # dS_ij = P_ij * (dP_ij - D_i) * scale
        ds = p * (dp - delta_i[:, None]) * sm_scale

        # dK_j += dS_ij^T @ Q_i
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)

        # dQ_i += dS_ij @ K_j  (accumulated atomically across n-blocks)
        dq = tl.dot(ds.to(k.dtype), k)
        dq_ptrs = DQ + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        tl.atomic_add(dq_ptrs, dq, mask=offs_m[:, None] < N_CTX)

    dk_ptrs = DK + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
    dv_ptrs = DV + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
    tl.store(dk_ptrs, dk.to(DK.dtype.element_ty), mask=offs_n[:, None] < N_CTX)
    tl.store(dv_ptrs, dv.to(DV.dtype.element_ty), mask=offs_n[:, None] < N_CTX)


def flash_attention_backward(dO, Q, K, V, O, L, block_m=64, block_n=64):
    """
    Flash Attention backward pass wrapper.

    Args:
        dO: gradient of loss w.r.t. output, same shape as O
        Q, K, V, O: saved tensors from the forward pass
        L: logsumexp tensor saved from the forward pass

    Returns:
        dQ, dK, dV: gradients, same shape/dtype as Q, K, V
    """
    B, H, N, D = Q.shape
    scale = 1.0 / math.sqrt(D)

    # Preprocessing step: D_i = rowsum(dO_i * O_i)  -- plain PyTorch is fine,
    # this is O(N*D) work (cheap) vs. the O(N^2) main kernel below.
    delta = (O.float() * dO.float()).sum(-1).reshape(B * H, N).contiguous()

    dQ = torch.zeros_like(Q, dtype=torch.float32)  # float32 accumulator (atomics)
    dK = torch.empty_like(K)
    dV = torch.empty_like(V)

    grid = (triton.cdiv(N, block_n), B * H)

    _flash_attn_bwd_kernel[grid](
        Q, K, V, scale,
        dO,
        dQ, dK, dV,
        L, delta,
        Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
        K.stride(0), K.stride(1), K.stride(2), K.stride(3),
        V.stride(0), V.stride(1), V.stride(2), V.stride(3),
        B, H, N,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_DMODEL=D,
    )

    return dQ.to(Q.dtype), dK, dV


# ====================================================================
# SECTION 4: AUTOGRAD WIRING (so Flash Attention can be used like any
# normal differentiable PyTorch layer inside a training loop)
# ====================================================================

class FlashAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, block_m=64, block_n=64):
        O, L = flash_attention_forward(Q, K, V, block_m, block_n)
        ctx.save_for_backward(Q, K, V, O, L)
        ctx.block_m = block_m
        ctx.block_n = block_n
        return O

    @staticmethod
    def backward(ctx, dO):
        Q, K, V, O, L = ctx.saved_tensors
        dQ, dK, dV = flash_attention_backward(
            dO.contiguous(), Q, K, V, O, L, ctx.block_m, ctx.block_n
        )
        return dQ, dK, dV, None, None


flash_attention_func = FlashAttentionFunction.apply  # use like: out = flash_attention_func(Q, K, V)


# ====================================================================
# SECTION 5: CORRECTNESS CHECKS
# ====================================================================

def check_forward_correctness(seq_len=1024, batch=2, heads=8, head_dim=64, device="cuda"):
    """Verify Flash Attention forward output matches standard attention."""
    torch.manual_seed(0)
    Q = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=torch.float16)
    K = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=torch.float16)
    V = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=torch.float16)

    with torch.no_grad():
        out_std = standard_attention(Q.float(), K.float(), V.float()).half()
        out_flash = flash_attention(Q, K, V)

    max_diff = (out_std - out_flash).abs().max().item()
    mean_diff = (out_std - out_flash).abs().mean().item()
    passed = max_diff < 1e-2

    print(f"[Forward Correctness] seq_len={seq_len}")
    print(f"  Max abs diff : {max_diff:.6f}")
    print(f"  Mean abs diff: {mean_diff:.6f}")
    print(f"  Result: {'PASSED' if passed else 'FAILED'} (tolerance=1e-2, fp16)\n")
    return passed


def check_backward_correctness(seq_len=512, batch=2, heads=4, head_dim=64, device="cuda"):
    """
    Verify Flash Attention gradients (dQ, dK, dV) match those produced by
    autograd on the standard attention implementation.
    """
    torch.manual_seed(0)
    Q0 = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=torch.float16)
    K0 = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=torch.float16)
    V0 = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=torch.float16)

    # --- Standard attention path ---
    Q1 = Q0.clone().requires_grad_(True)
    K1 = K0.clone().requires_grad_(True)
    V1 = V0.clone().requires_grad_(True)

    out_std = standard_attention(Q1.float(), K1.float(), V1.float()).half()
    loss_std = out_std.float().pow(2).mean()
    loss_std.backward()

    # --- Flash attention path ---
    Q2 = Q0.clone().requires_grad_(True)
    K2 = K0.clone().requires_grad_(True)
    V2 = V0.clone().requires_grad_(True)

    out_flash = flash_attention_func(Q2, K2, V2)
    loss_flash = out_flash.float().pow(2).mean()
    loss_flash.backward()

    def rel_err(a, b):
        return ((a - b).abs().max() / (b.abs().max() + 1e-6)).item()

    dQ_err = rel_err(Q2.grad, Q1.grad)
    dK_err = rel_err(K2.grad, K1.grad)
    dV_err = rel_err(V2.grad, V1.grad)

    tolerance = 5e-2  # looser tolerance: fp16 + more accumulated float ops in bwd
    passed = max(dQ_err, dK_err, dV_err) < tolerance

    print(f"[Backward Correctness] seq_len={seq_len}")
    print(f"  dQ relative max error: {dQ_err:.6f}")
    print(f"  dK relative max error: {dK_err:.6f}")
    print(f"  dV relative max error: {dV_err:.6f}")
    print(f"  Result: {'PASSED' if passed else 'FAILED'} (tolerance={tolerance})\n")
    return passed


# ====================================================================
# SECTION 6: BENCHMARKING
# ====================================================================

def _make_qkv(seq_len, batch, heads, head_dim, device, dtype, requires_grad=False):
    torch.manual_seed(42)
    Q = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
    K = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
    V = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
    if requires_grad:
        Q.requires_grad_(True)
        K.requires_grad_(True)
        V.requires_grad_(True)
    return Q, K, V


def benchmark_forward(fn, Q, K, V, warmup=10, iters=50):
    """Time a forward-only pass using CUDA events."""
    with torch.no_grad():
        for _ in range(warmup):
            fn(Q, K, V)
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn(Q, K, V)
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def benchmark_fwd_bwd(fn, Q, K, V, warmup=10, iters=30):
    """
    Time a full forward + backward cycle (mimics one training step's
    attention cost). fn must return a differentiable output tensor.
    """
    def step():
        Q.grad = None
        K.grad = None
        V.grad = None
        out = fn(Q, K, V)
        loss = out.float().pow(2).mean()
        loss.backward()

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        step()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def memory_fwd_bwd(fn, Q, K, V):
    """Peak memory usage across one forward+backward cycle."""
    torch.cuda.reset_peak_memory_stats()
    Q.grad = None
    K.grad = None
    V.grad = None
    out = fn(Q, K, V)
    loss = out.float().pow(2).mean()
    loss.backward()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def run_benchmark(
    seq_lengths=(256, 512, 1024, 2048, 4096, 8192),
    batch=4,
    heads=8,
    head_dim=64,
    device="cuda",
    dtype=torch.float16,
    include_backward=True,
):
    """
    Benchmarks Standard vs Flash Attention across sequence lengths.
    Measures both forward-only and (optionally) forward+backward
    latency/memory. Returns a pandas DataFrame.
    """
    assert torch.cuda.is_available(), "CUDA GPU required (RTX 5060)"
    print(f"Running on: {torch.cuda.get_device_name(0)}\n")

    results = []

    for seq_len in seq_lengths:
        print(f"Benchmarking seq_len={seq_len} ...")
        row = {"Seq Length": seq_len}

        # ---------------- FORWARD-ONLY ----------------
        Q, K, V = _make_qkv(seq_len, batch, heads, head_dim, device, dtype)

        std_oom = False
        try:
            std_time = benchmark_forward(standard_attention, Q, K, V)
            _, std_mem = standard_attention_with_memory_tracking(Q, K, V)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            std_time, std_mem = float('nan'), float('nan')
            std_oom = True
            print(f"  -> Standard attention FORWARD OOM at seq_len={seq_len}")

        flash_time = benchmark_forward(flash_attention, Q, K, V)
        _, flash_mem = flash_attention_with_memory_tracking(Q, K, V)

        row["Fwd Standard (ms)"] = round(std_time, 3) if not std_oom else "OOM"
        row["Fwd Flash (ms)"] = round(flash_time, 3)
        row["Fwd Speedup (x)"] = round(std_time / flash_time, 2) if not std_oom else "N/A"
        row["Fwd Std Mem (MB)"] = round(std_mem, 2) if not std_oom else "OOM"
        row["Fwd Flash Mem (MB)"] = round(flash_mem, 2)
        row["Fwd Mem Reduction (%)"] = round((1 - flash_mem / std_mem) * 100, 2) if not std_oom else "N/A"

        del Q, K, V
        torch.cuda.empty_cache()

        # ---------------- FORWARD + BACKWARD ----------------
        if include_backward:
            Qs, Ks, Vs = _make_qkv(seq_len, batch, heads, head_dim, device, dtype, requires_grad=True)
            std_bwd_oom = False
            try:
                std_fb_time = benchmark_fwd_bwd(standard_attention, Qs, Ks, Vs)
                std_fb_mem = memory_fwd_bwd(standard_attention, Qs, Ks, Vs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                std_fb_time, std_fb_mem = float('nan'), float('nan')
                std_bwd_oom = True
                print(f"  -> Standard attention FWD+BWD OOM at seq_len={seq_len}")
            del Qs, Ks, Vs
            torch.cuda.empty_cache()

            Qf, Kf, Vf = _make_qkv(seq_len, batch, heads, head_dim, device, dtype, requires_grad=True)
            flash_fb_time = benchmark_fwd_bwd(flash_attention_func, Qf, Kf, Vf)
            flash_fb_mem = memory_fwd_bwd(flash_attention_func, Qf, Kf, Vf)
            del Qf, Kf, Vf
            torch.cuda.empty_cache()

            row["FwdBwd Standard (ms)"] = round(std_fb_time, 3) if not std_bwd_oom else "OOM"
            row["FwdBwd Flash (ms)"] = round(flash_fb_time, 3)
            row["FwdBwd Speedup (x)"] = round(std_fb_time / flash_fb_time, 2) if not std_bwd_oom else "N/A"
            row["FwdBwd Std Mem (MB)"] = round(std_fb_mem, 2) if not std_bwd_oom else "OOM"
            row["FwdBwd Flash Mem (MB)"] = round(flash_fb_mem, 2)

        results.append(row)

    return pd.DataFrame(results)


# ====================================================================
# SECTION 7: VISUALIZATION
# ====================================================================

def _numeric(series):
    return pd.to_numeric(series, errors="coerce")


def plot_latency(df, save_path="plot_latency.png"):
    fig, ax = plt.subplots(figsize=(8, 5))
    seq_lens = df["Seq Length"]
    ax.plot(seq_lens, _numeric(df["Fwd Standard (ms)"]), marker='o',
            label="Standard (fwd)", linewidth=2, color="#d62728")
    ax.plot(seq_lens, _numeric(df["Fwd Flash (ms)"]), marker='s',
            label="Flash (fwd)", linewidth=2, color="#2ca02c")

    if "FwdBwd Standard (ms)" in df.columns:
        ax.plot(seq_lens, _numeric(df["FwdBwd Standard (ms)"]), marker='o', linestyle='--',
                label="Standard (fwd+bwd)", linewidth=2, color="#ff9896")
        ax.plot(seq_lens, _numeric(df["FwdBwd Flash (ms)"]), marker='s', linestyle='--',
                label="Flash (fwd+bwd)", linewidth=2, color="#98df8a")

    ax.set_xlabel("Sequence Length")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Attention Latency: Standard vs Flash\n(RTX 5060)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved: {save_path}")


def plot_speedup(df, save_path="plot_speedup.png"):
    fig, ax = plt.subplots(figsize=(9, 5))
    seq_lens = df["Seq Length"].astype(str)
    x = np.arange(len(seq_lens))
    width = 0.35

    fwd_speedup = _numeric(df["Fwd Speedup (x)"])
    bars1 = ax.bar(x - width / 2, fwd_speedup, width, label="Forward-only", color="#1f77b4")

    if "FwdBwd Speedup (x)" in df.columns:
        fb_speedup = _numeric(df["FwdBwd Speedup (x)"])
        bars2 = ax.bar(x + width / 2, fb_speedup, width, label="Forward+Backward", color="#ff7f0e")
        for bar, val in zip(bars2, fb_speedup):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                         f"{val:.2f}x", ha='center', fontsize=8, fontweight='bold')

    for bar, val in zip(bars1, fwd_speedup):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                     f"{val:.2f}x", ha='center', fontsize=8, fontweight='bold')

    ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel("Sequence Length")
    ax.set_ylabel("Speedup Factor (x)")
    ax.set_title("Flash Attention Speedup over Standard Attention\n(RTX 5060)")
    ax.set_xticks(x)
    ax.set_xticklabels(seq_lens)
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved: {save_path}")


def plot_memory(df, save_path="plot_memory.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    seq_lens = df["Seq Length"]
    x = np.arange(len(seq_lens))
    width = 0.35

    axes[0].bar(x - width / 2, _numeric(df["Fwd Std Mem (MB)"]), width,
                label="Standard", color="#d62728")
    axes[0].bar(x + width / 2, _numeric(df["Fwd Flash Mem (MB)"]), width,
                label="Flash", color="#2ca02c")
    axes[0].set_title("Peak Memory - Forward Only")
    axes[0].set_xlabel("Sequence Length")
    axes[0].set_ylabel("Peak Memory (MB)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seq_lens)
    axes[0].legend()
    axes[0].grid(True, axis='y', alpha=0.3)

    if "FwdBwd Std Mem (MB)" in df.columns:
        axes[1].bar(x - width / 2, _numeric(df["FwdBwd Std Mem (MB)"]), width,
                    label="Standard", color="#d62728")
        axes[1].bar(x + width / 2, _numeric(df["FwdBwd Flash Mem (MB)"]), width,
                    label="Flash", color="#2ca02c")
        axes[1].set_title("Peak Memory - Forward + Backward")
        axes[1].set_xlabel("Sequence Length")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(seq_lens)
        axes[1].legend()
        axes[1].grid(True, axis='y', alpha=0.3)

    fig.suptitle("Peak GPU Memory Usage: Standard vs Flash Attention (RTX 5060)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved: {save_path}")


def plot_complexity_comparison(save_path="plot_complexity.png"):
    N = np.array([256, 512, 1024, 2048, 4096, 8192, 16384])
    quadratic = (N ** 2) / (N[0] ** 2)
    linear = N / N[0]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(N, quadratic, marker='o', label="Standard Attention O(N^2)", color="#d62728")
    ax.plot(N, linear, marker='s', label="Flash Attention O(N)", color="#2ca02c")
    ax.set_xlabel("Sequence Length (N)")
    ax.set_ylabel("Relative Memory Complexity")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("Theoretical Memory Complexity Comparison")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved: {save_path}")


def generate_all_plots(csv_path="benchmark_results.csv"):
    df = pd.read_csv(csv_path)
    plot_latency(df)
    plot_speedup(df)
    plot_memory(df)
    plot_complexity_comparison()


# ====================================================================
# SECTION 8: MAIN ENTRY POINT
# ====================================================================

def main():
    parser = argparse.ArgumentParser(description="Flash Attention FYP Benchmark (fwd + bwd)")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head_dim", type=int, default=64)
    parser.add_argument("--seq_lengths", type=int, nargs="+",
                         default=[256, 512, 1024, 2048, 4096, 8192])
    parser.add_argument("--csv_out", type=str, default="benchmark_results.csv")
    parser.add_argument("--skip_plots", action="store_true")
    parser.add_argument("--skip_backward", action="store_true",
                         help="Skip forward+backward benchmarking (forward-only mode)")
    args = parser.parse_args()

    print("=" * 70)
    print("FLASH ATTENTION vs STANDARD ATTENTION - FORWARD & BACKWARD BENCHMARK")
    print("Hardware target: NVIDIA RTX 5060")
    print("=" * 70 + "\n")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. This script requires an NVIDIA GPU.")

    # Step 1: Correctness checks
    check_forward_correctness(seq_len=1024, head_dim=args.head_dim)
    check_forward_correctness(seq_len=2048, head_dim=args.head_dim)
    check_backward_correctness(seq_len=512, head_dim=args.head_dim)
    check_backward_correctness(seq_len=1024, head_dim=args.head_dim)

    # Step 2: Performance benchmark
    df = run_benchmark(
        seq_lengths=args.seq_lengths,
        batch=args.batch,
        heads=args.heads,
        head_dim=args.head_dim,
        include_backward=not args.skip_backward,
    )

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(tabulate(df, headers="keys", tablefmt="grid", showindex=False))

    df.to_csv(args.csv_out, index=False)
    print(f"\nResults saved to {args.csv_out}")

    # Step 3: Generate plots
    if not args.skip_plots:
        print("\nGenerating plots...")
        generate_all_plots(args.csv_out)
        print("All plots generated for FYP report.")


if __name__ == "__main__":
    main()