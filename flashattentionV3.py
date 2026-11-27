"""FlashAttention FYP - V3: forward+backward Triton kernels and benchmark using the
project-statement settings (BF16/FP16 benchmarks, FP32 correctness, N up to 16384)."""
import argparse, csv, gc, json, math, pathlib, platform
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import torch._functorch.config as functorch_config
functorch_config.donated_buffer = False
from torch.nn.attention import sdpa_kernel, SDPBackend

MIB = 1024 ** 2


# ------------------------------------------------------------------ kernels
@triton.jit
def _fwd_kernel(Q, K, V, O, L, sm_scale, N,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
                CAUSAL: tl.constexpr, PREC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    base = pid_bh.to(tl.int64) * N * D
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :],
                mask=offs_m[:, None] < N, other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    if CAUSAL:
        hi = tl.minimum((pid_m + 1) * BLOCK_M, N)
    else:
        hi = N
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :],
                    mask=offs_n[:, None] < N, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :],
                    mask=offs_n[:, None] < N, other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision=PREC) * sm_scale
        valid = offs_n[None, :] < N
        if CAUSAL:
            valid = valid & (offs_m[:, None] >= offs_n[None, :])
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=PREC)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N)
    tl.store(L + pid_bh * N + offs_m, m_i + tl.log(l_i), mask=offs_m < N)


@triton.jit
def _delta_kernel(O, dO, Delta, N, BLOCK_M: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    base = pid_bh.to(tl.int64) * N * D
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    ptr = base + offs_m[:, None] * D + offs_d[None, :]
    mask = offs_m[:, None] < N
    o = tl.load(O + ptr, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(dO + ptr, mask=mask, other=0.0).to(tl.float32)
    tl.store(Delta + pid_bh * N + offs_m, tl.sum(o * do, axis=1), mask=offs_m < N)


@triton.jit
def _dkdv_kernel(Q, K, V, dO, L, Delta, dK, dV, sm_scale, N,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
                 CAUSAL: tl.constexpr, PREC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    base = pid_bh.to(tl.int64) * N * D
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :],
                mask=offs_n[:, None] < N, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :],
                mask=offs_n[:, None] < N, other=0.0)
    dk = tl.zeros([BLOCK_N, D], tl.float32)
    dv = tl.zeros([BLOCK_N, D], tl.float32)
    lo = 0
    if CAUSAL:
        lo = (pid_n * BLOCK_N) // BLOCK_M * BLOCK_M
    for start_m in range(lo, N, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mmask = offs_m < N
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :],
                    mask=mmask[:, None], other=0.0)
        do = tl.load(dO + base + offs_m[:, None] * D + offs_d[None, :],
                     mask=mmask[:, None], other=0.0)
        l = tl.load(L + pid_bh * N + offs_m, mask=mmask, other=0.0)
        delta = tl.load(Delta + pid_bh * N + offs_m, mask=mmask, other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision=PREC) * sm_scale
        p = tl.exp(s - l[:, None])
        valid = mmask[:, None] & (offs_n[None, :] < N)
        if CAUSAL:
            valid = valid & (offs_m[:, None] >= offs_n[None, :])
        p = tl.where(valid, p, 0.0)
        dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision=PREC)
        dp = tl.dot(do, tl.trans(v), input_precision=PREC)
        ds = p * (dp - delta[:, None]) * sm_scale
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision=PREC)
    tl.store(dK + base + offs_n[:, None] * D + offs_d[None, :],
             dk.to(dK.dtype.element_ty), mask=offs_n[:, None] < N)
    tl.store(dV + base + offs_n[:, None] * D + offs_d[None, :],
             dv.to(dV.dtype.element_ty), mask=offs_n[:, None] < N)


@triton.jit
def _dq_kernel(Q, K, V, dO, L, Delta, dQ, sm_scale, N,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
               CAUSAL: tl.constexpr, PREC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    base = pid_bh.to(tl.int64) * N * D
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mmask = offs_m < N
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
    do = tl.load(dO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
    l = tl.load(L + pid_bh * N + offs_m, mask=mmask, other=0.0)
    delta = tl.load(Delta + pid_bh * N + offs_m, mask=mmask, other=0.0)
    dq = tl.zeros([BLOCK_M, D], tl.float32)
    if CAUSAL:
        hi = tl.minimum((pid_m + 1) * BLOCK_M, N)
    else:
        hi = N
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :],
                    mask=offs_n[:, None] < N, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :],
                    mask=offs_n[:, None] < N, other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision=PREC) * sm_scale
        p = tl.exp(s - l[:, None])
        valid = mmask[:, None] & (offs_n[None, :] < N)
        if CAUSAL:
            valid = valid & (offs_m[:, None] >= offs_n[None, :])
        p = tl.where(valid, p, 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision=PREC)
        ds = p * (dp - delta[:, None]) * sm_scale
        dq += tl.dot(ds.to(k.dtype), k, input_precision=PREC)
    tl.store(dQ + base + offs_m[:, None] * D + offs_d[None, :],
             dq.to(dQ.dtype.element_ty), mask=mmask[:, None])


def _prec(dtype):
    return "ieee" if dtype == torch.float32 else "tf32"


def _block(dtype, override):
    return override or (32 if dtype == torch.float32 else 64)


class FlashAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal=True, block=None):
        B, H, N, D = q.shape
        assert D in (16, 32, 64, 128), "head_dim must be 16/32/64/128"
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        blk = _block(q.dtype, block)
        o = torch.empty_like(q)
        L = torch.empty((B * H, N), device=q.device, dtype=torch.float32)
        grid = (triton.cdiv(N, blk), B * H)
        _fwd_kernel[grid](q, k, v, o, L, 1.0 / math.sqrt(D), N,
                          BLOCK_M=blk, BLOCK_N=blk, D=D, CAUSAL=causal, PREC=_prec(q.dtype))
        ctx.save_for_backward(q, k, v, o, L)
        ctx.causal, ctx.blk = causal, blk
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, L = ctx.saved_tensors
        B, H, N, D = q.shape
        blk, causal = ctx.blk, ctx.causal
        do = do.contiguous()
        delta = torch.empty_like(L)
        grid = (triton.cdiv(N, blk), B * H)
        _delta_kernel[grid](o, do, delta, N, BLOCK_M=blk, D=D)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        sm = 1.0 / math.sqrt(D)
        kw = dict(BLOCK_M=blk, BLOCK_N=blk, D=D, CAUSAL=causal, PREC=_prec(q.dtype))
        _dkdv_kernel[grid](q, k, v, do, L, delta, dk, dv, sm, N, **kw)
        _dq_kernel[grid](q, k, v, do, L, delta, dq, sm, N, **kw)
        return dq, dk, dv, None, None


def triton_attn(q, k, v, causal):
    return FlashAttnFn.apply(q, k, v, causal)


# ---------------------------------------------------------------- baselines
def math_attn(q, k, v, causal):
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def get_baselines():
    impls = {"triton": triton_attn, "math": math_attn}
    try:
        from flash_attn import flash_attn_func

        def fa2(q, k, v, causal):
            return flash_attn_func(q.transpose(1, 2), k.transpose(1, 2),
                                   v.transpose(1, 2), causal=causal).transpose(1, 2)
        impls["flash2"] = fa2
    except Exception as e:
        impls["flash2"] = f"unavailable: {type(e).__name__}: {e}"
    try:
        from torch.nn.attention.flex_attention import flex_attention, create_block_mask
        import torch._dynamo
        try:
            torch._dynamo.config.cache_size_limit = 64
        except Exception:
            pass
        compiled = torch.compile(flex_attention, dynamic=False)
        cache = {}

        def flex(q, k, v, causal):
            N = q.shape[2]
            bm = None
            if causal:
                if N not in cache:
                    cache[N] = create_block_mask(lambda b, h, i, j: i >= j, None, None,
                                                 N, N, device=q.device)
                bm = cache[N]
            return compiled(q, k, v, block_mask=bm)
        impls["flex"] = flex
    except Exception as e:
        impls["flex"] = f"unavailable: {type(e).__name__}: {e}"
    return impls


# ------------------------------------------------------------- correctness
def correctness(args, out_dir):
    torch.backends.cuda.matmul.allow_tf32 = False
    results, ok = {}, True
    for dtype, tol in ((torch.float32, 1e-3), (torch.bfloat16, 3e-2), (torch.float16, 1e-2)):
        for N in (127, 512, 2048):
            for causal in (False, True):
                g = torch.Generator(device="cuda").manual_seed(0)
                mk = lambda: torch.randn(2, 4, N, args.head_dim, device="cuda", generator=g)
                q0, k0, v0 = mk(), mk(), mk()
                w = torch.randn_like(q0)
                a = [t.detach().clone().to(dtype).requires_grad_() for t in (q0, k0, v0)]
                b = [t.detach().clone().float().requires_grad_() for t in (q0, k0, v0)]
                oa = triton_attn(*a, causal)
                ob = math_attn(*b, causal)
                (oa.float() * w).sum().backward()
                (ob * w).sum().backward()
                errs = {"out": (oa.float() - ob).abs().max().item()}
                for n_, x, y in zip(("dQ", "dK", "dV"), a, b):
                    errs[n_] = (x.grad.float() - y.grad).abs().max().item()
                passed = max(errs.values()) <= tol * (1 if dtype == torch.float32 else 10)
                if dtype == torch.float32:
                    ok &= passed
                results[f"{str(dtype).split('.')[-1]}_N{N}_causal{causal}"] = {**errs, "tol": tol, "passed": passed}
                print(f"[correctness] {dtype} N={N} causal={causal} "
                      f"max_err={max(errs.values()):.2e} {'PASS' if passed else 'FAIL'}")
    (out_dir / "correctness.json").write_text(json.dumps(results, indent=2))
    return ok


# --------------------------------------------------------------- benchmark
DT = {"bf16": torch.bfloat16, "fp16": torch.float16}


def time_fn(f, warmup, reps):
    for _ in range(warmup):
        f()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        f()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def inputs(B, H, N, D, dtype, grad):
    g = torch.Generator(device="cuda").manual_seed(0)
    return [torch.randn(B, H, N, D, device="cuda", dtype=dtype, generator=g).requires_grad_(grad)
            for _ in range(3)]


def bench_one(fn, B, H, N, D, dtype, causal, args):
    row = {}
    q, k, v = inputs(B, H, N, D, dtype, False)
    with torch.no_grad():
        for _ in range(3):
            fn(q, k, v, causal)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn(q, k, v, causal)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        row["fwd_peak_mib"], row["fwd_extra_mib"] = peak / MIB, (peak - base) / MIB
        row["fwd_ms"] = time_fn(lambda: fn(q, k, v, causal), args.warmup, args.reps)
    del q, k, v
    gc.collect(); torch.cuda.empty_cache()

    q, k, v = inputs(B, H, N, D, dtype, True)
    do = torch.randn_like(q)
    out = fn(q, k, v, causal)
    torch.autograd.grad(out, (q, k, v), do, retain_graph=True)
    del out
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn(q, k, v, causal)
    torch.autograd.grad(out, (q, k, v), do)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    row["train_peak_mib"], row["train_extra_mib"] = peak / MIB, (peak - base) / MIB
    del out
    out = fn(q, k, v, causal)
    row["bwd_ms"] = time_fn(lambda: torch.autograd.grad(out, (q, k, v), do, retain_graph=True),
                            args.warmup, args.reps)
    fwd_flops = 4 * B * H * N * N * D * (0.5 if causal else 1.0)
    row["fwd_tflops"] = fwd_flops / (row["fwd_ms"] * 1e-3) / 1e12
    row["bwd_tflops"] = 2.5 * fwd_flops / (row["bwd_ms"] * 1e-3) / 1e12
    return row


def run_sweep(args, out_dir):
    impls = get_baselines()
    rows = []
    for dname in args.dtypes:
        for B in args.batches:
            for N in args.seqs:
                for name, fn in impls.items():
                    base = dict(impl=name, dtype=dname, batch=B, heads=args.heads,
                                head_dim=args.head_dim, seq=N, causal=args.causal)
                    if isinstance(fn, str):
                        rows.append({**base, "status": fn}); continue
                    try:
                        r = bench_one(fn, B, args.heads, N, args.head_dim, DT[dname], args.causal, args)
                        rows.append({**base, **r, "status": "ok"})
                        print(f"{name:7s} {dname} B={B} N={N:5d} fwd={r['fwd_ms']:.3f}ms "
                              f"bwd={r['bwd_ms']:.3f}ms fwdMiB={r['fwd_extra_mib']:.0f}")
                    except torch.cuda.OutOfMemoryError:
                        rows.append({**base, "status": "OOM"})
                        print(f"{name:7s} {dname} B={B} N={N:5d} OOM")
                    except Exception as e:
                        rows.append({**base, "status": f"error: {type(e).__name__}: {str(e)[:120]}"})
                        print(f"{name:7s} {dname} B={B} N={N:5d} ERROR {type(e).__name__}")
                    gc.collect(); torch.cuda.empty_cache()
    cols = ["impl", "dtype", "batch", "heads", "head_dim", "seq", "causal", "status", "fwd_ms", "bwd_ms",
            "fwd_tflops", "bwd_tflops", "fwd_peak_mib", "fwd_extra_mib", "train_peak_mib", "train_extra_mib"]
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)
    return rows


def summarize(rows, out_dir):
    lines = ["# Summary", ""]
    for dname in sorted({r["dtype"] for r in rows}):
        for B in sorted({r["batch"] for r in rows}):
            sel = [r for r in rows if r["dtype"] == dname and r["batch"] == B and r["status"] == "ok"]
            for impl in sorted({r["impl"] for r in sel}):
                pts = [(r["seq"], r["train_extra_mib"]) for r in sel if r["impl"] == impl]
                if len(pts) >= 3:
                    x, y = np.log([p[0] for p in pts]), np.log([max(p[1], 1e-6) for p in pts])
                    lines.append(f"- {dname} B={B} {impl}: training-memory exponent p = {np.polyfit(x, y, 1)[0]:.2f}")
            tri = {r["seq"]: r for r in sel if r["impl"] == "triton"}
            mat = {r["seq"]: r for r in sel if r["impl"] == "math"}
            for N in sorted(set(tri) & set(mat)):
                lines.append(f"- {dname} B={B} N={N}: fwd speedup vs math "
                             f"{mat[N]['fwd_ms'] / tri[N]['fwd_ms']:.2f}x, bwd {mat[N]['bwd_ms'] / tri[N]['bwd_ms']:.2f}x")
    (out_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def plots(rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for dname in sorted({r["dtype"] for r in rows}):
        for B in sorted({r["batch"] for r in rows}):
            sel = [r for r in rows if r["dtype"] == dname and r["batch"] == B and r["status"] == "ok"]
            if not sel:
                continue
            fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
            for impl in sorted({r["impl"] for r in sel}):
                pts = sorted((r for r in sel if r["impl"] == impl), key=lambda r: r["seq"])
                x = [r["seq"] for r in pts]
                ax[0].plot(x, [r["fwd_ms"] for r in pts], "o-", label=f"{impl} fwd")
                ax[0].plot(x, [r["bwd_ms"] for r in pts], "s--", label=f"{impl} bwd")
                ax[1].plot(x, [r["train_extra_mib"] for r in pts], "o-", label=impl)
                ax[2].plot(x, [r["fwd_tflops"] for r in pts], "o-", label=f"{impl} fwd")
                ax[2].plot(x, [r["bwd_tflops"] for r in pts], "s--", label=f"{impl} bwd")
            for a, t, y in zip(ax, ("Latency", "Training memory (extra over inputs)", "Effective TFLOP/s"),
                               ("ms", "MiB", "TFLOP/s")):
                a.set_xscale("log", base=2); a.set_title(f"{t} - {dname}, B={B}")
                a.set_xlabel("Sequence length"); a.set_ylabel(y); a.grid(alpha=.3); a.legend(fontsize=7)
            ax[0].set_yscale("log"); ax[1].set_yscale("log")
            fig.tight_layout()
            fig.savefig(out_dir / f"plots_{dname}_B{B}.png", dpi=200)
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--dtypes", nargs="+", default=["bf16", "fp16"], choices=list(DT))
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--no-causal", dest="causal", action="store_false")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-correctness", action="store_true")
    ap.add_argument("--out", default="results/v3")
    args = ap.parse_args()
    if args.quick:
        args.seqs, args.batches, args.reps, args.warmup, args.dtypes = [1024, 2048], [1], 10, 3, ["bf16"]
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    p = torch.cuda.get_device_properties(0)
    (out / "environment.json").write_text(json.dumps({
        "gpu": p.name, "capability": f"{p.major}.{p.minor}", "total_vram_mib": round(p.total_memory / MIB),
        "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
        "python": platform.python_version(), "args": vars(args)}, indent=2))
    print(f"GPU: {p.name}, {p.total_memory / MIB:.0f} MiB")
    if not args.skip_correctness and not correctness(args, out):
        raise SystemExit("FP32 correctness failed - benchmark aborted.")
    rows = run_sweep(args, out)
    summarize(rows, out)
    plots(rows, out)


if __name__ == "__main__":
    main()