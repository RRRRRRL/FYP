# FlashAttention in Triton (FYP)

Triton implementation of FlashAttention (forward and backward, with PyTorch autograd integration),
evaluated against PyTorch baselines on an NVIDIA GeForce RTX 5060 (8 GiB).

## Status

- `flashattentionV3.py` is the current implementation and benchmark. Use it for all results.
- `flashattention.py` (forward only) and `flashattentionV2.py` are earlier versions.
- `ResultV1_V2/` holds V2 output. Its memory figures for 8,192 tokens exceed the GPU's capacity,
  so they are NOT valid. V3 results in `ResultV3/` replace them.

## Environment used

| Item | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 5060, 8,150 MiB, compute capability 12.0 |
| OS | Windows with WSL2 (Ubuntu) |
| Python | 3.14.4 |
| PyTorch | 2.11.0+cu128 (CUDA 12.8) |
| Triton | 3.6.0 |

## Setup (WSL / Linux)

```bash
sudo apt update && sudo apt install -y build-essential python3-venv   # Triton needs a C compiler
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install triton numpy pandas matplotlib
```

Notes:
- `flash_attn` (FlashAttention-2) is not installed. It needs the CUDA toolkit to compile,
  so the `flash2` rows in the CSV read "unavailable". PyTorch's built-in flash backend
  (`sdpa_flash`) is used as the reference instead.
- FlexAttention needs `torch._functorch.config.donated_buffer = False`. The script sets it.

## Reproduce

```bash
# Correctness (FP32/BF16/FP16, N = 127, 512, 2048, causal and non-causal) + full sweep
python -u flashattentionV3.py --out ResultV3/v3_run1

# PyTorch flash baseline only
python -u flashattentionV3.py --skip-correctness --only sdpa_flash --out ResultV3/v3_sdpa
```

Settings: causal attention, 8 heads, head dimension 64, N = 1,024 to 16,384, batch 1 and 8,
BF16 and FP16, 10 warm-up and 100 timed runs.

## Results (`ResultV3/`)

| Folder | Contents |
|---|---|
| `v3_run1/` | Main sweep: Triton, Flex, math; `results.csv`, `summary.md`, `correctness.json`, `environment.json`, plots |
| `v3_sdpa/` | PyTorch flash backend, same settings |
| `v3_sdpa_test/` | Preliminary 30-rep run (superseded by `v3_sdpa/`) |

### Findings (BF16, B=1; see CSVs for all cases)

- **Correctness:** all 18 cases pass against an FP32 PyTorch reference (output and dQ, dK, dV).
  FP32 maximum error is below 1e-5.
- **Memory:** extra training memory grows linearly for Triton and Flex (fitted exponent 1.00)
  and quadratically for math attention (1.98). At N = 4,096: 16 MiB (Triton) vs 2,076 MiB (math).
- **Speed:** forward is within about 10% of PyTorch's flash kernel. Backward is slower, by about
  1.1x at N = 1,024 up to about 1.6x at N = 16,384.
- **Flex:** about 5-10% faster than Triton at long sequences.
- **Out of memory:** the math baseline fails at N = 16,384 (B = 1) and N >= 8,192 (B = 8).
  Triton and Flex run all sizes.

### Limitations

- Only causal attention with 8 heads and head dimension 64 was benchmarked.
- Four math-baseline rows (B=1, N=8,192 and B=8, N=4,096; bf16 and fp16) report memory peaks above
  the GPU's 8,151 MiB and have inflated times, probably from WSL spilling into system memory.
  They are not valid measurements. See [`ResultV3/v3_run1/INVALID_ROWS.md`](ResultV3/v3_run1/INVALID_ROWS.md).
  Do not quote speedups from them.
- Results come from one machine and one run each; the 100-run averages were not repeated.
- The backward pass uses two kernels (dK/dV and dQ) and recomputes scores twice, which probably
  explains the gap to PyTorch's fused flash backward. This is untested.
