# Invalid rows in results.csv

The GPU (RTX 5060) has about 8,151 MiB of memory. The rows below report peak memory above that,
so the memory values are not real peaks and the timings are unreliable (likely WSL2 spilling GPU
memory into system RAM over PCIe). Do not use them for speedup or memory claims.

| impl | dtype | batch | seq | train_peak_mib | fwd_peak_mib | fwd_ms | bwd_ms | Problem |
|---|---|---|---|---|---|---|---|---|
| math | bf16 | 1 | 8192 | 8296.3 | 4968.3 | 74.4 | 227.3 | Training peak exceeds 8,151 MiB; backward time inflated |
| math | fp16 | 1 | 8192 | 8296.6 | 4968.7 | 74.7 | 193.7 | Training peak exceeds 8,151 MiB; backward time inflated |
| math | bf16 | 8 | 4096 | 16752.6 | 9648.8 | 708.3 | 3002.6 | Forward and training peaks exceed 8,151 MiB; times inflated |
| math | fp16 | 8 | 4096 | 16752.6 | 9648.8 | 673.2 | 2915.0 | Forward and training peaks exceed 8,151 MiB; times inflated |

The raw `results.csv` is unchanged. All other rows are within the GPU's memory, or are recorded as OOM
(math, B=1, N=16,384 and B=8, N>=8,192 except fp16/bf16 values listed above).
