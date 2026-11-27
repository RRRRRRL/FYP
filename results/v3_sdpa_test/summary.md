# Summary

- bf16 B=1 flex: training-memory exponent p = 1.00
- bf16 B=1 sdpa_flash: training-memory exponent p = 1.00
- bf16 B=1 triton: training-memory exponent p = 1.00
- bf16 B=1 N=1024: fwd speedup vs math 23.15x, bwd 6.51x
- bf16 B=1 N=4096: fwd speedup vs math 35.46x, bwd 8.48x