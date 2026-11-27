# Inkling-2-Mini GGUF on an RTX 3090 (sm_86)

Work on a fork for one machine: RTX 3090 24 GB (sm_86, drives the desktop), Ryzen 5 3600, 32 GB RAM, Windows 11,
CUDA 13.2, engine built from source with `-DCMAKE_CUDA_ARCHITECTURES=86`. Model:
`Inkling-2-Mini-Unbound-v3-Q4_K_M.gguf` (routed experts: Q4_K gate/up, Q5_0 or Q8_0 down; trunk Q8_0).

## Prefill of the routed experts on the int8 tensor cores

Before: the GGUF experts of a Q4_K_M file had no tensor-core path. A prefill chunk ran them on the dp4a kernels
(`k_ink_moe_gu_gguf_dp4a<16>`, `k_ink_moe_dn_gguf_dp4a<16>`), which took 89% of the prefill time; the Q8_0 down
projections took `k_ink_moe_q80_tc`, which is exact but decodes every weight block again for each group of 8 tokens.

Now: `k_ink_moe_gguf_mmq` (in `ink_moe_cuda.cuh`) runs Q4_K, Q5_0 and Q8_0 experts from 256 tokens per step. A block
owns 64 weight rows x 64 tokens; per 32-value block it decodes the 64 rows once into shared memory and runs 8
`mma.m16n8k32.s8` per warp on them. Q4_K's `-dmin * m` term is added with the activation block's sum, as llama.cpp's
MMQ does.

| `--bench`, k8v4 KV, `--draft off` | before | after |
|---|---:|---:|
| prefill, 4,096 tokens | 207-258 tok/s | **1,767 tok/s** |
| prefill, 32,768 tokens | 207 tok/s (158 s) | **1,502 tok/s (21.8 s)** |
| prefill, 120,000 tokens | not run (about 10 min) | **1,008 tok/s (119 s)** |
| decode after the prompt | unchanged | unchanged |

Quality, `--kld-eval` against `--dump-ref` logits of `Inkling-2-Mini-Unbound-v3-Q8_0.gguf` on 2,048 tokens of
English prose and Python (`INK_KLD_CHUNK=512`, so the prefill kernels are the ones measured):

| path | mean KLD | top-1 | PPL |
|---|---:|---:|---:|
| dp4a kernels (`STRATA_INK_IQ_TC_MASK=0x7F`) | 0.013540 | 96.24% | 6.297 |
| tiled tensor-core kernels (default) | 0.011908 | 96.38% | 6.274 |

The results are not bit-identical to the dp4a kernels (the float order differs). `ink_gguf_types_test` compares
them on random blocks of each type (40 and 150 tokens): the largest difference is 8e-5 of the output's RMS.
Switches: `STRATA_INK_IQ_TC_MASK` bit 7 = Q4_K, bit 8 = Q5_0 (default on); `STRATA_INK_Q80_MMQ=0` keeps the exact
`k_ink_moe_q80_tc` for Q8_0 experts.

Not measured yet: other GGUF quants (UD-Q4_K_XL, Q5_K_M, Q6_K), other cards, and the RTX 3090 with DSpark on.
