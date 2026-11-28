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

## Decode attention for int8-K KV (K8V4, K8V8)

Before: `k_ink_flash_gqa_splitk` gives each key to a warp and reduces three dot products with shuffles. With K8V4 KV
at 120K context it read the cache at about 200 GB/s (one global visit: 1.0 ms; 8 of them per token).

Now: `rtx3090::k_ink_attn_decode_k8` (`ink_rtx3090_attn.cuh`) gives each key to a thread: it loads the K row with
16-byte loads, computes the three GQA scores with dp4a against Q split into two int8 parts (Q keeps ~15 bits), the
block runs the online softmax per 128-key tile and the V tile goes through shared memory, one channel per thread.
Same partials and the same merge kernel; one decode row of a global visit gets 128 splits instead of 32.

| decode, k8v4, `--draft off`, nsys with graph nodes | old | new |
|---|---:|---:|
| one global visit at 120K keys | 1,011 us | **434 us** |
| one SWA visit (1,024 keys) | 19.2 us | **11.2 us** |
| attention per token at 120K | 8.9 ms | **3.9 ms** |
| tokens in the same 8 s window at 120K (traced) | 298 | **350 (+17%)** |

Checks: `ink_rtx3090_attn_test` (324 cases, M 1-4, global and SWA, K8V4 and K8V8, 8-32 splits) agrees with the
old kernel within 2.7e-4 of the output's RMS; a greedy 80-token continuation matches the old kernel for 23 tokens
and then takes another near-tie word. Switch: `STRATA_INK_3090_ATTN=0` keeps the old kernel (default on for sm_86).

Its partials are merged by `rtx3090::k_ink_attn_merge128` (thread s weighs split s, then thread d adds the 128
partial outputs with independent loads): 154 us a token at 4K context against 322 us for `k_ink_flash_gqa_merge`.

## One-token kernels for the Q4_K / Q5_0 / Q8_0 experts

`rtx3090::k_ink_moe_gu_q4k_dec` and `k_ink_moe_dn_q5q8_dec<6 / 8>` (`ink_rtx3090_moe_dec.cuh`) replace
`k_ink_moe_gu/dn_gguf_dp4a<1>` for a decode step when the layer's experts are all Q4_K (gate/up) and Q5_0 or Q8_0
(down). Gate/up: a warp owns two outputs (36 super-blocks), a lane takes 16 bytes of nibbles plus the 16-byte
super-block head per task. Down: a warp owns 8 rows (288 blocks), a lane reads a whole block as aligned 4-byte
words (funnel-shifted when the block starts 2 bytes off). The token's Q8_1 activation sits in shared memory.

| one token, 8 experts (test, weights past the L2) | dp4a<1> | new |
|---|---:|---:|
| gate/up Q4_K | 65 us | 41-55 us |
| down Q5_0 | 66-74 us | 27 us |
| down Q8_0 | 68-79 us | 35 us |
| `--bench` decode after 4,096 tokens | 60.8 tok/s | **74.6 tok/s** |

`ink_gguf_types_test`: the new kernels agree with dp4a<1> within 3.6e-5 of the RMS (same Q8_1 codes, another
summation order). Switch: `STRATA_INK_3090_MOE_DEC=0` keeps the old kernels.

## One-token kernel for the Q8_0 trunk matrices

`rtx3090::k_ink_gemm_q8f_m1` (`ink_rtx3090_dense.cuh`) replaces `k_ink_gemm_q8f<1>` for M = 1: a CTA per 16-row
tile, 8 warps split the K blocks and issue all their loads before the first mma, partial sums added in shared
memory. The 1,024-row matrices ran on 32 CTAs before (32 of 82 SMs).

| `--bench` decode after 4,096 tokens | old | new |
|---|---:|---:|
| tok/s | 74.8 | **82.0** |

`ink_rtx3090_dense_test`: within 1.5e-6 of the RMS of `k_ink_gemm_q8f<1>` on the four trunk shapes. A decode step
no longer gives the same bits as the same token in a prefill chunk (another float order). Switch:
`STRATA_INK_3090_DENSE=0`.

## The head as Q8_ROW

`STRATA_INK_GGUF_HEAD_Q8` (default on in this fork) makes the GGUF loader store `output.weight` as Q8_ROW (per-row
int8, the compact mode's layout) instead of BF16: 0.46 GB read per token instead of 0.92 GB. In a 4K-context decode
trace the head kernel takes 0.60 ms a token (`k_ink_q8row_unembed_dp4a`) against 1.14 ms (`k_ink_gemv_multi_bf16`).
A greedy 80-token continuation is token-identical to the BF16 head. `=0` keeps the BF16 head.

## One-token depth mix

`rtx3090::k_ink_attn_res_mix_m1<1 / 3>` (`ink_rtx3090_dense.cuh`) replaces the one-CTA `k_ink_attn_res_mix` at
every M = 1 call site: 576 threads hold one float4 of every depth state in registers, one reduction round for
the norms and dots, one for the output norms. 452 -> 246 us a token at 4K context. `ink_rtx3090_dense_test`
checks it within 7e-7 of the RMS. Switch: `STRATA_INK_3090_DENSE=0` (with the Q8_0 kernel).

| `--bench`, k8v4, `--draft off`, after these changes | decode |
|---|---:|
| 4,096-token prompt | 88.5 tok/s |
| 32,768-token prompt | 80.5 tok/s |
| 120,000-token prompt | 66.2 tok/s |

## Attention projections grouped by input and format

A GGUF attention block mixes Q8_0 (Q, gate, K, V) with BF16 (R, sink); `linear_multi` fuses a list only when every
format matches, so the old lists fell back to one launch (and one activation quantization) per matrix.
`linear_grouped` (`ink_runner.cuh`) groups the six projections by input pointer, format and K and runs each group
as one `linear_multi`. Each row is still computed by the same kernel: a greedy 200-token continuation is
token-identical with the switch on and off.

| decode after 4K tokens | old | grouped |
|---|---:|---:|
| kernels per token | 1,462 | 1,238 |
| Q8_0 GEMV calls per token | 240 | 152 |
| BF16 GEMV time per token | 0.68 ms | 0.46 ms |
| `--bench` tok/s (A/B in one sitting) | 84.9 | **89.1** |

Switch: `STRATA_INK_3090_GROUP=0`.

## Two passes of the looped core (opt-in, changes the model)

`STRATA_INK_3090_PASSES=2` (off by default) runs layers 6..17 twice instead of three times for the whole run
(36 of 48 visits per token), with CUDA graphs: the runner's existing early-exit override, now set once at start-up
(`passes_fixed`) so the decode and verify graphs may be captured with it. The drafter's tap (visit 41) is not
computed, so use it with `--draft off`.

| `--bench` 4K, k8v4 | 3 passes | 2 passes |
|---|---:|---:|
| decode | 93.0 tok/s | **124.0 tok/s** |
| prefill | 1,822 tok/s | 2,476 tok/s |
| `--kld-eval` vs Q8_0 logits (2,048 tokens): mean KLD | 0.012 | **0.811** |
| top-1 agreement | 96.4% | 65.7% |
| PPL | 6.27 | 12.50 |

The quality cost is large: a greedy continuation drifts into repetition after a few words. It stays an experiment
(for example as a fast drafter or for a model fine-tuned to two passes), not a serving mode.

## State on 2026-11-28 and leads to check next

Default build of this branch, `--bench --kv k8v4 --draft off`: decode about 89-93 tok/s after 4K tokens, 80.5 after
32K, 66.2 after 120K; prefill of 120K tokens 114 s. The owner considers ~93 tok/s a good result; the work stops here.

Leads, from a read-only review of the code and the 4K decode trace (GPT-6.2-Astra, max effort), with its
estimates of the time saved per token at 4K (about 11.3 ms a token now):

| Lead | Expected saving | Effort | Quality | Where |
|---|---:|---|---|---|
| `--turbo-max` (router tail skip, already in the engine) | 0.3-0.55 ms; measured +6% on random bench tokens | none | small drift (KL 0.013-0.026 per INKLING_TURBO.md) | `ink_tail_skip.cuh`; check on real text with `--tail-kl` |
| Greedy pick on the GPU instead of copying 200,058 logits and scanning them on the CPU | 0.15-0.35 ms | ~half a day | none (same softcap and tie rule) | `ink_main.cpp` ~302-325, `ink_cuda_backend.cu` ~1332-1350; the trace shows ~0.37 ms idle after the logits copy |
| 4-bit trunk (signed Q4, one FP16 scale per 32 columns, same mma fragment order, nibbles unpacked to int8 before `mma.m16n8k32.s8`) | 0.45-0.9 ms (Q6: 0.2-0.5) | 2-3 days | moderate | `ink_q8f_pack.h`, `ink_gguf_loader.h` ~601, `k_ink_gemm_q8f_m1` |
| Experts: skip the 128-expert counting sort for one token (blockIdx.y = route rank), aligned payload/scale planes for Q5_0 / Q8_0 down, interleaved gate/up | up to ~1 ms at 80% bandwidth | 1-5 days | none | `ink_moe_cuda.cuh` ~383, `ink_rtx3090_moe_dec.cuh` |
| Loop controllers: the two depth-mix/concat kernels (`k_ink_attn_res_3x_cat_rms`, `k_ink_mlp_res_cat_rms`, 0.43 ms) the way `k_ink_attn_res_mix_m1` was done; rel-bias table inside `post_qkv` | 0.12-0.3 ms | ~2 days | none | `ink_kernels.cuh` ~554, ~674; `ink_attn.cuh` ~296 |
| Attention merge writes the Q8 fragments of the output projection (removes 48 quantize launches) | ~0.1 ms | ~half a day | none | `ink_rtx3090_attn.cuh` merge, `k_ink_quant_x_q8f` |
| One int8 part for Q in decode attention | 0.2-0.8 ms at 120K | ~half a day | small | `ink_rtx3090_attn.cuh` (drop `s_ql`) |
| DSpark | +21% on the release engine; unknown here | a few hours to measure | none | needs `dspark-Inkling-2-Mini-Q8_0_Old.gguf` or `mtp.safetensors` and `STRATA_INK_DRAFTER=dspark`; verify (M>1) does not use the one-token kernels: try `STRATA_INK_GGUF_MT=1` |
| Persistent whole-step megakernel | 0-1 ms, may lose | weeks | risk | not recommended: only ~0.5 ms of idle lies inside the graph |

Tried and dropped: quantizing X inside the Q8_0 GEMV (every CTA redid the whole vector), 256-thread and
prefetching variants of the decode attention kernel, two passes of the looped core as a serving mode (see above).
Tools in `E:/AI/src/ink3090-work/tools/` (local, not in the repo): `per_token.py` (per-token kernel table of an nsys
SQLite export; assumes 48 visits per token), `detok.py` (token ids to text), `kern_window.py`.
