# Reference ceilings

What the vendors' kernels reach on a card, at `tk_bench`'s shapes and flop counts, timed as the tuner
times (a kernel's device time alone). The share of them `tk_bench gemm` and `tk_bench attention` reach
is how far the card's kernels stand from its peak; take `tk` from `tk_bench`, never from a listing below.

## cuBLASLt GEMM — `cublaslt_bench.cu`

`c[m,n] = a[m,k] · b[n,k]ᵀ`, 16-bit in and out, f32 compute, tk's operand layout. Every heuristic
algorithm (up to 64) is timed in 3 alternating rounds; per shape a line
`ref|cublaslt|dtype|MxNxK|algo|ns|TFLOP/s|sustained_ns|sustained_TFLOP/s` for the default (the
heuristic's first) and the best.

Build: `nvcc -O3 -std=c++17 -arch=sm_90a cublaslt_bench.cu -lcublasLt -o cublaslt_bench`
Run: `cublaslt_bench [bf16|f16] [MxNxK ...]` (default `bf16 4096x4096x4096`); the table's shapes:
`cublaslt_bench bf16 4096x4096x4096 8192x8192x8192 4096x1024x4096 8192x8192x1024 1500x1280x5120`.

## Attention — `attn_bench.py`

Flops `4·B·H·T²·D`, halved when causal. Backends: FA3 (`fa3`), ThunderKittens' `mha_h100` (`tkhazy`),
torch SDPA (`sdpa-flash`, `sdpa-cudnn`, `sdpa-efficient`); bf16 in and out. A line per backend and
shape: `ref|<backend>|bf16|b{B}h{H}t{T}d{D}{c}|<kernels>|min_ns|TFLOP/s|mean_ns|TFLOP/s|evt_ns|TFLOP/s|maxerr`.

Requirements: torch with `torch.nn.attention` (`sdpa_kernel`) on a CUDA card (the timings are
`torch.profiler` kernel durations, CUPTI). `fa3` is the FlashAttention-3 `hopper/` package
(`flash_attn_interface`; built with only the bf16 forward hdim64/128 instantiations it takes 50 s),
not pip `flash-attn`, whose module `flash_attn` is the `fa2` backend. `tkhazy` needs ThunderKittens'
`mha_h100` built, with `TK_ATTN_DIR` naming the directory of its `_C` module; its grid is
`seq_len/192` floored, so a T that is not a multiple of 192 skips its last rows (patch it to a ceil).

Run: `python attn_bench.py [--backends fa3,tkhazy,sdpa-flash,sdpa-cudnn] [--shapes 4x8x2048x64,4x8x2048x128] [--calls 50]`
(`--shapes` are `BxHxTxD`, each timed plain and causal; the B 16 rows: `--shapes 16x8x2048x64,16x8x2048x128`).
tk's side: `tk_bench gemm --shape MxNxK,…` and `tk_bench attention --shape BxHxTxD,… [--causal]`.

## H200 NVL, 2026-11-19

132 SMs, 600 W cap, CUDA 13.4. bf16 TFLOP/s, a kernel's device time alone; `tk` from `tk_bench`. The
ThunderKittens GEMM column has no script here (a one-off build of `kernels/gemm/bf16_h100`).

| GEMM M×N×K | tk | cuBLASLt | ThunderKittens | tk / best |
|---|---|---|---|---|
| 4096³ | 587 | 743 | 706 | 79 % |
| 8192³ | 639 | 658 | 710 | 90 % |
| 4096×1024×4096 | 579 | 711 | 683 | 81 % |
| 8192×8192×1024 | 443 | 669 | 604 | 66 % |
| 1500×1280×5120 | 413 | 652 | — (needs M % 128) | 63 % |

| Attention H 8, T 2048 | tk | FA3 | cuDNN 9.26 | ThunderKittens | tk / best |
|---|---|---|---|---|---|
| B 4, d 64 | 305 | 395 | 407 | 342 | 75 % |
| B 4, d 64 causal | 196 | 331 | 279 | 210 | 59 % |
| B 4, d 128 | 354 | 547 | 522 | 495 | 65 % |
| B 4, d 128 causal | 241 | 471 | 386 | 278 | 51 % |
| B 16, d 64 | 327 | 425 | 403 | 378 | 77 % |
| B 16, d 64 causal | 243 | 360 | 340 | 260 | 68 % |
| B 16, d 128 | 382 | 581 | 538 | 526 | 66 % |
| B 16, d 128 causal | 286 | 475 | 429 | 354 | 60 % |

The card sits at its power cap under GEMM (SM clock 1215–1500 of 1785 MHz): a GEMM minimum moves ±5–10 %
between runs and sustained cuBLASLt is ~620–635 TF; attention repeats within ~1 %. ThunderKittens' GEMM
takes B as `[K, N]` and cuDNN/ThunderKittens attention `[B, H, T, D]` (transposed before timing). tk's
4096³ pick is `[128, 256, 64]` s4 `[8, 1]` on `Core::Group`, behind the ranking's first
(`[256, 128, 64]` s4 `[16, 1]`, 492–544 TF).
