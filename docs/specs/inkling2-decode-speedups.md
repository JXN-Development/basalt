# Inkling 2 Mini decode speedups: remaining work

Status after the first pass: NVFP4 small-window experts use the producer/consumer pipeline, MXFP8 small pairs use the
128-row tile shape, the expert guess prefetch covers 4-row windows, and NVFP4 full attention uses the half-KV path when
`half_kv` applies. All of those are bitwise-neutral and passed the experts, NVFP4 KV and kernels parity suites.

Measurements on the RTX PRO 6000 Max-Q (300 W, 188 SMs, 100 KiB shared memory per SM, 128 MiB L2), with NVFP4 KV:

- ABBA `basalt-bench` (conv, prose, `--spec 8`): conv 321.5 -> 330.3 tok/s, prose 264.1 -> 270.7 tok/s.
- Fixed-window CLI, spec 4 short prompt: verify 6.75 -> 6.47 ms/window, 400 tokens 1468 -> 1411 ms.
- Fixed-window CLI, spec 8, 15.8K-token prompt: verify 9.21 -> 8.69 ms/window, 64 tokens 381 -> 361 ms.
- NVFP4 full attention rows 8: 8192 keys 36.2 -> 25.3 us, 32768 keys 99.8 -> 65.2 us, 131072 keys 402 -> 246 us.

Each item below states the evidence, the proposed change and the checks required by `CONTRIBUTING.md`.

## 1. Fused FP8/NVFP4 window attention (rows <= 3)

Evidence: `attention_window` currently falls back to `decode_prepare` + `attn_mma_kernel` + `attn_combine_kernel` for
E4M3 rings and FP8/NVFP4 caches. The existing fused cluster kernel (`attn_window.cuh`) measures 5.9-7.3 us for rows 1-3
(window ring, positions 40 and 600) against 10.8-13.7 us for the three-kernel path.

Blocker: the fused kernel runs the scalar split arithmetic; the current E4M3/FP8/NVFP4 path uses the tensor-core MMA
reader. Enabling the existing kernel for non-INT8 failed the attention parity checks (window, full and batch cases), so it
is not bitwise-neutral.

Next: either build a fused kernel using the MMA reader's arithmetic order, or run the full quality suite (KLD, top-1, PPL)
against the current path and accept it only if it meets the lossless bar; otherwise keep it opt-in. The `!a.int8` gate
exists because INT8 windows still use the scalar reader, so parity coverage for E4M3/fp16 must be added before changing
the gate.

## 2. Loop controllers

Evidence: microbenchmark warm controllers (rank 64) take 8.6 us (rows 2, one stream), 12.6 us (rows 2, three streams),
10.2 + 12.9 us at rows 4. Every message visit runs two controller calls (three streams before attention, one stream
before the FFN), 144 launches per window, roughly 0.5 ms of a 6.4 ms window. nsys shows the sequence as small dependent
kernels with 3-4 us gaps under tracing.

Next: fuse `ctrl_down`, `ctrl_up` and `ctrl_blend` per call into one launch, or fuse at least the blend norm into the
following projection/expert input preparation. The three phases have a grid-wide dependency (`down` produces the rank
vector read by `up`). A persistent grid with an atomic barrier or a cooperative launch needs to be checked against CUDA
graph capture and PDL. Keep the exact FMA order and verify bitwise output against `controllers` for rows 1-16, streams
1-3 and batch segments.

## 3. Router logits and selection

Evidence: warm `router_logits` is 2.5-3.2 us (rows 2-4), `router_select_plan` 4.6 us, about 7.3 us per visit and
roughly 0.35 ms/window. For rows <= kGuessRows the side stream also runs a second router for the next visit's guess.
`router_logits_2304_kernel` launches 64 blocks for 128 experts; `router_select_plan_multi` uses one 256-thread block.

Next: tune the router logits grid geometry for rows 2-4 and measure whether the guess router can share the selected
expert set or avoid a full second logits pass for wide rows. Any change must keep the exact sigmoid/top-k ordering and
the plan tables bitwise equal; run the router parity coverage in `inkling2_kernels_parity`.

## 4. Drafter cost

Evidence: CLI fixed-window `ms_draft` is 0.44-0.8 ms/window. nsys per-window totals: `wgemm` about 0.24 ms
(bandwidth-bound over the drafter weights), `head_base_kernel` 0.12-0.17 ms (scan of the 2-bit head copy, ~1 TB/s),
`head_final`/`head_step`/`markov_step`/`combine_h` about 0.14 ms, `norm_pack` and `kv_commit` about 0.1 ms.

Next: improve `head_base_kernel` bandwidth (the copy is ~115 MB/pass, close to the card's useful roof) and check whether
the `wgemm` calls can reuse resident weights across draft steps. Keep the target-verifies-every-token property and the
existing draft-parity and CLI token checks.

## 5. Q8 projection shape dispatch

Evidence: warm `native_q8_planes_mmvq` on `[8664 x 2304]` (`w.proj`) is 13.1 us at cols 3 (gemv path) versus 9.1 us at
cols 4-8 (tensor-core chain path); `[2304 x 3072]` (`w.out`) is 9.9 us at cols 4-8 where the gemv path is faster for
small `n_out`. This matters on rows 3-4 windows, which dominate prose/conv mixes.

Next: make the column-count/n_out dispatch pick the faster kernel geometry per shape in `native_mmvq_planes.cuh`, then
verify bitwise equality (both kernels document the same chain order) and run the shared q8 GEMM tests plus a benchmark on
the other models that use `native_q8_planes_mmvq`.

## 6. TMA experts for batched windows

Evidence: the new TMA expert path is selected only for `pairs < kSmallPairs` (128), so a concurrent-slot server's batch
windows of several rows per slot (hundreds of pairs) stay on the old `Mid`/`Wide` tile kernels. Single-stream gains
therefore do not necessarily carry to the concurrent-slot workload.

Next: benchmark TMA configs with `TT=16/32` for gate/up and the K=1152 whole-row bulk down at rows 16, 32, 64, 128 and
320 against the old `Mid`/`Wide` kernels, cold and with the engine's prefetch streams. Only extend the dispatch after an
ABBA win on a concurrent-slot workload; reuse the `expert_tma.cuh` kernels rather than adding variants.

## 7. Small-window finish fusion and T=1 decode

Evidence: `--bench-small` shows separate `down_rows + finish` can be faster than the fused-finish down at small pair
counts, while the old fused path at T=1 was roughly a wash with TMA + separate finish (spec 1/short decode 213 vs 212
tok/s in an early comparison). The current TMA path always launches a separate finish.

Next: measure TMA down with the finish folded into its blocks for rows <= 3, or dispatch the old fused-finish down for
very small windows while keeping TMA gate/up. Use fixed-window CLI ABBA (`--spec 1/2/3`) and the experts parity suite
(including "every expert off the card" and ticket-zero checks).

## 8. Long-context full attention beyond the half-KV path

Evidence: with NVFP4 full-cache keys, rows 1-5 (`bm=16`) measured 856-930 GB/s useful versus a 1633 GB/s streaming roof;
rows 6-8 improved to 580-615 GB/s with the new KH=32 path. The relative-bias table (`rel_table`, 16 x 1024 floats) is
re-read per key/head in the softmax and is a candidate for staging the active chunk's slice in shared memory. Forcing
KH=32 on `bm=16` was slower in microbenchmarks; split K/V prefetch in the KH=64 loop gave no measurable win and was
reverted.

Next: stage the chunk's relative-table slice in shared memory per block-chunk with the same `fmaf` order, or test a
different slice/block schedule for 32K+ tokens. Any change must preserve the per-row, batch and launch-bound bitwise
invariants in `inkling2_kv_nvfp4_parity`, and be measured at 32K, 131K and 1M context.

## 9. Serve/batch-path profiling

Evidence: serve logs show long prompts and concurrent slots, and the single-stream gains here do not explain the
reported gap against a different engine. NVFP4 KV is required for the large KV pool, so attention-kernel work should be
measured in the real serve/batch shape (batch windows, concurrent slots, long context) rather than only solo CLI
windows.

Next: profile a real multi-slot request with nsys at long prompt lengths, separating verify windows by width and
measuring per-window wall time between `post_attn` boundaries; the existing summed kernel durations double-count PDL
waits and are not a reliable attribution.
