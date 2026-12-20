# Mistral 5 top-k scratch crash handoff

Status: **fix implemented locally and statically compile-audited; NOT YET BUILT OR TESTED ON GPU.**
Server testing is paused by the user; `_home-lab` was restored to baseline `8364d32c7` (healthy).

## Bug symptom (candidate `2f67ae46e`, same production code as `variants/final`)
- Fresh large-prompt admissions (~143,654 and ~104,599 tokens), all-main experts, `--kv nvfp4`, 16 slots:
  - `mistral5: mistral5 idx_topk: an illegal memory access was encountered`
  - then poisoned-context `prefill mxfp8: quantize_tokens: an illegal memory access was encountered`
  - engine exit 1 / restart loop.
- Evidence logs on `_home-lab`:
  - `/mnt/scratch/crash-conc-serve.log`
  - `/mnt/scratch/crash-conc-engine-tail.log`
- A 4-fresh isolated repro did not crash. Production trigger is likely cached multi-turn continuation and/or concurrent batch decode at large context.

## Root cause
- Item-7 `top_chunks_for_sms` is **non-monotonic in `max_keys`**.
- `idx_topk_scratch_bytes(rows, top_k, context=1M)` was sized at `max_keys=1M`, where `requested > 64` falls back to the old SM/row cap:
  - `rows=64` → 2 chunks (~2.1 MiB)
  - `rows=16` → 11 chunks (~3.4 MiB)
- At runtime with smaller `max_keys`, the same rows can return many more chunks:
  - `rows=64, max_keys=131072` → 16 chunks (~18 MiB)
  - `rows=16, max_keys=524288` → 64 chunks (~18 MiB)
  - `rows=16, max_keys=262144` → 32 chunks (~9 MiB)
- Writes past `w.top_scr` in `idx_topk` chunk/group/merge kernels cause the illegal access.

## Fix in `src/models/mistral5/kernels/sdsa.cu`
- Added `top_chunks_budget_cap`.
- `idx_topk_scratch_bytes` now bounds the largest budget-fitting chunk count for **every runtime `rows <= allocated rows`** and **every `max_keys <= context`**, independent of the exact `max_keys` passed to sizing:
  - `max_chunks = min(ceil(context / kTopChunkKeys), kTopMaxChunks)`
  - for each `r < sms`, take the largest `c <= max_chunks` with `topk_chunk_bytes(r, top_k, c) <= 32 MiB`
  - return the max bytes over `r`; runtime budget clamp guarantees runtime chunks are covered.
- Selection/perf rules preserved:
  - `rows >= sms` → 1 chunk (wide prompt rows stay single-stage)
  - `requested > kTopMaxChunks` → old SM/row cap (avoids 1M prompt over-splitting)
  - low-row REG8K many-chunk path kept (e.g. `rows=64, 128k keys` → 16 chunks of 8192)
  - scratch budget clamp retained.
- Test hooks `idx_topk_chunks_for_test`, `idx_topk_chunk_bytes_for_test` declared before definitions in `sdsa.cu`; matching declarations in `sdsa_parity.cpp`.

## Tests added in `src/models/mistral5/kernels/sdsa_parity.cpp`
- `test_idx_topk_scratch_bounds`: rows `{1,2,16,32,64,128,256,512,1024}`, runtime rows ≤ allocated rows, `max_keys` values `{8193, 100000, 131072, 253952, 262144, 300000, 524288, 1<<13..1<<20}`, `top_k=2048`; verifies kernel offset totals, `topk_chunk_bytes` monotonicity, context scratch ≥ runtime bytes, own-context scratch ≥ runtime bytes.
- `test_idx_topk_context_scratch`: GPU parity with scratch allocated for 1M context and runtime shapes `(16,262144)`, `(16,524288)`, `(64,131072)`, guard bytes after allocation, CPU reference exactness.

## Remaining work / test checklist
1. Build (do not run server tests until unpaused):
   - `cmake -S . -B build -DBUILD_TESTING=ON ...` (mistral5 and qwen4exp enabled, matching usual build flags)
   - build `mistral5_sdsa_parity`, `mistral5_kernels_parity`, and production binaries.
2. Run `mistral5_sdsa_parity` and `mistral5_kernels_parity`.
3. Production-like large-prompt repro with `/mnt/projects/basalt-fix-bench/crash_repro_large_prompt.py`:
   - include runtime shapes `rows=64, max_keys≈131072` and `rows=16, max_keys≈524288`;
   - include a concurrent case: one or more slots decoding in a batch window at ~130k context while a fresh 100–140k prompt is admitted beside.
   - log batch rows/max_keys and `top_scr` allocation vs runtime chunk bytes.
4. Identity gate: `--spec 0..4`, cold/warm/burst matching `7c40e1c9a8c41021` / `6b977ba61782380d`.
5. Correctness/behavior:
   - `--diag-batch-check`
   - `tools/batch_identity.py` at 2/4/8/16 slots
   - `greedy_identity`
   - `mistral5_prompt_limits_test`
   - `mistral5_prompt_identity_test.py`
6. Memory/placement sanity:
   - startup log/KV pool/expert placement because `top_scr` can now allocate up to ~32 MiB per Work (solo, batch, prompt).
7. Performance sanity vs baseline `8364d32c7` using `/mnt/projects/basalt-fix-bench/regression_gate.py` noise bands:
   - prefill 30k and 1M
   - single, c2, c4, c8 shared + distinct, ABBA.
8. Verify no crash/restart and healthy service after all runs.

## Context
- Branch `nemochonk-concurrency-improvements` now includes the crash-fix commit on top of `2f67ae46e` (still unbuilt/untested on GPU).
- `stable-rtx-6000` / baseline: `8364d32c7`.
- `_home-lab` final candidate binary `variants/final` (pre-crash-fix) was tested; `_home-lab` now restored to baseline `8364d32c7`.
- Hillclimb status: kept `chunk_from=320` guards, SDSA prefill guard, per-row draft-chain depth, settlement/wait changes; dropped kernels 3/4/5, item 6 sampling, item 8 DraftCost, batch graphs, beside liveness.
