# Mistral 5 Nano decode concurrency: remaining work

Scope: decode throughput of Mistral 5 Nano (`mistral5`, Nemochonk) when several slots decode at once, on an
all-experts-resident main card. Bench conditions: RTX PRO 6000 Blackwell Max-Q (300 W, 188 SMs, 100 KiB shared
memory per SM, 128 MiB L2), 16 slots, 512 of 512 experts resident (`--diag-tier-ram 0`), NVFP4 KV, 1M context, `--spec 4`.

Measurements on the current merged head (`319a4320a`):

- Single stream decode ~391 tok/s; 8-slot shared-prompt 762 tok/s aggregate; 8-slot distinct 409 tok/s aggregate;
  16-slot shared-prompt 986 tok/s aggregate.
- 16-slot 4-turn agentic trace (8-9k contexts, ~108 output tokens a turn, ~650 fresh prompt tokens a turn after the
  first): 481 tok/s aggregate, 41 tok/s median per-stream decode. The first turn (only 10 fresh prompt tokens) ran
  ~66 tok/s per stream; later turns with the ~650-token suffix ran 40-48 tok/s per stream.
- Live 90-132k-context sessions: 1 active slot ~200-340 tok/s; 4-6 active slots 60-145 tok/s per stream
  (~350-500 tok/s aggregate); draft acceptance 51-73%, 2.1-2.9 tokens/window.
- Engine log window-cost fit across 969 observations: `t(R) = 5.0-5.8 + 0.55-0.75*R + 0.0000*U(R) ms`,
  drafter 0.5-1.2 ms. The `U(R)` term is always zero.
- At 16 slots, `batch_rows() = 64` (`min(16*4,128)`, `src/models/mistral5/model.cpp:405`); a 64-row window reads
  ~365 unique routed experts a layer (about 34 GB of MXFP4 expert blobs over 28 layers), the MXFP8 dense weights and
  head (~4.1 GB once; 0.83 GB of that is the `262144 x 3072` head), and the BF16 projections (~378 MB once).

For Mistral 5, `use_draft_cost()` is always true at `n_act > 1`, so `GroupPolicy`, `SpecPolicy`/`RoundArms`,
`batch_confident_shares`, `slot_cap_by_n`, split pipelining and the `window_rows_class` trim are unreachable for this
model (`src/program/serve/batch_round.cpp:239-271,572-586`). Mistral 5 also keeps `prompt_fold_window` at its default
1, so the forced-prefix/`reading` batch branches do not run.

Each item below states the evidence, the proposed change and the checks required by `CONTRIBUTING.md`. None is implemented yet.

## 1. Batch per-slot settlement in `decode_kept`

Evidence: Mistral 5 does not override `decode_kept`. Settlement runs per slot inside `draft_batch` via
`draft_ready` -> `settle` (`src/models/mistral5/session_mtp.cpp:93,195-208`), or at the next `batch_reserve` for
slots that did not draft (`src/models/mistral5/session_batch.cpp:31`). Per active slot per round:

- `mtp_history` (`src/models/mistral5/session_mtp.cpp:25-40`) is called twice when `n >= 2` (one row from `h_last_`,
  then `n-1` rows from `tap_`; `src/models/mistral5/session.cpp:451-459`). Each call re-reads 33.3 MiB of MTP dense
  weights (`eh_proj` 19.5 MB, `qkv` 14.6 MB, `idx_kw` 0.88 MB) and issues 10 launches. At 16 slots this is up to
  0.5-1.07 GiB of redundant MTP weight reads and 160-320 launches a round.
- Partial keep (`n < win_rows_`, common with rejected drafts) runs `gdp_scan` once per GDP layer per slot: up to 512
  launches a round and ~768 MiB of state read/write (`src/models/mistral5/session.cpp:441-444,99-109`).
- Full keep copies 24 MiB per slot from `gs_win_` to `gs_` (`src/models/mistral5/session.cpp:438-439`), up to
  384 MiB copied (768 MiB traffic) a round at 16 slots.
- `gdp_conv_commit` runs once per slot: 16 launches and ~207 MiB round trip (`src/models/mistral5/session.cpp:446`,
  `src/models/mistral5/kernels/ops.cu:779-786`).

Proposed change:

1. Implement `Session::decode_kept` (`ModelSession::decode_kept`, `include/basalt/model/adapter.hpp:311-314`) and
   move the kept-row commit there. After settlement, `settle(pos)` becomes the no-op `win_rows_ == 0 && pos == win_pos_`
   path; `draft_ready`'s `mtp_next_ != pos - 1` check must still pass (`mtp_next_ = pos - 1`).
2. Batch all sessions' MTP history rows (total rows = sum of kept rows, at most `batch_rows`) into one pass on
   `BatchScratch` with per-row MTP cache row tables (the `draft_batch` row-table pattern). One 33.3 MiB weight read
   and ~10 launches for the round instead of per-slot calls. Gather each session's `h_last_`/`tap_` rows into the
   batch scratch; preserve the exact row set `[win_pos_-1, win_pos_+n-1)` and the `h_last_` update.
3. On full keep, swap `gs_` and `gs_win_` instead of copying. Both are fixed-region pointers in the slot's pooled
   state; `batch_stage` recaptures them each window (`src/models/mistral5/session_batch.cpp:106-107`) and
   `running_state` reads the current `gs_` (`src/models/mistral5/session_state.cpp:212`). Only valid when
   `n == win_rows_`.
4. Batch partial `gdp_scan` across sessions with the segmented scan (`gdp_scan_segs_kernel`,
   `src/models/mistral5/kernels/ops.cu:455-461`) and one launch per layer (32 instead of up to 512) or one kernel
   over layers; add a null-`out` guard in the segs kernel if `out` is not needed.
5. Batch `gdp_conv_commit` across slots; optionally circular-update only the new `taps-1` rows instead of rewriting
   the six MB convolution history.

Checks: `basalt --model PACK --max-running 4 --tokens-file PROMPT --diag-batch-check` bitwise; `tools/batch_identity.py`
at 1,2,4,8 slots; greedy identity; verify `draft_len`/accepted drafts unchanged and window/round times improve at
4/8/16 slots. Cover general off-card expert paths (`settle_rows` still per slot), `n=1`, `n=0`, reading-free prompt
windows, and `decode_window` solo paths.

## 2. Remove redundant same-stream syncs and the pre-forward drain

Evidence: `batch_driver.hpp:92-95` synchronizes `ss[1..n-1]->batch_stream()` for every session. All Mistral 5 sessions
return the same model stream (`src/models/mistral5/session.cpp:339`), so 15 syncs are redundant and the first drains
all queued settle work before the host begins staging and launching the next window, leaving the GPU idle while the
host enqueues the forward. `Session::draft_end` calls `cudaStreamSynchronize(stream_)` per slot
(`src/models/mistral5/session_mtp.cpp:267`, invoked in the 16-slot loop at `src/program/serve/batch_round.cpp:772-773`);
only the first waits for the draft chain. `slot_window_end` calls `std::fflush(stdout)` per slot
(`src/program/serve/slot_window.cpp:465`) after `emit_text` already flushed.

Proposed change: skip the per-session sync when `ss[i]->batch_stream() == st`; sync foreign streams only. Sync once
per batch after `draft_batch` instead of per slot. Flush stdout once per round. Re-check all cross-stream ordering
(`side_` stream joins by events before main stream completion) and staging-event ring reuse when removing the drain.

Checks: `--diag-batch-check`; `tools/batch_identity.py`; verify no errors under 16 slots, prompt beside reads, and
cancel/stop paths; measure host gaps with `--decode-timing`/gap warnings.

## 3. Stage MXFP4 expert kernel scheduling for batch windows

Evidence: on the Mistral 5 shape (`n_embd=768`, `n_ff=4096`, gateless type 39) decode uses
`native_gu_staged_kernel` and `native_down_staged_kernel` (`src/kernels/cuda/mxfp4_expert_staged.cuh:67-172`, dispatch
`src/kernels/cuda/iq_kernels_launch.cuh:225-243,284-316`). The model's routed experts are ~75% of round weight bytes
at 64 rows. Current schedule:

- `gy` is hard-capped at 24 when the chain path is active (`src/kernels/cuda/iq_kernels_launch.cuh:66`,
  `src/kernels/cuda/iq_kernels.cu:479-486`); at R=64 (~365 groups) each block iterates ~15 groups serially. Results
  are gridDim.y-independent (`iq_kernels_multi.cuh:226-231`).
- Both staged kernels issue `cp.async` then immediately `wait<0>` for the whole group, with no double buffering
  across the group loop (`mxfp4_expert_staged.cuh:82-96,127-139`). At 1.2-1.75 entries a group this exposes memory
  latency per group.
- The down staged kernel allocates a fixed 27.0 KiB `shq` buffer (27,648 B) for 6 entries plus a 17.0 KiB weight
  buffer (17,408 B; 44.0 KiB / 45,056 B shared/block), though >98% of groups have 1-2 entries at R<=64.
- PDL chain is broken: `native_gu_staged_kernel` is launched plain `<<<>>>` and never calls `pdl_launch_dependents`;
  `relu2` is launched as a dependent that cannot start early; `native_down_staged_kernel` calls `pdl_wait` before
  prefetching any weights (`mxfp4_expert_staged.cuh:123-130`).

Proposed change: raise/adapt `gy` (e.g. 48-64 or SM-aware); double-buffer the next group's weight copy while
computing the current group (`wait_group<1>`); specialize/dynamically size the down kernel's shared activation buffer
for 1-2 entries; launch gu with PDL, trigger dependents early, and prefetch the first group's weights before
`pdl_wait` in gu/relu2/down. Update `tools/pdl_order.allow` only if a new read-before-wait is justified and checked by
`tools/check_pdl_order.py`.

Checks: bitwise parity of all `native_expert_grouped` variants (`native_grouped_parity`, `native_grouped_parity_glue`,
`mistral5_kernels_parity`, `m5_expert_bench` FNV); ABBA `basalt-bench` decode at 1/8/16 slots and window rows 16/32/64/128;
verify each modified `.cu` build time (`nvcc --time`) and file-size/line checks.

## 4. Stop MXFP8 dense and head weight rereads at wide windows

Evidence: `native_mxfp8_mmvq` selects `ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4`, `y_tiles = ceil(ncols / (8*ct))`,
grid `(row_blocks, y_tiles)` (`src/kernels/cuda/native_mmvq_mx.cu:363-367`). Because `blockIdx.x` is fastest, all row
blocks for tile 0 stream the matrix before tile 1, so at window rows >32 every MXFP8 matrix is read twice
(R=65-96 three times, R=97-128 four times). At R=64 this adds ~3.3 GB of dense weight reads plus 0.83 GB for the head
(`v=262144`, `E=3072`, head ~0.83 GB once) per window. The file documents bitwise identity across column/warp variants
(`native_mmvq_mx.cu:4-11`).

Proposed change: add `CT=8`/`WPB=16` (and optionally `CT=16`/`WPB=32`) instantiations preserving the per-column chain
and 8-warp combine tree, selected when `row_blocks` is large enough to fill the card; keep `y_tiles` for small `n_out`
such as `idx_q` (`n_out=512`). Alternatively (or first) put the column tile innermost in the grid so tiles of the same
row block run concurrently and share weight rows in L2.

Checks: bitwise FNV against the existing kernel (`tests/kernels/m5_mx_bench.cu` and kernel parity tests); ABBA
`basalt-bench` decode at rows 16/32/64/128; confirm single-stream rows <=32 is unchanged and that the head matrix
benefits.

## 5. Stop BF16 multi-row projection weight rereads

Evidence: `bf16_gemv_fp32_mmvf_multi` tiles tokens in groups of 8 (`tiles = ceil(n_tok/8)`, grid
`(row_blocks, tiles)`, `src/kernels/cuda/native_bf16.cu:421-466`), so `lat_down`, `lat_up`, router and `gdp_ab`/`idx_kw`
weights are reread up to 8 times at R=64 and 16 times at R=128. Base BF16 weights are ~378 MB/window, so this is
~2.65 GB of extra attempted reads at R=64. The pair/multi kernel must keep each `(row, token)` accumulator bitwise
equal to the single-row kernel (`native_bf16.cu:106-160,323-324`).

Proposed change: widen the token tile to `NT=16` with `R=2` or `NT=32` with `R=1` (the static constraint is `P=R*NT <= 32`),
or make token tiles innermost in the grid so tiles of one row block share weight rows in L2. Check the router's
R<64 path (`router.cu:104-111,456-473`) separately; its 3 MB gate matrix may already hit L2.

Checks: bitwise comparison against single-row `bf16_gemv_fp32_mmvf` for every row/token; `basalt-bench` ABBA at
R=16/32/64/128; confirm no occupancy loss from larger shared/register footprint.

## 6. Batch token sampling across window rows and trim logits copies

Evidence: default requests have `top_k=0` (whole vocabulary, `src/program/serve/request_parse.cpp:35`), which takes
the wide sampler (`sample_wide`, `src/kernels/cuda/sampler.cu:229-230`, `sampler_wide.cuh:443-470`).
`batch_draw_together` only fires when every slot has `head==1`, `seg.rows==1`, non-greedy, no history/bias, shared
settings and `top_k` list >64 (`src/models/mistral5/session_batch.cpp:156-174`). Every steady-state drafted window
has `T>1` (`head=T=rows`), so a 16-slot round issues 16 separate `sample_tokens` wide calls (each sorting its rows
with its own scratch/side streams) and 16 D2H pick copies. `batch_take` also copies `T*V*4` logits per slot
(`session_batch.cpp:142-146`), 4 MiB/slot = 64 MiB D2D a round at T=4, mostly only needed for grammar/logprobs.

Proposed change:

1. Extend wide `batch_draw_all` to every normal decode window: all rows of all segments are contiguous in
   `m_.batch().logits` in slot order, and `sample_wide` already takes per-row `row_seeds`/`row_counters`
   (`sampler.hpp:68-72`, `sampler_wide.cuh:457-459`). Build per-row seeds and counters as slot seed and
   `counter + row_index` when all slots' settings share; one wide call and one D2H copy per round.
2. For narrow `top_k<=32` lists use the existing per-row `sample_rows_supported`/`sample_rows_sorted`
   (`sampler.cu:258-315`, already used by Qwen4 verify); handle greedy rows with one batched greedy call or keep them
   per slot when biases/penalties differ.
3. Shrink or defer `batch_take` logits copies: copy only rows needed by grammar redraw/`row_logprobs`/`copy_logits`,
   or keep the batch logits buffer alive for the accept phase and copy lazily. Preserve `head_rows_` semantics and
   `resample_row`/`copy_logits` behavior.

Checks: sampler parity tests (`sampler_parity`) including per-row seed/counter and narrow/wide lists; grammar tool-call
tests; batch identity/`--diag-batch-check`; measure sampling/round time at 16 slots with mixed seeds and settings.

## 7. SDSA top-k chunk sizing and exact `max_n` indexer bounds

Evidence (corrected): `score_cap = min(batch_rows, kRows) * context` is `16 * 1048576 = 16,777,216` floats at the
configured 1M context (`src/models/mistral5/session.cpp:72`). The batched indexer gate `rows * most <= score_cap`
(`src/models/mistral5/session_forward.cpp:237-238`) **passes** for 64 rows at `keys_of = 262144`
(`64 * 262144 == score_cap`); it only falls back to per-segment launches at keys 524288 (pos+1 >262144) for 16
slots (or at R=128 with keys 262144). Real 90-180k contexts do not hit that cliff, so this is not a long-context
fallback fix. Two smaller real issues remain:

- `top_chunks` caps chunks at `sms / rows` (`src/models/mistral5/kernels/sdsa.cu:594-600`). At 64 rows that gives
  2 chunks and `chunk = 65536` at 128k keys (131072 at 256k), over `8192`, so `idx_topk_chunk_kernel<false>` runs
  3 global score scans instead of the single-read `REG8K` path (`sdsa.cu:716-722`, `sdsa_topk.cuh:175-277`), with
  only 128 blocks instead of ~1024.
- `keys_of` rounds positions up to powers of two (`session.cpp:400-404`), and the batched `idx_scores` grid uses
  `most` for all segments; mixed-depth batches (e.g. 32k and 180k slots) schedule up to ~31% empty key-tile blocks
  (the stage exits early, but blocks are still launched).

Proposed change: set `chunks = ceil(max_keys/8192)` (clamped <=64) and size `idx_topk_scratch_bytes` for the real
`rows*chunks` candidate lists; lower `kTopChunkMinKeys` from 32768 so 16k-key windows split instead of running one
block per row; use exact `max_n = max(sg.pos0 + sg.rows)` for the gate, `ld`, `idx_scores` grid and `idx_topk`
`max_keys` (the candidate merge keeps lower-position tie-break, so selection is bitwise). Optionally raise batch
`score_cap` to `rows*context` only if needed for >262k-token contexts.

Checks: `mistral5_sdsa_parity` top-k/output parity at multiple row counts and key lengths including ties; batch
`--diag-batch-check`; long-context bench at 32k/128k/256k with 48/64 rows; no regression at <=8k keys/single stream.

## 8. DraftCost fit and exploration for wide batch rounds

Evidence: `DraftCost::fit` (`src/program/serve/batch_plan.hpp:479-506`) has `c=0` in every logged fit (969 fits);
the ridge on `rows` and `U(R)` columns plus near-collinearity over observed R collapses the union term. Once `ok_` is
true `shares` deterministically picks `take` with no further exploration (`batch_plan.hpp:441-467`), unlike
`GroupPolicy`/`RoundArms`; the model has no context/keys term, no segment-count/per-slot fixed term; `draft_ms_`
measures only the host return time of `draft_batch` (`batch_round.cpp:763-765,780`) while the real GPU drafter/settle
time is synced later in `draft_end`. At the 16-slot merge trace (`T≈2`, `a≈5.7-6.4`, `b≈0.53-0.58`) the linear
model matches `T≈2` reasonably, so this is a tuning/robustness item, not a proven large mispricing.

Proposed change: fit `a + d*R + c*U(R)` with proper conditioning (fixed analytic `U(R)` from `E,k` and no penalizing
ridge on `U`), include actual drafter/accept GPU time in the cost if measuring it is reliable, and add an occasional
wider-share probe with decay/refresh like the other policies so a local optimum cannot persist. A/B the policy
change against the current behavior on 16-slot long-context distinct traffic; do not change correctness behavior.

Checks: unit tests for `DraftCost` fit/monotonicity; log fits report `c > 0`; A/B basalt-bench/agentic trace shows
throughput gain or neutral; verify greedy tokens with `--reproducible` or document expected window-dependent token
differences under sampling.

## 9. Bound generated MTP drafts to verified shares with a probe

Evidence: in the DraftCost branch `plan_windows` sets only per-slot `wins[i].confident = true`; the outer
`confident` out-parameter stays false (`src/program/serve/batch_round.cpp:254,267-271,584-586`). The
`if (confident && ...) want = kSpecMax` block at `:737-739` does not run; the else branch caps
`want <= min(per_slot_cap-1=3, (spec_cap+n-1)/n-1=3)`, and `want` comes from `drafts_ahead(T, 4)`:
`T=1 -> 2` (0 verified, 2 unused), `T=2 -> 2` (1 verified, 1 unused), `T=3 -> 3` (2 verified, 1 unused),
`T=4 -> 3` (3 verified, 0 unused). Thus at the observed T≈2 shape roughly one unused draft per slot per round is
generated, with the MTP chain depth set by the max across slots. The draft chain still covers every active slot
(`session_mtp.cpp:81-150`). At T≈2 that is ~0.5 GB/round of extra MTP-layer expert reads and ~0.2-0.4 ms of drafter
time, not 3 drafts per slot/round.

Proposed change: request only the drafts next round's window will verify (bound `want` by the slot's planned
share/verified count), and keep a periodic probe (e.g. an occasional extra draft for slots with share=1) so
`sl.dprob`/`sl.n_dr` do not stay permanently zero and the slot can re-enter drafting. Keep `draft_ready`'s
`mtp_next_ == pos-1` invariant and handle slots whose window ends (`fin != nullptr`).

Checks: at 16 slots record generated vs verified drafts and ensure unused generated drafts fall without reducing
accepted tokens or aggregate throughput; batch identity/`--diag-batch-check`; verify slots can recover from share=1
after a stale low-confidence period.

## 10. Capture batch windows in CUDA graphs

Evidence: `batch_captured()` returns false (`src/models/mistral5/session_internal.hpp:150`), so every batch round
host-queues the forward's ~700-900 launches; the comment's justification predates device-staged row/segment tables
and `keys_of` bucketing. Solo graph-captured windows may hold a per-row advantage at equal shape; measure it rather than assuming it.
A batch graph key must cover total rows, segment count, max-segment-rows/tiles, max keys bucket, `any_head`/head rows
and whether the batched SDSA path is used; per-segment rows, cache pointers, segment tables and tokens/positions are
already device-resident (`batch_stage`, `row_kv`, `row_idx`, `sseg`, `gseg`). Per-segment `tap_` copies are currently
inside `body()` (`src/models/mistral5/session_forward.cpp:444-447`) and must move to `batch_take` so the graph has no
session-pointer launches. `batch_capture_held()` already blocks capture during beside prompt reads
(`include/basalt/model/batch_driver.hpp:30-35`).

Proposed change: after items 1-2 remove the settle/pre-forward bubble, move the per-segment `tap_` copies out of
`body`, make `batch_key_per_seg()`/`batch_key_sessions()` unnecessary for the batched path (push a coarse launch
shape key in `batch_stage`), enable `batch_captured()` and keep the per-segment fallback/prompt-read cases
uncaptured or keyed per session. Watch `BatchShared` graph LRU capacity (`graph_cap(slots)`, up to 128) and graph
memory accounting.

Checks: `--diag-batch-check` bitwise; `tools/batch_identity.py`; ABBA timing at 2/4/8/16 slots; verify graph hit
rate in logs/diagnostics and no stale state across slot churn, beside prompt reads, cancels, and expert placement
changes.

## 11. Mistral 5 batch-path cleanups

Evidence / proposed changes:

- `slot_window_end` runs `std::fflush(stdout)` per slot (`src/program/serve/slot_window.cpp:465`) after `emit_text`
  already flushes; `emit_text` is called per slot in the emit loop (`batch_round.cpp:761`). Flush once per round and
  avoid per-round vector reallocations for `SlotWin`/`rq`/`BatchWindow`.
- `stage_row_kv` copies the full `kBatchCap=128` pointer tables for 9 layers every window even when only <=64 rows
  are used (`src/models/mistral5/session_batch.cpp:81-110`); copy only active rows and/or cache unchanged session
  row assignments. `batch_stage` copies `2*kBatchCap` ints of tokens/positions likewise.
- Fuse `relu2_q8_1_entries_kernel` into the staged gate/up epilogue: today relu2 writes and rereads ~21 MB/layer of
  FP32 gate/up scratch at R=64 (~1.18 GB/round across 28 layers), launches ~10k blocks (`grid=ceil(160*R)`) and uses
  a 64-bit per-element division (`src/kernels/cuda/iq_kernels.cu:434-453`). Keep exact `tanhf` and `q8_1_store` order
  for bitwise output.
- `draft_rows` runs the MTP block's `shared_expert` then `moe` sequentially (`src/models/mistral5/session_mtp.cpp:64-66`),
  unlike `body()`'s side-stream expert fork. Fork the MTP routed experts to the side stream beside its mixer/shared
  expert; preserve event ordering and PDL rules.

Checks: `--diag-batch-check`, `tools/batch_identity.py`, `mistral5_kernels_parity`, `native_grouped_parity`, and
ABBA timing for each independent piece; no change to emitted token streams.

## 12. Measure cached-suffix prompt prefill contention with decode

Evidence (outside pure decode, but affects agentic wall time): in the 16-slot trace the first turn (10 fresh prompt
tokens) ran ~66 tok/s per stream while later turns with ~650 fresh tokens per request ran 40-48 tok/s per stream.
`read_beside` credits `step_tokens(R) = 2048 - R` prompt tokens per decode round (`include/basalt/model/beside.hpp:22-45`,
`src/program/serve/session_request_read.cpp:389-439`), so a ~650-token suffix is allowed alongside one decode round;
short deltas below `prefill_beside_rows = chunk_from()+1 = 321` run synchronously on the serving thread
(`session_prompt.cpp:182-185`, `session_request_read.cpp:280-339`). The 16-slot trace wall includes ~45k fresh
prompt tokens read at ~14k tok/s full-card rate (~3 s of 14.4 s GPU time).

Proposed change (spike first): measure GPU share and decode round stretch during real per-turn suffix reads
(with/without beside pacing), determine whether reducing the per-round prompt credit, batching/overlapping multiple
new suffixes, or changing the 321-row beside threshold improves aggregate and tail latency without hurting single
stream. Do not change prompt scheduling in the same change as decode kernel work.

Checks: reproduce the 16-slot 4-turn trace with `--decode-timing`/statistics per turn; compare aggregate, per-stream
decode, TTFT and prompt tok/s; ensure bitwise outputs are unchanged.
