# Changelog

## Unreleased
- `zig/patches/0143-context-average-threshold.patch` (`TF_DS_LOOP_CONFIDENCE_THRESHOLD=context_average`; off unless set): the confidence gate's floor can be each context's (stream's) rolling-average probe confidence instead of a static number. Each stream's EMA is seeded at 0.80 — a reasonable prior, not a starting-at-zero average — and updated once per gated round with that round's mean probe confidence over all of the stream's rows, alpha 0.05 (~40 rounds of memory); `gateStats` takes per-row taus, both ranks run identical updates over identical rounds, and a stream's average resets when its Lane leaves. The observation is the probe confidences (the decision's own input), so the loop stays self-consistent. The literal is strict: case, spacing or a near-miss fails startup. Tests: the parse matrix in `loop.zig`, the per-row-tau `gateStats` and the EMA's seed/convergence in `lanes.zig`; `zig build test` green.
- `zig/patches/0142-confidence-probe.patch` (extends `0140`'s `TF_DS_LOOP_CONFIDENCE_DEBUG` diagnostics; no new setting): per-pass and post-loop confidence diagnostics for the `0138` gate. Every loop pass's core-exit hidden state gets the head and its gathered logits land in a per-pass scratch, so the diagnostics log each pass's min/mean confidence and the per-row curves (`probe_confs`, `post_confs`, `pass0..3_confs`), the replayed round's post-loop confidences with their delta over the probe (`delta_mean`, `rows_up`), and aggregates every 256 rounds (`post_mean`, `delta_mean`, `rows_up`, `pass_means`) — "does looping raise confidence at all, and where does it saturate?" becomes answerable offline. The probe runs on the full-head path alone (a replay round's `fast_head_k` is 0), keeping CUDA graph captures deterministic per key. Tests: the probe's determinism and the diagnostics' formatting in `lanes.zig`/`round.zig`; `zig build test` green.
- `zig/patches/0140-confidence-debug.patch` (`TF_DS_LOOP_CONFIDENCE_DEBUG`; off unless set): per-round diagnostics for the `0138` confidence gate. With the toggle on, rank 0 logs every gated round's row count, minimum row confidence (and its row), mean, threshold and decision (`replay`/`skip`), so gate behaviour can be measured per workload; the production path's cost is unchanged (the row scan stops at the first low row unless the toggle asks for the full scan). Strict parsing (`0`/`1`/`true`/`false`; a typo fails startup), a dead-config warning without the gate, and `conf_debug={}` on the load line. Tests: the parse matrix in `loop.zig` and the `gateStats` decision/min/mean semantics in `lanes.zig`; `zig build test` green.
- `zig/patches/0141-row-confidence-fix.patch` (fixes the `0138` gate's math; no new setting): `rowConfidence` returned `exp(max1 - log(sum))` instead of the top-1 softmax probability — correct only when a row's max logit is 0. Real rows' large positive logits drove confidences to 1e14–1e24 (surfaced by `0140`'s `TF_DS_LOOP_CONFIDENCE_DEBUG` print), so `TF_DS_LOOP=confidence-N` rounds were never replayed. Now returns `1/sum` — the threshold is a real probability floor; regression tests pin p1 = 0.5 for +30 and -30 max logits.
- `zig/patches/0139-loop-mode-rework.patch` (`TF_DS_LOOP` semantics and `TF_DS_LOOP_MODE` names; **breaking for existing settings**): the loop's switches now say what they do. `TF_DS_LOOP` counts extra passes over the baseline instead of total passes — old 2 (2-pass) = new 1, old 3 = new 2, old 4 = new 3 — and parses strictly: an unparseable value, or one above the trained depth, fails startup instead of silently turning the loop off (`0` or unset stays off). `TF_DS_LOOP_MODE`'s names now say what they gate: the effort tiers are `high_or_unset_effort`, `high_effort`, `medium_effort` and `low_effort`, each also as `_thinking_only` (unset effort ranks -1 and qualifies only for the `or_unset` family; none/unknown 0, minimal 1, low 2, medium 3, high 4, xhigh 5, max 6; a tier gate needs the rank at or above the tier); `margin`/`effort_margin` become `low_confidence`/`low_confidence_thinking_only`, naming the requests the `0138` gate serves — every thinking request loops, the effort gate is gone, the confidence gate decides the rounds; `auto`, `effort`, `effort_think`, `think`, `margin` and `effort_margin` are gone and fail startup. The mode string is validated at weight load on both ranks through the shared `lanes.stream.parseLoopMode`; a confidence-gated mode paired with a non-confidence `TF_DS_LOOP` is a startup error, and `TF_DS_LOOP_CONFIDENCE_THRESHOLD` set without the gate warns. Policy batching collapses to two groups (the confidence gate is engine-level, so a confidence policy batches with `always`/`think_only`); the `done` line's `rloop=` field becomes `on|off|think|confidence|confidence_think`. `docs/configuration.md`'s `TF_DS_LOOP` rows say the same. Tests: the mode matrix, the startup cross-checks and the resolver in `chat.zig` and `loop.zig`; `zig build test` green.
- `zig/patches/0138-confidence-gate.patch` (`TF_DS_LOOP=confidence-N`, `TF_DS_LOOP_CONFIDENCE_THRESHOLD`; off unless set): confidence gating on looping rounds, a port of Mikehutu's Track-2A confidence gating (their 0070). `TF_DS_LOOP=confidence-N` (N=1..3) gates a looping round: rank 0 probes the round at T=1, reads every row's top-1 probability, and the decision goes to the follower over a new `confidence_step` frame before either branch runs. A round whose rows are all at or above `TF_DS_LOOP_CONFIDENCE_THRESHOLD` (default 0.9, in (0,1]) skips the extra passes and mirrors the base ring's rows into the pass rings (`Model.mirrorPassRings`), so the next round's passes continue from the same state; any row below the threshold replays the round at full depth over the same rows and absorb set. Gate counters (skips, replays, skip pct) log every 256 gated rounds. Both values are strict: a bad N, or a threshold outside (0,1] or unparseable, refuses the loop at load. Adapted to read the softmax's top-1 probability (`rowConfidence`) instead of the top1-top2 logit margin, to scan every row of the round rather than the committed-open prefix, and to mirror a skipped round's base ring into the pass rings instead of leaving them stale. By **Mike ([Mikehutu](https://github.com/Mikehutu))**.
- Docs (issue #84, second half): a short request that arrives while a long prompt is prefilling waits for the whole pass with the recommended settings, because `PREFILL_INTERLEAVE_MS` gives the pass's breaks only to streams already decoding and a queued request cuts in only between `TF_FILL_CHUNKS` pieces. Measured live on the pair (production settings, a 25-token request 8 s into a cold 196K-token pass with one stream decoding): first token at 118.07 s; with `TF_FILL_CHUNKS=1 TF_FILL_FIRST=1 TF_FILL_CUT_IN=8192 TF_FILL_ROUNDS=32` at 1.06 s, the long pass 127.8 vs 125.9 s, the decoder's share during it 12.7 vs 13.0 chunks/s, steady decode (prose/code, 1 and 4 streams) and agent continuation turns within noise. `scripts/local.sh.example` recommends the four switches, `docs/configuration.md` says why interleave alone does not help a new request, `docs/measurements.md` has the full table (`TF_FILL_ROUNDS` 4/16/32).
- `zig/patches/0137-plain-call-arguments.patch` (fix, always on; input half of issue #21, the gaps `0028` left): a request's own text now stays text in two places `0028` missed. A call's `arguments` sent as JSON text (the OpenAI wire form) were masked as text, but the template writes the values parsed out of that text, so a control token's spelling the client's encoder had escaped — Python's default `json.dumps` writes `<｜User｜>` as `<\uff5cUser\uff5c>`, Go's encoder writes `</think>` as `\u003c/think\u003e` — carried no spelling to mark and reached the model as the role marker, end-of-sentence, DSML or think-close token. And object keys were never masked, so an argument's name or a tool schema's property name spelling a control token became one. Arguments that parse to an object are now masked as that object (exactly what `toolArguments` makes of the text, plus the marks); other arguments stay text and are masked as text; keys are masked in place. A request without such a spelling is not copied and renders byte for byte as before. New test in `zig/src/server/messages.zig` (`zig build test-plain-request-host`), which crashes without the patch. Live on the pair (`/tokenize`): 10 of 10 leak cases gave a control-token id before (escaped arguments for `<｜end▁of▁sentence｜>`, `</think>`, `<｜User｜>`, `｜DSML｜`, `<｜Assistant｜>`; Python-default `json.dumps` arguments; argument and schema property names), 0 after; 5 normal requests (tools + thinking on/off, object arguments, multi-part text) render bit-identical prompt ids.
- Docs (issue #146): `docs/measurements.md` records a live A/B of `TF_DS_T25_DRAFT_CAL=0.05` on this pair with the production settings (sparkDash's decode bench, 400 tokens, median of 3 waves, one fresh launch per arm): the image before `zig/patches/0134` reproduced the reported stall — prose x2 67.47 tok/s with 12 drafted / 0 accepted, prose x4 101.04 (16 / 0), code x4 97.15 — against 108.85, 142.09 and 154.13 with `0134` and 105.78, 143.67 and 153.52 with the variable unset; replies identical. With the fix `w=0.05` is within noise of unset, so the recipe keeps it unset.
- `start.sh` (issue #143, request 2): a preflight check of the kernel's watermarks on both Sparks. A `vm.min_free_kbytes` (or `vm.watermark_scale_factor`) raised for another recipe makes `MemAvailable` read several GiB short, so the default 12.2 GiB reserve will not load on a Spark with plenty of free memory and memguard kills a healthy rank; until now nothing said why. `scripts/memavail.sh` `mem_watermarks` sums the zones' high and low watermarks from `/proc/zoneinfo` (with the two sysctls and the kernel's stock `min_free_kbytes` for that much memory), and `start.sh` warns for each Spark where the high watermarks hold back `WATERMARK_WARN_GIB` (default 1 GiB; stock on a Spark ~0.3 GiB, a 5 GiB `min_free_kbytes` ~7.5 GiB), naming the value, the shortfall, `sudo sysctl -w vm.min_free_kbytes=<stock>` and the `/etc/sysctl.d/` trap; a `MIN_AVAIL_GIB` refusal or low-headroom warning on that Spark names it as well. A warning, not a refusal, and read-only (`DRY_RUN=1` runs it too). Tests: `scripts/port_test.sh` (synthetic `/proc` for a stock Spark, #143's 5 GiB, a raised `watermark_scale_factor`, CRLF, unreadable files) and `scripts/test_scripts.py` `Watermarks` (either Spark raised, stock silent, `WATERMARK_WARN_GIB=0`, dry run, the refusal's note). Requested by **[drewid74](https://github.com/drewid74)**.
- `zig/patches/0133-keep-cancelled-prefill.patch` (fix, on by default; `TF_DS_KEEP_CANCELLED=0` turns it off; half 1 of issue #84): a prompt pass whose client left mid-prefill now keeps the state it stands at. Until now a client timeout during a long prefill (`reason=client-left`) threw the work away — the pass stopped at its next chunk with `error.Cancelled` and kept nothing unless that chunk start happened to be a mark's end or its last resume point — so the identical retry prefilled from 0 again and a tool with a fixed timeout shorter than the pass could never finish (kutovoy's 736K-token R8: aborted at 300 s, retry `cached=0` 362.7 s). The pass now calls the prompt cache's mark hook at the 2,048-row resume point it stopped at before it returns, so the retry resumes there, and every retry that times out again keeps its further progress. Nothing is kept for a pass a broken or aborted pair or the host's close stopped. A unit test drives `prefillPart` through a cancel (fails without the fix). Measured on the 2-Spark pair (production local.sh, 168f10d + this patch): a cold 82,688-token prompt whose client timed out at 20 s (`reason=client-left`), then the identical retry — off (main): `resumed at 0`, `cached_tokens` 0, 27.0 s; on: `resumed at 65536`, `cached_tokens` 65,536, 6.5 s.
- `zig/patches/0132-evict-due-order.patch` (fix, on by default; `TF_DS_EVICT_ORDER=oldest` restores the old order; issue #27): kept prompt states give their room by due return, not oldest first. An agent's main conversation sits idle while its subagents run, so its kept state was always the oldest and went first: after every batch of subagents it read its whole history again (rank 0: `goes stale: a placement needed its room (oldest first)`), while the finished subagents' states stayed. Each kept state now carries its conversation's due return — its last pass plus the longest idle gap after which that conversation came back before — and a placement takes the state furthest past it first (the oldest of a tie), on the unsharded lanes and on the shard planner (`KV_SHARD=1`), including the two placements that took a state out of order (a source growing in place over its tail; a hit copied within its part where resuming in place or carrying would take only states due earlier). Workload tests (a main conversation resumed after each of 8 batches of 12 subagents): main state lost 7/7 -> 1/7 (its first return, before its gap is known) on both paths; rows read again 354 -> 7 x 32K unsharded, 5,603,328 -> 491,520 sharded. Reported in [issue #27](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/27).
- `zig/patches/0131-cache-entry-ref.patch` (fix, always on; #36): a rank-0 segfault in `lane_host.zig` `reported` (from `kept` or `serviceLoop`, prompt cache at its budget). A job kept a pointer to the prompt-cache entry it resumed until its pass reported; with `TF_FILL_CHUNKS` a cut-in between the pass's pieces could evict and free that entry first, and the report then read freed memory. The job now holds the entry by a store serial and position (`pc.Ref`) and reports through `Store.resumedRef`, which counts the outcome even when the entry is gone. A new host test (guard-page allocator) crashed with the issue's exact stack on the old code in 15 of 15 runs and passes 30 of 30 with the fix; `zig build test-cache-entry-ref`. Reported by **de-flandres** and **leo123-tto** ([#36](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/36)).
- `zig/patches/0134-draft-cal-first-round-weight.patch` (fix; only has an effect with `TF_DS_T25_DRAFT_CAL=w`): a cold stream's first calibrated verify now folds into the chances' own prediction at weight `w` (`cal_kept = (1 - w) * expected + w * realised`) instead of replacing it, so one opening verify that keeps 0 drafts no longer pins `cal` at the 0.2 floor — where 2-4 streams sharing a round were granted no head drafts again and drafting stopped for the whole reply (prose x4 on a GB10 pair: 4 drafted / 0 accepted per 1,600-token wave, aggregate decode 156.2 -> 114.1 tok/s). With the fix the reporter measured prose x4 at 192.86 tok/s (vs 141.29 with `0050` as is, 211.87 unset) and x1 unchanged; an engine replay test on the fake target reproduces the stall before the fix and drafts as calibration off does after. Fix A of [issue #146](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/146) by **Giorgio De Trane ([Gdetrane](https://github.com/Gdetrane))**.
- `zig/patches/0136-multipart-text-join.patch` (fix, always on): a message's content list of text parts is joined with a blank line on the text path too, as the image path already joined it. A request with a picture anywhere rendered every multi-part text message with `"\n\n"` between its parts while text-only requests concatenated them, so the first picture turn of a client that sends a message as several text parts (omp's first user message is two) diverged right after the system prompt and resumed at 0 instead of from the previous turn's kept state: a cold pass of the whole history (issue [#16](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/16), diagnosis by **marknx**). `"\n\n"` matches the model's reference `encoding.py`, which runs `process_image_messages` on every message. Histories that already hold multi-part text messages miss their kept state once after the change. The `/tokenize` and Anthropic routes share the text path.
- Docs (issues #50, #143, #120): `docs/requirements.md` and the README require `kho=off` on both Sparks' kernel command line (NVIDIA's `nvidia-spark-grub-kho`) — the fix for NCCL's RoCE `ibv_reg_mr_iova2 ... Cannot allocate memory` on kernel 7.0.0-1019-nvidia, where `NCCL_IB_DISABLE=1` was only a slower workaround (thanks @d4rkdpg). `docs/memory-and-safety.md` describes how a raised `vm.min_free_kbytes` makes `MemAvailable` read several GiB short, so the engine's 12.2 GiB reserve refuses to load and memguard kills a rank, why lowering the reserve is the wrong fix, and how to check and reset the sysctl (also as a comment beside a commented `TENSORFOLD_MEMORY_RESERVE_GIB` line in `scripts/local.sh.example`; thanks @drewid74); what the KV pool's admission counts (live streams only; kept states give their room oldest first, a request that does not fit waits rather than being refused), what `kv_cache_usage_ratio` and the `kv_pool_*` / `kv_shard_part_*` gauges measure, and the units of the rank-0 compaction flags (`--compact-at` a fraction of `CONTEXT` or `auto`, `--compact-keep` tokens, `--compact-memory` a folder). The admission alignment is 4,096 rows since `0106`, not 2,048 (thanks @plyldavid-maker).
- `zig/patches/0135-think-split-close-token.patch` (fix, always on; output half of issue #21, a port of upstream ashhart/TensorFold `23b943cb5` + `cf6541ade` by @ashhart): a thinking reply's reasoning now ends at the model's own `</think>` token instead of the first `</think>` spelled in the decoded text. Before, a reply whose reasoning quoted the tag (`<think>hello</think> world`, a file about chat templates) was split at the quote: the rest of the reasoning landed in `content`. The split now reads the close token's position from the reply's token ids (whole reply and stream), counting decoder separators before it; a tokenizer without a one-token close marker keeps the text split. New `zig/src/server/think_split_test.zig` (`zig build test-thinking-split-host`) drives the real chat route; 4 of its 5 cases fail without the patch.
- `zig/patches/0130-fused-dspark-conf.patch` (`TF_DS_FUSED_CONF=1`; off by default): the draft confidence becomes one fused kernel (`tf_ds_dspark_conf_kernel`: gather + bf16->fp32 convert + fp32-accumulate dot in a single launch, replacing the copyRows + two `toF32` + two gather chain) and the drafter's head matmul runs compactly on `N * steps` rows (`tf_ds_compact_rows_bf16_kernel` gathers the step rows into a dense block) instead of `N * chunk_rows`. This fork's `round_ms`/`draft_ms` timing tables are kept. Not bit-identical: the fused kernel accumulates in a different order than cuBLAS `xv` (a last-ulp confidence difference; the confidence only scales the draft survival calibration prior — the drafted tokens come from the Markov chain, and greedy output is unaffected), and the compact head matmul may tile differently (rare last-ulp logit differences). Port of patch 0077 of **wufeng3689-star**'s [PR #152](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/152) (closed, unmerged). By **wufeng3689-star ([wufeng3689-star](https://github.com/wufeng3689-star))**.
- `zig/patches/0129-fast-head.patch` (`TF_DS_FAST_HEAD=1`; off by default): the decode head transport in TP2. Each rank packs its half-vocab top-`k_pack` logits on the device (`tf_ds_local_topk_pack_f32_kernel`, rank-sorted, sentinel-free pairs) and gathers those instead of the full-vocab FP32 logits — ~1 MiB per rank per round less DtoH. The host merges both ranks' lists with `sampling.mergeRankTopK` (value desc, id asc). Greedy argmax is exact: the merged top-1 is the global top-1 with the same tie-break the host scan used. Sampled rows draw from the merged candidates exactly as the 0123 GPU top-K path draws from its candidates: `choose` consumes exactly the top `top_k` candidates — the extra `margin` rows 0123 reads never affect its decision — so the merged `k_pack` list feeds byte-identical draws in the same order, and top_p/min_p exactness follows 0123's candidate-set argument; a `head_fallback` frame (kind 15) restores the full logits when the merge cannot build a candidate list (a NaN, or more than 256 ties at the k-th value). The fast-head decision rides the `.verify` frame's round-loop byte, so both ranks always agree. Port of patch 0077 of **wufeng3689-star**'s [PR #152](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/152) (closed, unmerged). By **wufeng3689-star ([wufeng3689-star](https://github.com/wufeng3689-star))**.
- `zig/patches/0128-graph-mode-key-stretch.patch` (performance, always on; only has an effect with `TF_DS_LOOP>1`): the decode graphs are keyed per `(smode, loop flag)`. Under `LOOP_MODE=effort_think` a stream's `rd.loop_on` is true for the whole turn whenever the policy wants the loop (thinking at high effort), including the layers outside the loop core `[core_start, core_end)` where the layer sequence is identical to T=1: those rows reused the T>=2 graph needlessly, and rows that did not stretch shared a graph key with rows that did. The key's loop bit now says whether this round's layers are inside the core (`li <= core_start and core_end <= end`), so outside the core the graphs dedup with T=1's regardless of the stream's policy. Bit-identical output: the two graphs ran the same layer sequence for these rows either way. Port of patch 0075 of **wufeng3689-star**'s [PR #152](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/152) (closed, unmerged). By **wufeng3689-star ([wufeng3689-star](https://github.com/wufeng3689-star))**.
- `zig/patches/0127-moe-drop-shared-slot.patch` (performance, always on; only has an effect with `TF_DS_LOOP>1` on LoRA layers): on a LoRA layer the shared expert's EXL3 weights are folded into the LoRA delta, but the decode path only zeroed the shared slot's weights and let the grouped kernels still read and compute that slot: ~102 MiB of shared weights per layer per step, multiplied by the loop's passes. `tf_ds_drop_slot_kernel` sets the slot's `pick = -1` and `wts = 0.0`, and `exl3_experts` grows `decodeOpt`/`decodeLaunchesOpt` with a `store_y` flag — with it false, `decode_prep`, `gate_up`, `down` and the combine loop skip a slot whose pick is negative without loading `sc.y`. `moe()` (decode) and `moeLoop` (prefill, window path) drop the slot on looped LoRA layers; the non-window prefill and the 2D path keep `zeroSlotWt`. Bit-identical: a dropped slot has weight 0.0 and pick -1, which contributed zero to the combine either way. Adapted: this fork's `decode()` carries an extra `places` parameter upstream's `decodeOpt` does not, so the signatures are merged (`decode` delegates with `store_y=true`). Port of patch 0074 of **wufeng3689-star**'s [PR #152](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/152) (closed, unmerged). By **wufeng3689-star ([wufeng3689-star](https://github.com/wufeng3689-star))**.
- `zig/patches/0126-loop-agnostic-snap-reuse.patch` (performance, always on; only has an effect with `TF_DS_LOOP>1`): a kept snapshot below the bounded replay's cut is bit-identical across T=1 and T>=2 — the cut at `layers/2` stops pre-replay chunks strictly before the loop core, so on those chunks the core layers and the pass rings never execute, and a resumed replay tail rebuilds `[replay, len)` fresh. `Model.loopAgnosticSnap()` names that condition (loop off, or bounded replay on with `core_start` past `layers/2`) and both reuse gates admit such a snapshot whatever the stream's loop policy says, keeping this fork's extra fill-tier check. Under `LOOP_MODE=effort_think` a conversation that thinks at high effort (T>=2) keeps states stamped `loop_on` true, and the next turn at low effort (T=1) wanted the loop off: the mismatch refused the kept state and re-prefilled the whole conversation. The spill layout is unchanged — our pass rings are extra ring layers in the layout, so layout and digest already agree across policies; upstream's lean-snap and new spill plane kind are not ported. Port of patch 0074 of **wufeng3689-star**'s [PR #152](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/152) (closed, unmerged). By **wufeng3689-star ([wufeng3689-star](https://github.com/wufeng3689-star))**.
- `zig/patches/0125-rank-identity-loop-fingerprint.patch` (fix, always on; only changes the identity when `TF_DS_LOOP>1`): the loop's switches — depth, core range, omega, cd_ref, the LoRA precision, replay and zero — and the adapter tree's digest join the rank identity's feature string, which is hashed into the spill namespace. Until now a kept state's loop configuration was not part of its identity, so two configurations whose loops differ could share a digest and resume each other's states. The bytes are appended only when `loop_depth > 1`, so a T=1 run reads the identity it always did; `fbuf` grows 256 -> 512. Adapted to this fork's inverse `lora_bf16` knob (upstream's `fp32_lora` is its negation). Port of patch 0074 of **wufeng3689-star**'s [PR #152](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/152) (closed, unmerged). By **wufeng3689-star ([wufeng3689-star](https://github.com/wufeng3689-star))**.
- `zig/patches/0124-dynamic-yarn.patch` (`DYNAMIC_YARN=1` / `TF_DS_DYNAMIC_YARN=1`; off by default): dynamic YaRN for the compressed layers. Each conversation takes the smallest power-of-two YaRN factor whose `factor * 65,536` covers its prompt plus `TF_DS_DYNAMIC_YARN_RESERVE` (16,384), up to the checkpoint's static 16, and keeps it for life. Tier 16 is the kit's table byte for byte; smaller factors get their own table regions built at start. Kept states and spill points are isolated per tier. Off: bit-identical. Measured on two DGX Sparks (TF_DS_LOOP off): with the reserve forcing tier 16 the patch is bit-identical to off on all 39 `tools/exact.py` cases, decode 58.2 tok/s and 4 streams 119.0 tok/s (off: 57.3 / 116.7), prefill unchanged (32K 3,273 vs 3,294 tok/s); dynamic needles 15/15 at 8K-400K and depths 0.1/0.5/0.9; `tools/yarn_eval.py` (new) static 121/130 vs dynamic 123/130 (multi-key retrieval 80/80 both, variable tracking 2/10 vs 4/10, short answers 39/40 both); tables +336 MiB a GPU.
- `zig/patches/0123-gpu-top-candidates.patch` (optimization, always on for non-greedy `top_k > 0`, thanks @T3pp31): a sampled row needs its top `top_k + margin` candidates, and until now the round copied all `R * vocab` FP32 logits to the host and scanned them there; `tf_ds_top_candidates_kernel` ranks each row by a radix histogram over the float bits (order-preserving, `-0.0 == +0.0`) and copies only `R * count` (value, id) pairs, ~6-12 KiB. Bit-identical, including NaN and ties: a row with a NaN or more than 256 ties at the k-th value sets a fallback flag and the host reads the full logits as before. Adapted to this fork's `lanes.zig` verifyFn, which routes draws through a local `path` enum (0094). Measured on a 2-Spark TP2 GB10 at `KV_SHARD=1`: sampled single-stream 98.1 -> 99.4 tok/s (+1.5%), four streams 113.3 -> 116.0 (+2.5%), greedy trio bit-identical.
- `zig/patches/0121-edge-case-tests-2.patch` (test, always on): edge cases for the six patches before the previous test round. `0110`: every `TF_DS_LOOP_MODE` value (`always`/unset, `auto`, `effort`, `think`, `effort_think`, `margin`, `effort_margin`) plus an unknown, empty and case variant, the label's fallback, a batch whose streams disagree and a closed think block rejoining the fast group, and the kept snapshot's loop flag gating `placeParts` reuse. `0111`: a sticky fault that a later success cannot clear and only the last release reopens, a named `GraphNotPermitted` refusal that leaves the context healthy and bypasses the health check, one atomic health read per admission and per status, and `cuda/root.zig` now registering `graph`'s tests, which were never reachable. `0112`: `TF_DS_LORA_BF16` is inverted against the knob's name — unset, `0`, empty and any other value select fp32, exactly `1` or `true` select bf16 — and rank agreement is convention only. `0100`/`0101`: the flags are exactly `1`, a number falls back, on unless `TF_DS_MOE_PREFILL_FP8=0`, `PROFILE=1` runs both paths, the first two calls self-check and a passed check ends the countdown, the plan gate refuses out-of-bounds rows/slots/stride/dims/width/experts/K, and the disarmed path takes no plan; `TF_DS_LINEAR_FP8` is read once per process and disarms on a failed check. `0103`: a second prefill plans the same cuts and a prompt with no shared prefix shares none. `0104`: only `1` turns regions on, the row block is 2048, a group aliases to its largest member and more than 32 members are refused. `0108`: `/lanes` reports nothing on an idle host, a prefill lane's progress and a finished request in the recent ring, and a request without a valid key is refused. Validation: `zig build test` on the pin + `0001..0120` + this patch is 33/33 steps and 888/888 tests.
- `zig/patches/0120-edge-case-tests.patch` (test + fix, always on): edge-case tests for the six engine patches and the server suites, written from the changed branches rather than the happy path — `0113`'s one-node chain, empty context and tie; `0114`'s version one below the floor and a control byte in `TF_NCCL_LIB`; `0115`'s save and reserve exactly filling the budget; `0116`'s signed zero, denormal, both rounding ties, infinities and largest finite at each site; `0117`'s unoffered name in both dialects and a case-insensitive qualified match; `0118`'s wrapping section header, symbol extent, string offset and stride, a zero-width trellis, and a vocabulary id `maxInt(u32)-1` (passes) against `u64` max (refuses); and `0119`'s server cases — a character split across rounds, a genuine U+FFFD, a partial think opener, a partial closer, an unclosed call block, a stop ending mid-character, `max_tokens` on a character boundary, a cut tail dropped rather than replaced, hold mode's prose-role-call release, SSE framing, an empty call streaming `{}` and arguments split mid-string. The reader tests found a real defect: `elf.zig`'s `next()` advanced a symbol's offset with a plain add, so a crafted `sh_entsize` panicked in Debug with an integer overflow; it saturates now, as `place()` and the loop condition already did. Validation: `zig build test` on the pin + `0001..0119` + this patch is 33/33 steps and 922/922 tests (two pre-existing timing flakes, `lane_host`'s prefill interleave and `spill_tier`'s owner-sharded bind, pass on re-run and touch no code here).
- `zig/patches/0119-server-suite-in-build.patch` (test + fix, always on): the whole server module now runs under `zig build test`, so the DSML stream and hold suites (`dsml_stream_test.zig`, `dsml_hold_test.zig`) are part of the default step — `0117`'s filtered root left them out, and wired whole they report 37 failures and one crash on the pristine pin too, so they predate this series. Two of those failures are defects a client sees, and both are fixed: a content delta could end in the middle of a UTF-8 character (a resume, or a hidden DSML block's cut), so the chunk's JSON could not be encoded — `chat.zig` now holds the delta's last bytes until the next round cuts from the same place; and a reply stopped by `max_tokens` mid-rune ended with a replacement character — the finished text is now decoded with `Text.decodeStreaming` and the incomplete tail is dropped. `reply_text.zig`'s `Incremental` returns to the pre-`0105` form (tokens/prefix/read, prefix-context decode, only completed characters emitted), because `0105`'s held-bytes rewrite is what broke the DSML suites' event-for-event parity, while `0105`'s `decode_streaming` seam and `tokenizer.unicode.appendLossyStreaming` stay, and the test fixtures gain the seam hook so a character cut across windows is held there too. Validation: `zig build test` on the pin + `0001..0118` + this patch is 33/33 steps and 200/200 server tests. By **Sean Lin ([seanlinmt](https://github.com/seanlinmt))** for `0105`'s seam, and this fork for the decoder and the wiring.
- `zig/patches/0118-reader-size-bounds.patch` (fix, always on): a reader's arithmetic on sizes taken from a file cannot wrap. `core/tokenizer/model.zig` cast a vocabulary id to `u32`, which accepted `maxInt(u32)` — an id whose dense table length is past a `u32` — so it is now refused with the rest (`error.InvalidTokenizer`). `families/dsv41/checkpoint.zig`'s `describe()` multiplied a slice's shape taken from a key's range (and, for a plain tensor, from the safetensors header) without a bound: a wrap made the byte count small, passed `read()`'s length check and then copied the whole tensor into the short slice; the product now refuses with `error.BadSize`. `families/dsv41/elf.zig` read a cubin's section header offsets, index, stride and symbol extents straight from the file: a wrap moved a header inside the buffer or ended a symbol table early; `place()` now bounds `base + index * stride` before use and `next()` uses saturating adds, both answering `null` as a bad ELF already does. Tests: a vocabulary id of `maxInt(u32)` refuses (the tokenizer module had no test root, so a filtered step is added), a key range whose product wraps refuses `error.BadSize`, and a section header at `maxInt(u64) - 32` refuses. Port of ashhart's TensorFold `65b07ad38` ("fix: sizes read from a file are checked before their arithmetic can wrap") for the one reader both trees share, plus this fork's own loaders that commit did not cover; laudney's `a2cd0f583` ("refuse a rank or world past the family before admission") has no counterpart here — the native CLI refuses `--tp` and `--rank` outright ("not served by the native engine yet") and the world it does read, `TF_TP_WORLD`, is refused at `native.zig:214` (only 2 and 4) before anything loads or links. By **ashhart ([ashhart](https://github.com/ashhart))** for the upstream audit.
- `zig/patches/0117-tool-name-qualification.patch` (test, always on): a tool call keeps its qualified name, so two namespaces' same bare name stay distinct. The DSML parse of a call to `beta.run` among the offered `alpha.run` and `beta.run` answers with the offered spelling; the new test runs under `zig build test` through a filtered server test root. Audit of ashhart's TensorFold `c59c1f918` ("fix(deepseek): retain qualified tool names and namespace descriptions"): this fork never reduced a name to its bare function — `tool_specs.toolName` returns the offered `function.name`/`name`, `tool_parse` accepts `.` and `:` inside a name and matches it case-insensitively against the offered set, and `tool_params.schemas` keys its map by the same lowercased full name — so the collision the upstream fix removed never existed here; what was missing was a test. `ee0476a72`'s server-side prompt renderer has no counterpart either: prompts render through the tokenizer's chat template. Wired whole, the server's own stream suites report 37 failures and one crash that predate this work, so only this test is in the default step. By **ashhart ([ashhart](https://github.com/ashhart))** for the upstream audit.
- `zig/patches/0116-bf16-nan-rounding.patch` (fix, always on): every host bf16 copy this fork still spells out classifies NaN first — the top half with the quiet bit set, sign kept — before its round-to-nearest-even add. A NaN's exponent is all ones, so the add can carry into the sign bit: with a plain `+` the inputs `0xffff8000..0xffffffff` overflow u32 and a Debug or ReleaseSafe build panics, and with `+%` they wrap so `0xffffffff` rounds to `0x0000` (+0.0), turning a NaN into zero. Patched sites: `core/affine_mm.zig`'s `bf16` (the affine Metal matmul's bf16 stores), `families/dsv41/picture.zig`'s `bf16` (vision preprocessing), `families/flashnext/pack.zig`'s `f32ToBf16` (checkpoint packing) and `families/glm/attn_check.zig`'s `bf16` (the attention check's host oracle). Already safe, left alone: `dsv41/engram.zig` (c10's canonical `0x7fc0`), `dsv41/loop.zig`'s `f32ToBf16Bits` and `fabric/collective.zig`'s `toBf16` (sign-preserving quiet NaN). Each patched copy pins `0x7f800001`, `0xff800001`, `0xffff8000` and `0xffffffff` staying NaN with their sign, `+Inf` and fp32's most negative value still rounding to `0x7f80`/`0xff80`, and a finite value rounding as before. Port of Jürgen Schmied's TensorFold `4c75dce05` ("core: seven host bf16 copies with a plain + round as bits(), negative NaNs no longer overflow"); upstream's other copies are in families this fork does not carry (gemma4, lfm2, step5, flashnext vision, xpu, vit). By **Jürgen Schmied ([jschmied](https://github.com/jschmied))**.
- `zig/patches/0115-cache-futile-eviction.patch` (fix, always on): a keep or a reserve the restores in flight leave no room for now refuses before evicting. `restoring_bytes + bytes > budget` in `keepWith` and `restoring_bytes + need > budget` in `reserve` cannot be made by evicting every state, so both refuse up front; before, `keepWith` evicted every state it could and only then refused, and `reserve` returned after the last victim — a restore in flight cost the cache its whole contents for a save that then failed. A pooled family's `reuses` escape still takes spare storage, and the now-dead post-loop refusal in `keepWith` is gone. Tests: a refused keep leaves the entries and the eviction count alone and succeeds once the restore lands; a refused reserve evicts nothing and evicts normally once the restore lands. Port of ashhart's TensorFold `9c4150079` ("Refuse futile prompt-cache eviction before spending promised room"); the promise ledger that commit also adds has no counterpart in this fork. By **ashhart ([ashhart](https://github.com/ashhart))**.
- `zig/patches/0114-nccl-version-floor.patch` (`TF_NCCL_LIB`; empty keeps `libnccl.so.2`): the loaded NCCL must be 2.30.0 or newer. The tensor-parallel ranks check the version right after opening the library and refuse with `error.NcclVersion` before a communicator or unique id is made — 2.28.9 can deadlock during startup window-cost timing — and the log names the loaded version and the floor. `TF_NCCL_LIB` picks the library by the loader's rule: a path is kept as written, unset/empty/blank keep `libnccl.so.2`, and a control byte is `error.BadSetting`. The fork's image ships NCCL 2.32.3, so nothing changes there; the check is what refuses a host's older library. Tests cover the four version cases and the path rule, and `root.zig`'s test block now imports `nccl`. Ports of ashhart's TensorFold `59dfeeb0b` and vdalesandro's `b357d5963`, adapted to this fork's lean `nccl.zig` (no TP config module, no gradient-serving fixture). By **ashhart ([ashhart](https://github.com/ashhart))** and **vdalesandro ([vdalesandro](https://github.com/vdalesandro))**.
- `zig/patches/0113-suffixlookup-flat-chain.patch` (always on): the drafter's `SuffixLookup` now keeps a chain per n-gram — the newest position in `head`, every position one `prev` link back to the previous position of the same n-gram — instead of a per-n-gram list of positions read backwards, so a lookup walks newest-first without fetching a list. `Params.max_scan` bounds the earlier positions one lookup compares (0: all; the test pins the early stop) and `Params.chain` keeps the list index as a test-only reference. Both indexes propose the same continuations in the same order with the same match length, so replies are unchanged; the added test compares them over 3,000 tokens ask by ask. Adapted to this fork's single-buffer lookup (no codec/prompt_len/joined planes). Port of Jamie Matthew van der Pijll's TensorFold `f358d377b` ("SuffixLookup: flat chain index"). By **Jamie Matthew van der Pijll ([jmpijll](https://github.com/jmpijll))**.
- `zig/patches/0112-dsv41-lora-bf16.patch` (`TF_DS_LORA_BF16=1`; off by default; only has an effect with `TF_DS_LOOP>1`): the loop adapter's LoRA through fused BF16 Tensor-Core GEMMs. The adapter's A operands upload once in BF16 fused with their sibling (`[wq_a|wkv_a]`, `[w1_a|w3_a]` stacked at load), so two LoRA adds become one `gemmBf16` (CUDA_R_16BF, FP32 compute) straight off the row block with no fp32 conversion buffers; B uploads pre-scale by `lora_scale`; `wo_a` runs a new `cublasGemmStridedBatchedEx` binding over the per-group shard; a second adapter key's buffers take the fused path too. Off: the fp32 reference, bit-exact. On: not bit-identical (BF16 operand rounding against the fp32 upconvert) — upstream's r5a recipe runs this path by default, so the loop eval receipts (r13, lcb53) were made on it. Port of Mikehutu's 0073, adapted to this fork's 0095 tree (the `coda_has` layer mask, the two-key `loadAdapterPart`, the `sliceRun` restructure). By **Mike ([Mikehutu](https://github.com/Mikehutu)**).
- `zig/patches/0111-cuda-context-health.patch` (always on): a sticky CUDA context fault (illegal address etc.) is now reported through serving readiness instead of being served through. The driver's `check()` only logged the failed result, so after such a fault the engine kept taking work on a context that could no longer execute it, silently returning garbage — `0109` documented exactly such an incident. A new `zig/src/cuda/context_health.zig` records each retained context's first sticky fault (codes 214, 700, 702, 709, 710, 714-719); failed results publish against the calling thread's current context before they log or clean up, the failing call returns `error.CudaContextLost`, and a later successful query cannot clear the record. While a fault is recorded `/health` answers 503 `unavailable`, lane admission refuses with `error.Closed`, and dsv41 lists the fault as restart-worthy for the pair (no drain: the context is poisoned for both ranks). A graph-capture policy refusal (800) gets its own named `error.GraphNotPermitted`. No fault: one atomic read per admission and per status, unchanged behavior. Port of ashhart's TensorFold commit 4676af66a, adapted to this fork's lane host (no separate readiness module; the record reaches `/health` and admission through `api.HealthSource` and `Status.healthy`). By **ashhart ([ashhart](https://github.com/ashhart))**.
- `zig/patches/0110-dsv41-adaptive-loop.patch` (`TF_DS_LOOP_MODE`; only has an effect with `TF_DS_LOOP>1`): per-request adaptive loop gating, a port of Mikehutu's adaptive-loop patch (their 0070). The 0095 loop applied T=2 to every token, answer text included — the adapter loops while the model reasons, and looping the answer makes it over-reason: on the r13 eval one problem streamed 117K chars without closing its think block and another ran to the token cap (10/13 where the upstream loop repo reports 12/13). `TF_DS_LOOP_MODE` resolves each request's policy server-side: `always` (unset: current behavior), `auto`, `effort` (on only when thinking at high/xhigh/max effort), `think` (only while the think block is open), `effort_think` (both — loop during the think block, off for the answer: the r5a recipe); `margin`/`effort_margin` degrade to always here (Track-2A margin passes are not part of the port). Policies batch apart in the engine (a round loops only when every stream in it wants the loop), the decode graph keys the flag so looped and unlooped rows never share a captured graph, and a kept snapshot records the flag it was built with — resuming across it re-prefills. `TF_DS_LOOP_REPLAY` now defaults to bounded replay (`"0"` opts back into the whole prefill), and under bounded replay a prefill chunk strictly before the replay window ends after the depth passes (encoder-only). The `done` log line gains `rloop=on|off|think|margin`. By **Mike ([Mikehutu](https://github.com/Mikehutu))**, adapted to this fork's lanes here.
- `zig/patches/0109-loop-absorb-tail.patch` (always on; only has an effect with `TF_DS_LOOP>1` and prompts over ~144 tokens): fixes 0095's recurrent-loop prefill, which copied each chunk's full drafter tap rows into the slot's `dr.at` buffer, sized for the rings' 144 rows (window + ring_extra): a 16k-token prompt died with `cuMemcpyHtoDAsync: CUDA_ERROR_ILLEGAL_ADDRESS (700)` and the sticky error failed every later request until the container restarted. Stock never overran because the served bounded replay cut every chunk but the last as encoder-only before the tail, and the last chunk cut to exactly the window's 128 rows; the loop mode (replay 0 unless `TF_DS_LOOP_REPLAY=1`) never cuts, so chunks up to 4,096 rows wrote up to ~126 MB into the ~4.4 MB buffer. The tail now copies and absorbs the chunk's last `min(ch.n, window + ring_extra)` rows — stock's tail chunks are already within that, so its copy and absorb see the same rows and positions (bit-identical), and the loop's absorb gets the chunk's last ring rows with unchanged positions and `pool.absorbed` bookkeeping. Found while benchmarking 0095 on the 2x DGX Spark pair; no external author.
- `zig/patches/0106-mt-long-context-prefill.patch` (`TF_DS_PASS_ROWS`/`TF_DS_PASS_FROM`; unset: 4,096-row passes above position 8,192): a prompt pass runs up to 4,096 rows above position 8,192 on the 2,048-row resume grid, with the gate/indexer fp32 GEMMs split at 2,048 rows, host row tables for passes up to 8,192, the Engram read-ahead sized by the next pass, and a stepped pass running on while nothing else waits. Every kept state lands on the resume grid at any setting, so replies are bit-identical whatever the pass size; the first boot after this patch re-provisions spill state onto the resume grid. The author measured 93,335-token prompts 2,136 -> 2,355 tok/s (+10%) and 128K 2,428 -> 2,547 (+5%) on a 2x GB10 pair. Port of MykhailoTamarin's `0073-long-context-prefill.patch` (develop, 06fc140c0), their `TF_DS_PROMPT_ALIAS` hunks dropped (this fork carries `0104`) and the lane/fill/spill/pcache hunks re-anchored by hand onto this fork's `0069`/`0097` rewrites; the KV_SHARD window test's expectation rebased to whole resume blocks. By **MykhailoTamarin ([MykhailoTamarin](https://github.com/MykhailoTamarin))**.
- `zig/patches/0107-kv-fetch-reuse.patch` (`TF_DS_KV_FETCH_REUSE=1`; off by default): decode fetch layers pack and exchange the picked KV rows once per run of layers reading the same KV source through the same selection with the same kk — the served checkpoint's 38 compressed layers form eight such runs, so a round's 38 per-layer gathers collapse to eight. The key resets each round and both ranks run the same layers, so both skip the same exchanges. The author's production note: -1.7% decode rounds, bit-identical. Unset: the reference schedule, bit-identical. Port of volfco's `0259-dsv41-tf-ds-kv-fetch-reuse-off-by-default-fetch.patch` (commit ce502f3ed; their series over the BertholomusAI engine at c3b3859952fd); one hunk re-anchored by hand after this fork's `0069`/`0070-0072` round.zig rewrites. By **colum ([volfco](https://github.com/volfco))**.
- `zig/patches/0108-request-lanes-snapshot.patch` (always on; the route is API-key gated like `/metrics`): `GET /lanes` answers a plain-JSON snapshot of the lane host — every live request's phase (waiting/prefill/decode), pool slot, prompt tokens seen cached, prompt progress and delivered count, plus the last 16 finished requests' token counts, finish reason and a truncated echo of the reply's first line. All host-side scheduler state: no device synchronization and no clock read on the engine thread, so reading it is safe under load. Port of HelloTianxu's `0068-request-lanes-snapshot.patch`; `deliver`/`finish` re-anchored to this fork's step-ahead queueing, publishing recent rows under the same lock that removes a job from admitted. By **ztx ([HelloTianxu](https://github.com/HelloTianxu))**.
- `zig/patches/0101-linear-fp8.patch` (`TF_DS_LINEAR_FP8=1`; off by default): FP8 E4M3 prompt GEMMs for dsv41's five MLA linear projections, via `zig/kernels/cuda/dense_fp8.cu` (ExLlamaV3-derived, MIT) and `0100`'s self-check/disarm (self-check cos 0.999846 / rms 1.755e-2 against bf16; not bit-identical; the mix projections stay out of scope). The author measured +7.2/+5.5/+3.6/+2.5% prefill at 8K/32K/64K/128K prompts (2688/2918/2943/2688 -> 2882/3078/3050/2754 tok/s), decode flat. Port of MykhailoTamarin's `0079-linear-fp8.patch`, their prompt.zig hunk re-anchored to this fork's `ws` initializer here. By **MykhailoTamarin ([MykhailoTamarin](https://github.com/MykhailoTamarin))**.
- `zig/patches/0100-moe-prefill-fp8.patch` (`TF_DS_MOE_PREFILL_FP8`; on by default, `=0` disables): FP8 E4M3 prompt-phase routed-MoE expert GEMMs with ExLlamaV3-derived kernels (MIT). Self-checks the first two calls against bf16 and disarms on failure; not bit-identical (cos 0.9994-0.9996 measured; validate 8/8 and a 194,871-token needle correct on the author's pair). The author measured +21.0/+22.0/+21.7/+19.5% prefill at 8K/32K/64K/128K prompts (2227/2400/2428/2258 -> 2694/2929/2954/2698 tok/s), decode and TTFT flat. Requires `kCbMcg=2` (mul1), which this fork's EXL3 checkpoint uses; a future FP8 branch must support mul1. Port of MykhailoTamarin's `0075-moe-prefill-fp8.patch`. By **MykhailoTamarin ([MykhailoTamarin](https://github.com/MykhailoTamarin))**.
- `scripts/config.sh` `ENGRAM_AIO` default 1 -> 0: Engram reads stay on the paced path by default; `ENGRAM_AIO=1` in `scripts/local.sh` restores the engine's served setting (the recipe had defaulted it on). Adopted from HelloTianxu's port measurements (E-ENGRAM-01, commits 805342c/fd1f811/70a8494, with their 16be5d8 correction of earlier AIO=1-contaminated analyses): `ENGRAM_AIO=0` gave +19.5%/+20.1% cold prefix and dropped GPU idle during prefill from 17.55% to 0.04%, the engram gate phase no longer the bottleneck. Evidence and default by **ztx ([HelloTianxu](https://github.com/HelloTianxu))**.
- `scripts/config.sh` exports MykhailoTamarin's NCCL prefill bundle to both ranks (`NCCL_CROSS_NIC=0`, `NCCL_MAX_NCHANNELS=8`, `NCCL_BUFFSIZE=1048576`, `NCCL_LL128_BUFFSIZE=262144`; each overridable in `scripts/local.sh`): +1.5-1.7% cold prefill on the author's 2x GB10 pair, decode unchanged (adopted 2026-12-02). `NCCL_PROTO` stays unset: `scripts/nodes.sh` refuses `^LL128` and Simple is neutral. By **MykhailoTamarin ([MykhailoTamarin](https://github.com/MykhailoTamarin))**.
- `zig/patches/0102-request-timing-log.patch` (always on): the server's done line ends with each finished request's prefill, TTFT, decode and draft-acceptance figures (`prefill_s`, `ttft_s`, `decode_s`, `s_per_token`, `tok_per_s`, `accept`, `tokens_per_round`), so docker logs show where a request's time went without scraping `/metrics` or the reply's runtime fields; log-only. Port of volfco's `0070-request-timing-log.patch`; the carried patch's internal format-patch header reads "From: MiaAI-Lab" (that work never landed in the upstream recipe repo) while volfco's fork commit 0bef000b4 is authored colum <git@volf.co>. By **colum ([volfco](https://github.com/volfco))**.
- `zig/patches/0103-shared-cuts.patch` (`TF_DS_SHARED_CUTS=1`; off by default): shared-cut discovery probes the render at the system, system+tools and first-user block boundaries (-2048/-512/exact ladders), so fan-out requests that share a system prompt but carry different tool lists — or share a first-user document — match kept state instead of re-prefilling their whole prompt. Off: bit-identical. Port of volfco's `0110-shared-cuts.patch`. By **colum ([volfco](https://github.com/volfco))**.
- `zig/patches/0104-prompt-alias.patch` (`TF_DS_PROMPT_ALIAS=1`; off by default): dsv41's five shared prompt region groups are each taken once at their largest member's bytes and every member points at its start; off = per-member takes, bit-identical. The author measured the arena at 3766 -> 2208 MiB (-1558) with exact IDENTICAL 31/31 (E-ABS-01). Port of HelloTianxu's `0068-prompt-alias-shared-regions.patch`, their ws hunk merged with this fork's `0101` buffers here. By **ztx ([HelloTianxu](https://github.com/HelloTianxu))**.
- `zig/patches/0105-stream-utf8.patch` (always on): streaming decode never splits a multi-byte UTF-8 character across SSE chunks — the tokenizer buffers trailing incomplete sequences and emits only complete ones, `model_text`/`hf_text` gain an optional `decode_streaming` vtable slot with a lossy fallback, and `zig/tests/server/stream_utf8_test.zig` covers boundaries, truncation, genuine U+FFFD and byte-fallback. Port of seanlinmt's `0071-stream-utf8.patch`, test wiring re-anchored to this fork's `hostTests` here. By **Sean Lin ([seanlinmt](https://github.com/seanlinmt))**.
- `zig/patches/0099-loop-cd-ref-guards.patch` (always on; only has an effect with `TF_DS_LOOP>1` and a nonzero `TF_DS_LOOP_CD_OMEGA`): fixes 0095's prompt path, which copied both LoopCD refs whenever omega was nonzero although `State.open` allocates only the buffer that `TF_DS_LOOP_CD_REF` selects. With the recommended `REF=prev`, the s_0 copy wrote to a null device pointer and every request died (`cuBLAS status 14`, sticky `CUDA_ERROR_ILLEGAL_ADDRESS`); the guard now mirrors the decode path's. Loop off or `OMEGA=0`: unchanged. Found while live-verifying 0095 on the 2x DGX Spark pair; no external author.
- `zig/patches/0098-loop-spill-layout.patch` (always on; only has an effect with `TF_DS_LOOP>1`): carries 0095's per-pass ring planes in the spill v2 state layout, so the recurrent loop boots with `SPILL_GIB>0` instead of refusing with `error.SpillLayoutMismatch`. `Geometry` gains `pass_rings`; the layout appends that many ring planes after the layers' rings (layer indices past the layer count, pi-major/li-minor, matching `snapCopy`'s order), and `SpillDev.slotPlane` maps them back to `lp.pass_rings[pi][core_start + j]`. Loop off: the planes, sizes and digest are unchanged. Found while live-verifying 0095 on the 2x DGX Spark pair; no external author.
- `zig/patches/0095-dsv41-recurrent-loop.patch` (`TF_DS_LOOP=T`, `TF_DS_LOOP_DIR`, `TF_DS_LOOP_CD_OMEGA`, off by default): opt-in support for Jason Titus's recurrent-depth loop adapters (`jasontitus/dsv41-loop-eval`) plus `LoopCD-Hidden` before the coda, looping middle layers `L24..35` T times with isolated per-pass 144-row SWA rings while keeping 1M context, CUDA graphs and DSpark drafting. Recommended arm 6 uses the v4.1 Open-Channel adapter (`sliderforthewin/Looped-DeepSeek-V4.1-Flash` repo root, `v41-000060`) with `TF_DS_LOOP=3 TF_DS_LOOP_CD_OMEGA=0.3 TF_DS_LOOP_CD_REF=prev`: 90.6% LiveCodeBench 64k / 84.9% 32k on the eval kit; the R5-A `checkpoints/r5a-000300` adapter uses `T=2`, `OMEGA=0.15`. The `loop.json` `coda` array decides which coda layers get LoRA (36-37 for v41-000060, 36-39 for r5a-000300); layers outside it run unadapted. Adapters with `delta_rms_match=true` or `zero_gates.p1/p2=true` are rejected. Unset or `1`: bit-exact stock, no extra allocations or weights. Fork integration: the whole chunk runs in one slice when the loop is on, and the layer body moved into `runLayer`; by **Mike ([Mikehutu](https://github.com/Mikehutu))** adapting **Jason Titus ([jasontitus](https://github.com/jasontitus))**, adapted to the fork's `sliceRun` tree here.
- `zig/patches/0096-long-session-cache.patch` (always on): a long session whose kept prefix plus a separate full-request copy cannot both fit now grows the kept state in place under pool pressure instead of failing, retiring only the overwritten tail and never a live stream or an in-flight restore; a disjoint copy is still preferred while it fits, so shared-prefix forks keep their later marks. Placement claim: `tools/claims/0096-growth-exact.py` (with `tools/test_growth_exact.py`). By **Aleksey Orekhovsky ([aaa4xu](https://github.com/aaa4xu))**, adapted to the fork's `placeKept` here.
- `zig/patches/0097-short-request-lanes.patch` (`TF_DS_SHORT_RESERVE_LANES`, `TF_DS_SHORT_MAX_TOKENS`; off by default): opt-in lane reservation for short requests, latched at admission, plus `pool_blocked` handling so a short request behind a long one refused for pool room (`error.ContextFull`) is admitted out of order instead of waiting for `full_retry`. On the 2x DGX Spark pair (2 of 8 lanes, 40960 tokens, `TF_FILL_CHUNKS=1`, 8 concurrent 10K prompts + 4 staggered short queries) short-request TTFT P95 fell from 58.38 s to 5.53 s (10.56x), with long-request P95 TTFT rising 52.24 s -> 87.12 s once long concurrency exceeds `lanes - reserve`. Off: bit-identical. By **Sean Lin ([seanlinmt](https://github.com/seanlinmt))**, adapted to the fork's parked-request `LaneHost` here.
- `zig/patches/0094-device-draw.patch` (`TF_DS_T27_DEVICE_DRAW=1`, off unless set): sampled rows are drawn on the device with the host sampler's math, so a round returns tokens instead of the full logits. On a GB10 pair, with 0054 on, sampled code went up 2.4 percent and prose 1.6 percent over it, and the replies were identical at temperatures 0.7 and 1.0 (the author's engine line). The device `exp` and `log` can round differently from libm, so a pick can differ only where two scores lie within that rounding. A NaN in a logit row is not reproduced. By **Lukasz Raczylo ([lukaszraczylo](https://github.com/lukaszraczylo))**, [pull request #110](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/110).
- `zig/patches/0093-keyed-draft.patch` (`TF_DS_T26_KEYED_DRAFT=1`, off unless set): the drafter adds the served sampler's keyed Gumbel noise to its logits before each Markov step. On a GB10 pair, sampled decode of prose went up 4.6 percent at temperature 0.7 (74.2 to 77.6 tok/s) and 7.2 percent at 1.0 (73.7 to 79.0), code up 3.2 percent at 0.7 and down 1.1 percent at 1.0 (single runs). Greedy decode is unchanged (the author's engine line). By **Lukasz Raczylo ([lukaszraczylo](https://github.com/lukaszraczylo))**, [pull request #109](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/109).
- `zig/patches/0092-expert-prune-cap.patch` (`TF_DS_T13_EXPERT_PRUNE`, `TF_DS_T13_EXPERT_CAP`, `TF_DS_T15_PLACE_BOUND`; all off unless set; **lossy**): a router-side kernel drops routed experts, so replies change when a switch is set. On a GB10 pair `TF_DS_T13_EXPERT_CAP=12,1` raised code decode from about 99 to 112 tok/s, with the author's quality set at 40 of 40 and exact copy at 15 of 15 (the author's engine line); `10,1` was faster but lost one quality item. By **Lukasz Raczylo ([lukaszraczylo](https://github.com/lukaszraczylo))**, [pull request #108](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/108).
- `zig/patches/0091-prefill-slice.patch` (`TF_DS_PREFILL_SLICE=n`, off unless set; needs `TF_DS_PREFILL_INTERLEAVE_MS`): a prompt chunk runs in slices of n layers with one decode round between two slices. On a GB10 pair with n=5, the longest freeze of a decoding stream beside a 5418-token prompt fell from 1.29 to 0.46 s, at a cost of about 248 ms per chunk on the prompt's own first token (21 percent on the long prompt under load). It is a fairness change, not a throughput one: the stalled time is unchanged and spread over more, shorter gaps (the author's engine line). By **Lukasz Raczylo ([lukaszraczylo](https://github.com/lukaszraczylo))**, [pull request #107](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/107).
- `zig/patches/0090-step-ahead.patch` and `STEP_AHEAD` (off by default): when a reply ends and nothing else runs or waits,
  rank 0 reads the reply ahead while the client runs its tools, so an agent's next request resumes past its own previous
  reply. #66's patch rebased onto `fbbc971` and `0001`-`0038`, with the review fixes from #66 (a finished job leaves
  `admitted` before it is freed, also with the switch off; a pass counts waiting requests and never parks), and off while
  `TF_FILL_CHUNKS` is set. Supersedes #66.

- `zig/patches/0089-stream-single-call-heartbeat.patch` (none, always on): streams the first DSML call when
  `parallel_tool_calls: false` while still returning at most one call. The final parser stays authoritative for the
  closing brace, and explicit internal close metadata keeps an argument fragment such as `}` from being mistaken for
  it. Legacy XML calls remain held until the reply ends; OpenAI chat keep-alives use a standard empty
  `chat.completion.chunk`, Responses keeps its SSE comment and Messages its native ping, all from the existing silence
  clock. By **tianxu.zhang ([HelloTianxu](https://github.com/HelloTianxu))**, [pull request
  #133](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/133).
- `zig/patches/0088-picture-resume-metrics.patch` (none, always on for vision checkpoints): publishes four
  low-overhead counters for `0043` through the existing status snapshot: vision tower runs, pictures skipped because a
  resumed kept state already holds them, pictures still needed after the resume point, and picture rows installed and
  sent. Text-only families publish none, and the counters add no clock reads, GPU synchronizations, allocations or
  picture-data copies. By **tianxu.zhang ([HelloTianxu](https://github.com/HelloTianxu))**, [pull request
  #132](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/132).
- Native image builds are staged: a compiler stage adds the checksum-verified Zig archive, the engine and inputs builders keep checkouts, patches and Zig caches out of the serving image, and the runtime stage copies only the complete `/opt/tensorfold` install tree from the same pinned NVIDIA base. BuildKit cache mounts retain compiler work across source and patch rebuilds; the engine and inputs builds remain sequential. The runtime image keeps NVIDIA's entrypoint, environment and the pinned Python dependencies. By **Takle
  ([christiantakle](https://github.com/christiantakle))**, [pull request
  #141](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/141).
- ABLIT preparation validates the pinned EAQ v1.1 graft before generating a rank cache: `scripts/ablit_validate.py` checks the overlay keys, shapes, dtypes and untouched tensor bytes (including mixed BF16 and MTP tensors), and the prepared state now includes the validator hash so older checkpoints are revalidated. The pinned v1.1 checkpoint and Keys overlay revisions are accepted; other revisions fail closed. By **tianxu.zhang ([HelloTianxu](https://github.com/HelloTianxu))**, [pull request
  #130](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/130).
- Runtime pins: the engine image builds on NVIDIA PyTorch `26.10-py3` (digest pinned), Zig `0.17.1` and
  Pillow `13.0.0`, with `safetensors` pinned at `0.8.0`. The Dockerfile advances each TensorFold checkout's
  strict `.zig-version` pin from `0.17.0` to `0.17.1` only for the verified release; an explicit
  `ZIG_VERSION=0.17.0` override keeps the original pin. By **Takle
  ([christiantakle](https://github.com/christiantakle))**, [pull request
  #140](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/140).
- `zig/patches/0060-structured-output.patch` (always on, issue #22): structured output on DeepSeek-V4.1 with drafts on.
  Rank 0 keeps a reply inside its request's grammar for `response_format` `json_object` and `json_schema`, `guided_json`,
  `structured_outputs` `json` and `choice`, `guided_choice` and Anthropic `output_config.format`, and a `json_schema` may
  bound its numbers with `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum`. Stock answered each of these
  with HTTP 400. The rules follow xgrammar 0.2.8 (strict mode). A keyword the engine cannot enforce gets HTTP 400 before
  any header, with its location, and `regex` and EBNF stay HTTP 400. On a pair, replies without a grammar kept their
  token hashes (`tools/exact.py` IDENTICAL 31/31), and a `json_object` or `json_schema` reply had one token hash
  drafted, with `"draft": false` and 4 at once. The xgrammar-derived format patterns carry their Apache-2.0
  notice in `THIRD_PARTY_NOTICES.md`. By **[nuk3s](https://github.com/nuk3s)**, [pull request
  #85](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/85).
- `zig/patches/0061-call-gate-first-token.patch` (always on, issue #80): `started` read the first token through the
  same `feed` it assigned; Zig built the literal at `feed`'s address first, so the tag became `.value` before
  `readFeed(feed)` ran and the read returned the union's payload, the backend's per-request draw handle. A thinking
  `required` reply therefore opened with that handle (ids 506, 607, ... 1109 on the pair, past the 1024 ring), while
  `auto` was clean. Reading the handle into a temporary first fixes it: `required` with thinking on now opens with the
  drawn token (the id `auto` returns, stable across requests), thinking off still forces the opener (id 30), and a
  400-token reply has clean reasoning and calls its tool. Host tests in `engine_test.zig`. Supersedes #81/`0060`, which
  keeps a thinking request off the gate and changes the API's contract. Verified on the pair (image `1fdb193d7a06`).
  By **[markyu0401](https://github.com/markyu0401)**, [pull request
  #118](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/118).
- `zig/patches/0062-failed-capture-forgets-forked-work.patch` (always on): one failed graph capture no longer fails later
  requests. A stretch that failed inside its capture left `Round.side_out` and `pf_out` set, so each new capture waited
  on a join event from the dead capture: CUDA refused it (`INVALID_VALUE`, then `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`,
  901), and only graphs already captured kept working, until a restart (issue #65). The failed stretch now joins
  what it forked, ends the capture and clears both flags. The request that hit the failure still fails. Tests: a host
  test in `round.zig` and `tf-cuda-test capture-fork` on the GPU; not yet run on a pair in this exact form. By
  **ldenaeyer ([ldenaeyer](https://github.com/ldenaeyer))**, [pull request
  #119](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/119).
- `zig/patches/0069-dsv41-cache-usable-without-spill.patch` (always on): with the spill tier off, the prompt cache
  passed over a stale kept state only when the family supplied `usable`; `dsv41` set it only under `SPILL_GIB`, so a
  stale longer state shadowed a usable shorter one and the turn prefilled from 0. The family now wires `usable`
  regardless of tier, and keeping a state the family let go replaces the dead copy instead of refreshing it. Same
  bits; two `prompt_cache_test` cases. By **pr0b3r7 ([pr0b3r7](https://github.com/pr0b3r7))**, [pull request
  #134](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/134).
- `zig/patches/0070-restore-after-drop.patch` (acts with `SPILL_GIB`, no switch): a prompt pass whose kept state
  its own placement gave away for room goes back to the queue once with its disk lookup open and resumes at the
  durable point instead of computing the prompt from 0; a second pass that loses its state the same way prefills
  as before, so a store that cannot serve the point does not loop. Counter `restores_after_drop`. Replies
  unchanged: the pass computes the same state, from the point instead of from 0.
- `zig/patches/0071-durable-lookup-reasons.patch` (always on): `/metrics` adds `prompt_cache_disk_queries` and
  the four `prompt_cache_disk_rejected_*` counters, the gate that refused a durable point in `pointFits` order,
  from one copy of the gates (`pointReject`). A lookup that found a point and refused it was indistinguishable
  from one that found nothing (1,233 compatible misses on 2026-11-08). No behaviour change.
- `zig/patches/0072-restore-after-drop-test.patch` (tests): host tests for `0070` in `lane_host_robust_test.zig`:
  a pass whose kept state the placement gave away resumes its point, and one that loses it again prefills after
  one ask, never in a loop. The fake tier gains `drop_kept`. By **Nguyen Phan
  ([NguyenPhan2810](https://github.com/NguyenPhan2810))**, [pull request
  #136](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/136).
- `zig/patches/0073-kv-pool-rows.patch` (always on, with `KV_SHARD=0`): the replicated pool's occupancy is
  published (`kv_pool_rows`, `kv_pool_live`, `kv_pool_kept`, `kv_pool_free`, `kv_pool_streams`). With KV
  sharding off, every rank holds the whole pool and the shard's per-part counters had nothing to report: the
  common case had no occupancy numbers at all.
- `zig/patches/0074-prefill-progress.patch`, `0075-prefill-chunk.patch` (always on): `/metrics` adds
  `prompt_tokens_computed_total`, `prefill_streams`, `prefill_age_ms`, `prompt_chunk_tokens` and
  `prompt_chunk_ns`: a scrape's delta is the live pass speed, and the last chunk's own duration is the
  instantaneous prefill speed (the total only gives the pass average).
- `zig/patches/0076-kept-groups.patch`, `0077-keep-refresh.patch` (always on): `/metrics` adds `stream_group` and
  `kv_kept_group`, each live stream's conversation and the rows one conversation's kept states still hold, most
  recently used first; the kept states are republished at each keep so the last one is visible before the engine
  goes idle.
- `zig/patches/0078-decode-round.patch` (always on): `/metrics` adds `decode_round_tokens` and `decode_round_ns`,
  one token a stream plus the drafts MTP accepted and the round's own duration.
- `zig/patches/0079-pool-group-rows.patch` (always on): a conversation's kept rows come from the pool, not from
  the prompt-cache entries: an entry is "kept" even when its rows went to the spill tier and its `at` is a
  length, not a row count, so summing entries named 4.2M rows of a 3.15M pool (2026-11-03). The groups can no
  longer overstate the pool's kept total.
- `zig/patches/0080-server-snap-tag.patch` (always on): `Snaps.tag` tells the pool which conversation a kept
  state belongs to.
- `zig/patches/0081-pool-kept-minus-live.patch` (always on): a conversation's kept rows are the pool's spans
  minus the live extents, exactly. Skipping a state that clashed with a live stream at all moved occupancy with
  traffic: 761,856 kept with nothing live, 583,680 with one stream, on the same rows (2026-11-04).
- `zig/patches/0082-prefill-progress-pct.patch`, `0083-stream-prefill.patch` (always on): `/metrics` adds
  `prompt_prefill_done_tokens`, `prompt_prefill_total_tokens`, `prompt_stream_done_tokens` and
  `prompt_stream_total_tokens`, how far the filling pass stands (resumed prefix included) and which stream it
  belongs to.
- `zig/patches/0084-snapshot.patch` (always on): `GET /snapshot` returns one document with one timestamp and a
  `schema_version`: the session spine (`streams[]`, a stable `slot` per request, the request's own facts), why
  requests wait (counted where each hold is decided), the prompt-cache memory tier, the store's conversations,
  and the pool's kept rows by conversation. The existing `/metrics` families stay; `/snapshot` is additive,
  so a new card fact is consumer-side work.
- `zig/patches/0085-submit-slot-under-lock.patch` (always on): `submitFn` reads a request's slot under the lock;
  the unguarded read could walk a buffer a concurrent append's reallocation had freed — the segfault at
  `lane_host.zig:433` on 2026-11-03, 11-04, 11-06, 11-07 (twice) and 11-09, each a whole-engine restart. By
  **Nguyen Phan ([NguyenPhan2810](https://github.com/NguyenPhan2810))**, [pull request
  #137](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/137).

- `zig/patches/0086-long-loop-guard.patch` (`LOOP_GUARD`, default off): ports the long verbatim reasoning-loop
  detector from ashhart/TensorFold `e9ba70f` and the allocation-safety follow-up `0ce409c`, adapted to the pinned
  TP2 stream lifecycle. `LOOP_GUARD=1` (or `start.sh --loop-guard`) reserves a stop for a long verbatim cycle;
  unset or `0` leaves the existing behavior unchanged. Detector bytes retained; offline launcher coverage added.
  By **Pedro Gomes ([otherview](https://github.com/otherview))**, [pull request
  #138](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/138).
- `zig/patches/0087-spill-expiry-memory-floor.patch` (`SPILL_TTL_H`, `SPILL_MEM_FLOOR_GIB`, both default off):
  optional creation-age expiry drops durable points older than the TTL when the store is next used, and an
  admission floor refuses new durable reads/writes when `MemAvailable` is below the floor plus the staging
  reserve. Existing operations finish; an unreadable `MemAvailable` fails closed. By **Pedro Gomes
  ([otherview](https://github.com/otherview))**, [pull request
  #139](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/139).
- `start.sh` warns when `GRAPHS=1` and the pool (`POOL`, else `CONTEXT`) is not a multiple of 4096. A round's context
  bucket is capped at the pool (`round.zig` `bucketFor`), and an off-grid cap gives the indexer an `_index_score` tile
  count the kit has no captured variant for: at `CONTEXT=400000` a prompt past 262,144 positions failed with
  `MissingTritonVariant` and later requests with `CudaFailed (901)` (issues #65, #63; 524,288 and 1,048,576 did not).
  The later failures are `0062`'s, above; the prompt itself still fails at such a window. Test in
  `scripts/test_scripts.py`. Reported by **Cristiano Revil ([cristianorevil](https://github.com/cristianorevil))** and
  **XueYun ([xueyuenet](https://github.com/xueyuenet))**, with the window data from **ldenaeyer**.
- `zig/patches/0059-lane-thread-binds-context.patch` (always on): the lane host's thread makes its CUDA context
  current as it starts. With the spill tier on, the first request after a start that resumed a state from disk
  reached the tier's restore (through the prompt cache, whose calls are not wrapped) before any backend call had bound
  the context on that thread: the restore failed with `CUDA_ERROR_INVALID_CONTEXT` and the request prefilled from 0.
  Host test: `lane_host_tier_test.zig` (fails without the change). Not yet run on a pair. Reported with the
  diagnosis by **Phan Quý Nguyên ([NguyenPhan2810](https://github.com/NguyenPhan2810))**, issue #102.
- `zig/patches/0058-responses-include-encrypted.patch` (always on): `/v1/responses` accepts and ignores
  `include: ["reasoning.encrypted_content"]`, which Pi and other Responses-API clients send with every reasoning
  request; before, each such request was refused with a 400. Other `include` values are still refused. Test:
  `zig/src/server/responses_include_test.zig` (fails without the change). Reported by **Unitea
  ([unitea1992](https://github.com/unitea1992))**, issue #99.
- `zig/patches/0057-drop-reasoning-history.patch` (`DROP_REASONING_HISTORY=1`, off by default): rank 0's
  `--drop-reasoning-history` removes `reasoning_content` from every assistant turn before the chat template renders, for
  clients that replay each turn's reasoning in a tool loop (long agent runs drifted into flat, then repeating reasoning:
  3 of 6 replayed replies looped without it, 0 of 6 with it). With it on, each turn re-prefills the previous reply.
  `start.sh` accepts only `0`/`1`. Sent as `0049`; renumbered (0049-0051 are Lukasz Raczylo's). By **marknx
  ([marknx](https://github.com/marknx))**, [pull request #116](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/116).
- `start.sh`'s Engram pre-flight (`port_engram_check`, issue #61) lists a folder the way the engine's rank fingerprint
  now does: every entry but a directory, dotfiles included, its size read through symlinks (rebased `0016`,
  `rank_identity.zig`'s `listing()` stats through links since the move to `fbbc971`). It still skipped symlinks, so with
  `SPILL_GIB` on and `HEAD_ENGRAM_DIR` empty it refused a start the engine accepts: rank 0's HF snapshot listed nothing
  against the worker's copied files. `HEAD_ENGRAM_DIR` is now optional (local Engram reads); folders that really differ
  are still refused before anything is stopped. `scripts/port_test.sh` covers a symlinked snapshot, a directory in it and
  a dotfile. Reported by **Kyungtaek Lee ([lastingchild](https://github.com/lastingchild))**.
- `zig/patches/0040-restore-room.patch` (on with `SPILL_GIB` or `KV_SHARD=1`, no switch): a disk restore or a memory
  resume that the KV pool has no room for while other streams run now gets its room the way a prompt pass does, instead
  of the prompt running from 0. A restore refused with `ContextFull` goes back to the queue's front and asks again, for
  `TF_SPILL_LOAD_WAIT_MS` (30 s) at most, then takes what memory holds as before; `/metrics` counts
  `prompt_cache_restores_room_waits` and `prompt_cache_restores_room_wait_expired`. With `KV_SHARD=1` a restore whose
  part no eviction frees moves one live stream to the other part first, and, with carries on (the default), a hit its
  part cannot keep resumes in place (the kept states over its tail give their room, one live stream moves, or it waits
  up to 10 s) instead of being dropped. While it waits, the request holds the queue as a waiting prompt pass does.
  Before it, one conversation of about 600K tokens ran from 0 fourteen times in 36 hours on a pair (4 restores, 10
  hits). Host tests in `lane_host_robust_test.zig` (each also with the prompt pass in pieces and cut-ins),
  `kv_lanes.zig` and `parts.zig` ("11 room", three mutants). By **[nuk3s](https://github.com/nuk3s)**.
- `zig/patches/0041-service-between-pieces.patch` (always on): with the spill tier on (`SPILL_GIB`) and `TF_FILL_CHUNKS`
  set, the run loop asked for the service of parked work (restores, staged writes, deferred retries) on every loop while
  a prompt pass waited for its next piece, and the service fence (`0020`) refused it each time: `tensorfold:service_refused`
  went up, the log called it "an engine bug" once, a debug build panicked, and parked work moved only inside a piece. The
  run loop now services it between two pieces, as `Stream.between` does inside one. Nothing changes without
  `TF_FILL_CHUNKS`, with `SPILL_GIB=0` or with `KV_SHARD=1`. A host test that panics without the fix.
  By **[nuk3s](https://github.com/nuk3s)**.
- `zig/patches/0047-replayed-reasoning.patch` (always on): an assistant message's `reasoning` field reaches the chat
  template as its `reasoning_content`, as vLLM's `chat_utils` reads it. The engine read only `reasoning_content`, and
  LiteLLM's `hosted_vllm` provider (1.103.4) removes that field from assistant messages and keeps `reasoning`, so a
  client behind it lost all of its replayed thinking and every history turn rendered as `<think></think>` and the
  answer. In one 22-turn tool session that grows from 0.6K to 171K tokens (temperature 0, on a pair), the next reply
  thought at 22 of 22 points with the reasoning in history and at 6 of 22 without it (0 of 9 above 100K). A client's own
  `reasoning_content` wins; a request without an assistant `reasoning` field renders byte for byte as before. Two host
  tests in `messages.zig` fail without the change. By **[nuk3s](https://github.com/nuk3s)**.
- `zig/patches/0048-stream-tool-calls.patch` (always on): DeepSeek-V4.1's DSML tool calls stream as they decode. The
  engine sent each call whole when the reply ended, so a client saw nothing while the model wrote it: on a pair, a Write
  call's 869 characters of arguments came through LiteLLM's `/v1/messages` as one `input_json_delta` after 4.1 s without
  an event. Now a call's header goes out when its invoke name is whole, string values go out as JSON-escaped pieces while
  they decode, and other values when their parameter closes. The pieces join to the parsed arguments byte for byte, and
  the finish checks what went out against the parse and sends nothing twice. On a pair with the patch, a Write call with
  1,014 characters of arguments streamed as 47 argument deltas on the chat route and 48 `input_json_delta` on
  `/v1/messages` (1 and 1 on the image before it), and as 46 through LiteLLM's `/v1/messages`. Requests without tools,
  whole replies and `parallel_tool_calls: false` are unchanged. Route tests with real DeepSeek-V4.1 token sequences (10 of
  14 fail without the patch), a golden stream and a fuzz test of 14,000 replies. By **[nuk3s](https://github.com/nuk3s)**.
- `zig/patches/0051-prompt-rows.patch` (`TF_DS_PROMPT_WINDOW_ROWS`, `TF_DS_PROMPT_GEMM_ROWS`; unset: the engine unchanged): two switches choose the kernels a short prompt chunk takes. On a GB10 pair `TF_DS_PROMPT_WINDOW_ROWS=128` took about 40 ms off the first token of prompts of 64 to 127 tokens (greedy replies unchanged, the author's engine line). By **Lukasz Raczylo ([lukaszraczylo](https://github.com/lukaszraczylo))**, [pull request #106](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/106).
- `zig/patches/0050-draft-calibration.patch` (`TF_DS_T25_DRAFT_CAL=w`, off unless set): each stream calibrates its draft survival by the acceptance its verifies realise, so a stream whose text accepts fewer drafts than the prior expects is granted fewer, and one that accepts more is granted more. On a GB10 pair with `w=0.05`, greedy prose went from 79.7 to 85.4 tok/s and code stayed at 115.9 (the author's engine line, same hardware and model), and replies were unchanged. `TF_DS_T25_CAL_LOG=n` prints every n-th calibrated verify. By **Lukasz Raczylo ([lukaszraczylo](https://github.com/lukaszraczylo))**, [pull request #105](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/105).
- `zig/patches/0049-first-draft-depth.patch` (always on): a stream's first drafts after its prompt take the head's depth, as every later round does. The learned-cost rule priced them from the load-time table before any round was measured, so the first request after boot drafted 3 where the same request warm drafted 5, and its greedy reply could differ from the warm reply. On a GB10 pair the first greedy reply after boot matched the warm one for all 8 prompts of a fixed set at six consecutive builds after the fix, and for 7 of 8 before it. By **Lukasz Raczylo ([lukaszraczylo](https://github.com/lukaszraczylo))**, [pull request #104](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/104).
- `zig/patches/0056-server-picture-prepare-scratch.patch` (always on): `spans()` (`zig/src/server/prompt.zig`) prepared every picture
  of a request in the request's arena, whose frees reclaim almost nothing, so a 1024x650 screenshot kept ~16 MiB until the request ended,
  for every picture on every turn (the cached prefix's pictures are prepared again for their digests). A scratch arena on the
  server's allocator now holds one picture's preparation at a time and only the payload is copied out; a refusal's message is
  copied out first. On a pair, a cold request with 30 screenshots took the head's `MemAvailable` 0.23 GiB under its level
  just before, against 0.71 GiB without the patch (~16 MiB a picture).
  By **marknx ([marknx](https://github.com/marknx))**, [pull request #112](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/112).
- `zig/patches/0046-server-get-delete-body-discard.patch` (always on): a `GET` or `DELETE` that carries a request body has
  it read and dropped before its route. The dispatch read no body on either method, so the bytes stayed in the socket and
  the next request on that connection was parsed from them: on the image before this patch, a `GET /models` after a
  body-carrying one answered `501 Unsupported method ('probe=0044&scanner=1GET')`. By **Christopher A. Williamson
  ([cawilliamson](https://github.com/cawilliamson))**, [pull request #37](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/37)
  of the 4-Spark recipe, where it is `0044`; carried as sent. `tools/claims/0046-server-get-delete-body-discard.sh`, written
  by **Hector Isaza ([hecisaza](https://github.com/hecisaza))** with the verify step of
  [inference-agent-kit](https://github.com/hecisaza/inference-agent-kit), checks it on a running server: on a pair it exits 1 on
  the image before the patch and 0 on `exl3-tp2-9d0f4a04af7f`, whose replies to `tools/exact.py`'s 39 prompts are identical
  ([measurements](docs/measurements.md)).
- `zig/patches/0042-kv-shard-pieces.patch` (no switch of its own): with `KV_SHARD=1` a prompt pass runs in pieces, so
  `TF_FILL_CHUNKS`, `TF_FILL_CUT_IN` and the rest work with KV sharding. Before, `Lanes.prefillPart` ran every sharded
  pass whole: a short request waited for a cold long prompt (25.7 s for one sent 8 s into a 70K-token prompt; 0.37-0.5 s
  with `0042` and `TF_FILL_CHUNKS=1 TF_FILL_CUT_IN=8192`, the long reply's tokens unchanged), and
  `TF_FILL_CHUNKS` still turned `0005`'s interleave off. A pass keeps its extent and part between its pieces; its
  borrowed twins are pinned only while a chunk runs, so a placement between two pieces may give them back (the pass
  then fetches). A pass a short prompt cut into binds its twins again as it resumes, on rank 0 and on the follower at
  the `fill_resume` frame: before, the planner's fill stayed the cut-in's, and the cut-in's first decode round would
  have re-made the view at the cut-in's extent on the paused pass's slot. Without `TF_FILL_*` nothing changes. By
  **Robert Wojciechowski ([wojo](https://github.com/wojo) on GitHub, [@rwojo](https://x.com/rwojo) on X)**.
- `zig/patches/0043-picture-resume-skip.patch` (always on, issue #90): a prompt pass that resumes a kept state no longer runs
  the vision tower for, or sends rank 1 the rows of, the pictures wholly before the kept state's end. Since the pin
  moved to `fbbc971`, every turn of a conversation that carries pictures re-ran the tower on all of them and sent all
  their rows across, ~5.5 s per request on a pair regardless of the prompt's length, although those rows are never read
  (embedding, image routing and the Engram mask only touch the spans that overlap the chunk being computed). `0021`
  skipped them on the `629c524` pin (`pictureNeedsRows`); the rebase onto `fbbc971` kept the helper and its test but
  lost the call in `fillOpen`, which this restores. Pictures that straddle the resume point, and passes that do not
  resume, are handled as before.
  By **Dick Lai ([laidick](https://github.com/laidick))**, [pull request #93](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/93).
- `zig/patches/0045-cut-in-tail.patch` (with `TF_FILL_CUT_IN`): a queued prompt cuts in between another pass's pieces when the tokens
  it computes past the kept state it resumes fit `TF_FILL_CUT_IN`, not its whole length; a turn of a 300K-token conversation with 1.5K
  new tokens now cuts in. A prompt with pictures cuts in when every picture is inside that kept state (no tower run, no rows: the
  `pictureNeedsRows` test). Unchanged: one cut-in at a time, none into a pass with pictures, and a prompt that needs picture rows waits.
  The bound stays hard: if the kept state is gone when the pass opens (stale, or no room to move it), dsv41's `fillOpen` refuses the
  cut-in (`error.FillBusy`) before anything changes, and it waits for the pass in pieces as a long prompt does (it used to be dropped).
  By **Dick Lai ([laidick](https://github.com/laidick))**, [pull request #95](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/95).
- README: the front page keeps the performance tables, requirements, quick start and the main settings (246 lines, was 595); the rest moved,
  unchanged except where it was out of date, to `docs/`: `requirements.md`, `how-it-works.md`, `configuration.md`, `memory-and-safety.md`,
  `spill-and-kv-sharding.md`, `abliterated.md` and `measurements.md` (which now records the 29 October 2026 checks on the current image).
- `zig/patches/0035-engram-lead-failure-paths.patch` (always on): Engram prompt reads fail safely with
  `TF_DS_ENGRAM_LEAD` and without it. A read that fails on one rank only (a disk or memory fault) left that rank out of
  the layer's collective while the other waited in it; it now ends the pair (`EngramRankFault`, status 75 for the
  supervisor to restart both ranks). A table shorter than the hasher's row range is refused at start, the follower
  joins its Engram readers on every exit, an AIO allocation failure records no batch, and `Model.open`, `Pool.init` and
  `Tables.open` release what they made on failure. A read failure on both ranks now restarts the pair too, instead of
  failing one request. By **Hector Isaza ([hecisaza](https://github.com/hecisaza))**.
- The engine pin moves to `fbbc971` (BertholomusAI's `deepseek-v41-zig` tip of 2026-10-23, was `629c524`), with the
  series rebased onto it: `0002` and `0006` are gone (the engine's `TF_DS_ENGRAM_LEAD` and `3de79d8` do their jobs),
  twelve patches are adapted to the engine's prompt pass in pieces (`TF_FILL_CHUNKS`, `TF_FILL_CUT_IN`; `start.sh` passes
  `TF_FILL_*`), and `0034` holds two follow-ups. Details in `zig/patches/README.md`. By **eleata**.
  Three behaviour changes come with the pin even with every switch off: a DSML call to a tool the request did not
  offer is now returned as a `tool_calls` entry under the model's own name (`tool_parse.zig`, as #67 asks), so a client
  that runs call names without checking them against its own tool list should check them; the prompt cache's `tail`
  rule passes over a kept state within the window's rows of the prompt's end (`prompt_cache.zig` `find`); and prompts
  with pictures keep and resume states by default, keyed by the pictures' SHA-256 digests (`TF_DS_IMAGE_CACHE=0` turns
  it off). Also from the engine: a malformed `TF_FILL_*` value is ignored silently (the pass then runs whole), and
  `TF_DS_SOLO_OVERHEAD` / `TF_DS_NO_COPIES` count as on for any set value other than `0`, an empty one included.
- `zig/patches/0038-aligned-index-views.patch` (always on): the prompt pass's indexer scores rows in blocks, and a block
  size that was not a multiple of 16 (137,612 compressed keys gave 121-row blocks) put a later block's views off the
  16-byte boundary the kit's kernels were captured for: no matching variant, `MissingTritonVariant`. Blocks are now a
  multiple of 16 rows (a row's scores are its own: no bits change), and a replay cut with an odd first row copies the
  positions to an aligned buffer. From the 4x recipe's `0005` and `0007` (Mia's AI Lab), carried onto the `fbbc971` pin;
  a host test for the block size. It may be related to #65 and #36, but that is not shown.
- `zig/patches/0037-rendezvous-ports-early.patch` (on): rank 0 opens its follower's port before its weights load and takes
  the connection afterwards. It used to listen only after its own weights had loaded, while the worker retried its
  connect for a fixed 300 s, so a worker that finished loading more than 300 s before the head (the head reading its
  weights cold, say) exited with `ConnectFailed`; now it waits in the port's backlog. `TF_DS_CONNECT_S` (default 300)
  sets that retry window on both ranks; `start.sh` refuses a value that is not 1 to 86400. Host tests: a peer that
  connects before the accept (also through `Fan`) is linked once rank 0 takes its port, and the setting's parsing; a
  `scripts/port_test.sh` check that it reaches both ranks. After the 4x recipe's `0035` (Mia's AI Lab), which found it
  there (its issue #3, diagnosed by shanedertrain).
- `zig/patches/0036-metrics-cached-prompt-tokens.patch` (always on, issue #58): `/metrics` publishes
  `prompt_tokens_cached_total`, the prompt tokens of finished requests restored from kept prompt states (they are in
  `prompt_tokens_total` too), repeated under vLLM's `prefix_cache_hits_total` / `prefix_cache_queries_total`; `/health`
  carries `prompt_tokens_total`, `cached_tokens_total` (the name sparkDash reads) and `generation_tokens_total`, read
  together with the `/metrics` counters so a scraper never subtracts a cached count from another moment's prompt count;
  `/v1/models` names `max_model_len` (the context window; sparkDash's Context tile reads it). Computed prompt tokens
  are `prompt_tokens_total - cached_tokens_total`. Counters are left out for an engine that keeps no prompt states. The
  counter and its vLLM names are by **manuel1618 ([manuel1618](https://github.com/manuel1618))**
  ([pull request #8](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/8) of the 4x recipe, a backport of the TensorFold commit `ce0d9053` by juliankang4), adapted here with
  `/health` and `/v1/models` added; host tests in `zig/src/server/status_totals_test.zig` and `metrics.zig`.
- `./stop.sh` exits 1 when a rank could not be stopped or a Spark's containers could not be listed (ssh or `docker ps`
  failed), and says which Spark it left alone. Before, such a Spark counted as having no container, stop.sh exited 0,
  and `./start.sh restart` went on to launch a rank while the old one might still hold the GPU's memory. The prepared
  marker (`scripts/config.sh`, `prepared_state`) now covers the chat template's sha256, `HF_CACHE`, `NFS_PATH`,
  `NFS_VOLUME` and each `NFS_SERVER`, quotes every field, is swapped in whole, and a state that cannot be computed
  (the template cannot be hashed) stops `start.sh` instead of comparing equal to a missing marker, which read as "ready".
  The marker's text changes: the next `./start.sh` on a running pair asks for one `./start.sh restart`. By **[SvangenStudios](https://github.com/SvangenStudios)**
  ([pull request #4](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/4) of the 4x recipe), adapted to two ranks; offline tests `scripts/test_scripts.py`
  (fake `ssh` and `docker`, no Spark): 22 of 26 fail on the previous scripts.
- `tools/validate.py` passes a check only on a real completion: an HTTP error, an `error` object, a reply that is not
  the assistant's, a tool call without an id, a function name or JSON-object arguments, and a short, empty or non-list
  `--compare` reference now fail with a message instead of passing or crashing, and an option without a value stops with
  one. By **[SvangenStudios](https://github.com/SvangenStudios)** ([pull request #5](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/5) of the 4x recipe, without its `TF_DEBUG_PROMPT_FILE` option);
  offline tests `tools/test_validate.py` (a mock server, 28 tests; 31 checks fail on the previous script).
- `zig/patches/0030-anthropic-context-management-lenient.patch` (always on): the Anthropic frontend accepts any
  `clear_thinking_<date>` edit in `context_management` with any `keep`. It accepted only `clear_thinking_20251015` with
  `keep: "all"`, so a client that clears earlier thinking when the user sends a message mid-conversation (the original
  `clear_thinking_20250929` with `keep: "none"`, which the cloud API takes) got a non-retryable 400. Other edit types are
  still refused. By **Maciej Kowalik ([koniaik](https://github.com/koniaik))**, [pull request #71](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/71); a host test in `late_system_test.zig`.
- `zig/patches/0031-anthropic-system-anywhere.patch` (always on): a `system` turn inside `messages` is accepted anywhere,
  as on the cloud API. It had to follow a user or system turn and precede an assistant turn or the end, so a client that
  injects a reminder before the newest user turn got a 400; turn-scoped `clear_at` and per-message `output_config` are
  still refused. By **Maciej Kowalik ([koniaik](https://github.com/koniaik))**, [pull request #72](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/72); the placement assertion in `late_system_test.zig` now
  expects the new behaviour.
- `zig/patches/0032-stream-keepalive-ping.patch` (always on): while a streaming reply waits for the engine and nothing has
  been sent for 25 s, it sends a keep-alive (`event: ping` on Messages, a `: ping` comment on the OpenAI frontends), so a
  proxy that closes an idle stream at about 126 s no longer cuts a long cold prefill. Replies are unchanged; a warm
  prompt sends no ping. By **Maciej Kowalik ([koniaik](https://github.com/koniaik))**, [pull request #76](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/76), measured on a pair behind such a proxy.
- `zig/patches/0033-graph-cap.patch` (on, `GRAPH_CAP=128`): the CUDA graph cache keeps at most `GRAPH_CAP` captured
  stretches a rank and destroys the least recently replayed one past it (issue #69). Before, every graph stayed until
  the process ended, so both ranks' device and host memory grew for days with growing conversations until memguard
  killed rank 0. Replies are unchanged (`tools/exact.py` 31/31 with an eviction almost every stretch) and decode at the
  default equals uncapped graphs; `GRAPH_CAP=0` keeps the old behavior. `scripts/port_test.sh` checks that both ranks
  get the setting. By **E-Zou Shen ([ezoushen](https://github.com/ezoushen))**, [pull request #70](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/70);
  renumbered 0031 to 0033.
- `start.sh` compares the two ranks' Engram folders before anything is stopped when the spill tier is on
  (`port_engram_check`, `scripts/port.sh`). The engine's rank fingerprint covers the folder's regular files by name and
  size (`zig/patches/0016`, `fingerprint.zig`'s `listing()`), and a Hugging Face snapshot holds symlinks into `blobs/`:
  with the default empty `HEAD_ENGRAM_DIR` rank 0 listed nothing against the worker's four files, so the pair refused
  to load with `FingerprintMismatch` in `engram` — after the running server had already been stopped (issue #61). The
  check refuses before the stop, naming both listings and the fix (`HEAD_ENGRAM_DIR` on a local folder holding the same
  files, hardlinked: no extra disk, and rank 0 then reads Engram locally); it stays silent while a folder is not there
  yet, warns when the worker cannot be reached, and does nothing with the tier off (KV sharding alone marks `engram`
  `shard-only`, `0018`). `scripts/port_test.sh` covers the listing, the refusal and its message, both silent paths and
  the warning. By **Qingchen Yu ([markyu0401](https://github.com/markyu0401))**,
  [pull request #64](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/64).
- `ABLIT=1` on a read-only Hugging Face blob cache: `prepare.sh` gives the overlay's work folder its own writable copy of
  the checkpoint index (the shards stay hard links), so the graft no longer fails with `PermissionError` when it rewrites
  the index (issue #42, reported by unitea1992). By **Robert Wojciechowski ([wojo](https://github.com/wojo) on GitHub,
  [@rwojo](https://x.com/rwojo) on X)**, [pull request #45](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/45);
  regression test `scripts/test_ablit_index_writable.sh`.
- Each rank's container log rotates (`LOG_MAX_SIZE`, default `100m`, and `LOG_MAX_FILE`, 3; `LOG_MAX_SIZE=` leaves the
  docker daemon's settings): the engine writes an access line for every response, so a 1 s monitoring poll grew rank 0's
  log by ~265k lines a day for as long as it ran (issue #49, reported by eleata). Checked by the `start.sh` dry-run
  golden test (`scripts/port_test.sh`).
- README: what one stream reserves out of the pool at admission (`prompt + max_tokens + ROUND_ROWS + 2`, aligned to
  2,048), with a measurement of four concurrent 500,601-token prompts in a 2,097,152-position pool. By **Maciej Kowalik
  ([koniaik](https://github.com/koniaik))**, [pull request #56](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/56).
- `zig/patches/0029-anthropic-budget-default.patch` (always on): the Anthropic frontend accepts `thinking: {"type":
  "enabled"}` without `budget_tokens`; such a request gets the server's `--thinking-budget` default, as an OpenAI-format
  request without `thinking_budget` already does (stock refused it: `thinking.budget_tokens must be positive and less than
  max_tokens`). A `budget_tokens` that is sent is checked and passed on as before (zero, negative, not an integer or not
  below `max_tokens` is still refused). By **Maciej Kowalik ([koniaik](https://github.com/koniaik))**, [pull request #53](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/53) (sent as `0014`; the refusal of a `budget_tokens` that is sent but invalid kept when ported).
- `zig/patches/0028-plain-request-text.patch` (always on): a request's own text never becomes a control token (issue #21).
  The server renders the chat template to text and encodes it with the added vocabulary, so a control token's spelling
  in request text came back as the token: a tool result holding `<｜User｜>`, a DSML call or `</think>` gave the model a
  role marker, a call or the end of its thinking. Every string of the request's messages and tools now gets the
  tokenizer's plain mark inside each such spelling before rendering (`Tokenizer.maskAdded`, `messages.maskControls`), and
  the encoder drops the mark before the pre-tokenizer. Measured through `/tokenize` on a pair: four prompts whose tool
  result spells role markers, think tags, a DSML call or the sequence tokens held 30-34 control ids before, 28 after
  (the template's own); three clean conversations (plain, Unicode, JSON) give identical ids; reply ids unchanged
  (greedy, seeded temperature 1, thinking, a tool call, a 10K-token prompt); `tools/validate.py` passes (video aside).
  The output side (`reply_text.splitThinking` reads `</think>` from text) is not changed. The Anthropic `count_tokens` route masks the same way (added when ported). By **[Coinupbtc](https://github.com/Coinupbtc)**, [pull request #43](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/43) (sent as `0013`).
- `zig/patches/0027-tool-call-prose.patch` (always on): the text a reply writes before its tool calls is the reply's
  content, without the two newlines that start the calls, as the checkpoint's reference parser reads it
  (`encoding/encoding.py`, `parse_message_from_completion_text`: the calls start at `\n\n<｜DSML｜ calls`; `render_message`
  writes `content + "\n\n" + calls` back). A reply without streaming used to return `"content": null` whenever it made
  calls, so the client never saw the text (in one case a 3,671-character plan) and sent the turn back without it. A
  streamed reply sent the two newlines as content, so a client that keeps the content as it arrived sent back
  `text\n\n\n\n<｜DSML｜ calls>`. Measured on a pair: three long tool-calling replies (thinking high, 780-4,757 characters of
  reasoning, 2,369-3,645 of text) sent back as they streamed now give the next prompt exactly the generated tokens (3 of 3;
  before: 0 of 3, each diverging right before the calls), and the non-streamed reply's turn sent back as returned does
  too. Reply ids are unchanged (greedy, seeded temperature 1, thinking, a tool call, a 10K-token prompt). A streamed
  paragraph break now waits for the next token before it is sent. By **[Coinupbtc](https://github.com/Coinupbtc)**, [pull request #44](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/44) (sent as `0012`).
- **Rank 0's memory with long prompts:** `zig/patches/0023-server-prepare-memory.patch`, a fix to the base engine after
  the port's series (also offered alone as its own pull request). A prompt's render and tokenization kept their scratch
  in the request's memory until the reply ended: a resumed ~948K-token conversation held ~1.3-1.5 GB on rank 0, and
  eight at once took its MemAvailable from 6 GiB to 0.16 GiB until the memory guard killed it. The tokenizer and the
  template give their scratch back, a prepare waits while others are in flight and MemAvailable would fall under
  `TENSORFOLD_PREPARE_FLOOR_GIB` (default 3; `0` off), and a kept-alive connection keeps at most 1 MiB between its
  requests. Replies are unchanged (`zig build test-golden`). By **Robert Wojciechowski ([wojo](https://github.com/wojo) on GitHub, [@rwojo](https://x.com/rwojo) on X)**.
- **Port of Robert Wojciechowski's (**[wojo](https://github.com/wojo)** on GitHub, **[@rwojo](https://x.com/rwojo)** on X) GLM-5.3-Flash patches, off by default**
  ([docs/PORT-RECIPE.md](docs/PORT-RECIPE.md), README "Spill v2 and KV sharding"): the spill tier and its v2 block store
  with quotas and crash recovery (GLM `0088`/`0110`, PRs #78 and #124, on **[BadAd84](https://github.com/BadAd84)**'s
  block-tier design, #118), chat continuation (`0111`, #128), KV sharding with prompt borrowing and the ring exchange
  (`0118`, #152) and the parked-page startup budget (`0119`, #149), ported to the native engine as twelve
  patches, `zig/patches/0011` to `0022`, one per feature with a header in the GLM recipe's style (each checked with
  `git apply --check` on a clean `TF_REF` after `0001`-`0010` and the ones before it; the new `scripts/port-patches.sh`
  exports later engine work on top). **KV sharding builds on `0008`'s pool:** one `POOL` setting; with
  `KV_SHARD=1` the same pool is cut into one part a Spark, each holding a whole window (empty `POOL`: the pool that
  needs, 2,101,248 at the 1M window), and each Spark keeps only its part's compressed KV, about half the KV memory a
  Spark for the same `POOL` (measured at 2,101,248: 1,062 MiB a rank against 1,783 MiB replicated; decode 1-4%
  slower). Settings `SPILL_GIB`, `SPILL_DIR`, `WORKER_SPILL_DIR`, `SPILL_FLOOR_GIB`, `SPILL_QUOTA_GIB`, `KV_SHARD`,
  `KV_SHARD_DECODE` and friends, mapped in one place (`scripts/port.sh`) and passed to both ranks alike; each Spark's
  own spill folder checked on both (local disk, outside the NFS export, the model folders and archives, not
  root-owned, above the floor) and mounted at `/spill`; a set setting that cannot run refuses the start. With
  everything off the only change in the docker commands is a `tf.recipe.port=off` label. Also: a broken rank pair
  ends rank 0 with status 75 instead of hanging it (`0020`; on with two ranks whatever the settings, since it acts only
  after a failure; `TF_DS_PAIR_BROKEN=degrade` opts out), for a supervisor such as the systemd service below to restart,
  and `start.sh` hands an exited container to `stop.sh`, which saves its log before it is removed; spill files are
  handed back to the folder's owner by a minimal container (only the marked folder, root-owned files and directories
  only, no symlinks, no network, `CHOWN` + `DAC_READ_SEARCH` only); `MIN_AVAIL_GIB` counts parked per-CPU pages
  (`scripts/memavail.sh`); the end-to-end tools in `tools/` read an API key only from `API_KEY` or `--api-key-file`
  and never write it to receipts; `ZIG_MIRRORS` for the compiler download. Validated on the pair:
  replies byte-identical to the stock engine in every configuration; resuming a 237k-token conversation from disk
  after a restart takes 1.7 s against 118 s recomputed. By **Robert Wojciechowski** ([wojo](https://github.com/wojo) on GitHub, [@rwojo](https://x.com/rwojo) on X), pull request
  [#30](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/30).
- The default checkpoint stays EAQ v1 (`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` @ `45ee5d0f`, 39 shards,
  ~196 GiB); the experimental EAQ v1.1 pack is opt-in with `EAQ_V1_1=1` (`...-EXL3-EAQ-v1.1-2.9-bpw` @ `aee640e2`). v1.1
  keeps EAQ v1's widths but stores 27 indexer/compressor linears as BF16, so the engine must have the mixed-pack loader.
  `ABLIT=1` works with the v1 default and is refused when v1.1 is selected. `scripts/test_checkpoint_pin.py` checks both
  pins. The recorded `tools/exact.py` token hashes are EAQ v1's; v1.1's weights differ, so record a new baseline before
  comparing replies. EAQ v1.1 support by **Mykhailo Tamarin** ([MykhailoTamarin](https://github.com/MykhailoTamarin)), pull request
  [#57](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/57) (this entry and the three below; its engine
  patches rebased after the port's series as `0024`-`0026`).
- Mixed-pack loader: `zig/patches/0024-mixed-pack.patch` and `zig/patches-inputs/0001-mixed-pack-rank-cache.patch`.
  The rank-cache planner reads the checkpoint's headers and, for a whole replicated linear stored as a BF16 `.weight`
  instead of trellis/suh/svh, plans one plain entry. The serving engine loads that entry as a plain BF16 linear and runs
  it through cuBLAS (`cublas.Blas.linearBf16`, torch's bf16 `nn.Linear`) in decode and prefill, with the exact
  bf16 -> fp32 widen where the caller wants fp32. EAQ v1.1's 27 linears are 8 `attn.wq_a`, 8 `attn.indexer.wq_b`,
  4 `attn.compressor.wkv`, 3 `attn.compressor.wgate` and 4 `attn.indexer.wk`; the load prints
  `mixed pack: 27 float linears`. An EXL3-only pack (EAQ v1) plans no plain entries and runs exactly as before, so the
  same image serves both. The patch is checked against `TF_REF`/`INPUTS_REF` by `scripts/test_mixed_pack_patch.py`. (#57)
- BF16 sources widen to the f32 entries the loaders plan: `zig/patches-inputs/0002-widen-bf16.patch` in the rank-cache
  writer, and `zig/patches/0025-widen-bf16.patch` in the engine's checkpoint reader. EAQ v1.1 (as v1) stores the eight
  `attn.indexer.weights_proj.weight` tensors as BF16 while both plans ask for f32, so the first rank-cache write stopped
  with `error: UnsupportedConversion`; the widen is exact (BF16's bits in the high half, zeros below), the loader's
  `.to(torch.float32)`. `scripts/test_mixed_pack_patch.py` checks both patches. (#57)
- A mixed pack's plain (cuBLAS) linear runs over a fixed number of rows: `zig/patches/0026-plain-rows.patch` and
  `TF_DS_PLAIN_ROWS` (default 16, never beyond a round's rows; `0` turns the padding off). cuBLAS picks its kernel and
  split-K from the GEMM's shape and its rounding follows the pick, so a decode round whose row count changes with the
  streams or the draft block could change a token's bits. On the pair, without it, drafts-on and drafts-off replies
  matched 4 of 8 `tools/validate.py` prompts, and its 8-concurrent check matched 4 of 8 with drafts off (6 of 8 with
  drafts on); with it, the saved replies matched 8 of 8, the 8-at-once check matched 8 of 8 with drafts on and off, and
  all 31 `tools/exact.py` cases were identical with drafts on vs off. The EXL3 linears are untouched: their kernels
  compute each row in a fixed order, which is why EAQ v1 kept the same bits across round shapes. (#57)

- Optional `systemd/dsv41-tensorfold.service` and `docs/systemd.md`: a manually configured user service for the existing
  foreground launcher, with `PREPARE=0`, a 60-second failure restart delay and at most three starts in 30 minutes.
  Nothing installs or enables it automatically. Unit validation and opt-in transient stub tests cover failure exits,
  the start limit, successful exit and an explicit stop. Requested by **m-naoki-m**, issue
  [#32](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/32).

- Document shared-pool residency (#20, **meleesciony**), cached versus computed prefill, and effort/budget limits for recurring reasoning-loop questions (#33, **Lcys**; #37, **koniaik**).

- Bound RDMA idle/nap settings in both the launcher and engine; reject invalid or excessively long sleeps. Added regressions fail on the original #26 parser. The idle back-off is by **MykhailoTamarin**, pull request [#26](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/26).
- Keep both ranks' pool and RoPE window consistent: raw `TF_DS_POOL` / `TF_DS_WINDOW` exports cannot override the launcher's `POOL` / `CONTEXT` mapping. A regression exercises conflicting exports against both rank settings.

- Repair the default checkpoint pin independently of #38's credential-handling changes: the removed `6d54be4f` revision returns HTTP 404, while `45ee5d0f` resolves with all 39 checkpoint shards. Reported by **ajbmachon** (#36) and **yume-arasaki** (#38). `RUN_HF_PIN_CHECK=1 python3 scripts/test_checkpoint_pin.py` checks the public Hub revision and required files; it fails on the removed pin.

- Reject `ROUND_ROWS` above 16 before starting: the pinned kit has no `_rowmm_parts` specialization above 16, so larger configured rounds could fail with `CudaFailed` (issue [#23](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/23), reported by **Nollio**). CPU regression tests cover the unsupported settings; wider kernels remain under review in #31.

- Check the worker's model/kit/token-map file view before stopping or launching ranks, including cached preparation; reject directories as required files. By **aoeu10**, pull request [#25](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/25), with CPU regression coverage.

- Worker cache cleanup handles login shells that reject unmatched globs; regression tests cover an empty cache and stale-file cleanup. By **mvandergrift**, pull request [#19](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/19).

- `tools/bench.py` uses the port the server actually listens on when neither `--url` nor `API_URL` is given: `PORT` from the
  environment, then from `scripts/local.sh` (the file the README says to put settings in), then the recipe's 8888. A pair that
  moved `PORT` no longer gets a page of `Connection refused` from the recipe's own bench. `--url`, `API_URL` and `PORT` keep
  their precedence. By **yume-arasaki**, pull request [#39](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/39); regression coverage also checks repeated assignments and avoids evaluating shell text.
- `zig/patches/0008-pool-window.patch` and `POOL` (empty: `CONTEXT`, as before): the shared pool may be larger than the window. A kept prompt holds its extent, so at the default 1,048,576
  positions three 386K-token conversations cannot all stay resident (issue [#16](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/16) is the picture case of the same
  placement). The RoPE tables are sized by the window now, not the pool (the kit's tables already hold 1,114,112 rows). The extra KV is host memory: about 0.9 GiB a rank per 1,048,576 positions
  (`POOL=2097152`: head idle `MemAvailable` 6.76 to 5.71 GiB, lowest during a cold 96K-token prompt 5.89 to 4.49 GiB; worker 8.63 to 7.43 and 8.60 to 7.33). The patch applies on its own. By **ezoushen**, pull request [#10](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/10).
- `zig/patches/0001` (the prefill indexer split between the two ranks) runs by default in prompt chunks that end at 65,536
  compressed keys or more (token 131,072), where the indexer's work outgrows the all-gather of its selections; below that the
  replicated loop runs as before. Cold prefill against the image without it (three alternating pairs, both images built on the
  head): +4.25% at 256K and +7.46% at 400K; 8K/32K prefill, decode and four streams within 0.9%. Replies keep their bits.
  `TF_DS_IDX_SPLIT=1` splits every eligible chunk as before, any other value turns it off. By **aaa4xu**, pull request [#35](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/35).

- `zig/patches/0010-rdma-idle-nap.patch` and `RDMA_IDLE_S` / `RDMA_NAP_US` (on by default; recipe 2 s quiet, 500 µs
  nap; the patch's engine fallback is 100 µs): the RDMA gather's proxy naps once the engine is idle instead of spinning a
  core on each rank (the logic of [TensorFold PR #27](https://github.com/bertholomus/TensorFold/pull/27), ported to the
  Zig ring). A decode round's gathers come microseconds apart, so they never see a nap; the first gather after a quiet
  spell waits at most one nap (0.5 ms at 500 µs). `RDMA_IDLE_S=0` keeps the stock always-spinning proxy for an A/B. The
  patch applies after 0001, 0002 and 0004-0006; `zig fmt --check` and `zig ast-check` pass. Measured on this pair with
  `RDMA_NAP_US=100`: the proxy thread used 11.2% (rank 0) and 8.8% (rank 1) over a 20 s window with the lane host idle,
  against ~100% a rank before. The Zig ring's two CQ polls per wake cost more than PR #27's Python line (3.9-5.2% at
  100 µs), so the recipe sets 500 µs; the wake rate falls 5x and the proxy should sit near 2% a rank. 2 s is enough that
  active decode never naps.
- `prepare.sh`'s "cannot mount ... over NFS" error shows the last four lines of docker's output, not only the last (which was always
  docker's "Run 'docker run --help'" line, never the reason); the README's NFS section says what to check (issue
  [#15](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/15), reported by **aoeu10**). The README's memory note now
  records the 464K-token head kill at `CONTEXT=655360` and keeps the 512K guidance (issue
  [#17](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/17), reported by **tanchunsiong**).
- `ABLIT=1`: the drafter drafts again (**sunlinhua-dotcom**, issue [#11](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/11) and
  [pull request #12](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/12); the same finding, with a second measurement
  on stock-vs-grafted decode, was reported by **Ye1806431561** in issue [#13](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/13)
  and pull request [#14](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/14), which relinks the unedited shards to stock instead;
  #12 is the one taken). The overlay's `apply_mia29_wo_b_graft.py` casts four MTP tensors from F16 to F32 for another
  engine; this one uploads `mtp.2.confidence_head.proj.weight` as stored and reads it as F16 (`draft.zig`), so from the F32 copy the
  confidence head computed garbage and the engine drafted 0.2-0.8 tokens a round while acceptance stayed high. `scripts/ablit_stock_dtypes.py`
  (prepare.sh, after the overlay, and once on a checkpoint prepared before) gives the four tensors stock's F16 bytes back after checking that
  each is a pure cast (`scripts/test_ablit_stock_dtypes.py`, run in the image, covers the give-back, the untouched hardlinked stock shard, the second run and the refusal); every other tensor, the 104 overlay tensors included, is left as it is, and the checkpoint's headers then match stock's.
  A checkpoint prepared before this rebuilds both ~106 GB weight files on the next start. **Measured on the pair** (the same F16 bytes written
  into both ranks' weight files in place; after and stock back to back, same script): ABLIT decode is back at stock's speed, default sampling
  50.8 -> 68.6 tok/s (stock 69.1, 99%), code 60.8 -> 114.8 (stock 110.8), prose 52.5 -> 70.7 (stock 75.1), structured 48.7 -> 142.1 (stock 137.8),
  single stream; 4 streams prose 104 -> 134.9 (131.0), code 112 -> 157.4 (155.6); acceptance equal to stock's.
  The script was run on copies of the real shards 38 and 39: four tensors given back, equal to stock's bytes, the other 9,788 equal to the
  overlay's, the originals untouched, a second run writes nothing; a tensor that is not a pure cast is refused (exit 1).
- `start.sh` re-reads the memory available on both Sparks for up to `MIN_AVAIL_WAIT_S` seconds (default 30; 0 reads once) before it
  refuses a start under `MIN_AVAIL_GIB`. Right after an image build or a large copy the page cache is counted as available only as it
  is written back: 111.1 to 111.6 GiB was read on a worker a few seconds after a build, 119 GiB once it settled, and the 112 GiB check
  refused a start the Spark could take. The README's `MIN_AVAIL_GIB` default reads 112, as `scripts/config.sh` has it (it said 109).
  By **ezoushen**, [pull request #7](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/7).
- `THINKING_BUDGET` (empty by default): passes `--thinking-budget` to rank 0's `tensorfold-native serve`, so a turn that would spend its whole `MAX_TOKENS` thinking
  has its think block closed after that many reasoning tokens and the answer continues (a request's own `thinking_budget` wins). Checked on the pair: a budget of 1,500
  gave about 1.5K reasoning tokens and a finished answer. README: the engine refuses a `top_k` above 56 (`TooManyCandidates`) and `top_k` 0 or -1.
  By **ezoushen**, [pull request #8](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/8).

- Issues #3 and #2 in the engine (patches, both **off or on as noted, not yet merged**): `zig/patches/0005-prefill-interleave.patch` (**Coinupbtc**,
  [pull request #5](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/5)) gives the streams already live decode rounds and their cancels between the
  chunks of a long prompt pass, `PREFILL_INTERLEAVE_MS` (default 0: off); `0006-image-prompt-cache.patch` lets a prompt with pictures resume and keep prompt states,
  keyed by the pictures' content (on; `TF_DS_IMAGE_CACHE=0` turns it off). The patches apply in order on the pin, and the engine's host tests pass with all five (21/21 steps).
  **Measured on the pair** (2026-10-19, image `exl3-tp2-8eb5919ff0a4`, interleave 250 ms): a 120K-token cold prompt no longer freezes a decoding stream (longest gap 1.3 s, was
  90 s; the prompt takes 99 s, was 91 s) and a cancel is answered 0.74 s after the client leaves, inside the other prompt's pass; a conversation with a picture resumes
  26,624 of 27,142 tokens on turn 2 (0.8 s, cold 14 s) and another picture with the same text stays cold; `tools/exact.py`: 31 of 31 cases IDENTICAL to the previous
  image (4 concurrent equal to the 4 solo, resumes, 100K prompt). `PREFILL_INTERLEAVE_MS` defaults to 250 (0: off).
  An earlier version of 0005 written here was dropped for the pull request's, which joins the Engram read-ahead only when another stream wants a round.
- memguard is looser (issue #4): the default floor goes from 4 to 2.5 GiB and a kill needs the memory to stay under it for `MEMGUARD_HOLD_S` (4)
  seconds without once coming back over it; under `MEMGUARD_HARD_GIB` (1) in two samples 0.25 s apart it still kills at once. A dip that
  recovers is logged with its length and lowest value, not killed. Measured here: a 120K-token cold prompt beside a decoding stream took
  the head to 3.3 GiB, over the old 4 GiB floor. The decision logic was tested with a fake `/proc/meminfo` and a stub `docker` (a dip that
  recovers, a sustained dip, a crash under the hard floor, flapping); no rank was killed or spared by it on the pair yet.
- Issues [#2](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/2),
  [#3](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/3),
  [#4](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/4) (reported by lukemdanastasi): `TF_REF` moves from
  `3ff3b2ac` to `629c524` (the branch tip of 2026-10-19). It brings `9f82099` (a long prompt pass lets streams near their
  `max_tokens` finish before the next pass; kept prompts hold their extent), `629c524` (a shared prefix no longer stales the first
  conversation's kept states) and the template and JSON-writer fixes. `zig/patches/0003` (cache placement) is removed: the engine does this
  itself now and the patch no longer applies. Image `tensorfold-dsv41:exl3-tp2-bd95cdfc712d`; the engine's host tests pass with patches 0001, 0002 and 0004
  applied (`zig build test`: 21/21 steps, 221/221 tests). **Served on the pair** (2026-10-19, `tools/smoke.py` passes): cold prompts of 131K and 262K
  tokens prefill at 1,608 and 1,868 tok/s; `tools/prompt_reuse.py` resumes 99-100% of a 159K and a 261K-token history after another
  conversation's request (1.5-1.9 s a turn). `MemAvailable` on the head (6.5 GiB after the load) fell to 4.9 GiB at 159K, 4.2 GiB at 261K and
  **3.3 GiB** while a 120K-token cold prompt prefilled beside a decoding stream: under the default 4 GiB `MEMGUARD_GIB` (this pair runs 2.5).
  Issue #3 is **not** helped by the pin: that decoding stream got no token for 90.1 s while the other prompt prefilled (16 tokens in 90 s). Not fixed, because they are engine behaviour: prompts with images run whole and keep nothing (#2); a prompt pass runs
  to completion before other streams decode and a cancel waits for it (#3, only the tip's narrow mitigation applies).
  For #4 `start.sh` now reports `MemAvailable` on both Sparks after the load and warns when it is within 3 GiB of `MEMGUARD_GIB`, and the
  README says what holds the memory above the floor (nothing at run time) and what to do on a shared head.
- First version: DeepSeek-V4.1-Flash-1017 EXL3 2.9 bpw on two DGX
  Sparks, TensorFold's native Zig engine with BertholomusAI's `dsv41` family (`deepseek-v41-zig` @ `3ff3b2ac`), their kit
  (`abe07c7`) and their weight-file tool (`deepseek-v41-zig-tp4` @ `5940208`). Scripts adapted from the GLM-5.3-Flash
  recipe. Not served yet: see the README's Status.
- From the GLM-5.3-Flash recipe: the node and NFS helpers, `stop.sh`, the start banner, the layered settings,
  `scripts/zig_flags.py` (run by `start.sh` against the image's `capabilities --json` before anything is stopped),
  `scripts/publish-image.sh` and the registry pull, the API checks in `tools/` (`toolcheck.py`, `needle.py`,
  `end_of_turn.py`, `anthropiccheck.py`), the Hermes Agent page and the `.github` templates. Not ported, because they read
  the GLM Python engine's `/health` counters or its prompt cache, patches or settings: `tools/hermes_benchmark.py`,
  the pool, kept-state, display-KV and CPU/GPU tests, the spill tier, `SHARED_PREFIX`, the three and four Spark scripts,
  and the Ablit weights. (`tools/prompt_reuse.py` is ported since, with its cached-token lookup adapted.)
- `model/chat_template.jinja` writes each piece of the prompt out as it is made instead of adding it to one growing
  string (fix by hashd1ve, issue #1): rank 0's host memory no longer grows with messages x prompt length (40K tokens in
  2,000 messages: +1,555 MiB before, +244 MiB after, as the issue measured). The rendered prompt is identical (3,000 random
  conversations compared on jinja2).
- `stop.sh` counts running requests from the native server's `/health` (`live.connections`).
- Served and measured on one pair of Sparks (README, Status). With sparkDash's real prompts:
  prefill ~2,140-2,180 tok/s from 8K to 64K prompts (2,000 at 256K), decode 74.9 tok/s (prose) and 109.9 tok/s
  (code) for one stream, 130.0 and 155.5 tok/s for four. `tools/bench.py`'s random-word prompts give less decode (55-61 tok/s, 113-117 for four): the drafter
  cannot predict them.
- Both GPUs must share one clock ceiling: a Spark locked at 1,800 MHz against 2,200 MHz on the other cost ~3-6% of prefill
  and ~3% of decode (TP=2 meets twice a layer, so the slower GPU sets the pace).
- Rank 0 reads Engram's tables from local disk (`HEAD_ENGRAM_DIR`): over NFS a random read took ~940 us against ~90 us
  locally, and prefill was ~690-890 tok/s instead of ~1,500-2,000.
- Memory safety: `scripts/memguard.sh` (kills a rank's container under `MEMGUARD_GIB`), the `MIN_AVAIL_GIB` preflight, setup
  stops a running server before it builds or downloads, and `HEAD_ENGRAM_DIR` is checked (both shards, exact sizes) before
  anything starts.
- `HEAD_NFS_SERVER` / `HEAD_NFS_VOLUME`: rank 0 reads the checkpoint over NFS through a docker volume (sshfs does not work:
  it lists files as type "unknown" and the engine skips them).
- `API_KEY=1`: an opt-in API key (off by default; the API is open on the network otherwise).
- `tools/bench.py`, `tools/smoke.py` and `tools/prompt_reuse.py`.
- Engine patches in `zig/patches/` (off by default; bit-identical to the unpatched image on 31 of 31 prompts): prompt-cache placement
  (`TF_DS_CACHE_PLACEMENT=1`, **on**: a resumed turn no longer misses the cache because another conversation's kept rows were in
  the way), a second Engram AIO ring (`TF_DS_ENGRAM_LANES=2`, off: 1.5-2.6% slower) and a prefill indexer row split
  (`TF_DS_IDX_SPLIT=1`, off: no measurable gain). `tools/exact.py` records and compares replies.
- `zig/patches/0004-call-gate.patch`: the engine enforces `tool_choice` `"required"` and a named function (taken from the spark1/spark2
  deployment's copy; built into the running image `exl3-tp2-7c9bf5d36350`: required, named, streaming and thinking-on requests
  return valid tool calls, auto/none/absent are unchanged).
- `RANK1_PROFILE` (rank 1 `--profile`); both GPUs must share one clock ceiling; each Spark can run from a local copy of the
  cache (no NFS), with `PREPARE=0`.
- `zig/patches/0064-dsml-opener-short-payload.patch` (always on): a tool-call block (`<tool_call>`, `<|tool_call>` or
  `<x:tool_call>`) whose payload opens with a DSML opener but is shorter than that opener and its closer together made
  the parser cut both from it, a slice past the payload's start; a safety-checked build panics there, and the served
  build has no such checks and reads out of bounds. Such a payload now reads as no DSML block, and the block is handled
  as any other tool-call block that is not a call. Every payload long enough parses exactly as before: the guard returns
  the same slice. Tests in `zig/src/server/tool_parse_test.zig` and, end to end through the chat, Responses and
  Messages routes, `zig/src/server/dsml_stream_test.zig`. The same fix as `0053` of the 4-Spark recipe
  ([pull request #50](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/50)). By **Hector Isaza ([hecisaza](https://github.com/hecisaza))**.
- `zig/patches/0065-dsml-value-holds-closer.patch` (always on): DeepSeek-V4.1 writes DSML parameter values unescaped, so
  a value can hold its block's own closer (a file about DSML). The parser ended the block at that closer, inside the value:
  the call was lost and the tags after the value reached the reply's text. The parse now reads a reply two ways,
  its blocks ended at their first closer and ended past any closer inside a parameter value, and takes the second
  reading only when it gives more calls after the call limit, so the reading taken never has fewer calls; on a tie, and
  for a block it cannot read, the first closer ends the block as before, and a reply whose blocks read the same both ways
  parses exactly as before. `TENSORFOLD_TOOL_STREAM` (read at startup) picks how a stream with tools sends the calls.
  `live`, the default, keeps `0048`'s live streaming (a call's header when its invoke name is whole, string values as
  they decode): at a closer inside a value the stream sends the value up to that closer, waits until the text says where
  the block ends and streams the rest of the value, and completes such a block's calls when the reply ends, only if the
  whole reply's parse returns exactly those calls (otherwise they stay open). A stream that hits `max_tokens` ends as
  `length` (Messages `max_tokens`, Responses `incomplete`) whatever calls it sent. A reply cut inside a call or a
  misformatted block can still leave a partial call, as before this patch.
  `hold` sends the prose up to the first tool-call opener and, when the reply ends, the rest of the content and the
  calls the whole reply has (the 4-Spark recipe's streaming): no partial calls, at the cost of the call's first bytes
  arriving at the reply's end. On a pair, The Grill's streamed fixed-tool step (a 41-token call): first tool bytes
  587/592 ms live, 813 ms hold (main 599 ms); a 14,896-character Write's first bytes at 0.8 s live, 45.7 s hold. In
  both modes the keep-alive ping counts the silence the client hears, and `/v1/responses` streams get it too; requests
  without tools and non-streamed replies are the same in both. Tests in `zig/src/server/tool_parse_test.zig`,
  `dsml_stream_test.zig` (the chat, Responses and Messages routes, every two-round split, replies cut by `max_tokens`,
  an end token or a stop string), `dsml_fuzz_test.zig` (6,000 random replies whose values hold the closer stream the
  parse's calls byte for byte) and `dsml_hold_test.zig` (`hold` against the hold-only build, event for event). The same
  parse as `0052` of the 4-Spark recipe
  ([pull request #49](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/49)); the
  live streaming is `0048`, by **[nuk3s](https://github.com/nuk3s)**. By **Hector Isaza ([hecisaza](https://github.com/hecisaza))**.
- `zig/patches/0066-load-prefetch.patch` (`TF_DS_LOAD_PREFETCH`, on; `0` turns it off): the rank cache is read ahead of
  the weight loader. The loader reads the entries it does not read as a span one at a time, in file order, each read
  waiting on the disk; eight threads now `pread` those parts of the file in 32 MiB chunks up to 4 GiB past the loader's
  furthest read and drop the bytes, so the loader's own reads come from the page cache. The weights are unchanged.
  This engine reads each layer's expert entries whole with direct reads, which the page cache does not serve, so the
  read-ahead skips them, and the gain is smaller than on the 4-Spark recipe: on a pair, each rank's weight file evicted
  from the page cache before each of three cold starts, rank 0 loaded in 34.9 s on average against 36.5 s without the
  patch (36.8 s with `TF_DS_LOAD_PREFETCH=0`); greedy replies identical, prefill, decode and The Grill's tool step
  unchanged. A `pread` cannot be interrupted, so on a hard-mounted NFS file an outage would hold the load's end until the
  read returns; the recipe reads its weight files from local disk. Tests in `zig/src/families/dsv41/weights.zig` (the
  plan; the threads read every planned byte before the loader, which reads the same bytes; the lead holds them back
  until the loader's reads move it; finish while they wait; a chunk past the file's end; a read that fails). The 4-Spark
  recipe's `0046` ([pull request #20](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/20)),
  by **[shalk3](https://github.com/shalk3)**; ported by **Hector Isaza ([hecisaza](https://github.com/hecisaza))**.
- `zig/patches/0067-orphan-dsml-closer-diagnostic.patch` (always on): a reply whose whole answer is DSML closing tags (both
  spellings) and whitespace, with tools offered, gets `tensorfold.tool_parse_warning: "orphan_dsml_closers"` in the whole
  reply, in a chat stream's finish chunk and in a `/v1/responses` stream's final response (Messages carries no
  `tensorfold` fields), and a log line with the reply id. Diagnostic only: content, token ids, usage and the finish reason
  are unchanged, no call is invented and no retry started. The check reads the answer the finish parses (after the think
  split, or the Harmony split with thinking off), which for such a reply holds no opener, so the parse returns no call in
  either `TENSORFOLD_TOOL_STREAM` mode. On a pair, ordinary and tool-call replies logged no warning. Tests in
  `zig/src/server/output_diagnostics.zig` and `zig/src/server/dsml_stream_test.zig` (the three routes, live and hold,
  whole and streamed, thinking on and off, with and without tools, ended by the end token or cut by `max_tokens`, and
  Harmony answers: every reply the same with and without the diagnostic once ids and times are set aside). `0043` of the
  4-Spark recipe ([pull request #32](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/32)),
  by **[SvangenStudios](https://github.com/SvangenStudios)**; ported by **Hector Isaza ([hecisaza](https://github.com/hecisaza))**.
- `zig/patches/0068-rdma-proxy-cpus.patch` (off unless set): `TF_DS_RDMA_CPUS` pins the RDMA ring's proxy thread to one
  CPU. The proxy busy-polls while the ranks decode and holds a core at 100%; unset, it keeps the affinity it inherits, as
  before. The value is read as on the 4-Spark recipe, `a,b,c` in the four-node order; the pair's one proxy takes the
  first, so `TF_DS_RDMA_CPUS=0` pins it to CPU 0 (on a GB10, CPUs 0-4 and 10-14 are Cortex-A725 at 2.8 GHz, 5-9 and 15-19
  Cortex-X925 at 3.9 GHz). A word that is not a CPU number, or a CPU the kernel refuses, leaves the proxy unpinned with no
  message. The proxy thread is named `tf-rdma-proxy`, so `ps -L` shows it and `taskset -pc <tid>` shows where it runs.
  The main thread is not pinned. `start.sh` forwards `TF_DS_*` to both ranks, so `export TF_DS_RDMA_CPUS=0` in
  `scripts/local.sh` is enough. On a pair, one run per setting under a four-stream load, the proxy pinned to a
  Cortex-A725 core showed no large temperature change (the thread that drives the GPU also holds an X925 core at 100%),
  so the default stays unpinned. Tests in `zig/src/families/dsv41/rdma_env.zig` and `rdma.zig`. The setting comes from
  `0001` of the 4-Spark recipe, by Mia's AI Lab, after **[making](https://github.com/making)**'s measurement there
  ([#40](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/issues/40)): 59-67 °C pinned
  against 70-81 °C unpinned with three proxies on a four-GB10 ring, no throughput change. Ported by **Hector Isaza
  ([hecisaza](https://github.com/hecisaza))**.
