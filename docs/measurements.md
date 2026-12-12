# Status and measurements

What was checked on a pair of Sparks, and how it was measured. The headline decode and prefill numbers are in the [README](../README.md#performance).

## What is checked

- `DRY_RUN=1 ./start.sh` prints the link it found (on a pair of Sparks) and both ranks' docker commands; `./stop.sh`
  and `scripts/*.sh` pass `bash -n`.
- The kit's RoPE tables, made from this checkpoint's `config.json`, match the kit's recorded sha256 (4 of 4), and the
  token map made from its `tokenizer.json` is byte for byte the one the kit's Engram fixtures were recorded with.
  `scripts/prepare.sh` checks both on every run. The checkpoint holds all 43 `gate.bias_vl` tensors (F32) the image
  routing bias is made from.
- `zig/Dockerfile` builds (the image of 29 October 2026, `tensorfold-dsv41:exl3-tp2-7d71dcdf7f2f`, 24.9 GB, about 6 minutes of Zig compiling on a
  Spark): `tensorfold-native`, `tf-dsv41-lanes`, `tf-dsv41-rank-cache` and the three inputs' scripts are in it.
- On the pair, with that image (29 October 2026, engine `fbbc971` and the 33 patches, `TF_FILL_CHUNKS=4 TF_FILL_FIRST=4
  TF_FILL_CUT_IN=8192`): the replies of the 39 prompts of `tools/exact.py` (through 100,000 tokens, cached resumes, 8 concurrent
  against the same 8 alone) are identical to the previous image's; `tools/validate.py` passes (text, thinking, tool call, tool
  result, image, a 21,875-token prompt, 8 of 8 concurrent replies equal to their solo runs); two 30K-token cold prompts at once
  with short requests arriving during both (1.2-3.5 s each) and a client leaving mid-prompt leave the pair healthy; a short
  request sent 8 s into a 70K-token cold prompt takes 3.84 s (26 s without the `TF_FILL_*` switches).
- On the pair, with `tensorfold-dsv41:exl3-tp2-9d0f4a04af7f` (2 November 2026, engine `fbbc971` and the 34 patches with `0046`, 24.9 GB,
  the recipe's default settings): `tools/claims/0046-server-get-delete-body-discard.sh` exits 0. On `7d71dcdf7f2f` it exits 1: the request
  after a body-carrying `GET` answers `501 Unsupported method ('probe=0044&scanner=1GET')`. The replies of the 39 prompts of
  `tools/exact.py` are identical to those of `7d71dcdf7f2f`, recorded the same day with the same settings; `tools/smoke.py` passes, and so
  does `tools/validate.py` (its video check skipped: no PyAV where it ran). After the load, 6.3 GiB was available on the head and 8.0 GiB on
  the worker. Chunked and malformed bodies were not tried, replies were not compared with `DRAFTS=0`, and speed was not re-measured.
- `tf-dsv41-rank-cache` plans the TP=2 split: run on a copy of the real headers (tensor bytes left out) of an earlier 43-shard
  2.9 bpw EXL3 checkpoint with the same tensor widths, it gives each rank 143,770 entries and 98.9 GiB, the ~98 GiB a
  Spark the weights need. (Not re-run on the 39-shard checkpoint.)
- `DYNAMIC_YARN` (`zig/patches/0124`), on the pair with `tensorfold-dsv41:exl3-tp2-c16d81aba515` (10 December 2026, `TF_DS_LOOP` off,
  no other traffic): with `DYNAMIC_YARN=0` the 39 `tools/exact.py` replies match the previous image's except `len_100000`, which also
  differs between two runs of the same image. With `DYNAMIC_YARN=1` and `TF_DS_DYNAMIC_YARN_RESERVE=2097152` (every conversation on
  factor 16) all 39 are identical to `DYNAMIC_YARN=0`, and `tools/bench.py` decode is 58.2 tok/s, 4 streams 119.0 tok/s (off: 57.3 and
  116.7), so the extra glue costs nothing measurable. With the default reserve: all intra-run `tools/exact.py` checks pass (solo equals
  concurrent, repeats and cached resumes agree, resumes hit the cache); needles 15/15 (8K, 32K, 100K, 200K, 400K tokens at depths 0.1,
  0.5, 0.9; 400K took 158 s to the first token); prefill 8K/32K/128K 2,554/3,273/3,010 tok/s (off 2,564/3,294/3,061); `tools/yarn_eval.py`
  123/130 against 121/130 off (multi-key retrieval 80/80 both, variable tracking 4/10 against 2/10, short answers 39/40 both). Decode
  with the default reserve (56.3 tok/s) is not comparable: the replies differ, and with them how many drafted tokens are accepted.
  At `CONTEXT=1048576` (same image, `TF_DS_LOOP` off): needles at 957,866 tokens are 3/3 both ways (depths 0.1, 0.5, 0.9; 364-480 s to
  the first token either way; such a prompt takes factor 16 with the switch on too). `tools/yarn_grow.py`, a conversation that grows
  from 439,415 tokens (factor 8 with the switch on) to 938,742 (factor 16), retrieves both needles both ways; its second turn resumes
  438,272 cached tokens and takes 279.7 s off, but runs whole and takes 463.1 s on: crossing a factor boundary costs one prefill of the
  conversation so far (183 s here; the first turn's own time). That is the most re-rotating kept keys to the new factor could save,
  once per boundary crossed (~49K, ~115K, ~246K, ~508K prompt tokens with the default reserve).
- The ports of [PR #152](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/152) (closed, unmerged,
  wufeng3689-star) `0074`/`0075` as `zig/patches/0125`–`0128`, A/B'd on the pair with `tensorfold-dsv41:exl3-tp2-4cee7fc425d5`
  (10 December 2026, `pr152-ports`) against main's `tensorfold-dsv41:exl3-tp2-c16d81aba515`, both in the production loop
  configuration (`TF_DS_LOOP=2`, `TF_DS_LOOP_MODE=effort_think`, `TF_DS_LOOP_CD_REF=prev`, `TF_DS_LOOP_CD_OMEGA=0.15`, the
  r5a-000300 adapters, `TF_DS_LORA_BF16=1`): `tools/exact.py` ran twice on main and three times on the ported image (five
  records, all intra-run checks pass on all five); 32 of the 39 replies are identical across all five, and the seven that
  differ also differ between runs of the same image — `conv_A2` (a 16-token tie) flips on both, `conv_C1`/`conv_C2` differ on
  the ported image's third run with the same prompt and no cache involved (`conv_C2` embeds `conv_C1`'s reply), `len_30000`
  flips on the ported image's second run, `len_100000` (the known flaky one above) on main's second run, `resume_2` shows
  three variants on both images, and `len_50000` splits by image (`f11b` on main's two runs, `8173` on the ported image's
  three) — but both images produce both variants of that tie pair across the len cases (`len_30000` yields `8173` on four
  runs and `f11b` on one, `len_50000`'s `f11b` runs are main's), so it is the same run-dependent tie, not a patch effect. No
  reply is attributable to the patches. `tools/bench.py` (thinking off, temperature 0): decode 1 stream 58.8 tok/s on main
  against 56.6–59.8 on the ported image across four bench runs, 4 streams 115.8 against 116.1, TTFT ~0.19 s both — within
  the tool's own few-percent noise; `0127`'s saved ~102 MiB of shared-weight reads per step on looped LoRA layers does not
  move decode on this pair, and `0128` only reduces the number of decode graphs. An effort-switch probe (one conversation,
  low then high and high then low, temperature 0, ~8K-token prose prompts, four directions) resumes 6,144 tokens on the
  same-effort second turn on both images, with byte-identical replies, and gets 0 on the effort-switched turn on both
  images: this fork's chat template renders "Reasoning Effort: N" inside the system message, so a switched turn's prompt
  diverges from the kept prefix at the system block whatever the loop policy says — `0126`'s cross-policy gate (paired with
  `0125`'s identity bytes) is a latent correctness fix here, not an observable win.

## Measurements

Speculative decoding's speed depends on how well the drafts guess, and repetitive filler (a word or a sentence repeated
to reach a length) is far easier to guess than real text: comparing two packs or two settings on filler moved the
measured speed by 30-60 % where natural prompts moved it by about 0 % (issue #92). Compare on natural prompts, and give
the draft acceptance rate next to the speed.

Served and measured on one pair of Sparks (the head also runs a desktop and ~18 small containers; the worker is otherwise
idle). Two sets of numbers, from two tools: sparkDash (the README's tables) and `tools/bench.py`.

An earlier sparkDash run, with one Spark's GPU locked at 1,800 MHz (the other at 2,200), read prose 74.6 and code 108.1
tok/s for one stream, 140.6 and 152.7 for four, and prefill 2,008-2,062 tok/s from 4K to 64K prompts (1,877 at 256K).

**`tools/bench.py`** (thinking off, temperature 0, random-word prompts so no prefix cache is hit and the drafter has little
to predict; medians of one or two repetitions, so differences of a few percent are noise):

| | Result |
| --- | --- |
| Prefill, 2K / 8K / 30K / 100K-token prompts | ~1,500-1,600 / ~1,960 / ~2,000 / ~1,950 tok/s (TTFT 1.2 s / 3.9 s / 14.4 s / 49 s) |
| Decode, 1 stream | 55-61 tok/s |
| Decode, 4 streams together | 113-117 tok/s |
| Drafting (DSpark) | ~2.2-2.4 tokens a round on random-word prompts (about 50 of 88 and 58 of 93 drafted tokens accepted) |

The lower `bench.py` decode numbers are the prompt, not the engine: real text drafts much better than random words.
`bench.py` talks to `--url`, else `API_URL`, else `PORT` from the environment, else a literal `PORT` assignment in `scripts/local.sh` (8888 otherwise), so it
follows a pair that moved the server off the recipe's default port.

These need **Engram's tables on local disk on both Sparks**: with the head reading them over NFS (`HEAD_ENGRAM_DIR` unset
and a remote `HF_CACHE`) a random 4 KiB read took ~940 us against ~90 us from local disk, and prefill was ~690-890 tok/s.
BertholomusAI's figures for the earlier checkpoint on two Sparks (decode 89.8 / 59.0 / 106.6 tok/s for code / prose /
structured, 4 streams 118.9 tok/s together, prompts at ~2,400 tok/s up to 128K) are the reference these are compared with:
with real prompts decode is above them (one stream: prose 80.7 against 59.0, code 118.1 against 89.8; four streams:
154.0 for prose and 166.1 for code against 118.9), and prefill is ~10-11% under them from 8K to 64K prompts (~2,136-2,155 against ~2,400 tok/s).

A needle-in-a-haystack test at `CONTEXT=524288` (`tools/bench.py --suite needle`, a passphrase hidden at 10%, 50% and 90%
depth of a 479,012-token prompt) found it 3 of 3 times; each prefill took ~280 s (~1,710 tok/s). The head's lowest free
memory during it was 2.67 GiB, 0.17 GiB above the 2.5 GiB floor `memguard` was set to, so a 512K window is the practical
limit for a head that carries ~6 GiB of other software. A reported run at `CONTEXT=655360` (issue #17; 4.9 GiB free after the load on
a head with its other services stopped) fell under the 2 GiB floor for the 4 s `MEMGUARD_HOLD_S` and had rank 0 killed on a turn
that took a cache-hit history from 408K to 464K tokens: the head's free memory falls as a history grows (see the CHANGELOG: 6.5 GiB after
the load, 4.9 at 159K tokens, 4.2 at 261K), and a larger `CONTEXT` only allows longer histories than the head can carry. Keep `CONTEXT` at 524288 or less on
such a head, or free more of its memory first. A 100K-token prompt also ran without errors at the full
1,048,576-token window (3.14 GiB free at the lowest) and at 524,288 tokens.

**Engine patches** (`zig/patches/`; `zig/patches/README.md` lists them). The indexer split runs by default in chunks ending at token 131,072 or later; idle RDMA back-off is also enabled. EAQ v1.1's mixed-pack loader (`0024` + `zig/patches-inputs/0001`), its BF16 -> f32 widen (`0025` + `zig/patches-inputs/0002`) and its plain-linears row padding (`0026`, `TF_DS_PLAIN_ROWS`) are automatic. The recorded token-hash checks cover 31 prompts through 100,000 tokens, cached resumes and four concurrent streams. Each switch is a `TF_DS_*` or `TF_RDMA_*` variable, which
`start.sh` gives to both ranks, and each was tested on its own:

| Switch | Result |
| --- | --- |
| `TF_DS_CACHE_PLACEMENT=1` (gone) | Measured on the earlier pin: in the three-conversation scenario conversation B's second turn used to miss the prompt cache and re-read its whole 6K-token prompt; with the patch it reused 4,096, with an identical reply. The pin is now `629c524`, whose engine places kept states itself (a conversation sharing a prefix copies the shared rows to a free extent); the patch was removed and the scenario was not re-measured on it. |
| `TF_DS_ENGRAM_LANES=2` (gone) | A second I/O ring for the prompt's Engram reads; it was bit-identical but prefill 1.5-2.6% *slower* from 8K to 131K. Since the pin moved to `fbbc971` the engine's own `TF_DS_ENGRAM_LEAD=1` (`9673a5e`) reads each Engram layer's prompt rows a chunk ahead on a reader of its own, on the same second ring, and `0002` is gone. |
| `TF_DS_IDX_SPLIT` (unset: from 131,072 tokens) | Splits the prefill indexer's rows between the two ranks and all-gathers their selections. Bit-identical. The indexer's work grows with the history and the gather's does not, so it pays only in long prompts: with the switch unset it runs in chunks that end at 65,536 compressed keys or more (token 131,072 of a ratio-2 layer) and below that the replicated loop runs as before. Cold prefill against the image without it, three alternating pairs each: **+4.25% at 256K** (1,976 to 2,060 tok/s) and **+7.46% at 400K** (1,874 to 2,014 tok/s, TTFT 213 to 198 s); 8K/32K prefill, decode and four streams within 0.9%. `1` splits every eligible chunk (earlier: no measurable gain up to 128K), any other value turns it off. Both ranks must agree or the pair hangs: `start.sh` gives the variable to both. |
| `TF_RDMA_IDLE_S` / `TF_RDMA_NAP_US` (on by default) | The RDMA gather's proxy naps when the engine is idle instead of spinning a core on each rank (the logic of [TensorFold PR #27](https://github.com/bertholomus/TensorFold/pull/27), ported to the Zig ring). Recipe defaults: 2 s quiet, then 500 µs between looks; the patch's engine fallback is 100 µs if `TF_RDMA_NAP_US` is unset. `TF_RDMA_IDLE_S=0` restores the stock always-spinning proxy. A decode round's gathers never see a nap. Measured on this pair with 100 µs: 11.2% (rank 0) and 8.8% (rank 1) idle, against ~100% before; at 500 µs the wake rate falls 5x, putting the proxy at about 2% a rank, with at most 0.5 ms on the first gather after a quiet spell. |
| `TF_DS_SHORT_RESERVE_LANES` / `TF_DS_SHORT_MAX_TOKENS` (`0097`, off by default: `0`, `40960`; measured with 2 lanes of 8 and 40960 tokens) | Reserves execution slots for short requests (latched at admission) and lets a short request bypass pool-blocked long jobs (`error.ContextFull`) in `LaneHost.admitOne`. Isolated A/B on the 2x DGX Spark pair (`PARALLEL=8`, `MAX_TOKENS=16384`, `TF_FILL_CHUNKS=1`, `TF_FILL_FIRST=1`, `TF_FILL_CUT_IN=8192`, `SPILL_GIB=64`, `KV_SHARD=1`; 2 cold reps per setting; 8 concurrent 10K-prompt/1024-tok essay requests + 4 staggered short queries arriving at 32s): short TTFT P95 dropped **58.38s -> 5.53s** (-90.5%, 10.56x faster; mean 17.02s -> 3.25s, median 4.49s -> 3.06s), with `burst` and single-long-prefill `cut_in` flat (+0.1% / +0.4%). Trade-off when long concurrency hits `8 - 2 = 6`: the 7th & 8th long requests wait, raising long-request P95 TTFT **52.24s -> 87.12s** (+66.8%), mean TTFT 26.67s -> 35.62s (+33.6%), P95 total 100.44s -> 111.82s (+11.3%), aggregate decode 88.34 -> 79.24 tok/s (-10.3%). Bit-exactness: identical salt runs produce the same 64K prefill token hash (`6ff8657fd5e5`). |
| `TF_DS_FAST_HEAD` (`0129`, off by default) | In TP2 each rank packs its half-vocab top-`k_pack` logits on the device and gathers those pairs instead of the full-vocab FP32 logits (~1 MiB/rank/round of DtoH saved); the host merges both ranks' lists, greedy takes the merged top-1 (same tie-break, exact) and sampled rows draw from the merged candidates exactly as 0123's device path does (`choose` consumes exactly the top `top_k`). Ported from PR #152 patch 0077 (@wufeng3689-star). Measured on the 2x DGX Spark pair in two interleaved A/B batteries (production config, `bench.py`/`sampled_bench.py`/`tools/exact.py`): 4-stream aggregate greedy decode **+5.3%** (campaign, 119.0 vs 113.0 tok/s, all runs above all base runs) and **+2.6%** (confirm re-run, 116.3 vs 113.3, again no overlap — 7 runs vs 7, none crossing); single-stream greedy decode flat (-4.6% / +3.7%, inside the ±4-6% noise band); single-stream sampled code decode +6.1% and +5.7% (t=0.7, both batteries), sampled prose and multi cells within session variance. Distribution gates: first-token and all-positions total variation 0.0000 (chi² p = 1.0), 39-case exact records show no systematic difference. |
| `TF_FILL_*` cut-in vs `PREFILL_INTERLEAVE_MS=2000` (issue #84, second half) | Live on the pair, production `local.sh` (`1f7cebb`, image `28f9bd0c2391`; `KV_SHARD=1`, `STEP_AHEAD=1`, `PARALLEL=6`, short-request lanes, loop adapters), one fresh launch per arm, the `TF_FILL_*` arms set by env at restart. **A short request during a long cold pass**: one streaming decoder runs, a 196,424-token cold prompt starts 6 s in, a 25-token request ("capital of France", streamed) 8 s after it. Production: the short request's first token at **118.07 s** (it waits for the whole pass; the same with no decoder running: 55.9 s), the long pass 125.9 s, the decoder 13.0 chunks/s during it (30.5 before). `TF_FILL_CHUNKS=1 TF_FILL_FIRST=1 TF_FILL_CUT_IN=8192` with `TF_FILL_ROUNDS` 4 / 16 / 32: short request **0.17 / 0.78 / 1.06 s**, long pass 79.6 / 102.1 / 127.8 s, decoder 2.8 / 8.1 / 12.7 chunks/s; the decoder's longest gap 1.5-1.8 s in every arm. The long pass alone (no other stream, `ROUNDS=4`): 64.1 s against 63.7 s, the same reply (sha `f11b1894fc37`). **Steady decode, nothing prefilling** (512 tokens, temperature 0, thinking off, 3 reps; per-stream / aggregate tok/s), production vs `TF_FILL_*` (`ROUNDS=16`): prose x1 57.8 / 57.9 vs 58.9 / 59.0; prose x4 30.1 / 116.9 vs 30.6 / 117.7; code x1 87.6 / 87.8 vs 87.2 / 87.4; code x4 43.1 / 163.6 vs 42.6 / 162.4 — within noise. **Agent continuation turn** (`TF_FILL_CHUNKS` turns `STEP_AHEAD` off): ~29.5K-token context, a reply, 3 s pause, the next turn's latency: after a 300-token reply 1.03 vs 0.97 s, after a 2,500-token reply 1.82 vs 1.85 s (both arms resumed at 28,672 cached tokens). So the switches bound a new request's wait at no cost to steady decode or to the long pass; `ROUNDS=32` keeps the decoding stream's share during the pass as `PREFILL_INTERLEAVE_MS=2000` did. Recommended for a mixed deployment: `TF_FILL_CHUNKS=1 TF_FILL_FIRST=1 TF_FILL_CUT_IN=8192 TF_FILL_ROUNDS=32` (`scripts/local.sh.example`). A request longer than `TF_FILL_CUT_IN` uncached tokens still waits for the pass ahead of it. |
| `TF_DS_T25_DRAFT_CAL` (`0050` + its fix `0134`, off by default; issue #146) | Applies to this recipe's drafting: the DSV4 lanes engine's MTP head drafts are granted by the window allocator that `0050` scales (rank 0 printed 4,817 `TF_DS_T25_CAL_LOG=1` lines in one run). Live A/B on the pair, production `local.sh` (`STEP_AHEAD=1`, loop adapters, `TF_DS_FAST_HEAD=1`, `PARALLEL=6`), one fresh launch per arm, sparkDash's decode bench reproduced (its prose prompt, with `Request ID: decode-<i>` at 2+ streams and alone as "prefixed x1"; its first N code tasks; 400 tokens with `min_tokens`/`ignore_eos`, temperature 0, `top_k` 20, thinking off; aggregate tok/s = all tokens / first-to-last token; median of 3 waves in alternating order, drafted/accepted summed over them; 0 cached prompt tokens and no foreign requests in any wave). Arms: `0134` image (`e887a51`) unset; the image before `0134` (`8a5c443`, which also lacks the unrelated `0131`-`0133`, `0135`, `0136`) at `w=0.05`; `0134` at `w=0.05` (both `w=0.05` arms with `TF_DS_T25_CAL_LOG=1`). Prose x1 74.77 / 76.30 / 76.11; prefixed x1 72.97 / 69.88 / 72.77; **prose x2 105.78 / 67.47 (12 drafted, 0 accepted) / 108.85**; **prose x4 143.67 / 101.04 (16 / 0) / 142.09**; code x1 104.73 / 95.77 / 107.06; **code x4 153.52 / 97.15 (two of three waves had two streams stalled at ~25 tok/s) / 154.13**. Before `0134` the log showed 98 verifies at `cal 0.200` (the floor) and the stall the issue describes; with `0134` none of 4,817. Replies are identical across all three arms (one stream of code x4 varies between waves in every arm). With the fix, `w=0.05` is within noise of unset (-1.1 % to +2.9 %): keep it unset. |
| `TF_DS_FUSED_CONF` (`0130`, off by default) | Fuses the draft-confidence gather + convert + dot into one kernel (`tf_ds_dspark_conf_kernel`) and runs the drafter's head matmul on `N * steps` rows instead of `N * chunk_rows` when `steps < n`. Ported from PR #152 patch 0077 (@wufeng3689-star); this fork's `round_ms`/`draft_ms` tables are kept. Not bit-identical: the fused kernel accumulates in a different order than cuBLAS `xv` (last-ulp confidence difference; the confidence only scales the draft survival calibration prior, greedy output unaffected). Same batteries as above: 4-stream aggregate greedy decode **+2.0%** (campaign, 115.3 vs 113.0) and **+4.4%** (confirm, 118.2 vs 113.3, all runs above all base runs); single-stream decode +1.2% / +4.6% (noise band); sampled multi cells not resolvable at this effect size (base arm itself drifts up to +18% between batteries on code cells); distribution gates TV 0.0000, exact records no systematic difference. |
| `KV_SHARD_DECODE=auto` + `TF_DS_KV_SHARD_COST` (`0022`; decode mode off by default: `fetch`) | The KV shard's decode mode per round: `fetch` packs each rank's held rows and collects the peer's (one ring exchange a layer); `owner` sends queries early, runs the second masked pass and exchanges outputs (four ring transfers plus two waits); `auto` picks per round from `TF_DS_KV_SHARD_COST`'s nine ns coefficients (fetch_fixed,fetch_row,owner_fixed,owner_row,pass_fixed,pass_row,mask_row,copy_fixed,copy_kib; defaults are the engine's estimates, not measurements). Measured on the 2x DGX Spark pair, production config (image `28f9bd0c2391`, `PARALLEL=6`, `KV_SHARD=1`, RDMA ring on; 11 December 2026, branch `kv-shard-decode-auto`). Clean A/B (decode + multi x1/x4/x8, 3 reps of 512 tokens, one fresh launch per arm): fetch 57.50 / owner 58.41 / auto 54.86 tok/s decode — the default coefficients' formulas pick the owner side at every stream count (e.g. x1: 27.2 vs 33.3 us a layer) and that arm was the slowest. Per-phase clocks (`TF_DS_CLOCK_MARKS=4`, rank-1 profile, multi x1/x2/x4/x6, 3 reps of 512 tokens, one launch per cell, all arms profiled alike): the shard-decode section per round is **1245 / 1363 / 1845 / 2403 us for fetch vs 2707 / 3264 / 3709 / 4359 us for owner** (38 compressed layers) — fetch's exchange costs ~11-17 us a layer a round against owner's ~51-68, so the defaults invert the choice. Fitting the nine coefficients to the measured sections gives `TF_DS_KV_SHARD_COST=3250,1750,18995,1125,22305,1150,1150,2000,0`. Validation (auto + tuned costs, same protocol): fetch chosen on **every round** (auto_fetch 799 / 853 / 910 / 941, auto_owner 0), aggregate tok/s **57.66 / 84.50 / 118.05 / 139.67** against fetch 56.77 / 82.87 / 117.59 / 137.36 and owner 57.99 / 82.40 / 115.42 / 135.94 — at or above both fixed modes at every stream count (+0.4 to +2.7% vs the better of the two; the one exception, x1 at 57.66 vs 57.99, is inside the ±2% launch-to-launch noise), TTFT 0.159 / 0.216 / 0.384 / 0.436 s against fetch 0.161 / 0.291 / 0.488 / 0.433 and owner 0.162 / 0.278 / 0.333 / 0.821. End to end fetch and owner sit within ±2% at every stream count (the shard section is a few percent of a 30-60 ms round), so the tuning's value is that auto's per-round choice now matches the measured exchange costs where the defaults chose the dearer mode at every count measured. Both ranks must get the same `TF_DS_KV_SHARD_COST` (a disagreement refuses the pair): `start.sh` gives the variable to both. |

Two limits of BertholomusAI's engine, reported in issues [#2](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/2) and
[#3](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/3), are patched here (`zig/patches/0005`, and `0006` until the pin moved to `fbbc971`, whose `3de79d8` does it), and measured on the pair
(engine `629c524` + patches; the replies of 31 `tools/exact.py` prompts, 4 concurrent among them, are identical to the previous image's):
- **A prompt pass no longer freezes the other streams** (`0005`, by Coinupbtc, pull request #5; `PREFILL_INTERLEAVE_MS`, 250 by default, 0 turns it off): between two
  chunks of a long prompt pass, the streams already live get decode rounds and their cancels are taken. A 120K-token cold prompt used to leave a decoding
  stream without a token for 90 s; now its longest gap is 1.3 s, and a cancel is answered 0.74 s after the client leaves, in the middle of the other
  prompt's pass. The cold prompt itself takes about 10 % longer (99 s against 91 s).
- **A prompt with pictures resumes and keeps prompt states** (`0006`, the engine's own `3de79d8` since `fbbc971`; `TF_DS_IMAGE_CACHE=0` turns it off): the cache keys the pictures' positions by the
  picture's content. With a picture first and 27K tokens after it, turn 2 resumed 26,624 tokens in 0.8 s (cold: 14 s); another picture with identical text was
  cold, and the first picture again hit with a byte-identical reply.
`ENGINE=jl` interleaves prompt pieces with other slots' decode (`TF_DSV41_PREFILL_PIECES`); its image prompt reuse was not tested here.

What is **not** checked: video input (`tools/validate.py` skips it where PyAV is missing); other cabling, hardware or a head with
less memory to spare; days of uptime; the spill tier and KV sharding on the current image (both are off in the deployment it was
checked in); and the engine's behaviour at the memory floor under heavy concurrent long prompts (the watchdog exists because
that can freeze a Spark; see [Memory and safety](memory-and-safety.md)).
