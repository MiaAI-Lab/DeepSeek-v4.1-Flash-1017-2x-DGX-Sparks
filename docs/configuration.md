# Configuration

Settings come from the environment, `scripts/local.sh` or `.env`; the defaults and their notes are in
[`scripts/config.sh`](../scripts/config.sh). The ones you are likely to touch:

| Setting | Default | |
| --- | --- | --- |
| `EAQ_V1_1` | 0 | `0`: EAQ v1 (the recommended pack); `1`: the experimental EAQ v1.1 mixed pack (27 BF16 indexer/compressor linears; the image's mixed-pack loader handles them) |
| `MODEL_ID`, `MODEL_REVISION` | `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` @ `45ee5d0f` | the checkpoint. `EAQ_V1_1=1` selects `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw` @ `aee640e2`; an explicit `MODEL_ID`/`MODEL_REVISION` wins. The Hugging Face cache is keyed by the repo's name and revision: a copy under another name or revision is not found under the default, and `scripts/prepare.sh` would download 196 GiB. It stops when the disk cannot hold that. To keep serving a copy you have, set both to what `~/.cache/huggingface/hub` holds. v1.1's 27 BF16 linears load through the image's mixed-pack loader (`zig/patches/0024` + `zig/patches-inputs/0001`); the load prints `mixed pack: 27 float linears`. An EXL3-only pack (EAQ v1) has no plain entries and takes the old path |
| `ABLIT` | 0 | `0`: stock Mia EAQ 2.9 bpw; `1`: apply the matching gated Keys overlay; requires your HF token and repository access (see [Abliterated mode](abliterated.md)) |
| `ABLIT_REVISION` | `0bdc2036113c4fdda38ef6005b3cbc0bc0dfa0f0` | pinned Keys overlay and application script; full commit hash |
| `HF_TOKEN` | unset | Hugging Face read token for downloads; alternatively authenticate with `hf auth login` on the head |
| `CONTEXT` | 1048576 | a request's positions at most; rank 1's `--pool` follows it, or `POOL` |
| `POOL` | empty | positions the streams' extents and kept prompts share, when more than `CONTEXT` (empty: `CONTEXT`; not below it; `zig/patches/0008`): more long prompts stay resident and more long requests run at once. A request still stops at `CONTEXT`. Its KV caches grow with it, about 0.9 GiB a rank per 1,048,576 positions, in host memory: at `POOL=2097152` the head's idle `MemAvailable` went from 6.76 to 5.71 GiB and its lowest during a cold 96K-token prompt from 5.89 to 4.49 GiB (worker: 8.63 to 7.43 and 8.60 to 7.33), so measure the head's headroom before raising it. With `KV_SHARD=1` the same `POOL` is cut into one part a Spark (each must hold a whole `CONTEXT` window; empty: the pool sharding needs, 2101248 at the 1M window), and each Spark keeps only its own part's compressed KV: about half the KV memory a Spark for the same `POOL` (measured at 2,101,248: 1,062 MiB a rank against 1,783 MiB replicated) |
| `PARALLEL` | 4 | requests at once (the engine's streams, 1 to 16; the family was measured at 4) |
| `ROUND_ROWS` | empty (16) | the decode round's rows at most (`TF_DS_ROUND_ROWS`, both ranks alike; the pinned kit has row kernels through 16, issue #23 — 17..32 variants are a later kit) |
| `THINKING`, `REASONING_EFFORT` | 1, empty | think first unless a request turns it off; `low` / `medium` / `high` / `xhigh` / `max` as the default effort. The pinned engine maps `high` to 75, `xhigh` to 88 and `max` to 100; the HTTP field accepts the named efforts, not arbitrary integers. For agent jobs that loop at `max`, try `high` with the same request and compare both reasoning and tool-call output (#33, #37); these reports alone do not establish that quantization caused the loop |
| `THINKING_BUDGET` | empty | reasoning tokens a reply may spend before the engine closes the think block itself and lets the answer continue (`--thinking-budget`; a request's `thinking_budget` wins); empty: no cap. A hard task can otherwise spend its whole `MAX_TOKENS` thinking and end with no text and no tool call. A model that keeps rambling after the cut is not stopped by it. For long agentic or tool-calling jobs, leave it empty or set it large: a small budget cuts the reasoning mid-plan, which can make the model repeat a tool call it already made |
| `LOOP_GUARD` | 0 | `1` passes `--loop-guard` to the head: the upstream long-verbatim-reasoning detector closes a reply's reasoning when an exact long cycle repeats and lets the answer continue — a mitigation for exact repetition, not a thinking budget, not stop-only ([the guard's notes](long-loop-guard.md)); `0` (default): unchanged |
| `TEMPERATURE`, `TOP_P`, `TOP_K` | 1.0, 0.95, 20 | the server's sampling defaults; a request's own values win. This engine refuses a `top_k` above 56 with `TooManyCandidates` (the finite candidate list its sampler keeps), so `TOP_K` is at most 56; `top_k` 0 or -1 is refused too, with a different, misleading message |
| `DRAFTS` | 1 | the checkpoint's DSpark draft blocks (drafted replies equal plain ones) |
| `RDMA`, `GRAPHS`, `SIDE`, `PREFETCH` | 1 | the engine's served settings |
| `TF_NCCL_LIB` | empty | the NCCL library the tensor-parallel ranks open: a path is kept as written, empty or blank keeps `libnccl.so.2`, a control byte is refused. The loaded library must be 2.30.0 or newer — the ranks refuse with `NcclVersion` before a communicator or unique id is made (2.28.9 can deadlock during startup window-cost timing), and the log names the loaded version and the floor |
| `ENGRAM_AIO` | 0 | Engram reads by Linux AIO; `0` keeps them on the paced path (HelloTianxu's port measured +19.5%/+20.1% cold prefix and GPU idle during prefill 17.55% -> 0.04%); `1` restores the engine's served setting |
| `GRAPH_CAP` | 128 | the CUDA graphs each rank keeps with `GRAPHS=1`; past it the least recently replayed one is destroyed and captured again when needed (`zig/patches/0033`, issue #69). `0` keeps every graph: the cache then grows for days with growing conversations and is never freed. A count that keeps rising in the log ("destroyed for newer ones") means the cap is below the working set; that costs a capture per stretch (about 5% of single-stream decode at worst on the pair), not memory |
| `STEP_AHEAD` | 0 | `1`: when a reply ends and nothing else runs or waits, rank 0 reads it ahead while the client runs its tools (`zig/patches/0090`), so an agent's next request resumes past its own previous reply instead of reading it again. Replies keep their bits. It helps a turn whose prompt crosses a 2,048-token chunk end (one such turn 2.12 -> 1.16 s on the pair; the mean of the continuation turns 1.62 -> 1.53 s). Costs otherwise idle GPU time (one prompt pass of up to about 2K tokens a reply) and one kept state of the prompt cache. Off while `TF_FILL_CHUNKS` is set |
| `DYNAMIC_YARN` | 0 | `1`: dynamic YaRN (`zig/patches/0124`). Each conversation's compressed layers take the smallest power-of-two YaRN factor whose `factor * 65,536` positions cover its prompt plus `TF_DS_DYNAMIC_YARN_RESERVE` (16,384), up to the checkpoint's static 16, and keep it for the conversation's life (prompts of 1M-scale contexts run exactly as before). `TF_DS_DYNAMIC_YARN_MIN` (1) is the smallest factor, `TF_DS_DYNAMIC_YARN_SPAN` (131,072) the positions a smaller factor's table holds past its `factor * 65,536`. Costs ~0.33 GiB of GPU memory a rank for the extra tables. Kept states and spill points are per factor, so a conversation that crosses a factor boundary runs its prompt again once |
| `RDMA_IDLE_S`, `RDMA_NAP_US` | 2, 500 | the RDMA proxy naps after 0–3600 quiet seconds, sleeping `RDMA_NAP_US` (1–1000000 microseconds) between looks (`zig/patches/0010`); `RDMA_IDLE_S=0` keeps the stock always-spinning proxy. The patch's engine fallback is 100 µs if `TF_RDMA_NAP_US` is unset; the recipe sets 500 µs because the Zig ring's two CQ polls per wake cost more than the Python line's. 2 s is enough that active decode never naps |
| `MAX_TOKENS` | 32768 | a reply's budget when a request sets none |
| `MIN_AVAIL_GIB`, `MIN_AVAIL_WAIT_S` | 112, 120 | `start.sh` refuses to start with less memory available than this on either Spark (`0` skips the check); it re-reads the memory for up to `MIN_AVAIL_WAIT_S` seconds first, because the page cache a build or a large copy just left counts as available only once it is written back (`0` reads once) |
| `WATERMARK_WARN_GIB` | 1 | `start.sh` warns (it does not refuse), for each Spark, when the kernel's zone high watermarks hold back this much or more: a `vm.min_free_kbytes` or `vm.watermark_scale_factor` raised for another recipe makes `MemAvailable`, which `MIN_AVAIL_GIB`, the engine's load reserve and memguard read, several GiB short (issue #143; stock on a Spark ~0.3 GiB, a 5 GiB `min_free_kbytes` ~7.5 GiB). The warning names the value, the stock one and the fix; a memory refusal on that Spark names it too. Read-only, so `DRY_RUN=1` checks it as well (decimals fine; `0` turns the check off) |
| `MEMGUARD_GIB`, `MEMGUARD_HOLD_S`, `MEMGUARD_HARD_GIB` | 2.5, 4, 1 | `scripts/memguard.sh` kills a rank's container when the memory available stays under the floor for `MEMGUARD_HOLD_S` seconds without coming back over it, or at once when it falls under the hard floor. A dip that recovers is logged and not killed (decimals fine; `MEMGUARD_GIB=0` turns the guard off) |
| `HEAD_ENGRAM_DIR` | empty | a local folder with Engram's two shards for rank 0 (as `WORKER_ENGRAM_DIR` is on the worker); empty reads them from `HF_CACHE` |
| `HEAD_NFS_SERVER`, `HEAD_NFS_VOLUME` | empty | rank 0 reads the checkpoint over NFS through a docker volume the docker daemon mounts (no root, survives a reboot); empty uses `HF_CACHE` as a host path. sshfs does not work: it lists files as type "unknown", which the engine skips |
| `TF_DS_ENGRAM_LEAD`, `TF_DS_IDX_SPLIT` | unset | `TF_DS_ENGRAM_LEAD=1`: the Engram tables' reads on a reader thread of their own (only `1` turns it on; the ranks need not agree). `TF_DS_IDX_SPLIT`: TP2 splits the prompt-keys row blocks and all-gathers their selections — unset: on from 65,536 compressed keys up (131,072 tokens at the ratio-2 layers); `1`: on at every eligible width; any other value: off; both ranks must agree. The engine's and its patches' switches (`zig/patches/`, see [Status and measurements](measurements.md)); a `TF_DS_*` variable you export goes to both ranks (except the names `start.sh` maps itself — see the note below the table) |
| `TF_FILL_CHUNKS`, `TF_FILL_ROUNDS`, `TF_FILL_FIRST`, `TF_FILL_CUT_IN` | unset (each prompt pass runs whole) | the engine's prompt pass in pieces between the other streams' rounds (`a27d2f0`, `45c25b1`) and a short prompt cutting in between them (`16701b4`); read by rank 0's server, passed by `start.sh` like a `TF_DS_*` variable. `TF_FILL_CHUNKS` and `TF_FILL_FIRST` count the prompt pass's 2,048-token chunks (1-4 is the useful range: `2048` makes every prompt one piece, so nothing ever cuts in, issue #88); `TF_FILL_CUT_IN` counts tokens, e.g. `TF_FILL_CHUNKS=1 TF_FILL_FIRST=1 TF_FILL_CUT_IN=8192`. With `TF_FILL_CHUNKS` set, `0005`'s interleave stays off. `0005`'s interleave alone serves only streams already live: a request that arrives during a long pass waits for its end (issue #84; a 25-token request 8 s into a cold 196K-token pass: 118 s). `TF_FILL_ROUNDS` (default 4) is the live streams' rounds between two pieces; on the pair `32` keeps a decoding stream's share where `PREFILL_INTERLEAVE_MS=2000` keeps it (measurements in [Status and measurements](measurements.md)). With `KV_SHARD=1` too since `0042` (before, a sharded pass ran whole and these did nothing). The first piece (`TF_FILL_FIRST` chunks) stalls the live streams for that long: on the pair with `KV_SHARD=1`, a decoding stream's longest gap during a cold 31K prompt was 4.05 s with `TF_FILL_FIRST=4` and 1.20 s with `TF_FILL_FIRST=1` (`TF_FILL_CHUNKS=1`; `0005`'s interleave: 1.16 s). `TF_FILL_CUT_IN` counts the tokens a prompt computes past the kept state it resumes (`zig/patches/0045`), so a long conversation's next turn cuts in too, and with pictures when they are all inside that state |
| `PREFILL_INTERLEAVE_MS`, `REPLAY_FLOOR` | 250, 1 | `zig/patches/0005`: milliseconds a long prompt pass gives, between two of its chunks, to decode rounds for the streams already live (`TF_DS_PREFILL_INTERLEAVE_MS`, read by rank 0 only; `0`: the pass runs to its end first; each such stop costs the long prompt about the time given). Measured on this pair (2026-12-08): 4 decode streams at 170 tok/s fell to 2–14 under two queued 182k prefills at the 250 default; at `2000` the streams held their full 44 tok/s each through the storm at no prefill cost (while nothing is decodable, `between()` returns immediately) — a mixed interactive-plus-long-doc deployment runs `PREFILL_INTERLEAVE_MS=2000`. `REPLAY_FLOOR=1` is the family's served setting: a last prompt chunk of 16 rows or fewer reads its window from the replay cut, not from the previous request's keys (`TF_DS_REPLAY_FLOOR`, both ranks; `0`: the ring mode) |
| `TF_DS_SHORT_RESERVE_LANES`, `TF_DS_SHORT_MAX_TOKENS` | 0, 40960 | reserve lanes for short requests (`zig/patches/0097`): with `TF_DS_SHORT_RESERVE_LANES=2` of 8 streams, a request qualifies as short when its uncached prompt tokens fit `TF_FILL_CUT_IN` (when set) and `uncached_compute + max_tokens <= TF_DS_SHORT_MAX_TOKENS` (40960 = the 32768 default `MAX_TOKENS` + 8192). Short is latched at admission; a pass refused for pool room (`error.ContextFull`) is marked `pool_blocked`, so a short request behind it is admitted out of order without waiting for `full_retry`. `0` (default): off, bit-identical |
| `TF_DS_MOE_PREFILL_FP8`, `TF_DS_LINEAR_FP8` | on, off | the FP8 E4M3 prefill stack (`zig/patches/0100`, `0101`): prompt-phase routed-MoE expert GEMMs and (when `TF_DS_LINEAR_FP8=1`) the five MLA linear projections' prompt GEMMs run in FP8 with ExLlamaV3-derived kernels. Self-check the first calls against bf16 and disarm on failure; replies are not bit-identical to bf16. The authors measured +19.5-22.0% (MoE) and +2.5-7.2% (linear) prefill on a 2x GB10 pair, decode flat |
| `TF_DS_MOE_PREFILL_FP8_VERIFY`, `TF_DS_MOE_PREFILL_FP8_PROFILE`, `TF_DS_MOE_PREFILL_FP8_DEBUG` | 2, unset, unset | the FP8 prefill stack's own knobs (`zig/patches/0100`): `VERIFY` how many of the first qualifying prompt-MoE calls are self-checked against bf16 (the default 2; `0`: never); `PROFILE=1` runs both paths on every prompt-MoE call and logs each one's times (attribution, not for speed figures); `DEBUG=1` prints the self-check's detail |
| `TF_DS_SHARED_CUTS` | unset (off) | `1` plans shared cuts at the system, system+tools and first-user block boundaries (`zig/patches/0103`), so fan-out requests that share a system prompt but carry different tool lists match kept state instead of re-prefilling the whole prompt. Off: bit-identical |
| `TF_DS_PROMPT_ALIAS` | unset (off) | `1` takes dsv41's five shared prompt region groups once each at their largest member's bytes, every member pointing at its start (`zig/patches/0104`); the author measured the arena at 3766 -> 2208 MiB (-1558), exact IDENTICAL 31/31. Off: bit-identical |
| `TF_DS_PASS_ROWS`, `TF_DS_PASS_FROM` | 4096, 8192 | a prompt pass's rows above `TF_DS_PASS_FROM` positions (`zig/patches/0106`): `PASS_ROWS` is a multiple of the 2,048-row resume grid up to 4,096 (unset: `chunk_rows` = 4,096). Every kept state still lands on the 2,048-row resume grid, so replies are bit-identical at any setting and resumes, spill and the prompt cache are pass-size agnostic; the first boot after this patch re-provisions spill state onto the resume grid. The author measured a 93,335-token prompt at 2,136 -> 2,355 tok/s (+10%) and 128K at 2,428 -> 2,547 (+5%) on a 2x GB10 pair. Rank 0's pass rule; the follower reads the frames |
| `TF_DS_KEEP_CANCELLED` | unset (on) | `0` turns off `zig/patches/0133` (issue #84): a prompt pass whose client left mid-prefill (a client timeout, `reason=client-left`) keeps the state at the 2,048-row resume point it stopped at in the prompt cache, so the identical retry resumes there instead of prefilling from 0; a retry cancelled again keeps its further progress. The state is what a mark keeps (small, the rows stay in the pool) and goes like any kept state under memory pressure. Rank 0's; the follower reads the frames |
| `TF_DS_KV_FETCH_REUSE` | unset (off) | `1` gathers a run's KV rows once per round instead of once per layer (`zig/patches/0107`): fetch decode keys the gathered rows on (KV source, index layer, kk) and the later layers of the run attend what is already gathered — the served checkpoint's 38 compressed layers form eight such runs. The author's production: -1.7% decode rounds, bit-identical; both ranks skip the same exchanges. Unset: bit-identical |
| `TF_DS_LOOP` family | 0 (off) | the recurrent-depth loop adapter (`zig/patches/0095` + `0098` + `0099`; upstream #149; extra-pass semantics and startup validation `0139`), set alike on every rank: `TF_DS_LOOP` the extra core passes over the baseline (`0139` counts extra passes, not total: unset or 0: stock off; 1: R5-A 2-pass; 2: 3-pass; 3: 4-pass — the trained max; an unparseable value, or one above the trained depth, fails startup instead of silently turning the loop off; `confidence-N` (N=1..3) gates each looping round with the confidence gate, `0138`); `TF_DS_LOOP_DIR` the directory holding `loop.json`, `entry.safetensors`, `core/adapter.safetensors` and `coda/adapter.safetensors` — inside the containers `HF_CACHE` is mounted at `/hf`, so a folder under it is `/hf/<folder>` (the published adapters: `sliderforthewin/Looped-DeepSeek-V4.1-Flash`; v41-000060 recommends T=3 with omega 0.3 and ref prev, r5a-000300 T=2 with omega 0.15 — T is the total passes, so those are `TF_DS_LOOP=2` and `TF_DS_LOOP=1`) |
| `TF_DS_LOOP_CD_OMEGA`, `TF_DS_LOOP_CD_REF`, `TF_DS_LOOP_ZERO`, `TF_DS_LOOP_REPLAY` | 0.0, `prev`, off, bounded | the loop adapter's LoopCD-Hidden knobs (arXiv:2610.02185; `zig/patches/0099`): omega the drift-recovery strength (f32; 0.3 for quantized drift recovery), the reference pass `"prev"` (s_T-2, the default) or `"first"` (s_0); `TF_DS_LOOP_ZERO=1` an identity check (zeroes the entry gates and all Gate-0B LoRA-B); `TF_DS_LOOP_REPLAY` (`0110`): bounded replay during prefill is the default — a chunk strictly before the replay window ends after the depth passes — and `0` opts back into the whole prefill |
| `TF_DS_LOOP_MODE`, `TF_DS_LOOP_CONFIDENCE_THRESHOLD`, `TF_DS_LOOP_CONFIDENCE_DEBUG` | unset (`always`), 0.9, off | the loop policy and the confidence gate (`zig/patches/0110` + `0138` + `0139` + `0141` + `0142` + `0143`; rank 0 resolves the policy per request, set alike on every rank): `TF_DS_LOOP_MODE` — `always` (unset: loop every request), the effort tiers `high_or_unset_effort` / `high_effort` / `medium_effort` / `low_effort` (loop when the request's effort ranks at or above the tier — unset ranks -1 and qualifies only for the `or_unset` family, none/unknown 0, minimal 1, low 2, medium 3, high 4, xhigh 5, max 6 — each also as `_thinking_only`, looping only while the think block is open), and the confidence pair `low_confidence` / `low_confidence_thinking_only` (every thinking request loops, engine-gated; the effort gate is gone). Every mode but `always` needs a thinking request. The mode string is validated at weight load on both ranks — an unknown name fails startup — and a confidence-gated mode paired with a non-confidence `TF_DS_LOOP` is a startup error. `TF_DS_LOOP_CONFIDENCE_THRESHOLD` (default 0.9, in (0,1]) is the gate's top-1 probability floor for `TF_DS_LOOP=confidence-N`, or `context_average` (`zig/patches/0143`): the floor becomes each context's (stream's) rolling-average probe confidence — an EMA seeded at 0.80, updated once per gated round with that round's mean probe confidence, alpha 0.05 (~40 rounds of memory), reset when the stream's Lane leaves; a threshold set without the gate warns. `TF_DS_LOOP_CONFIDENCE_DEBUG` (`zig/patches/0140`; default off) makes rank 0 log every gated round's diagnostic — rows, min/mean confidence, threshold, decision (`replay`/`skip`), and with `zig/patches/0142` each loop pass's and the post-loop confidences (per-pass and per-row curves, `delta_mean`/`rows_up`, 256-round aggregates); strict parse, and set without the gate it warns |
| `TF_DS_T13_EXPERT_PRUNE`, `TF_DS_T13_EXPERT_CAP`, `TF_DS_T15_PLACE_BOUND` | unset (off) | routed-expert top-p prune of a decode round's picks (`zig/patches/0092`; lossy, opt-in, experiment only; TP2 only, fixed for the process; set alike on every rank): `TF_DS_T13_EXPERT_PRUNE` `1` prunes by the default rule (top-p 0.85, at least 3 kept), `<topp>,<min_k>[,kept|orig]` by that rule, `stats` / `stats:<rule>` only count what would drop; `TF_DS_T13_EXPERT_CAP` `<experts>[,<floor>]` caps the window (1..512 experts, floor 1..8); `TF_DS_T15_PLACE_BOUND=1` under an applied cap stops the experts' grids at placeBound. Measured on this pair: the counting mode is bit-identical and free; the applying mode drifted, ran ~14% slower and accepted less (52.4% vs 58.6%) — keep off |
| `TF_DS_T25_DRAFT_CAL`, `TF_DS_T25_CAL_LOG`, `TF_DS_T26_KEYED_DRAFT`, `TF_DS_T27_DEVICE_DRAW` | unset (off) | draft-sampler experiments (`zig/patches/0050`, `0093`, `0094`; set alike on every rank): T25 cal scales each stream's draft survival by its realised over predicted drafts (a weight in (0, 1]; a stream's first verify folds in at that weight too, `0134`; `TF_DS_T25_CAL_LOG=n` prints every n-th calibrated verify to stderr; measured on this pair with `0134` at `w=0.05`: within noise of unset at 1-4 prose and code streams, while the image before `0134` stalled prose x2/x4 and code x4, [Status and measurements](measurements.md)); T26 gives a sampled stream's drafts the sampler's keyed Gumbel noise (seed, position, token id) on the drafter's logits so they match the target's draws (greedy streams unchanged); T27 draws every row's token on the device (the sampler's keyed rule, top_k 1..56; no logits copy; any other rule keeps the host's draw). Measured on this pair with the FP8 stack: T26/T27 keep replies bit-identical with no speedup — keep off |
| `TF_DS_FAST_HEAD` | unset (off) | the decode head transport in TP2 (`zig/patches/0129`; set alike on every rank): each rank packs its half-vocab top-k on the device and gathers those pairs instead of the full-vocab FP32 logits (~1 MiB/rank/round less DtoH); the host merges both ranks' lists. Greedy argmax is exact; sampled draws use the merged candidates exactly as the 0123 GPU top-K path does; a `head_fallback` frame restores the full logits when the merge fails. Off: the full logits gather, bit-identical |
| `TF_DS_FUSED_CONF` | unset (off) | fused draft confidence + compact head matmul (`zig/patches/0130`; set alike on every rank): one fp32-accumulating kernel replaces the confidence gather/convert chain and the head matmul runs on `N * steps` rows. Not bit-identical: last-ulp confidence differences (survival calibration prior only; greedy unaffected) and possible compact-matmul tiling differences. Off: the stock path |
| `TF_DS_EVICT_ORDER` | `due` | which kept prompt state gives its room first when a placement needs room (`zig/patches/0132`; rank 0 decides): `due` the one furthest past its conversation's due return (its last pass plus the longest idle gap after which it came back before; the oldest of a tie), so an idle main conversation outlasts its finished subagents; `oldest` the order before 0132 (oldest first). Anything else refuses to start |
| `RANK1_PROFILE` | empty | `1` or `2` starts rank 1 with `--profile`, which prints its prefill phase timings when rank 0 stops first (adds a sync per chunk: for attribution, not for timing) |
| `DROP_REASONING_HISTORY` | 0 | `1` passes `--drop-reasoning-history` to rank 0 (`zig/patches/0057`): the chat template sees no assistant turn's `reasoning_content`, for agent clients that replay every turn's reasoning in a tool loop (long runs drifted into repeating reasoning). The kept state still holds the previous reply's reasoning while the re-rendered history does not, so each turn resumes before that reply and prefills it again |
| `NCCL_*` | unset | any `NCCL_*` variable exported in `scripts/local.sh` reaches both ranks (`scripts/nodes.sh`, `nccl_extra_collect`), except `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA` and `NCCL_IB_GID_INDEX`, which `start.sh` sets from the link it finds. If NCCL fails at its first collective with `ibv_reg_mr_iova2 ... Cannot allocate memory` (issue #50), the fix is `kho=off` on the kernel command line of both Sparks (NVIDIA's `nvidia-spark-grub-kho` package and a reboot; [Requirements](requirements.md)); `NCCL_IB_DISABLE=1` only works around it, running NCCL over sockets: prefill is much slower (#50 measured 1,009 against 2,336 tok/s on a 19K-token cold prompt) and decode a little (52 against 57 tok/s). `scripts/config.sh` exports the measured prefill bundle by default (`NCCL_CROSS_NIC=0`, `NCCL_MAX_NCHANNELS=8`, `NCCL_BUFFSIZE=1048576`, `NCCL_LL128_BUFFSIZE=262144`; each overridable in `scripts/local.sh`): MykhailoTamarin measured +1.5-1.7% cold prefill on a 2x GB10 pair, decode unchanged; `NCCL_PROTO` stays unset |
| `API_KEY` | 0 | `1` makes rank 0 require a key (`Authorization: Bearer`; generated in `$STATE_DIR/api-key`, mode 600). The API is open on the network by default |
| `HOST`, `PORT`, `SERVED_NAME` | 0.0.0.0, 8888, `DeepSeek-V4.1-Flash-1017` | |
| `WORKER`, `FABRIC_PEER`, `NFS_*` | | see [Requirements](requirements.md) |
| `TF_REF`, `INPUTS_REF`, `KIT_REF` | pinned | the engine, the inputs' tools and the kit (changing one rebuilds or re-checks) |
| `SPILL_GIB`, `SPILL_DIR`, `WORKER_SPILL_DIR`, `SPILL_FLOOR_GIB`, `SPILL_QUOTA_GIB` | 0 (off), beside `HF_CACHE`, `SPILL_DIR`, 50, 0 | spill v2: kept prompt states on each Spark's own NVMe ([Spill v2 and KV sharding](#spill-v2-and-kv-sharding-ported-off-by-default)) |
| `SPILL_MIN_TOKENS`, `SPILL_STAGING_MIB`, `SPILL_TURNS`, `SPILL_FLUSH_MS`, `SPILL_TTL_H`, `SPILL_MEM_FLOOR_GIB` | 8192, 128, 4, 60000, 0, 0 | spill v2's sizing and retention (`scripts/port.sh`; the same on both ranks; each also read from its `TF_DS_SPILL_*`/`TF_SPILL_*` engine variable; [the port's settings and engine mapping](#the-settings-and-their-engine-mapping)): the tier's shortest written state (a multiple of 2,048 acts), the pinned staging each rank works in (at least 16 MiB), the old turns a conversation keeps on disk past its newest, what a clean stop gives the tier to write what still waits (ms; `STOP_TIMEOUT` follows it), a kept state's lifetime in hours (0: never; 0..87600) and the host-memory floor the tier's buffers keep (0..1024 GiB; 0: none) |
| `KV_SHARD`, `KV_SHARD_DECODE` | 0 (off), empty | KV sharding: the same `POOL` cut into one part a Spark, each Spark keeping only its part's compressed KV (same section) |
| `KV_SHARD_CARRY`, `KV_SHARD_TWINS`, `KV_SHARD_CHECK` | 1, 1, 1024 | KV sharding's behaviour (`scripts/port.sh` → the `TF_DS_KV_SHARD_*` engine variables; warned when set without `KV_SHARD=1`; [the port's settings and engine mapping](#the-settings-and-their-engine-mapping)): carries of a kept state into the other part and live moves (`0`: every hit stays in its part); borrowed twins for prompts that run from 0 (`0`: every prompt chunk fetches); the decode rounds between the ranks' planner digest checks (`0`: at start only) |
| `TF_DS_KV_SHARD_STATS_MS`, `TF_DS_KV_SHARD_COST`, `TF_DS_KV_SHARD_OVERLAP`, `TF_DS_KV_SHARD_RING` | 0, the defaults, on, on | KV sharding's engine-side knobs (`zig/patches/0019`, `0022`; set alike on every rank — a difference is `KvShardSettingsMismatch`): `STATS_MS` the least milliseconds between rank 0's asks for the followers' own kv_shard counters, while `/health` or `/metrics` read them (0: rank 0's row only; up to 3600000); `COST` nine comma-separated u32s — fetch_fixed, fetch_row, owner_fixed, owner_row, pass_fixed, pass_row, mask_row, copy_fixed, copy_kib (defaults 13000, 7000, 8000, 1600, 6000, 600, 200, 2000, 8) — the planner's transfer costs; `OVERLAP` `0` off (default on; owner/auto only); `RING` `0` off (default on; without the image's ring kernels the decode exchanges take NCCL with a warning) |
| `ZIG_MIRRORS` | `https://zig.linus.dev/zig` | where the image build downloads Zig first (ziglang.org last), with bounded retries; the bytes are pinned by `ZIG_SHA256` |
| `PULL` | 1 | `0` never pulls a published image. With `1`, `prepare.sh` looks for a prebuilt image for these pins: the `IMAGE_TAG`/`IMAGE_DIGEST` pin when it names this series' tag, else `$GHCR_IMAGE:<TAG_BASE>-<image hash>` (`TAG_BASE=exl3-tp2`; the hash covers `zig/patches/*.patch`, `zig/patches-inputs/*.patch`, `zig/Dockerfile` and the pins — `scripts/config.sh`'s `image_hash`), and a miss builds locally ("No prebuilt image for these pins …: building it locally"). `scripts/publish-image.sh` pushes the hash tag and `:latest` |

Extra arguments to `./start.sh` go to rank 0's `tensorfold-native serve` after the defaults; every `TENSORFOLD_*`,
`TF_DS_*`, `TF_SPILL_*` and `TF_FILL_*` variable you set goes to both ranks. The exception is the names `start.sh` maps
itself from script variables (`TF_DS_REPLAY_FLOOR`, `TF_DS_STREAMS`, `TF_DS_POOL`, `TF_DS_WINDOW`, `TF_DS_ROUND_ROWS`,
`TF_DS_GRAPHS`, `TF_DS_GRAPH_CAP`, `TF_DS_HC_SIDE`, `TF_DS_L2_PREFETCH`, `TF_DS_ENGRAM_AIO`, `TF_DS_STEP_AHEAD`, `TF_DS_DYNAMIC_YARN`,
`TF_DS_RANK_CACHE`, `TF_DS_KIT`, `TF_DS_ENGRAM`, `TF_DS_TOKEN_MAP`, and the port's mapped spill names): export the
script variable instead — a direct `TF_DS_*` export of one of those is ignored. Images are always on (rank 0 runs the
vision tower).

## Spill v2 and KV sharding (ported, off by default)

The port of Robert Wojciechowski's ([wojo](https://github.com/wojo) on GitHub, [@rwojo](https://x.com/rwojo) on X) GLM-5.3-Flash patches into this engine: the spill
tier (GLM `0088`, PR #78) and its v2 block store (`0110`, PR #124; the block layout, lineage, write-at-keep ring and fsync order are [BadAd84](https://github.com/BadAd84)'s block-tier
design), chat continuation (`0111`, PR #128), KV sharding with prompt borrowing and the ring exchange (`0118`, PR #152) and the parked-page startup budget (`0119`, PR #149). The engine
changes come in as `zig/patches/0011-...` to `0022-...`, one patch per feature ([zig/patches/README.md](../zig/patches/README.md)); the recipe side is `scripts/port.sh`, sourced by
`scripts/config.sh`. Validated on the pair before the rebase onto `0008`/`0010` (replies byte-identical to the stock engine in every configuration; disk restores after eviction, a
restart and damaged files); the rebased build has passed the host tests, its GPU checks are listed in `tools/PORT-VALIDATION.md`. Disk numbers on this page are calculated from the
engine's layout unless marked measured.

**Everything is off by default** (`PORT_SPILL_DEFAULT_GIB=0`, `PORT_SHARD_DEFAULT=0` in `scripts/port.sh`; `POOL` empty): the recipe and the engine run as before the port, with no
flag, variable or mount it did not have, but for one change that acts only after a failure: a broken rank pair ends the server ([below](#when-the-rank-pair-breaks-status-75)). Turn
them on in `scripts/local.sh`: `SPILL_GIB=64 KV_SHARD=1` (with `POOL` empty, derived from `CONTEXT`: 2,101,248 at `CONTEXT=1048576` and 16-row rounds) is what the pair was
validated with.

- **Spill v2** (`SPILL_GIB`): each kept prompt state is written, when it is kept, to each Spark's own local disk in 2,048-token blocks that later turns of the conversation share,
  and read back instead of a new prefill: after eviction, after a restart, after a crash. Room is made by conversation (old turns past the newest few, abandoned forks, whole
  conversations least recently used, shared prefixes last), with an optional per-conversation quota.
- **KV sharding** (`KV_SHARD=1`): builds on `zig/patches/0008`'s pool. There is one `POOL` setting, the total pool positions (`CONTEXT` stays the window one request may use);
  with `KV_SHARD=1` that same pool is cut into one part a Spark, and each conversation's compressed latents are stored once, on the Spark whose part holds it, instead of on both.
  Each part must hold a whole window (`CONTEXT` plus a round's rows and two, in whole 2,048-position blocks), so at the 1,048,576-token window `POOL=2101248`: left empty, it is
  derived; a `POOL` that would cut a conversation's window is refused, naming the value. **The same `POOL` costs about half the KV memory a Spark** (owner-only planes): measured
  at 2,101,248 positions, 1,062 MiB a rank against 1,783 MiB replicated, for 1-4% decode. Runs together with spill.

**Set explicitly, a feature that cannot run refuses the start**, before anything is stopped: a spill folder that cannot be used (missing and not creatable, not yours, on NFS or
tmpfs, inside the export or a model folder, below `SPILL_FLOOR_GIB` free) on either Spark; `KV_SHARD=1` outside a two-Spark pair (`TP=2`) or with a `POOL` it cannot cut into two
whole-window parts (such as `POOL=1048576`); or an invalid typed value (`SPILL_QUOTA_GIB`, `SPILL_MIN_TOKENS`, `KV_SHARD_CHECK`, and so on). **A fork that turns a default on
degrades instead, for that default only:** with `PORT_SPILL_DEFAULT_GIB` above 0, a spill folder that fails on either Spark makes `start.sh` print `SPILL TIER OFF for this start:
<reason>` and start the pair with the tier off on both ranks; with `PORT_SHARD_DEFAULT=1`, a `TP` other than 2 or an explicit `POOL` sharding cannot use prints `KV SHARDING OFF
for this start` and starts unsharded. The same settings given explicitly still refuse.

### The settings and their engine mapping

All of them in `scripts/port.sh` (sourced by `scripts/config.sh`), set from the environment, `scripts/local.sh` or `.env` like every other setting. **The mapping to the engine is
the function `port_map` in `scripts/port.sh` and nothing else** (and `port_ident_map` for the identity): when the engine renames a switch, only that function and the table change.

| Setting | Default | What it does | Rank 0 (`tensorfold-native serve`) | Rank 1 (`tf-dsv41-lanes`) |
| --- | --- | --- | --- | --- |
| `SPILL_GIB` | `0` (off; `64` validated) | spill v2: kept prompt states written to each Spark's own disk when kept, up to this many GiB a Spark; read back instead of a new prefill, also after a restart or a crash | `--spill-gib N`, `--spill-dir /spill` | env `TF_DS_SPILL_GIB=N`, `TF_DS_SPILL_DIR=/spill` |
| `SPILL_DIR` | `$(dirname HF_CACHE)/dsv41-tensorfold-spill` | rank 0's spill folder on its local NVMe, mounted read-write at `/spill` | `-v <dir>:/spill` | — |
| `WORKER_SPILL_DIR` | `SPILL_DIR` | rank 1's, on the worker (a leading literal `$HOME/` is the worker's home) | — | `-v <dir>:/spill` |
| `SPILL_FLOOR_GIB` | `50` | free disk the tier leaves on the spill folder's file system; past it writes are refused | `--spill-min-free-gib F` | `TF_DS_SPILL_MIN_FREE_GIB=F` |
| `SPILL_QUOTA_GIB` | `0` (none) | what one conversation may hold before its own old turns and forks go first | `--spill-quota Q`, Q = `SPILL_QUOTA_GIB / SPILL_GIB` (a share 0 to 1; left out at 0) | `TF_DS_SPILL_QUOTA=Q` |
| `SPILL_MIN_TOKENS` | `8192` | shorter kept states are not written. **Must be equal on both ranks** (it is in the fingerprint's features): the recipe passes the one value to both | `--spill-min-tokens T` | `TF_DS_SPILL_MIN_TOKENS=T` |
| `SPILL_STAGING_MIB` | `128` | pinned staging each rank's tier works in, allocated before the pool (at least 16) | `TF_DS_SPILL_STAGING_MIB` | the same |
| `SPILL_TURNS` | `4` | old turns a conversation keeps on disk past its newest | `TF_SPILL_TURNS` | the same |
| `SPILL_FLUSH_MS` | `60000` | what a clean stop gives the tier to write what still waits (`STOP_TIMEOUT` follows it) | `TF_SPILL_FLUSH_MS` | the same |
| `SPILL_WEIGHTS_SHA` | `1` | each rank's weight file's SHA-256 as its `TF_DS_RANK_CACHE_SHA` (below); `0`: the checkpoint revision alone. It is part of the store's name: switching it either way opens another, empty store (the kept states stay in the old folder, unread) | `TF_DS_RANK_CACHE_SHA` (its own) | its own |
| `MODEL_QUANT` | from `MODEL_ID` (`exl3-2.9bpw`) | the quant's name in `TF_DS_MODEL_REVISION` | — | — |
| `KV_SHARD` | `0` (off) | each conversation's compressed latents stored once, on the Spark whose part of the pool holds it (`0118`): the same `POOL` costs about half the KV memory a Spark (measured at 2,101,248 positions: 1,062 MiB a rank against 1,783 MiB replicated), for 1-4% decode | env `TF_DS_KV_SHARD=1` | the same |
| `KV_SHARD_DECODE` | empty (engine default `fetch`) | how a decode round gets the rows a rank does not hold: `fetch` (the owner sends the rows decode picks; the reference, byte-exact), `owner` (the owner computes every head of its rows and the rotated inputs come back; same bits, `zig/patches/0015`) or `auto` (each round picks fetch or owner from the `TF_DS_KV_SHARD_COST` cost model, ties to owner; `zig/patches/0022`) | env `TF_DS_KV_SHARD_DECODE` | the same |
| `KV_SHARD_CARRY` | `1` | carries of a kept state into the other part and live moves; `0`: every hit stays in its part | `TF_DS_KV_SHARD_CARRY` (with `KV_SHARD=1`) | the same |
| `KV_SHARD_TWINS` | `1` | borrowed twins for prompts that run from 0; `0`: every prompt chunk fetches | `TF_DS_KV_SHARD_TWINS` | the same |
| `KV_SHARD_CHECK` | `1024` | decode rounds between the ranks' planner digest checks (`0`: at start only) | `TF_DS_KV_SHARD_CHECK` | the same |
| `POOL` | empty: with `KV_SHARD=1` the pool it needs, derived from `CONTEXT` (2,101,248 at 1,048,576); with `KV_SHARD=0` `CONTEXT` | `zig/patches/0008`'s setting (`scripts/config.sh`), the only pool setting: total pool positions, every stream's extent together; `CONTEXT` stays the window one request may use. With `KV_SHARD=1` the engine cuts it into one part a rank, each holding the whole window (else it refuses, `PartTooSmall`) | env `TF_DS_POOL=P`, `TF_DS_WINDOW=CONTEXT` (start.sh's 0008 mapping, set or derived) | the same env and `--pool P` (`CONTEXT` when there is none, as before) |
| `RANK1_EXTRA_ENV` | empty | **tests only**: `NAME=value` words added last to rank 1's environment (a deliberately different rank 1, for `tools/gpu_validate.sh`'s refusal cases) | — | appended |

Every engine name above is the one the port's engine branch (`port/series-pair-370daf0`) reads: rank 0's flags in `server/cli.zig` and `TF_DS_SPILL_STAGING_MIB` in
`native.spillSettings`; rank 1's variables in `spill_tier.Settings.follower` (tf-dsv41-lanes also takes them as `--spill-*` flags; the recipe uses the variables so rank 1's
command line stays the one before the port); the shard knobs in `kv_lanes.Settings.fromEnv`. Both ranks get the whole set through `ENGINE_ENV`, identical. The round-1
placeholders `TF_SPILL_DIR`, `TF_SPILL_GIB`, `TF_SPILL_MIN_FREE_GIB` and `TF_SPILL_QUOTA` are gone: exported, each warns and reaches no rank.

Each setting is also taken from its engine variable when only that one is exported (`TF_DS_SPILL_GIB`, `TF_DS_SPILL_MIN_FREE_GIB`, `TF_DS_SPILL_QUOTA` as the engine's share of
the cap, `TF_DS_SPILL_MIN_TOKENS`, `TF_DS_SPILL_STAGING_MIB`, `TF_SPILL_TURNS`, `TF_SPILL_FLUSH_MS`, `TF_DS_KV_SHARD*`), and the mapped names are not passed a second time.
`TF_DS_POOL` and `TF_DS_WINDOW` are the exception: `POOL` is the one pool setting (`0008`), so hand-exported values of those two are ignored with a warning and both ranks always
get the same pool and window. An exported `TF_DS_SPILL_DIR` is ignored with a warning: it is the folder inside the container (always `/spill`); set `SPILL_DIR` /
`WORKER_SPILL_DIR`. Rank 0's extra arguments (`./start.sh restart ARGS`) may not set `--spill-*`: rank 1 would not get them, so `start.sh` refuses them.

`STOP_TIMEOUT` defaults to `SPILL_FLUSH_MS` rounded up to seconds plus 30 (90 s at the engine's default 60000; 30 before) when `SPILL_GIB` is on, or when the running container
was started with the tier, so a clean stop can write what still waits; a `SPILL_FLUSH_MS` that is not a whole number of milliseconds is refused. `MIN_AVAIL_GIB` **counts parked
pages** (GLM `0119`, the engine's `native/cuda_memory.zig` rule, in `scripts/memavail.sh`): available = MemAvailable plus the pages on the kernel's per-CPU free lists beyond
their resting level, on both Sparks. An image build or a `docker save | load` leaves several GiB there for a minute or two, which MemAvailable does not count. A Spark still
short waits up to `MIN_AVAIL_WAIT_S` (120 s) before the refusal, which names the parked share; a Spark whose `/proc/meminfo` cannot be read is tried twice and then refused at
once.

### The spill tier's identity

With the tier on, the engine refuses to start unless every rank names the engine, the patch series and the weights (`rank_identity.Extra.env`: `NoEngineId`, `NoRecipePatches`,
`NoWeightsId`, `NoEngramId`). They enter the ranks' fingerprint and each store's compatibility digest, so another image, checkpoint, quant or Engram revision reads none of the kept
states an older one wrote. `scripts/port.sh` derives them; nothing is typed:

| Variable | Value | Ranks |
| --- | --- | --- |
| `TF_DS_RECIPE_PATCHES` | the image's `tf.patches` label: the hash of `zig/patches`, `zig/Dockerfile` and the pins it was built from (`image_hash` before the image exists) | both, identical |
| `TF_DS_ENGINE_ID` | `tensorfold@<tf.ref label, 12 hex>+<that patch hash>` | both, identical |
| `TF_DS_MODEL_REVISION` | `<MODEL_ID>@<checkpoint revision>,quant=<MODEL_QUANT>,ablit=<0 or 1@ABLIT_REVISION>` | both, identical |
| `TF_DS_ENGRAM_REVISION` | `<ENGRAM_ID>@<Engram revision>` (Engram is always on here) | both, identical |
| `TF_DS_RANK_CACHE_SHA` | `sha256:<digest of that rank's rank<N>of2-*.bin>`, computed once (O_DIRECT reads, ~1 minute a Spark) and cached in `.<file>.sha256` beside it with the file's size, mtime and inode; recomputed when the file changes. When a rank's digest cannot be had (the worker's probe is tried twice) a real start refuses, before anything is stopped: a rank without it would name another store and lose every kept state; `DRY_RUN=1` only warns. `SPILL_WEIGHTS_SHA=0` is the only way to run without it | each its own |

An exported `TF_DS_ENGINE_ID`, `TF_DS_RECIPE_PATCHES`, `TF_DS_MODEL_REVISION` or `TF_DS_ENGRAM_REVISION` wins; `TF_DS_BUILD_FLAGS` (optional) passes through when exported. With an
older `IMAGE=` tag the labels of that image are used, so its kept states stay its own.

**The ranks' Engram folders must list the same files.** With the tier on, the rank fingerprint covers the Engram folder's files by name and size (`zig/patches/0016`,
`rank_identity.zig`'s `listing()`: every entry but a directory, its size read through symlinks). With `HEAD_ENGRAM_DIR` empty rank 0 reads the HF snapshot, whose symlinks into
`blobs/` list as the files they point to, the same four the worker's `WORKER_ENGRAM_DIR` holds. (Before the rebase onto `fbbc971` the engine skipped symlinks, so a snapshot
listed nothing and the pair refused to load with `FingerprintMismatch` in `engram`: issue #61.) `start.sh` still compares the two listings before anything is stopped and refuses
folders that differ, naming both. A `HEAD_ENGRAM_DIR` on the head's own disk (hardlinks cost no extra disk) is optional: it gives rank 0 local Engram reads instead of the HF
cache.

### What `start.sh` checks, before anything is stopped

- **Forms and combinations** (`port_validate`): numbers are numbers, switches are 0 or 1, `POOL >= CONTEXT`, `SPILL_QUOTA_GIB <= SPILL_GIB`, spill folders are absolute paths of
  `A-Z a-z 0-9 . _ / -`. `POOL` above 4x `CONTEXT` warns and above 16x is refused, with the estimate of its state on each Spark (~890 bytes a position, calculated from the spill
  block layout, not measured: ~1.7 GiB at `POOL=2101248`). With `KV_SHARD=1`: two Sparks; `POOL` in whole 4,096-position parts; and **each part holds a whole `CONTEXT` window plus
  a round's rows and two** (the engine's `shard.plan` rule; at `CONTEXT=65536` that is `POOL=135168`), so the window is never halved silently: at `CONTEXT=1048576` and 16-row
  rounds that is `POOL=2101248` (`2097152` would cut a conversation to 1,048,558 tokens; `start.sh` names the value to set). `KV_SHARD=1` with `SPILL_GIB>0` runs since
  `port/spill-shard` put the owner layout and part into the spill identity (`PORT_SHARD_SPILL_READY=1` in `scripts/port.sh`). The spill settings' forms: `SPILL_MIN_TOKENS` a
  count (off the 2,048 grid warns), `SPILL_STAGING_MIB` at least 16, `SPILL_TURNS` and `SPILL_FLUSH_MS` whole numbers; `KV_SHARD_CARRY` / `KV_SHARD_TWINS` 0 or 1,
  `KV_SHARD_CHECK` a count.
- **The spill identity** (`port_ident_map`, `port_weights_check`, with the tier on): the checkpoint's and Engram's revisions must be known (`MODEL_REVISION` / `ENGRAM_REVISION`,
  else the cache's `refs/main`; an exported `TF_DS_MODEL_REVISION` / `TF_DS_ENGRAM_REVISION` stands in), or the start is refused: an empty one would let two revisions share one
  identity and one store. With `SPILL_WEIGHTS_SHA=1` both ranks' weight digests must be had (the worker's probe is tried twice), or the start is refused; `DRY_RUN=1` only warns.
- **Rank 0's flags against the image** (`scripts/zig_flags.py` on `capabilities --json`): an image without the port refuses `--spill-*` here, not after the old server is stopped.
- **Each Spark's spill folder** (`port_spill_check`, with `SPILL_GIB` on; run before the flags and the label are made. With the default `SPILL_GIB` a failure below turns the
  tier off for the start with a warning, with `SPILL_GIB` set it refuses): created when missing, as you (docker would create a missing bind source as root); on a local disk (NFS,
  CIFS, sshfs, 9p, Ceph, Gluster, Lustre, rclone and other network mounts refused, and so are tmpfs, ramfs, devtmpfs, overlay, squashfs and a `/dev/zram*` device); not inside an
  NFS export listed in the kernel's `/var/lib/nfs/etab`, `/etc/exports` or `/etc/exports.d/*.exports`; not overlapping `HF_CACHE`, `NFS_PATH`, `HEAD_ENGRAM_DIR` or the served
  data folder (rank 0), or `WORKER_ENGRAM_DIR`, `WORKER_CACHE_DIR` or the worker's Hugging Face cache (rank 1), in either direction; not `/` or your home itself; no path
  component containing `archive`; not owned by root; at least `SPILL_FLOOR_GIB` free (a warning under `SPILL_GIB + SPILL_FLOOR_GIB`). `DRY_RUN=1` creates nothing and describes
  the nearest existing parent.
- **Both ranks agree.** Both get the same variables from the same settings (`port_map`). Both containers carry `tf.recipe.port=<settings>` (with the tier on, also a checksum of
  `SPILL_DIR` and `WORKER_SPILL_DIR`: another folder is another set of kept states); `./start.sh` on a running server refuses to adopt ranks whose labels differ from each other
  or from the settings asked for (containers from before the port read as `off`). At load the engine checks again on its own: `Model.open` all-gathers the shard mode, pool,
  window and round rows and refuses a mismatch (`KvShardMismatch`); with the tier on, the ranks exchange their full fingerprint (rank_wire hello) and a difference ends the start
  naming the rank and field; with `KV_SHARD=1` the shard's own agreement compares the carry/twins switches and the layout (`ShardLayoutMismatch`).

### Spill folder, ownership, disk use

Each rank's folder is its own Spark's local disk, mounted at `/spill`; the store keeps `/spill/native-spill-<compat>/rank<N>/{owner.lock, blocks/, points/}` (directories 0700,
files 0600), a new `native-spill-<compat>` folder for every model/engine/layout identity, so an image change never reads another layout's files.

The ranks' containers run as root (the GPU, `IPC_LOCK`, `/dev/infiniband`), and the store writes as root, so the recipe gives the files back to you: before a start (the
leftovers of a crash) and at every stop (`stop.sh`, by the container's `tf.recipe.spill` label, even after `SPILL_GIB` was set back to 0). Changing a file's owner away from root
needs root (`CAP_CHOWN`), which is why a throwaway container of the serving image does it (no other image is pulled), and why that container is kept as narrow as it can be
(`spill_fix_target` / `spill_fix_owner` in `scripts/port.sh`):

- **only a folder `start.sh` accepted:** after `port_spill_check` passes, `start.sh` creates `.dsv41-tensorfold-spill` in each Spark's spill folder, as you. The folder must be an
  absolute, canonical path (no symlink anywhere on it), a real directory, owned by you (not root), and hold that marker, owned by you and not a symlink; anything else (a label
  naming another folder, a folder swapped for a symlink, a root-owned folder) is refused, with a warning, and left untouched;
- **only that folder** is mounted (at `/spill`), nothing else of the host;
- **only root-owned regular files and directories under it**: never the folder itself (`-mindepth 1`), never a symlink (`find` does not follow them, `-type f -o -type d` leaves
  them out, `chown --no-dereference`), never across a file system (`-xdev`); they become yours (`id -u`:`id -g`), whatever the folder's metadata says;
- the container has **no network, a read-only root, `no-new-privileges`**, and of root's capabilities only `CHOWN` and `DAC_READ_SEARCH` (to walk the store's 0700 folders):
  `--cap-drop ALL --cap-add CHOWN --cap-add DAC_READ_SEARCH`.

Files written while a rank runs belong to root until it stops. Running the serving containers as your own uid would remove the need, but the engine's GPU, pinned-memory and RDMA
setup is only validated as root; a store that `chown`s as it writes (GLM `0110`'s behaviour) is the engine-side alternative (open item).

Disk use, calculated from the engine's layout (`port/dsv41-state`): **1,822,720 bytes a 2,048-token block a Spark** (890 bytes a token: the compressed codes and scales, index
keys, window and raw state), plus **6,684,672 bytes of small state a kept point a Spark**. A 100K-token conversation is ~85 MiB of blocks a Spark, the 1M window ~890 MiB; blocks
a later turn shares with an earlier one are stored once. `SPILL_GIB=64` holds ~77M tokens of distinct blocks a Spark. With KV sharding on as well the planes are no longer
replicated: the Spark that owns a conversation's part writes its blocks at ~890 bytes a token, the other Spark ~170 bytes a token (its share of the state); without sharding both
write ~890 bytes a token. The cap is per Spark either way: **at most `SPILL_GIB` (64 GiB at the validated setting) of each Spark's local disk**, plus `SPILL_FLOOR_GIB` (50 GiB)
always left free there; the tier stops writing at the floor before it reaches its cap. `SPILL_GIB=0` uses no disk at all. Nothing is written to the NFS export, the model folders
or any archive.

### When the rank pair breaks: status 75

With two ranks the engine ends a broken pair instead of hanging on it (`zig/patches/0020`, the broken-pair policy `TF_DS_PAIR_BROKEN`; tensorfold `docs/port/robustness.md`). When
rank 1 dies or hangs, or a spill-tier or KV-transfer exchange breaks, rank 0 fails what waits and decodes, logs `rank pair broken (<cause>) ... exiting with status 75` and its
process ends with **status 75**. A dead rank 1 is seen at once (about 1.3 s: rank 0 watches its link to the follower), a hung one by the stall monitor (120 s without progress
while requests run), and after a break rank 0 has at most 15 s to end (the drain deadline); both bounds are fixed. Meanwhile `/health` answers 503 (`stalled`, then `broken`) and
`/metrics` counts the pair (`tensorfold:pair_*`). The stock engine keeps rank 0 waiting forever instead, its requests stuck, and no supervisor can restart a process that never
exits.

This holds whatever the port's settings are, because it acts only after a failure: replies are unchanged, and a single rank has no pair to break. `TF_DS_PAIR_BROKEN=degrade`
(exported, it reaches both ranks) opts out: rank 0 then stays up after a break, failing requests one by one with the spill tier stopped, and whatever watches `/health` decides.
Any other value refuses the start. **Restarting is the supervisor's job:** `start.sh` runs detached containers (`docker run -d`, no `--restart`), so without a supervisor the
server stays down after the exit, cleanly (`/health` does not answer), until `./start.sh restart` (or `./start.sh`) starts both ranks again. To have that happen by itself, run
the recipe under its systemd user service, **[docs/systemd.md](systemd.md)**: with `FOREGROUND=1` the launcher stays attached to rank 0 and exits with its code, stopping rank 1,
and `Restart=on-failure` starts both ranks again 60 s later (`ExecStop`, `./stop.sh`, runs first), at most three starts in 30 minutes. Keep that one supervisor for the pair.

**The failed run's logs are kept** however the pair is stopped or restarted: `stop.sh` saves each rank's log, an exited container's too, before it removes the container
(`LOG_DIR/<date>-<time>-rank0.log.gz` here, rank 1's in the worker's `~/.cache/dsv41-tensorfold/logs`, the newest `LOG_KEEP` of each), and `start.sh` hands any container it finds,
running or exited, to `stop.sh` before it launches. The newest `-rank0` file then ends with the engine's `exiting with status 75`.

### Deploy record and rollback

**Record what serves now, to come back to.** A live checkout may carry working-tree edits, and its image tag is a hash of `zig/patches` and `zig/Dockerfile` as they are on
disk, so record the commit **and** the diff, in the live checkout, before anything changes there:

```
mkdir -p ~/dsv41-rollback && d=~/dsv41-rollback/$(date +%Y%m%d-%H%M)
docker inspect -f '{{.Config.Image}}' dsv41-1017-exl3-tf | tee $d.image          # the serving tag, e.g. tensorfold-dsv41:exl3-tp2-<hash>
ssh <worker> docker inspect -f '{{.Config.Image}}' dsv41-1017-exl3-tf             # the same tag on rank 1
git rev-parse HEAD > $d.commit; git status --porcelain > $d.status
git diff --binary HEAD > $d.diff                                                 # the applied patches, exactly
bash -c 'source scripts/config.sh; echo $IMAGE'                                 # must print the serving tag
```

Keep that image on **both** Sparks (no `docker image prune`; `docker tag <tag> tensorfold-dsv41:rollback` on each also protects it from a careless prune by tag). When turning
features on after a deploy: same behaviour first with all settings off, compare replies with the previous image (`tools/exact.py` record on the old image, compare on the new
one; feature-off must be identical), then one feature at a time — `SPILL_GIB=64` first (`SPILL_QUOTA_GIB`, `SPILL_DIR` / `WORKER_SPILL_DIR` if the defaults are not each Spark's
NVMe), then `KV_SHARD=1` (the derived `POOL=2101248`); `DRY_RUN=1 ./start.sh restart` prints both ranks' docker commands and changes nothing. Then watch `/health` and
`/metrics` (`prompt_cache`, `spill_*`, `chats_continued`, `kv_shard`, `pair`), `memguard.log`, free disk on both Sparks, and the start-up line `dsv41: pool ... a conversation
may use up to ...` with `POOL` set.

- **A feature off, same image:** set it back (`SPILL_GIB=0`, `KV_SHARD=0`, `POOL=` empty) and `./start.sh restart`. With `SPILL_GIB=0 KV_SHARD=0` this is the image with the port
  present and unused, but for the broken-pair exit (above).
- **The previous image, quickest:** from this tree, with every port setting off **explicitly** (in case a fork turned a default on):
  `SPILL_GIB=0 KV_SHARD=0 IMAGE=<the tag noted above> PREPARE=0 ./start.sh restart`. `PREPARE=0` keeps `scripts/prepare.sh` from running, so nothing is rebuilt under that tag;
  the image must still exist on both Sparks (`docker image inspect <tag>` here and on the worker). With all settings off the two ranks' docker commands are the old ones but for
  the `tf.recipe.port=off` label (`scripts/port_test.sh`'s golden test), and `zig_flags.py` refuses any port flag the old image does not serve (so a rollback that forgets
  `SPILL_GIB=0` refuses before anything is stopped). **Never** combine `IMAGE=<old tag>` with `PREPARE=1` or `auto`: `prepare.sh` would rebuild that tag from the current patches.
- **The previous image, exact tree:** restore the tree it was built from, in the live checkout or a fresh one: `git checkout $(cat $d.commit) && git apply $d.diff` (`$d.status`
  lists what else was there, such as `scripts/local.sh`), check that `source scripts/config.sh; echo $IMAGE` prints the noted tag, then `./start.sh restart`:
  `scripts/prepare.sh` finds that image built and rebuilds nothing. Checking out the commit **without** the diff does not give the serving tag back: it names a different image,
  which `prepare.sh` would build.
- **Spilled state** stays in each Spark's spill folder for inspection, owned by you after `./stop.sh`; nothing else reads it. It is never reinterpreted under another layout (its
  folder is named by the compatibility digest). To reclaim it: stop, then `rm -rf <SPILL_DIR>/native-spill-*` on each Spark.
- No weight, Engram, kit or NFS change is involved in either direction; the memory guards are unchanged.

Engine work after the port's series reaches `zig/patches` through `scripts/port-patches.sh --branch <engine branch>` (`--dry-run` checks first; see
[zig/patches/README.md](../zig/patches/README.md)), never by hand: the image tag is a hash of the patches and the Dockerfile, so the next `./start.sh restart` builds a new image
and the old one stays until you remove it.

## Engine and diagnostic switches

Read by the engine directly (export them in `scripts/local.sh`; `start.sh` passes them to both ranks, except the names
it maps itself — see the note above). The engine's own headers (`families/dsv41/native.zig`, `core/lanes/loop.zig`) and
[`zig/patches/README.md`](../zig/patches/README.md) carry the authoritative wording.

| Switch | Default | What it does |
| --- | --- | --- |
| `TF_DS_CLOCK_MARKS` | unset | with `--profile`: 1 the round's phase marks (splits the PDL chains), 2 layer-end, 3 the ratio-2 layers, 4 the sharded attention's a_q/a_idx/a_core — timing attribution, not for speed figures |
| `TF_DS_ABLATION_ID` | `off` | labels the run in both ranks' fingerprints — for A/B attribution in logs |
| `TF_DS_FIX_K` | unset | a measurement: every drafted stream verifies K drafts a round |
| `TF_DS_SOLO_OVERHEAD` | unset | `1`: a lone drafted stream's head windows cost the fixed draft allowance |
| `TF_DS_NO_COPIES` | unset | `1`: a drafted stream proposes no suffix-lookup copy windows |
| `TF_DS_IMAGE_CACHE` | on | `0`: pictures keep nothing and resume nothing (a request with pictures takes no cache key); the spill settings' fingerprint reads it too |
| `TF_DS_LOAD_PREFETCH` | on | `0` off: the weights' chunked load prefetch (32 MiB pieces, a 4 GiB lead, 8 threads) |
| `TF_DS_ARENA_GIB` | unset | a first block of device memory for the engine's buffers (unset: they take what they need; the pool's caches size by the context) |
| `TF_DS_ROUND_MS` | the served `ROUND_MS` | the lane core's round costs by rows (ms, comma separated; a four-node lane's rounds cost less) |
| `TF_DS_PROMPT_WINDOW_ROWS`, `TF_DS_PROMPT_GEMM_ROWS`, `TF_DS_PLAIN_ROWS` | 64, 128, 16 | prompt-kernel switches; bits may differ — set alike on every rank (a mismatch ends the start): a prompt chunk under WINDOW_ROWS takes the MoE decode window in place of the prompt kernels; over GEMM_ROWS the dense linears take the prefill GEMM; PLAIN_ROWS pads a mixed pack's plain (cuBLAS) linear so a token's bits do not change with the round's shape (`0`: off) |
| `TF_DS_CONNECT_S` | 300 | how long rank 1 retries its connect to rank 0 (seconds, 1..86400; `start.sh` validates; `zig/patches/0037`) |
| `TF_RDMA_TIMEOUT` | 14 | the RDMA proxy's per-try timeout as an exponent 1..31 (4.096 µs × 2^exponent; `0` refused) |
| `TF_DS_RDMA_CPUS` | inherited | the RDMA proxy thread's CPU (a core number; unset: the affinity it inherits) |
| `TENSORFOLD_API_KEY` | unset | an API key the server accepts (the environment's alternative to `--api-key`; `API_KEY=1` generates one in `$STATE_DIR/api-key` and passes `--api-key-file` instead) |
| `TENSORFOLD_REQUEST_LOG` | unset | each chat and completion body appended as one JSON line, images redacted, for replays |
| `TENSORFOLD_SEED_SALT` | 0 | the server's seeding salt (must be an integer) |
| `TENSORFOLD_NO_LIVE` | unset | suppresses the server's live status line |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | max(4 GiB, total/10) | device memory the server reserves off the pool (2 GiB up to the pool's size) |
| `TENSORFOLD_CUDA_MEMORY_LIMIT_GB` | unset | a positive GiB cap on the process's device memory |
| `TF_CUDA_DEVICE`, `TF_CUDA_SEGMENTS` | unset | the CUDA device and its segments the build and run pick |

## Logs

`stop.sh` saves each rank's log (gzipped, newest 10 kept, `LOG_KEEP`) to `~/.cache/dsv41-tensorfold/logs` before it removes
the container. While a rank runs, docker rotates its log at `LOG_MAX_SIZE` (`100m`), keeping `LOG_MAX_FILE` (3) files: the
engine writes a line for every response, so a monitoring poll (`/health`, `/metrics`) no longer grows it without end (#49).
`LOG_MAX_SIZE=` (empty) leaves the docker daemon's own log settings.
