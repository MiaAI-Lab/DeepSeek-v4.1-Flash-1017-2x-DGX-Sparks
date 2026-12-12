# Memory and safety

`CONTEXT` limits one request and, when `POOL` is empty, also sizes the shared pool of KV positions. Lowering it can evict conversations even when each conversation fits individually: several histories compete for the same positions. `POOL` can now keep more positions than the request window, but uses additional memory on both ranks; set `POOL`, not raw `TF_DS_POOL` / `TF_DS_WINDOW`. The separate prompt-state budget (512 MiB by default) does not add KV positions, and increasing it alone cannot fix an undersized pool. Placement still retires the oldest kept states, so a larger pool does not guarantee that an idle coordinator survives a succession of other conversations (#20, #27).

Admission reserves a stream's prompt *and* its reply together: `prompt + max_tokens + ROUND_ROWS + 2` positions (18 more at the default 16-row rounds), aligned to 4,096 (`model.chunk_rows`, 2,048 before `zig/patches/0106`; `zig/src/families/dsv41/lanes.zig:1166` with `zig/patches` applied; a request that names no budget gets `MAX_TOKENS`), and a request whose prompt and budget together exceed the pool is refused (`PromptTooLong`), not queued. So the equal split of a pool is not `POOL / PARALLEL` of context: at `POOL=2097152` with a 131,072-token reply budget, four equal streams fit about 393,000 tokens of context each (`2097152 / 4 - 131072 - 18`). Keeping `MAX_TOKENS` at what the harnesses send explicitly keeps requests that name no budget from reserving more than that.

### What the pool counts: live streams, kept states, and the metrics (issue #120)

Read from the engine with `zig/patches` applied (fork main, `TF_REF` `fbbc971`):

- **Admission counts live streams only.** A new prompt pass needs one free extent of the size above, clear of the
  *live* streams' extents (`lanes.zig` `fillOpen` → `placeKept`). Kept prompt states (the saved state of a finished
  turn, which the next turn of that conversation resumes from) do not reserve room against admission: while a placement
  still fits elsewhere, a kept state's rows and its old stream's extent (plus 32,768 rows to grow) are left alone so that
  conversation can resume in place; when it does not fit, kept states give their room **furthest past their due return
  first** (`zig/patches/0132`, `TF_DS_EVICT_ORDER=due`: a conversation is due back by its last pass plus the longest idle
  gap after which it came back before, so a finished subagent's state goes before an idle main conversation's; the oldest
  of a tie; `TF_DS_EVICT_ORDER=oldest`: oldest first), the one the new prompt resumes from last (rank 0 logs `dsv41: the
  kept state of N tokens at B goes stale: a placement needed its room (the victims' order)` for states of 65,536 tokens
  or more). The only kept state that holds its room is one whose rows lie inside a live stream's
  extent: that stream holds it. A request that resumes from a state a live stream still holds waits up to 10 s
  (`held_wait_ns`) for that stream to end so it can resume in place, then copies or evicts instead. With `KV_SHARD=1`
  the same placement runs inside one owner part (`parts.zig`), which also evicts kept states, and can move a live
  stream, before it reports the part full.
- **A request that does not fit waits; it is not refused.** When the live streams' extents leave no room (`ContextFull`)
  while another stream runs or a prompt pass fills, the request goes back to the front of the queue and is tried again
  when a stream ends (`zig/src/core/lane_host.zig`, `requeue`; counted in `tensorfold:preemptions_total`, shown as
  `requests_waiting`). Only a request whose own prompt and budget exceed what one request may hold is refused at once
  (`PromptTooLong`, or the chat layer's `context_length` error naming the window, before anything is placed).
- **Kept states are not tied to a client connection.** They stay until a placement needs their room, the prompt-state
  budget (512 MiB by default) retires the oldest, or the server restarts; with the spill tier (`SPILL_GIB`) a retired
  state can still be restored from disk. Nothing per conversation is reserved while its client is idle.
- **The metrics.** `tensorfold:kv_cache_usage_ratio{pool="i"}` (and its vLLM-style mirror `tensorfold:kv_cache_usage_perc{stream="i"}`) is
  *one live stream's* tokens divided by `CONTEXT`, one series per live stream (`zig/src/server/metrics.zig`): it is not
  the pool's fill and never counts kept states. The pool itself is `tensorfold:kv_pool_rows` (positions),
  `kv_pool_live` (rows the live extents hold, budgets included), `kv_pool_kept` (rows kept states hold outside live
  extents) and `kv_pool_free` (without `KV_SHARD`; with it, `tensorfold:kv_shard_part_free`, `_live_rows`, `_kept_rows` per `part="i"`, also
  under `kv_shard.per_part` in `/health`);
  `kv_pool_kept` can be most of the pool with `requests_running` at 0, and that room is still available to the next
  admission. `GET /lanes` (`zig/patches/0108`) lists each live request's slot and phase.

### `--compact-at`, `--compact-keep`, `--compact-memory`

These are rank 0 serve flags (`zig/src/server/compact.zig`); the recipe sets none of them. Pass them as extra arguments,
which go to rank 0 only (`./start.sh restart --compact-at 0.8 --compact-keep 32768`); rank 1 needs nothing. They bound
the **prompt one chat request renders**, in tokens, not the pool or a conversation's kept state:

| Flag | Unit | Meaning |
| --- | --- | --- |
| `--compact-at F` | fraction of `CONTEXT` in (0, 1], or `auto` | compact when the rendered prompt plus the request's `max_tokens` (else `MAX_TOKENS`) exceeds `floor(F * CONTEXT)` tokens; `auto` compacts past `CONTEXT - max(15% of CONTEXT, 16,384)`. A prompt the window refuses outright (`context_length`) is compacted too instead of failing |
| `--compact-keep N` | tokens | the newest user/assistant turns kept verbatim, counted back from the end until they reach `N` tokens (default `min(20000, CONTEXT / 4)`); the system/developer lead is always kept |
| `--compact-memory DIR` | a directory inside rank 0's container | stores each conversation's note (`<key>.md`, `<key>.json`, keyed by the hash of its first system and user messages) so the next turn extends it instead of summarizing the whole history again; without a bind mount it is lost when the container is replaced |

Compaction runs on `/v1/chat/completions` (streamed or not) for any request with a `messages` array: the server asks the
model itself (thinking off, greedy, up to 1,024 tokens a step) for a Markdown note of the turns between the lead and the
kept tail, replaces those turns with one message starting `Memory of the earlier conversation:`, and answers the
shortened prompt; the reply's `runtime.compaction` carries `messages_compacted`, `kept_messages`, `note_tokens` and the
note. A client that sends the compacted history back next turn keeps the note (the marker is found again). It is lossy,
it costs a summarizing pass at every compaction, and it rewrites the prompt the prompt cache keys on (the first turn
after a compaction reuses at most the lead's cached prefix). It shortens what one request places in the pool; it does not shrink or evict a kept
state, so it is not a footprint bound for an idle conversation (the pool already evicts those once past their due return, above).

Measured on a 2x DGX Spark serving (`POOL=2097152`, drafts on, the pool of `0008`, #10): four concurrent cold prompts of 500,601 tokens each — 2,002,404 positions live at once, 96% of the pool — were all admitted and answered (a 1,273 s round). The head's `MemAvailable` sat at 6.2-6.3 GiB idle and bottomed around 3.3 GiB during the four parallel cold prefills (memguard's floor: 2.5 GiB): four parallel cold prefills of long prompts are the worst case for available memory, and staggering session starts a minute or two apart keeps the dip well above the floor. These numbers are with the head running headless — a desktop session on the head takes a GiB or two of the same headroom, and with one running the worst-case dip lands under memguard's floor (an earlier setup here, desktop on, could not hold even a 1,048,576-position pool and ran a halved window instead; the head went headless before the pool was raised at all).

“Computed prefill” counts prompt tokens processed again; “cached prefill” counts reused prompt tokens. Fresh unrelated prompts, including the default randomized `tools/bench.py` workload, are expected to have no cache hits. For a continuing long conversation, check the server's cached-token counters and use `python3 tools/prompt_reuse.py --require-counter`; a dashboard showing zero may also mean it does not read the server's counter. Short prompts may not retain a snapshot.

`/health`'s `prefill_tokens_per_second` is set when a prompt pass ends and shown for 2 s after it (the engine's
`zig/src/core/lane_host.zig`), so it reads 0 for the whole of a long pass: a dashboard showing high power with no decode
and prefill 0 is usually one long cold prefill, not a hang (#18, #34).

A Spark's GPU shares its memory with the host. A rank that takes all of it does not get a clean error: the machine stops
answering and has to be power-cycled (this happened once, with the engine's reserve lowered to 10 GiB). So:

- the engine's own reserve (`TENSORFOLD_MEMORY_RESERVE_GIB`, 12.2 GiB) is left alone: do not lower it to make the weights fit;
- `start.sh` checks `MIN_AVAIL_GIB` on both Sparks before it stops or starts anything, and stops a running server before
  it builds or downloads;
- `scripts/memguard.sh` runs on both Sparks while the server is up and kills the rank's container (kill first, log after)
  on either of two levels, sampling every 0.25 s: `MemAvailable` under `MEMGUARD_HARD_GIB` (1 GiB) in two samples in a row, or under
  `MEMGUARD_GIB` (2.5 GiB) for `MEMGUARD_HOLD_S` (4) seconds without once coming back over it. A long prompt's workspace takes a few GiB
  for a moment and gives them back; such a dip is logged with its length and lowest value (`... and recovered: no kill`) and the rank
  lives. It is a brake, not a guarantee: a very fast allocation can outrun it. Its log is
  `~/.cache/dsv41-tensorfold/logs/memguard.log`;
- **what holds `MemAvailable` above the floor while a rank runs: nothing**, with `ENGINE=zig`. The 12.2 GiB reserve only
  shapes what the engine allocates when it loads (its boot line reads `4 streams at once, 0.00 GiB each ... of 0.0 GiB left after a
  12.2 GiB reserve` on a head with a 524,288-token window: nothing is left over for the streams); a prompt's prefill workspace, the
  prompt cache (512 MiB), the graphs and everything else on the Spark then draw from what `MemAvailable` still shows, and
  `memguard` kills the rank when that reaches `MEMGUARD_GIB` ([issue #4](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/4):
  a head with a desktop, sparkDash and hermes read 7 GiB right after the load and was killed at 4.085 GiB during a cache-hit turn at 265K tokens).
  `start.sh` now prints `MemAvailable` on both Sparks after the load and warns when either is within 3 GiB of the floor. On a head
  that is that close: stop what does not need to run there (the desktop session: `sudo systemctl set-default multi-user.target`
  and reboot; other containers; sparkDash and similar on the worker or another machine), keep `MIN_AVAIL_GIB` as it is, and do not
  raise `MEMGUARD_GIB` (a higher floor kills sooner). The defaults are the loose end of what has been run here (2.5 GiB floor, 4 s hold, 1 GiB
  hard floor; the long-prompt runs in [Status and measurements](measurements.md) used 2.5): a lower floor or a longer hold trades the kill for the risk of freezing the Spark. `ENGINE=jl` does check at run time: it refuses admissions under a 4 GiB hard floor, falls
  back to 2K prompt segments and runs a missing graph eagerly instead of capturing it ([docs/jl-engine.md](jl-engine.md)); its boot check also sizes the pool to what the
  head can spare.
- the KV cache is small (compressed FP4 with block scales; about 0.5 GiB at 262,144 tokens and ~1.8 GiB at the full window,
  by two memory readings); it is sized from `CONTEXT` when the model loads and shared by the streams. Most of the
  memory is the weights (~99 GiB, of which ~3.5 GiB are the drafter's), so the head's other software decides what is left.

## Host settings and large copies

- **Kernel memory sysctls** (`vm.lowmem_reserve_ratio`, `vm.watermark_boost_factor`, `vm.min_free_kbytes`) are not
  tested with this recipe. The kernel's `MemAvailable`, which `scripts/memguard.sh` reads, already subtracts the zones'
  reserves, so lowering them raises the reading partly on paper: memguard's floor then sits that much closer to real
  exhaustion (issue #117).
- **A raised `vm.min_free_kbytes` makes every memory check misread the host** (issue #143). Sparks that ran an earlier
  vLLM recipe often still carry one (e.g. 5 GiB from a file under `/etc/sysctl.d/`). The kernel's watermarks scale with
  it: once it is past about 0.5 GiB on a Spark, each zone's low watermark is ~1.25x and its high watermark ~1.5x of it
  (`watermark_scale_factor`'s 0.1% of memory is the floor below that), and `MemAvailable` subtracts the high watermarks
  outright and up to the low ones again from the page cache. At 5 GiB that is ~7.5 GiB, up to ~13 GiB, of a
  `MemAvailable` that reads near 0 with the weights loaded while `MemFree` still shows ~7.8 GiB. All three checks read
  `MemAvailable` (`MIN_AVAIL_GIB` in `start.sh` through `scripts/memavail.sh`; the engine's load-time
  `TENSORFOLD_MEMORY_RESERVE_GIB`, default `max(4 GiB, MemTotal / 10)` = 12.2 GiB, `zig/src/native/cuda_memory.zig`;
  and `scripts/memguard.sh`), so the symptoms are: **the default reserve will not load on a Spark with plenty of free
  memory**, and once it is forced to load (a lowered reserve) memguard kills the rank at once. Do not work around them
  by lowering the reserve or turning memguard off: that is the chain that ended in a frozen, page-cache-starved head
  (kswapd at ~90% CPU, PSI memory full ~11%, generation stalled) in #143. Check and fix the sysctl instead:

  ```bash
  cat /proc/sys/vm/min_free_kbytes                      # stock on a Spark: ~45000 (about 44 MiB)
  grep -E 'MemFree|MemAvailable' /proc/meminfo          # stock: MemAvailable >= MemFree (it adds the page cache); several GiB under MemFree: a raised watermark
  grep -rn min_free_kbytes /etc/sysctl.conf /etc/sysctl.d/   # every file that sets it, or it comes back at the next boot
  ```

  `start.sh` checks this on both Sparks before it stops anything (`DRY_RUN=1 ./start.sh` too): when a Spark's zone high
  watermarks (`/proc/zoneinfo`) hold back `WATERMARK_WARN_GIB` (1 GiB) or more, it warns with that Spark's
  `vm.min_free_kbytes` (and `vm.watermark_scale_factor` when it is not the stock 10), how much `MemAvailable` reads short,
  the stock value and the commands below; a `MIN_AVAIL_GIB` refusal or a low-headroom warning on that Spark names it
  too. It warns rather than refuses, as the checks that read `MemAvailable` still decide.

  Remove the setting from every file (and any deploy script that sets it), then `sudo sysctl -w vm.min_free_kbytes=<the
  stock value>` or reboot, on both Sparks. #143's pair loaded at the default 12.2 GiB reserve once it was back at the
  stock value, held 7.0-7.9 GiB (head) and 8.8-9.7 GiB (worker) of `MemAvailable` from idle to four 500K sessions, and
  ran a 24-hour soak without a false trip; at 2 GiB it loaded too, but a full pool left `MemAvailable` at 1.7-1.9 GiB,
  under memguard's 2.5 GiB floor.
- **A large file copy on a serving Spark** fills the page cache and can hold `MemAvailable` under memguard's floor long
  enough for it to stop the rank (a 5.8 GB copy did, issue #117). `start.sh` stops the server before it prepares; a copy
  you start yourself, or `scripts/prepare.sh` run on its own, does not. Stop the server first, or copy with direct I/O
  (`dd iflag=direct oflag=direct`, `rsync` from the other Spark).
