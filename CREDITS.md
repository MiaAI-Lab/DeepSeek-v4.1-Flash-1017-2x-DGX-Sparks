# Credits

This repository is a recipe: scripts, a Dockerfile and a checked list of pins that put other people's work together on
two DGX Sparks. Almost everything that makes it work was built by others. Its own work is licensed under the Apache
License 2.0 ([`LICENSE`](LICENSE)); [`NOTICE`](NOTICE) carries the notices that go with it.

## Model and weights

- **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** by
  [DeepSeek](https://huggingface.co/deepseek-ai): the model, its weights (MIT, Copyright (c) 2023 DeepSeek), its DSpark
  draft blocks and its reference inference code. Engram's two n-gram tables are read unquantized from DeepSeek's own
  shards 47 and 48 of this release; `scripts/prepare.sh` downloads them.
- **[`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw)**
  by Mia's AI Lab ([Mia-AiLab](https://huggingface.co/Mia-AiLab)) (MIT): the EAQ v1 EXL3 quantization this recipe serves
  by default (experimental; its model card measures no quality against the source model). The experimental EAQ v1.1 pack
  [`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw)
  is opt-in with `EAQ_V1_1=1`; its model card says EAQ v1 stays the recommended pack. The weights are not part of this
  repository.
- **[`Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw)** by
  Mia's AI Lab: the earlier EXL3 release whose per-tensor widths both EAQ packs equal (46,702 comparable tensors, by
  its model card), and the checkpoint the dsv41 family's two-node recipe was written against.
- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp ([turboderp-org](https://github.com/turboderp-org)) (MIT): the
  EXL3 format and its quantizer.

## Engine

- **The engine pin `fbbc971` and the rebase of the patch series onto it** (`TF_REF` and `zig/Dockerfile`'s pin, the retirement of
  `zig/patches/0002-c3-engram-lanes.patch` and `0006-image-prompt-cache.patch`, the twelve patches adapted to the engine's prompt
  pass in pieces, `zig/patches/0034-rebase-followups.patch`, and the `TF_FILL_*` settings passed by `start.sh`) was authored by
  **eleata** ([eleata](https://github.com/eleata)) in [pull request #77](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/77)
  (commit [`b478ccc`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/77/commits/b478ccc071ed0bfd60da64d27d9b0262f239cf3d)); carried as sent, with the
  follow-ups Mia's AI Lab added on top (see the entries below).
- **`zig/patches/0035-engram-lead-failure-paths.patch`** (an Engram prompt read that fails on one rank ends the pair as
  `EngramRankFault`, a table shorter than the hasher's row range is refused at start, the follower joins its Engram readers on
  every exit, and the AIO, `Model.open`, `Pool.init` and `Tables.open` failure paths release what they made) was authored by
  **Hector Isaza** ([hecisaza](https://github.com/hecisaza)) in [pull request #79](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/79)
  (commit [`549f473`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/79/commits/549f473d4a5fd2ba39dc6eb666255a18bece098e)); carried as sent.
- **`zig/patches/0046-server-get-delete-body-discard.patch`** (a `GET` or `DELETE` body is read and dropped before its route, so a kept
  connection cannot hand those bytes to the next request) was authored by **Christopher A. Williamson** ([cawilliamson](https://github.com/cawilliamson)) in
  [pull request #37](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/37) of the 4-Spark recipe, where it is `0044`
  (commit [`0430154`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/37/commits/0430154e85ed00702a76989f7ba83282eb3eefd8)); carried as sent, renumbered.
- **`zig/patches/0049-first-draft-depth.patch`** (a stream's first drafts after its prompt take the head's depth) was authored by **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) in [pull request #104](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/104), ported from his own engine line onto the pinned engine.
- **`zig/patches/0050-draft-calibration.patch`** (`TF_DS_T25_DRAFT_CAL`, the per-stream draft calibration) was authored by **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) in [pull request #105](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/105), ported from his own engine line onto the pinned engine.
- **`zig/patches/0134-draft-cal-first-round-weight.patch`** (a cold stream's first `TF_DS_T25_DRAFT_CAL` verify folds in at the weight) is Fix A of [issue #146](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/146) by **Giorgio De Trane ([Gdetrane](https://github.com/Gdetrane))**, who diagnosed the shared-round stall and measured the fix on a GB10 pair; ported with tests by Mark Bakhit ([Archmonger](https://github.com/Archmonger)).
- **`zig/patches/0051-prompt-rows.patch`** (`TF_DS_PROMPT_WINDOW_ROWS` and `TF_DS_PROMPT_GEMM_ROWS`) was authored by **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) in [pull request #106](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/106), ported from his own engine line onto the pinned engine.
- **`zig/patches/0064-dsml-opener-short-payload.patch`** (a tool-call block too short to hold the DSML block it opens with is no
  longer cut as one) was authored by **Hector Isaza** ([hecisaza](https://github.com/hecisaza)), first as `0053` of the 4-Spark recipe in
  [pull request #50](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/50).
- **`zig/patches/0065-dsml-value-holds-closer.patch`** (a DSML parameter value that holds its block's own closer keeps
  its call, streamed live or held by `TENSORFOLD_TOOL_STREAM`) was authored by **Hector Isaza**
  ([hecisaza](https://github.com/hecisaza)), its parse first as `0052` of the 4-Spark recipe in
  [pull request #49](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/49); its live
  mode keeps the live call streaming of `0048` by **[nuk3s](https://github.com/nuk3s)**.
- **`zig/patches/0066-load-prefetch.patch`** (`TF_DS_LOAD_PREFETCH`, the rank cache read ahead of the weight loader) was
  authored by **[shalk3](https://github.com/shalk3)** in
  [pull request #20](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/20) of the 4-Spark
  recipe, where it is `0046` (commit
  [`bf514ca`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/20/commits/bf514caf66de2843baaa8b4fc7af18957ffb1bfb)); ported
  to this engine by **Hector Isaza** ([hecisaza](https://github.com/hecisaza)), who made it skip the expert entries this
  engine's loader reads whole with direct reads.
- **`zig/patches/0067-orphan-dsml-closer-diagnostic.patch`** (a diagnostic for replies made only of orphan DSML closing tags)
  was authored by **[SvangenStudios](https://github.com/SvangenStudios)** in
  [pull request #32](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/32) of the 4-Spark
  recipe, where it is `0043`; ported to this engine by **Hector Isaza** ([hecisaza](https://github.com/hecisaza)).
- **`zig/patches/0068-rdma-proxy-cpus.patch`** (`TF_DS_RDMA_CPUS`, the RDMA proxy thread pinned to a CPU) is the 4-Spark
  recipe's setting from its `0001`, written by **Mia's AI Lab**, with the temperature measurement by
  **[making](https://github.com/making)** in
  [issue #40](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/issues/40) there; ported to
  this engine by **Hector Isaza** ([hecisaza](https://github.com/hecisaza)).
- **`zig/patches/0091-prefill-slice.patch`** (`TF_DS_PREFILL_SLICE`, the layer-sliced prompt prefill) was authored by **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) in [pull request #107](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/107), ported from his own engine line onto the pinned engine.
- **`zig/patches/0092-expert-prune-cap.patch`** (`TF_DS_T13_EXPERT_PRUNE`, `TF_DS_T13_EXPERT_CAP` and `TF_DS_T15_PLACE_BOUND`; the default rule behind `TF_DS_T13_EXPERT_PRUNE=1`, p85k, is [Jay Leaton](https://github.com/jayleaton)'s rule) was authored by **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) in [pull request #108](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/108), ported from his own engine line onto the pinned engine.
- **`zig/patches/0093-keyed-draft.patch`** (`TF_DS_T26_KEYED_DRAFT`, the keyed draft noise) was authored by **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) in [pull request #109](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/109), ported from his own engine line onto the pinned engine.
- **`zig/patches/0094-device-draw.patch`** (`TF_DS_T27_DEVICE_DRAW`, the on-device draw of sampled rows) was authored by **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) in [pull request #110](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/110), ported from his own engine line onto the pinned engine.
- **`tools/claims/0046-server-get-delete-body-discard.sh`** (checks that patch on a running server) was written by **Hector Isaza**
  ([hecisaza](https://github.com/hecisaza)) with the verify step of [inference-agent-kit](https://github.com/hecisaza/inference-agent-kit), in
  [hecisaza/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold](https://github.com/hecisaza/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold)
  (commit [`10c4c7c`](https://github.com/hecisaza/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/commit/10c4c7c21679f920aa2780d25a0019989ff284af)); unchanged below the header this recipe
  added, except for the connection check Mia's AI Lab added, so a server that is down exits 2, not 1.
- **EAQ v1.1 support** (`EAQ_V1_1=1`) was authored by **Mykhailo Tamarin** ([MykhailoTamarin](https://github.com/MykhailoTamarin))
  in [pull request #57](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/57) (Apache-2.0):
  **`zig/patches/0024-mixed-pack.patch`** and **`zig/patches-inputs/0001-mixed-pack-rank-cache.patch`** (the EAQ v1.1 mixed
  pack: the rank-cache planner plans a BF16 `.weight` linear where an EXL3 pack has trellis/suh/svh, and the engine runs
  it as a plain BF16 linear through the vision tower's cuBLAS `linearBf16`), **`zig/patches/0025-widen-bf16.patch`** and
  **`zig/patches-inputs/0002-widen-bf16.patch`** (widen a BF16 checkpoint tensor to the f32 entry the loaders plan for
  it; EAQ's eight `attn.indexer.weights_proj.weight` are BF16), **`zig/patches/0026-plain-rows.patch`** (a mixed pack's
  plain linears over a fixed row count, `TF_DS_PLAIN_ROWS`), the `EAQ_V1_1` setting and its pins, the second checkout's
  patches in `zig/Dockerfile`, and `scripts/test_mixed_pack_patch.py`. His patches `0009`, `0011` and `0012` were
  renumbered `0024`-`0026` and rebased after the port's series by Mia's AI Lab.
- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart ([ashhart](https://github.com/ashhart)) and the
  TensorFold contributors (Apache-2.0): the native Zig engine, its OpenAI-compatible server, its lane core, CUDA runtime,
  Triton AOT loader and EXL3 module.
- Whatever else in this recipe is TensorFold's own code, behavior or format (the server and its flags, the API key file's
  format and its permission rule, the lane core, the capabilities report the scripts check against) is credited to the
  TensorFold contributors named above; this recipe only runs it.
- **The DeepSeek-V4.1-Flash family on TensorFold's native engine** was written by
  [BertholomusAI (Albert Lee, @bertholomus)](https://github.com/bertholomus): the `dsv41` family (prompt and decode
  paths, DSpark drafting, Engram, the RDMA ring between two nodes, the vision tower and aligner), in their fork
  [bertholomus/TensorFold, branch `deepseek-v41-zig`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig)
  at commit [`fbbc971`](https://github.com/bertholomus/TensorFold/commit/fbbc97132cd004237d9887b8d3185896efaedc5c), the
  branch tip of 2026-10-23 (pinned since pull request #77; it was [`629c524`](https://github.com/bertholomus/TensorFold/commit/629c524a0ea57512a5342abb498d1b7c25353343)
  before) (Apache-2.0). This recipe builds that commit and serves both ranks with it. Commits by other authors in that branch:
  - **[sayyidfareed](https://github.com/sayyidfareed)**: the RDMA GID index and endpoint MTU negotiation (#12) and a
    buffered descriptor for the direct-IO test (#9);
  - **[Lucas Peters (@lucas-peters)](https://github.com/lucas-peters)**: the prompt indexer's 16-byte-aligned row-block
    pointers (#4);
  - **lepetitprince716-prog**: the loader reading each layer's expert run from the rank cache whole (#18);
  - **LeetJoe**: escaping the image placeholder in a message's own text (#17);
  - **Manrique ([hashd1ve](https://github.com/hashd1ve))**: a prefix two conversations share no longer stales the first one's
    kept states, and the room each kept extent keeps for its conversation's next turn (#26, `629c524`); and, between `629c524`
    and `fbbc971`, a prompt pass run in pieces between the other streams' rounds (`TF_FILL_CHUNKS`, `TF_FILL_ROUNDS`, `a27d2f0`),
    a piece's Engram read-ahead serving the next one with a short prompt run whole (`TF_FILL_FIRST`, `45c25b1`), prompts with images
    keeping and resuming their prompt states, matched by the images' digests (`3de79d8`), and DSML calls read from their own tags
    (`4803479`);
  - **[Jay Leaton (jayleaton)](https://github.com/jayleaton)**: the JSON writer escapes a UTF-8 sequence cut off at a string's
    end as U+FFFD instead of slicing past it (`0937cc1`);
  - **[Nathan McBride (nmcbride)](https://github.com/nmcbride)**: the chat-template appends in place when a namespace string
    accumulates, and sizes a new append buffer exactly (`6ddebc6`, `5699d86`);
  - **[sayyidfareed](https://github.com/sayyidfareed)** reported the overwrite of a retained prefix by a growing history
    (TensorFold PR #10) that `9f82099` fixes, by BertholomusAI;
  - **[William J Riley (willjriley)](https://github.com/willjriley)**: the RDMA gather proxy's idle nap
    ([TensorFold PR #27](https://github.com/bertholomus/TensorFold/pull/27), `af26d42b`), whose logic
    `zig/patches/0010-rdma-idle-nap.patch` ports to the Zig ring.
- **The inputs' tools** (`tf-dsv41-rank-cache`, which writes a rank's weight file from the checkpoint alone with no GPU
  and no Python, and the standalone `make_token_map.py`, `make_rope.py` and `make_bias_vl.py`) were written by
  BertholomusAI in their fork's branch
  [`deepseek-v41-zig-tp4`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig-tp4) at commit
  [`5940208`](https://github.com/bertholomus/TensorFold/commit/59402086381a42c74d53053443224eec2790b4c5) (Apache-2.0).
  `zig/Dockerfile` builds that commit as well and keeps only those files; it serves nothing.
- **The kernel kit** (the family's Triton kernels as captured binaries, the EXL3 kernels, Engram's constants, the vision
  tower's attention kernel) is the `kit/` of BertholomusAI's two-node recipe
  [bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10)
  at [`abe07c7`](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/commit/abe07c7d509a0199cc7fec15263be2aa52ac652f),
  authored by BertholomusAI (Apache-2.0), with the `_topk_sel` variant for prompts of exactly 512 or 513 tokens by
  [Lucas Peters (@lucas-peters)](https://github.com/lucas-peters) (#13); `scripts/prepare.sh` fetches it at that commit and
  checks it against its MANIFEST. The kit's own licenses (`kit/KIT-LICENSES.md`) cover the parts it carries: Triton (MIT),
  PyTorch's attention kernel (BSD-3-Clause, built on NVIDIA CUTLASS, BSD-3-Clause) and the EXL3 format of ExLlamaV3.
- The served settings `scripts/config.sh` starts with (`TF_DS_REPLAY_FLOOR=1`, CUDA graphs, the mixes' side stream, the
  paced L2 prefetch, Engram by AIO, 1,048,576-token window, 4 streams, temperature 1.0 / top-p 0.95 / top-k 20) and the
  two ranks' launch commands in `start.sh` are BertholomusAI's, from their recipe's README ("Run it (v0.6.0, the Zig
  engine)").

## Scripts

- The scripts' structure, the layered settings (`scripts/config.sh`), the node discovery and NFS volumes
  (`scripts/nodes.sh`), `stop.sh`, the start banner and the image's build pattern come from Mia's AI Lab's
  [GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold)
  (branch `zig-engine`) and from Mia's AI Lab's four-Spark DeepSeek-V4.1-Flash-1017 recipe, with code those contributors
  authored in the GLM recipe:
  - **webzone**: both PCIe links of a cabled QSFP port as rails (the DGX Spark "twins") in `scripts/nodes.sh`
    ([`d5afeb0`](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/commit/d5afeb0));
  - **[Alexbob0](https://github.com/Alexbob0)**: workers given by host name and `FABRIC_PEER` resolution in
    `scripts/nodes.sh` ([`5e1bf27`](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/commit/5e1bf27));
  - **john**: each rank given its link's address of the head as its rendezvous (`LINK_HEAD_ADDR`), kept in
    `start.sh` ([`58eaed0`](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/commit/58eaed0)).
- `start.sh`'s `FOREGROUND=1` watch loop (`foreground()`) is adapted from the same recipe's `start.sh` (Mia's AI Lab), cut down to
  the one worker. The `API_KEY=1` option (a mode-600 key file, mounted read-only into rank 0 for `tensorfold-native serve
  --api-key-file`, and the `Authorization` header in `start.sh` and `tools/client.py`) was written for this recipe; the key
  file's format and permission rule are the engine's (`zig/src/server/auth.zig` in TensorFold, Apache-2.0).
- Scripts and tests contributed through pull requests, each authored by the person named:
  - **aoeu10** ([aoeu10](https://github.com/aoeu10)): the check of the worker's model, kit and token-map file view before ranks stop
    or launch (`scripts/nodes.sh`, `scripts/prepare.sh`, `start.sh`) and `scripts/test_worker_files.py`, in
    [pull request #25](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/25)
    (commit [`9840ede`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/commit/9840ede96036ef4950d5cca7886e0b442bdf2e5c));
  - **Matthew Vandergrift** ([mvandergrift](https://github.com/mvandergrift)): the worker's cache cleanup without bare globs, for a login
    shell that rejects them (`scripts/prepare.sh`), and `scripts/test_worker_rank_cache.py`, in
    [pull request #19](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/19)
    (commit [`8a9093d`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/commit/8a9093da071f45a6139aa7152d57ca0c248b41fc));
  - **yume-arasaki** ([yume-arasaki](https://github.com/yume-arasaki)): `tools/bench.py` defaulting to the port `scripts/local.sh`
    sets, and `tools/test_bench_config.py`, in
    [pull request #39](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/39)
    (commit [`8432467`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/commit/84324677a9d6a9a22381458f1aba40f7b4ab02d7));
  - **sunlinhua-dotcom** ([sunlinhua-dotcom](https://github.com/sunlinhua-dotcom)): the `ABLIT=1` fix that gives the overlay's cast MTP
    tensors their stock F16 back (`scripts/ablit_stock_dtypes.py`, `scripts/prepare.sh`, `scripts/config.sh`), found in
    [issue #11](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/11) and sent as
    [pull request #12](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/12)
    (commit [`32907a1`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/commit/32907a1c70ce92dd3d1710e777625dd199f8cecf)).
- **`model/chat_template.jinja`** was written by Mia's AI Lab ([Mia-AiLab](https://huggingface.co/Mia-AiLab)) for
  [`Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw): a Jinja
  port of the checkpoint's own `encoding/encoding.py` (DeepSeek, MIT). The file here is that file with one change, by
  **hashd1ve** ([hashd1ve](https://github.com/hashd1ve), issue
  [#1](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/1)): each piece of the prompt is written out
  as it is made (`{{- "" + X -}}`) instead of being added to one growing string (`{% set ns.out = ns.out + X %}`), which the
  `dsv41` engine copied on every append. hashd1ve wrote the change and checked that the rendered prompt is unchanged.
- **`tools/validate.py`** was written by Mia's AI Lab for the four-Spark DeepSeek-V4.1-Flash-1017 recipe.
- Taken from the GLM-5.3-Flash recipe, with the model name and the native server's reply fields changed:
  `tools/client.py`, `tools/toolcheck.py` and `tools/needle.py` by Mia's AI Lab; `tools/end_of_turn.py` by
  **[Alexbob0](https://github.com/Alexbob0)**; `tools/anthropiccheck.py` by **Eduardo Florencio**
  ([eduffd](https://github.com/eduffd)); `scripts/zig_flags.py` (the serve flags checked against
  `tensorfold-native capabilities --json`), `scripts/publish-image.sh` and the registry pull in `scripts/prepare.sh`, and the
  issue and pull request templates and `FUNDING.yml` in `.github`, by Mia's AI Lab.
- **`zig/patches/0001-c7-indexer-split.patch`** is a change to BertholomusAI's engine written by Mia's AI Lab for this recipe (Apache-2.0),
  a row split of the prefill indexer between the two ranks; that it is on by default only in prompt chunks that end at token 131,072
  or later (and the measurement behind it) was authored by **aaa4xu** ([aaa4xu](https://github.com/aaa4xu)) in
  [pull request #35](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/35) (commits
  [`2550cda`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/commit/2550cda45573a8a0ff287ec606005412014ed7c1) and
  [`7b8e40c`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/commit/7b8e40c4e6ddde5e55c4ab6b200c54940d040a24)).
  A second AIO ring for Engram reads (`0002`, written by Mia's AI Lab, off by default) was retired when the pin moved to `fbbc971`,
  whose `TF_DS_ENGRAM_LEAD` does its job. A prompt-cache placement
  patch (0003) was dropped when the pin moved to `629c524`, which places kept states itself. The idea of splitting the indexer is credited to drowzeys, from the GLM-5.3-Flash recipe's design; no code of
  that recipe was used. They modify code by TensorFold's contributors and BertholomusAI, which keeps their licences.
- **`zig/patches/0005-prefill-interleave.patch`** was authored by **[Coinupbtc](https://github.com/Coinupbtc)** (@Coinupbtc), in [pull request #5](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/5)
  (commit [`27e02c6`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/5/commits/27e02c605eae0997ed9161baaf583dd3ad431bb3)) of this repository, for issue #3: between two chunks of a long prompt pass, the other live streams get decode rounds and
  their cancels are taken (`TF_DS_PREFILL_INTERLEAVE_MS`), with its host test and the bit-identity runs in the pull request. It is carried here as it
  was sent, and adapted to the `fbbc971` pin by eleata (pull request #77). **`zig/patches/0006-image-prompt-cache.patch`** (issue #2), written
  for this recipe on top of it, was retired by that pin move: the engine's own `3de79d8` (by Manrique, above) keeps image prompt states.
- **`zig/patches/0027-tool-call-prose.patch`** (the text before a reply's tool calls is its content) was authored by
  **[Coinupbtc](https://github.com/Coinupbtc)** in [pull request #44](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/44)
  (commit `3ff606e`, sent as `0012`; carried as sent, renumbered after the port's series).
- **`zig/patches/0028-plain-request-text.patch`** (a request's own text never becomes a control token, issue #21) was authored by
  **[Coinupbtc](https://github.com/Coinupbtc)** in [pull request #43](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/43)
  (commit `d330a6d`, sent as `0013`); renumbered after the port's series, its tokenizer hunk merged onto `0023`'s
  `encodeText`, and the Anthropic `count_tokens` route's masking added, by Mia's AI Lab.
- **`zig/patches/0029-anthropic-budget-default.patch`** (the Anthropic frontend accepts thinking without `budget_tokens`) was
  authored by **Maciej Kowalik ([koniaik](https://github.com/koniaik))** in [pull request #53](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/53)
  (commit `ba7b21e`, sent as `0014`); renumbered, and changed by Mia's AI Lab so that a `budget_tokens` that is sent but
  invalid is still refused.
- **`zig/patches/0030-anthropic-context-management-lenient.patch`**, **`0031-anthropic-system-anywhere.patch`** and
  **`0032-stream-keepalive-ping.patch`** (the Anthropic frontend's `clear_thinking` and mid-conversation `system` tolerance, and the
  streaming keep-alive ping) were authored by **Maciej Kowalik ([koniaik](https://github.com/koniaik))** in pull requests
  [#71](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/71) (commit [`ed9b692`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/71/commits/ed9b692424ea9cb88f901b18765ed43a411927c3)),
  [#72](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/72) (commit [`63f9a16`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/72/commits/63f9a16c2895d0f7e69187949455ef78bc834588)) and
  [#76](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/76) (commit [`449467c`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/76/commits/449467c33ba46f74afbb8d6c573716b5c690ee79)); carried as sent, with host
  tests added by Mia's AI Lab.
- **`zig/patches/0033-graph-cap.patch`** (the CUDA graph cache keeps at most `GRAPH_CAP` graphs, issue #69) was authored by
  **E-Zou Shen ([ezoushen](https://github.com/ezoushen))** in [pull request #70](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/70)
  (commit [`a1ceaf0`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/70/commits/a1ceaf0fd88892712f748e3080e187d2b6526396), sent as `0031`); carried as sent, renumbered.
- **`zig/patches/0036-metrics-cached-prompt-tokens.patch`** (cached prompt tokens in `/metrics`, `/health` and `max_model_len` in `/v1/models`, issue #58): the
  cached-token counter, its vLLM-named repeats and the engine flag that turns them on were authored by
  **[manuel1618](https://github.com/manuel1618)** in [pull request #8](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/8) of the 4-Spark recipe
  (commit [`03f489f`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/commit/03f489f)), a backport of the TensorFold commit `ce0d9053` by **[juliankang4](https://github.com/juliankang4)**; adapted here by Mia's AI Lab,
  which added the `/health` totals and `max_model_len`. **`0037-rendezvous-ports-early.patch`** was written by Mia's AI Lab after the 4-Spark recipe's `0035`, which fixed the problem found in [that recipe's issue #3](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/issues/3) and diagnosed there by **shanedertrain** ([shanedertrain](https://github.com/shanedertrain)). **`0038-aligned-index-views.patch`** was written by Mia's AI Lab after the 4-Spark recipe's `0005` and `0007`.
- **`zig/patches/0004-call-gate.patch`** (`tool_choice` enforcement) was written by Mia's AI Lab (Apache-2.0). Its new file,
  `zig/src/core/lanes/call_gate.zig`, is Mia's AI Lab's Zig call gate for the Flash Next CUDA engine (commits `49350ed6` and
  `c948979c` of 2026-10-07, with fixes `06cbbf72` and `1b082936`), which is itself a port of the call gate in TensorFold's
  Python engine (`call_gate.py`, by the TensorFold contributors, Apache-2.0). The rest of the patch wires it into the
  DeepSeek-V4.1 lanes.
- **The port of the GLM spill tier and KV sharding** (the engine patches `zig/patches/0011-...` to `0022-...` and their settings; KV sharding built on `0008`'s pool) carries work
  authored by **Robert Wojciechowski ([wojo](https://github.com/wojo) on GitHub, [@rwojo](https://x.com/rwojo) on X)** in the GLM-5.3-Flash recipe: the spill tier (`0088`,
  [PR #78](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/pull/78)), spill v2 blocks, quotas and
  crash recovery (`0110`, [PR #124](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/pull/124)),
  chat continuation (`0111`, [PR #128](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/pull/128)),
  the parked-page startup budget (`0119`, [PR #149](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/pull/149))
  and KV sharding with prompt borrowing and the ring exchange (`0118`, [PR #152](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/pull/152)), ported by
  him to TensorFold's native engine and the dsv41 family (Apache-2.0). Spill v2's block store (the 2,048-token block layout,
  lineage, the write-at-keep ring, release and fsync order, read-ahead) is **[BadAd84](https://github.com/BadAd84)**'s block-tier
  design from that recipe (#118), credited in the patches' headers. BadAd84 also authored code in
  [PR #124](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/pull/124): the CPU checks
  `tools/spill_blocks_check.py` and `tools/spill_blocks_mutants.sh` (commit
  [`269dc92`](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/pull/124/commits/269dc92f6b288a801ef3919826ec3a0a738e8c12)),
  which `0013` ports as `core/spill/store_test.zig`, and twelve fix commits to `0110` there, from `269dc92` to
  [`f32226b`](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/pull/124/commits/f32226b3cc5f443117d6d2411b1f2433c52f33a6)
  (the read-ahead's preallocated buffers), which the port of `0110` carries. The recipe side (`scripts/port.sh`, `scripts/port_test.sh`,
  `scripts/port-patches.sh`, the spill folder checks and ownership in `start.sh` / `stop.sh`, the spill and KV sharding
  section of `docs/configuration.md`) was written
  for this recipe by wojo, after the GLM recipe's spill settings (`SPILL_GIB`, `SPILL_DIR`, the `/spill` mount; Mia's AI Lab and wojo).
- **`zig/patches/0023-server-prepare-memory.patch`** (rank 0's memory when several long prompts are prepared at once,
  `TENSORFOLD_PREPARE_FLOOR_GIB`), a fix to the base engine rather than a part of the port, was authored by **Robert
  Wojciechowski ([wojo](https://github.com/wojo))** for this recipe, in the same commit as the port; it is also his
  [pull request #40](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/40) of this repository.
- The Zig mirror list with bounded retries in `zig/Dockerfile` and the worker checks in the serving image in `scripts/prepare.sh` come
  from wojo's two-Spark deployment of this recipe.
- **Written for this recipe** (Apache-2.0, see [`NOTICE`](NOTICE)): `tools/exact.py`, `scripts/memguard.sh` (the memory watchdog), the memory
  preflight (`MIN_AVAIL_GIB`), `HEAD_ENGRAM_DIR` and `HEAD_NFS_SERVER` / `HEAD_NFS_VOLUME` (rank 0's local Engram folder
  and docker NFS volume), and `tools/bench.py` and `tools/smoke.py`. They use the engine's flags, `/health` and
  environment as TensorFold documents or exposes them.
- `tools/prompt_reuse.py` is taken from the GLM-5.3-Flash recipe (`tools/prompt_reuse.py`, Mia's AI Lab, Apache-2.0), with the
  model name, thinking switch and cached-token lookup changed and `--help` added. `tools/bench.py` and `tools/smoke.py` were
  written for this recipe; their measurements follow that recipe's `tools/needle.py`, `tools/toolcheck.py`,
  `tools/hermes_benchmark.py` (Mia's AI Lab; `hermes_benchmark.py` with Steve Darlow, @kerpopule) and the shared prose
  generator of `tools/client.py`.
- `port_engram_check` in `scripts/port.sh` (with the `start.sh` call, its `port_test.sh` cases and the README note: with the spill tier on, the two
  ranks' Engram folders are compared before anything is stopped, issue #61) was authored by
  **Qingchen Yu ([markyu0401](https://github.com/markyu0401))** in [pull request #64](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/64)
  (commit [`a004d7e`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/64/commits/a004d7e753fbd4a4b1176cc4291abd6806b01151)); carried as sent.
- `stop.sh`'s exit status, the prepared marker (`prepared_state`, `write_prepared_marker` in `scripts/config.sh`, their use in `start.sh` and
  `scripts/prepare.sh`) and the offline tests `scripts/test_scripts.py` were authored by **[SvangenStudios](https://github.com/SvangenStudios)** in
  [pull request #4](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/4) of the 4-Spark recipe (commits
  [`f90b78a`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/commit/f90b78a), [`5a2b988`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/commit/5a2b988), [`5dcfe83`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/commit/5dcfe83) and
  [`adfef6e`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/commit/adfef6e)), adapted here to two ranks; `tools/validate.py` and its tests `tools/test_validate.py` were authored by
  the same contributor in [pull request #5](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/5) of that recipe (commits [`1a75f9e`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/commit/1a75f9e) and
  [`47f831f`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/commit/47f831f)).

## Tools and platform

- [Zig](https://ziglang.org) 0.17.0 (MIT), the compiler of the engine.
- NVIDIA's PyTorch container `nvcr.io/nvidia/pytorch:26.07-py3`, the image's base: its CUDA toolchain, NCCL, cuBLAS,
  libibverbs, PyTorch (which makes the kit's RoPE tables) and the Python and Pillow the engine calls for picture formats
  other than PNG (NVIDIA's container license and the components' own).
- [huggingface_hub](https://github.com/huggingface/huggingface_hub) (Apache-2.0), the `hf` download.

"DeepSeek" belongs to DeepSeek; "DGX Spark" and "GB10" belong to NVIDIA. This recipe is not affiliated with or endorsed
by DeepSeek, NVIDIA, the TensorFold authors or BertholomusAI.
- **`zig/patches/0095-dsv41-recurrent-loop.patch`** (`TF_DS_LOOP`, `TF_DS_LOOP_DIR`, `TF_DS_LOOP_CD_OMEGA`, off by default): the recurrent-depth loop adapter (`R5-A@300` / `R4-B'@200`), `LoopCD-Hidden` spec and LiveCodeBench v6 harness were authored by **Jason Titus** ([jasontitus](https://github.com/jasontitus)) in [jasontitus/dsv41-loop-eval](https://github.com/jasontitus/dsv41-loop-eval); ported into TensorFold's Zig/CUDA engine and calibrated (`omega=0.15`) for EXL3 2.9-bpw at 1M context on 2x DGX Spark by **Mike** ([Mikehutu](https://github.com/Mikehutu)); adapted to the fork's prefill-slice `sliceRun` tree for Tier C.

