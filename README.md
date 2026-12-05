# Looped DeepSeek-V4.1-Flash on 2× DGX Sparks (TensorFold)

Turnkey two-node **NVIDIA DGX Spark** (GB10, 2× 128 GB unified memory, ConnectX-7 RoCE TP=2) serving recipe for **Looped DeepSeek-V4.1-Flash-1017 EXL3 (`2.9-bpw`)** on TensorFold's native Zig/CUDA engine.

> **The pitch:** By adding adaptive recurrent depth (`R5-A@300`, `35.4M` params, `T=2` only inside high-effort `<think>`), EXL3-calibrated `LoopCD` (`ω=0.15`), and fused cuBLAS BF16 Tensor-Core LoRA (`42 → 14` GEMMs/layer) directly into TensorFold's native Zig engine, this recipe **doubles multi-turn agentic accuracy (`26.3% → 52.6%` on `Agentic19`) without sacrificing single-shot coding (`90.6%` / `48/53` on LiveCodeBench v6 @ `64K`, tying `4× H200` full precision)** — breaking a coding-vs-agentic trade-off even full precision had — at **`48–52 tok/s` looped / `87 tok/s` post-`</think>`** (`1.11×` Stock `all33` wall time) with the full **1,048,576-token window** and lossless **DSpark** speculative decoding intact.

---

## Benchmarks: Original Full-Precision vs Stock `2.9-bpw` vs Looped Recipe

Full per-problem tables, bilateral A-B-A latency/TTFT proofs, paired-flip statistics, and raw machine-generated JSON receipts live in **[`docs/recurrent-depth-benchmarks.md`](docs/recurrent-depth-benchmarks.md)** and **[`docs/evidence/`](docs/evidence/)**.

| Model / Recipe & Hardware | Adapter RAM / Rank | LiveCodeBench v6 `all33` (`32K` / `64K`) | LiveCodeBench v6 `lcb53` (`64K`) | `hard45` (`64K`) | `Agentic19` Strict (Public · Tool Validity) | Decode `c1` (`ms/tok`) | Decode `c4` Agg | Prefill (Uncached) |
|---|---|---|---|---|---|---|---|---|
| *Original Full-Precision (`4× H200` / `4× PRO 6000` ref) — Stock `T=1`* | Full FP8/BF16 | — / `93.9%` (`31/33`) | `88.7%` (`47/53`) | `86.7%` (`39/45`) | `15.8%` (`3/19` · `3` · `57.9%`) | — | — | — |
| *Original Full-Precision (`4× H200` / `4× PRO 6000` ref) — `R5-A@300` (`T=2, ω=0`)* | Full FP8/BF16 | — / `81.8%` (`27/33`) | `81.1%` (`43/53`) | `77.8%` (`35/45`) | **`52.6%`** (`10/19` · `11` · `73.5%`) | — | — | — |
| *Original Full-Precision (`4× H200` / `4× PRO 6000` ref) — `v4.1 T=3+LoopCD`* | Full FP8/BF16 | — / `90.9%` (`30/33`) | **`90.6%` (`48/53`)** | **`88.9%` (`40/45`)** | `26.3%` (`5/19` · `5` · `60.5%`) | — | — | — |
| **Stock `2.9-bpw` EXL3 (`2× DGX Spark`, `LOOP_PRESET=stock`, `T=1`)** | `0 MiB` | `78.8%` (`26/33`, `4` caps) / — | — | — | `26.3%` (`5/19` · `6` · `62.5%`) | `63.6 tok/s` (`15.7 ms`) | `118.9 tok/s` | `1,057 tok/s` *(rank-1 USB NVMe; `~2.1–2.3K` on dual internal NVMe)* |
| **`LOOP_PRESET=r5a` (DEFAULT: `2× DGX Spark` `2.9-bpw` + `R5-A@300`, `T=2, ω=0.15, effort_think, 0073` BF16 LoRA)** | **`53.5 MiB`** | **`87.9%` (`29/33`)** / **`93.9%` (`31/33`, `0` caps)** | **`90.6%` (`48/53`, `0` caps)** | **`88.9%` (`40/45`, `0` caps)** | **`52.6%` (`10/19` · `12` · `74.0%`)** | **`47.9–51.8 tok/s` looped** (`19.3–20.9 ms`) · **`68–87 tok/s` fast** (`11.5–14.7 ms`) | **`81.3 tok/s`** (`+18.4%` vs FP32) | **`2,109–2,281 tok/s`** *(dual internal NVMe Engram; `1,002` earlier USB NVMe A-B-A; `1.57s` warm 19K TTFT)* |
| **`LOOP_PRESET=v41_t3` (`2× DGX Spark` `2.9-bpw` + `v41-000060`, `T=3, coda=[36,37]`)** | **`48.7 MiB`** | — | `85.0%` on `hard20` (`17/20`) | — | `26.3%` (`5/19` · `9` · `66.9%`) | **`40.7 tok/s`** (`24.6 ms`; `T=2`: `50.1 tok/s`) | **`67.7 tok/s`** (`T=2`: `78.5`) | `975 tok/s` *(rank-1 USB NVMe)* |

*Measured on our headless 2× DGX Spark pair (`multi-user.target`, dual-rail ConnectX-7 RoCE, `CONTEXT=1048576`, `DRAFTS=1`, `GRAPHS=1`). The earlier bilateral A-B-A speed runs in [`docs/recurrent-depth-benchmarks.md`](docs/recurrent-depth-benchmarks.md) §2.1 were captured while rank 1's Engram tables sat on a local USB4 NVMe enclosure (`293.6 µs/4KiB`, `~975–1,057 tok/s` prefill across all arms); moving rank 1's Engram to internal PCIe NVMe (`76.7 µs/4KiB`) doubled cold prefill **`1,025 → 2,281 tok/s` (`2.22×`)** ([receipt](docs/evidence/prefill_ab_usb_vs_nvme.json)).*

- **Quality recovery (zero regressions):** At the identical `32K` cap on `all33`, `R5-A@300` (`ω=0.15`) lifts Pass@1 **`78.8% → 87.9%` (`+9.1 pts`)** and **`61.5% → 92.3%` (`+30.8 pts`, `0` cap hits)** on the 13 hardest problems (`r13`). At `64K`, `all33` hits **`93.9%` (`31/33`, `5` gained vs `0` lost, `McNemar p=0.0625`)** and `lcb53` hits **`90.6%` (`48/53`, `0` cap hits)**.
- **Agentic doubling:** `Agentic19` doubles **`5/19 → 10/19` (`6` gained vs `1` lost, `0 → 5` clean finishes, `62.5% → 74.0%` tool validity)** on the exact same live server configuration.
- **Latency & throughput:** Patch `0073` cuts LoRA launches **`42 → 14` GEMMs/layer** and adapter RAM **`-41.7%` (`91.7 → 53.5 MiB/rank`)**, boosting looped decode **`+27.0%` `c1` (`37.7 → 47.9 tok/s`)** and **`+18.4%` `c4` (`68.7 → 81.3 tok/s`)** in isolated bilateral A-B-A testing. Under `effort_think`, replies shift mid-flight to **`87.2 tok/s`** right after `</think>`, warm `19.2K`-token prefix cache TTFT drops **`19.49s → 1.57s` (`12.4×`)**, and total `all33` suite wall time is only **`1.11×` stock** (`6.07h` vs `5.48h`) thanks to **`-8.7%` fewer reasoning tokens**.

---

## What This Recipe Adds (`zig/patches/0069..0073` + Automation)

Built on top of TensorFold (`fbbc971`) + upstream 2× Spark patches (`0001..0068`):

1. **`0069-dsv41-recurrent-loop.patch`:** Native CUDA recurrent-depth core (`L24..35` × `T`) + `LoopCD-Hidden` contrast nudge before coda `L36`, isolated per-pass 144-row SWA rings, full 1M context, CUDA graphs (`GRAPHS=1`), and lossless DSpark (`DRAFTS=1`).
2. **`0070-dsv41-adaptive-loop.patch`:** Dual CUDA graphs (`Graphs.Key.mode`) and `TF_DS_LOOP_MODE=effort_think` (loop only during `<think>` on `reasoning_effort: "high" | "xhigh" | "max"`, stock `T=1` speed everywhere else and immediately after `</think>`) + isolated `T=1`/`T=2` prefix caching.
3. **`0071-dsv41-api-hardening.patch`:** Full `/v1/chat/completions` `logprobs` + `top_logprobs` (`0..20`, `0.0` drift vs serial/stream) and deterministic `FLAG_EXACT` `json_object`/`json_schema` enforcement with zero-buffering markdown fence stripping (rebased cleanly with `0065` DSML hold streaming).
4. **`0072-dsv41-dspark-bridge.patch`:** Pre-coda hidden-state bridge hooks + `dr.at` ring-bound fix for lossless DSpark under recurrent depth.
5. **`0073-dsv41-v41-bf16-lora.patch`:** Pre-scaled IEEE-754 RNE BF16 Tensor-Core `cublasGemmEx` (`beta=1.0`, `CUBLAS_COMPUTE_32F`), `cublasGemmStridedBatchedEx` (`wo_a` 4-group fusion), `(wq_a, wkv)` & `(w1, w3)` `A`-matrix fusion (`14` GEMMs/layer), subset `coda=[36,37]` frozen readout, and `TF_DS_LOOP=3` support.
6. **Turnkey presets & adapter staging (`scripts/loop.sh`, `scripts/prepare.sh`):** Automatically downloads `r5a-000300` and `v41-000060` (~140 MB each) from [`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash), exposes them to rank 1 over NFS, defaults to `CONTEXT=1048576` / `MAX_TOKENS=65536` / `LOOP_PRESET=r5a`, and verifies `tf.recipe.loop` across both ranks.

---

## Quick Start

Requirements: **2× NVIDIA DGX Sparks** (128 GB unified RAM each) linked via ConnectX-7 RoCE, key-based SSH from head to worker, Docker + NVIDIA runtime on both, NFS export of `$HF_CACHE` from head to worker, and `~505 GB` free on head / `~310 GB` on worker (see [`docs/requirements.md`](docs/requirements.md)).

```bash
git clone https://github.com/Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks.git
cd Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks
cp scripts/local.sh.example scripts/local.sh   # set WORKER=user@<worker-ip> (and WORKER_ENGRAM_DIR / WORKER_CACHE_DIR if custom)
DRY_RUN=1 ./start.sh                            # inspect both ranks' docker commands without changing anything
./start.sh                                      # builds image, downloads weights + adapters, boots on :8888, runs smoke test
```

OpenAI-compatible endpoint: `http://<head-ip>:8888/v1` · model: `DeepSeek-V4.1-Flash-1017`.

### Switching Loop Presets

```bash
./start.sh restart                        # default: LOOP_PRESET=r5a (T=2, effort_think, omega=0.15, BF16 LoRA)
LOOP_PRESET=v41_t3 ./start.sh restart     # v41-000060 3-pass curriculum adapter (T=3, coda=[36,37], 40.7 tok/s)
LOOP_PRESET=v41_t2 ./start.sh restart     # v41-000060 2-pass mode (T=2, coda=[36,37], 50.1 tok/s)
LOOP_PRESET=stock  ./start.sh restart     # pure stock T=1 base model (zero adapter memory)
./stop.sh                                 # stop both ranks and free GPU memory
```

### Reboot & Crash Persistence (`systemd` User Service)

```bash
mkdir -p ~/.config/systemd/user
sed "s|^WorkingDirectory=.*|WorkingDirectory=$PWD|" systemd/dsv41-tensorfold.service \
  > ~/.config/systemd/user/looped-dsv41-tensorfold.service
systemctl --user daemon-reload
systemctl --user enable --now looped-dsv41-tensorfold.service
sudo loginctl enable-linger "$USER"
```

---

## Key Settings (`scripts/local.sh` or Environment)

| Setting | Default | Purpose |
|---|---|---|
| `WORKER` | *(required)* | SSH target for rank 1 (`user@<cx7-or-lan-ip>`); optional `FABRIC_PEER` for CX7 link IP |
| `LOOP_PRESET` | `r5a` | `r5a` (`T=2`, `R5-A@300`), `v41_t3` (`T=3`, `v41-000060`), `v41_t2` (`T=2`, `v41-000060`), or `stock` (`T=1`) |
| `CONTEXT`, `MAX_TOKENS` | `1048576`, `65536` | Full 1M context window and 64K default reply budget |
| `TF_DS_LOOP_MODE` | `effort_think` | `effort_think` (loop `<think>` on `high`/`xhigh`/`max` only), `always`, `auto`, `effort`, `think` |
| `TF_DS_LOOP_CD_OMEGA` | `0.15` | `LoopCD-Hidden` contrast weight (`0.15` calibrated for EXL3 `2.9-bpw`) |
| `TF_DS_LORA_FP32` | `0` | `0`: fused BF16 Tensor-Core LoRA (default); `1`: legacy FP32 `sgemm` fallback |
| `PARALLEL`, `DRAFTS` | `4`, `1` | Concurrent streams and lossless DSpark speculative decoding |
| `HOST`, `PORT`, `API_KEY` | `0.0.0.0`, `8888`, `0` | Bind address, port, and optional bearer-token enforcement (`API_KEY=1`) |
| `MIN_AVAIL_GIB`, `MEMGUARD_GIB` | `112`, `2.5` | Startup admission check and live OOM-freeze watchdog on both Sparks |
| `SPILL_GIB`, `KV_SHARD`, `POOL` | `0`, `0`, empty | Optional disk spill v2 and KV sharding ([`docs/spill-and-kv-sharding.md`](docs/spill-and-kv-sharding.md)) |

---

## Documentation & Verification

- **[Recurrent-depth benchmarks & raw evidence](docs/recurrent-depth-benchmarks.md)** ([`docs/evidence/`](docs/evidence/)): 3-way tables, bilateral A-B-A speed proofs, per-problem `lcb53` & `Agentic19` receipts
- **[Patch stack (`0001..0073`)](zig/patches/README.md):** Every engine patch, flag, and default
- **Offline self-tests (`192/192` PASS):** `bash scripts/loop_test.sh && bash scripts/port_test.sh && python3 scripts/test_scripts.py`
- **Setup & ops guides:** [`docs/requirements.md`](docs/requirements.md) · [`docs/configuration.md`](docs/configuration.md) · [`docs/memory-and-safety.md`](docs/memory-and-safety.md) · [`docs/systemd.md`](docs/systemd.md)

---

## Credits & License

Recipe scripts, documentation, and patches `0069..0073`: **Apache-2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Model weights and adapters retain their respective licenses.

Built on the work of:
- **[DeepSeek](https://huggingface.co/deepseek-ai)** — DeepSeek-V4.1-Flash-1017, DSpark draft blocks, and Engram tables (MIT).
- **[Jason Titus (@jasontitus / sliderforthewin)](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/)** — `R5-A@300` and `v41-000060` recurrent-depth loop adapters ([`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash)), `LoopCD-Hidden`, and [`dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval).
- **[Mia's AI Lab](https://github.com/MiaAI-Lab)** — `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` quantization and the upstream 2× DGX Spark recipe foundation (`0001..0068`, scripts, docs).
- **[TensorFold](https://github.com/ashhart/TensorFold)** (Ash Hart & contributors) and **[BertholomusAI (@bertholomus)](https://github.com/bertholomus)** — native Zig/CUDA engine, `dsv41` TP=2 family, RDMA ring, and kernel kit (Apache-2.0).
- **[turboderp](https://github.com/turboderp-org/exllamav3)** — ExLlamaV3 quantization format (MIT).

Full upstream contributor and commit credits: [`CREDITS.md`](CREDITS.md).
