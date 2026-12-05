# Recurrent-Depth Benchmarks & Evidence (`Original Full-Precision` vs `2.9-bpw EXL3 Stock` vs `Looped Recipe + Adapter`)

Every metric in this report comes either from our measured JSON/JSONL receipts bundled in [`docs/evidence/`](evidence/) on our **2× NVIDIA DGX Spark** cluster (GB10 `sm_121`, 128 GB unified memory per Spark, dual-rail ConnectX-7 RoCE RDMA, TensorFold native Zig `0001..0073`) or from the explicitly cited full-precision (`4× H200` / `4× RTX PRO 6000`) reference evaluations published by Jason Titus ([blog](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/), [`jasontitus/dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval)).

Protocol differences (such as `max_tokens=32768` vs `65536`, hardware class, and isolated vs shared benchmark runs) are stated explicitly on every table.

---

## 1. Three-Way Headline Comparison (Hardware, Quality & Latency)

| Dimension | **Original Model (Full-Precision)**<br>*`4× H200` / `4× RTX PRO 6000`* *(published ref)* | **Stock `2.9-bpw` EXL3 (`T=1`)**<br>*`2× DGX Spark` (`LOOP_PRESET=stock`)* | **Our Looped Recipe + `R5-A@300` (`T=2`)**<br>*`2× DGX Spark` (`LOOP_PRESET=r5a`, default)* | **Our Looped Recipe + `v41-000060` (`T=3`)**<br>*`2× DGX Spark` (`LOOP_PRESET=v41_t3`)* |
|---|---|---|---|---|
| **Hardware / Memory** | 4× datacenter GPUs (`384–564 GB` VRAM) | **2× desktop DGX Sparks** (`256 GB` unified) | **2× desktop DGX Sparks** (`256 GB` unified) | **2× desktop DGX Sparks** (`256 GB` unified) |
| **Base Checkpoint + Adapter** | Full FP8/BF16 (~`552B` MoE) | `196 GiB` EXL3 `2.9-bpw` (`0 MiB` adapter) | `196 GiB` EXL3 + **`53.5 MiB/rank`** BF16 LoRA | `196 GiB` EXL3 + **`48.7 MiB/rank`** BF16 LoRA |
| **Live Context / Default Output** | `64K` eval cap | `1,048,576` ctx / `32K`–`64K` | **`1,048,576` ctx / `65,536` default** | `1,048,576` ctx / `65,536` default |
| **Steady Free RAM (Head / Worker)** | — | `~6.7 / 8.4 GiB` | **`6.14–6.30 / 7.76–7.83 GiB`** (`0` memguard kills) | `~6.2 / 7.8 GiB` (`0` memguard kills) |
| **LiveCodeBench v6 `all33` (`32K` apples-to-apples)** | — | `78.8%` (`26/33`, `4` cap hits) | **`87.9%`** (`29/33` strict / `90.9%` lenient, `+9.1 pts`) | — |
| **LiveCodeBench v6 `r13` hardest (`32K`)** | — | `61.5%` (`8/13`, `3` cap hits) | **`92.3%`** (`12/13`, **`+30.8 pts`**, `0` cap hits) | — |
| **LiveCodeBench v6 `all33` (`64K`)** | `93.9%` (`31/33` Stock) · `90.9%` (`v4.1 T=3+CD`) | *see `32K` row above* | **`93.9%` (`31/33`, `0` cap hits)** | — |
| **LiveCodeBench v6 `hard20_disjoint` (`64K`)** | `80.0%` (`16/20` Stock) · `90.0%` (`v4.1 T=3+CD`) | — | **`85.0%` (`17/20`, `0` cap hits)** | **`85.0%` (`17/20`, `0` cap hits)** |
| **LiveCodeBench v6 `lcb53` (`64K`, n=53)** | `88.7%` (`47/53` Stock) · `81.1%` (`R5-A`) · **`90.6%` (`48/53` `v4.1 T=3+CD`)** | — | **`90.6%` (`48/53`, `0` cap hits)** *(ties #1 `4× H200`!)* | — |
| **LiveCodeBench v6 `hard45` (`64K`, n=45)** | `86.7%` (`39/45` Stock) · `77.8%` (`R5-A`) · **`88.9%` (`40/45` `v4.1 T=3+CD`)** | — | **`88.9%` (`40/45`, `0` cap hits)** *(ties #1 `4× H200`!)* | — |
| **`Agentic19` Strict (Public Tests)** | `15.8%` (`3/19`) Stock · **`52.6%` (`10/19` / `11`) `R5-A`** · `26.3%` (`5/19`) `v4.1` | `26.3%` (`5/19` / `6`, `0` clean finishes) | **`52.6%` (`10/19` / `12`, `5` clean finishes)** | `26.3%` (`5/19` / `9`, `2` clean finishes) |
| **`Agentic19` Tool-Call Validity** | `57.9%` Stock · `73.5%` `R5-A` · `60.5%` `v4.1` | `62.5%` | **`74.0%`** | `66.9%` |
| **Decode `c1` Fast / Post-`</think>`** | — | `63.6 tok/s` (`15.7 ms/tok`, `think`) · `80.7` prose | **`68.1–70.8 tok/s`** (`14.1–14.7 ms/tok`) · **`87.2 tok/s`** post-`</think>` | `~68–71 tok/s` (`effort_think` fast path) |
| **Decode `c1` Looped (`effort=high` `<think>`)** | — | `63.6 tok/s` (`15.7 ms/tok`, `T=1`) | **`47.91 tok/s`** isolated A-B-A (`+27.0%` vs FP32) · **`51.8 tok/s`** post-NVMe live check | **`40.73 tok/s`** (`24.6 ms/tok`; `T=2`: `50.06 tok/s`) |
| **Decode `c4` Aggregate Throughput** | — | `118.85 tok/s` (`29.7`/stream) | **`81.33 tok/s`** (`20.3`/stream, `+18.4%` vs FP32) | **`67.68 tok/s`** (`16.9`/stream; `T=2`: `78.49 tok/s`) |
| **Prefill Throughput (Uncached)** | — | `1,056.8 tok/s` *(3.5K, rank-1 USB NVMe; `~2.1–2.3K` on dual internal NVMe)* | **`2,109–2,281 tok/s`** *(7.7K–30.7K, dual internal PCIe NVMe, §2.3; earlier USB-NVMe A-B-A: `1,002.2 tok/s`, `0%` vs FP32)* | `975.0 tok/s` *(rank-1 USB NVMe; `T=2`: `1,005.6 tok/s`)* |
| **Warm Prefix Cache TTFT (`19,239` tok)** | — | `1.309s` (`18,432` cached = `95.8%`) | **`1.566s`** (`18,432` cached = `95.8%`, **`12.4×`** vs `19.49s` cold) | Same `0070` cache path |
| **End-to-End `all33` Wall Time (`c=4`)** | — | `5.48h` (`19,734s` sum, `586s` med/prob) | **`6.07h`** (`21,837s` sum, **`1.11×` Stock**, `-8.7%` fewer tokens) | — |

**Key takeaway:** On `2× DGX Sparks` at `2.9-bpw`, stock `T=1` (evaluated at `32K`) scored `78.8%` (`26/33`, `4` cap hits) on `all33` and `26.3%` (`5/19`, `0` clean finishes) on `Agentic19`. Adding our recurrent-depth stack (`R5-A@300` + `LoopCD ω=0.15` + `effort_think` + `0073` fused BF16 Tensor-Core LoRA) lifted apples-to-apples `32K` `all33` to **`87.9%` (`29/33`, `+9.1 pts`)** and hardest `r13` to **`92.3%` (`12/13`, `+30.8 pts`, `0` cap hits)**. Uncapped at `64K`, it hits **`93.9%` (`31/33`) on `all33`**, **`90.6%` (`48/53`) on `lcb53`** (tying #1 `4× H200` FP `v4.1 T=3+LoopCD`), **and** **`52.6%` (`10/19`) on `Agentic19` simultaneously on one config** — breaking the coding-vs-agentic trade-off seen even on full precision — at only **`1.11×` Stock `all33` wall time**, while keeping `68–87 tok/s` on fast / post-`</think>` output.

---

## 2. Latency, TTFT & Throughput Proof (Bilateral A-B-A + Adaptive Shift)

### 2.1 Bilateral A-B-A Speed Proof for `0073` Fused BF16 Tensor-Core LoRA (`CONTEXT=1048576`)

All five arms below were measured on an isolated, firewalled port (`:8889` over SSH tunnel, zero background LAN clients) using identical prompt sets (`n=6` uncached `c1` prompts × `256` tokens, `n=4` concurrent `c4` batches × `1,024` tokens, `n=3` uncached prefill prompts, `DRAFTS=1`, `GRAPHS=1`). *Note: these A-B-A runs were captured while rank 1's Engram tables lived on a local USB4 NVMe enclosure (`~975–1,057 tok/s` prefill across all arms), prior to migrating rank 1's Engram to internal PCIe NVMe in §2.3 (`2,109–2,281 tok/s` cold prefill, `2.00×–2.22×`).*

| Arm (Receipt) | LoRA Compute & Adapter RAM | `c1` Median (`tok/s`) | `c1` Inter-Token Latency (`ms/tok`) | `c1` DSpark Accept | `c4` Aggregate (`tok/s`) | `c4` Per-Stream (`tok/s`) | Prefill (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Stock `2.9-bpw` `T=1`** ([receipt](evidence/speed_stock_2.9bpw_T1.json)) | None (`0 MiB`) | `63.59` *(IQR `8.66`)* | **`15.7 ms`** | `62.92%` | `118.85` *(IQR `8.16`)* | `29.71` | `1,056.8` *(3.5K)* |
| **Control 1: `R5-A@300` FP32 `sgemm`** ([receipt](evidence/speed_aba_r5a_fp32_c1.json)) | `42` GEMMs/L, `91.7 MiB/rank` | `37.73` *(IQR `12.20`)* | `26.5 ms` | `59.06%` | `68.67` *(IQR `5.60`)* | `17.17` | `1,005.2` |
| **Candidate: `R5-A@300` BF16 TC (`LOOP_PRESET=r5a`)** ([receipt](evidence/speed_aba_r5a_bf16_cand.json)) | **`14` GEMMs/L, `53.5 MiB/rank` (`-41.7%`)** | **`47.91` (`+27.0%` vs C1)** | **`20.9 ms`** | **`61.18%`** | **`81.33` (`+18.4%` vs C1)** | **`20.33`** | **`1,002.2`** |
| **Control 2: `R5-A@300` FP32 `sgemm`** ([receipt](evidence/speed_aba_r5a_fp32_c2.json)) | `42` GEMMs/L, `91.7 MiB/rank` | `40.11` *(IQR `15.04`)* | `24.9 ms` | `62.41%` | `68.55` *(IQR `3.33`)* | `17.14` | `1,003.2` |
| **`v41-000060` `T=2` BF16 TC (`LOOP_PRESET=v41_t2`)** ([receipt](evidence/speed_v41_T2_bf16.json)) | `14` GEMMs/L, `48.7 MiB/rank` (`coda=2`) | **`50.06` (`+32.7%` vs C1)** | **`20.0 ms`** | **`63.90%`** | **`78.49`** *(max `83.40`)* | `19.62` | **`1,005.6`** |
| **`v41-000060` `T=3` BF16 TC (`LOOP_PRESET=v41_t3`)** ([receipt](evidence/speed_v41_T3_bf16.json)) | `14` GEMMs/L, `48.7 MiB/rank` (3-pass) | **`40.73`** *(faster than FP32 `T=2`!)* | **`24.6 ms`** | `61.07%` | **`67.68`** *(max `70.96`)* | `16.92` | `975.0` |

- **Bilateral bracket verification:** BF16 Tensor-Core LoRA outperformed both flanking FP32 controls (`C1` and `C2`) on every batch regime (`c1`: `+27.0%` vs C1 / `+19.4%` vs C2; `c4`: `+18.4%` vs C1 / `+18.6%` vs C2), while matching **5/8 `256`-token greedy prompts bit-for-bit by SHA-256** (`256`-token median matching prefix).
- **Live post-deploy smoke on `tensorfold-dsv41:exl3-tp2-loop-12324535b1cd`:** Cold weight load completed in **`80s`** (with `0066-load-prefetch.patch`); live `effort=high` decode measured **`49.7 tok/s`** (`rloop=think`).

### 2.2 Adaptive `effort_think` & Prefix-Cache Latency Profile (`1M` Context)

From [`docs/evidence/gates_adaptive_and_api.json`](evidence/gates_adaptive_and_api.json):

| Workload / Gate | Measured Speed / Latency | Details |
|---|---|---|
| **Fast Path (`enable_thinking: false`, `T=1`)** (`Gate A1`) | **`70.81 tok/s`** (`14.1 ms/tok`, peak `94.04 tok/s`) | `greedy_exact: true`, zero adapter overhead |
| **Standard Thinking (`reasoning_effort: "medium"`, `T=1`)** (`Gate A1`) | **`68.13 tok/s`** (`14.7 ms/tok`) | Fast `T=1` path on default/medium turns |
| **Mid-Flight `</think>` Speed Shift** (`Gate A2`, `n=3` SSE streams) | **`36.71 → 87.23 tok/s`** (`27.2 → 11.5 ms/tok`, peak `99.53 tok/s`, **`2.38×`**) | Inside `<think>` (`257` tok) runs looped; immediately drops to `T=1` after `</think>` (`1,279` tok); TTFT **`398–483 ms`** |
| **Mixed Concurrent Batch (`c4`: 2 fast `T=1` + 2 deep `T=2`)** (`Gate A1`) | **`15.334s`** total (`4/4` non-empty, `pair_failed: 0`) | Dual CUDA graphs (`Graphs.Key.mode` bit 7) + batch segregation |
| **Long-Prompt Prefix Cache (`19,239` prompt tokens)** (`Gate-Cache`) | Cold `effort=high`: **`19.492s`** → Warm `effort=high`: **`1.566s`** (**`12.4×`**) | `18,432` tokens cached (`95.8%`); warm `medium`: **`1.309s`**; strict `T=1`/`T=2` snapshot isolation (`t1_t2_isolated: true`) |
| **Long-Context Needle Retrieval (`L2`, `DRAFTS=1`)** (`Gate Needle`) | **`65,310` tok:** PASS (`89.42s`) · **`126,206` tok:** PASS (`184.26s`) | Exact passkey match at `96.3%` of test window; `0` memguard kills |

### 2.3 Engram Storage Prefill A/B: USB4 NVMe Enclosure vs Dual Internal PCIe NVMe

Every prefill chunk performs random `4 KiB` AIO reads from the `190 GiB` Engram tables on both ranks, so the slower storage device gates both Sparks. Moving rank 1's Engram tables from a local USB-attached NVMe enclosure (`293.6 µs/4KiB`, `3,406 IOPS`) to internal PCIe NVMe (`76.7 µs/4KiB`, `13,039 IOPS` — `3.83×` lower latency) **more than doubled cold prefill** ([receipt](evidence/prefill_ab_usb_vs_nvme.json)):

| Uncached Prompt Length | BEFORE (Rank 1 Engram on USB NVMe) | AFTER (Dual Internal PCIe NVMe) | Speedup |
|---|---:|---:|---:|
| **`7,693` tokens** (`enable_thinking=false`) | `1,057.1 tok/s` (`7.28s` TTFT) | **`2,116.1 tok/s`** (`3.53–3.77s` TTFT) | **`2.00×`** |
| **`15,373` tokens** (`enable_thinking=false`) | `1,043.9 tok/s` (`14.76s` TTFT) | **`2,249.3 tok/s`** (`6.85–6.87s` TTFT) | **`2.15×`** |
| **`30,733` tokens** (`enable_thinking=false`) | `1,025.4 tok/s` (`30.02s` TTFT) | **`2,280.8 tok/s`** (`13.52s` TTFT) | **`2.22×`** |
| **`11,309` tokens** (`effort=high`, `T=2` looped) | `~1,002 tok/s` | **`2,108.7 tok/s`** (`5.36s` prefill, **`51.8 tok/s`** looped decode) | **`~2.10×`** |

---

## 3. Coding Quality Proof — LiveCodeBench v6 (`all33`, `r13`, `hard20_disjoint`, `lcb53`)

Protocol for all local runs: `reasoning_effort="high"`, `temperature=1.0`, `top_p=1.0`, `seed=42`, `concurrency=4`, `DRAFTS=1`, `GRAPHS=1`. Full per-problem receipt: [`docs/evidence/lcb53_per_problem.json`](evidence/lcb53_per_problem.json).

### 3.1 Suite-Level Results (Apples-to-Apples `32K` + Uncapped `64K` vs Full-Precision Reference)

| Suite | Arm / Config | Pass@1 (Strict) | Hard Subset | Medium Subset | Cap Hits | Mean Tok | Median Tok | Sum Wall (`c=4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`all33` (`32K`)** | Stock `2.9-bpw` `T=1` (`B0`) | `78.8%` (`26/33`) | `72.0%` (`18/25`) | `100.0%` (`8/8`) | `4` | `15,264` | `18,570` | `19,734s` (`5.48h`) |
| **`all33` (`32K`)** | `R5-A@300` (`T=2, ω=0.15`, 1M, FP32) | **`87.9%` (`29/33`)** *(lenient `90.9%`)* | **`88.0%` (`22/25`, `+16.0 pts`)** | `87.5%` (`7/8`) | `3` | `14,212` (`-6.9%`) | `15,936` | `24,136s` (`6.70h`) |
| **`all33` (`64K`)** | **`LOOP_PRESET=r5a` (`0073` BF16 LoRA)** | **`93.9%` (`31/33`, `+15.1 pts`)** | **`92.0%` (`23/25`, `+20.0 pts`)** | **`100.0%` (`8/8`)** | **`0`** | **`13,940` (`-8.7%`)** | **`15,002`** | **`21,837s` (`6.07h`, `1.11×`)** |
| **`r13` (`32K`)** | Stock `2.9-bpw` `T=1` (`B0`) | `61.5%` (`8/13`) | `61.5%` (`8/13`) | — | `3` | `23,027` | `20,503` | `11,143s` |
| **`r13` (`32K`)** | `R4-B'@200` (`T=2, ω=0.3`) | `69.2%` (`9/13`) | `69.2%` (`9/13`) | — | `2` | `22,145` (`-3.8%`) | `21,393` | `16,875s` |
| **`r13` (`32K`)** | **`R5-A@300` (`T=2, ω=0.15`, 1M)** | **`92.3%` (`12/13`, `+30.8 pts`)** | **`92.3%` (`12/13`)** | — | **`0`** | **`19,429` (`-15.6%`)** | **`17,376`** | **`12,894s` (`1.16×`)** |
| **`hard20_disjoint` (`64K`)** | **`LOOP_PRESET=r5a` (`0073` BF16 LoRA)** | **`85.0%` (`17/20`)** | **`85.0%` (`17/20`)** | — | **`0`** | `14,741` | **`8,587`** | `14,016s` (`3.89h`) |
| **`hard20_disjoint` (`64K`)** | **`LOOP_PRESET=v41_t3` (`T=3, 0073`)** | **`85.0%` (`17/20`)** | **`85.0%` (`17/20`)** | — | **`0`** | **`13,305`** | `9,571` | `14,179s` (`3.94h`) |
| **`lcb53` (`64K`, n=53)** | **`LOOP_PRESET=r5a` (`2× Spark` EXL3)** | **`90.6%` (`48/53`)** | **`88.9%` (`40/45`)** | **`100.0%` (`8/8`)** | **`0`** | `14,242` | `10,432` | `35,853s` (`9.96h`) |
| **`lcb53` (`64K`, ref)** | *Original FP (`4× H200`) — Stock `T=1`* | `88.7%` (`47/53`) | `86.7%` (`39/45`) | `100.0%` (`8/8`) | — | — | — | *Cloud FP* |
| **`lcb53` (`64K`, ref)** | *Original FP (`4× H200`) — `R5-A@300` (`ω=0`)* | `81.1%` (`43/53`) | `77.8%` (`35/45`) | `100.0%` (`8/8`) | — | — | — | *Cloud FP* |
| **`lcb53` (`64K`, ref)** | *Original FP (`4× H200`) — `v4.1 T=3+LoopCD`* | **`90.6%` (`48/53`)** | **`88.9%` (`40/45`)** | `100.0%` (`8/8`) | — | — | — | *Cloud FP* |

### 3.2 Every Paired Flip on `all33` (`Stock 2.9-bpw 32K` vs `LOOP_PRESET=r5a 64K`)

**5 gained vs 0 lost** (`McNemar exact two-sided p = 0.0625`, **zero regressions**):

| Problem ID | Difficulty | Stock `2.9-bpw` `T=1` (`32K`) | `LOOP_PRESET=r5a` (`64K`, `0073` BF16 LoRA) | Token & Wall-Time Delta |
|---|---|---|---|---|
| **`abc389_g`** | Hard | FAIL (`32,768` tok cap, `1,073.5s`) | **PASS** (`17,276` tok, `959.4s`) | **`-47.3%` tokens, `-114.1s` faster** |
| **`abc390_g`** | Hard | FAIL (`14,969` tok, `959.8s`) | **PASS** (`9,836` tok, `469.7s`) | **`-34.3%` tokens, `2.04×` faster** |
| **`arc193_a`** | Hard | FAIL (`32,768` tok cap, `1,107.5s`) | **PASS** (`24,335` tok, `1,375.6s`) | **`-25.7%` tokens** |
| **`arc194_e`** | Hard | FAIL (`32,768` tok cap, `1,148.4s`) | **PASS** (`20,094` tok, `1,152.7s`) | **`-38.7%` tokens, equal wall time** |
| **`arc196_c`** | Hard | FAIL (`32,768` tok cap, `1,656.3s`) | **PASS** (`42,656` tok, `1,352.6s`) | **Rescued above 32K & `-303.7s` faster** |

### 3.3 Full Disclosure: The Only 5 Failures Out of 53 `lcb53` Problems (`48/53`)

| Problem ID | Slice | Difficulty | Tokens | Finish Reason | Wall (s) | Note |
|---|---|---|---:|---|---:|---|
| `3762` | `hard20_disjoint` | Hard | `40,321` | `stop` | `1,870.3` | Passed under `LOOP_PRESET=v41_t3` |
| `abc392_f` | `all33` | Hard | `1,377` | `stop` | `58.6` | Wrong answer (also failed Stock `T=1`) |
| `abc392_g` | `all33` | Hard | `24,287` | `stop` | `999.9` | Wrong answer (also failed Stock `T=1`) |
| `arc190_a` | `hard20_disjoint` | Hard | `65,257` | `stop` | `3,094.7` | Wrong answer (also failed `v41_t3`) |
| `arc195_c` | `hard20_disjoint` | Hard | `42,308` | `stop` | `1,317.4` | Wrong answer (also failed `v41_t3`) |

*(On `hard20_disjoint`, `r5a` and `v41_t3` both scored `17/20` with exactly 2 complementary flips: `v41_t3` solved `3762`, while `r5a` solved `abc399_e`.)*

### 3.4 Why `LoopCD` Weight `ω=0.15` Matters on EXL3 `2.9-bpw`

On full precision, Jason Titus uses `ω=0.30`. On quantized `2.9-bpw` EXL3, calibrating `ω` was decisive:
- **`ω=0.0` (no LoopCD):** `5/8 (62.5%)` on `fast4+smoke4` pilot with `2` cap hits (drift on quantized hidden states).
- **`ω=0.30`:** Lifted `r13` to `11/13 (84.6%)`, but over-steered medium problems (`all33` `26/33` strict, `5` cap hits including `arc196_b` & `abc389_f`).
- **`ω=0.15` (recipe default):** Eliminated over-steering while preserving drift correction — `r13` **`12/13 (92.3%, 0 cap hits)`**, `all33` **`29/33` @ `32K` / `31/33 (93.9%)` @ `64K`**, `lcb53` **`48/53 (90.6%, 0 cap hits)`**.

---

## 4. Multi-Turn Agentic Quality Proof — `Agentic19` (All 19 Tasks)

19 multi-turn repository bug-fix tasks with live tool calls, public unit tests, and hidden verification tests (`max_turns=8`). Full receipt: [`docs/evidence/agentic19_per_task.json`](evidence/agentic19_per_task.json).

### 4.1 Summary Across Original Full-Precision, Stock `2.9-bpw`, and Looped Presets

| Arm / Hardware | Strict Pass (Hidden+Public) | Public Pass | Clean Finishes | Tool-Call Validity | Total Tokens | Batch Wall |
|---|---:|---:|---:|---:|---:|---:|
| *Original FP (`4× PRO 6000` ref) — Stock `T=1`* | `15.8%` (`3/19`) | `3/19` | — | `57.9%` | — | — |
| *Original FP (`4× PRO 6000` ref) — `R5-A@300`* | **`52.6%` (`10/19`)** | `11/19` | — | `73.5%` | — | — |
| *Original FP (`4× PRO 6000` ref) — `v4.1 T=3`* | `26.3%` (`5/19`) | `5/19` | — | `60.5%` | — | — |
| **Stock `2.9-bpw` `T=1` (`2× Spark`)** | `26.3%` (`5/19`) | `6/19` | `0` | `62.5%` | `114,198` | `1,134.2s` |
| **`LOOP_PRESET=v41_t3` (`2× Spark`)** | `26.3%` (`5/19`) | `9/19` | `2` | `66.9%` | `96,509` | `1,377.7s` |
| **`LOOP_PRESET=r5a` (`2× Spark`, DEFAULT)** | **`52.6%` (`10/19`)** | **`12/19`** | **`5`** | **`74.0%`** | `136,225` | `2,114.9s` |

### 4.2 Per-Task `Agentic19` Breakdown (`6` Gained vs `1` Lost, McNemar `p = 0.125`)

| Task ID | Stock `2.9-bpw` `T=1` | **`LOOP_PRESET=r5a` (Default)** | `LOOP_PRESET=v41_t3` | Outcome vs Stock |
|---|---|---|---|---|
| `circuit_breaker_half_open` | FAIL (`8t`, `8,479` tok) | FAIL (`8t`, `12,001` tok) | FAIL (`8t`, `9,876` tok) | — |
| `consistent_hash_ring` | FAIL (`8t`, `388` tok) | FAIL (`8t`, `1,574` tok) | FAIL (`8t`, `1,022` tok) | — |
| `cron_field_next_tick` | FAIL (`8t`, `379` tok) | FAIL (`8t`, `10,636` tok) | FAIL (`8t`, `5,757` tok) | — |
| **`csv_rfc4180_streaming`** | FAIL (`8t`, `421` tok) | **PASS** (`8t`, `6,028` tok) | FAIL (`8t`, `414` tok) | **+GAINED** |
| `dag_topo_lex_cycle` | FAIL (`8t`, `397` tok) | FAIL (`8t`, `13,505` tok) | FAIL (`8t`, `401` tok) | — |
| `diff_myers_hunk_applier` | PASS (`8t`, `7,441` tok) | **PASS** (`8t`, `11,808` tok) | PASS (`8t`, `5,721` tok) | Held |
| `expr_calc_unary_pow` | FAIL (`8t`, `11,528` tok) | FAIL (`8t`, `4,336` tok) | FAIL (`8t`, `2,282` tok) | — |
| **`fenwick_range_add_sum`** | FAIL (`8t`, `6,981` tok) | **PASS** (`8t`, `3,317` tok) | FAIL (`8t`, `6,236` tok) | **+GAINED (`-52%` tok)** |
| **`interval_coalesce_weighted`** | FAIL (`8t`, `347` tok) | **PASS** (`8t`, `8,538` tok) | FAIL (`8t`, `356` tok) | **+GAINED** |
| `json_pointer_patch_rfc6902` | **PASS** (`8t`, `12,561` tok) | FAIL (`8t`, `5,998` tok) | FAIL (`8t`, `6,777` tok) | -Lost |
| `lru_ttl_stale_evict` | FAIL (`8t`, `438` tok) | FAIL (`8t`, `1,000` tok) | FAIL (`8t`, `434` tok) | — |
| `merkle_inclusion_proof` | FAIL (`8t`, `30,094` tok) | FAIL (`8t`, `15,888` tok) | **PASS** (`8t`, `18,647` tok) | `v41_t3` only |
| `mvcc_snapshot_kv` | FAIL (`8t`, `8,526` tok) | FAIL (`8t`, `1,796` tok) | FAIL (`8t`, `16,787` tok) | — |
| **`semver_constraint_matcher`** | FAIL (`8t`, `514` tok) | **PASS** (`8t`, `14,052` tok) | FAIL (`8t`, `9,338` tok) | **+GAINED** |
| **`sql_named_params_lexer`** | FAIL (`8t`, `383` tok) | **PASS** (`8t`, `12,753` tok) | FAIL (`8t`, `395` tok) | **+GAINED** |
| `streaming_quantile_reservoir` | PASS (`8t`, `7,083` tok) | **PASS** (`7t`, `5,296` tok) | PASS (`8t`, `4,623` tok) | Held (`-25%` tok, `7t`) |
| `tarjan_scc_condensation` | PASS (`8t`, `2,529` tok) | **PASS** (`8t`, `1,640` tok) | PASS (`8t`, `1,734` tok) | Held (`-35%` tok) |
| **`token_bucket_rate_limiter`** | FAIL (`8t`, `10,759` tok) | **PASS** (`8t`, `3,705` tok) | FAIL (`8t`, `2,744` tok) | **+GAINED (`-66%` tok)** |
| `url_trie_router_precedence` | PASS (`8t`, `4,950` tok) | **PASS** (`7t`, `2,354` tok) | PASS (`8t`, `2,965` tok) | Held (`-52%` tok, `7t`) |

---

## 5. Kernel Parity, API Conformance & Recipe Self-Test Gates

| Verification Gate | Result | Evidence |
|---|---|---|
| **CUDA vs PyTorch Kernel Parity (`Gate 0C`, GB10 `sm_121`)** | **5/5 PASS** | `WorkspaceEntry <=1 ULP`, `LoopCD ω=0.15/0.30` `99.997%+ <=1 ULP`, `wo_a 0 ULP`, `SwiGLU 0 ULP` |
| **OpenAI `logprobs` + `top_logprobs` (`0..20`)** (`Gate B2`) | **PASS** | `max_diff_draft_vs_serial = 0.0`, `max_diff_stream_vs_sync = 0.0`, `400` validation PASS, `0%` overhead when off (`84.17 tok/s`) ([receipt](evidence/gates_adaptive_and_api.json)) |
| **Structured JSON (`json_object` / `json_schema` + `JsonFenceFilter`)** (`Gate B2`) | **12/12 PASS** | `0` markdown fence leaks across sync + arbitrary SSE chunk splits; `FLAG_EXACT` greedy forced ([receipt](evidence/gates_adaptive_and_api.json)) |
| **Tool-Call Streaming & Conformance (`0065` + `0071`)** (`Gate B2`) | **8/8 PASS** | `0` DSML leaks across `auto`, `required`, named function, sync + SSE, thinking ON/OFF |
| **Zig Host Unit Tests (`0001..0073` rebased on `fbbc971`)** | **184/184 PASS** | `180/180` server unit tests (`dsml_hold`, `dsml_stream`, `p30_api`, `compact`, `decisions`) + `4/4` `loop.zig` tests |
| **Offline Recipe Script Tests** | **192/192 PASS** | `11/11` `scripts/loop_test.sh` + `149/149` `scripts/port_test.sh` + `32/32` `scripts/test_scripts.py` |

---

## 6. Raw Evidence Index

All sanitized machine-generated JSON receipts committed directly in this repository:

- [`docs/evidence/speed_stock_2.9bpw_T1.json`](evidence/speed_stock_2.9bpw_T1.json) — Stock `2.9-bpw` EXL3 (`T=1`) `c1`, `c4`, and multi-length prefill speed + DSpark counters
- [`docs/evidence/speed_aba_r5a_fp32_c1.json`](evidence/speed_aba_r5a_fp32_c1.json) — Isolated A-B-A Control 1 (`R5-A@300`, FP32 `sgemm` LoRA)
- [`docs/evidence/speed_aba_r5a_bf16_cand.json`](evidence/speed_aba_r5a_bf16_cand.json) — Isolated A-B-A Candidate (`R5-A@300`, `0073` BF16 Tensor-Core LoRA + `8×256` greedy SHA hashes)
- [`docs/evidence/speed_aba_r5a_fp32_c2.json`](evidence/speed_aba_r5a_fp32_c2.json) — Isolated A-B-A Control 2 (`R5-A@300`, FP32 `sgemm` LoRA bracket)
- [`docs/evidence/speed_v41_T2_bf16.json`](evidence/speed_v41_T2_bf16.json) — Isolated `v41-000060` (`T=2`, subset `coda=[36,37]`, BF16 LoRA)
- [`docs/evidence/speed_v41_T3_bf16.json`](evidence/speed_v41_T3_bf16.json) — Isolated `v41-000060` (`T=3`, 3-pass, subset `coda=[36,37]`, BF16 LoRA)
- [`docs/evidence/gates_adaptive_and_api.json`](evidence/gates_adaptive_and_api.json) — `Gate A1` (adaptive fast/deep + mixed `c4`), `Gate A2` (`</think>` `2.38×` shift), `Gate-Cache` (`19.2K` `12.4×` warm TTFT), `65K`/`126K` needle, and `Gate B2` (`logprobs`/`json_schema`/tools)
- [`docs/evidence/lcb53_per_problem.json`](evidence/lcb53_per_problem.json) — Every single problem (`53/53`) of LiveCodeBench v6 (`all33` + `hard20_disjoint`) with pass/fail, tokens, wall time, and finish reason
- [`docs/evidence/prefill_ab_usb_vs_nvme.json`](evidence/prefill_ab_usb_vs_nvme.json) — Controlled BEFORE/AFTER cold prefill A/B (`7.7K`/`15.4K`/`30.7K` + `11.3K` `T=2` looped) moving rank 1 Engram from USB NVMe (`293.6 µs/4KiB`) to internal PCIe NVMe (`76.7 µs/4KiB`) → **`2.00×–2.22×`** prefill speedup (`2,281 tok/s`)
- [`docs/evidence/agentic19_per_task.json`](evidence/agentic19_per_task.json) — Every single task (`19/19`) of `Agentic19` across Stock `2.9-bpw`, `LOOP_PRESET=r5a`, and `LOOP_PRESET=v41_t3`
