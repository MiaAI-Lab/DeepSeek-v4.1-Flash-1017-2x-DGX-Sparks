# Spark1 / Spark2 Upgrade & Rollback Runbook (`feat/dsv41-1017-looped`)

This guide upgrades your 2× DGX Spark cluster from MiaAI-Lab `c7f2b85` (`~/dsv41-1017-candidate-31457d0`) to **Looped DeepSeek-V4.1-Flash-1017** (Mikehutu `0069..0073`, adaptive `R5-A@300` BF16 Tensor-Core LoRA) while keeping the original deployment intact for 30-second rollback.

## What Stays Untouched (Zero Re-Download)
- Existing weights on both Sparks: `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` (~196 GiB)
- Existing local NVMe Engram tables on both Sparks: `/home/wujiang/models/dsv41-1017-engram-src` (190 GB)
- Existing Mia repo (`~/dsv41-1017-candidate-31457d0`) & Docker image (`tensorfold-dsv41:exl3-tp2-8a98ae503d85`)
- Existing `glm-tf-proxy` (`nginx:alpine`, `127.0.0.1:8888 -> 127.0.0.1:8810`) and its `keys.conf`

## New Assets Downloaded (~280 MB total)
- `sliderforthewin/Looped-DeepSeek-V4.1-Flash` (`r5a-000300` and `v41-000060`, ~140 MB each), staged into `~/.cache/huggingface/dsv41-loop-adapters` on `spark1` and auto-synced to `spark2` over SSH by `scripts/prepare.sh`.
- New Docker image tag: `tensorfold-dsv41:exl3-tp2-loop-<hash>` (does NOT overwrite `exl3-tp2-8a98ae503d85`).

## Step 1: On-Host Pre-Upgrade Backup (Optional extra safety on `spark1`)
Your exact pre-upgrade Mia `c7f2b85` config is already saved in git branch `backup/spark1-mia-1017-20261206` (tag `backup-spark1-mia-1017-20261206`). You can also snapshot config metadata on `spark1`:

```bash
mkdir -p ~/backups/dsv41-mia-c7f2b85-20261206
cp -a ~/dsv41-1017-candidate-31457d0/scripts/local.sh ~/backups/dsv41-mia-c7f2b85-20261206/
git -C ~/dsv41-1017-candidate-31457d0 diff > ~/backups/dsv41-mia-c7f2b85-20261206/local.diff
```

## Step 2: Deploy into a Parallel Directory on `spark1`
**CRITICAL:** Because `spark1` only has ~5.5 GiB free while serving (and building Zig while the model is loaded triggered memguard OOM on 2026-11-07), **always stop the running Mia containers BEFORE building the new image**.

```bash
# 1. Stop current Mia containers on both Sparks first (frees ~110 GiB RAM per node)
cd ~/dsv41-1017-candidate-31457d0 && ./stop.sh

# 2. Clone/update your branch into a parallel folder on spark1
git clone -b feat/dsv41-1017-looped <your-2sparks-repo-url> ~/dsv41-1017-looped
cd ~/dsv41-1017-looped
cp scripts/local.sh.spark1.example scripts/local.sh

# 3. Dry-run check first (verifies worker mount, ports, flags without changing anything)
DRY_RUN=1 ./start.sh

# 4. Build image (~6 min), download & sync ~280 MB loop adapters to spark2, boot on 127.0.0.1:8810
./start.sh
```

## Step 3: Verify Both Stock (`low`) and Looped (`high`) Paths
`glm-tf-proxy` already points at `127.0.0.1:8810`, so no proxy reload is needed.

```bash
# Health check on loopback
curl -s http://127.0.0.1:8810/v1/models

# Fast stock T=1 path (default effort=low)
curl -s http://127.0.0.1:8810/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"Reply OK"}],"reasoning_effort":"low","max_tokens":64}'

# Looped T=2 R5-A@300 path (effort=high activates loop inside <think>)
curl -s http://127.0.0.1:8810/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"Prove sqrt(2) is irrational in 3 steps."}],"reasoning_effort":"high","max_tokens":1024}'
```

## Instant Rollback (30 seconds, zero rebuild, zero re-prepare)
Because `scripts/local.sh.spark1.example` isolates `STATE_DIR` (`~/.local/state/dsv41-tensorfold-looped`) and `LOG_DIR` (`~/.cache/dsv41-tensorfold-looped/logs`), Mia `c7f2b85`'s `~/.local/state/dsv41-tensorfold/prepared` marker remains intact:
```bash
cd ~/dsv41-1017-looped && ./stop.sh
cd ~/dsv41-1017-candidate-31457d0 && ./start.sh
```
