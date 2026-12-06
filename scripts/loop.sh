# Recurrent-depth loop presets & mapping (zig/patches/0069..0073: Jason Titus's R5-A@300 and v4.1@60 loop adapters,
# adaptive effort_think gating, LoopCD-Hidden contrast nudge, and fused cuBLAS BF16 Tensor-Core LoRA).
# Sourced by scripts/config.sh after scripts/port.sh. Kept to bash 3.2 syntax so scripts/loop_test.sh runs anywhere.
#
# Presets (LOOP_PRESET, default r5a):
#   r5a      (default) R5-A@300 2-pass recurrent depth (TF_DS_LOOP=2, TF_DS_LOOP_MODE=effort_think,
#            TF_DS_LOOP_CD_OMEGA=0.15, BF16 Tensor-Core LoRA): 90.6% (48/53) LiveCodeBench v6 @ 64K,
#            52.6% (10/19) Agentic19, 47.9 tok/s c1 / 81.3 tok/s c4 on 2x DGX Spark EXL3 2.9-bpw.
#   v41_t3   v4.1@60 3-pass curriculum adapter (TF_DS_LOOP=3, coda=[36,37], effort_think, omega=0.15,
#            BF16 Tensor-Core LoRA): 40.7 tok/s c1 / 67.7 tok/s c4 at T=3.
#   v41_t2   v4.1@60 2-pass mode (TF_DS_LOOP=2, coda=[36,37], effort_think, omega=0.15, BF16 LoRA):
#            50.1 tok/s c1 / 78.5 tok/s c4.
#   stock    (or off) Pure stock T=1 base model (TF_DS_LOOP=1, zero adapter memory).
#
# Any explicit TF_DS_LOOP* or TF_DS_LORA_FP32 variable set in the environment, scripts/local.sh, or .env wins over
# LOOP_PRESET's defaults.

LOOP_PRESET_EXPLICIT=0; [[ -z "${LOOP_PRESET:-}" ]] || LOOP_PRESET_EXPLICIT=1
LOOP_EXPLICIT=0; [[ -z "${TF_DS_LOOP:-}" ]] || LOOP_EXPLICIT=1
LOOP_PRESET="${LOOP_PRESET:-r5a}"

_loop_def_t=2
_loop_def_dir="/hf/${LOOP_ADAPTERS_SUB:-dsv41-loop-adapters}/r5a-000300"
_loop_def_mode="effort_think"
_loop_def_omega="0.15"
_loop_def_fp32="0"

case "$LOOP_PRESET" in
  r5a)
    _loop_def_t=2
    _loop_def_dir="/hf/${LOOP_ADAPTERS_SUB:-dsv41-loop-adapters}/r5a-000300"
    ;;
  v41_t3)
    _loop_def_t=3
    _loop_def_dir="/hf/${LOOP_ADAPTERS_SUB:-dsv41-loop-adapters}/v41-000060"
    ;;
  v41_t2)
    _loop_def_t=2
    _loop_def_dir="/hf/${LOOP_ADAPTERS_SUB:-dsv41-loop-adapters}/v41-000060"
    ;;
  stock|off)
    _loop_def_t=1
    _loop_def_dir=""
    ;;
  custom)
    _loop_def_t="${TF_DS_LOOP:-2}"
    _loop_def_dir="${TF_DS_LOOP_DIR:-/hf/${LOOP_ADAPTERS_SUB:-dsv41-loop-adapters}/r5a-000300}"
    ;;
esac

TF_DS_LOOP="${TF_DS_LOOP:-$_loop_def_t}"
if [[ "$TF_DS_LOOP" == 0 || "$TF_DS_LOOP" == 1 ]]; then
  TF_DS_LOOP_DIR="${TF_DS_LOOP_DIR:-}"
  TF_DS_LOOP_MODE="${TF_DS_LOOP_MODE:-}"
  TF_DS_LOOP_CD_OMEGA="${TF_DS_LOOP_CD_OMEGA:-}"
  TF_DS_LORA_FP32="${TF_DS_LORA_FP32:-0}"
else
  TF_DS_LOOP_DIR="${TF_DS_LOOP_DIR:-$_loop_def_dir}"
  TF_DS_LOOP_MODE="${TF_DS_LOOP_MODE:-$_loop_def_mode}"
  TF_DS_LOOP_CD_OMEGA="${TF_DS_LOOP_CD_OMEGA:-$_loop_def_omega}"
  TF_DS_LORA_FP32="${TF_DS_LORA_FP32:-$_loop_def_fp32}"
fi
unset _loop_def_t _loop_def_dir _loop_def_mode _loop_def_omega _loop_def_fp32

LOOP_MAPPED_RE='TF_DS_LOOP|TF_DS_LOOP_DIR|TF_DS_LOOP_MODE|TF_DS_LOOP_CD_OMEGA|TF_DS_LOOP_CD_REF|TF_DS_LOOP_MARGIN|TF_DS_LOOP_MARGIN_TAU|TF_DS_LOOP_REPLAY|TF_DS_LOOP_ZERO|TF_DS_LORA_FP32'
LOOP_ENV=()

loop_on() { [[ "$TF_DS_LOOP" == 2 || "$TF_DS_LOOP" == 3 ]]; }

# Effective margin threshold: engine (0070 loop.zig) reads TF_DS_LOOP_MARGIN_TAU; accept recipe alias TF_DS_LOOP_MARGIN too.
_loop_margin_tau() {
  if [[ -n "${TF_DS_LOOP_MARGIN_TAU:-}" ]]; then echo "$TF_DS_LOOP_MARGIN_TAU"
  elif [[ -n "${TF_DS_LOOP_MARGIN:-}" ]]; then echo "$TF_DS_LOOP_MARGIN"
  fi
}

loop_validate() {
  case "$LOOP_PRESET" in
    r5a|v41_t3|v41_t2|stock|off|custom) ;;
    *) die "LOOP_PRESET must be r5a, v41_t3, v41_t2, stock, off or custom, not $LOOP_PRESET" ;;
  esac
  [[ "$TF_DS_LOOP" =~ ^[0123]$ ]] || die "TF_DS_LOOP must be 0, 1, 2 or 3, not $TF_DS_LOOP"
  if ! loop_on; then return 0; fi
  [[ -n "$TF_DS_LOOP_DIR" && "$TF_DS_LOOP_DIR" == /* ]] ||
    die "TF_DS_LOOP=$TF_DS_LOOP requires an absolute container path in TF_DS_LOOP_DIR (e.g. /hf/dsv41-loop-adapters/r5a-000300), not '$TF_DS_LOOP_DIR'"
  case "$TF_DS_LOOP_MODE" in
    ""|always|auto|effort|effort_any|think|effort_think|margin|effort_margin) ;;
    *) die "TF_DS_LOOP_MODE must be always, auto, effort, effort_any, think, effort_think, margin or effort_margin, not '$TF_DS_LOOP_MODE'" ;;
  esac
  [[ "$TF_DS_LOOP_CD_OMEGA" =~ ^[0-9]+(\.[0-9]+)?$ ]] &&
    awk -v w="$TF_DS_LOOP_CD_OMEGA" 'BEGIN { exit !(w + 0 >= 0 && w + 0 <= 2.0) }' ||
    die "TF_DS_LOOP_CD_OMEGA must be a number from 0 to 2.0, not '$TF_DS_LOOP_CD_OMEGA'"
  [[ "$TF_DS_LORA_FP32" =~ ^[01]$ ]] || die "TF_DS_LORA_FP32 must be 0 (BF16 Tensor Core) or 1 (FP32), not '$TF_DS_LORA_FP32'"
  if [[ -n "${TF_DS_LOOP_CD_REF:-}" ]]; then
    [[ "$TF_DS_LOOP_CD_REF" =~ ^(prev|first)$ ]] || die "TF_DS_LOOP_CD_REF must be prev or first, not '$TF_DS_LOOP_CD_REF'"
  fi
  local mtau; mtau=$(_loop_margin_tau)
  if [[ -n "$mtau" ]]; then
    [[ "$mtau" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "TF_DS_LOOP_MARGIN / TF_DS_LOOP_MARGIN_TAU must be a non-negative number, not '$mtau'"
  fi
  # Fail fast before stopping live containers on engine-enforced incompatibilities:
  # 1) 0074 supports SPILL_GIB>0 with TF_DS_LOOP>=2 only when bounded replay is active (TF_DS_LOOP_REPLAY!=0).
  if [[ -n "${SPILL_GIB:-}" && "$SPILL_GIB" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v g="$SPILL_GIB" 'BEGIN { exit !(g + 0 > 0) }'; then
    if [[ "${TF_DS_LOOP_REPLAY:-1}" == 0 || "${TF_DS_LOOP_REPLAY:-1}" == false ]]; then
      die "TF_DS_LOOP=$TF_DS_LOOP with SPILL_GIB=$SPILL_GIB requires bounded replay (TF_DS_LOOP_REPLAY=1): set TF_DS_LOOP_REPLAY=1 or SPILL_GIB=0"
    fi
  fi
  # 2) 0069 round.zig refuses KV_SHARD=1 with KV_SHARD_DECODE=owner (LoopOwnerShardUnsupported); fetch decode is supported.
  if [[ "${KV_SHARD:-0}" == 1 && "${KV_SHARD_DECODE:-}" == "owner" ]]; then
    die "TF_DS_LOOP=$TF_DS_LOOP is incompatible with KV_SHARD=1 + KV_SHARD_DECODE=owner (0069 LoopOwnerShardUnsupported): use KV_SHARD_DECODE=fetch (or unset)"
  fi
}

loop_files_check() {
  loop_on || return 0
  [[ "${DRY:-0}" == 1 ]] && return 0
  if [[ "$TF_DS_LOOP_DIR" == /hf/* ]]; then
    local host_dir="$HF_CACHE/${TF_DS_LOOP_DIR#/hf/}"
    [[ -s "$host_dir/loop.json" && -s "$host_dir/entry.safetensors" && -s "$host_dir/core/adapter.safetensors" && -s "$host_dir/coda/adapter.safetensors" ]] ||
      die "loop adapter incomplete or missing at $host_dir (container path $TF_DS_LOOP_DIR): run ./scripts/prepare.sh or check TF_DS_LOOP_DIR"
  fi
}

loop_map() {
  LOOP_ENV=()
  if ! loop_on; then return 0; fi
  LOOP_ENV=(
    "TF_DS_LOOP=$TF_DS_LOOP"
    "TF_DS_LOOP_DIR=$TF_DS_LOOP_DIR"
    "TF_DS_LOOP_MODE=${TF_DS_LOOP_MODE:-always}"
    "TF_DS_LOOP_CD_OMEGA=$TF_DS_LOOP_CD_OMEGA"
    "TF_DS_LORA_FP32=$TF_DS_LORA_FP32"
  )
  local opt mtau
  for opt in TF_DS_LOOP_CD_REF TF_DS_LOOP_REPLAY TF_DS_LOOP_ZERO; do
    [[ -z "${!opt:-}" ]] || LOOP_ENV+=("$opt=${!opt}")
  done
  mtau=$(_loop_margin_tau)
  [[ -z "$mtau" ]] || LOOP_ENV+=("TF_DS_LOOP_MARGIN_TAU=$mtau")
}

loop_identity() {
  if ! loop_on; then echo "off"; return 0; fi
  local id="T=${TF_DS_LOOP},dir=${TF_DS_LOOP_DIR},mode=${TF_DS_LOOP_MODE:-always},omega=${TF_DS_LOOP_CD_OMEGA},fp32=${TF_DS_LORA_FP32}"
  local mtau; mtau=$(_loop_margin_tau)
  [[ -z "${TF_DS_LOOP_CD_REF:-}" ]] || id+=",ref=$TF_DS_LOOP_CD_REF"
  [[ -z "$mtau" ]] || id+=",margin=$mtau"
  [[ -z "${TF_DS_LOOP_REPLAY:-}" ]] || id+=",replay=$TF_DS_LOOP_REPLAY"
  [[ -z "${TF_DS_LOOP_ZERO:-}" ]] || id+=",zero=$TF_DS_LOOP_ZERO"
  echo "$id"
}

loop_summary() {
  if ! loop_on; then echo " · loop off (stock T=1)"; return 0; fi
  local name="$LOOP_PRESET"
  local base="${TF_DS_LOOP_DIR##*/}"
  if [[ "$name" == "stock" || "$name" == "off" || "$LOOP_EXPLICIT" == 1 ]]; then
    name="$base"
  fi
  local lora="BF16"
  [[ "$TF_DS_LORA_FP32" == 1 ]] && lora="FP32"
  echo " · loop $name (T=$TF_DS_LOOP, omega=$TF_DS_LOOP_CD_OMEGA, ${TF_DS_LOOP_MODE:-always}, $lora LoRA)"
}
