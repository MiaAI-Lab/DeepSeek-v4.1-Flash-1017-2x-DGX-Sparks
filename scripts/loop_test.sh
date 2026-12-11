#!/usr/bin/env bash
# Unit checks for scripts/loop.sh (no Sparks, no docker, no ssh).
set -u
here=$(cd "$(dirname "$0")" && pwd)
fails=0; n=0

case_() {
  local name=$1 want=$2 got out
  shift 2
  n=$((n + 1))
  out=$( (
    HF_CACHE=/tmp/fake-hf LOOP_ADAPTERS_SUB=dsv41-loop-adapters
    die()  { echo "DIE: $*"; exit 1; }
    warn() { echo "WARN: $*"; }
    log()  { echo "LOG: $*"; }
    unset LOOP_PRESET TF_DS_LOOP TF_DS_LOOP_DIR TF_DS_LOOP_MODE TF_DS_LOOP_CD_OMEGA TF_DS_LORA_FP32 TF_DS_LOOP_CD_REF TF_DS_LOOP_MARGIN TF_DS_LOOP_MARGIN_TAU TF_DS_LOOP_REPLAY TF_DS_LOOP_ZERO SPILL_GIB KV_SHARD KV_SHARD_DECODE
    eval "$1"
    source "$here/loop.sh"
    eval "$2"
  ) 2>&1 ); got=$?
  if [[ "$got" == "$want" ]]; then printf 'ok   %s\n' "$name"
  else fails=$((fails + 1)); printf 'FAIL %s (exit %s, wanted %s)\n%s\n' "$name" "$got" "$want" "$(sed 's/^/     /' <<<"$out")"; fi
}
expect='expect() { [[ "$1" == "$2" ]] || { echo "got  [$1]"; echo "want [$2]"; exit 1; }; }'

case_ "default preset is stock (opt-in: T=1, empty LOOP_ENV, empty summary)" 0 "" "$expect
  loop_validate; loop_map
  expect \"\$LOOP_PRESET \$TF_DS_LOOP \${#LOOP_ENV[@]} \$(loop_identity)\" 'stock 1 0 off'
  expect \"\$(loop_summary)\" ''"

case_ "preset r5a selects T=2, effort_think, omega=0.15, BF16 LoRA" 0 "LOOP_PRESET=r5a" "$expect
  loop_validate; loop_map
  expect \"\$LOOP_PRESET \$TF_DS_LOOP \$TF_DS_LOOP_MODE \$TF_DS_LOOP_CD_OMEGA \$TF_DS_LORA_FP32\" 'r5a 2 effort_think 0.15 0'
  expect \"\$TF_DS_LOOP_DIR\" '/hf/dsv41-loop-adapters/r5a-000300'
  expect \"\${LOOP_ENV[*]}\" 'TF_DS_LOOP=2 TF_DS_LOOP_DIR=/hf/dsv41-loop-adapters/r5a-000300 TF_DS_LOOP_MODE=effort_think TF_DS_LOOP_CD_OMEGA=0.15 TF_DS_LORA_FP32=0'
  expect \"\$(loop_identity)\" 'T=2,dir=/hf/dsv41-loop-adapters/r5a-000300,mode=effort_think,omega=0.15,fp32=0'
  expect \"\$(loop_summary)\" ' · loop r5a (T=2, omega=0.15, effort_think, BF16 LoRA)'"

case_ "preset v41_t3 selects T=3 and v41-000060" 0 "LOOP_PRESET=v41_t3" "$expect
  loop_validate; loop_map
  expect \"\$TF_DS_LOOP \$TF_DS_LOOP_DIR\" '3 /hf/dsv41-loop-adapters/v41-000060'
  expect \"\$(loop_summary)\" ' · loop v41_t3 (T=3, omega=0.15, effort_think, BF16 LoRA)'"

case_ "preset v41_t2 selects T=2 and v41-000060" 0 "LOOP_PRESET=v41_t2" "$expect
  loop_validate; loop_map
  expect \"\$TF_DS_LOOP \$TF_DS_LOOP_DIR\" '2 /hf/dsv41-loop-adapters/v41-000060'"

case_ "preset off disables loop cleanly with empty LOOP_ENV" 0 "LOOP_PRESET=off" "$expect
  loop_validate; loop_map
  expect \"\${#LOOP_ENV[@]} \$(loop_identity)\" '0 off'
  expect \"\$(loop_summary)\" ''"

case_ "explicit TF_DS_LOOP=1 overrides r5a preset" 0 "LOOP_PRESET=r5a TF_DS_LOOP=1" "$expect
  loop_validate; loop_map
  expect \"\${#LOOP_ENV[@]} \$(loop_identity)\" '0 off'"

case_ "explicit TF_DS_LOOP* overrides win over preset defaults" 0 "LOOP_PRESET=r5a TF_DS_LOOP_MODE=always TF_DS_LOOP_CD_OMEGA=0.20 TF_DS_LORA_FP32=1 TF_DS_LOOP_CD_REF=first" "$expect
  loop_validate; loop_map
  expect \"\${LOOP_ENV[*]}\" 'TF_DS_LOOP=2 TF_DS_LOOP_DIR=/hf/dsv41-loop-adapters/r5a-000300 TF_DS_LOOP_MODE=always TF_DS_LOOP_CD_OMEGA=0.20 TF_DS_LORA_FP32=1 TF_DS_LOOP_CD_REF=first'
  expect \"\$(loop_summary)\" ' · loop r5a (T=2, omega=0.20, always, FP32 LoRA)'"

case_ "refuse invalid LOOP_PRESET" 1 "LOOP_PRESET=bogus" "loop_validate"
case_ "refuse invalid TF_DS_LOOP=4" 1 "TF_DS_LOOP=4" "loop_validate"
case_ "refuse invalid TF_DS_LOOP_MODE" 1 "LOOP_PRESET=r5a TF_DS_LOOP_MODE=bogus" "loop_validate"
case_ "refuse relative TF_DS_LOOP_DIR" 1 "LOOP_PRESET=r5a TF_DS_LOOP_DIR=relative/dir" "loop_validate"
case_ "refuse out-of-range TF_DS_LOOP_CD_OMEGA" 1 "LOOP_PRESET=r5a TF_DS_LOOP_CD_OMEGA=3.5" "loop_validate"
case_ "TF_DS_LOOP_MARGIN alias maps to engine TF_DS_LOOP_MARGIN_TAU" 0 "LOOP_PRESET=r5a TF_DS_LOOP_MODE=margin TF_DS_LOOP_MARGIN=2.5" "$expect
  loop_validate; loop_map
  expect \"\${LOOP_ENV[*]}\" 'TF_DS_LOOP=2 TF_DS_LOOP_DIR=/hf/dsv41-loop-adapters/r5a-000300 TF_DS_LOOP_MODE=margin TF_DS_LOOP_CD_OMEGA=0.15 TF_DS_LORA_FP32=0 TF_DS_LOOP_MARGIN_TAU=2.5'
  expect \"\$(loop_identity)\" 'T=2,dir=/hf/dsv41-loop-adapters/r5a-000300,mode=margin,omega=0.15,fp32=0,margin=2.5'"
case_ "TF_DS_LOOP_MARGIN_TAU accepted directly" 0 "LOOP_PRESET=r5a TF_DS_LOOP_MODE=effort_margin TF_DS_LOOP_MARGIN_TAU=1.8" "$expect
  loop_validate; loop_map
  expect \"\${LOOP_ENV[*]}\" 'TF_DS_LOOP=2 TF_DS_LOOP_DIR=/hf/dsv41-loop-adapters/r5a-000300 TF_DS_LOOP_MODE=effort_margin TF_DS_LOOP_CD_OMEGA=0.15 TF_DS_LORA_FP32=0 TF_DS_LOOP_MARGIN_TAU=1.8'"
case_ "allow TF_DS_LOOP_MODE=effort_any (0072)" 0 "LOOP_PRESET=r5a TF_DS_LOOP_MODE=effort_any" "loop_validate"
case_ "refuse SPILL_GIB>0 when loop is active (0069)" 1 "LOOP_PRESET=r5a SPILL_GIB=64" "loop_validate"
case_ "allow SPILL_GIB>0 when LOOP_PRESET=stock" 0 "LOOP_PRESET=stock SPILL_GIB=64" "loop_validate"
case_ "refuse KV_SHARD=1 + KV_SHARD_DECODE=owner when loop is active" 1 "LOOP_PRESET=r5a KV_SHARD=1 KV_SHARD_DECODE=owner" "loop_validate"
case_ "allow KV_SHARD=1 + KV_SHARD_DECODE=fetch when loop is active" 0 "LOOP_PRESET=r5a KV_SHARD=1 KV_SHARD_DECODE=fetch" "loop_validate"

printf '\n%d/%d loop checks passed\n' "$((n - fails))" "$n"
exit "$((fails > 0))"
