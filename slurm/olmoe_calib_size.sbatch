#!/bin/bash
# Calibration-set size (OLMoE, math): how few example problems does the method need?
#
# Same setup as the headline OLMoE math result (48 of 64 experts, 3-bit domain GPTQ capped at 160k tokens,
# router healing with KL for 200 steps), rebuilt from the first N of the 300 seed-0 GSM8K-train examples.
# Smaller sets are nested inside larger ones (first 5 of the first 10 of ...), so the number of examples is
# the only thing that changes. N=300 is the control and should reproduce the headline (~61% GSM8K).
#
# For each N:
#   1. take the first N calibration examples
#   2. score experts (EASY-EP) and keep 48 per layer
#   3. test EASY-EP alone                         -> n<N>/math_easyep_k48
#   4. 3-bit domain GPTQ + router healing, test   -> n<N>/math_easyep_k48_g3-math-160k_heal-router-200
# At the end, prints a results table and how many selected experts match the N=300 selection.
#
# Idempotent: finished steps are skipped, so a re-submitted job resumes where it stopped.
#
# usage (on Oscar, from ~/easyep; create the log folder once first):
#   mkdir -p /oscar/scratch/$USER/easyep_olmoe_calibsize/logs
#   FORCE=condo slurm/submit.sh -J olmoe-calibsize slurm/olmoe_calib_size.sbatch
# optional:
#   NS="5 10 25"            which sizes to run (default: 5 10 25 50 100 300)
#   CALIB_SRC=/path.jsonl   reuse an existing 300-example seed-0 calibration file instead of generating one
#SBATCH -J olmoe-calibsize
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /oscar/scratch/%u/easyep_olmoe_calibsize/logs/%x-%j.out
set -euo pipefail

export MODEL="allenai/OLMoE-1B-7B-0125-Instruct"
export WORK="/oscar/scratch/$USER/easyep_olmoe_calibsize"
source "$HOME/easyep/slurm/common.sh"

NS=(${NS:-5 10 25 50 100 300})
MAXLEN=4096
K=48
BENCHES=(gsm8k math500)

mkdir -p "$WORK"/{calib/math,logs}
CKPT_ROOT="/dev/shm/easyep_olmoe_calibsize-${SLURM_JOB_ID:-$$}"
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

evaluate() {  # evaluate <checkpoint dir> <output dir> <tag>
  mkdir -p "$2"
  "$VLLM_PY" -m easyep.generate --model "$1" --benches "${BENCHES[@]}" --n 1 --tp 1 \
    --max-model-len "$MAXLEN" --tag "$3" --out-dir "$2"
}

done_all() {  # done_all <output dir>: true if every benchmark summary exists
  local b
  for b in "${BENCHES[@]}"; do [ -f "$1/$b.summary.json" ] || return 1; done
}

echo "================ CALIBRATION POOL: 300 GSM8K-train examples, seed 0 ($(date)) ================"
POOL="$WORK/calib/math/gsm8k_train.jsonl"
if [ ! -f "$POOL" ]; then
  if [ -n "${CALIB_SRC:-}" ]; then
    cp "$CALIB_SRC" "$POOL"
  else
    "$VLLM_PY" -m easyep.generate --model "$MODEL" --benches gsm8k_train --limit 300 --n 1 --seed 0 \
      --save-tokens --tp 1 --max-model-len "$MAXLEN" --tag calib_math_seed0 --out-dir "$WORK/calib/math"
  fi
fi
POOL_N=$(wc -l < "$POOL")
echo "[calibsize] pool has $POOL_N examples"

for N in "${NS[@]}"; do
  if [ "$N" -gt "$POOL_N" ]; then echo "[calibsize] skipping N=$N (pool has only $POOL_N)"; continue; fi
  D="$WORK/n$N"
  mkdir -p "$D"/{scores,keep,eval,teacher}
  CALIB="$D/calib.jsonl"
  [ -f "$CALIB" ] || head -n "$N" "$POOL" > "$CALIB"

  echo "================ N=$N: SCORE + SELECT ($(date)) ================"
  [ -f "$D/scores/math.npz" ] || \
    "$HF_PY" -m easyep.score --model "$MODEL" --calib "$CALIB" --out "$D/scores/math.npz"
  KEEP_JSON="$D/keep/math_easyep_k${K}.json"
  [ -f "$KEEP_JSON" ] || \
    "$HF_PY" -m easyep.select --scores "$D/scores/math.npz" --method easyep --keep "$K" --out "$KEEP_JSON"

  TAG_PRUNE="math_easyep_k${K}"
  TAG_HEAL="math_easyep_k${K}_g3-math-160k_heal-router-200"

  echo "================ N=$N: EASY-EP ALONE ($(date)) ================"
  if ! done_all "$D/eval/$TAG_PRUNE"; then
    CKPT="$CKPT_ROOT/n${N}_$TAG_PRUNE"
    rm -rf "$CKPT"
    "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP_JSON" --out "$CKPT"
    evaluate "$CKPT" "$D/eval/$TAG_PRUNE" "n${N}_$TAG_PRUNE"
    rm -rf "$CKPT"
  fi

  echo "================ N=$N: + 3-BIT GPTQ + ROUTER HEALING ($(date)) ================"
  if ! done_all "$D/eval/$TAG_HEAL"; then
    CKPT="$CKPT_ROOT/n${N}_g3"
    rm -rf "$CKPT" "$CKPT.healed"
    "$HF_PY" -m easyep.gptq --model "$MODEL" --keep "$KEEP_JSON" --calib "$CALIB" --bits 3 \
      --max-tokens 160000 --max-len "$MAXLEN" --out "$CKPT"
    mkdir -p "$D/eval/$TAG_HEAL"
    cp "$CKPT/easyep_quant.json" "$D/eval/$TAG_HEAL/"
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
      --train router --steps 200 --max-len "$MAXLEN" \
      --teacher-cache "$D/teacher/math__$(basename "$MODEL").pt" --out "$CKPT.healed"
    cp "$CKPT.healed/easyep_heal.json" "$D/eval/$TAG_HEAL/"
    evaluate "$CKPT.healed" "$D/eval/$TAG_HEAL" "n${N}_$TAG_HEAL"
    rm -rf "$CKPT" "$CKPT.healed"
  fi
done

echo "================ SUMMARY ($(date)) ================"
"$HF_PY" - "$WORK" "$K" <<'PY'
import json, sys
from pathlib import Path
work, k = Path(sys.argv[1]), int(sys.argv[2])
tags = {"easyep_alone": f"math_easyep_k{k}", "full_method": f"math_easyep_k{k}_g3-math-160k_heal-router-200"}
ns = sorted(int(p.name[1:]) for p in work.glob("n*") if p.name[1:].isdigit())
ref_path = work / "n300" / "keep" / f"math_easyep_k{k}.json"
ref = json.load(open(ref_path))["keep"] if ref_path.exists() else None

def acc(n, tag, bench):
    f = work / f"n{n}" / "eval" / tag / f"{bench}.summary.json"
    return f"{json.load(open(f))['pass@1']:.1f}" if f.exists() else "-"

def overlap(n):
    f = work / f"n{n}" / "keep" / f"math_easyep_k{k}.json"
    if ref is None or not f.exists():
        return "-"
    keep = json.load(open(f))["keep"]
    same = sum(len(set(keep[l]) & set(ref[l])) for l in ref)
    return f"{100 * same / sum(len(v) for v in ref.values()):.1f}"

rows = [["N", "experts same as N=300 (%)", "EASY-EP alone GSM8K", "EASY-EP alone MATH-500",
         "full method GSM8K", "full method MATH-500"]]
for n in ns:
    rows.append([str(n), overlap(n),
                 acc(n, tags["easyep_alone"], "gsm8k"), acc(n, tags["easyep_alone"], "math500"),
                 acc(n, tags["full_method"], "gsm8k"), acc(n, tags["full_method"], "math500")])
csv = "\n".join(",".join(r) for r in rows)
(work / "results.csv").write_text(csv + "\n")
print(csv)
print(f"[calibsize] wrote {work / 'results.csv'}")
PY
echo "================ DONE ($(date)) ================"
