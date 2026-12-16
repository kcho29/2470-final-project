#!/bin/bash
# Example-Set Stability (OLMoE, math): rebuild the 48-expert headline setup from a different calibration seed.
#
# For one SEED, in its own working folder:
#   1. draw 300 GSM8K-train problems with --seed $SEED and let the full model write their solutions
#   2. score experts (EASY-EP) and keep 48 of 64 per layer
#   3. test EASY-EP alone                      -> math_easyep_k48
#   4. 3-bit domain GPTQ, test before healing   -> math_easyep_k48_g3-math-160k
#   5. router healing (KL, 200 steps), test     -> math_easyep_k48_g3-math-160k_heal-router-200
#   (seed 0 only) also test the full model, to have my own per-problem reference file
#
# Only the calibration step uses $SEED. Healing and testing stay at seed 0, so the example set is the only change.
# Idempotent: any step whose output already exists is skipped, so a re-submitted job resumes where it stopped.
#
# usage (on Oscar, from ~/easyep; create the log folder once first):
#   mkdir -p /oscar/scratch/$USER/easyep_olmoe_robust_logs
#   SEED=0 FORCE=gpu slurm/submit.sh --gres=gpu:1 -J olmoe-seed0 slurm/olmoe_example_seeds.sbatch
#SBATCH -J olmoe-seed
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /oscar/scratch/%u/easyep_olmoe_robust_logs/%x-%j.out
set -euo pipefail

: "${SEED:?Set SEED=0, 1 or 2}"
export MODEL="allenai/OLMoE-1B-7B-0125-Instruct"
# One working folder per seed: otherwise finished-looking outputs would be skipped, and healing would stop with an
# error because its cached teacher predictions were built from a different example set.
export WORK="/oscar/scratch/$USER/easyep_olmoe_seed${SEED}"
source "$HOME/easyep/slurm/common.sh"

mkdir -p "$WORK"/{calib/math,scores,keep,eval,teacher,logs}
CKPT_ROOT="/dev/shm/easyep_olmoe_seed${SEED}-${SLURM_JOB_ID:-$$}"
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

MAXLEN=4096
K=48
BENCHES=(gsm8k math500)
CALIB="$WORK/calib/math/gsm8k_train.jsonl"
KEEP_JSON="$WORK/keep/math_easyep_k${K}.json"

# Test a built checkpoint on GSM8K + MATH-500 (testing seed stays at the default, 0).
evaluate() {  # evaluate <checkpoint dir or HF id> <tag>
  local MODEL_PATH=$1 TAG=$2
  mkdir -p "$WORK/eval/$TAG"
  "$VLLM_PY" -m easyep.generate --model "$MODEL_PATH" --benches "${BENCHES[@]}" --n 1 --tp 1 \
    --max-model-len "$MAXLEN" --tag "$TAG" --out-dir "$WORK/eval/$TAG"
}

done_all() {  # done_all <tag>: true if every benchmark summary for this tag exists
  local b
  for b in "${BENCHES[@]}"; do [ -f "$WORK/eval/$1/$b.summary.json" ] || return 1; done
}

echo "================ SEED $SEED: CALIBRATION ($(date)) ================"
# --seed changes which 300 problems are drawn AND the sampling of the full model's written solutions.
[ -f "$WORK/calib/math/gsm8k_train.summary.json" ] || \
  "$VLLM_PY" -m easyep.generate --model "$MODEL" --benches gsm8k_train --limit 300 --n 1 --seed "$SEED" \
    --save-tokens --tp 1 --max-model-len "$MAXLEN" --tag "calib_math_seed${SEED}" --out-dir "$WORK/calib/math"

if [ "$SEED" = 0 ] && ! done_all full; then
  echo "================ SEED 0: FULL-MODEL REFERENCE ($(date)) ================"
  evaluate "$MODEL" full
fi

echo "================ SEED $SEED: SCORE + SELECT ($(date)) ================"
[ -f "$WORK/scores/math.npz" ] || \
  "$HF_PY" -m easyep.score --model "$MODEL" --calib "$CALIB" --out "$WORK/scores/math.npz"
[ -f "$KEEP_JSON" ] || \
  "$HF_PY" -m easyep.select --scores "$WORK/scores/math.npz" --method easyep --keep "$K" --out "$KEEP_JSON"

TAG_PRUNE="math_easyep_k${K}"
TAG_G3="math_easyep_k${K}_g3-math-160k"
TAG_HEAL="${TAG_G3}_heal-router-200"

echo "================ SEED $SEED: EASY-EP ALONE ($(date)) ================"
if ! done_all "$TAG_PRUNE"; then
  CKPT="$CKPT_ROOT/$TAG_PRUNE"
  rm -rf "$CKPT"
  "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP_JSON" --out "$CKPT"
  evaluate "$CKPT" "$TAG_PRUNE"
  rm -rf "$CKPT"
fi

echo "================ SEED $SEED: + 3-BIT GPTQ, THEN HEAL ($(date)) ================"
if ! done_all "$TAG_G3" || ! done_all "$TAG_HEAL"; then
  CKPT="$CKPT_ROOT/$TAG_G3"
  rm -rf "$CKPT" "$CKPT.healed"
  "$HF_PY" -m easyep.gptq --model "$MODEL" --keep "$KEEP_JSON" --calib "$CALIB" --bits 3 \
    --max-tokens 160000 --max-len "$MAXLEN" --out "$CKPT"
  mkdir -p "$WORK/eval/$TAG_G3" "$WORK/eval/$TAG_HEAL"
  cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG_G3/"
  cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG_HEAL/"

  # Test the 3-bit model BEFORE healing (the project's own script never keeps this checkpoint around).
  done_all "$TAG_G3" || evaluate "$CKPT" "$TAG_G3"

  if ! done_all "$TAG_HEAL"; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
      --train router --steps 200 --max-len "$MAXLEN" \
      --teacher-cache "$WORK/teacher/math__$(basename "$MODEL").pt" --out "$CKPT.healed"
    cp "$CKPT.healed/easyep_heal.json" "$WORK/eval/$TAG_HEAL/"
    evaluate "$CKPT.healed" "$TAG_HEAL"
  fi
  rm -rf "$CKPT" "$CKPT.healed"
fi

echo "================ SEED $SEED: DONE ($(date)) ================"
echo "Results: $WORK/eval/{${TAG_PRUNE},${TAG_G3},${TAG_HEAL}}"
