#!/bin/bash
# Mixed-domain study on DeepSeek-V2-Lite: can one compressed model built from several domains match the specialists?
#
# Every model is built with the full method (EASY-EP 48 of 64 experts + 3-bit domain GPTQ + router-only healing):
#   4 specialists : math, science, medical, code
#   11 mixes      : every combination of 2, 3 and 4 domains (6 pairs, 4 triples, 1 all-four)
# Each model is tested on its own domains' benchmarks only. The full model is tested on all of them, as a reference.
#
# Mixing happens at all three stages:
#   - experts: each domain is scored separately; easyep.select normalises the scores per layer and sums them (Eq. 4)
#   - 3-bit GPTQ and healing: the domains' calibration rows are interleaved (round-robin) into one file per mix.
#     GPTQ stops at 160k tokens in file order, so interleaving makes the cap cut every domain evenly instead of
#     dropping the last domain. The log reports token counts per domain and per mix.
# All models (specialists and mixes) use the same calibration examples, generated in this job, so a mix-vs-specialist
# difference comes from mixing only.
#
# Settings follow the team's small-model scripts (dsv2lite_all.sbatch, multidomain_small.sbatch): calibration
# GSM8K-train 200, GPQA-Main (minus Diamond) 200, MedQA-train 200, MBPP-train 120; 4096 tokens; GPTQ 3-bit capped at
# 160k tokens; router-only KL healing, 200 steps; 1 sample per question (N_EVAL to change).
# Idempotent: finished tests are skipped, so a re-submitted job resumes.
#
# usage (on Oscar, login node, from ~/easyep):
#   FORCE=gpu slurm/submit.sh --gres=gpu:1 -J dsv2-mixed slurm/dsv2lite_mixed_domains.sbatch
#SBATCH -J dsv2-mixed
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH -t 14:00:00
#SBATCH -o /oscar/scratch/%u/easyep_olmoe_robust_logs/%x-%j.out
set -euo pipefail

export MODEL="deepseek-ai/DeepSeek-V2-Lite-Chat"
export WORK="/oscar/scratch/$USER/easyep_dsv2lite_mixed"
export EASYEP_ATTN="${EASYEP_ATTN:-TRITON_MLA}"          # MLA attention (as in dsv2lite_all.sbatch)
source "$HOME/easyep/slurm/common.sh"

DOMAINS=(math science medical code)
mkdir -p "$WORK"/{calib/math,calib/science,calib/medical,calib/code,calib/mix,scores,keep,eval,teacher,logs}
CKPT_ROOT="/dev/shm/easyep_dsv2lite_mixed-${SLURM_JOB_ID:-$$}"
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

MAXLEN=4096
K=48
N_EVAL=${N_EVAL:-1}

calib_bench() {  # calib_bench <domain>
  case "$1" in
    math) echo gsm8k_train ;; science) echo gpqa_main_nodiamond ;; medical) echo medqa_train ;; code) echo mbpp_train ;;
  esac
}
calib_limit() {
  case "$1" in
    math) echo 200 ;; science) echo 200 ;; medical) echo 200 ;; code) echo 120 ;;
  esac
}
eval_benches() {
  case "$1" in
    math) echo "gsm8k math500" ;; science) echo gpqa_diamond ;; medical) echo medqa_test ;; code) echo "humaneval mbpp" ;;
  esac
}
calib_file() { echo "$WORK/calib/$1/$(calib_bench "$1").jsonl"; }

gen() { "$VLLM_PY" -m easyep.generate --tp "$NGPU" --max-model-len "$MAXLEN" "$@"; }

benches_for() {  # benches_for <domain...>: all test benchmarks of these domains
  local d out=()
  for d in "$@"; do read -r -a b <<< "$(eval_benches "$d")"; out+=("${b[@]}"); done
  echo "${out[@]}"
}

done_tag() {  # done_tag <tag> <bench...>: true if every benchmark summary exists
  local t=$1 b; shift
  for b in "$@"; do [ -f "$WORK/eval/$t/$b.summary.json" ] || return 1; done
}

echo "================ CALIBRATION ($(date)) ================"
for D in "${DOMAINS[@]}"; do
  B=$(calib_bench "$D")
  [ -f "$WORK/calib/$D/$B.summary.json" ] || \
    gen --model "$MODEL" --benches "$B" --limit "$(calib_limit "$D")" --n 1 --save-tokens --tag "calib_$D" \
      --out-dir "$WORK/calib/$D"
done

echo "================ FULL-MODEL REFERENCE ($(date)) ================"
read -r -a ALL_BENCHES <<< "$(benches_for "${DOMAINS[@]}")"
done_tag full "${ALL_BENCHES[@]}" || {
  mkdir -p "$WORK/eval/full"
  gen --model "$MODEL" --benches "${ALL_BENCHES[@]}" --n "$N_EVAL" --tag full --out-dir "$WORK/eval/full"
}

echo "================ SCORE ($(date)) ================"
for D in "${DOMAINS[@]}"; do
  [ -f "$WORK/scores/$D.npz" ] || "$HF_PY" -m easyep.score --model "$MODEL" --calib "$(calib_file "$D")" \
    --out "$WORK/scores/$D.npz"
done

# Every model: 4 single domains first (the specialists), then pairs, triples, all four. "+"-separated domain lists.
COMBOS=(math science medical code
        math+science math+medical math+code science+medical science+code medical+code
        math+science+medical math+science+code math+medical+code science+medical+code
        math+science+medical+code)

# Interleave the calibration rows of several domains into one file (round-robin, rows copied byte-for-byte) and
# report token counts. One file per mix, so GPTQ's 160k-token cap and healing see every domain evenly.
"$HF_PY" - "$WORK/calib" "$MAXLEN" "${COMBOS[@]}" <<'EOF'
import json, sys
from pathlib import Path
calib, maxlen, combos = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
bench = {"math": "gsm8k_train", "science": "gpqa_main_nodiamond", "medical": "medqa_train", "code": "mbpp_train"}
rows = {d: [l for l in (calib / d / f"{b}.jsonl").read_text().splitlines() if l.strip()] for d, b in bench.items()}
tok = lambda l: min(len((r := json.loads(l))["prompt_token_ids"]) + len(r["output_token_ids"][0]), maxlen)
for d, rs in rows.items():
    print(f"[calib] {d}: {len(rs)} examples, {sum(map(tok, rs))} tokens")
for c in combos:
    ds = c.split("+")
    if len(ds) < 2:
        continue
    out = calib / "mix" / f"mix-{'-'.join(ds)}.jsonl"
    mixed = [rows[d][i] for i in range(max(len(rows[d]) for d in ds)) for d in ds if i < len(rows[d])]
    if not out.exists():
        out.write_text("\n".join(mixed) + "\n")
    total = sum(map(tok, mixed))
    print(f"[calib] mix-{'-'.join(ds)}: {len(mixed)} examples, {total} tokens"
          + ("  (GPTQ uses the first 160000, evenly interleaved)" if total > 160000 else ""))
EOF

for C in "${COMBOS[@]}"; do
  IFS=+ read -r -a DS <<< "$C"
  if [ "${#DS[@]}" -eq 1 ]; then
    NAME=$C
    CALIB=$(calib_file "$C")
  else
    NAME="mix-$(IFS=-; echo "${DS[*]}")"
    CALIB="$WORK/calib/mix/$NAME.jsonl"
  fi
  read -r -a BENCHES <<< "$(benches_for "${DS[@]}")"
  KEEP_JSON="$WORK/keep/${NAME}_easyep_k$K.json"
  TAG="${NAME}_easyep_k${K}_g3-${NAME}-160k_heal-router-200"

  echo "================ $NAME: FULL METHOD ($(date)) ================"
  done_tag "$TAG" "${BENCHES[@]}" && continue

  SCORES=()
  for D in "${DS[@]}"; do SCORES+=("$WORK/scores/$D.npz"); done
  [ -f "$KEEP_JSON" ] || "$HF_PY" -m easyep.select --scores "${SCORES[@]}" --method easyep --keep "$K" --out "$KEEP_JSON"

  CKPT="$CKPT_ROOT/$TAG"
  rm -rf "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"
  "$HF_PY" -m easyep.gptq --model "$MODEL" --keep "$KEEP_JSON" --calib "$CALIB" --bits 3 \
    --max-tokens 160000 --max-len "$MAXLEN" --out "$CKPT"
  cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl --train router \
    --steps 200 --max-len "$MAXLEN" --teacher-cache "$WORK/teacher/${NAME}__$(basename "$MODEL").pt" \
    --out "$CKPT.healed"
  rm -rf "$CKPT"
  cp "$CKPT.healed/easyep_heal.json" "$WORK/eval/$TAG/"
  gen --model "$CKPT.healed" --benches "${BENCHES[@]}" --n "$N_EVAL" --tag "$TAG" --out-dir "$WORK/eval/$TAG"
  rm -rf "$CKPT.healed"
done

echo "================ DONE ($(date)) ================"
