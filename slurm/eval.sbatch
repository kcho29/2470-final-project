#!/bin/bash
# Evaluate one model configuration.
# usage: sbatch [partition flags] slurm/eval.sbatch full <benches...>
#        sbatch [partition flags] slurm/eval.sbatch <score-domain(s), comma-sep> <method> <keep> <benches...>
#   e.g. slurm/eval.sbatch math easyep 64 aime24 aime25 hmmt25
#        slurm/eval.sbatch math,science,medical easyep 64 aime24 gpqa_diamond medqa_test   (mixed-domain)
#SBATCH -J easyep-eval
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH -t 23:59:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
# --mem: ~96G for vLLM + up to ~30G pruned checkpoint held in /dev/shm (tmpfs pages are charged to the job).
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"

if [ "$1" = "full" ]; then
  TAG=full; shift; CKPT=$MODEL
else
  DOMS=$1 METHOD=$2 KEEP=$3; shift 3
  NAME=$([ "${DOMS//,/}" = "$DOMS" ] && echo "$DOMS" || echo mix)
  TAG="${NAME}_${METHOD}_k${KEEP}"
  SCORES=$(for d in ${DOMS//,/ }; do printf "%s " "$WORK/scores/$d.npz"; done)
  "$HF_PY" -m easyep.select --scores $SCORES --method "$METHOD" --keep "$KEEP" --out "$WORK/keep/$TAG.json"
  # Pruned checkpoints (16-30 GB each) go to node-local RAM, not scratch: ~30 concurrent evals would blow the
  # 512G scratch quota, and loading from tmpfs is faster. Override with CKPT_ROOT=... if a node lacks /dev/shm space.
  CKPT_ROOT=${CKPT_ROOT:-/dev/shm/easyep-${SLURM_JOB_ID:-$$}}
  CKPT="$CKPT_ROOT/$TAG"
  trap 'rm -rf "$CKPT_ROOT"' EXIT
  trap 'exit 143' TERM INT   # make preemption/scancel run the EXIT cleanup
  "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$WORK/keep/$TAG.json" --out "$CKPT"
fi

"$VLLM_PY" -m easyep.generate --model "$CKPT" --benches "$@" --tp "$NGPU" --tag "$TAG" \
  --out-dir "$WORK/eval/$TAG"
