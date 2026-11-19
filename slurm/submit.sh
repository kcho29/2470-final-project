#!/bin/bash
# Partition-aware sbatch wrapper.
# Policy: use the Carney condo only if it is (nearly) empty; otherwise fall back to $FALLBACK
# (default: gpu-scavenger).
#   condo     : 1 big GPU (H100 / B200 / RTX Pro 6000; >=80GB) fits the full bf16 model
#   scavenger : same big GPUs, preemptible, <=1 day, jobs requeue on preemption
#   gpu       : 2 x 48GB (L40S / A6000 / A40), tensor parallel 2   (norm-gpu QoS caps users at 2 GPUs)
# usage: slurm/submit.sh [--dep JOBID[:JOBID]] <script.sbatch> [args...]
#        FORCE=condo|scavenger|gpu slurm/submit.sh ...   to override
set -euo pipefail
DEP=()
if [ "${1:-}" = "--dep" ]; then DEP=(--dependency=afterok:$2); shift 2; fi

condo_used=$(squeue -h -q carney-gcondo2 -t R -O tres-alloc:200 | grep -o 'gres/gpu=[0-9]*' | cut -d= -f2 | paste -sd+ | bc)
condo_used=${condo_used:-0}
condo_pend=$(squeue -h -q carney-gcondo2 -t PD | wc -l)
CONDO_CAP=80

choice=${FORCE:-}
if [ -z "$choice" ]; then
  if [ "$condo_pend" -le 2 ] && [ $((CONDO_CAP - condo_used)) -ge 8 ]; then choice=condo; else choice=${FALLBACK:-scavenger}; fi
fi

if [ "$choice" = condo ]; then
  FLAGS=(-p gpu-he --account=carney-lkozachk-condo2 --qos=carney-gcondo2 --gres=gpu:1 --constraint="h100|b200|maxq")
elif [ "$choice" = scavenger ]; then
  FLAGS=(-p gpu-scavenger --account=gpu-scavenger --qos=gpu-scavenger --gres=gpu:1 --requeue
         --constraint="h100|h100-nvl|b200|maxq")
else
  FLAGS=(-p gpu --gres=gpu:2 --constraint="l40s|a6000|a40")
fi
echo "[submit] condo: ${condo_used}/${CONDO_CAP} GPUs busy, ${condo_pend} pending -> $choice" >&2
# Nodes seen failing cuInit ("CUDA driver initialization failed"); override with EXCLUDE="" to allow.
EXCLUDE=${EXCLUDE-gpu4004}
[ -n "$EXCLUDE" ] && FLAGS+=(--exclude="$EXCLUDE")
sbatch --parsable "${FLAGS[@]}" "${DEP[@]}" "$@"
