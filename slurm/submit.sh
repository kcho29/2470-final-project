#!/bin/bash
# Partition-aware sbatch wrapper.
# Policy (2026-11-28, user): minimise GPU time -> default to the Carney condo on fast GPUs (B200/H100; the RTX Pro
# 6000 Max-Q cards run ~2x slower, so the same job holds a GPU twice as long). Our condo fair-share is high, so jobs
# start as soon as a slot under the lab's 80-GPU cap frees. FORCE=scavenger for preemptible overflow.
# FAST=0 also allows Max-Q (more slots, slower).
#   condo     : 1 big GPU (H100 / B200 / RTX Pro 6000; >=80GB) fits the full bf16 model
#   scavenger : same big GPUs, preemptible, <=1 day, jobs requeue on preemption
#   gpu       : 2 x 48GB (L40S / A6000 / A40), tensor parallel 2   (norm-gpu QoS caps users at 2 GPUs)
# usage: slurm/submit.sh [--dep JOBID[:JOBID]] <script.sbatch> [args...]
#        FORCE=both JOB_NAME=<unique> slurm/submit.sh ...   queue on condo AND scavenger; first to start cancels the
#          other (2026-11-29: both queues saturated, scavenger preempts long jobs)
#        FORCE=condo|scavenger|gpu slurm/submit.sh ...   to override
set -euo pipefail
DEP=()
if [ "${1:-}" = "--dep" ]; then DEP=(--dependency=afterok:$2); shift 2; fi

condo_used=$(squeue -h -q carney-gcondo2 -t R -O tres-alloc:200 | grep -o 'gres/gpu=[0-9]*' | cut -d= -f2 | paste -sd+ | bc)
condo_used=${condo_used:-0}
condo_pend=$(squeue -h -q carney-gcondo2 -t PD | wc -l)
CONDO_CAP=80

choice=${FORCE:-condo}
if [ -z "${GPUS:-}" ]; then
  if [ "${FAST:-1}" = 1 ]; then GPUS="h100|b200"; else GPUS="h100|b200|maxq"; fi
fi
if [ -z "${SGPUS:-}" ]; then
  if [ "${FAST:-1}" = 1 ]; then SGPUS="h100|h100-nvl|b200"; else SGPUS="h100|h100-nvl|b200|maxq"; fi
fi

if [ "$choice" = condo ]; then
  FLAGS=(-p gpu-he --account=carney-lkozachk-condo2 --qos=carney-gcondo2 --gres=gpu:1 --constraint="$GPUS")
elif [ "$choice" = scavenger ]; then
  FLAGS=(-p gpu-scavenger --account=gpu-scavenger --qos=gpu-scavenger --gres=gpu:1 --requeue
         --constraint="$SGPUS")
else
  FLAGS=(-p gpu --gres=gpu:2 --constraint="l40s|a6000|a40")
fi
echo "[submit] condo: ${condo_used}/${CONDO_CAP} GPUs busy, ${condo_pend} pending -> $choice" >&2
# Nodes seen failing cuInit ("CUDA driver initialization failed"); override with EXCLUDE="" to allow.
EXCLUDE=${EXCLUDE-gpu4004}
[ -n "$EXCLUDE" ] && FLAGS+=(--exclude="$EXCLUDE")
if [ "$choice" = both ]; then
  # One copy per queue under one job name; common.sh (TWIN=1) makes the first to start cancel the other.
  # Caller flags after the script's own ones override them (e.g. --gres=gpu:8, -t).
  : "${JOB_NAME:?FORCE=both needs JOB_NAME (shared by the two copies)}"
  export TWIN=1
  c=$(sbatch --parsable -J "$JOB_NAME" -p gpu-he --account=carney-lkozachk-condo2 --qos=carney-gcondo2 \
        --gres=gpu:1 --constraint="$GPUS" ${EXCLUDE:+--exclude="$EXCLUDE"} "${DEP[@]}" "$@")
  s=$(sbatch --parsable -J "$JOB_NAME" -p gpu-scavenger --account=gpu-scavenger --qos=gpu-scavenger \
        --gres=gpu:1 --requeue --constraint="$SGPUS" ${EXCLUDE:+--exclude="$EXCLUDE"} "${DEP[@]}" "$@")
  echo "$c:$s"
  exit 0
fi
sbatch --parsable "${FLAGS[@]}" "${DEP[@]}" "$@"
