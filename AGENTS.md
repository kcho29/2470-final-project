# Guide for AI coding agents (and humans)

Read `README.md` first for the research question, pipeline, splits and headline results, [`docs/VISUAL_GUIDE.md`](docs/VISUAL_GUIDE.md) for the full visual walkthrough, and [`docs/AGENT_PLAYBOOK.md`](docs/AGENT_PLAYBOOK.md) for tag decoding, JSON units, and copy-paste workflows. This file covers what you need to change code and run Oscar jobs safely.

## What this repo is

A from-scratch reproduction of EASY-EP (domain-specific MoE expert pruning, arXiv 2504.06792) on
**Qwen3-30B-A3B** (48 MoE layers × 128 routed experts, top-8, no shared experts), plus a phase-2 study of pruned
experts as self-speculative drafters. Python package: `src/easyep/`. Compute: Brown's Oscar cluster via Slurm.

## Two Python environments (important)

| env | python | used for | why separate |
|---|---|---|---|
| `.venv` (`uv sync`) | 3.11 | `score`, `select`, `prune`, `divergence`, `viz`, tests | scoring hooks patch the transformers **4.x** `Qwen3MoeSparseMoeBlock` (ModuleList experts); `transformers<5` is pinned |
| `.venv-vllm` (`slurm/setup_env.sh`) | 3.12 | `generate` (calibration + eval) | vLLM 0.32.0+cu129 pins its own torch/transformers; Oscar's driver is CUDA ≤ 12.9 |

`slurm/common.sh` exposes them as `$HF_PY` and `$VLLM_PY`. Do not import vLLM from HF-env modules or vice versa.

## Commands

```bash
uv sync && uv run pytest tests/                 # CPU-only, ~3 s; run after touching score/prune/select
uv run python -m easyep.viz results --runs runs/eval --out figs/     # rebuild result figures + figs/results.csv
uv run python -m easyep.div_analysis --div runs/div --runs runs/eval --out figs/   # needs runs/div/*.npz (not in git)
```

Every module is a CLI: `python -m easyep.<module> --help`.

## Data flow and file conventions (on Oscar, `$WORK=/oscar/scratch/$USER/easyep`)

```
$WORK/calib/<domain>/...           calibration generations with token ids    (generate --save-tokens)
$WORK/scores/<domain>.npz          importance stats [n_demo, L=48, N=128]     (score)
$WORK/keep/<tag>.json              per-layer kept expert indices              (select)
/dev/shm/easyep-<jobid>/<tag>/     pruned checkpoint, deleted at job end     (prune)
$WORK/eval/<tag>/<bench>.jsonl     generations + per-sample correctness       (generate)
$WORK/eval/<tag>/<bench>.summary.json   pass@1, mean_tokens, truncated_frac   ← copies committed under runs/eval/
$WORK/div/<bench>.npz              per-token divergence (phase 2)            (divergence)
$WORK/snr/<domain>.npz             per-expert quant sensitivity / functional SNR [L, N(, 3, bits)]   (snr)
$WORK/alloc/<name>.json            per-expert bit allocation                 (alloc)
$WORK/divq/<name>_<bench>.npz      divergence screen of quantized configs    (divergence --quant)
```

Tag format: `<domain>_<method>_k<M>` (e.g. `math_easyep_k64`), `mix_<method>_k64` for mixed-domain, `full` for the
unpruned model. Quantized configs append `_q<b>` (uniform RTN, e.g. `full_q4`, `math_easyep_k64_q3`) or
`_<alloc name>` (per-expert bits from `$WORK/alloc/<alloc name>.json`). Divergence configs add `@top<k>` for reduced active experts (e.g. `math_easyep_k64@top4`).

Benchmark names (`easyep/data.py`): calibration `aime23`, `gpqa_main_nodiamond`, `medqa_train`, `lcb_v3`;
eval `aime24`, `aime25`, `hmmt25`, `gpqa_diamond`, `medqa_test`; broader math `math500`, `gsm8k` (domain key `math_broad`). The domain→bench maps in `slurm/common.sh`
(`calib_bench`, `eval_benches`) must stay in sync with `data.py`.

Methods (`easyep/select.py: METHODS`): `random`, `frequency`, `gating`, `easyep`, `gnorm`, `gs`, `easyep_in`, `gs_in`.

## Invariants — don't break these

* **Quantization is fake-quant** (`quant.py`): expert weights are RTN-quantized (asymmetric, g128, fp16 scales) and
  written back as bf16, so vLLM accuracy is exact but memory is *analytic* (`quant.model_bytes`, GPTQ storage
  layout; non-expert weights always bf16). `divergence.ExpertQuantizer` applies the same function in place and
  `tests/test_tiny.py` checks the two agree.

* **Pruned checkpoint ≡ full model with dropped experts' router logits set to −∞** (top-k stays 8, renormalised
  over survivors). `tests/test_tiny.py` checks this and that the patched scoring forward is bit-exact. Both
  `prune.py` and `divergence.py` rely on it.
* **No eval leakage**: GPQA calibration uses Main *minus* Diamond; math calibrates on AIME 2023, evaluates on 2024/25 + HMMT.
* Sampling settings match the paper (T=0.6, top-p 0.95, top-k 20, 32K context). Changing them invalidates
  comparisons with every committed summary.
* `regrade.py` must be called with the same `--benches` order / `--n` / `--limit` / `--seed` as the original
  generate run, since it walks the raw file positionally.

## Oscar / Slurm gotchas (already handled — keep the fixes)

* Always submit through `slurm/submit.sh` (partition choice; `FORCE=condo|scavenger|gpu`). Scavenger jobs are
  preemptible and `--requeue`d, so job scripts must be idempotent.
* `VLLM_WORKER_MULTIPROC_METHOD=spawn`: forked vLLM EngineCore intermittently fails CUDA init.
* B200 + Triton: `TRITON_PTXAS_PATH` points at the CUDA-12.9 ptxas in the venv (bundled CUDA-13 ptxas segfaults).
* `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer would JIT-compile; no nvcc on nodes).
* Pruned checkpoints go to `/dev/shm` (scratch quota is 512 GB); `--mem=160G` accounts for tmpfs pages.
* Node `gpu4004` is excluded by default (cuInit failures).
* Eval jobs for collapsed configs take ~10–18 h because every sample runs to 32K tokens.

## What's in git vs not

Committed: code, Slurm scripts, `figs/` (PNG+PDF+CSVs), `runs/**/*.summary.json`, `runs/div/analysis/*.csv`.
Not committed (gitignored, live on Oscar): `*.npz`, `*.jsonl`, checkpoints, venvs. If you need them, ask a
teammate with Oscar access to rsync them from their `/oscar/scratch/$USER/easyep`.

`slurm/resubmit_*.sh` are dated one-off scripts kept for the record; don't treat them as the canonical workflow
(`slurm/run_all.sh` is).

## Status / open work (updated 2026-12-03)

* **Completed & synced across 6 MoE architectures / 5 labs / 4 domains (~666 summaries, 128 healed runs):**
  * **Qwen3-30B-A3B (`runs/eval/`):** Math, Science, Medical, broad math, off-domain controls, 2×2 GPTQ×Heal synergy, Goal B `errn` mixed-precision (`+1.07`, $z=3.37$), 2-bit Scale-QAT, and Python execution Coding (`humaneval`, `mbpp`).
  * **OLMoE-1B-7B (`runs/olmoe/`):** 100% done (62-config 2D grid + Scale-QAT / 2-Stage Frontier Smash).
  * **Moonlight-16B-A3B (`runs/moonlight/`):** 100% done (DeepSeek-V3 arch: sigmoid + 2 shared + MLA, Math + Code + OOD).
  * **DeepSeek-V2-Lite (`runs/dsv2lite/`):** 100% done (DeepSeek-V2 arch: unnormalized softmax + 2 shared + MLA, Math + Code + OOD + Scale-QAT).
  * **Mixtral-8x7B (`runs/mixtral/`):** 100% done (coarse 8-expert top-2, bf16 + RTN + 3b/2b GPTQ + Heal + Scale-QAT).
  * **Qwen3-235B-A22B (`runs/q235/`):** Stage 3A Math (`K*=48`: `71.1%` healed vs `73.3%` full; all 4 naive controls `0.0%`), Stage 3B Medical (`87.5%` lenient / `59.0%` strict due to 401 missing-`\` `boxed{X}` → `90.4%` healed), and **Stage 3C 3-bit Domain GPTQ + Heal (`49.51 GB`, 9.5× smaller: `71.1%` M3 — 81.7 / 75.0 / 56.7, `val_kl 0.0993 → 0.0738`)** ALL complete & synced.
  * **Real Packed INT4 Verification (`pack_gptq.py`, `runs/eval/math_easyep_k64_q4_packed/`):** `10.60 GB` on disk (vs `10.61 GB` analytic), `11.79 GiB` real vLLM GPU VRAM, AIME 2024 `77.9%` real packed vs `76.7%` fake-quant; `code_gating_k64_heal-router-200` also complete & synced (`81.7%` HE / `65.8%` MBPP).
  * **New modules:** `pack_gptq.py` (bit-exact AWQ/`MoeWNA16` real INT4 packer), `heal.py` (`QuantScaleLinear` Scale-QAT + `MasterNorm`), `grade.py` (isolated `python -I` HumanEval/MBPP grader), `viz_cross.py` (9 presentation-themed cross-model figures including `main_comparison.png`, `main_tradeoff.png`, `small_models_compression.png`), plus `docs/ARCHITECTURE_GUIDE.md` and `docs/SAMPLE_OUTPUTS.md`.
* **In flight on Oscar (as of 2026-12-03 ~20:25 ET):**
  * `10008528` (`q235-g3`, 8-GPU `gpu3201`): Stage 3C math is **100% done & synced**; currently only running optional collapsed `medical_gating_k48` control.
  * `10025905` (`q30b-pack4`, `gpu3203`): `k64_q4_packed` AIME24 done (`77.9%`), AIME25 at 90%, then `k64_g4+heal_packed`.
  * **Reminder:** Delete `$HF_HOME/hub/models--Qwen--Qwen3-235B-A22B` (~438 GB) and abandoned `/oscar/scratch/kcho29/easyep_q15moe` once `10008528` ends (scratch soft limit 512 GB).
