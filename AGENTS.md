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

## Status / open work (updated 2026-12-02)

* **Phase 1 (reproduction):** done for math, science, medical (`figs/methods_at_k64.png`, `figs/acc_vs_experts.png`). Code domain (`lcb_v3`) has calibration scores/SNR only (no eval harness).
* **Phase 2 (self-speculative drafting & divergence proxy):** done (`divergence.py` / `div_analysis.py`, `figs/divergence.csv`, `figs/acceptance_matrix.png`, `figs/tv_vs_accuracy_math.png`).
* **Phase 3 (frontier, domain GPTQ, router healing, H-sel, rigor controls):** complete on **Qwen3-30B-A3B** (except 2 pending bonus controls) and **OLMoE-1B-7B-0125-Instruct** — see `runs/FINDINGS.md` for full tables. Key modules:
  * `heal.py`: supports `--loss {kl,ce}` (`HEAL_LOSS=ce` in `eval.sbatch` for teacher-free CE) and logs before/after `router_diag` in `easyep_heal.json`.
  * `bench_speed.py` / `slurm/bench_speed.sbatch`: controlled same-GPU vLLM throughput benchmark (`runs/speed/*.json`).
  * `quant.py` / `gptq.py` / `divergence.py` / `eval.sbatch`: generalized across Qwen3-30B, Qwen3-235B (94 layers, `/dev/shm` → `$TMPDIR` fallback), and OLMoE-1B-7B (64 experts).
  * `viz.py`: updated `parse_tag()` for GPTQ/merge/heal/pipeline tags, plus `gptq_domains.png` and `healsel_math.png`.
* **Completed & synced — OLMoE-1B-7B (`runs/olmoe/`, 118 summaries / 62 tags):** 100% done (`9885131` + `9886421`). `k48_g3+heal` achieves **61.4% GSM8K / 18.0% MATH-500 at 2.85 GB** (4.9× smaller than 13.84 GB full 66.2/23.2, +8.9 pts over 2.85 GB RTN); confirms the universal `val_kl_after` threshold law cross-architecture.
* **In flight on Oscar (as of 2026-12-02 ~13:47 ET):**
  * **Qwen3-235B-A22B (`runs/q235/`):** Stage 3A math ($K^*=48$) is 100% done & synced (`easyep` 69.4% → **71.1% healed**, within 2.2 pts of 470 GB full 73.3%; `gating`, `gating+KL`, `gating+CE`, `frequency+KL` all **0.0%**, `val_kl_after` 0.587–0.929). Stage 3B `medical_easyep_k48` = 59.0% MedQA. `9853786` is timing out at 30h during collapsed `medical_gating_k48`; continuation **`9959861`** (`afterany:9853786`, 30h `gpu-he`) is queued with reordered `slurm/q235_all.sbatch` so `medical_easyep_k48 + heal` and Stage 3C (`math_easyep_k48_g3-math-160k + heal`) run first.
  * **Qwen3-30B-A3B controls (`gpu-he` condo, pending):** `9959935` (`e-math-k64-heal-off`, 6h) and `9959936` (`e-mix-k64-broad`, 8h).
  * **Next agent checklist:** rsync new `.summary.json` + `easyep_*.json` from `oscar:/oscar/scratch/kcho29/easyep/eval/` (30B → `runs/eval/`) and `oscar:/oscar/scratch/kcho29/easyep235/eval/` (235B → `runs/q235/eval/`), run `python -m easyep.viz results --runs runs/eval --out figs/`, and log landed results in `runs/FINDINGS.md`. Remember to delete `$HF_HOME/hub/models--Qwen--Qwen3-235B-A22B` when the 235B study ends (scratch grace period: ~18 days left as of Dec 2).
