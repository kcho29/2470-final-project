# AI Agent Playbook (for Teammates Using Claude Code, Cursor, Codex, or Antigravity)

This repository is set up to be **agent-friendly**. If you open this repo in **Claude Code**, **Cursor**, **Antigravity**, or **Codex**, your agent will automatically read [`AGENTS.md`](../AGENTS.md) and [`CLAUDE.md`](../CLAUDE.md).

This playbook gives you:
1. **Copy-paste starter prompts** to get caught up or produce verified paper/slide/code deliverables immediately.
2. **A decoder for result folder names & JSON schemas** so neither you nor your agent ever misreads an experiment tag.
3. **Strict grounding rules** so AI agents never hallucinate benchmark numbers.

---

## 1. Copy-Paste Starter Prompts for Teammates

### A. Get caught up fast (interactive briefing)
> Read `README.md`, `docs/VISUAL_GUIDE.md`, and the last 120 lines of `runs/FINDINGS.md`. Give me a 5-minute executive summary of our CS2470 project, what our main thesis is, what results are already complete across OLMoE-7B, Qwen3-30B, and Qwen3-235B, and what 3 jobs are still running on Oscar.

### B. Draft a paper section or LaTeX table (100% grounded in JSONs)
> Using ONLY verified numbers read directly from `runs/eval/`, `runs/olmoe/eval/`, `runs/q235/eval/`, `figs/results.csv`, and `runs/FINDINGS.md`, draft a publication-ready LaTeX `booktabs` table + 2-paragraph analysis for **[choose one: Section 4.1 Router Healing (H-sel) / Section 4.2 Domain GPTQ 2x2 Synergy / Section 4.3 OLMoE 2D Compression Frontier / Section 4.4 Qwen3-235B Scaling & Universal KL Law]**. Cite exact `pass@1`, model GB, truncation rates, and paired bootstrap p-values. Do not invent or estimate any numbers.

### C. Analyze `router_diag` across all 62 healed runs (CPU-only!)
> Write a quick analysis script (do not modify core `easyep` code unless needed) that scans every `easyep_heal.json` under `runs/eval/`, `runs/olmoe/eval/`, and `runs/q235/eval/`. Summarize `val_kl_before`, `val_kl_after`, `mean_weight_rel_delta`, `topk_overlap`, and routing entropy across all 3 models, and check how cleanly `val_kl_after` predicts accuracy retention.

### D. Build or customize a figure for our slides / paper
> Inspect `src/easyep/viz_cross.py` and `src/easyep/viz_slides.py`. Create a clean, high-DPI figure in `figs/` comparing **[e.g., Teacher KL vs Teacher-Free CE router healing across OLMoE-7B, Qwen3-30B, and Qwen3-235B]**. Load all numbers programmatically from `runs/`, save both `.png` and `.pdf`, and visually inspect the rendered PNG to confirm there are no overlapping labels.

### E. Check live Oscar jobs, rsync finished summaries, and update docs
> SSH into `oscar`, check `squeue -u $USER` and recent `sacct` for our active jobs (`9959861`, `9959935`, `9959936`). Rsync any newly completed `.summary.json` and `easyep_*.json` files from `/oscar/scratch/kcho29/easyep/eval/` → `runs/eval/` and `/oscar/scratch/kcho29/easyep235/eval/` → `runs/q235/eval/`. Re-run `uv run python -m easyep.viz results`, `easyep.viz_cross`, and `easyep.viz_slides`, and append the new results to `runs/FINDINGS.md`.

### F. Launch a new experiment on Oscar safely
> Read `AGENTS.md` and `slurm/eval.sbatch` first. I want to evaluate **[describe config, e.g., `science easyep k48` with 3-bit Domain GPTQ + teacher-free CE healing on `gpqa_diamond`]**. Verify whether it already exists in `runs/eval/`, check the right Slurm flags and `slurm/submit.sh` options, and give me the exact command (or submit it if I approve).

---

## 2. How to Decode Experiment Tags & Result Files

Every committed result directory lives under:
- `runs/eval/<tag>/` — **Qwen3-30B-A3B** (48 layers, 128 experts, top-8, 61.1 GB bf16)
- `runs/olmoe/eval/<tag>/` — **OLMoE-1B-7B-0125-Instruct** (16 layers, 64 experts, top-8, 13.84 GB bf16)
- `runs/q235/eval/<tag>/` — **Qwen3-235B-A22B** (94 layers, 128 experts, top-8, 470 GB bf16)

### Tag grammar
```text
<domain>_<method>_k<M>[_merge][_<quant>][_<heal>]
```
Examples:
| Tag | Meaning |
|---|---|
| `full` | Unpruned bf16 baseline |
| `math_easyep_k64` | Pruned on Math (AIME23) with EASY-EP keeping 64 experts/layer (bf16) |
| `mix_easyep_k64` | Mixed-domain pruning (Eq. 4 over math + science + medical), 64 experts/layer |
| `math_easyep_k64_q3` | Above + uniform 3-bit asymmetric RTN (group size 128) |
| `math_easyep_k64_qerrn-math-8.8` | Above + Lagrangian per-expert mixed-precision bit allocation targeting 8.8 GB |
| `math_easyep_k64_g3-math-160k` | Above + 3-bit Domain GPTQ calibrated on 160k math tokens |
| `..._heal-router-200` | + 200 steps of router-only KL distillation to full model |
| `..._heal-ce-router-200` | + 200 steps of **teacher-free** router-only next-token CE |
| `..._heal-router+attn-200` | + 200 steps of router + attention LoRA r16 healing |

### Files inside each `runs/.../eval/<tag>/` folder
| File | Key fields |
|---|---|
| `<bench>.summary.json` | `pass@1` (**already 0–100 percentage, NOT 0–1!**), `mean_tokens`, `truncated_frac` (0–1 fraction), `n_problems`, `n_samples` |
| `easyep_quant.json` | `method` (`rtn`/`gptq`), `model_gb` (exact analytic GB), per-layer quantization error `rel_err_gptq` vs `rel_err_rtn` |
| `easyep_heal.json` | `loss` (`kl`/`ce`), `val_kl_before`, `val_kl_after`, `best_step`, `router_diag` (`before`, `after`, `mean_weight_rel_delta`) |

> **Watch out for units!** `pass@1` in `*.summary.json` is stored as a **percentage (0–100)** (e.g. `82.5`), whereas `truncated_frac` is a **fraction (0–1)** (e.g. `0.025` = 2.5%).

---

## 3. Grounding & Safety Rules for AI Agents

When asking an agent to work on this repo, these rules (also enforced in `AGENTS.md` and `CLAUDE.md`) keep everything clean and reproducible:

1. **Never hallucinate numbers:** Always read `*.summary.json`, `easyep_*.json`, `figs/*.csv`, or `runs/FINDINGS.md` directly.
2. **Never break the 3 core invariants:**
   - Pruned checkpoint $\equiv$ full model with dropped experts' router logits masked to $-\infty$.
   - Quantization is fake-quant (bf16 weights after asymmetric g128 quantization) with analytic memory (`quant.model_bytes`).
   - Sampling settings (`T=0.6`, `top_p=0.95`, `top_k=20`, 32K context) and leakage-free calibration/eval splits must not be altered.
3. **Respect the two-venv split on Oscar:** `.venv` (Python 3.11, `transformers<5`) for HF scoring/pruning/GPTQ/healing/viz; `.venv-vllm` (Python 3.12, vLLM 0.32+cu129) for generation/eval. Never import vLLM in HF modules or vice versa.
4. **Always run CPU tests after code edits:** `uv run pytest tests/` (~3 seconds, 39 tests).
5. **Never commit heavy artifacts:** `*.npz`, `*.jsonl`, and `*.safetensors` are gitignored and stay on Oscar (`/oscar/scratch/$USER/easyep*`). Only commit `*.summary.json`, `easyep_*.json`, code, Slurm scripts, docs, and `figs/`.
6. **Oscar scratch reminder:** Delete `$HF_HOME/hub/models--Qwen--Qwen3-235B-A22B` (~438 GB) once the 235B continuation job (`9959861`) finishes to stay under Oscar's 512 GB soft quota!

---

## 4. Quick Reference: Local & Oscar Commands

```bash
# --- Local (CPU-only) ---
uv sync                                                    # install HF + viz + test env
uv run pytest tests/                                       # run 39 unit tests (~3s)
uv run python -m easyep.viz results --runs runs/eval --out figs/
uv run python -m easyep.viz_cross --out figs/
uv run python -m easyep.viz_slides --out figs/slides

# --- Oscar (monitoring & syncing) ---
ssh oscar 'squeue -u $USER'
rsync -av --include='*/' --include='*.summary.json' --include='easyep_*.json' --exclude='*' \
  oscar:/oscar/scratch/kcho29/easyep/eval/ runs/eval/
rsync -av --include='*/' --include='*.summary.json' --include='easyep_*.json' --exclude='*' \
  oscar:/oscar/scratch/kcho29/easyep235/eval/ runs/q235/eval/

# --- Oscar (submitting a 30B eval job via submit.sh) ---
# On Oscar in ~/easyep:
FORCE=condo GPTQ=math BITS=3 HEAL=router slurm/submit.sh \
  -J my-eval -t 6:00:00 slurm/eval.sbatch math easyep 64 aime24 aime25 hmmt25
```
