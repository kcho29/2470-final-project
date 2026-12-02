# CLAUDE.md — Agent Entry Point for CS2470 Domain-Aware MoE Compression

Welcome! Read these files in order to get full context before editing code, analyzing results, or running Oscar jobs:

1. **[`README.md`](README.md)** — 60-second project overview, 3-stage pipeline, headline results across 3 models (OLMoE-7B, Qwen3-30B-A3B, Qwen3-235B-A22B).
2. **[`AGENTS.md`](AGENTS.md)** — engineering invariants, two-venv architecture (`.venv` vs `.venv-vllm`), Oscar Slurm gotchas, and live job status.
3. **[`docs/VISUAL_GUIDE.md`](docs/VISUAL_GUIDE.md)** — complete research narrative with all figures, negative results, and teammate contribution menu.
4. **[`docs/AGENT_PLAYBOOK.md`](docs/AGENT_PLAYBOOK.md)** — tag decoder, JSON schema units, copy-paste teammate workflows, and rsync/Slurm recipes.
5. **[`runs/FINDINGS.md`](runs/FINDINGS.md)** — chronological lab notebook with exact paired bootstrap $p$-values.

## Critical Agent Rules (Always Follow)

- **Zero fabricated numbers:** Every metric you cite must be read directly from `runs/{eval,olmoe/eval,q235/eval}/**/*.summary.json`, `easyep_heal.json`, `easyep_quant.json`, `figs/*.csv`, or `runs/FINDINGS.md`.
- **Unit trap:** In `*.summary.json`, `pass@1` is already in **percentage (0–100)**, whereas `truncated_frac` is a **fraction (0–1)**.
- **Test after code edits:** Always run `uv run pytest tests/` (CPU-only, ~3s) after touching any file under `src/easyep/`.
- **Do not break invariants:** Never import `vllm` in `.venv` (HF) modules; keep sampling settings (`T=0.6`, `top_p=0.95`, `top_k=20`, 32K context) and leakage-free calibration/eval splits unchanged; submit Oscar jobs only via `slurm/submit.sh`.
- **Keep git clean:** Never commit `*.npz`, `*.jsonl`, `*.safetensors`, or `.DS_Store`.
