"""vLLM generation for (a) calibration responses ("Inp+Out" demos) and (b) benchmark evaluation.

Paper settings (Sec. 5.1): 32K context, temperature 0.6, top-p 0.95 (0.2 temperature for LiveCodeBench),
math averaged over 32 runs, other benchmarks 5 runs. We default to fewer runs for budget; override with --n.
top-k 20 follows Qwen3's recommended thinking-mode sampling.
"""

from __future__ import annotations

import argparse
import os
import json
import time
from pathlib import Path

import numpy as np

from . import data
from .grade import grade

DEFAULT_N = {
    "aime24": 8, "aime25": 8, "hmmt25": 8,
    "gpqa_diamond": 4, "medqa_test": 1,
    "math500": 1, "gsm8k": 1,
    "humaneval": 1, "mbpp": 1,
}


def _safe_grade(item, text):
    """A grader bug must never discard hours of generation: log it and count the sample wrong."""
    try:
        return grade(item, text)
    except Exception as e:  # noqa: BLE001
        print(f"[generate] grading error on {item['id']}: {type(e).__name__}: {e}", flush=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--benches", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default=None, help="name for this model config in result files")
    ap.add_argument("--n", type=int, default=None, help="samples per problem (default: per-benchmark table)")
    ap.add_argument("--limit", type=int, default=None, help="random subset of problems (calibration: 25)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-tokens", action="store_true", help="store token ids (needed for calibration)")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="regenerate benches that already have a summary")
    ap.add_argument("--max-num-seqs", type=int, default=None, help="vLLM concurrency cap (default: vLLM's, 1024 on B200/H100)")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    attn_backend = os.environ.get("EASYEP_ATTN", "TRITON_ATTN")
    quant_method = os.environ.get("EASYEP_QUANT", "")
    llm_kwargs = dict(model=args.model, tensor_parallel_size=args.tp, max_model_len=args.max_model_len,
                      gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=True, seed=args.seed,
                      trust_remote_code=False,
                      **({"quantization": quant_method} if quant_method else {}),
                      **({"max_num_seqs": args.max_num_seqs} if args.max_num_seqs else {}),
                      # FlashInfer needs nvcc+ninja to JIT on Blackwell (absent on Oscar); Triton works everywhere
                      # except MLA models (DeepSeek-V2/V3, Moonlight), which use EASYEP_ATTN=auto.
                      **({"attention_config": {"backend": attn_backend}} if attn_backend and attn_backend != "auto" else {}))
    # Scavenger GPUs intermittently fail cuInit inside vLLM's (spawned) EngineCore even after a clean
    # pre-check; the failure is transient, so retry engine construction a few times.
    for attempt in range(1, 4):
        try:
            llm = LLM(**llm_kwargs)
            break
        except RuntimeError as e:
            if attempt == 3:
                raise
            print(f"[generate] engine init failed (attempt {attempt}): {e}; retrying in 60s", flush=True)
            time.sleep(int(os.environ.get("EASYEP_RETRY_SLEEP", 60)))
    tok = llm.get_tokenizer()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or Path(args.model).name

    # Build every benchmark's requests up front and submit them in ONE generate call: a single
    # benchmark (e.g. 30 AIME problems x 8) can't fill a B200, and per-bench calls drain the batch
    # at each benchmark's long-tail. Benchmarks with an existing summary are skipped (requeue-safe).
    jobs = []  # (bench, items, n, start, end) slices into the flat request list
    prompts, sps = [], []
    for bench in args.benches:
        if (out_dir / f"{bench}.summary.json").exists() and not args.overwrite:
            print(f"[generate] {tag} {bench}: summary exists, skipping", flush=True)
            continue
        items = data.load(bench, n=args.limit, seed=args.seed)
        n = args.n or DEFAULT_N.get(bench, 1)
        temp = 0.2 if items[0]["kind"] == "code" and args.temperature == 0.6 else args.temperature
        s0 = len(prompts)
        for it in items:
            tpl_kw = dict(tokenize=False, add_generation_prompt=True)
            if "enable_thinking" in (getattr(tok, "chat_template", "") or ""):
                tpl_kw["enable_thinking"] = not args.no_think
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], **tpl_kw)
            ids = tok(text, add_special_tokens=False).input_ids
            prompts.append({"prompt_token_ids": ids})
            sps.append(SamplingParams(n=n, temperature=temp, top_p=args.top_p, top_k=args.top_k,
                                      max_tokens=max(1, args.max_model_len - len(ids)), seed=args.seed))
        jobs.append((bench, items, n, s0, len(prompts)))
    if not jobs:
        return
    n_seqs = sum(sp.n for sp in sps)
    print(f"[generate] {tag}: {len(prompts)} prompts / {n_seqs} sequences across "
          f"{[j[0] for j in jobs]}", flush=True)
    t0 = time.time()
    all_outs = llm.generate(prompts, sps)
    dt = time.time() - t0
    total_tokens = sum(len(c.token_ids) for o in all_outs for c in o.outputs)
    print(f"[generate] {tag}: {total_tokens} tokens in {dt:.0f}s = {total_tokens / dt:.0f} tok/s", flush=True)

    # Save raw generations first so a crash during grading/writing can't lose them.
    raw_fn = out_dir / f"_raw_{'+'.join(j[0] for j in jobs)}.jsonl"  # per-job: split evals share out_dir
    with open(raw_fn, "w") as f:
        for o in all_outs:
            f.write(json.dumps({"outputs": [c.text for c in o.outputs],
                                "finish_reasons": [c.finish_reason for c in o.outputs]}) + "\n")

    for bench, items, n, s0, s1 in jobs:
        rows, accs, lens, trunc = [], [], [], []
        for it, p, o in zip(items, prompts[s0:s1], all_outs[s0:s1]):
            texts = [c.text for c in o.outputs]
            correct = [_safe_grade(it, t) for t in texts]
            row = {**{k: it[k] for k in ("id", "domain", "kind", "answer")},
                   "outputs": texts, "finish_reasons": [c.finish_reason for c in o.outputs],
                   "num_tokens": [len(c.token_ids) for c in o.outputs], "correct": correct}
            if args.save_tokens:
                row["prompt_token_ids"] = p["prompt_token_ids"]
                row["output_token_ids"] = [list(c.token_ids) for c in o.outputs]
            rows.append(row)
            if correct[0] is not None:
                accs.append(np.mean(correct))
            lens += row["num_tokens"]
            trunc += [fr == "length" for fr in row["finish_reasons"]]

        fn = out_dir / f"{bench}.jsonl"
        with open(fn, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        # gen_seconds / tok/s are for the whole merged batch (benchmarks share the GPU concurrently).
        summary = {"tag": tag, "model": args.model, "bench": bench, "n": n, "num_problems": len(items),
                   "pass@1": float(np.mean(accs)) * 100 if accs else None,
                   "mean_tokens": float(np.mean(lens)), "truncated_frac": float(np.mean(trunc)),
                   "batch_gen_seconds": dt, "batch_output_tok_per_s": total_tokens / dt,
                   "batch_benches": [j[0] for j in jobs]}
        json.dump(summary, open(out_dir / f"{bench}.summary.json", "w"), indent=2)
        print(f"[generate] {tag} {bench}: {summary}", flush=True)

if __name__ == "__main__":
    main()
