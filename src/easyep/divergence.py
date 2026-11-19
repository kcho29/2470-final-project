"""Per-token divergence between pruned / reduced-top-k configs and the full model (teacher-forced).

Hypotheses (Notion "Phase 2"):
  H1  a domain-pruned expert subset (optionally with fewer active experts per token) is a good *self-speculative
      drafter* for the full model in-domain: speculative-sampling acceptance  alpha = 1 - TV(p_full, q_draft).
  H2  per-token divergence to the full model predicts downstream accuracy, so it can replace 10-18h generation
      evals and serve as a pruning objective.

Every config is simulated inside ONE full model: dropped experts get router logit -inf. For Qwen3
(softmax -> top-k -> renormalise over top-k) this is exactly the pruned checkpoint of easyep.prune; the top-k
override reproduces num_experts_per_tok=k' (also renormalised).

Text = the full model's own sampled generations (eval/full/<bench>.jsonl, sample 0), i.e. exactly the
distribution a drafter has to match during speculative sampling. Metrics are over completion positions only:
  tv_raw, kl_raw    TV and KL(p||q) of the temperature-1 distributions
  tv_samp           TV of the distributions actually sampled from (T=0.6, top-k 20, top-p 0.95, as in eval)
                    -> expected acceptance alpha = 1 - tv_samp
  top1              argmax agreement (greedy-decoding acceptance)
"""

from __future__ import annotations

import argparse
import json
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data
from .score import find_moe_layers


def _moe_forward(self, hidden_states: torch.Tensor):
    """Qwen3MoeSparseMoeBlock.forward (transformers 4.x) with an optional expert mask and top-k override."""
    B, S, D = hidden_states.shape
    x = hidden_states.view(-1, D)
    router_logits = self.gate(x)
    mask = getattr(self, "_keep_mask", None)
    if mask is not None:
        router_logits = router_logits.masked_fill(~mask, float("-inf"))
    k = getattr(self, "_top_k", None) or self.top_k
    probs = F.softmax(router_logits, dim=1, dtype=torch.float)
    w, idx = torch.topk(probs, k, dim=-1)
    if self.norm_topk_prob:
        w = w / w.sum(dim=-1, keepdim=True)
    w = w.to(x.dtype)
    out = torch.zeros_like(x)
    for e in torch.unique(idx).tolist():
        tok, slot = torch.where(idx == e)
        out.index_add_(0, tok, (self.experts[e](x[tok]) * w[tok, slot, None]).to(x.dtype))
    return out.view(B, S, D), router_logits


def patch(model):
    layers = find_moe_layers(model)
    for l in layers:
        moe = model.model.layers[l].mlp
        moe.forward = types.MethodType(_moe_forward, moe)
    return layers


def set_config(model, layers, keep: dict[int, list[int]] | None, top_k: int | None):
    n = model.config.num_experts
    for j, l in enumerate(layers):
        moe = model.model.layers[l].mlp
        if keep is None:
            moe._keep_mask = None
        else:
            m = torch.zeros(n, dtype=torch.bool, device=moe.gate.weight.device)
            m[keep[j]] = True
            moe._keep_mask = m
        moe._top_k = top_k


def sampling_probs(logits: torch.Tensor, temp=0.6, top_k=20, top_p=0.95) -> torch.Tensor:
    """Dense [T, V] probabilities after temperature, top-k, top-p (vLLM order)."""
    v, i = torch.topk(logits.float() / temp, top_k, dim=-1)       # sorted descending
    p = F.softmax(v, dim=-1)
    cum = p.cumsum(-1)
    keep = (cum - p) < top_p                                      # smallest prefix with mass >= top_p
    p = torch.where(keep, p, torch.zeros_like(p))
    p = p / p.sum(-1, keepdim=True)
    return torch.zeros_like(logits, dtype=torch.float).scatter_(-1, i, p)


@torch.inference_mode()
def compare(lm_head, h_ref: torch.Tensor, h: torch.Tensor, chunk: int = 1024) -> dict[str, np.ndarray]:
    out = {k: [] for k in ("tv_raw", "kl_raw", "tv_samp", "top1")}
    for s in range(0, h_ref.shape[0], chunk):
        lp = F.log_softmax(lm_head(h_ref[s:s + chunk]).float(), -1)
        lq_logits = lm_head(h[s:s + chunk]).float()
        lq = F.log_softmax(lq_logits, -1)
        p, q = lp.exp(), lq.exp()
        out["tv_raw"].append(0.5 * (p - q).abs().sum(-1))
        out["kl_raw"].append((p * (lp - lq)).sum(-1))
        ps, qs = sampling_probs(lp), sampling_probs(lq_logits)
        out["tv_samp"].append(0.5 * (ps - qs).abs().sum(-1))
        out["top1"].append((lp.argmax(-1) == lq.argmax(-1)).float())
        del lp, lq, p, q, ps, qs
    return {k: torch.cat(v).cpu().numpy().astype(np.float32) for k, v in out.items()}


def build_sequences(tok, bench: str, full_dir: Path, n_seq: int | None, max_len: int, seed: int = 0):
    items = {it["id"]: it for it in data.load(bench)}
    rows = [json.loads(line) for line in open(full_dir / f"{bench}.jsonl")]
    if n_seq is not None and n_seq < len(rows):
        rows = [rows[i] for i in sorted(np.random.default_rng(seed).choice(len(rows), n_seq, replace=False))]
    seqs = []
    for r in rows:
        text = tok.apply_chat_template([{"role": "user", "content": items[r["id"]]["prompt"]}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
        p = tok(text, add_special_tokens=False).input_ids
        o = tok(r["outputs"][0], add_special_tokens=False).input_ids
        ids = (p + o)[:max_len]
        seqs.append({"id": r["id"], "ids": ids, "n_prompt": len(p), "correct": bool(r["correct"][0]),
                     "finish": r["finish_reasons"][0]})
    return seqs


def load_configs(keep_dir: Path, names: list[str], top_ks: list[int], keep_topk: list[str]):
    """names: keep-file stems ('full' = no pruning). Every config runs at the model's top-k; configs listed in
    keep_topk additionally run at each reduced top-k in top_ks (drafter candidates)."""
    cfgs = []
    for name in names:
        keep = None
        if name != "full":
            k = json.load(open(keep_dir / f"{name}.json"))["keep"]
            keep = [k[str(j)] for j in range(len(k))]
        if name != "full":
            cfgs.append((name, keep, None))
        if name in keep_topk:
            cfgs += [(f"{name}@top{t}", keep, t) for t in top_ks]
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--full-dir", required=True, help="eval dir of the full model (has <bench>.jsonl)")
    ap.add_argument("--keep-dir", required=True)
    ap.add_argument("--configs", nargs="*", default=None, help="keep-file stems; default: all in --keep-dir")
    ap.add_argument("--top-ks", nargs="*", type=int, default=[2, 4, 6])
    ap.add_argument("--topk-configs", nargs="*", default=None,
                    help="configs to also run with reduced top-k (default: full + every *_easyep_k64/k48)")
    ap.add_argument("--n-seq", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    keep_dir = Path(args.keep_dir)
    names = args.configs or sorted(p.stem for p in keep_dir.glob("*.json"))
    topk_cfgs = args.topk_configs if args.topk_configs is not None else (
        ["full"] + [n for n in names if n.endswith(("_easyep_k64", "_easyep_k48"))])
    cfgs = load_configs(keep_dir, ["full"] + names, args.top_ks, set(topk_cfgs))

    tok = AutoTokenizer.from_pretrained(args.model)
    seqs = build_sequences(tok, args.bench, Path(args.full_dir), args.n_seq, args.max_len)
    print(f"[div] {args.bench}: {len(seqs)} seqs, {sum(len(s['ids']) - s['n_prompt'] for s in seqs)} "
          f"completion tokens, {len(cfgs)} configs", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    layers = patch(model)
    dev = model.model.embed_tokens.weight.device

    res = {name: {k: [] for k in ("tv_raw", "kl_raw", "tv_samp", "top1")} for name, _, _ in cfgs}
    t0 = time.time()
    with torch.inference_mode():
        for si, s in enumerate(seqs):
            ids = torch.tensor([s["ids"]], device=dev)
            a = s["n_prompt"] - 1  # hidden state at position t predicts token t+1: score completion tokens only
            set_config(model, layers, None, None)
            h_ref = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, a:-1]
            for name, keep, k in cfgs:
                set_config(model, layers, keep, k)
                h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, a:-1]
                for m, v in compare(model.lm_head, h_ref, h).items():
                    res[name][m].append(v)
            print(f"[div] seq {si + 1}/{len(seqs)} len={len(s['ids'])} elapsed={time.time() - t0:.0f}s", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{name}/{m}": np.concatenate(v) for name, d in res.items() for m, v in d.items()}
    lens = [len(s["ids"]) - s["n_prompt"] for s in seqs]
    arrays["offsets"] = np.cumsum([0] + lens)
    meta = {"bench": args.bench, "model": args.model, "max_len": args.max_len, "configs": [c[0] for c in cfgs],
            "ids": [s["id"] for s in seqs], "correct": [s["correct"] for s in seqs],
            "finish": [s["finish"] for s in seqs]}
    np.savez_compressed(out, **arrays, meta=json.dumps(meta))
    summary = {name: {m: float(np.concatenate(v).mean()) for m, v in d.items()} for name, d in res.items()}
    json.dump({"meta": meta, "summary": summary}, open(out.with_suffix(".summary.json"), "w"), indent=1)
    print(f"[div] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
