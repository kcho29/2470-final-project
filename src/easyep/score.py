"""Expert-importance scoring (EASY-EP Sec. 4, Eqs. 2-8) via a patched MoE forward.

For every MoE layer l, routed expert i and calibration demo n we accumulate, over the demo's tokens t
with g_{i,t} > 0 (i.e. expert i in the token's top-k):

    freq    = sum 1                      (Eq. 2, "Frequency" baseline)
    gate    = sum g                      (Eq. 2, "Gating score" baseline / ablation "w/o both")
    gnorm   = sum g * ||e||              (ablation "w/o token")
    gs      = sum g * s                  (ablation "w/o norm")
    easyep  = sum g * ||e|| * s          (Eq. 3, full EASY-EP)

with e = E_i(h) the un-weighted expert output (Eq. 7) and s = 1 - cos(h, h + h_bar) (Eq. 8).

The paper leaves ambiguous whether h in Eq. 8 is the residual stream entering the MoE sub-block or the
RMS-normed MoE input. We record both: `s` uses the residual stream (default), `s_in` the normed input,
giving the extra stats `gs_in` / `easyep_in`.

g is the gate value actually used in the forward pass, i.e. for Qwen3 the top-k softmax probabilities
renormalised over the top-k (norm_topk_prob=True).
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

STATS = ["freq", "gate", "gnorm", "gs", "easyep", "gs_in", "easyep_in"]


class Recorder:
    def __init__(self, moe_layers: list[int], n_experts: int, n_demos: int, keep_token_sims: bool = True):
        self.moe_layers = moe_layers
        self.lpos = {l: j for j, l in enumerate(moe_layers)}
        L = len(moe_layers)
        self.stats = {k: torch.zeros(n_demos, L, n_experts, dtype=torch.float64) for k in STATS}
        self.demo = 0
        self.keep_token_sims = keep_token_sims
        self.token_sims: list[np.ndarray] = []  # per demo: [T, L] float16 (residual-stream s)
        self._cur_sims: list[torch.Tensor | None] = [None] * L
        self._resid: dict[int, torch.Tensor] = {}

    def start_demo(self, n: int):
        self.demo = n
        self._cur_sims = [None] * len(self.moe_layers)

    def end_demo(self):
        if self.keep_token_sims:
            self.token_sims.append(torch.stack(self._cur_sims, dim=1).half().numpy())

    @torch.no_grad()
    def record(self, layer: int, x, resid, out, idx, w, enorm):
        """x: normed MoE input [T,D]; resid: residual stream [T,D]; out: MoE output [T,D];
        idx/w/enorm: [T,k] expert ids, gate values, expert-output L2 norms."""
        j = self.lpos[layer]
        xf, rf, of = x.float(), resid.float(), out.float()
        s = 1.0 - F.cosine_similarity(rf, rf + of, dim=-1)       # [T]
        s_in = 1.0 - F.cosine_similarity(xf, xf + of, dim=-1)    # [T]
        wf = w.float()
        flat = idx.reshape(-1)
        contrib = {
            "freq": torch.ones_like(wf),
            "gate": wf,
            "gnorm": wf * enorm,
            "gs": wf * s[:, None],
            "easyep": wf * enorm * s[:, None],
            "gs_in": wf * s_in[:, None],
            "easyep_in": wf * enorm * s_in[:, None],
        }
        n_exp = self.stats["freq"].shape[-1]
        for k, v in contrib.items():
            acc = torch.zeros(n_exp, dtype=torch.float64, device=v.device)
            acc.index_add_(0, flat, v.reshape(-1).double())
            self.stats[k][self.demo, j] += acc.cpu()
        if self.keep_token_sims:
            self._cur_sims[j] = s.cpu()


def _moe_block(layer):
    """Return (attr_name, moe_module) for Qwen3Moe/OLMoE/Qwen2Moe (`mlp`) or Mixtral/PhiMoE (`block_sparse_moe`)."""
    for name in ("mlp", "block_sparse_moe"):
        m = getattr(layer, name, None)
        if m is not None and hasattr(m, "experts") and hasattr(m, "gate"):
            return name, m
    return None, None


def _num_experts(cfg) -> int:
    return int(getattr(cfg, "num_experts", None) or getattr(cfg, "num_local_experts", None) or cfg.n_routed_experts)


def _is_ds_router(gate) -> bool:
    """DeepseekV2MoEGate / DeepseekV3TopkRouter returns (topk_indices, topk_weights) instead of raw logits."""
    return not isinstance(gate, torch.nn.Linear)


def _moe_forward(self, hidden_states: torch.Tensor):
    """Drop-in replacement for Qwen3Moe / OLMoE / Qwen2Moe / Mixtral / DeepseekV2 / DeepseekV3 MoE forward
    (transformers 4.x) that also records EASY-EP stats."""
    B, S, D = hidden_states.shape
    x = hidden_states.view(-1, D)
    ds_router = _is_ds_router(self.gate)
    if ds_router:
        idx, w = self.gate(hidden_states)
        router_logits = None
        w_cast = w.to(x.dtype)
    else:
        router_logits = self.gate(x)
        probs = F.softmax(router_logits, dim=1, dtype=torch.float)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        if getattr(self, "norm_topk_prob", True):
            w = w / w.sum(dim=-1, keepdim=True)
        w_cast = w.to(x.dtype)

    out = torch.zeros_like(x)
    enorm = torch.zeros(idx.shape, dtype=torch.float32, device=x.device)
    for e in torch.unique(idx).tolist():
        tok, slot = torch.where(idx == e)
        y = self.experts[e](x[tok])
        enorm[tok, slot] = y.float().norm(dim=-1)
        out.index_add_(0, tok, (y * w_cast[tok, slot, None]).to(x.dtype))

    if hasattr(self, "shared_expert"):
        shared_out = self.shared_expert(x)
        if hasattr(self, "shared_expert_gate"):
            shared_out = F.sigmoid(self.shared_expert_gate(x)) * shared_out
        out = out + shared_out
    elif hasattr(self, "shared_experts") and self.shared_experts is not None:
        out = out + self.shared_experts(x)

    rec: Recorder | None = getattr(self, "_easyep_recorder", None)
    if rec is not None:
        resid = rec._resid.pop(self._easyep_layer).view(-1, D)
        rec.record(self._easyep_layer, x, resid, out, idx, w, enorm)
    if ds_router:
        return out.view(B, S, D)
    return out.view(B, S, D), router_logits


def find_moe_layers(model) -> list[int]:
    layers = model.model.layers
    return [i for i, layer in enumerate(layers) if _moe_block(layer)[1] is not None]


def attach(model, rec: Recorder):
    for l in rec.moe_layers:
        layer = model.model.layers[l]
        _, moe = _moe_block(layer)
        moe._easyep_layer = l
        moe._easyep_recorder = rec
        moe.forward = types.MethodType(_moe_forward, moe)

        def pre_hook(mod, args, l=l):
            rec._resid[l] = args[0].detach()

        layer.post_attention_layernorm.register_forward_pre_hook(pre_hook)


def load_calibration(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


@torch.inference_mode()
def score(model, demos: list[list[int]], keep_token_sims=True, log_every=1) -> Recorder:
    n_experts = _num_experts(model.config)
    rec = Recorder(find_moe_layers(model), n_experts, len(demos), keep_token_sims)
    attach(model, rec)
    dev = model.model.embed_tokens.weight.device
    t0 = time.time()
    for n, ids in enumerate(demos):
        rec.start_demo(n)
        # run the decoder trunk only: skipping lm_head avoids a [T, 151k] logits tensor
        model.model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
        rec.end_demo()
        if (n + 1) % log_every == 0:
            print(f"[score] demo {n + 1}/{len(demos)} len={len(ids)} elapsed={time.time() - t0:.0f}s", flush=True)
    return rec


def save(rec: Recorder, out: str | Path, meta: dict):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v.numpy() for k, v in rec.stats.items()}
    arrays["moe_layers"] = np.array(rec.moe_layers)
    if rec.token_sims:
        arrays["token_sims"] = np.concatenate(rec.token_sims, 0)
        arrays["token_offsets"] = np.cumsum([0] + [t.shape[0] for t in rec.token_sims])
    np.savez_compressed(out, **arrays, meta=json.dumps(meta))
    print(f"[score] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", required=True, help="jsonl from easyep.generate (has prompt_token_ids/output_token_ids)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="inp+out", choices=["inp+out", "inp", "out"],
                    help="which tokens to feed (paper Table 5); default = input concatenated with model output")
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    rows = load_calibration(args.calib)
    demos = []
    for r in rows:
        p, o = r["prompt_token_ids"], r["output_token_ids"][0]
        ids = {"inp+out": p + o, "inp": p, "out": o}[args.mode]
        demos.append(ids[: args.max_len])

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype),
                                                 device_map="auto", attn_implementation="sdpa")
    model.eval()
    rec = score(model, demos)
    save(rec, args.out, {"model": args.model, "calib": str(args.calib), "mode": args.mode,
                         "ids": [r["id"] for r in rows], "lengths": [len(d) for d in demos]})


if __name__ == "__main__":
    main()
