"""GPTQ for the routed experts, calibrated on domain text (or generic text) -> fake-quant checkpoint.

Same storage format as easyep.quant (asymmetric b-bit codes, fp16 scale and b-bit zero per group of 128 consecutive
input channels, so `quant.model_bytes` is unchanged); only the *values* differ: GPTQ (Frantar et al. 2022) rounds
column by column and compensates each rounding error on the not-yet-quantized columns using the inverse Hessian of the
layer-wise loss  sum_t g_t^2 ||(W_q - W) x_t||^2  over calibration tokens t routed to the expert (g_t = routing
weight: the MoE output weights each expert's output by g_t, so this is the error the layer actually sees; --hweight
none drops it). Dequantized weights are written back as bf16 (vLLM serves them unchanged).

Sequential, as in GPTQ: hidden states of all calibration tokens are carried layer by layer; at layer l the experts'
gate/up projections are quantized from H_x = sum g^2 x x^T, then down from H_a with a = silu(gate_q x) * up_q x, and the
layer output is recomputed with the quantized experts before moving on, so later layers see earlier layers' errors.
With --keep, routing masks dropped experts (pruned == masked invariant) and only kept experts are quantized.

Calibration: --calib <easyep calibration jsonl>... (the model's own domain generations, prompt + completion) or
--calib-text wikitext2 (generic, standard GPTQ practice); --max-tokens caps the total so that domain and generic runs
see the same number of tokens.

    python -m easyep.gptq --model Qwen/Qwen3-30B-A3B --calib calib/math/aime23.jsonl --bits 3 --max-tokens 160000 \\
        [--keep keep.json | --alloc alloc.json] --out /dev/shm/ckpt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .prune import prune_checkpoint
from .quant import fake_quant, load_alloc, model_bytes, uniform_alloc
from .score import _is_ds_router, _moe_block, _num_experts, find_moe_layers, load_calibration

EPS = 1e-12


def _expert_projs(ex) -> tuple[str, str, str]:
    """Return (gate, up, down) attribute names: Qwen3/OLMoE/Qwen2Moe use gate/up/down_proj; Mixtral/PhiMoE use w1/w3/w2."""
    return ("gate_proj", "up_proj", "down_proj") if hasattr(ex, "gate_proj") else ("w1", "w3", "w2")


@torch.no_grad()
def gptq_quantize(W: torch.Tensor, H: torch.Tensor, bits: int, group: int = 128, damp: float = 0.01) -> torch.Tensor:
    """Batched GPTQ. W [E, R, C] (rows are independent outputs), H [E, C, C] = sum x x^T over the experts' inputs.
    Returns dequantized weights on the fake_quant grid (min-max asymmetric groups of `group` columns, scales stored in
    fp16; group parameters are computed from the error-compensated weights when the group is reached)."""
    E, R, C = W.shape
    assert C % group == 0, (W.shape, group)
    W0 = W
    W = W.float().clone()
    H = H.float().clone()
    idx = torch.arange(C, device=H.device)
    diag = H[:, idx, idx]
    dead = diag <= 0
    H[:, idx, idx] += dead.float()                                           # unseen input channels: identity
    H[:, idx, idx] += damp * H[:, idx, idx].mean(1, keepdim=True)
    L, info = torch.linalg.cholesky_ex(H)
    for k in range(1, 6):                                                    # raise damping where Cholesky failed
        bad = info > 0
        if not bad.any():
            break
        Hb = H[bad]
        Hb[:, idx, idx] += (10 ** k) * damp * Hb[:, idx, idx].mean(1, keepdim=True)
        H[bad] = Hb
        L, info = torch.linalg.cholesky_ex(H)
    L = torch.where((info > 0)[:, None, None], torch.eye(C, device=H.device), L)  # failed ones: RTN below
    U, info2 = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)   # [E, C, C], upper Cholesky of H^-1
    bad_chol = (info > 0) | (info2 > 0) | ~torch.isfinite(U).flatten(1).all(1)
    U = torch.where(bad_chol[:, None, None], torch.eye(C, device=H.device), U)
    qmax = 2 ** bits - 1
    Q = torch.empty_like(W)
    for i1 in range(0, C, group):                                            # block size == group size
        i2 = i1 + group
        W1, U1 = W[:, :, i1:i2].clone(), U[:, i1:i2, i1:i2]
        Err = torch.empty_like(W1)
        mn, mx = W1.amin(-1, keepdim=True), W1.amax(-1, keepdim=True)
        scale = ((mx - mn) / qmax).clamp(min=1e-10).half().float()
        zero = torch.round(-mn / scale).clamp(0, qmax)
        for i in range(group):
            w = W1[:, :, i:i + 1]
            q = (torch.clamp(torch.round(w / scale) + zero, 0, qmax) - zero) * scale
            Q[:, :, i1 + i:i1 + i + 1] = q
            err = (w - q) / U1[:, i, i][:, None, None]
            W1[:, :, i:] -= err * U1[:, i:i + 1, i:]
            Err[:, :, i:i + 1] = err
        if i2 < C:
            W[:, :, i2:] -= torch.bmm(Err, U[:, i1:i2, i2:])
    bad_q = bad_chol | ~torch.isfinite(Q).flatten(1).all(1)
    for e in torch.nonzero(bad_q).flatten().tolist():                        # hopeless/overflowed Hessians: plain RTN
        Q[e] = fake_quant(W0[e].float(), bits, group)
    return Q


def calibration_sequences(args, tokenizer) -> list[list[int]]:
    seqs, total = [], 0
    if args.calib_text:
        assert args.calib_text == "wikitext2", args.calib_text
        from datasets import load_dataset
        text = "\n\n".join(t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"]
                           if t.strip())
        ids = tokenizer(text)["input_ids"]
        pool = [ids[i:i + args.seq_len] for i in range(0, len(ids) - args.seq_len, args.seq_len)]
    else:
        pool = []
        for c in args.calib:
            for r in load_calibration(c):
                pool.append((r["prompt_token_ids"] + r["output_token_ids"][0])[: args.max_len])
    for s in pool:
        if args.max_tokens and total + len(s) > args.max_tokens:
            s = s[: args.max_tokens - total]
        if len(s) < 16:
            break
        seqs.append(s)
        total += len(s)
    return seqs


class LayerRunner:
    """Runs one decoder layer on cached hidden states: attention part per sequence, MoE part on all tokens at once."""

    def __init__(self, model, mask: torch.Tensor | None, chunk: int = 32768):
        self.model, self.mask, self.chunk = model, mask, chunk
        self.top_k = model.config.num_experts_per_tok
        self.norm = getattr(model.config, "norm_topk_prob", True)

    def attn(self, layer, h: torch.Tensor) -> torch.Tensor:
        from transformers.masking_utils import create_causal_mask
        T = h.shape[1]
        cp = torch.arange(T, device=h.device)
        pos = cp[None]
        pe = self.model.model.rotary_emb(h, pos)
        mask = create_causal_mask(config=self.model.config, input_embeds=h, attention_mask=None, cache_position=cp,
                                  past_key_values=None, position_ids=pos)
        out = layer.self_attn(hidden_states=layer.input_layernorm(h), position_embeddings=pe, attention_mask=mask,
                              position_ids=pos)
        return h + (out[0] if isinstance(out, tuple) else out)

    def route(self, moe, x: torch.Tensor, l: int):
        if _is_ds_router(moe.gate):
            logits = F.linear(x.float(), moe.gate.weight.float())
            if hasattr(moe.gate, "e_score_correction_bias"):  # DeepseekV3: sigmoid + bias
                scores = logits.sigmoid()
                choice = scores + moe.gate.e_score_correction_bias.float().unsqueeze(0)
                if self.mask is not None:
                    choice = choice.masked_fill(~self.mask[l].to(choice.device), -1e9)
                idx = torch.topk(choice, self.top_k, dim=-1).indices
                w = scores.gather(1, idx)
                if self.norm:
                    w = w / (w.sum(-1, keepdim=True) + 1e-20)
                w = w * getattr(moe.gate, "routed_scaling_factor", 1.0)
                return w, idx
            # DeepseekV2: softmax
            if self.mask is not None:
                logits = logits.masked_fill(~self.mask[l].to(logits.device), float("-inf"))
            probs = F.softmax(logits, dim=-1)
            w, idx = torch.topk(probs, self.top_k, dim=-1)
            if self.norm:
                w = w / (w.sum(-1, keepdim=True) + 1e-20)
            w = w * getattr(moe.gate, "routed_scaling_factor", 1.0)
            return w, idx
        logits = moe.gate(x).float()
        if self.mask is not None:
            logits = logits.masked_fill(~self.mask[l].to(logits.device), float("-inf"))
        w, idx = torch.topk(F.softmax(logits, dim=-1), self.top_k, dim=-1)
        if self.norm:
            w = w / w.sum(-1, keepdim=True)
        return w, idx

    def chunks(self, x: torch.Tensor):
        for i in range(0, len(x), self.chunk):
            yield x[i:i + self.chunk]

    def moe(self, moe, x: torch.Tensor, l: int) -> torch.Tensor:
        out = torch.empty_like(x)
        for i in range(0, len(x), self.chunk):
            xc = x[i:i + self.chunk]
            w, idx = self.route(moe, xc, l)
            oc = torch.zeros_like(xc)
            for e in torch.unique(idx).tolist():
                tok, slot = torch.where(idx == e)
                oc.index_add_(0, tok, (moe.experts[e](xc[tok]) * w[tok, slot, None].to(xc.dtype)).to(xc.dtype))
            if hasattr(moe, "shared_expert"):
                sh = moe.shared_expert(xc)
                if hasattr(moe, "shared_expert_gate"):
                    sh = F.sigmoid(moe.shared_expert_gate(xc)) * sh
                oc = oc + sh
            elif hasattr(moe, "shared_experts") and moe.shared_experts is not None:
                oc = oc + moe.shared_experts(xc)
            out[i:i + self.chunk] = oc
        return out


def accumulate(runner, moe, x, l, experts, which: str, weighted: bool):
    """H[e] = sum_t g_t^2 z_t z_t^T with z = x (which='x') or the expert's intermediate activation (which='a')."""
    gp, up, dp = _expert_projs(moe.experts[experts[0]])
    dim = x.shape[1] if which == "x" else getattr(moe.experts[experts[0]], dp).weight.shape[1]
    pos = {e: i for i, e in enumerate(experts)}
    H = torch.zeros(len(experts), dim, dim, device=x.device, dtype=torch.float32)
    n = torch.zeros(len(experts), device=x.device)
    for xc in runner.chunks(x):
        w, idx = runner.route(moe, xc, l)
        for e in torch.unique(idx).tolist():
            if e not in pos:
                continue
            tok, slot = torch.where(idx == e)
            z = xc[tok]
            if which == "a":
                ex = moe.experts[e]
                z = F.silu(getattr(ex, gp)(z)) * getattr(ex, up)(z)
            z = z.float()
            if weighted:
                z = z * w[tok, slot, None]
            H[pos[e]] += z.T @ z
            n[pos[e]] += len(tok)
    return H, n


@torch.no_grad()
def run(model, seqs: list[list[int]], bits: dict[int, list[int]], keep: dict[int, list[int]] | None, group: int,
        damp: float, weighted: bool, log_tokens: int = 16384, expert_chunk: int = 16) -> list[dict]:
    dev = model.model.embed_tokens.weight.device
    N = _num_experts(model.config)
    mask = None
    if keep is not None:
        mask = torch.zeros(len(model.model.layers), N, dtype=torch.bool, device=dev)
        for l, ks in keep.items():
            mask[l, ks] = True
    runner = LayerRunner(model, mask)
    hs = [model.model.embed_tokens(torch.tensor([s], device=dev)) for s in seqs]
    log = []
    for l, layer in enumerate(model.model.layers):
        t0 = time.time()
        ldev = layer.input_layernorm.weight.device
        if hs[0].device != ldev:
            hs = [h.to(ldev) for h in hs]
        _, moe = _moe_block(layer)
        h1 = [runner.attn(layer, h) for h in hs]
        if moe is None:
            hs = [h + layer.mlp(layer.post_attention_layernorm(h)) for h in h1]
            continue
        x = torch.cat([layer.post_attention_layernorm(h)[0] for h in h1])          # [T_total, D]
        kept = keep[l] if keep is not None else list(range(N))
        gp, up, dp = _expert_projs(moe.experts[kept[0]])
        xs = x[:log_tokens]
        ref = runner.moe(moe, xs, l)
        orig = {e: {p: getattr(moe.experts[e], p).weight.clone() for p in (gp, up, dp)}
                for e in kept}
        by_bits: dict[int, list[int]] = {}
        for e in kept:
            if bits[l][e] < 16:
                by_bits.setdefault(bits[l][e], []).append(e)
        Hx, n = accumulate(runner, moe, x, l, kept, "x", weighted)
        pos = {e: i for i, e in enumerate(kept)}
        R = getattr(moe.experts[kept[0]], gp).weight.shape[0]
        ec_x = 1 if x.shape[1] >= 8192 else (8 if x.shape[1] >= 4096 else expert_chunk)
        for b, es in by_bits.items():                                               # gate + up share H_x (chunked to avoid OOM)
            for s0 in range(0, len(es), ec_x):
                sub = es[s0:s0 + ec_x]
                sel = torch.tensor([pos[e] for e in sub], device=ldev)
                Wgu = torch.stack([torch.cat([getattr(moe.experts[e], gp).weight, getattr(moe.experts[e], up).weight]) for e in sub])
                Q = gptq_quantize(Wgu, Hx[sel], b, group, damp)
                for i, e in enumerate(sub):
                    getattr(moe.experts[e], gp).weight.copy_(Q[i, :R])
                    getattr(moe.experts[e], up).weight.copy_(Q[i, R:])
                del Wgu, Q
        del Hx
        d_inter = getattr(moe.experts[kept[0]], dp).weight.shape[1]
        ec_a = 1 if d_inter >= 8192 else (8 if d_inter >= 4096 else expert_chunk)
        if d_inter >= 8192:                                                         # coarse experts (e.g. Mixtral 14336): 1 expert at a time
            for b, es in by_bits.items():
                for e in es:
                    Ha_e, _ = accumulate(runner, moe, x, l, [e], "a", weighted)
                    Wd = getattr(moe.experts[e], dp).weight.unsqueeze(0)
                    Q = gptq_quantize(Wd, Ha_e, b, group, damp)
                    getattr(moe.experts[e], dp).weight.copy_(Q[0])
                    del Ha_e, Wd, Q
        else:
            Ha, _ = accumulate(runner, moe, x, l, kept, "a", weighted)             # inputs of the quantized gate/up
            for b, es in by_bits.items():
                for s0 in range(0, len(es), ec_a):
                    sub = es[s0:s0 + ec_a]
                    sel = torch.tensor([pos[e] for e in sub], device=ldev)
                    Wd = torch.stack([getattr(moe.experts[e], dp).weight for e in sub])
                    Q = gptq_quantize(Wd, Ha[sel], b, group, damp)
                    for i, e in enumerate(sub):
                        getattr(moe.experts[e], dp).weight.copy_(Q[i])
                    del Wd, Q
            del Ha
        # log: relative MoE-output error of GPTQ vs plain RTN on the first log_tokens calibration tokens
        err_g = (runner.moe(moe, xs, l) - ref).float().pow(2).sum().item()
        new = {e: {p: getattr(moe.experts[e], p).weight.clone() for p in orig[e]} for e in kept}
        for e in kept:
            for p, t in orig[e].items():
                getattr(moe.experts[e], p).weight.copy_(fake_quant(t, bits[l][e], group))
        err_r = (runner.moe(moe, xs, l) - ref).float().pow(2).sum().item()
        for e in kept:
            for p, t in new[e].items():
                getattr(moe.experts[e], p).weight.copy_(t)
        del orig, new
        y2 = ref.float().pow(2).sum().item() + EPS
        hs = [h + runner.moe(moe, layer.post_attention_layernorm(h)[0], l)[None] for h in h1]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rec = {"layer": l, "rel_err_gptq": err_g / y2, "rel_err_rtn": err_r / y2,
               "tokens_per_expert_min": int(n.min().item()), "tokens_per_expert_median": int(n.median().item()),
               "seconds": round(time.time() - t0, 1)}
        log.append(rec)
        print(f"[gptq] layer {l:2d}: rel err gptq {rec['rel_err_gptq']:.4f} vs rtn {rec['rel_err_rtn']:.4f}, "
              f"tokens/expert min {rec['tokens_per_expert_min']} median {rec['tokens_per_expert_median']}, "
              f"{rec['seconds']}s", flush=True)
    return log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--calib", nargs="+", help="easyep calibration jsonl(s)")
    src.add_argument("--calib-text", choices=["wikitext2"], help="generic calibration text")
    ap.add_argument("--max-tokens", type=int, default=160000, help="total calibration tokens (0 = all)")
    ap.add_argument("--max-len", type=int, default=32768, help="truncate each calibration sequence")
    ap.add_argument("--seq-len", type=int, default=4096, help="sequence length for --calib-text")
    ap.add_argument("--keep", default=None, help="json from easyep.select (prune as well)")
    q = ap.add_mutually_exclusive_group(required=True)
    q.add_argument("--bits", type=int)
    q.add_argument("--alloc", help="per-expert bit allocation json")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--hweight", choices=["gate2", "none"], default="gate2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    keep = {int(l): v for l, v in json.load(open(args.keep))["keep"].items()} if args.keep else None
    tok = AutoTokenizer.from_pretrained(args.model) if args.calib_text else None
    seqs = calibration_sequences(args, tok)
    print(f"[gptq] {len(seqs)} calibration sequences, {sum(map(len, seqs))} tokens", flush=True)
    dtype = torch.bfloat16 if args.device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map=args.device,
                                                 attn_implementation="sdpa").eval()
    n_layers, n_exp = len(model.model.layers), _num_experts(model.config)
    moe_layers = find_moe_layers(model)
    bits, group = (load_alloc(args.alloc) if args.alloc else (uniform_alloc(args.bits, n_layers, n_exp), args.group))
    bits = {l: bits[l][:n_exp] for l in moe_layers}
    t0 = time.time()
    log = run(model, seqs, bits, keep, group, args.damp, args.hweight == "gate2")
    print(f"[gptq] quantized in {time.time() - t0:.0f}s", flush=True)

    experts = {l: _moe_block(layer)[1].experts for l, layer in enumerate(model.model.layers) if _moe_block(layer)[1] is not None}

    def fn(l, e, name, t):  # name like ".gate_proj.weight" or ".w1.weight"
        return getattr(experts[l][e], name.split(".")[1]).weight.detach().to("cpu", t.dtype)

    out = prune_checkpoint(args.model, keep, args.out, expert_fn=fn)
    gb = model_bytes(bits, keep, group, cfg=model.config) / 1e9
    meta = {"method": "gptq", "group": group, "bits": {str(l): v for l, v in bits.items()}, "model_gb": gb,
            "calib": args.calib or args.calib_text, "tokens": sum(map(len, seqs)), "damp": args.damp,
            "hweight": args.hweight, "keep": args.keep, "layers": log}
    json.dump(meta, open(Path(out) / "easyep_quant.json", "w"))
    print(f"[gptq] wrote {out}: {gb:.2f} GB (analytic)", flush=True)


if __name__ == "__main__":
    main()
