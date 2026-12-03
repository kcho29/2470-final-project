"""Heal a compressed (pruned and/or fake-quantized) checkpoint by distilling the full model into it on domain text.

Pruning hurts more than the dropped experts' output energy predicts, plausibly because routing shifts once experts
are gone. Healing trains a small parameter set of the student to match the full (teacher) model's next-token
distribution on calibration text (the model's own responses, as for scoring):

    loss = KL(p_teacher || p_student) at T=1, averaged over the completion tokens (positions predicting
           output_token_ids[0]; prompt positions are context only), one sequence per step.

Trainable groups (`--train`, comma list):
  router   every MoE layer's router `mlp.gate.weight` [M, D], full fine-tune. Routing is softmax -> top-k ->
           renormalise (stock HF forward, `norm_topk_prob` from the config), so gradients reach a router row only
           when that expert is selected and, with renormalisation, only via the selected experts' relative logits.
  attn     LoRA (rank r, alpha = r, B = 0 at init) on q/k/v/o_proj of every layer.
  experts  LoRA on every kept expert's gate/up/down_proj.
LoRA deltas are merged into the base weights on save (W + B @ A * alpha/r, rounded to the checkpoint dtype). Trained
tensors are fp32 master copies; the forward casts them to the activation dtype, so the trained router is used
exactly as it will be saved (bf16), while LoRA is evaluated unmerged (merging adds one bf16 rounding).

WARNING (quantized students + `experts`): merging LoRA into fake-quantized expert weights moves them OFF the RTN
grid, so the saved checkpoint is no longer a b-bit model and `easyep_quant.json`'s memory figure no longer describes
it. Re-quantize the merged experts afterwards (TODO: not implemented; e.g. re-run quant.fake_quant per expert with
the same allocation). `router` and `attn` are bf16 in every config and stay exact.

Memory: the KL is computed in chunks of `--chunk` completion positions (lm_head on the final hidden state, fp32
log-softmax, backward per chunk into a detached hidden-state leaf), so full-sequence [T, 151936] logits never exist.
The student uses gradient checkpointing. The teacher never coexists with the student: its final hidden states on the
completion positions (bf16, [n, D] per sequence, ~1.7 GB for 25 x 8k tokens at D=4096) and its lm_head weight are
computed once up front, then the teacher is freed. The KL is therefore identical to a live teacher, but peak memory is
max(teacher, student), not their sum, and the teacher is run once per sequence instead of once per step.
`--teacher-cache FILE` saves/reuses them across runs (e.g. 4 heal jobs on one 235B teacher).
`--device auto` / `--teacher-device auto` shard a model over all visible GPUs (accelerate device_map).

Output `--out`: a complete HF checkpoint (same shard layout as the student; shards without changed tensors are
copied byte-for-byte), the student's config/tokenizer/easyep_*.json, and `easyep_heal.json` (args, KL, timing).
The best-validation state is saved (`--val-frac` > 0), else the final one.

    python -m easyep.heal --student DIR --teacher Qwen/Qwen3-30B-A3B --calib calib/math.jsonl \
        --train router,attn --steps 200 --lr 1e-4 --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .gptq import _expert_projs
from .prune import resolve
from .score import _is_ds_router, _moe_block, _num_experts, find_moe_layers, load_calibration

GROUPS = ("router", "attn", "experts", "scales", "norms")
ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
ALL_ATTN_PROJS = ATTN_PROJS + ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj")
EXPERT_PROJS = ("gate_proj", "up_proj", "down_proj")


# ----------------------------------------------------------------------------- trainable modules

class MasterLinear(nn.Module):
    """Bias-free linear whose weight is an fp32 master copy, cast to the input dtype in the forward (so a bf16 model
    computes exactly as with the rounded weight). Parameter name `weight` keeps the checkpoint key unchanged."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        assert base.bias is None
        self.weight = nn.Parameter(base.weight.detach().float().clone())
        self.out_dtype = base.weight.dtype

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))

    def merged(self) -> torch.Tensor:
        return self.weight.detach().to(self.out_dtype)


class MasterParamRouter(nn.Module):
    """Wrap DeepseekV2MoEGate / DeepseekV3TopkRouter so its `weight` trains as an fp32 master copy."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.out_dtype = base.weight.dtype
        self.weight = nn.Parameter(base.weight.detach().float().clone())

    def forward(self, hidden_states: torch.Tensor):
        old_w = self.base.weight
        self.base._parameters["weight"] = self.weight.to(self.out_dtype)
        try:
            return self.base(hidden_states)
        finally:
            self.base._parameters["weight"] = old_w

    def merged(self) -> torch.Tensor:
        return self.weight.detach().to(self.out_dtype)


class LoRALinear(nn.Module):
    """y = base(x) + (x A^T) B^T * alpha/r, base frozen; A, B fp32 masters (A kaiming-uniform, B = 0)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        self.base = base
        self.scale = (alpha if alpha is not None else rank) / rank
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scale

    def merged(self) -> torch.Tensor:
        w = self.base.weight
        return (w.float() + (self.lora_B @ self.lora_A).detach() * self.scale).to(w.dtype)


class QuantScaleLinear(nn.Module):
    """Exact bit-budget-preserving Scale-QAT wrapper for a fake-quantized expert Linear.

    Factors W [O, I] onto its b-bit g128 grid: W ~= (q_int - zero) * scale_fp16. Freezes the b-bit integer codes
    `q_minus_zero = q_int - zero` (stored as int8) and trains ONLY the fp16 per-group scales (via fp32 master + fp16
    STE). Zero extra storage bytes: every saved tensor remains strictly on an exact b-bit g128 GPTQ grid.
    """

    def __init__(self, base: nn.Linear, bits: int, group: int = 128):
        super().__init__()
        assert base.bias is None
        w = base.weight.detach()
        o, i = w.shape
        assert i % group == 0, (w.shape, group)
        self.out_features, self.in_features = o, i
        self.bits, self.group = bits, group
        self.out_dtype = w.dtype
        wf = w.float().reshape(o, i // group, group)
        mn, mx = wf.amin(-1, keepdim=True), wf.amax(-1, keepdim=True)
        qmax = (1 << bits) - 1
        scale0 = ((mx - mn) / qmax).clamp(min=1e-7).half().float()
        zero0 = torch.round(-mn / scale0).clamp(0, qmax)
        q_int = torch.round(wf / scale0 + zero0).clamp(0, qmax)
        self.register_buffer("q_minus_zero", (q_int - zero0).to(torch.int8))
        self.register_buffer("scale0", scale0)
        self.log_mult = nn.Parameter(torch.zeros_like(scale0))

    def _eff_scale(self) -> torch.Tensor:
        s = self.scale0 * torch.exp(self.log_mult.clamp(-2.0, 2.0))
        return s + (s.half().float() - s).detach()

    def forward(self, x):
        w = (self.q_minus_zero.float() * self._eff_scale()).reshape(self.out_features, self.in_features).to(x.dtype)
        return F.linear(x, w)

    def merged(self) -> torch.Tensor:
        s_fp16 = (self.scale0 * torch.exp(self.log_mult.detach().clamp(-2.0, 2.0))).half().float()
        return (self.q_minus_zero.float() * s_fp16).reshape(self.out_features, self.in_features).to(self.out_dtype)


class MasterNorm(nn.Module):
    """Wrap an RMSNorm module so its weight is trained as an fp32 master copy (zero extra storage bytes)."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.eps = getattr(base, "variance_epsilon", getattr(base, "eps", 1e-6))
        self.out_dtype = base.weight.dtype
        self.weight = nn.Parameter(base.weight.detach().float().clone())

    def forward(self, hidden_states: torch.Tensor):
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight * x).to(input_dtype)

    def merged(self) -> torch.Tensor:
        return self.weight.detach().to(self.out_dtype)


def _transfer_hf_hook(old: nn.Module, new: nn.Module) -> nn.Module:
    """If accelerate attached an AlignDevicesHook (`device_map='auto'`), move it onto the replacement module."""
    hook = getattr(old, "_hf_hook", None)
    if hook is not None:
        from accelerate.hooks import add_hook_to_module, remove_hook_from_module
        remove_hook_from_module(old)
        add_hook_to_module(new, hook)
    return new


def add_trainable(model, groups, rank: int, qmeta: dict | None = None, keep_map: dict | None = None) -> dict[str, nn.Module]:
    """Freeze `model` and swap in trainable modules. Returns {checkpoint key of the weight: module}."""
    model.requires_grad_(False)
    mods: dict[str, nn.Module] = {}
    layers = model.model.layers
    for l in find_moe_layers(model):
        attr, moe = _moe_block(layers[l])
        if "router" in groups:
            wrapped = MasterParamRouter(moe.gate) if _is_ds_router(moe.gate) else MasterLinear(moe.gate)
            moe.gate = _transfer_hf_hook(moe.gate, wrapped)
            mods[f"model.layers.{l}.{attr}.gate.weight"] = moe.gate
        if "experts" in groups:
            for j, ex in enumerate(moe.experts):
                for p in _expert_projs(ex):
                    old = getattr(ex, p)
                    setattr(ex, p, _transfer_hf_hook(old, LoRALinear(old, rank)))
                    mods[f"model.layers.{l}.{attr}.experts.{j}.{p}.weight"] = getattr(ex, p)
        if "scales" in groups:
            assert qmeta is not None, "--train scales requires a quantized student with easyep_quant.json"
            grp = int(qmeta.get("group", 128))
            l_bits = qmeta["bits"][str(l)]
            orig_ids = (keep_map[str(l)] if (keep_map and str(l) in keep_map and len(l_bits) > len(moe.experts))
                        else list(range(len(moe.experts))))
            for j, ex in enumerate(moe.experts):
                b = int(l_bits[orig_ids[j]])
                if b >= 16:
                    continue
                for p in _expert_projs(ex):
                    old = getattr(ex, p)
                    setattr(ex, p, _transfer_hf_hook(old, QuantScaleLinear(old, bits=b, group=grp)))
                    mods[f"model.layers.{l}.{attr}.experts.{j}.{p}.weight"] = getattr(ex, p)
    if "attn" in groups:
        for l, layer in enumerate(layers):
            for p in ALL_ATTN_PROJS:
                if not hasattr(layer.self_attn, p):
                    continue
                old = getattr(layer.self_attn, p)
                if not isinstance(old, nn.Linear):
                    continue
                setattr(layer.self_attn, p, _transfer_hf_hook(old, LoRALinear(old, rank)))
                mods[f"model.layers.{l}.self_attn.{p}.weight"] = getattr(layer.self_attn, p)
    if "norms" in groups:
        for l, layer in enumerate(layers):
            for nname in ("input_layernorm", "post_attention_layernorm"):
                old = getattr(layer, nname)
                setattr(layer, nname, _transfer_hf_hook(old, MasterNorm(old)))
                mods[f"model.layers.{l}.{nname}.weight"] = getattr(layer, nname)
        old_n = model.model.norm
        model.model.norm = _transfer_hf_hook(old_n, MasterNorm(old_n))
        mods["model.norm.weight"] = model.model.norm
    return mods


def trainable_params(mods):
    return [p for m in mods.values() for p in m.parameters() if p.requires_grad]


def snapshot(mods) -> list[torch.Tensor]:
    return [p.detach().cpu().clone() for p in trainable_params(mods)]


def restore(mods, state):
    with torch.no_grad():
        for p, s in zip(trainable_params(mods), state):
            p.copy_(s)


# ----------------------------------------------------------------------------- data + loss

def load_sequences(paths, max_len: int, limit: int | None = None) -> list[dict]:
    """[{id, ids, n_prompt}] from calibration jsonl(s): prompt + sample-0 output, truncated to max_len. Rows with no
    completion token left after truncation are dropped."""
    seqs = []
    for path in paths:
        for r in load_calibration(path)[:limit]:
            p, o = r["prompt_token_ids"], r["output_token_ids"][0]
            ids = (p + o)[:max_len]
            if len(ids) > len(p):
                seqs.append({"id": r.get("id"), "ids": ids, "n_prompt": len(p)})
    return seqs


def completion_span(seq) -> tuple[int, int]:
    return seq["n_prompt"] - 1, len(seq["ids"]) - 1    # position t predicts token t+1


@torch.no_grad()
def teacher_targets(teacher, seqs) -> dict:
    """The teacher's final hidden states (final norm applied) on each sequence's completion positions, on CPU, plus
    its lm_head weight: everything seq_kl needs from the teacher."""
    dev = teacher.get_input_embeddings().weight.device
    hidden = []
    for i, s in enumerate(seqs):
        lo, hi = completion_span(s)
        h = teacher.model(input_ids=torch.tensor([s["ids"]], device=dev), use_cache=False).last_hidden_state
        hidden.append(h[0, lo:hi].cpu())
        if (i + 1) % 5 == 0:
            print(f"[heal] teacher pass {i + 1}/{len(seqs)}", flush=True)
    return {"ids": [s["ids"] for s in seqs], "hidden": hidden, "lm_head": teacher.lm_head.weight.detach().cpu()}


def seq_kl(student, target, seq, chunk: int = 1024, backward: bool = False) -> tuple[float, int]:
    """Sum over completion positions of KL(p_teacher || p_student) (T=1) and the number of positions.
    `target` = (teacher hidden [n, D], teacher lm_head weight), on the student's lm_head device.
    With backward=True, also accumulates grads of (sum KL / n) into the student's trainable params."""
    th, t_head = target
    ids = torch.tensor([seq["ids"]], device=student.get_input_embeddings().weight.device)
    lo, hi = completion_span(seq)
    n = hi - lo
    assert th.shape[0] == n, (th.shape, n)
    with torch.set_grad_enabled(backward):
        sh = student.model(input_ids=ids, use_cache=False).last_hidden_state[0, lo:hi]
    leaf = sh.detach().to(th.device).requires_grad_(backward)
    total = 0.0
    for a in range(0, n, chunk):
        with torch.no_grad():
            t_lp = F.log_softmax(F.linear(th[a:a + chunk], t_head).float(), -1)
        with torch.set_grad_enabled(backward):
            s_lp = F.log_softmax(student.lm_head(leaf[a:a + chunk]).float(), -1)
            kl = (t_lp.exp() * (t_lp - s_lp)).sum()
            if backward:
                (kl / n).backward()
        total += kl.item()
        del t_lp, s_lp, kl
    if backward:
        sh.backward(leaf.grad.to(sh.device))
    return total, n


def seq_ce(student, seq, chunk: int = 1024, backward: bool = False) -> tuple[float, int]:
    """Next-token cross-entropy on the completion positions (SFT baseline: needs no teacher model)."""
    ids = torch.tensor([seq["ids"]], device=student.get_input_embeddings().weight.device)
    lo, hi = completion_span(seq)
    n = hi - lo
    odev = student.lm_head.weight.device
    tgt_ids = torch.tensor(seq["ids"][lo + 1:hi + 1], dtype=torch.long, device=odev)
    with torch.set_grad_enabled(backward):
        sh = student.model(input_ids=ids, use_cache=False).last_hidden_state[0, lo:hi]
    leaf = sh.detach().to(odev).requires_grad_(backward)
    total = 0.0
    for a in range(0, n, chunk):
        with torch.set_grad_enabled(backward):
            logits = student.lm_head(leaf[a:a + chunk]).float()
            ce = F.cross_entropy(logits, tgt_ids[a:a + chunk], reduction="sum")
            if backward:
                (ce / n).backward()
        total += ce.item()
        del logits, ce
    if backward:
        sh.backward(leaf.grad.to(sh.device))
    return total, n


def evaluate(student, targets, seqs, chunk, loss_mode: str = "kl") -> float:
    """Token-weighted mean KL (or CE) over `seqs` (nan if empty)."""
    if not seqs:
        return float("nan")
    was = student.training
    student.eval()
    tot = cnt = 0
    for s in seqs:
        k, n = seq_ce(student, s, chunk) if loss_mode == "ce" else seq_kl(student, targets(s), s, chunk)
        tot, cnt = tot + k, cnt + n
    student.train(was)
    return tot / cnt


@torch.no_grad()
def router_stats(student, seqs, prev_topk: dict[int, list[torch.Tensor]] | None = None) -> tuple[dict, dict]:
    """Measure routing entropy, expert load balance, dead experts, and (if prev_topk given) top-k agreement on `seqs`."""
    was = student.training
    student.eval()
    layers = find_moe_layers(student)
    m = _num_experts(student.config)
    top_k = student.config.num_experts_per_tok
    dev = student.get_input_embeddings().weight.device
    ent_sum = {l: 0.0 for l in layers}
    tok_cnt = {l: 0 for l in layers}
    counts = {l: torch.zeros(m, dtype=torch.long) for l in layers}
    topks: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    cur_span = [0, 0]

    def hook(l):
        def _fn(mod, inp, out):
            lo, hi = cur_span
            if isinstance(out, tuple):  # DeepseekV2/V3 router returns (topk_indices, topk_weights)
                idx = out[0][lo:hi].detach().cpu()
                w = out[1][lo:hi].detach().float()
                probs = w / (w.sum(-1, keepdim=True) + 1e-12)
                ent = -(probs * (probs.clamp_min(1e-12)).log()).sum(-1)
                ent_sum[l] += float(ent.sum().item())
                tok_cnt[l] += int(idx.shape[0])
                counts[l].index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), dtype=torch.long))
                topks[l].append(idx)
                return
            logits = out[lo:hi].float()
            probs = F.softmax(logits, dim=-1)
            ent = -(probs * (probs.clamp_min(1e-12)).log()).sum(-1)
            ent_sum[l] += float(ent.sum().item())
            tok_cnt[l] += int(logits.shape[0])
            idx = torch.topk(probs, top_k, dim=-1).indices.cpu()
            counts[l].index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), dtype=torch.long))
            topks[l].append(idx)
        return _fn

    handles = [_moe_block(student.model.layers[l])[1].gate.register_forward_hook(hook(l)) for l in layers]
    try:
        for s in seqs:
            cur_span[0], cur_span[1] = completion_span(s)
            student.model(input_ids=torch.tensor([s["ids"]], device=dev), use_cache=False)
    finally:
        for h in handles:
            h.remove()
        student.train(was)

    max_ent = math.log(max(m, 2))
    ents = [ent_sum[l] / max(tok_cnt[l], 1) / max_ent for l in layers]
    max_ratios = [float(counts[l].max().item()) / max(tok_cnt[l] * top_k / m, 1e-9) for l in layers]
    dead_fracs = [float((counts[l] == 0).float().mean().item()) for l in layers]
    out = {
        "mean_norm_entropy": float(sum(ents) / len(ents)),
        "mean_max_load_ratio": float(sum(max_ratios) / len(max_ratios)),
        "dead_expert_frac": float(sum(dead_fracs) / len(dead_fracs)),
    }
    if prev_topk is not None:
        agrees = []
        for l in layers:
            a = torch.cat(prev_topk[l], dim=0)
            b = torch.cat(topks[l], dim=0)
            # fraction of top-k expert sets shared per token
            match = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).float().mean().item()
            agrees.append(float(match))
        out["topk_overlap_before_after"] = float(sum(agrees) / len(agrees))
    return out, topks


# ----------------------------------------------------------------------------- saving

def save_checkpoint(student_dir, out, changed: dict[str, torch.Tensor]) -> list[str]:
    """Copy `student_dir` to `out`, replacing the tensors in `changed` ({key: tensor}, cast to the stored dtype).
    Shards in which nothing differs are copied byte-for-byte. Returns the keys that actually changed."""
    src, out = resolve(str(student_dir)), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    idx = src / "model.safetensors.index.json"
    shards = sorted(set(json.load(open(idx))["weight_map"].values())) if idx.exists() else ["model.safetensors"]
    diff, seen = [], set()
    for shard in shards:
        with safe_open(src / shard, framework="pt") as f:
            keys = [k for k in f.keys() if k in changed]
            new = {}
            for k in keys:
                old = f.get_tensor(k)
                t = changed[k].detach().to(device="cpu", dtype=old.dtype)
                assert t.shape == old.shape, (k, t.shape, old.shape)
                seen.add(k)
                if not torch.equal(t, old):
                    new[k] = t.contiguous()
            if new:
                tensors = {k: new.get(k, f.get_tensor(k)) for k in f.keys()}
                meta = f.metadata() or {"format": "pt"}
        if new:
            save_file(tensors, out / shard, metadata=meta)
            diff += list(new)
            del tensors
        else:
            try:    # same filesystem (e.g. both in /dev/shm): no second copy of a 100+ GB checkpoint
                os.link(src / shard, out / shard)
            except OSError:
                shutil.copy(src / shard, out / shard)
    missing = set(changed) - seen
    assert not missing, f"trained tensors not in student checkpoint: {sorted(missing)[:5]}"
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy(f, out / f.name)
    return diff


def merged_tensors(mods) -> dict[str, torch.Tensor]:
    return {k: m.merged() for k, m in mods.items()}


# ----------------------------------------------------------------------------- main

def heal(args) -> dict:
    from transformers import AutoModelForCausalLM

    groups = [g.strip() for g in args.train.split(",") if g.strip()]
    assert groups and set(groups) <= set(GROUPS), f"--train must be a comma list of {GROUPS}"
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()

    student_dir = resolve(args.student)
    qmeta = json.load(open(student_dir / "easyep_quant.json")) if (student_dir / "easyep_quant.json").exists() else None
    keep_map = json.load(open(student_dir / "easyep_keep.json")) if (student_dir / "easyep_keep.json").exists() else None
    quantized = qmeta is not None
    if quantized and "experts" in groups:
        print("[heal] WARNING: merging expert LoRA into a fake-quantized student moves its experts off the "
              "quantization grid; the saved experts are bf16, not b-bit (re-quantize afterwards; not implemented)",
              flush=True)

    seqs = load_sequences(args.calib, args.max_len, args.limit)
    order = list(range(len(seqs)))
    random.Random(args.seed).shuffle(order)
    n_val = min(len(seqs) - 1, max(1, round(args.val_frac * len(seqs)))) if args.val_frac > 0 else 0
    val = [seqs[i] for i in order[:n_val]]
    train = [seqs[i] for i in order[n_val:]]
    train_eval = train[: args.train_eval_n]
    assert train, "no training sequences"
    print(f"[heal] {len(train)} train / {len(val)} val sequences, "
          f"{sum(len(s['ids']) - s['n_prompt'] for s in train)} train completion tokens", flush=True)

    load = dict(torch_dtype=dtype, attn_implementation=args.attn, device_map=device)
    loss_mode = args.loss
    tgt = None
    if loss_mode == "kl":
        cache = Path(args.teacher_cache) if args.teacher_cache else None
        if cache and cache.exists():
            tgt = torch.load(cache, map_location="cpu")
            print(f"[heal] teacher targets from {cache}", flush=True)
        else:
            assert args.teacher, "--teacher is required for --loss kl (unless --teacher-cache exists)"
            teacher = AutoModelForCausalLM.from_pretrained(args.teacher, **{**load, "device_map": args.teacher_device or device})
            teacher.eval().requires_grad_(False)
            tgt = teacher_targets(teacher, seqs)
            del teacher
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[heal] teacher pass done in {time.time() - t0:.0f}s (teacher freed)", flush=True)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_name(f"{cache.name}.tmp{os.getpid()}")
                torch.save(tgt, tmp)
                os.replace(tmp, cache)    # atomic: a concurrent heal job never reads a half-written cache
        assert tgt["ids"] == [s["ids"] for s in seqs], "teacher cache was built from different sequences / --max-len"

    student = AutoModelForCausalLM.from_pretrained(str(student_dir), **load)
    student.config.use_cache = False
    targets = None
    if loss_mode == "kl":
        assert tgt["lm_head"].shape == student.lm_head.weight.shape
        odev = student.lm_head.weight.device
        t_head = tgt["lm_head"].to(odev, student.lm_head.weight.dtype)
        t_hidden = {id(s): h for s, h in zip(seqs, tgt["hidden"])}
        targets = lambda s: (t_hidden[id(s)].to(odev, non_blocking=True), t_head)  # noqa: E731
    _, layer0 = _moe_block(student.model.layers[find_moe_layers(student)[0]])
    # accelerate's device_map="auto" wraps .forward via _hf_hook (saving stock method in _old_forward);
    # only reject easyep.score's non-differentiable MoE forward patch.
    raw_fwd = getattr(layer0, "_old_forward", layer0.forward)
    assert getattr(raw_fwd, "__func__", raw_fwd) is type(layer0).forward, \
        "MoE forward is patched; healing needs the stock (differentiable) one"
    print(f"[heal] student: {_num_experts(student.config)} experts/layer, top-{student.config.num_experts_per_tok}, "
          f"norm_topk_prob={getattr(layer0, 'norm_topk_prob', True)} (config: {getattr(student.config, 'norm_topk_prob', True)}); "
          f"loss={loss_mode}; loaded in {time.time() - t0:.0f}s", flush=True)

    mods = add_trainable(student, groups, args.lora_rank, qmeta=qmeta, keep_map=keep_map)
    params = trainable_params(mods)
    n_params = sum(p.numel() for p in params)
    print(f"[heal] training {groups}: {len(mods)} tensors, {n_params / 1e6:.2f}M params", flush=True)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.train()

    diag_seqs = val or train_eval[:4]
    router_before = router_w0 = topk0 = None
    if "router" in groups and diag_seqs:
        router_w0 = {k: m.weight.detach().cpu().clone() for k, m in mods.items() if k.endswith(".gate.weight")}
        router_before, topk0 = router_stats(student, diag_seqs)

    t1 = time.time()
    hist = []
    metric = "KL" if loss_mode == "kl" else "CE"
    eval_loss = lambda s: evaluate(student, targets, s, args.chunk, loss_mode)  # noqa: E731
    train0, val0 = eval_loss(train_eval), eval_loss(val)
    print(f"[heal] before: train {metric} {train0:.4f}  val {metric} {val0:.4f}", flush=True)
    best_val, best_step, best_state = val0, 0, snapshot(mods) if val else None
    hist.append({"step": 0, "val_kl": val0})

    if args.steps > 0:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
        warm = min(args.warmup, args.steps)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else
                                                  0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))
        run, run_n = 0.0, 0
        for step in range(1, args.steps + 1):
            if (step - 1) % len(train) == 0:
                random.shuffle(train)
            s = train[(step - 1) % len(train)]
            opt.zero_grad(set_to_none=True)
            k, n = (seq_ce(student, s, args.chunk, backward=True) if loss_mode == "ce"
                    else seq_kl(student, targets(s), s, args.chunk, backward=True))
            gn = torch.nn.utils.clip_grad_norm_(params, args.clip).item()
            opt.step()
            sched.step()
            run, run_n = run + k, run_n + n
            if step % args.log_every == 0:
                print(f"[heal] step {step}/{args.steps} train {metric} {run / run_n:.4f} grad_norm {gn:.3g} "
                      f"lr {sched.get_last_lr()[0]:.2e} elapsed {time.time() - t1:.0f}s", flush=True)
                hist.append({"step": step, "train_kl_running": run / run_n})
                run, run_n = 0.0, 0
            if val and (step % args.eval_every == 0 or step == args.steps):
                v = eval_loss(val)
                hist.append({"step": step, "val_kl": v})
                print(f"[heal] step {step} val {metric} {v:.4f} (best {min(v, best_val):.4f})", flush=True)
                if v < best_val:
                    best_val, best_step, best_state = v, step, snapshot(mods)
        if val:
            restore(mods, best_state)
        else:
            best_step = args.steps
    t_train = time.time() - t1
    train1 = eval_loss(train_eval) if args.steps > 0 else train0
    val1 = best_val if val else val0
    print(f"[heal] after (step {best_step}): train {metric} {train1:.4f}  val {metric} {val1:.4f}", flush=True)

    router_diag = None
    if router_before is not None:
        router_after, _ = router_stats(student, diag_seqs, prev_topk=topk0)
        rel_deltas = [float((mods[k].weight.detach().cpu() - w0).norm().item() / max(w0.norm().item(), 1e-12))
                      for k, w0 in router_w0.items()]
        router_diag = {
            "before": router_before,
            "after": router_after,
            "mean_weight_rel_delta": float(sum(rel_deltas) / len(rel_deltas)),
            "max_weight_rel_delta": float(max(rel_deltas)),
        }
        print(f"[heal] router diag: ent {router_before['mean_norm_entropy']:.3f}->{router_after['mean_norm_entropy']:.3f} "
              f"max_load {router_before['mean_max_load_ratio']:.2f}->{router_after['mean_max_load_ratio']:.2f} "
              f"topk_overlap {router_after['topk_overlap_before_after']:.3f} "
              f"dW/W {router_diag['mean_weight_rel_delta']:.4f}", flush=True)

    t2 = time.time()
    changed = save_checkpoint(student_dir, args.out, merged_tensors(mods))
    summary = {"args": vars(args), "loss": loss_mode, "groups": groups, "n_params": n_params, "n_train": len(train),
               "n_val": len(val), "n_train_eval": len(train_eval),
               "train_kl_before": train0, "train_kl_after": train1, "val_kl_before": val0, "val_kl_after": val1,
               "train_loss_before": train0, "train_loss_after": train1, "val_loss_before": val0, "val_loss_after": val1,
               "best_step": best_step, "steps": args.steps, "n_changed_tensors": len(changed),
               "quantized_student": quantized, "experts_off_quant_grid": quantized and "experts" in groups,
               "router_diag": router_diag, "history": hist,
               "time_s": {"load": t1 - t0, "train": t_train, "save": time.time() - t2, "total": time.time() - t0}}
    clean = lambda v: None if isinstance(v, float) and math.isnan(v) else v  # noqa: E731
    summary = {k: clean(v) for k, v in summary.items()}
    json.dump(summary, open(Path(args.out) / "easyep_heal.json", "w"), indent=1)
    print(f"[heal] wrote {args.out} ({len(changed)} tensors changed)", flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, help="compressed checkpoint dir (easyep.prune / easyep.quant)")
    ap.add_argument("--teacher", default=None, help="full model (HF id or dir; not needed for --loss ce)")
    ap.add_argument("--calib", nargs="+", required=True, help="calibration jsonl(s) with prompt/output token ids")
    ap.add_argument("--loss", default="kl", choices=["kl", "ce"],
                    help="kl = KL(teacher||student) distillation; ce = next-token cross-entropy SFT (no teacher)")
    ap.add_argument("--train", default="router", help="comma list of: router, attn, experts, scales, norms")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--weight-decay", type=float, default=0.0, help="keep 0: decay would shrink router logits")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=None, help="use the first N rows of each calibration file")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--train-eval-n", type=int, default=32, help="train sequences for the before/after train KL")
    ap.add_argument("--chunk", type=int, default=1024, help="positions per lm_head/KL chunk")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="student device; 'auto' shards over all visible GPUs")
    ap.add_argument("--teacher-device", default=None,
                    help="teacher device for the up-front teacher pass (default: --device; 'auto' shards it)")
    ap.add_argument("--teacher-cache", default=None,
                    help="file with the teacher's hidden states + lm_head; built if missing, reused if present")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--attn", default="sdpa", help="attn_implementation")
    ap.add_argument("--out", required=True)
    return heal(ap.parse_args(argv))


if __name__ == "__main__":
    main()
