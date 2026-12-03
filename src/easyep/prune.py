"""Write a physically pruned checkpoint by safetensors surgery (no model load, low memory).

For each MoE layer l with keep-set K_l (|K_l| = M for all l):
  * router:  model.layers.l.mlp.gate.weight  [N, D]  ->  rows K_l  [M, D]
  * experts: model.layers.l.mlp.experts.{K_l[j]}.*   ->  model.layers.l.mlp.experts.{j}.*
  * config.num_experts = M; top-k unchanged.

For Qwen3 (softmax over all experts -> top-k -> renormalise over top-k) this is exactly equivalent to
masking the dropped experts' router logits with -inf, so the pruned model routes each token to the k
best *surviving* experts. Because it is a real checkpoint, vLLM serves it natively and throughput gains
are real (paper Sec. 5.3.5).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

EXPERT_RE = re.compile(r"^(model\.layers\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.)(\d+)(\..+)$")
GATE_RE = re.compile(r"^model\.layers\.(\d+)\.(?:mlp|block_sparse_moe)\.gate\.(weight|e_score_correction_bias)$")


def resolve(model: str) -> Path:
    p = Path(model)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))


def prune_checkpoint(src: str | Path, keep: dict[int, list[int]] | None, out: str | Path, shard_gb: float = 5.0,
                     expert_fn=None):
    """keep=None keeps every expert. expert_fn(layer, orig_expert, name, tensor) -> tensor, if given, transforms each
    kept expert tensor before it is written (used by easyep.quant for fake quantization)."""
    src, out = resolve(str(src)), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    keep = keep or {}
    sizes = {len(v) for v in keep.values()}
    assert len(sizes) <= 1, "fixed per-layer ratio required (same M in every layer)"
    cfg_src = json.load(open(src / "config.json"))
    m = sizes.pop() if sizes else int(cfg_src.get("num_experts") or cfg_src.get("num_local_experts") or cfg_src["n_routed_experts"])
    remap = {l: {old: new for new, old in enumerate(sorted(ks))} for l, ks in keep.items()}
    rows = {l: sorted(ks) for l, ks in keep.items()}

    idx_path = src / "model.safetensors.index.json"
    shards = sorted(set(json.load(open(idx_path))["weight_map"].values())) if idx_path.exists() else ["model.safetensors"]

    # Router weights go to their own (last, tiny) shard, so easyep.heal rewrites only that shard and hard-links the rest.
    weight_map, buf, buf_bytes, n_out, gates = {}, {}, 0, 0, {}

    def flush():
        nonlocal buf, buf_bytes, n_out
        if not buf:
            return
        n_out += 1
        name = f"model-{n_out:05d}.safetensors"
        save_file(buf, out / name, metadata={"format": "pt"})
        weight_map.update({k: name for k in buf})
        buf, buf_bytes = {}, 0

    for shard in shards:
        with safe_open(src / shard, framework="pt") as f:
            for k in f.keys():
                me, mg = EXPERT_RE.match(k), GATE_RE.match(k)
                if me:
                    l, e = int(me.group(2)), int(me.group(3))
                    if l in remap:
                        if e not in remap[l]:
                            continue
                        k_new = f"{me.group(1)}{remap[l][e]}{me.group(4)}"
                    else:
                        k_new = k
                    t = f.get_tensor(k)
                    if expert_fn is not None:
                        t = expert_fn(l, e, me.group(4), t)
                elif mg:
                    t = f.get_tensor(k)
                    gates[k] = t[rows[int(mg.group(1))]].contiguous() if int(mg.group(1)) in rows else t
                    continue
                else:
                    k_new, t = k, f.get_tensor(k)
                buf[k_new] = t
                buf_bytes += t.numel() * t.element_size()
                if buf_bytes > shard_gb * 1e9:
                    flush()
    flush()
    buf = gates
    flush()
    # rename to the standard -of-N scheme
    total = n_out
    final_map = {}
    for i in range(1, total + 1):
        old, new = f"model-{i:05d}.safetensors", f"model-{i:05d}-of-{total:05d}.safetensors"
        (out / old).rename(out / new)
    for k, v in weight_map.items():
        i = int(v.split("-")[1].split(".")[0])
        final_map[k] = f"model-{i:05d}-of-{total:05d}.safetensors"
    json.dump({"metadata": {}, "weight_map": final_map}, open(out / "model.safetensors.index.json", "w"), indent=1)

    cfg = json.load(open(src / "config.json"))
    if "num_experts" in cfg:
        cfg["num_experts"] = m
    elif "num_local_experts" in cfg:
        cfg["num_local_experts"] = m
    elif "n_routed_experts" in cfg:
        cfg["n_routed_experts"] = m
    else:
        cfg["num_experts"] = m
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    for f in src.iterdir():
        if f.suffix in {".json", ".txt", ".model", ".jinja"} and f.name not in {"config.json", "model.safetensors.index.json"}:
            shutil.copy(f, out / f.name)
    if rows:
        json.dump({str(l): rows[l] for l in rows}, open(out / "easyep_keep.json", "w"))
    print(f"[prune] wrote {out} with {m} experts/layer")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--keep", required=True, help="json from easyep.select")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sel = json.load(open(args.keep))
    prune_checkpoint(args.model, {int(l): v for l, v in sel["keep"].items()}, args.out)


if __name__ == "__main__":
    main()
