"""Correctness checks on a tiny random Qwen3-MoE (CPU, float32)."""

import json

import numpy as np
import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from easyep import grade, prune, score, select

N_EXP, TOPK, LAYERS = 16, 4, 3


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=97, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         num_experts=N_EXP, num_experts_per_tok=TOPK, norm_topk_prob=True,
                         max_position_embeddings=128, decoder_sparse_step=1, mlp_only_layers=[])
    model = Qwen3MoeForCausalLM(cfg).eval()
    path = tmp_path_factory.mktemp("tiny")
    model.save_pretrained(path, max_shard_size="50KB")  # force multiple shards
    return model, path


def _fresh(path):
    return Qwen3MoeForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()


def test_patched_forward_is_exact(tiny):
    model, path = tiny
    ids = torch.randint(0, 97, (1, 20))
    with torch.no_grad():
        ref = model(ids).logits
    m2 = _fresh(path)
    rec = score.Recorder(score.find_moe_layers(m2), N_EXP, 1)
    score.attach(m2, rec)
    rec.start_demo(0)
    with torch.no_grad():
        got = m2(ids).logits
    rec.end_demo()
    torch.testing.assert_close(got, ref)
    # every token picks exactly TOPK experts at every layer
    assert np.allclose(rec.stats["freq"].sum(-1).numpy(), 20 * TOPK)
    # renormalised gates sum to 1 per token
    assert np.allclose(rec.stats["gate"].sum(-1).numpy(), 20)
    assert rec.token_sims[0].shape == (20, LAYERS)
    assert (rec.stats["easyep"] >= 0).all()


def test_score_multi_demo(tiny):
    _, path = tiny
    m = _fresh(path)
    demos = [torch.randint(0, 97, (L,)).tolist() for L in (7, 13, 5)]
    rec = score.score(m, demos)
    assert np.allclose(rec.stats["freq"].sum(-1).numpy()[:, 0], np.array([7, 13, 5]) * TOPK)


def test_prune_equals_masking(tiny, tmp_path):
    model, path = tiny
    rng = np.random.default_rng(0)
    keep = {l: sorted(rng.choice(N_EXP, 8, replace=False).tolist()) for l in range(LAYERS)}
    out = prune.prune_checkpoint(path, keep, tmp_path / "pruned", shard_gb=1e-5)
    pruned = _fresh(out)
    assert pruned.config.num_experts == 8

    # reference: original model with dropped experts' router logits set to -inf
    ref = _fresh(path)
    for l, ks in keep.items():
        gate = ref.model.layers[l].mlp.gate
        mask = torch.full((N_EXP,), float("-inf"))
        mask[ks] = 0.0
        gate.register_forward_hook(lambda mod, inp, outp, mask=mask: outp + mask)
    ids = torch.randint(0, 97, (2, 16))
    with torch.no_grad():
        torch.testing.assert_close(pruned(ids).logits, ref(ids).logits, rtol=1e-4, atol=1e-4)
    assert json.load(open(out / "easyep_keep.json")) == {str(l): v for l, v in keep.items()}


def test_select_topm_and_mix():
    s = np.array([[3.0, 1.0, 2.0, 0.0], [0.0, 5.0, 1.0, 4.0]])
    assert select.topm(s, 2) == [[0, 2], [1, 3]]
    m = select.mix([s, s * 10])
    np.testing.assert_allclose(m, 2 * s / s.sum(1, keepdims=True))


def test_grading():
    assert grade.grade_math("<think>blah</think> so \\boxed{033}", "33")
    assert not grade.grade_math("<think>never finished \\boxed{33}", "33")
    assert grade.grade_math("<think>x</think>\\boxed{\\frac{1}{2}}", "\\frac{1}{2}")
    assert grade.grade_math("<think>x</think>\\boxed{0.5}", "\\frac{1}{2}")
    assert grade.grade_mcq("<think>x</think> The answer is \\boxed{C}", "C")
    assert grade.grade_mcq("<think>x</think> \\boxed{\\text{(B)}}", "B")
    assert not grade.grade_mcq("<think>x</think> \\boxed{A}", "C")
