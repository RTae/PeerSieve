from __future__ import annotations

import pytest
import torch

from src.attacks import (
    AttackConfig,
    apply_round_attack,
    craft_nullspace_collision,
    is_sketch_spoof_attack,
    label_flip_mode_for_attack,
    spoof_sketch_vector,
)
from src.sketch import SketchConfig, compute_countsketch, verify_sketch_match


def test_attack_config_validation_and_helpers() -> None:
    for name in ("none", "label_flip", "label_flip_all", "model_poison", "random_noise", "sketch_spoof"):
        AttackConfig(name=name).validate()

    with pytest.raises(ValueError, match="Unknown attack"):
        AttackConfig(name="backdoor").validate()

    assert is_sketch_spoof_attack("sketch_spoof") is True
    assert is_sketch_spoof_attack("model_poison") is False

    assert label_flip_mode_for_attack("label_flip") == "pair_0_1"
    assert label_flip_mode_for_attack("label_flip_all") == "all_classes"
    assert label_flip_mode_for_attack("random_noise") is None


def test_apply_round_attack_model_poison() -> None:
    prev = [torch.ones(4) for _ in range(4)]
    updates = [
        torch.tensor([0.1, -0.1, 0.2, 0.0]),
        torch.tensor([0.3, -0.3, 0.0, 0.2]),
        torch.zeros(4),
        torch.zeros(4),
    ]
    posts = [prev[i] + updates[i] for i in range(4)]
    gen = torch.Generator().manual_seed(0)

    apply_round_attack(
        AttackConfig(name="model_poison", poison_lambda=10.0),
        byzantine_ids={2, 3},
        benign_ids=[0, 1],
        prev_models=prev,
        post_models=posts,
        updates=updates,
        generator=gen,
    )
    avg_ben = 0.5 * (updates[0] + updates[1])
    assert torch.allclose(updates[2], -10.0 * avg_ben)
    assert torch.allclose(updates[3], -10.0 * avg_ben)
    assert torch.allclose(posts[2], prev[0] + updates[2])


def test_apply_round_attack_random_noise_and_edge_cases() -> None:
    prev = [torch.full((64,), 2.0) for _ in range(3)]
    updates = [torch.zeros(64) for _ in range(3)]
    posts = [p.clone() for p in prev]

    apply_round_attack(
        AttackConfig(name="random_noise", noise_sigma=0.5),
        byzantine_ids={2},
        benign_ids=[0, 1],
        prev_models=prev,
        post_models=posts,
        updates=updates,
        generator=torch.Generator().manual_seed(7),
    )
    assert float(updates[2].norm().item()) > 0.0
    assert torch.allclose(posts[2], prev[0] + updates[2])
    assert torch.equal(updates[0], torch.zeros(64))

    # Data-poisoning and no-attack modes leave updates untouched.
    before = updates[2].clone()
    apply_round_attack(
        AttackConfig(name="label_flip"),
        byzantine_ids={2},
        benign_ids=[0, 1],
        prev_models=prev,
        post_models=posts,
        updates=updates,
        generator=torch.Generator().manual_seed(7),
    )
    assert torch.equal(updates[2], before)

    with pytest.raises(ValueError, match="zero benign peers"):
        apply_round_attack(
            AttackConfig(name="model_poison"),
            byzantine_ids={0},
            benign_ids=[],
            prev_models=prev,
            post_models=posts,
            updates=updates,
            generator=torch.Generator().manual_seed(7),
        )


def test_sketch_spoof_payload_and_spoof_sketch_vector() -> None:
    prev = [torch.full((4,), 2.0) for _ in range(3)]
    updates = [
        torch.tensor([0.2, -0.2, 0.4, 0.0]),
        torch.tensor([0.4, 0.0, 0.2, -0.2]),
        torch.zeros(4),
    ]
    posts = [prev[i] + updates[i] for i in range(3)]
    avg_upd = 0.5 * (updates[0] + updates[1])

    spoof_sender = spoof_sketch_vector(prev[0], avg_upd, delta_mode="sender")
    spoof_rx = spoof_sketch_vector(prev[0], avg_upd, delta_mode="receiver")
    assert torch.allclose(spoof_sender, avg_upd)
    assert torch.allclose(spoof_rx, prev[0] + avg_upd)

    apply_round_attack(
        AttackConfig(name="sketch_spoof", poison_lambda=10.0),
        byzantine_ids={2},
        benign_ids=[0, 1],
        prev_models=prev,
        post_models=posts,
        updates=updates,
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.allclose(updates[2], -10.0 * avg_upd)
    assert torch.allclose(posts[2], prev[0] + updates[2])


def test_adaptive_nullspace_spoof_breaks_deterministic_seed_and_fails_revealed_seed() -> None:
    torch.manual_seed(42)
    n = 40_000
    sk_cfg = SketchConfig(enabled=True, rows=5, width=1024, verify_tol=1e-3, seed=5042)
    prev = [torch.randn(n) for _ in range(3)]
    updates = [0.02 * torch.randn(n), 0.02 * torch.randn(n), torch.zeros(n)]
    posts = [prev[i] + updates[i] for i in range(3)]

    benign_prev = 0.5 * (prev[0] + prev[1])
    benign_upd = 0.5 * (updates[0] + updates[1])
    benign_post = benign_prev + benign_upd
    raw_poison = benign_prev - 10.0 * benign_upd

    forged = craft_nullspace_collision(benign_post, raw_poison, sk_cfg, round_idx=0, round_seed=sk_cfg.seed)
    poison_dir = raw_poison - benign_post
    forged_dir = forged - benign_post
    cos_retained = float(torch.dot(forged_dir, poison_dir) / (forged_dir.norm() * poison_dir.norm()))
    assert cos_retained > 0.90

    # Under deterministic seed (commit_reveal=False), forged update bypasses verify_sketch_match.
    s_ben_det = compute_countsketch(benign_post, sk_cfg, round_idx=0, round_seed=sk_cfg.seed)
    s_prev_det = compute_countsketch(prev[0], sk_cfg, round_idx=0, round_seed=sk_cfg.seed)
    ok_det, err_det = verify_sketch_match(
        forged, s_ben_det, sk_cfg, round_idx=0, self_prev_sketch=s_prev_det, round_seed=sk_cfg.seed
    )
    assert ok_det is True and err_det < 1e-3

    # Under freshly revealed round seed (commit_reveal=True), the pre-committed forgery is immediately caught.
    revealed_seed = 987654321
    s_ben_rev = compute_countsketch(benign_post, sk_cfg, round_idx=0, round_seed=revealed_seed)
    s_prev_rev = compute_countsketch(prev[0], sk_cfg, round_idx=0, round_seed=revealed_seed)
    ok_rev, err_rev = verify_sketch_match(
        forged, s_ben_rev, sk_cfg, round_idx=0, self_prev_sketch=s_prev_rev, round_seed=revealed_seed
    )
    assert ok_rev is False and err_rev > 0.1

    # apply_round_attack works for both adaptive_sketch_spoof and alie.
    apply_round_attack(
        AttackConfig(name="adaptive_sketch_spoof", poison_lambda=10.0),
        byzantine_ids={2},
        benign_ids=[0, 1],
        prev_models=prev,
        post_models=posts,
        updates=updates,
        generator=torch.Generator().manual_seed(0),
        sketch_cfg=sk_cfg,
        round_idx=0,
        delta_mode="receiver",
    )
    assert is_sketch_spoof_attack("adaptive_sketch_spoof") is True
    assert torch.allclose(posts[2], forged, atol=1e-4)

    posts_alie = [prev[i] + updates[i] for i in range(3)]
    updates_alie = [updates[0].clone(), updates[1].clone(), torch.zeros(n)]
    apply_round_attack(
        AttackConfig(name="alie", alie_z=1.5),
        byzantine_ids={2},
        benign_ids=[0, 1],
        prev_models=prev,
        post_models=posts_alie,
        updates=updates_alie,
        generator=torch.Generator().manual_seed(0),
    )
    mu = 0.5 * (updates[0] + updates[1])
    sigma = torch.stack([updates[0], updates[1]], dim=0).std(dim=0, unbiased=False)
    assert torch.allclose(updates_alie[2], mu - 1.5 * sigma)
