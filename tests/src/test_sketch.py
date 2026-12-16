from __future__ import annotations

import pytest
import torch

from src.sketch import (
    COMMIT_BYTES,
    MERSENNE_PRIME,
    NONCE_BYTES,
    SketchConfig,
    _mersenne_mod,
    clear_sketch_cache,
    compute_countsketch,
    compute_countsketch_batch,
    compute_payload_commitment,
    derive_revealed_round_seed,
    estimate_cosine_and_spread,
    estimate_cosine_from_sketches,
    make_round_hash_params,
    make_round_nonce,
    screen_neighbor_sketches,
    transpose_countsketch,
    verify_payload_commitment,
    verify_sketch_match,
)


def test_sketch_config_validation_and_properties() -> None:
    default_cfg = SketchConfig()
    assert default_cfg.margin == 0.0
    assert default_cfg.verify_tol == 1e-3
    assert default_cfg.reciprocal is True
    assert default_cfg.quarantine_rounds == 10
    assert default_cfg.quarantine_streak == 4

    cfg = SketchConfig(enabled=True, rows=5, width=1024, margin=0.01, verify_tol=0.05)
    cfg.validate()
    assert cfg.sketch_elems == 5120
    assert cfg.sketch_bytes == 20480

    with pytest.raises(ValueError, match="rows"):
        SketchConfig(rows=0).validate()
    with pytest.raises(ValueError, match="power of 2"):
        SketchConfig(width=1000).validate()
    with pytest.raises(ValueError, match="width"):
        SketchConfig(width=8).validate()
    with pytest.raises(ValueError, match="margin"):
        SketchConfig(margin=-0.1).validate()
    with pytest.raises(ValueError, match="verify_tol"):
        SketchConfig(verify_tol=-0.01).validate()
    with pytest.raises(ValueError, match="quarantine_rounds"):
        SketchConfig(quarantine_rounds=-1).validate()
    with pytest.raises(ValueError, match="quarantine_streak"):
        SketchConfig(quarantine_streak=-1).validate()
    with pytest.raises(ValueError, match="chunk_size"):
        SketchConfig(chunk_size=0).validate()


def test_mersenne_mod_matches_exact_modulo() -> None:
    vals = torch.tensor(
        [
            0,
            1,
            MERSENNE_PRIME - 1,
            MERSENNE_PRIME,
            MERSENNE_PRIME + 1,
            2 * MERSENNE_PRIME,
            2 * MERSENNE_PRIME + 5,
            11_181_642 * (MERSENNE_PRIME - 1) + 12345,
            (1 << 61) - 123,
        ],
        dtype=torch.int64,
    )
    assert torch.equal(_mersenne_mod(vals), vals % MERSENNE_PRIME)


def test_countsketch_chunk_invariance_linearity_and_round_salts() -> None:
    torch.manual_seed(0)
    a = torch.randn(50_000)
    b = torch.randn(50_000)

    cfg_big_chunk = SketchConfig(enabled=True, rows=5, width=1024, seed=42, chunk_size=100_000)
    cfg_small_chunk = SketchConfig(enabled=True, rows=5, width=1024, seed=42, chunk_size=4096)

    sa_big = compute_countsketch(a, cfg_big_chunk, round_idx=0)
    sa_small = compute_countsketch(a, cfg_small_chunk, round_idx=0)
    assert sa_big.shape == (5, 1024)
    assert torch.allclose(sa_big, sa_small, atol=1e-6)

    # Linearity: CountSketch(a - b) matches CountSketch(a) - CountSketch(b).
    sb = compute_countsketch(b, cfg_big_chunk, round_idx=0)
    s_diff = compute_countsketch(a - b, cfg_big_chunk, round_idx=0)
    assert torch.allclose(s_diff, sa_big - sb, atol=1e-4)

    # Empty tensor returns exact zero sketch.
    s_empty = compute_countsketch(torch.empty(0), cfg_big_chunk, round_idx=0)
    assert torch.equal(s_empty, torch.zeros((5, 1024), dtype=torch.float32))

    # Distinct round indices yield independent hash parameters; cached calls remain exact.
    assert make_round_hash_params(5, 42, 0) != make_round_hash_params(5, 42, 1)
    clear_sketch_cache()
    sa_first = compute_countsketch(a, cfg_big_chunk, round_idx=0)
    sa_cached = compute_countsketch(a, cfg_big_chunk, round_idx=0)
    assert torch.equal(sa_first, sa_cached)
    sa_r1 = compute_countsketch(a, cfg_big_chunk, round_idx=1)
    assert not torch.allclose(sa_first, sa_r1)
    sa_r0_again = compute_countsketch(a, cfg_big_chunk, round_idx=0)
    assert torch.allclose(sa_first, sa_r0_again, atol=1e-6)


def test_estimate_cosine_verify_and_screen_modes() -> None:
    torch.manual_seed(1)
    cfg = SketchConfig(enabled=True, rows=5, width=4096, margin=0.05, verify=True, verify_tol=0.05, seed=7)
    ref = torch.randn(40_000)
    pos = ref + 0.25 * torch.randn(40_000)
    neg = -ref + 0.25 * torch.randn(40_000)
    ortho = torch.randn(40_000)
    zero = torch.zeros(40_000)

    s_ref = compute_countsketch(ref, cfg, round_idx=2)
    s_pos = compute_countsketch(pos, cfg, round_idx=2)
    s_neg = compute_countsketch(neg, cfg, round_idx=2)
    s_orth = compute_countsketch(ortho, cfg, round_idx=2)
    s_zero = compute_countsketch(zero, cfg, round_idx=2)

    assert estimate_cosine_from_sketches(s_pos, s_ref) > 0.90
    assert estimate_cosine_from_sketches(s_neg, s_ref) < -0.90
    assert abs(estimate_cosine_from_sketches(s_orth, s_ref)) < 0.15
    assert estimate_cosine_from_sketches(s_zero, s_ref) == 0.0

    # Verification: matching vector passes; swapped payload fails; zero-zero passes.
    ok_pos, err_pos = verify_sketch_match(pos, s_pos, cfg, round_idx=2)
    assert ok_pos is True and err_pos < 1e-5
    ok_spoof, err_spoof = verify_sketch_match(neg, s_pos, cfg, round_idx=2)
    assert ok_spoof is False and err_spoof > 1.0
    ok_zero, err_zero = verify_sketch_match(zero, s_zero, cfg, round_idx=2)
    assert ok_zero is True and err_zero == 0.0

    # Sender-mode screening requests aligned updates and drops opposed updates.
    req_s, scores_s = screen_neighbor_sketches(
        neighbor_ids=[1, 2],
        neighbor_sketches={1: s_pos, 2: s_neg},
        ref_sketch=s_ref,
        score_threshold=0.003,
        cfg=cfg,
    )
    assert req_s == {1: True, 2: False}
    assert scores_s[1] > 0.90 and scores_s[2] < -0.90

    # Receiver-anchored screening subtracts self_prev_sketch before cosine estimation.
    self_prev = torch.randn(40_000) * 5.0
    s_prev = compute_countsketch(self_prev, cfg, round_idx=2)
    req_rx, scores_rx = screen_neighbor_sketches(
        neighbor_ids=[1, 2],
        neighbor_sketches={1: s_prev + s_pos, 2: s_prev + s_neg},
        ref_sketch=s_ref,
        score_threshold=0.003,
        cfg=cfg,
        self_prev_sketch=s_prev,
    )
    assert req_rx == {1: True, 2: False}
    assert scores_rx[1] > 0.90 and scores_rx[2] < -0.90

    # Receiver-anchored verification catches small-delta spoofs masked by large ||self_prev||.
    ok_rx, err_rx = verify_sketch_match(
        self_prev + 0.005 * pos,
        s_prev + 0.005 * s_pos,
        cfg,
        round_idx=2,
        self_prev_sketch=s_prev,
    )
    assert ok_rx is True and err_rx < 1e-4

    bad_rx, err_bad_rx = verify_sketch_match(
        self_prev + 0.005 * neg,
        s_prev + 0.005 * s_pos,
        cfg,
        round_idx=2,
        self_prev_sketch=s_prev,
    )
    assert bad_rx is False and err_bad_rx > 1.0

    # Default FP32 tolerance (1e-3) catches small-LR spoofs masked by cross-peer drift that 0.05 would pass.
    cfg_default_tol = SketchConfig(enabled=True, rows=5, width=4096, verify=True, seed=7)
    drift = 0.2 * ortho
    small_step = 0.0005 * pos
    spoof_drift = compute_countsketch(self_prev + drift + small_step, cfg_default_tol, round_idx=2)
    mal_drift = self_prev + drift - 10.0 * small_step
    ok_loose_drift, _ = verify_sketch_match(mal_drift, spoof_drift, cfg, round_idx=2, self_prev_sketch=s_prev)
    ok_strict_drift, err_strict_drift = verify_sketch_match(
        mal_drift, spoof_drift, cfg_default_tol, round_idx=2, self_prev_sketch=s_prev
    )
    assert ok_loose_drift is True
    assert ok_strict_drift is False and 0.001 < err_strict_drift < 0.05

    # Zero-cosine random noise passes when margin=0.05 but can be dropped when margin=0.0.
    cfg_tight = SketchConfig(enabled=True, rows=5, width=4096, margin=0.0, seed=7)
    s_orth_neg = s_orth if estimate_cosine_from_sketches(s_orth, s_ref) <= 0.003 else -s_orth
    req_loose, _ = screen_neighbor_sketches([1], {1: s_orth_neg}, s_ref, score_threshold=0.003, cfg=cfg)
    req_tight, _ = screen_neighbor_sketches([1], {1: s_orth_neg}, s_ref, score_threshold=0.003, cfg=cfg_tight)
    assert req_loose == {1: True}
    assert req_tight == {1: False}


def test_v2_sketch_batch_adjoint_commit_reveal_and_adaptive_margin() -> None:
    torch.manual_seed(99)
    n = 20_000
    a = torch.randn(n)
    b = torch.randn(n)
    for fast_flag in (True, False):
        cfg = SketchConfig(enabled=True, rows=5, width=1024, seed=13, fast_hash=fast_flag)
        sa = compute_countsketch(a, cfg, round_idx=1)
        sb = compute_countsketch(b, cfg, round_idx=1)
        ba, bb = compute_countsketch_batch([a, b], cfg, round_idx=1)
        assert torch.allclose(sa, ba, atol=1e-5)
        assert torch.allclose(sb, bb, atol=1e-5)

        # Adjoint identity: <S a, u> == <a, S^T u>.
        u = torch.randn_like(sa)
        lhs = float((sa * u).sum().item())
        st_u = transpose_countsketch(u, n, cfg, round_idx=1)
        rhs = float((a * st_u).sum().item())
        assert abs(lhs - rhs) / max(abs(lhs), 1.0) < 1e-5

    # Commit-then-reveal helpers bind payload, nonce, round, and sender strictly.
    n0 = make_round_nonce()
    n1 = make_round_nonce()
    assert len(n0) == NONCE_BYTES and n0 != n1
    c0 = compute_payload_commitment(a, n0, round_idx=3, sender_id=0)
    assert len(c0) == COMMIT_BYTES
    assert verify_payload_commitment(a, n0, c0, round_idx=3, sender_id=0) is True
    a_tampered = a.clone()
    a_tampered[0] += 1e-3
    assert verify_payload_commitment(a_tampered, n0, c0, round_idx=3, sender_id=0) is False
    assert verify_payload_commitment(a, n1, c0, round_idx=3, sender_id=0) is False
    assert verify_payload_commitment(a, n0, c0, round_idx=4, sender_id=0) is False

    seed_a = derive_revealed_round_seed(42, 3, {0: n0, 1: n1})
    seed_b = derive_revealed_round_seed(42, 3, {1: n1, 0: n0})
    seed_c = derive_revealed_round_seed(42, 3, {0: n0, 1: make_round_nonce()})
    assert seed_a == seed_b and seed_a != seed_c

    # Row-IQR adaptive margin lifts borderline noisy vectors above cutoff while still dropping negative ones.
    cfg_zero = SketchConfig(enabled=True, rows=5, width=1024, margin=0.0, adaptive_margin_z=0.0, seed=5)
    cfg_adapt = SketchConfig(enabled=True, rows=5, width=1024, margin=0.0, adaptive_margin_z=1.5, seed=5)
    ref = torch.randn(n)
    s_ref = compute_countsketch(ref, cfg_zero, round_idx=0)
    neg = -ref + 0.2 * torch.randn(n)
    s_neg = compute_countsketch(neg, cfg_zero, round_idx=0)
    # Construct a sketch table whose 5 row cosines have median=-0.01 and spread=0.04 -> med + 1.5*iqr = +0.05 > 0.003.
    borderline = torch.zeros_like(s_ref)
    for r, coeff in enumerate((-0.04, -0.02, -0.01, 0.02, 0.05)):
        ortho_row = torch.randn_like(s_ref[r])
        ortho_row = ortho_row - (torch.dot(ortho_row, s_ref[r]) / (s_ref[r].norm() ** 2)) * s_ref[r]
        ortho_row = ortho_row / ortho_row.norm()
        ref_unit = s_ref[r] / s_ref[r].norm()
        borderline[r] = coeff * ref_unit + ((1.0 - coeff * coeff) ** 0.5) * ortho_row
    med_b, iqr_b = estimate_cosine_and_spread(borderline, s_ref)
    assert abs(med_b - (-0.01)) < 1e-4 and abs(iqr_b - 0.04) < 1e-4
    req_z, _ = screen_neighbor_sketches([1, 2], {1: borderline, 2: s_neg}, s_ref, 0.003, cfg_zero)
    req_a, _ = screen_neighbor_sketches([1, 2], {1: borderline, 2: s_neg}, s_ref, 0.003, cfg_adapt)
    assert req_z == {1: False, 2: False}
    assert req_a == {1: True, 2: False}

    # Analytical quant_rms_bound passes honest noisy sketch difference without widening verify_tol.
    sa_z = compute_countsketch(a, cfg_zero, round_idx=1)
    noisy_a = a + 0.02 * torch.randn_like(a)
    ok_strict, _ = verify_sketch_match(noisy_a, sa_z, cfg_zero, round_idx=1)
    ok_bounded, _ = verify_sketch_match(
        noisy_a,
        sa_z,
        cfg_zero,
        round_idx=1,
        quant_rms_bound=float(torch.linalg.vector_norm(compute_countsketch(noisy_a - a, cfg_zero, 1)).item()) * 1.1,
    )
    assert ok_strict is False
    assert ok_bounded is True


def test_round_nonce_uses_cryptographic_random_source(monkeypatch: pytest.MonkeyPatch) -> None:
    supplied = iter((bytes([7]) * NONCE_BYTES, bytes([19]) * NONCE_BYTES))
    observed_sizes: list[int] = []

    def draw(size: int) -> bytes:
        observed_sizes.append(size)
        return next(supplied)

    monkeypatch.setattr("src.sketch.secrets.token_bytes", draw)
    assert make_round_nonce() == bytes([7]) * NONCE_BYTES
    assert make_round_nonce() == bytes([19]) * NONCE_BYTES
    assert observed_sizes == [NONCE_BYTES, NONCE_BYTES]


def test_fast_hash_avalanche_eliminates_lattice_bucket_gaps() -> None:
    from src.sketch import _get_round_hash_plan

    clear_sketch_cache()
    n = 200_000
    rows, width = 5, 1024
    for round_idx in range(5):
        buckets, _ = _get_round_hash_plan(
            n, rows, width, 5042, round_idx, torch.device("cpu"), chunk_size=65_536, fast_hash=True
        )
        counts = torch.bincount(buckets.reshape(-1).to(torch.int64), minlength=rows * width)
        assert int((counts == 0).sum().item()) == 0
        assert int(counts.min().item()) > 100
        assert int(counts.max().item()) < 300
