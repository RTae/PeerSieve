from __future__ import annotations

import struct

import pytest
import torch

import src.peer as peer_mod
from src.aggregators import AggregatorConfig
from src.attacks import AttackConfig
from src.models import build_model, model_to_vector
from src.peer import PeerNode, PeerPayload
from src.quant import QuantConfig, quantize_pack_4bit
from src.sketch import SketchConfig, compute_countsketch, compute_payload_commitment
from src.transport import LocalTransport


def _make_peer(peer_id: int, neighbors: list[int], is_byzantine: bool) -> PeerNode:
    torch.manual_seed(peer_id)
    model = build_model("cnn2x2")
    init_vec = model_to_vector(model)
    x_tr = torch.randn(8, 3, 32, 32)
    y_tr = torch.randint(0, 10, (8,))
    x_va = torch.randn(4, 3, 32, 32)
    y_va = torch.randint(0, 10, (4,))
    return PeerNode(
        peer_id=peer_id,
        neighbors=neighbors,
        is_byzantine=is_byzantine,
        model=model,
        init_vec=init_vec,
        x_train=x_tr,
        y_train=y_tr,
        x_val=x_va,
        y_val=y_va,
        device=torch.device("cpu"),
    )


def test_peer_payload_bytes_and_finite_check() -> None:
    vec = torch.zeros(16, dtype=torch.float32)
    payload = PeerPayload(sender_id=0, post_model=vec, update=vec)
    assert payload.payload_bytes() == 64

    peer = _make_peer(0, [1], is_byzantine=False)
    assert peer.param_count == int(peer.model_vec.numel())
    assert peer.has_finite_weights() is True
    peer.model_vec[0] = float("nan")
    assert peer.has_finite_weights() is False


def test_peer_local_step_and_decentralized_payloads() -> None:
    gen = torch.Generator().manual_seed(0)
    benign = _make_peer(0, [1], is_byzantine=False)
    step_b = benign.local_step(
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        batch_size=8,
        epochs=1,
        augment=False,
        grad_clip_norm=0.0,
        val_grad_weight_decay=False,
        train_gen=gen,
    )
    assert step_b.val_grad is not None
    assert step_b.val_grad.shape == benign.model_vec.shape
    assert torch.allclose(step_b.update, step_b.post_model - step_b.prev_model)

    byz = _make_peer(1, [0], is_byzantine=True)
    step_skip = byz.local_step(
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        batch_size=8,
        epochs=1,
        augment=False,
        grad_clip_norm=0.0,
        val_grad_weight_decay=False,
        train_gen=gen,
        skip_training=True,
    )
    assert step_skip.val_grad is None
    assert step_skip.post_model.numel() == 0

    step_m = byz.local_step(
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        batch_size=8,
        epochs=1,
        augment=False,
        grad_clip_norm=0.0,
        val_grad_weight_decay=False,
        train_gen=gen,
    )
    assert step_m.val_grad is None
    mp = byz.prepare_decentralized_payload(step_m, AttackConfig(name="model_poison", poison_lambda=5.0), gen)
    assert torch.allclose(mp.update, -5.0 * step_m.update)
    assert torch.allclose(mp.post_model, step_m.prev_model + mp.update)

    rn = byz.prepare_decentralized_payload(step_m, AttackConfig(name="random_noise", noise_sigma=0.25), gen)
    assert torch.allclose(rn.post_model, step_m.prev_model + rn.update)


def test_byzantine_peer_aggregation_drops_extreme_outliers() -> None:
    byz = _make_peer(1, [0, 2], is_byzantine=True)
    gen = torch.Generator().manual_seed(1)
    step = byz.local_step(
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        batch_size=8,
        epochs=1,
        augment=False,
        grad_clip_norm=0.0,
        val_grad_weight_decay=False,
        train_gen=gen,
    )
    near_model = step.post_model + 0.1 * step.update
    far_model = step.post_model + 1000.0 * step.update
    received = {
        0: PeerPayload(sender_id=0, post_model=near_model, update=near_model - step.prev_model),
        2: PeerPayload(sender_id=2, post_model=far_model, update=far_model - step.prev_model),
    }
    res, elapsed = byz.aggregate_received(step, received, AggregatorConfig(), attack_name="model_poison")
    assert res is None
    assert elapsed >= 0.0
    assert torch.allclose(byz.model_vec, 0.5 * (step.post_model + near_model), atol=1e-5)


def test_peer_screening_and_commitment_verification() -> None:
    peer = _make_peer(0, [1, 2, 3], is_byzantine=False)
    gen = torch.Generator().manual_seed(5)
    step = peer.local_step(
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        batch_size=8,
        epochs=1,
        augment=False,
        grad_clip_norm=0.0,
        val_grad_weight_decay=False,
        train_gen=gen,
    )
    assert step.val_grad is not None
    sketch_cfg = SketchConfig(enabled=True, rows=5, width=4096, margin=0.05, verify=True, verify_tol=0.05, seed=9)
    agg_cfg = AggregatorConfig(val_grad_sign="descent", trustgraph_delta_mode="receiver", trustgraph_score_threshold=0.0)

    # Neighbor 1 aligns with -val_grad; neighbor 2 opposes it; neighbor 3 advertises a benign sketch but sends poison.
    aligned_upd = -0.2 * step.val_grad
    opposed_upd = 0.2 * step.val_grad
    payloads = {
        1: PeerPayload(sender_id=1, post_model=step.prev_model + aligned_upd, update=aligned_upd),
        2: PeerPayload(sender_id=2, post_model=step.prev_model + opposed_upd, update=opposed_upd),
        3: PeerPayload(sender_id=3, post_model=step.prev_model + opposed_upd, update=opposed_upd),
    }
    sk_1, sk_t = peer.compute_outgoing_sketch(payloads[1], "receiver", sketch_cfg, round_idx=0)
    sk_2, _ = peer.compute_outgoing_sketch(payloads[2], "receiver", sketch_cfg, round_idx=0)
    sk_3_spoof = compute_countsketch(step.prev_model + aligned_upd, sketch_cfg, round_idx=0)
    assert sk_t >= 0.0
    nbr_sketches = {1: sk_1, 2: sk_2, 3: sk_3_spoof}

    req_map, est_scores, scr_sec = peer.screen_neighbors(step, nbr_sketches, agg_cfg, sketch_cfg, round_idx=0)
    assert scr_sec >= 0.0
    assert req_map == {1: True, 2: False, 3: True}
    assert est_scores[2] < 0.0

    # Only neighbors 1 and 3 were pulled; neighbor 3 fails commitment verification and enters quarantine.
    pulled = {j: payloads[j] for j, want in req_map.items() if want}
    res, _ = peer.aggregate_received(
        step,
        pulled,
        agg_cfg,
        attack_name="sketch_spoof",
        sketch_cfg=SketchConfig(enabled=True, rows=5, width=4096, margin=0.05, verify=True, verify_tol=0.05, quarantine_rounds=2, seed=9),
        neighbor_sketches=nbr_sketches,
        est_scores=est_scores,
        round_idx=0,
    )
    assert res is not None
    assert res.screened_out_ids == {2}
    assert res.verify_rejected_ids == {3}
    assert res.quarantined_ids == set()
    assert 1 in res.scores and 2 not in res.scores and 3 not in res.scores
    assert {1, 2, 3}.issubset(res.sketch_scores)
    assert res.neighbor_weights[1] > 0.99
    assert res.neighbor_weights[2] == 0.0
    assert res.neighbor_weights[3] == 0.0

    # Rounds 1 and 2 skip quarantined neighbor 3 automatically before cooldown expires at round 3.
    q_cfg = SketchConfig(enabled=True, rows=5, width=4096, margin=0.05, verify=True, verify_tol=0.05, quarantine_rounds=2, seed=9)
    for rnd in (1, 2):
        sk_1_r, _ = peer.compute_outgoing_sketch(payloads[1], "receiver", q_cfg, round_idx=rnd)
        sk_2_r, _ = peer.compute_outgoing_sketch(payloads[2], "receiver", q_cfg, round_idx=rnd)
        sk_3_r = compute_countsketch(step.prev_model + aligned_upd, q_cfg, round_idx=rnd)
        nbr_sketches_r = {1: sk_1_r, 2: sk_2_r, 3: sk_3_r}
        req_q, scores_q, _ = peer.screen_neighbors(step, nbr_sketches_r, agg_cfg, q_cfg, round_idx=rnd)
        assert req_q[1] is True and req_q[3] is False
        assert 3 not in scores_q
        pulled_q = {j: payloads[j] for j, want in req_q.items() if want}
        res_q, _ = peer.aggregate_received(
            step,
            pulled_q,
            agg_cfg,
            attack_name="sketch_spoof",
            sketch_cfg=q_cfg,
            neighbor_sketches=nbr_sketches_r,
            est_scores=scores_q,
            round_idx=rnd,
        )
        assert res_q is not None
        assert res_q.quarantined_ids == {3}
        assert 3 in res_q.screened_out_ids
        assert res_q.verify_rejected_ids == set()
        assert 3 not in res_q.scores

    sk_reprobe = {
        1: peer.compute_outgoing_sketch(payloads[1], "receiver", q_cfg, round_idx=3)[0],
        2: peer.compute_outgoing_sketch(payloads[2], "receiver", q_cfg, round_idx=3)[0],
        3: compute_countsketch(step.prev_model + aligned_upd, q_cfg, round_idx=3),
    }
    req_reprobe, est_reprobe, _ = peer.screen_neighbors(step, sk_reprobe, agg_cfg, q_cfg, round_idx=3)
    assert req_reprobe[3] is True
    res_r3, _ = peer.aggregate_received(
        step,
        {j: payloads[j] for j, want in req_reprobe.items() if want},
        agg_cfg,
        attack_name="sketch_spoof",
        sketch_cfg=q_cfg,
        neighbor_sketches=sk_reprobe,
        est_scores=est_reprobe,
        round_idx=3,
    )
    assert res_r3 is not None and res_r3.verify_rejected_ids == {3}
    for q_rnd in (4, 5, 6, 7):
        assert peer.build_serve_map(q_cfg, q_rnd)[3] is False
    assert peer.build_serve_map(q_cfg, 8)[3] is True

    # If a verification forger skips Stage 1 via negative cosine on probation (round 8), cooldown still doubles (4 -> 8).
    sk_r8_neg = {
        1: peer.compute_outgoing_sketch(payloads[1], "receiver", q_cfg, round_idx=8)[0],
        2: peer.compute_outgoing_sketch(payloads[2], "receiver", q_cfg, round_idx=8)[0],
        3: peer.compute_outgoing_sketch(payloads[2], "receiver", q_cfg, round_idx=8)[0],
    }
    req_r8, est_r8, _ = peer.screen_neighbors(step, sk_r8_neg, agg_cfg, q_cfg, round_idx=8)
    assert req_r8[3] is False
    res_r8, _ = peer.aggregate_received(
        step,
        {j: payloads[j] for j, want in req_r8.items() if want},
        agg_cfg,
        attack_name="sketch_spoof",
        sketch_cfg=q_cfg,
        neighbor_sketches=sk_r8_neg,
        est_scores=est_r8,
        round_idx=8,
    )
    assert res_r8 is not None
    for q_rnd in range(9, 17):
        assert peer.build_serve_map(q_cfg, q_rnd)[3] is False
    assert peer.build_serve_map(q_cfg, 17)[3] is True


def test_peer_circuit_breaker_streak_quarantine_and_probation() -> None:
    peer = _make_peer(0, [1, 2], is_byzantine=False)
    gen = torch.Generator().manual_seed(6)
    step = peer.local_step(
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        batch_size=8,
        epochs=1,
        augment=False,
        grad_clip_norm=0.0,
        val_grad_weight_decay=False,
        train_gen=gen,
    )
    assert step.val_grad is not None
    cfg = SketchConfig(
        enabled=True,
        rows=5,
        width=4096,
        margin=0.05,
        verify=True,
        verify_tol=0.05,
        reciprocal=True,
        quarantine_rounds=2,
        quarantine_streak=3,
        seed=9,
    )
    agg_cfg = AggregatorConfig(val_grad_sign="descent", trustgraph_delta_mode="receiver", trustgraph_score_threshold=0.0)
    aligned = -0.2 * step.val_grad
    opposed = 0.2 * step.val_grad
    p_good = PeerPayload(sender_id=1, post_model=step.prev_model + aligned, update=aligned)

    def _run_round(rnd: int, vec2: torch.Tensor):
        p2 = PeerPayload(sender_id=2, post_model=step.prev_model + vec2, update=vec2)
        sk1, _ = peer.compute_outgoing_sketch(p_good, "receiver", cfg, round_idx=rnd)
        sk2, _ = peer.compute_outgoing_sketch(p2, "receiver", cfg, round_idx=rnd)
        sketches = {1: sk1, 2: sk2}
        serve_map = peer.build_serve_map(cfg, rnd)
        req_map, est_scores, _ = peer.screen_neighbors(step, sketches, agg_cfg, cfg, round_idx=rnd)
        pulled = {j: ({1: p_good, 2: p2}[j]) for j, want in req_map.items() if want}
        res, _ = peer.aggregate_received(
            step,
            pulled,
            agg_cfg,
            attack_name="model_poison",
            sketch_cfg=cfg,
            neighbor_sketches=sketches,
            est_scores=est_scores,
            round_idx=rnd,
        )
        assert res is not None
        return serve_map, req_map, res

    # (a) Isolated single rejection never disables build_serve_map and resets on accept.
    sm0, _, _ = _run_round(0, opposed)
    assert sm0 == {1: True, 2: True}
    assert peer.build_serve_map(cfg, 1)[2] is True
    sm1, _, _ = _run_round(1, aligned)
    assert sm1[2] is True

    # (b) 3 consecutive rejections trigger OPEN quarantine for quarantine_rounds=2.
    for rnd in (2, 3, 4):
        assert peer.build_serve_map(cfg, rnd)[2] is True
        _run_round(rnd, opposed)
    for rnd in (5, 6):
        assert peer.build_serve_map(cfg, rnd)[2] is False
        sm_q, req_q, res_q = _run_round(rnd, opposed)
        assert sm_q[2] is False and req_q[2] is False
        assert 2 in res_q.quarantined_ids

    # (c) Cosine rejection during HALF-OPEN probation stays capped at quarantine_rounds=2 (no exponential escalation).
    assert peer.build_serve_map(cfg, 7)[2] is True
    _run_round(7, opposed)
    for rnd in (8, 9):
        assert peer.build_serve_map(cfg, rnd)[2] is False
        _, req_bo, res_bo = _run_round(rnd, aligned)
        assert req_bo[2] is False and 2 in res_bo.quarantined_ids

    # (d) 2 consecutive accepts clear probation; 1 rejection afterwards stays unquarantined.
    for rnd in (10, 11):
        assert peer.build_serve_map(cfg, rnd)[2] is True
        _, req_ok, res_ok = _run_round(rnd, aligned)
        assert req_ok[2] is True and res_ok.neighbor_weights[2] > 0.0
    _run_round(12, opposed)
    assert peer.build_serve_map(cfg, 13)[2] is True


def test_mutual_quarantine_does_not_lock_out_honest_peers() -> None:
    p0 = _make_peer(0, [1], is_byzantine=False)
    p1 = _make_peer(1, [0], is_byzantine=False)
    gen = torch.Generator().manual_seed(0)
    step0 = p0.local_step(0.01, 0.0, 0.0, 8, 1, False, 0.0, False, gen)
    step1 = p1.local_step(0.01, 0.0, 0.0, 8, 1, False, 0.0, False, gen)
    aligned = -0.2 * step0.val_grad
    step1.val_grad = step0.val_grad.clone()
    payload0 = PeerPayload(sender_id=0, post_model=step0.prev_model + aligned, update=aligned)
    payload1 = PeerPayload(sender_id=1, post_model=step1.prev_model + aligned, update=aligned)

    # Peer 0 enters temporary quarantine against aligned peer 1 on round 0.
    p0._enter_quarantine(1, round_idx=0, quarantine_rounds=3)
    cfg = SketchConfig(
        enabled=True, rows=5, width=4096, margin=0.0, reciprocal=True, quarantine_rounds=3, quarantine_streak=2
    )
    agg_cfg = AggregatorConfig(val_grad_sign="descent", trustgraph_delta_mode="receiver", trustgraph_score_threshold=0.003)
    tr = LocalTransport()
    tr.stage_round({0: payload0, 1: payload1})

    for rnd in range(1, 7):
        sk0, _ = p0.compute_outgoing_sketch(payload0, "receiver", cfg, rnd)
        sk1, _ = p1.compute_outgoing_sketch(payload1, "receiver", cfg, rnd)
        tr.stage_sketches({0: sk0, 1: sk1})
        req0, est0, _ = p0.screen_neighbors(step0, {1: sk1}, agg_cfg, cfg, rnd)
        req1, est1, _ = p1.screen_neighbors(step1, {0: sk0}, agg_cfg, cfg, rnd)
        sm0 = p0.build_serve_map(cfg, rnd)
        sm1 = p1.build_serve_map(cfg, rnd)
        rx0, tx0 = tr.pull_payloads(0, [1], payload0, req0, False, cfg.sketch_bytes, {1: sm1[0]}, sm0, {1: req1[0]})
        rx1, tx1 = tr.pull_payloads(1, [0], payload1, req1, False, cfg.sketch_bytes, {0: sm0[1]}, sm1, {0: req0[1]})
        res0, _ = p0.aggregate_received(
            step0, rx0, agg_cfg, "none", cfg, {1: sk1}, est0, rnd, peer_refused_ids=tx0.peer_refused_ids
        )
        res1, _ = p1.aggregate_received(
            step1, rx1, agg_cfg, "none", cfg, {0: sk0}, est1, rnd, peer_refused_ids=tx1.peer_refused_ids
        )
        assert res0 is not None and res1 is not None
        assert p1.build_serve_map(cfg, rnd + 1)[0] is True
        if rnd <= 3:
            assert tx1.peer_refused_ids == frozenset({0})
            assert res1.peer_refused_ids == {0}
            assert 0 not in res1.screened_out_ids
        else:
            assert rx0 and rx1
            assert res0.neighbor_weights[1] > 0.0 and res1.neighbor_weights[0] > 0.0


def test_peer_quant_compression_shadow_ef_and_verify() -> None:
    torch.manual_seed(11)
    rx = _make_peer(0, [1, 2, 3], is_byzantine=False)
    shared_init = rx.model_vec.clone()
    gen = torch.Generator().manual_seed(11)
    step = rx.local_step(
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        batch_size=8,
        epochs=1,
        augment=False,
        grad_clip_norm=0.0,
        val_grad_weight_decay=False,
        train_gen=gen,
    )
    assert step.val_grad is not None

    q_ef = QuantConfig(enabled=True, bits=4, block_size=64, error_feedback=True, verify_tol_floor=0.25)
    q_noef = QuantConfig(enabled=True, bits=4, block_size=64, error_feedback=False, verify_tol_floor=0.25)

    # Compare multi-round shadow tracking accuracy with EF=True vs EF=False (sender only transmits rounds 0 and 2).
    s_ef = _make_peer(1, [0], is_byzantine=False)
    r_ef = _make_peer(0, [1], is_byzantine=False)
    s_noef = _make_peer(1, [0], is_byzantine=False)
    r_noef = _make_peer(0, [1], is_byzantine=False)
    for p, q in ((s_ef, q_ef), (r_ef, q_ef), (s_noef, q_noef), (r_noef, q_noef)):
        p.init_quant_state(shared_init, q)

    cur_model = shared_init.clone()
    base_dir = -0.05 * step.val_grad
    for rnd in range(4):
        delta = base_dir + 0.002 * torch.randn_like(base_dir)
        cur_model = cur_model + delta
        payload = PeerPayload(sender_id=1, post_model=cur_model, update=delta)
        # Skip transfer at round 1 to test skipped-round shadow consistency.
        targets = [] if rnd == 1 else [0]
        for s_node, r_node, q in ((s_ef, r_ef, q_ef), (s_noef, r_noef, q_noef)):
            comp, _ = s_node.compress_for_neighbors(targets, payload, q, send_both_vectors=True)
            if targets:
                assert comp[0].numel() == 2 * q.wire_bytes(s_node.param_count)
                rx_wire = {1: comp[0]}
                decompressed, _ = r_node.decompress_from_neighbors(rx_wire, q, send_both_vectors=True)
                if q.error_feedback:
                    assert torch.equal(s_node._tx_shadow[0], r_node._rx_shadow[1])
                else:
                    assert s_node._tx_shadow == {}
                    assert torch.equal(s_node._tx_exact_last[0], cur_model)
                if rnd == 3:
                    assert torch.equal(decompressed[1].post_model, r_node._rx_shadow[1])
            else:
                assert comp == {}

    err_ef = float((r_ef._rx_shadow[1] - cur_model).norm().item())
    err_noef = float((r_noef._rx_shadow[1] - cur_model).norm().item())
    assert err_ef < err_noef

    # Verification: compressed honest payload passes within verify_tol_floor; sketch_spoof fails verification.
    rx.init_quant_state(shared_init, q_ef)
    tx_honest = _make_peer(1, [0], is_byzantine=False)
    tx_spoof = _make_peer(3, [0], is_byzantine=True)
    tx_honest.init_quant_state(shared_init, q_ef)
    tx_spoof.init_quant_state(shared_init, q_ef)

    aligned_upd = -0.2 * step.val_grad
    opposed_upd = 2.0 * step.val_grad
    p1 = PeerPayload(sender_id=1, post_model=shared_init + aligned_upd, update=aligned_upd)
    p3 = PeerPayload(sender_id=3, post_model=shared_init + opposed_upd, update=opposed_upd)

    sk_cfg = SketchConfig(
        enabled=True, rows=5, width=4096, margin=0.0, verify=True, verify_tol=0.05, quarantine_rounds=3, seed=7
    )
    agg_cfg = AggregatorConfig(val_grad_sign="descent", trustgraph_delta_mode="receiver", trustgraph_score_threshold=0.0)
    sk1, _ = tx_honest.compute_outgoing_sketch(p1, "receiver", sk_cfg, round_idx=0)
    sk3_spoof = compute_countsketch(shared_init + aligned_upd, sk_cfg, round_idx=0)

    w1, _ = tx_honest.compress_for_neighbors([0], p1, q_ef, send_both_vectors=False)
    w3, _ = tx_spoof.compress_for_neighbors([0], p3, q_ef, send_both_vectors=False)
    dec, _ = rx.decompress_from_neighbors({1: w1[0], 3: w3[0]}, q_ef, send_both_vectors=False)

    res, _ = rx.aggregate_received(
        step,
        dec,
        agg_cfg,
        attack_name="sketch_spoof",
        sketch_cfg=sk_cfg,
        neighbor_sketches={1: sk1, 2: -sk1, 3: sk3_spoof},
        est_scores={1: 0.9, 2: -0.9, 3: 0.9},
        round_idx=0,
        quant_cfg=q_ef,
    )
    assert res is not None
    assert 1 in dec and res.neighbor_weights[1] > 0.99
    assert res.verify_rejected_ids == {3}
    assert rx.build_serve_map(sk_cfg, round_idx=1)[3] is False


def test_peer_sender_quant_ef_verify_passes_across_skipped_round_and_lr_decay() -> None:
    torch.manual_seed(21)
    rx = _make_peer(0, [1], is_byzantine=False)
    tx = _make_peer(1, [0], is_byzantine=False)
    shared_init = rx.model_vec.clone()
    rx.model_vec.copy_(shared_init)
    tx.model_vec.copy_(shared_init)

    gen = torch.Generator().manual_seed(21)
    step = rx.local_step(
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        batch_size=8,
        epochs=1,
        augment=False,
        grad_clip_norm=0.0,
        val_grad_weight_decay=False,
        train_gen=gen,
    )
    assert step.val_grad is not None

    q_ef = QuantConfig(enabled=True, bits=4, block_size=64, error_feedback=True, verify_tol_floor=0.25)
    sk_cfg = SketchConfig(enabled=True, rows=5, width=4096, margin=0.0, verify=True, verify_tol=1e-3, seed=7)
    agg_cfg = AggregatorConfig(val_grad_sign="descent", trustgraph_delta_mode="sender", trustgraph_score_threshold=0.0)
    rx.init_quant_state(shared_init, q_ef)
    tx.init_quant_state(shared_init, q_ef)

    # Round 0 transmits, round 1 is skipped, round 2 has 12.5x smaller LR decay step.
    cur = shared_init.clone()
    for rnd, scale, targets in ((0, -0.2, [0]), (1, -0.2, []), (2, -0.2 / 12.5, [0])):
        upd = scale * step.val_grad
        cur = cur + upd
        payload = PeerPayload(sender_id=1, post_model=cur, update=upd)
        sk_out, _ = tx.compute_outgoing_sketch(payload, "sender", sk_cfg, round_idx=rnd)
        comp, _ = tx.compress_for_neighbors(targets, payload, q_ef, send_both_vectors=True)
        if targets:
            dec, _ = rx.decompress_from_neighbors({1: comp[0]}, q_ef, send_both_vectors=True)
            res, _ = rx.aggregate_received(
                step,
                dec,
                agg_cfg,
                attack_name="none",
                sketch_cfg=sk_cfg,
                neighbor_sketches={1: sk_out},
                est_scores={1: 0.9},
                round_idx=rnd,
                quant_cfg=q_ef,
            )
            assert res is not None
            assert res.verify_rejected_ids == set()
            assert res.neighbor_weights[1] > 0.99


def test_peer_nan_wire_does_not_poison_shadow_and_hard_bans_sender() -> None:
    torch.manual_seed(31)
    rx = _make_peer(0, [1], is_byzantine=False)
    shared_init = rx.model_vec.clone()
    gen = torch.Generator().manual_seed(31)
    step = rx.local_step(0.01, 0.0, 0.0, 8, 1, False, 0.0, False, gen)
    q_cfg = QuantConfig(enabled=True, bits=4, block_size=64, error_feedback=True)
    rx.init_quant_state(shared_init, q_cfg)

    bad_wire = torch.zeros(q_cfg.wire_bytes(rx.param_count), dtype=torch.uint8)
    bad_wire[:4] = torch.tensor(list(struct.pack("<f", float("nan"))), dtype=torch.uint8)
    dec_bad, _ = rx.decompress_from_neighbors({1: bad_wire}, q_cfg, send_both_vectors=False)
    assert torch.equal(rx._rx_shadow[1], shared_init)
    assert dec_bad == {}
    assert 1 in rx._hard_banned_ids

    # Both ReLU and non-ReLU aggregation reject non-finite payloads cleanly without shrinking self weights.
    for use_relu in (True, False):
        agg_cfg = AggregatorConfig(
            val_grad_sign="descent",
            trustgraph_use_relu=use_relu,
            trustgraph_delta_mode="receiver",
        )
        res, _ = rx.aggregate_received(step, dec_bad, agg_cfg, attack_name="model_poison", quant_cfg=q_cfg)
        assert res is not None
        assert res.self_fallback is True
        assert res.neighbor_weights[1] == 0.0
        assert res.neighbor_zero_weight_frac[1] == 1.0
        assert 1 not in res.scores
        assert torch.allclose(rx.model_vec, step.post_model)

    # A hard-fault sender stays excluded even if it later offers a well-formed payload.
    clean_delta = torch.full((rx.param_count,), 0.02, dtype=torch.float32)
    clean_wire, _ = quantize_pack_4bit(clean_delta, q_cfg)
    dec_ok, _ = rx.decompress_from_neighbors({1: clean_wire}, q_cfg, send_both_vectors=False)
    assert dec_ok == {}
    assert torch.equal(rx._rx_shadow[1], shared_init)
    assert bool(torch.isfinite(rx._rx_shadow[1]).all().item())


def test_finite_commitment_mismatch_does_not_advance_receiver_shadow() -> None:
    rx = _make_peer(0, [1], is_byzantine=False)
    init = rx.model_vec.clone()
    q_cfg = QuantConfig(enabled=True, bits=4, block_size=64, error_feedback=True)
    rx.init_quant_state(init, q_cfg)
    nonce = bytes(range(32))
    good_wire, _ = quantize_pack_4bit(torch.full_like(init, 0.02), q_cfg)
    commitment = compute_payload_commitment(good_wire, nonce, 0, 1)
    altered_wire = good_wire.clone()
    altered_wire[-1] ^= 1
    received, _ = rx.decompress_from_neighbors(
        {1: altered_wire}, q_cfg, False,
        neighbor_commitments={1: commitment}, neighbor_nonces={1: nonce}, round_idx=0,
    )
    assert received == {}
    assert torch.equal(rx._rx_shadow[1], init)
    assert 1 in rx._hard_banned_ids
    assert rx.build_serve_map(SketchConfig(enabled=True), 100)[1] is False

    missing = _make_peer(0, [1], is_byzantine=False)
    missing_init = missing.model_vec.clone()
    missing.init_quant_state(missing_init, q_cfg)
    missing_payloads, _ = missing.decompress_from_neighbors(
        {1: good_wire}, q_cfg, False, round_idx=0, require_commitment=True
    )
    assert missing_payloads == {}
    assert torch.equal(missing._rx_shadow[1], missing_init)


def test_peer_compress_sender_quantizes_update_once_for_all_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    tx = _make_peer(0, [1, 2, 3], is_byzantine=False)
    q_cfg = QuantConfig(enabled=True, bits=4, block_size=64, error_feedback=True)
    tx.init_quant_state(tx.model_vec.clone(), q_cfg)
    upd = torch.full((tx.param_count,), 0.01, dtype=torch.float32)
    payload = PeerPayload(sender_id=0, post_model=tx.model_vec + upd, update=upd)

    call_count = 0
    orig_fn = peer_mod.quantize_pack_4bit

    def _spy(vec: torch.Tensor, cfg: QuantConfig):
        nonlocal call_count
        call_count += 1
        return orig_fn(vec, cfg)

    monkeypatch.setattr(peer_mod, "quantize_pack_4bit", _spy)
    comp, _ = tx.compress_for_neighbors([1, 2, 3], payload, q_cfg, send_both_vectors=True)
    assert set(comp.keys()) == {1, 2, 3}
    # Copy-on-write shared shadow: 1 shared update + 1 shared post_model across all 3 synchronized neighbors = 2.
    assert call_count == 2
    assert tx._tx_shadow[1] is tx._tx_shadow[2] and tx._tx_shadow[2] is tx._tx_shadow[3]

    # Skip neighbor 3 on round 1 so its shadow forks from [1, 2]; round 2 then quantizes 2 distinct groups + 1 update.
    payload_r1 = PeerPayload(sender_id=0, post_model=payload.post_model + upd, update=upd)
    tx.compress_for_neighbors([1, 2], payload_r1, q_cfg, send_both_vectors=True)
    assert tx._tx_shadow[1] is tx._tx_shadow[2]
    assert tx._tx_shadow[3] is not tx._tx_shadow[1]
    call_count = 0
    payload_r2 = PeerPayload(sender_id=0, post_model=payload_r1.post_model + upd, update=upd)
    tx.compress_for_neighbors([1, 2, 3], payload_r2, q_cfg, send_both_vectors=True)
    assert call_count == 3


def test_peer_v2_analytical_verify_shadow_probation_and_cosine_escalation() -> None:
    torch.manual_seed(44)
    rx = _make_peer(0, [1, 2], is_byzantine=False)
    tx_good = _make_peer(1, [0], is_byzantine=False)
    tx_bad = _make_peer(2, [0], is_byzantine=True)
    shared_init = rx.model_vec.clone()

    gen = torch.Generator().manual_seed(44)
    step = rx.local_step(0.01, 0.0, 0.0, 8, 1, False, 0.0, False, gen)
    assert step.val_grad is not None

    q_v2 = QuantConfig(
        enabled=True,
        mode="block_q4",
        bits=4,
        block_size=64,
        error_feedback=True,
        preserve_small_tensors=True,
        analytical_verify_bound=True,
    )
    sk_v2 = SketchConfig(
        enabled=True,
        rows=5,
        width=4096,
        margin=0.0,
        verify=True,
        verify_tol=1e-3,
        quarantine_rounds=2,
        quarantine_streak=2,
        escalate_cosine_quarantine=True,
        shadow_probation_check=True,
        seed=17,
    )
    agg_cfg = AggregatorConfig(val_grad_sign="descent", trustgraph_delta_mode="receiver", trustgraph_score_threshold=0.0)
    for node in (rx, tx_good, tx_bad):
        node.init_quant_state(shared_init, q_v2)

    # Round 0: honest compressed update passes strict verify_tol=1e-3 via analytical bound; spoof fails.
    aligned = -0.2 * step.val_grad
    opposed = 0.5 * step.val_grad
    p_good = PeerPayload(sender_id=1, post_model=shared_init + aligned, update=aligned)
    p_spoof = PeerPayload(sender_id=2, post_model=shared_init + opposed, update=opposed)
    sk1, _ = tx_good.compute_outgoing_sketch(p_good, "receiver", sk_v2, round_idx=0)
    sk2_spoof = compute_countsketch(shared_init + aligned, sk_v2, round_idx=0)
    w1, _ = tx_good.compress_for_neighbors([0], p_good, q_v2, send_both_vectors=False)
    w2, _ = tx_bad.compress_for_neighbors([0], p_spoof, q_v2, send_both_vectors=False)
    dec, _ = rx.decompress_from_neighbors({1: w1[0], 2: w2[0]}, q_v2, send_both_vectors=False)
    res0, _ = rx.aggregate_received(
        step,
        dec,
        agg_cfg,
        attack_name="sketch_spoof",
        sketch_cfg=sk_v2,
        neighbor_sketches={1: sk1, 2: sk2_spoof},
        est_scores={1: 0.9, 2: 0.9},
        round_idx=0,
        quant_cfg=q_v2,
    )
    assert res0 is not None
    assert res0.verify_rejected_ids == {2}
    assert res0.neighbor_weights[1] > 0.99

    # Unified shadow_probation_check: neighbor 1 is placed into cosine probation whose rxdelta is still positive
    # (+0.3 aligned - 0.1 opposed = +0.2 aligned) while its incremental delta since _rx_shadow[1] is opposed (-0.1).
    rx._enter_quarantine(1, round_idx=1, quarantine_rounds=2, escalate=False, cosine_escalate=True)
    # Cooldown covers rounds 2..3; round 4 enters HALF-OPEN probation.
    assert rx.build_serve_map(sk_v2, 3)[1] is False
    assert rx.build_serve_map(sk_v2, 4)[1] is True
    # Seed _rx_shadow[1] ahead by 0.3*aligned, then send a step backward by 0.1*aligned (so rxdelta is +0.2*aligned > 0
    # but incremental shadow delta is -0.1*aligned < 0).
    base_ahead = shared_init + 0.3 * aligned
    rx._rx_shadow[1] = base_ahead.clone()
    tx_good._tx_shadow[0] = base_ahead.clone()
    p_drift_poison = PeerPayload(sender_id=1, post_model=base_ahead - 0.1 * aligned, update=-0.1 * aligned)
    sk_dp, _ = tx_good.compute_outgoing_sketch(p_drift_poison, "receiver", sk_v2, round_idx=4)
    w_dp, _ = tx_good.compress_for_neighbors([0], p_drift_poison, q_v2, send_both_vectors=False)
    dec_dp, _ = rx.decompress_from_neighbors({1: w_dp[0]}, q_v2, send_both_vectors=False)
    res4, _ = rx.aggregate_received(
        step,
        dec_dp,
        agg_cfg,
        attack_name="model_poison",
        sketch_cfg=sk_v2,
        neighbor_sketches={1: sk_dp},
        est_scores={1: 0.8},
        round_idx=4,
        quant_cfg=q_v2,
    )
    assert res4 is not None
    # Shadow-delta probation check rejects neighbor 1 and escalates cosine cooldown from 2 -> 4 rounds (rounds 5..8).
    assert res4.neighbor_weights[1] == 0.0
    for q_rnd in (5, 6, 7, 8):
        assert rx.build_serve_map(sk_v2, q_rnd)[1] is False
    assert rx.build_serve_map(sk_v2, 9)[1] is True

