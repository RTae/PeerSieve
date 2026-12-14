from __future__ import annotations

import math

import networkx as nx

from src.metrics import MetricsTracker, compute_rejection_streaks, summarize_timings
from src.quant import QuantConfig
from src.sketch import SketchConfig


def test_compute_rejection_streaks_and_summarize_timings() -> None:
    assert compute_rejection_streaks([]) == (0, 0, 0, 0)
    assert compute_rejection_streaks([False, False, False]) == (0, 0, 0, 0)
    assert compute_rejection_streaks([True, False, True, True, True, False, True]) == (5, 3, 4, 2)

    assert summarize_timings([]) == {"median": 0.0, "min": 0.0, "max": 0.0, "repeats": 0}
    stats = summarize_timings([0.3, 0.1, 0.2])
    assert stats == {"median": 0.2, "min": 0.1, "max": 0.3, "repeats": 3}


def test_metrics_tracker_counts_fpr_transport_and_nan_summary() -> None:
    graph = nx.complete_graph(3)
    tracker = MetricsTracker(graph=graph, benign_ids=[0, 1], byzantine_ids={2}, param_count=1000, rounds=2)

    reports_r0 = [
        {
            "rank": 0,
            "self_fallback": False,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 1, "zero_frac": 0.0, "score": 0.5},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.6},
            ],
        },
        {
            "rank": 1,
            "self_fallback": True,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 0, "zero_frac": 1.0, "score": -0.1},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.5},
            ],
        },
    ]
    stats_r0 = tracker.summarize_benign_round(
        benign_reports=reports_r0,
        agg_sec_per_peer=0.01,
        d2h_sec_per_peer=0.02,
        net_sec_per_peer=0.5,
        h2d_sec_per_peer=0.03,
        wire_bytes_recv_per_peer=8000.0,
    )
    rec0 = tracker.record_round(
        round_idx=0,
        train_sec_per_peer=0.4,
        val_grad_sec_per_peer=0.05,
        agg_stats=stats_r0,
        eval_metrics={"benign_test_acc_mean": 0.8, "benign_test_acc_std": 0.02, "consensus_test_acc": 0.85},
        round_wall_sec=1.0,
    )
    assert math.isclose(float(rec0["fpr_round"]), 0.5)
    assert math.isclose(float(rec0["byz_accept_rate"]), 0.0)
    assert math.isclose(float(rec0["wasted_transfer_rate"]), 0.75)

    # Round 1 injects a NaN benign score to verify finalize_summary promotes had_nan.
    reports_r1 = [
        {
            "rank": 0,
            "self_fallback": False,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 1, "zero_frac": 0.0, "score": float("nan")},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.4},
            ],
        },
        {
            "rank": 1,
            "self_fallback": False,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 0, "zero_frac": 0.0, "score": 0.2},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.4},
            ],
        },
    ]
    stats_r1 = tracker.summarize_benign_round(
        benign_reports=reports_r1,
        agg_sec_per_peer=0.01,
        d2h_sec_per_peer=0.02,
        net_sec_per_peer=0.5,
        h2d_sec_per_peer=0.03,
        wire_bytes_recv_per_peer=8000.0,
    )
    tracker.record_round(
        round_idx=1,
        train_sec_per_peer=0.4,
        val_grad_sec_per_peer=0.05,
        agg_stats=stats_r1,
        eval_metrics={"benign_test_acc_mean": 0.9, "benign_test_acc_std": 0.01, "consensus_test_acc": 0.92},
        round_wall_sec=1.0,
    )

    summary = tracker.finalize_summary(
        config_dict={"seed": 42},
        resolved_device="cpu",
        topo_info={"n_nodes": 3},
        total_wall_sec=2.0,
        had_nan=False,
    )
    assert summary["had_nan"] is True
    assert math.isclose(float(summary["fpr_cumulative"]), 0.25)
    assert math.isclose(float(summary["byz_accept_cumulative"]), 0.0)
    sm = summary["system_metrics"]
    assert sm["byz_repeat_rejections"]["repeat_transfers_after_first_rej"] == 2
    assert sm["measured_transport_sec"]["net_sec_per_peer"]["median"] == 0.5
    assert "screening_metrics" not in sm


def test_metrics_tracker_records_screening_metrics() -> None:
    graph = nx.complete_graph(3)
    sk_cfg = SketchConfig(enabled=True, rows=5, width=1024, margin=0.01, verify=True, verify_tol=0.05)
    tracker = MetricsTracker(
        graph=graph,
        benign_ids=[0, 1],
        byzantine_ids={2},
        param_count=1_000_000,
        rounds=1,
        sketch_cfg=sk_cfg,
        send_both_vectors=False,
    )
    reports = [
        {
            "rank": 0,
            "self_fallback": False,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 1, "zero_frac": 0.0, "score": 0.4, "screened_out": False, "verify_rejected": False, "quarantined": False},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.5, "screened_out": True, "verify_rejected": False, "quarantined": True},
            ],
        },
        {
            "rank": 1,
            "self_fallback": False,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 0, "zero_frac": 0.0, "score": 0.4, "screened_out": False, "verify_rejected": False},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.3, "screened_out": False, "verify_rejected": True},
            ],
        },
    ]
    stats = tracker.summarize_benign_round(
        benign_reports=reports,
        agg_sec_per_peer=0.01,
        d2h_sec_per_peer=0.01,
        net_sec_per_peer=0.25,
        h2d_sec_per_peer=0.01,
        wire_bytes_recv_per_peer=6_000_000.0,
        sketch_sec_per_peer=0.02,
        net_sketch_sec_per_peer=0.03,
        net_payload_sec_per_peer=0.22,
        sketch_bytes_recv_per_peer=40962.0,
        payload_bytes_recv_per_peer=6_000_000.0,
    )
    rec = tracker.record_round(
        round_idx=0,
        train_sec_per_peer=0.4,
        val_grad_sec_per_peer=0.05,
        agg_stats=stats,
        eval_metrics={"benign_test_acc_mean": 0.9, "benign_test_acc_std": 0.01, "consensus_test_acc": 0.91},
        round_wall_sec=0.7,
    )
    assert math.isclose(float(rec["screened_out_rate"]), 0.25)
    assert rec["verify_rejected_count"] == 1
    assert math.isclose(float(rec["net_sketch_sec_per_peer"]), 0.03)
    assert math.isclose(float(rec["net_payload_sec_per_peer"]), 0.22)

    summary = tracker.finalize_summary(
        config_dict={"seed": 1},
        resolved_device="cpu",
        topo_info={"n_nodes": 3},
        total_wall_sec=0.7,
        had_nan=False,
    )
    sm = summary["system_metrics"]
    scr = sm["screening_metrics"]
    assert scr["total_edges_screened"] == 4
    assert scr["screened_out_edges"] == 1
    assert scr["byz_screened_out_pct"] == 50.0
    assert scr["benign_screened_out_pct"] == 0.0
    assert scr["verify_rejected_edges"] == 1
    assert scr["quarantined_edges"] == 1
    assert scr["reciprocal"] is True
    assert scr["quarantine_rounds"] == 10
    assert scr["quarantine_streak"] == 4
    assert scr["wire_mb_per_peer_round_unscreened"] > scr["wire_mb_per_peer_round_screened"]
    assert scr["bandwidth_saved_pct"] > 0.0
    assert sm["measured_transport_sec"]["net_sketch_sec_per_peer"]["median"] == 0.03
    assert sm["measured_transport_sec"]["net_payload_sec_per_peer"]["median"] == 0.22


def test_metrics_tracker_records_compression_metrics() -> None:
    graph = nx.complete_graph(3)
    q_cfg = QuantConfig(enabled=True, bits=4, block_size=64, error_feedback=True, verify_tol_floor=0.25)
    sk_cfg = SketchConfig(enabled=True, rows=5, width=1024, margin=0.0, verify=True, verify_tol=0.05)

    # 1. Standalone 4-bit compression (no CountSketch screening).
    t_q = MetricsTracker(
        graph=graph,
        benign_ids=[0, 1],
        byzantine_ids={2},
        param_count=11_181_642,
        rounds=1,
        send_both_vectors=False,
        quant_cfg=q_cfg,
    )
    reports = [
        {
            "rank": 0,
            "self_fallback": False,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 1, "zero_frac": 0.0, "score": 0.4, "screened_out": False, "verify_rejected": False},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.5, "screened_out": False, "verify_rejected": False},
            ],
        },
        {
            "rank": 1,
            "self_fallback": False,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 0, "zero_frac": 0.0, "score": 0.4, "screened_out": False, "verify_rejected": False},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.3, "screened_out": False, "verify_rejected": False},
            ],
        },
    ]
    pl_bytes = float(2 * q_cfg.wire_bytes(11_181_642))
    st_q = t_q.summarize_benign_round(
        benign_reports=reports,
        agg_sec_per_peer=0.01,
        net_sec_per_peer=0.06,
        payload_bytes_recv_per_peer=pl_bytes,
        quant_sec_per_peer=0.02,
    )
    eval_stub = {"benign_test_acc_mean": 0.9, "benign_test_acc_std": 0.01, "consensus_test_acc": 0.91}
    rec_q = t_q.record_round(
        round_idx=0,
        train_sec_per_peer=0.4,
        val_grad_sec_per_peer=0.05,
        agg_stats=st_q,
        eval_metrics=eval_stub,
        round_wall_sec=0.5,
    )
    assert math.isclose(float(rec_q["quant_sec_per_peer"]), 0.02)
    assert math.isclose(float(rec_q["wire_mb_recv_per_peer"]), round(pl_bytes / 1e6, 4))
    sum_q = t_q.finalize_summary(config_dict={"seed": 1}, resolved_device="cpu", topo_info={"n_nodes": 3}, total_wall_sec=0.5, had_nan=False)
    sm_q = sum_q["system_metrics"]
    assert "screening_metrics" not in sm_q
    cm_q = sm_q["compression_metrics"]
    assert math.isclose(float(cm_q["compression_ratio"]), 7.111, rel_tol=1e-2)
    assert float(cm_q["total_bandwidth_saved_pct"]) > 80.0

    # 2. Combined screening + 4-bit compression.
    t_both = MetricsTracker(
        graph=graph,
        benign_ids=[0, 1],
        byzantine_ids={2},
        param_count=11_181_642,
        rounds=1,
        sketch_cfg=sk_cfg,
        send_both_vectors=False,
        quant_cfg=q_cfg,
    )
    reports_both = [
        reports[0],
        {
            "rank": 1,
            "self_fallback": False,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 0, "zero_frac": 0.0, "score": 0.4, "screened_out": False, "verify_rejected": False},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.3, "screened_out": True, "verify_rejected": False, "quarantined": True},
            ],
        },
    ]
    st_b = t_both.summarize_benign_round(
        benign_reports=reports_both,
        agg_sec_per_peer=0.01,
        net_sec_per_peer=0.05,
        sketch_sec_per_peer=0.02,
        sketch_bytes_recv_per_peer=40962.0,
        payload_bytes_recv_per_peer=float(q_cfg.wire_bytes(11_181_642)),
        quant_sec_per_peer=0.015,
    )
    t_both.record_round(
        round_idx=0,
        train_sec_per_peer=0.4,
        val_grad_sec_per_peer=0.05,
        agg_stats=st_b,
        eval_metrics=eval_stub,
        round_wall_sec=0.5,
    )
    sum_b = t_both.finalize_summary(config_dict={"seed": 1}, resolved_device="cpu", topo_info={"n_nodes": 3}, total_wall_sec=0.5, had_nan=False)
    sm_b = sum_b["system_metrics"]
    assert "screening_metrics" in sm_b and "compression_metrics" in sm_b
    # screening_metrics reports screening-only FP32 savings, while compression_metrics reports combined savings.
    assert 20.0 < float(sm_b["screening_metrics"]["bandwidth_saved_pct"]) < 30.0
    assert float(sm_b["compression_metrics"]["total_bandwidth_saved_pct"]) > float(cm_q["total_bandwidth_saved_pct"])
    assert float(sm_b["compression_metrics"]["total_bandwidth_saved_pct"]) > float(sm_b["screening_metrics"]["bandwidth_saved_pct"])


def test_metrics_tracker_sender_mode_scales_wire_and_link_metrics() -> None:
    graph = nx.complete_graph(3)
    sk_cfg = SketchConfig(enabled=True, rows=5, width=1024, margin=0.0, verify=True, verify_tol=0.05)
    reports = [
        {
            "rank": 0,
            "self_fallback": False,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 1, "zero_frac": 0.0, "score": 0.4, "screened_out": False, "peer_refused": False},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.3, "screened_out": True, "peer_refused": False},
            ],
        },
        {
            "rank": 1,
            "self_fallback": False,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 0, "zero_frac": 0.0, "score": 0.4, "screened_out": False, "peer_refused": False},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.3, "screened_out": True, "peer_refused": False},
            ],
        },
    ]

    def _run(send_both: bool) -> dict[str, object]:
        tr = MetricsTracker(
            graph=graph,
            benign_ids=[0, 1],
            byzantine_ids={2},
            param_count=1_000_000,
            rounds=1,
            sketch_cfg=sk_cfg,
            send_both_vectors=send_both,
        )
        st = tr.summarize_benign_round(benign_reports=reports, agg_sec_per_peer=0.01)
        tr.record_round(
            round_idx=0,
            train_sec_per_peer=0.1,
            val_grad_sec_per_peer=0.01,
            agg_stats=st,
            eval_metrics={"benign_test_acc_mean": 0.9, "benign_test_acc_std": 0.0, "consensus_test_acc": 0.9},
        )
        return tr.finalize_summary({}, "cpu", {}, 0.2, False)["system_metrics"]

    sm1 = _run(False)
    sm2 = _run(True)
    assert sm1["payload_fp32_mb"] == sm2["payload_fp32_mb"] == 4.0
    assert math.isclose(sm2["rx_mb_per_peer_round"], 2.0 * sm1["rx_mb_per_peer_round"])
    assert math.isclose(
        sm2["round_time_by_link"]["1gbps"]["comm_sec"],
        2.0 * sm1["round_time_by_link"]["1gbps"]["comm_sec"],
        abs_tol=1e-4,
    )
    assert math.isclose(sm2["batched_recv_buf_mean_mib"], 2.0 * sm1["batched_recv_buf_mean_mib"])
    assert math.isclose(
        sm2["screening_metrics"]["wire_mb_per_peer_round_unscreened"],
        2.0 * sm1["screening_metrics"]["wire_mb_per_peer_round_unscreened"],
        abs_tol=1e-3,
    )


def test_metrics_tracker_excludes_peer_refused_from_fpr() -> None:
    graph = nx.complete_graph(3)
    sk_cfg = SketchConfig(enabled=True, rows=5, width=1024, margin=0.0)
    tracker = MetricsTracker(
        graph=graph,
        benign_ids=[0, 1, 2],
        byzantine_ids=set(),
        param_count=1000,
        rounds=1,
        sketch_cfg=sk_cfg,
        send_both_vectors=False,
    )
    reports = [
        {
            "rank": 0,
            "self_fallback": False,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 1, "zero_frac": 0.0, "score": 0.5, "screened_out": False, "peer_refused": False},
                {"sender_id": 2, "zero_frac": 1.0, "score": -0.1, "screened_out": False, "peer_refused": False},
            ],
        },
        {
            "rank": 1,
            "self_fallback": True,
            "byz_weight_share": 0.0,
            "edges": [
                {"sender_id": 0, "zero_frac": 1.0, "score": None, "screened_out": True, "peer_refused": True},
            ],
        },
    ]
    st = tracker.summarize_benign_round(benign_reports=reports, agg_sec_per_peer=0.01)
    rec = tracker.record_round(
        round_idx=0,
        train_sec_per_peer=0.1,
        val_grad_sec_per_peer=0.01,
        agg_stats=st,
        eval_metrics={"benign_test_acc_mean": 0.9, "benign_test_acc_std": 0.0, "consensus_test_acc": 0.9},
    )
    summary = tracker.finalize_summary({}, "cpu", {}, 0.2, False)
    assert math.isclose(float(rec["fpr_round"]), 0.5)
    assert math.isclose(float(summary["fpr_cumulative"]), 0.5)
    assert summary["system_metrics"]["honest_rejection_streaks"]["isolated_single_rejections"] == 1
    assert summary["system_metrics"]["screening_metrics"]["peer_refused_edges"] == 1
    assert summary["system_metrics"]["screening_metrics"]["screened_out_edges"] == 1
