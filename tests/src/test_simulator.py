from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from experiments.phase1.summarize import (
    export_system_metrics_json,
    format_system_markdown_report,
    summarize_system_directory,
)
from src.simulator import (
    ExperimentConfig,
    learning_rate_for_round,
    resolve_device,
    run_experiment,
    should_eval,
)
from src.transport import LocalTransport


def test_learning_rate_schedule_and_eval_cadence() -> None:
    cfg_const = ExperimentConfig(lr=0.02, lr_schedule="constant", rounds=10)
    assert learning_rate_for_round(cfg_const, 0) == 0.02
    assert learning_rate_for_round(cfg_const, 9) == 0.02

    cfg_cos = ExperimentConfig(lr=0.02, lr_schedule="cosine", rounds=10)
    assert math.isclose(learning_rate_for_round(cfg_cos, 0), 0.02)
    assert math.isclose(learning_rate_for_round(cfg_cos, 9), 0.001)
    assert learning_rate_for_round(cfg_cos, 4) < learning_rate_for_round(cfg_cos, 1)

    with pytest.raises(ValueError, match="Unknown lr_schedule"):
        learning_rate_for_round(ExperimentConfig(lr_schedule="linear"), 0)

    assert should_eval(0, 10, 0) is False
    assert should_eval(9, 10, 0) is True
    assert should_eval(0, 10, 5) is True
    assert should_eval(4, 10, 5) is True
    assert should_eval(3, 10, 5) is False
    assert should_eval(9, 10, 5) is True
    assert resolve_device("cpu") == torch.device("cpu")


def test_end_to_end_synthetic_model_poison_shows_sign_effect() -> None:
    """Synthetic DFL smoke test checking that descent defends and ascent degrades."""
    base = ExperimentConfig(
        dataset="synthetic",
        n_nodes=10,
        samples_per_node=200,
        alpha_dir=5.0,
        rounds=6,
        topology="random",
        er_p=0.5,
        byzantine_frac=0.3,
        attack="model_poison",
        aggregator="trustgraph",
        device="cpu",
        eval_every=3,
        seed=11,
        verbose=False,
    )
    res_neg = run_experiment(ExperimentConfig(**{**base.__dict__, "val_grad_sign": "descent"}))
    res_pos = run_experiment(ExperimentConfig(**{**base.__dict__, "val_grad_sign": "ascent"}))

    s_neg = res_neg["summary"]
    s_pos = res_pos["summary"]
    assert math.isfinite(float(s_neg["final_benign_test_acc_mean"]))
    assert s_neg["had_nan"] is False
    assert float(s_neg["mean_benign_score"]) > 0.0
    assert float(s_neg["mean_byz_score"]) < 0.0
    assert float(s_neg["byz_accept_cumulative"]) == 0.0

    assert float(s_pos["mean_benign_score"]) < 0.0
    assert float(s_pos["mean_byz_score"]) > 0.0
    assert float(s_pos["byz_accept_cumulative"]) > 0.8
    assert float(s_neg["final_consensus_test_acc"]) > float(s_pos["final_consensus_test_acc"]) + 0.15


def test_simulator_logs_system_cost_metrics(tmp_path: Path) -> None:
    out = run_experiment(
        ExperimentConfig(
            dataset="synthetic",
            n_nodes=8,
            samples_per_node=40,
            rounds=4,
            model_name="cnn2x2_gn",
            topology="random",
            er_p=0.5,
            byzantine_frac=0.25,
            attack="model_poison",
            aggregator="trustgraph",
            val_grad_sign="descent",
            trustgraph_clip_norm=True,
            device="cpu",
            eval_every=4,
            seed=42,
            output_dir=str(tmp_path / "run_mp" / "seed_42"),
            verbose=False,
        )
    )
    sm = out["summary"]["system_metrics"]
    assert sm["payload_fp32_mb"] > 0.0
    assert sm["total_transfers"] > 0
    assert sm["total_rejected_transfers"] == sm["honest_rejected_transfers"] + sm["byz_rejected_transfers"]
    assert 0.0 <= float(sm["wasted_transfer_pct"]) <= 100.0
    assert sm["batched_recv_buf_max_mib"] >= sm["batched_recv_buf_mean_mib"] > 0.0
    assert set(sm["round_time_by_link"].keys()) == {"10gbps", "1gbps", "100mbps"}
    assert sm["train_sec_per_peer"]["repeats"] == 4
    assert sm["val_grad_sec_per_peer"]["repeats"] == 4
    assert sm["agg_sec_per_peer"]["repeats"] == 4
    assert "repeat_transfers_after_first_rej" in sm["byz_repeat_rejections"]
    assert "isolated_single_rejections" in sm["honest_rejection_streaks"]
    assert all("wasted_transfer_rate" in rec and "train_sec_per_peer" in rec for rec in out["history"])

    sys_rows = summarize_system_directory(tmp_path)
    assert len(sys_rows) == 1
    md = format_system_markdown_report(sys_rows)
    assert "System Cost Summary" in md and "model_poison" in md
    exported = export_system_metrics_json(tmp_path, tmp_path / "system_metrics.json", job_id="123", commit="abc")
    assert exported["total_runs"] == 1 and len(exported["runs"][0]["curves"]["round_wasted_pct"]) == 4


def test_simulator_sketch_screening_and_commitment_verification() -> None:
    base_kwargs = dict(
        dataset="synthetic",
        n_nodes=10,
        samples_per_node=200,
        alpha_dir=5.0,
        val_split="iid",
        rounds=6,
        model_name="cnn2x2",
        topology="random",
        er_p=0.5,
        byzantine_frac=0.3,
        aggregator="trustgraph",
        val_grad_sign="descent",
        trustgraph_clip_norm=True,
        trustgraph_clip_mode="model",
        trustgraph_delta_mode="receiver",
        trustgraph_score_threshold=0.003,
        sketch_enabled=True,
        sketch_rows=5,
        sketch_width=4096,
        sketch_margin=0.0,
        sketch_verify=True,
        sketch_verify_tol=0.05,
        sketch_reciprocal=True,
        sketch_quarantine_rounds=2,
        device="cpu",
        eval_every=6,
        seed=11,
        verbose=False,
    )

    out_mp = run_experiment(ExperimentConfig(attack="model_poison", **base_kwargs))
    sm_mp = out_mp["summary"]["system_metrics"]["screening_metrics"]
    assert out_mp["summary"]["had_nan"] is False
    assert float(out_mp["summary"]["byz_accept_cumulative"]) == 0.0
    assert float(sm_mp["byz_screened_out_pct"]) > 50.0
    assert float(sm_mp["bandwidth_saved_pct"]) > 0.0
    assert sm_mp["reciprocal"] is True
    assert int(sm_mp["verify_rejected_edges"]) == 0

    out_sp = run_experiment(ExperimentConfig(attack="sketch_spoof", **base_kwargs))
    sm_sp = out_sp["summary"]["system_metrics"]["screening_metrics"]
    assert out_sp["summary"]["had_nan"] is False
    assert float(out_sp["summary"]["byz_accept_cumulative"]) == 0.0
    assert int(sm_sp["verify_rejected_edges"]) > 0
    assert int(sm_sp["quarantined_edges"]) > 0
    assert float(sm_sp["byz_screened_out_pct"]) > 30.0
    assert float(sm_sp["bandwidth_saved_pct"]) > 10.0
    assert int(sm_sp["quarantine_rounds"]) == 2


def test_simulator_quant_and_combined_sketch_compression() -> None:
    base_kwargs = dict(
        dataset="synthetic",
        n_nodes=8,
        samples_per_node=160,
        alpha_dir=5.0,
        val_split="iid",
        rounds=5,
        model_name="cnn2x2",
        topology="random",
        er_p=0.5,
        byzantine_frac=0.25,
        aggregator="trustgraph",
        val_grad_sign="descent",
        trustgraph_clip_norm=True,
        trustgraph_clip_mode="model",
        trustgraph_score_threshold=0.003,
        quant_enabled=True,
        quant_block_size=64,
        quant_verify_tol_floor=0.25,
        device="cpu",
        eval_every=5,
        seed=11,
        verbose=False,
    )

    for delta_mode in ("receiver", "sender"):
        for ef in (True, False):
            out = run_experiment(
                ExperimentConfig(
                    attack="model_poison",
                    trustgraph_delta_mode=delta_mode,
                    sketch_enabled=False,
                    quant_error_feedback=ef,
                    **base_kwargs,
                )
            )
            assert out["summary"]["had_nan"] is False
            assert float(out["summary"]["byz_accept_cumulative"]) == 0.0
            cm = out["summary"]["system_metrics"]["compression_metrics"]
            assert float(cm["compression_ratio"]) > 6.5
            assert float(cm["total_bandwidth_saved_pct"]) > 80.0
            assert "screening_metrics" not in out["summary"]["system_metrics"]

    # Combined screening + 4-bit compression under model_poison (no false verify rej) and sketch_spoof.
    for delta_mode in ("receiver", "sender"):
        out_mp = run_experiment(
            ExperimentConfig(
                attack="model_poison",
                trustgraph_delta_mode=delta_mode,
                sketch_enabled=True,
                sketch_rows=5,
                sketch_width=4096,
                sketch_margin=0.0,
                sketch_verify=True,
                sketch_verify_tol=0.05,
                quant_error_feedback=True,
                **base_kwargs,
            )
        )
        assert out_mp["summary"]["had_nan"] is False
        assert float(out_mp["summary"]["byz_accept_cumulative"]) == 0.0
        sm_mp = out_mp["summary"]["system_metrics"]
        assert int(sm_mp["screening_metrics"]["verify_rejected_edges"]) == 0
        assert float(sm_mp["compression_metrics"]["total_bandwidth_saved_pct"]) > 75.0

    out_sp = run_experiment(
        ExperimentConfig(
            attack="sketch_spoof",
            trustgraph_delta_mode="receiver",
            sketch_enabled=True,
            sketch_rows=5,
            sketch_width=4096,
            sketch_margin=0.0,
            sketch_verify=True,
            sketch_verify_tol=0.05,
            sketch_quarantine_rounds=2,
            quant_error_feedback=True,
            **base_kwargs,
        )
    )
    assert out_sp["summary"]["had_nan"] is False
    assert float(out_sp["summary"]["byz_accept_cumulative"]) == 0.0
    sm_sp = out_sp["summary"]["system_metrics"]
    assert int(sm_sp["screening_metrics"]["verify_rejected_edges"]) > 0
    assert int(sm_sp["screening_metrics"]["quarantined_edges"]) > 0
    assert float(sm_sp["compression_metrics"]["total_bandwidth_saved_pct"]) > 75.0


def test_sketch_rejects_euclidean_or_no_relu() -> None:
    with pytest.raises(ValueError, match="cosine"):
        ExperimentConfig(sketch_enabled=True, trustgraph_metric="euclidean").sketch_config()
    with pytest.raises(ValueError, match="trustgraph_use_relu"):
        ExperimentConfig(sketch_enabled=True, trustgraph_use_relu=False).sketch_config()


def test_simulator_quarantined_label_flip_attacker_stops_receiving(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, dict[int, bool] | None]] = []
    orig_pull = LocalTransport.pull_payloads

    def _spy_pull(self, peer_id, neighbors, payload, request_map, **kwargs):
        calls.append((peer_id, kwargs.get("peer_allow_send")))
        return orig_pull(self, peer_id, neighbors, payload, request_map, **kwargs)

    monkeypatch.setattr(LocalTransport, "pull_payloads", _spy_pull)

    out = run_experiment(
        ExperimentConfig(
            dataset="synthetic",
            n_nodes=4,
            samples_per_node=80,
            alpha_dir=0.5,
            val_split="iid",
            rounds=3,
            model_name="cnn2x2",
            topology="random",
            er_p=1.0,
            byzantine_frac=0.25,
            attack="label_flip_all",
            byz_local_epochs=2,
            aggregator="trustgraph",
            val_grad_sign="descent",
            trustgraph_clip_norm=True,
            trustgraph_clip_mode="model",
            trustgraph_delta_mode="receiver",
            sketch_enabled=True,
            sketch_rows=5,
            sketch_width=4096,
            sketch_reciprocal=True,
            sketch_quarantine_rounds=5,
            sketch_quarantine_streak=1,
            device="cpu",
            eval_every=3,
            seed=11,
            verbose=False,
        )
    )
    byz_ids = set(out["summary"]["topology"]["byzantine_ids"])
    byz_calls = [allow for pid, allow in calls if pid in byz_ids]
    assert len(byz_calls) == 3
    assert any(allow is not None and not all(allow.values()) for allow in byz_calls)


def test_run_experiment_rejects_zero_benign_peers() -> None:
    with pytest.raises(ValueError, match="at least 1 benign peer"):
        run_experiment(
            ExperimentConfig(
                dataset="synthetic",
                n_nodes=4,
                samples_per_node=20,
                rounds=1,
                model_name="cnn2x2",
                attack="model_poison",
                byzantine_frac=1.0,
                device="cpu",
                verbose=False,
            )
        )


def test_simulator_combined_sketch_quant_peer_refused_accounting() -> None:
    out = run_experiment(
        ExperimentConfig(
            dataset="synthetic",
            n_nodes=4,
            samples_per_node=80,
            alpha_dir=0.05,
            val_split="local",
            rounds=5,
            model_name="cnn2x2",
            topology="random",
            er_p=1.0,
            byzantine_frac=0.0,
            attack="none",
            aggregator="trustgraph",
            val_grad_sign="descent",
            trustgraph_clip_norm=True,
            trustgraph_clip_mode="model",
            trustgraph_delta_mode="receiver",
            trustgraph_score_threshold=-0.05,
            sketch_enabled=True,
            sketch_rows=5,
            sketch_width=4096,
            sketch_margin=0.0,
            sketch_verify=True,
            sketch_quarantine_rounds=4,
            sketch_quarantine_streak=1,
            sketch_reciprocal=True,
            quant_enabled=True,
            quant_block_size=64,
            quant_error_feedback=True,
            quant_verify_tol_floor=0.25,
            device="cpu",
            eval_every=5,
            seed=7,
            verbose=False,
        )
    )
    summary = out["summary"]
    assert summary["had_nan"] is False
    sm = summary["system_metrics"]
    scr = sm["screening_metrics"]
    cm = sm["compression_metrics"]
    assert int(scr["peer_refused_edges"]) > 0
    assert int(scr["verify_rejected_edges"]) == 0
    assert float(cm["total_bandwidth_saved_pct"]) > 75.0


def test_simulator_v2_commit_reveal_adaptive_spoof_alie_and_baselines() -> None:
    base = dict(
        dataset="synthetic",
        n_nodes=4,
        samples_per_node=80,
        alpha_dir=5.0,
        val_split="iid",
        rounds=3,
        model_name="cnn2x2_gn",
        topology="random",
        er_p=1.0,
        byzantine_frac=0.25,
        aggregator="trustgraph",
        val_grad_sign="descent",
        trustgraph_clip_norm=True,
        trustgraph_clip_mode="model",
        trustgraph_delta_mode="receiver",
        trustgraph_score_threshold=0.0,
        device="cpu",
        eval_every=3,
        seed=13,
        verbose=False,
    )

    # Adaptive nullspace spoof defeats deterministic v1 (0 verify rejections across 4 rounds)
    # but is caught by v2 commit-reveal on round 0.
    out_det = run_experiment(
        ExperimentConfig(
            attack="adaptive_sketch_spoof",
            sketch_enabled=True,
            sketch_rows=5,
            sketch_width=1024,
            sketch_commit_reveal=False,
            sketch_verify=True,
            sketch_verify_tol=1e-3,
            **{**base, "rounds": 4, "seed": 42},
        )
    )
    assert out_det["summary"]["had_nan"] is False
    assert int(out_det["summary"]["system_metrics"]["screening_metrics"]["verify_rejected_edges"]) == 0

    out_cr = run_experiment(
        ExperimentConfig(
            attack="adaptive_sketch_spoof",
            sketch_enabled=True,
            sketch_rows=5,
            sketch_width=1024,
            sketch_commit_reveal=True,
            sketch_adaptive_margin_z=1.0,
            sketch_skip_quarantined=True,
            sketch_escalate_cosine_quarantine=True,
            sketch_shadow_probation_check=True,
            sketch_verify=True,
            sketch_verify_tol=1e-3,
            sketch_quarantine_rounds=5,
            quant_enabled=True,
            quant_mode="block_q4",
            quant_bits=4,
            quant_error_feedback=True,
            quant_preserve_small_tensors=True,
            quant_analytical_verify_bound=True,
            **base,
        )
    )
    assert out_cr["summary"]["had_nan"] is False
    scr_cr = out_cr["summary"]["system_metrics"]["screening_metrics"]
    cm_cr = out_cr["summary"]["system_metrics"]["compression_metrics"]
    assert int(scr_cr["verify_rejected_edges"]) == 3
    assert int(scr_cr["quarantined_edges"]) >= 4
    assert float(out_cr["summary"]["byz_accept_cumulative"]) == 0.0
    assert float(cm_cr["total_bandwidth_saved_pct"]) > 80.0

    # Baselines (block_q8 and matched-budget Top-k + EF) and ALIE attack all run cleanly without NaN.
    for q_mode, q_bits in (("block_q8", 8), ("topk", 4)):
        out_b = run_experiment(
            ExperimentConfig(
                attack="alie",
                sketch_enabled=True,
                sketch_rows=5,
                sketch_width=1024,
                sketch_commit_reveal=True,
                sketch_skip_quarantined=True,
                quant_enabled=True,
                quant_mode=q_mode,
                quant_bits=q_bits,
                quant_error_feedback=True,
                quant_preserve_small_tensors=(q_mode == "block_q8"),
                quant_analytical_verify_bound=(q_mode == "block_q8"),
                quant_verify_tol_floor=(0.80 if q_mode == "topk" else 0.25),
                **base,
            )
        )
        assert out_b["summary"]["had_nan"] is False
        assert int(out_b["summary"]["system_metrics"]["screening_metrics"]["verify_rejected_edges"]) == 0
        assert float(out_b["summary"]["fpr_cumulative"]) < 0.50
        cm_b = out_b["summary"]["system_metrics"]["compression_metrics"]
        assert cm_b["mode"] == q_mode
        assert float(cm_b["total_bandwidth_saved_pct"]) > 65.0
