from __future__ import annotations

from dataclasses import asdict

import pytest

from experiments.phase1.summarize import method_label
from experiments.phase2.suites import build_suite_runs
from src.simulator import ExperimentConfig


def test_phase2_suite_counts_and_uniqueness() -> None:
    expected = {
        "screening_smoke": 4,
        "screening_50k": 10,
        "screening_50k_sender": 10,
        "screening_margin_sweep": 8,
        "quant_smoke": 4,
        "quant_50k": 10,
        "v2_smoke": 4,
        "v2_50k": 12,
        "v2_baselines_50k": 12,
        "v2_adaptive_50k": 4,
    }
    for suite_name, count in expected.items():
        runs = build_suite_runs(suite_name, ExperimentConfig())
        assert len(runs) == count
        assert len({name for name, _ in runs}) == count
        keys = {
            (
                cfg.topology,
                cfg.attack,
                int(round(cfg.byzantine_frac * 100)),
                method_label(asdict(cfg)),
            )
            for _, cfg in runs
        }
        assert len(keys) == count

    rx_runs = dict(build_suite_runs("screening_50k", ExperimentConfig()))
    assert rx_runs["screening_50k/model_poison__unscreened"].sketch_enabled is False
    assert rx_runs["screening_50k/model_poison__screened"].sketch_enabled is True
    assert rx_runs["screening_50k/sketch_spoof__screened"].attack == "sketch_spoof"
    assert rx_runs["screening_50k/sketch_spoof__screened"].trustgraph_delta_mode == "receiver"

    sender_runs = dict(build_suite_runs("screening_50k_sender", ExperimentConfig()))
    assert sender_runs["screening_50k_sender/model_poison__screened"].trustgraph_delta_mode == "sender"

    q_smoke = dict(build_suite_runs("quant_smoke", ExperimentConfig()))
    assert q_smoke["quant_smoke/model_poison__fp32"].quant_enabled is False
    assert q_smoke["quant_smoke/model_poison__q4_ef"].quant_enabled is True
    assert q_smoke["quant_smoke/model_poison__q4_ef"].quant_error_feedback is True
    assert q_smoke["quant_smoke/model_poison__q4_noef"].quant_error_feedback is False
    assert q_smoke["quant_smoke/model_poison__sketch_q4_ef"].sketch_enabled is True

    q_50k = dict(build_suite_runs("quant_50k", ExperimentConfig()))
    assert q_50k["quant_50k/sketch_spoof__sketch_q4_ef"].sketch_enabled is True
    assert q_50k["quant_50k/sketch_spoof__sketch_q4_ef"].quant_enabled is True

    v2_50k = dict(build_suite_runs("v2_50k", ExperimentConfig()))
    full_cfg = v2_50k["v2_50k/model_poison__v2_full"]
    assert full_cfg.sketch_commit_reveal is True
    assert full_cfg.sketch_skip_quarantined is True
    assert full_cfg.sketch_shadow_probation_check is True
    assert full_cfg.quant_preserve_small_tensors is True
    assert full_cfg.quant_analytical_verify_bound is True

    v2_base = dict(build_suite_runs("v2_baselines_50k", ExperimentConfig()))
    assert v2_base["v2_baselines_50k/model_poison__q8_ef"].quant_mode == "block_q8"
    assert v2_base["v2_baselines_50k/model_poison__topk_ef"].quant_mode == "topk"
    assert v2_base["v2_baselines_50k/model_poison__topk_ef"].quant_verify_tol_floor == 0.80
    assert v2_base["v2_baselines_50k/model_poison__v2_sketch_topk_ef"].quant_verify_tol_floor == 0.80

    v2_adapt = dict(build_suite_runs("v2_adaptive_50k", ExperimentConfig()))
    assert v2_adapt["v2_adaptive_50k/adaptive_sketch_spoof__v1_det_fp32"].sketch_commit_reveal is False
    assert v2_adapt["v2_adaptive_50k/adaptive_sketch_spoof__v2_full_q4"].sketch_commit_reveal is True

    with pytest.raises(ValueError, match="Unknown suite"):
        build_suite_runs("unknown_phase2_suite", ExperimentConfig())
