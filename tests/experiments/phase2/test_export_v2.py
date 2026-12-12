from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from experiments.phase2 import export_v2_octave
from experiments.phase2.suites import build_suite_runs
from src.simulator import ExperimentConfig


def _write_fake_summary(
    root: Path,
    run_name: str,
    cfg: ExperimentConfig,
    seed: int,
    *,
    acc: float,
    byz_acc: float,
    wire_actual: float,
    vrej: int = 0,
    qed: int = 0,
) -> None:
    d = root / run_name / f"seed_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    cfg_dict = dict(cfg.__dict__)
    cfg_dict["seed"] = seed
    unscr = 289.23 if cfg.attack == "none" else 274.75
    saved = round(100.0 * (1.0 - wire_actual / unscr), 2)
    sm: dict[str, object] = {
        "rx_mb_per_peer_round": unscr,
        "peak_gpu_alloc_mib": 18432.0,
        "peak_gpu_reserved_mib": 20480.0,
    }
    if cfg.sketch_enabled:
        sm["screening_metrics"] = {
            "wire_mb_per_peer_round_unscreened": unscr,
            "wire_mb_per_peer_round_screened": wire_actual,
            "sketch_mb_per_peer_round": 1.85,
            "bandwidth_saved_pct": saved,
            "benign_screened_out_pct": 8.5,
            "byz_screened_out_pct": None if cfg.attack == "none" else 88.0,
            "quarantined_edges": qed,
            "verify_rejected_edges": vrej,
            "peer_refused_edges": 0,
            "sketch_sec_per_peer": {"median": 0.012},
        }
    if cfg.quant_enabled:
        ratio = 3.756 if cfg.quant_mode == "block_q8" else (7.111 if cfg.quant_mode == "topk" else 7.074)
        sm["compression_metrics"] = {
            "mode": cfg.quant_mode,
            "compression_ratio": ratio,
            "wire_mb_per_peer_round_fp32_unscreened": unscr,
            "wire_mb_per_peer_round_actual": wire_actual,
            "total_bandwidth_saved_pct": saved,
            "quant_sec_per_peer": {"median": 0.018},
        }
    summary = {
        "config": cfg_dict,
        "total_wall_sec": 280.0 + seed,
        "had_nan": False,
        "final_benign_test_acc_mean": acc,
        "final_consensus_test_acc": min(acc + 0.012, 0.99),
        "fpr_cumulative": 0.085,
        "byz_accept_cumulative": byz_acc,
        "mean_benign_score": 0.095,
        "mean_byz_score": None if cfg.attack == "none" else -0.04,
        "system_metrics": sm,
    }
    (d / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def populate_synthetic_v2_octave_outputs(root: Path, seeds: tuple[int, ...] = (42, 43)) -> None:
    """Create a complete synthetic v2 octave output tree covering all 28 configs across 3 suites."""
    for suite_name in export_v2_octave.V2_OCTAVE_SUITES:
        for run_name, cfg in build_suite_runs(suite_name, ExperimentConfig()):
            for seed in seeds:
                # Mirror `run.py suite` layout `<root>/<suite>/<run_name>/seed_<id>/summary.json`.
                nested_root = root / suite_name
                is_q8 = cfg.quant_enabled and cfg.quant_mode == "block_q8"
                is_fp32 = not cfg.quant_enabled
                if is_fp32:
                    wire = 250.0 if not cfg.sketch_commit_reveal else 160.0
                elif is_q8:
                    wire = 66.0 if cfg.sketch_enabled else 73.0
                else:
                    wire = 25.5 if cfg.sketch_enabled else 38.8
                is_adapt_det = run_name.endswith("v1_det_fp32")
                is_spoof = cfg.attack in {"sketch_spoof", "adaptive_sketch_spoof"}
                byz_acc = 0.45 if is_adapt_det else (0.0 if (is_spoof and cfg.sketch_enabled) else (0.0 if cfg.attack in {"none", "random_noise"} else 0.20))
                vrej = 60 if (is_spoof and cfg.sketch_enabled and not is_adapt_det) else 0
                qed = 700 if (is_spoof and cfg.sketch_enabled and not is_adapt_det) else (450 if cfg.sketch_enabled and cfg.attack != "none" else 0)
                acc = 0.919 if cfg.attack == "none" else (0.905 if cfg.quant_mode != "topk" else 0.892)
                acc += 0.001 * (seed - 42)
                _write_fake_summary(nested_root, run_name, cfg, seed, acc=acc, byz_acc=byz_acc, wire_actual=wire, vrej=vrej, qed=qed)


def test_export_v2_octave_collects_all_suites_and_formats_markdown(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_octave"
    populate_synthetic_v2_octave_outputs(raw_dir, seeds=(42, 43))

    out_json = tmp_path / "phase2_v2_octave_50k_3seed.json"
    out_md = tmp_path / "v2_octave_tables.md"
    runner = CliRunner()
    res = runner.invoke(
        export_v2_octave.app,
        [
            "--input-dir",
            str(raw_dir),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--commit",
            "6534789",
            "--slurm-jobs",
            "332081,332082,332083",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["total_runs"] == 56  # 28 configs x 2 seeds
    assert data["nan_runs"] == 0
    assert data["slurm_jobs"] == ["332081", "332082", "332083"]
    assert len(data["suites"]["v2_50k"]["aggregated"]) == 12
    assert len(data["suites"]["v2_baselines_50k"]["aggregated"]) == 12
    assert len(data["suites"]["v2_adaptive_50k"]["aggregated"]) == 4

    md = out_md.read_text(encoding="utf-8")
    assert "### 5.1" in md and "### 5.2" in md and "### 5.3" in md
    assert "`alie__v2_full`" in md
    assert "`adaptive_sketch_spoof__v2_cr_fp32`" in md
