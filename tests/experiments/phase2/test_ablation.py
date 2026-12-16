from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import experiments.phase2.ablation as ablation_mod
from experiments.phase2.ablation import (
    ANCHORS,
    ARM_NAMES,
    ATTACKS,
    SEEDS,
    _summary_metrics,
    build_v100_manifest,
    collect_ablation_data,
    format_ablation_report,
    run_v100_batch,
    write_v100_manifest,
)
from experiments.phase2.suites import build_ablation_runs, build_suite_runs
from src.simulator import ExperimentConfig


def test_ablation_matrix_is_matched_and_quarantine_is_nested() -> None:
    smoke = build_suite_runs("ablation_smoke", ExperimentConfig(dataset="synthetic"))
    assert len(smoke) == 12
    assert all(cfg.rounds == 2 and cfg.n_nodes == 4 for _, cfg in smoke)
    for anchor in ANCHORS:
        runs = build_ablation_runs(ExperimentConfig(), anchor)
        assert len(runs) == 36
        assert len({name for name, _ in runs}) == 36
        for attack in ATTACKS:
            arms = {name.split("__")[1]: cfg for name, cfg in runs if name.split("/")[1].startswith(f"{attack}__")}
            assert set(arms) == set(ARM_NAMES)
            for arm, cfg in arms.items():
                assert cfg.attack == attack
                assert cfg.trustgraph_delta_mode == anchor
                assert cfg.rounds == 25 and cfg.val_split == "iid"
                assert cfg.trustgraph_score_threshold == 0.003
                assert cfg.quant_enabled == (arm in {"q4", "q4_sketch", "full"})
                assert cfg.sketch_enabled == (arm in {"sketch", "sketch_quarantine", "q4_sketch", "full"})
                if arm in {"sketch", "q4_sketch"}:
                    assert cfg.sketch_quarantine_rounds == 0
                    assert cfg.sketch_quarantine_streak == 0
                if arm in {"sketch_quarantine", "full"}:
                    assert cfg.sketch_quarantine_rounds == 10
                    assert cfg.sketch_quarantine_streak == 4


def test_v100_manifest_has_36_two_run_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = build_v100_manifest(tmp_path / "outputs", "abc123", str(tmp_path / "cifar"))
    entries = manifest["entries"]
    assert len(entries) == 72
    assert len({e["tag"] for e in entries}) == 72
    assert {e["batch"] for e in entries} == set(range(36))
    assert all(sum(e["batch"] == b for e in entries) == 2 for b in range(36))
    assert all(e["config"]["n_nodes"] == 4 for e in entries)
    assert all(e["config"]["er_p"] == 1.0 for e in entries)
    assert all(e["config"]["data_dir"] == str(tmp_path / "cifar") for e in entries)
    manifest_path = tmp_path / "manifest.json"
    write_v100_manifest(manifest, manifest_path)
    assert all(Path(e["config_path"]).exists() for e in entries)
    calls: list[list[str]] = []
    monkeypatch.setattr(ablation_mod.subprocess, "check_output", lambda *args, **kwargs: "abc123\n" if args[0][1] == "rev-parse" else "")
    monkeypatch.setattr(ablation_mod.subprocess, "run", lambda command, **kwargs: calls.append(command))
    run_v100_batch(manifest_path, 0)
    assert len(calls) == 2
    assert all(cmd[:4] == ["srun", "--nodes=2", "--ntasks=4", "--ntasks-per-node=2"] for cmd in calls)
    with pytest.raises(FileNotFoundError, match="Missing ablation run"):
        collect_ablation_data(tmp_path / "missing", manifest)


def test_exporter_uses_existing_phase2_wire_and_latency_definitions() -> None:
    repo = Path(__file__).resolve().parents[3]
    data = json.loads((repo / "report/data/phase2_v2_v100_2node.json").read_text(encoding="utf-8"))
    summary = next(r for r in data["runs"] if r["label"] == "4p_none_rxdelta_v2_full")
    metrics = _summary_metrics(summary, [])
    assert metrics["wire_mb_per_peer_round"] == pytest.approx(19.57, abs=0.01)
    assert metrics["round_latency_sec"] == pytest.approx(2.486, abs=0.02)
    assert metrics["round_repeats"] == 25
    assert metrics["total_wall_sec"] == pytest.approx(summary["total_wall_sec"])


def test_report_computes_paired_differences_without_mixing_anchors() -> None:
    def metrics(arm: str, anchor: str) -> dict[str, float | int]:
        idx = ARM_NAMES.index(arm)
        anchor_offset = 10 if anchor == "sender" else 0
        return {
            "final_acc_pct": 90.0 + idx,
            "cons_acc_pct": 92.0 + idx,
            "fpr_pct": 8.0 + idx,
            "byz_accept_pct": 20.0 - idx,
            "wire_mb_per_peer_round": 100.0 + anchor_offset - 10.0 * idx,
            "sketch_control_mb_per_peer_round": 1.0,
            "payload_mb_per_peer_round": 99.0 + anchor_offset - 10.0 * idx,
            "total_received_gb_benign": 2.0,
            "round_latency_sec": 3.0 - 0.1 * idx,
            "round_latency_range_sec": [2.0, 4.0],
            "total_wall_sec": 100.0 - idx,
            "quarantined_edges": idx,
            "verify_rejected_edges": 0,
            "had_nan": False,
            "accuracy_history": [{"round": i, "final_acc_pct": 90.0 + idx, "cons_acc_pct": 92.0 + idx}
                                 for i in (0, 4, 9, 14, 19, 24)],
        }
    octave = {"commit": "abc", "runs": [
        {"anchor": anchor, "attack": attack, "arm": arm, "seed": seed, "slurm_job_id": "a100-job",
         "metrics": metrics(arm, anchor)}
        for anchor in ANCHORS for attack in ATTACKS for arm in ARM_NAMES for seed in SEEDS
    ]}
    v100 = {"commit": "abc", "runs": [
        {"anchor": anchor, "attack": attack, "arm": arm, "slurm_job_id": "v100-job",
         "metrics": metrics(arm, anchor)}
        for anchor in ANCHORS for attack in ATTACKS for arm in ARM_NAMES
    ]}
    report = format_ablation_report(octave, v100)
    assert "`receiver` | `none` | quarantine on FP32 | 1.00 ± 0.00 | -10.00 ± 0.00 | -0.100" in report
    assert report.count("| `none` | `basic` |") == 4  # Main tables and checkpoint tables for two anchors.


def test_exporter_accepts_only_a_complete_matched_run_tree(tmp_path: Path) -> None:
    commit = "record-commit"
    octave_root = tmp_path / "octave"
    manifest = build_v100_manifest(tmp_path / "v100", commit, str(tmp_path / "cifar"))

    def write_run(path: Path, cfg: ExperimentConfig, distributed: bool) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        scr = {"wire_mb_per_peer_round_screened": 8.0, "sketch_mb_per_peer_round": 1.0,
               "quarantined_edges": 0, "verify_rejected_edges": 0, "peer_refused_edges": 0,
               "pulled_edges": 10} if cfg.sketch_enabled else None
        comp = {"wire_mb_per_peer_round_actual": 4.0,
                "quant_sec_per_peer": {"median": 0.01}} if cfg.quant_enabled else None
        sm: dict[str, object] = {
            "rx_mb_per_peer_round": 10.0, "total_transfers": 10,
            "train_sec_per_peer": {"median": 1.0},
            "val_grad_sec_per_peer": {"median": 0.1},
            "agg_sec_per_peer": {"median": 0.01},
        }
        if scr is not None:
            sm["screening_metrics"] = scr
        if comp is not None:
            sm["compression_metrics"] = comp
        if distributed:
            sm["measured_transport_sec"] = {
                "d2h_sec_per_peer": {"median": 0.01},
                "net_sec_per_peer": {"median": 0.2, "min": 0.1, "max": 0.3, "repeats": 25},
                "h2d_sec_per_peer": {"median": 0.01},
            }
        summary = {
            "git_commit": commit, "config": asdict(cfg), "system_metrics": sm,
            "slurm_job_id": "12345", "hostname": "test-node",
            "final_benign_test_acc_mean": 0.9, "final_consensus_test_acc": 0.92,
            "fpr_cumulative": 0.1, "byz_accept_cumulative": 0.2,
            "best_round": 24, "had_nan": False, "total_wall_sec": 50.0,
        }
        path.write_text(json.dumps(summary), encoding="utf-8")
        history = []
        for i in range(25):
            rec = {"round": i, "train_sec_per_peer": 1.0, "val_grad_sec_per_peer": 0.1,
                   "agg_sec_per_peer": 0.01, "net_sec_per_peer": 0.2}
            if i in {0, 4, 9, 14, 19, 24}:
                rec.update({"benign_test_acc_mean": 0.9, "consensus_test_acc": 0.92})
            history.append(rec)
        path.with_name("history.jsonl").write_text(
            "\n".join(json.dumps(h) for h in history) + "\n", encoding="utf-8"
        )

    for anchor in ANCHORS:
        suite = "ablation_50k_rxdelta" if anchor == "receiver" else "ablation_50k_sender"
        for seed in SEEDS:
            for name, cfg in build_ablation_runs(ExperimentConfig(seed=seed), anchor):
                write_run(octave_root / suite / name / f"seed_{seed}" / "summary.json", replace(cfg, seed=seed), False)
    for entry in manifest["entries"]:
        write_run(Path(entry["summary_path"]), ExperimentConfig(**entry["config"]), True)
    octave, v100 = collect_ablation_data(octave_root, manifest)
    assert len(octave["runs"]) == 216
    assert len(v100["runs"]) == 72
    assert "## Paired component effects" in format_ablation_report(octave, v100)
