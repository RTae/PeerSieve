from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from experiments.phase2 import run as run_cli


def test_phase2_typer_cli_subcommands_and_single_run(tmp_path: Path) -> None:
    runner = CliRunner()
    root_help = runner.invoke(run_cli.app, ["--help"])
    assert root_help.exit_code == 0
    assert "--install-completion" not in root_help.stdout
    for cmd in ("single", "suite", "distributed", "list-suites"):
        assert cmd in root_help.stdout
        sub_help = runner.invoke(run_cli.app, [cmd, "--help"])
        assert sub_help.exit_code == 0
        assert "Args:" not in sub_help.stdout

    suites_out = runner.invoke(run_cli.app, ["list-suites"])
    assert suites_out.exit_code == 0
    assert "screening_50k" in suites_out.output

    res = runner.invoke(
        run_cli.app,
        [
            "single",
            "--preset",
            "cnn_10k",
            "--dataset",
            "synthetic",
            "--model",
            "cnn2x2",
            "--n-nodes",
            "4",
            "--samples-per-node",
            "20",
            "--rounds",
            "2",
            "--attack",
            "model_poison",
            "--byzantine-frac",
            "0.25",
            "--delta-mode",
            "receiver",
            "--eval-every",
            "2",
            "--device",
            "cpu",
            "--seed",
            "42",
            "--quiet",
            "--output-root",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output
    matches = list((tmp_path / "single").glob("*_rxdelta_sketch/seed_42/summary.json"))
    assert len(matches) == 1
    summary = json.loads(matches[0].read_text(encoding="utf-8"))
    assert summary["config"]["sketch_enabled"] is True
    assert "screening_metrics" in summary["system_metrics"]

    res_q = runner.invoke(
        run_cli.app,
        [
            "single",
            "--preset",
            "cnn_10k",
            "--dataset",
            "synthetic",
            "--model",
            "cnn2x2",
            "--n-nodes",
            "4",
            "--samples-per-node",
            "20",
            "--rounds",
            "2",
            "--attack",
            "model_poison",
            "--byzantine-frac",
            "0.25",
            "--delta-mode",
            "receiver",
            "--quant",
            "--quant-block-size",
            "64",
            "--quant-ef",
            "--eval-every",
            "2",
            "--device",
            "cpu",
            "--seed",
            "42",
            "--quiet",
            "--output-root",
            str(tmp_path),
        ],
    )
    assert res_q.exit_code == 0, res_q.output
    matches_q = list((tmp_path / "single").glob("*_rxdelta_sketch_q4/seed_42/summary.json"))
    assert len(matches_q) == 1
    summary_q = json.loads(matches_q[0].read_text(encoding="utf-8"))
    assert summary_q["config"]["sketch_enabled"] is True
    assert summary_q["config"]["quant_enabled"] is True
    assert "screening_metrics" in summary_q["system_metrics"]
    assert "compression_metrics" in summary_q["system_metrics"]

    # Passing --config with sketch_enabled=false must preserve False unless --sketch is given.
    cfg_no_sk = tmp_path / "no_sketch.json"
    cfg_no_sk.write_text(
        json.dumps(
            {
                "dataset": "synthetic",
                "model_name": "cnn2x2",
                "n_nodes": 4,
                "samples_per_node": 20,
                "rounds": 1,
                "sketch_enabled": False,
            }
        ),
        encoding="utf-8",
    )
    res_nosk = runner.invoke(
        run_cli.app,
        [
            "single",
            "--config",
            str(cfg_no_sk),
            "--eval-every",
            "1",
            "--device",
            "cpu",
            "--seed",
            "42",
            "--quiet",
            "--output-root",
            str(tmp_path / "from_nosk"),
        ],
    )
    assert res_nosk.exit_code == 0, res_nosk.output
    nosk_matches = list((tmp_path / "from_nosk" / "single").glob("*/seed_42/summary.json"))
    assert len(nosk_matches) == 1
    nosk_summary = json.loads(nosk_matches[0].read_text(encoding="utf-8"))
    assert nosk_summary["config"]["sketch_enabled"] is False
    assert "screening_metrics" not in nosk_summary["system_metrics"]
