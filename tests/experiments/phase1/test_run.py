from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from experiments.phase1 import plot_figures, run as run_cli, summarize
from src.simulator import ExperimentConfig


def test_parse_seeds_coerce_value_and_config_layering(tmp_path: Path) -> None:
    assert run_cli._parse_seeds(["42,43", " 44 "]) == [42, 43, 44]
    with pytest.raises(typer.BadParameter):
        run_cli._parse_seeds(["abc"])
    with pytest.raises(typer.BadParameter):
        run_cli._parse_seeds([""])

    assert run_cli._coerce_value("augment", "true", bool) is True
    assert run_cli._coerce_value("augment", "0", bool) is False
    assert run_cli._coerce_value("rounds", "15", int) == 15
    assert run_cli._coerce_value("lr", "0.05", float) == 0.05
    with pytest.raises(typer.BadParameter):
        run_cli._coerce_value("augment", "maybe", bool)
    with pytest.raises(typer.BadParameter):
        run_cli._coerce_value("rounds", "ten", int)

    cfg_file = tmp_path / "base.json"
    cfg_file.write_text(json.dumps({"rounds": 12, "er_p": 0.6, "lr": 0.02}), encoding="utf-8")
    resolved = run_cli._resolve_config(
        preset="resnet18_50k",
        config_file=cfg_file,
        direct_overrides={"rounds": 8, "attack": None},
        set_items=["er_p=0.9", "augment=false"],
        quiet=True,
    )
    assert resolved.model_name == "resnet18_pretrained"
    assert resolved.lr == 0.02
    assert resolved.rounds == 8
    assert resolved.er_p == 0.9
    assert resolved.augment is False
    assert resolved.verbose is False

    with pytest.raises(typer.BadParameter, match="Expected --set key=value"):
        run_cli._resolve_config("cnn_10k", None, {}, ["bad_override"], quiet=False)
    with pytest.raises(typer.BadParameter, match="Unknown config field"):
        run_cli._resolve_config("cnn_10k", None, {}, ["not_a_field=1"], quiet=False)

    bad_list = tmp_path / "list.json"
    bad_list.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="JSON object"):
        run_cli._resolve_config("cnn_10k", bad_list, {}, [], quiet=False)

    bad_key = tmp_path / "bad_key.json"
    bad_key.write_text(json.dumps({"typo_field": 1}), encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="Unknown config field"):
        run_cli._resolve_config("cnn_10k", bad_key, {}, [], quiet=False)

    tag_rx = run_cli._run_tag(run_cli._resolve_config("cnn_10k", None, {"trustgraph_delta_mode": "receiver"}, [], quiet=False))
    assert tag_rx.endswith("_descent_rxdelta")

    t_2p = run_cli._run_tag(ExperimentConfig(n_nodes=2, sketch_enabled=True, sketch_margin=0.0, val_split="local"))
    t_4p = run_cli._run_tag(ExperimentConfig(n_nodes=4, sketch_enabled=True, sketch_margin=0.0, val_split="local"))
    t_margin = run_cli._run_tag(ExperimentConfig(n_nodes=4, sketch_enabled=True, sketch_margin=0.02, val_split="local"))
    t_val = run_cli._run_tag(ExperimentConfig(n_nodes=4, sketch_enabled=True, sketch_margin=0.02, val_split="iid"))
    assert len({t_2p, t_4p, t_margin, t_val}) == 4


def test_typer_cli_subcommands_and_single_run(tmp_path: Path) -> None:
    runner = CliRunner()
    root_help = runner.invoke(run_cli.app, ["--help"])
    assert root_help.exit_code == 0
    assert "--install-completion" not in root_help.stdout
    for cmd in ("single", "suite", "distributed", "transfer-bench", "list-suites"):
        assert cmd in root_help.stdout
        sub_help = runner.invoke(run_cli.app, [cmd, "--help"])
        assert sub_help.exit_code == 0
        assert "Args:" not in sub_help.stdout

    suites_out = runner.invoke(run_cli.app, ["list-suites"])
    assert suites_out.exit_code == 0

    for sub_app in (summarize.app, plot_figures.app):
        help_res = runner.invoke(sub_app, ["--help"])
        assert help_res.exit_code == 0
        assert "Args:" not in help_res.stdout
        assert "--install-completion" not in help_res.stdout

    single_res = runner.invoke(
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
            "--val-grad-sign",
            "descent",
            "--set",
            "er_p=0.5",
            "--set",
            "grad_clip_norm=5.0",
            "--eval-every",
            "2",
            "--device",
            "cpu",
            "--seeds",
            "42,43",
            "--quiet",
            "--output-root",
            str(tmp_path),
        ],
    )
    assert single_res.exit_code == 0, single_res.output
    saved_cfg_path: Path | None = None
    for seed in (42, 43):
        matches = list((tmp_path / "single").glob(f"*/seed_{seed}/summary.json"))
        assert len(matches) == 1
        assert (matches[0].parent / "run.log").exists()
        saved_cfg_path = matches[0].parent / "config.json"
        saved_cfg = json.loads(saved_cfg_path.read_text(encoding="utf-8"))["config"]
        assert saved_cfg["er_p"] == 0.5
        assert saved_cfg["grad_clip_norm"] == 5.0
        assert saved_cfg["val_grad_sign"] == "descent"

    assert saved_cfg_path is not None
    replay_res = runner.invoke(
        run_cli.app,
        [
            "single",
            "--config",
            str(saved_cfg_path),
            "--rounds",
            "1",
            "--seed",
            "99",
            "--quiet",
            "--output-root",
            str(tmp_path / "from_cfg"),
        ],
    )
    assert replay_res.exit_code == 0, replay_res.output
    replay_matches = list((tmp_path / "from_cfg" / "single").glob("*/seed_99/config.json"))
    assert len(replay_matches) == 1
    replay_cfg = json.loads(replay_matches[0].read_text(encoding="utf-8"))["config"]
    assert replay_cfg["rounds"] == 1
    assert replay_cfg["er_p"] == 0.5
    assert replay_cfg["grad_clip_norm"] == 5.0


def test_execute_suite_static_sharding_with_skip_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    toy_registry = {
        "toy": lambda base: [(f"j{k}", base) for k in range(4)],
    }
    monkeypatch.setattr(run_cli, "prepare_dataset", lambda cfg: object())

    def _fake_run(cfg: ExperimentConfig, preloaded_data=None):
        ran.append(Path(cfg.output_dir).parent.name)
        return {
            "summary": {
                "config": {"seed": cfg.seed},
                "final_benign_test_acc_mean": 0.9,
                "final_consensus_test_acc": 0.9,
                "fpr_cumulative": 0.0,
                "byz_accept_cumulative": 0.0,
                "mean_benign_score": 0.5,
                "mean_byz_score": None,
            }
        }

    monkeypatch.setattr(run_cli, "run_experiment", _fake_run)

    # Mark j0 (shard 0) and j1 (shard 1) complete; shard 1 runs only j3 and preserves j1 in its summary JSON.
    for done_name, acc in (("j0", 0.5), ("j1", 0.8)):
        done_file = tmp_path / "toy" / done_name / "seed_42" / "summary.json"
        done_file.parent.mkdir(parents=True, exist_ok=True)
        done_file.write_text(
            json.dumps(
                {
                    "config": {"seed": 42},
                    "final_benign_test_acc_mean": acc,
                    "final_consensus_test_acc": acc,
                    "fpr_cumulative": 0.0,
                    "byz_accept_cumulative": 0.0,
                    "mean_benign_score": 0.4,
                    "mean_byz_score": None,
                }
            ),
            encoding="utf-8",
        )

    run_cli._execute_suite(
        suite="toy",
        registry=toy_registry,
        suite_builder=lambda name, base: toy_registry[name](base),
        seeds=["42"],
        shard_index=1,
        num_shards=2,
        skip_existing=True,
        dataset="synthetic",
        data_dir="data",
        no_download=True,
        rounds=1,
        eval_every=1,
        device="cpu",
        output_root=tmp_path,
        quiet=True,
    )
    assert ran == ["j3"]
    shard_summary = json.loads((tmp_path / "toy" / "suite_summaries_shard1.json").read_text(encoding="utf-8"))
    assert [row["run_name"] for row in shard_summary] == ["j1", "j3"]
    assert shard_summary[0]["final_benign_test_acc_mean"] == 0.8

    # Across multiple seeds, data_cache clears cleanly when moving to the next seed.
    ran.clear()
    weak_refs_alive: list[bool] = []
    import weakref

    class _DummyData:
        pass

    held: list[object] = []

    def _make_data(cfg: ExperimentConfig):
        obj = _DummyData()
        held.append(weakref.ref(obj))
        return obj

    monkeypatch.setattr(run_cli, "prepare_dataset", _make_data)

    def _fake_seed_run(cfg: ExperimentConfig, preloaded_data=None):
        weak_refs_alive.append(sum(1 for ref in held if ref() is not None))
        return _fake_run(cfg, preloaded_data=preloaded_data)

    monkeypatch.setattr(run_cli, "run_experiment", _fake_seed_run)
    run_cli._execute_suite(
        suite="toy",
        registry={"toy": lambda base: [("j0", base)]},
        suite_builder=lambda name, base: [("j0", base)],
        seeds=["42", "43"],
        shard_index=0,
        num_shards=1,
        skip_existing=False,
        dataset="synthetic",
        data_dir="data",
        no_download=True,
        rounds=1,
        eval_every=1,
        device="cpu",
        output_root=tmp_path / "multi_seed",
        quiet=True,
    )
    assert weak_refs_alive == [1, 1]


def test_execute_distributed_tags_output_dir_with_world_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_dirs: list[Path] = []

    def _fake_dist(cfg: ExperimentConfig, iface=None, base_port=29600):
        assert cfg.output_dir is not None
        seen_dirs.append(Path(cfg.output_dir))
        return None

    monkeypatch.setattr(run_cli, "run_distributed_experiment", _fake_dist)
    base = ExperimentConfig(dataset="synthetic", model_name="cnn2x2", attack="model_poison")

    for ws in (2, 4):
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", str(ws))
        monkeypatch.setenv("LOCAL_RANK", "0")
        run_cli._execute_distributed(base, seed=42, output_root=tmp_path, dist_iface=None, dist_port=29600)

    assert len(seen_dirs) == 2
    assert seen_dirs[0] != seen_dirs[1]
    assert "_n2" in seen_dirs[0].parent.name
    assert "_n4" in seen_dirs[1].parent.name
