from pathlib import Path
from typing import Annotated

import typer

from experiments.phase1.run import (
    AttackChoice,
    DatasetChoice,
    DeltaModeChoice,
    DeviceChoice,
    LogLevelChoice,
    ModelChoice,
    PresetChoice,
    TopologyChoice,
    ValGradSignChoice,
    ValSplitChoice,
    _direct_overrides,
    _execute_distributed,
    _execute_single,
    _execute_suite,
    _log_suites,
    _resolve_config,
)
from experiments.phase2.suites import SUITES, build_suite_runs
from src.logging_utils import configure_logging

__all__ = ["SUITES", "app", "build_suite_runs", "main"]

app = typer.Typer(
    name="peersieve-phase2-run",
    help="Run PeerSieve Phase 2 pre-transfer CountSketch screening experiments.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


@app.command("list-suites")
def list_suites() -> None:
    """List all registered Phase 2 screening suites and their run counts per seed."""
    configure_logging()
    _log_suites(SUITES, build_suite_runs)


@app.command("single")
def single_cmd(
    preset: Annotated[PresetChoice, typer.Option(help="Base hyperparameter preset ('cnn_10k' or 'resnet18_50k').", rich_help_panel="Config & Overrides")] = "resnet18_50k",
    config: Annotated[Path | None, typer.Option(help="Optional JSON config file loaded over the preset.", rich_help_panel="Config & Overrides")] = None,
    set_override: Annotated[list[str] | None, typer.Option("--set", help="Override any ExperimentConfig field as key=value (repeatable).", rich_help_panel="Config & Overrides")] = None,
    dataset: Annotated[DatasetChoice | None, typer.Option(help="Dataset ('cifar10' or 'synthetic').", rich_help_panel="Core Options")] = None,
    model: Annotated[ModelChoice | None, typer.Option(help="Model architecture.", rich_help_panel="Core Options")] = None,
    n_nodes: Annotated[int | None, typer.Option(min=2, help="Number of decentralized peers.", rich_help_panel="Core Options")] = None,
    samples_per_node: Annotated[int | None, typer.Option(min=10, help="Train + validation samples per peer.", rich_help_panel="Core Options")] = None,
    rounds: Annotated[int | None, typer.Option(min=1, help="Number of communication rounds.", rich_help_panel="Core Options")] = None,
    topology: Annotated[TopologyChoice | None, typer.Option(help="Graph topology ('ring', 'random', 'small_world').", rich_help_panel="Core Options")] = None,
    attack: Annotated[AttackChoice | None, typer.Option(help="Byzantine attack mode.", rich_help_panel="Core Options")] = None,
    byzantine_frac: Annotated[float | None, typer.Option(min=0.0, max=1.0, help="Fraction of Byzantine peers.", rich_help_panel="Core Options")] = None,
    val_split: Annotated[ValSplitChoice | None, typer.Option(help="Validation split ('local' or 'iid').", rich_help_panel="Core Options")] = None,
    val_grad_sign: Annotated[ValGradSignChoice | None, typer.Option(help="Validation direction: 'descent' (-grad) or 'ascent' (+grad).", rich_help_panel="Core Options")] = None,
    delta_mode: Annotated[DeltaModeChoice | None, typer.Option("--delta-mode", "--trustgraph-delta-mode", help="Scoring anchor: 'sender' (2 vectors) or 'receiver' (rxdelta, 1 vector).", rich_help_panel="Core Options")] = None,
    sketch_enabled: Annotated[bool, typer.Option("--sketch/--no-sketch", help="Enable CountSketch pre-transfer screening.", rich_help_panel="Core Options")] = True,
    sketch_margin: Annotated[float | None, typer.Option("--sketch-margin", min=0.0, help="Margin subtracted from tau during CountSketch screening.", rich_help_panel="Core Options")] = None,
    quant_enabled: Annotated[bool, typer.Option("--quant/--no-quant", help="Enable 4-bit block compression.", rich_help_panel="Core Options")] = False,
    quant_block_size: Annotated[int | None, typer.Option("--quant-block-size", min=16, help="Block size for 4-bit quantization.", rich_help_panel="Core Options")] = None,
    quant_error_feedback: Annotated[bool | None, typer.Option("--quant-ef/--no-quant-ef", help="Enable residual error feedback for 4-bit compression.", rich_help_panel="Core Options")] = None,
    no_download: Annotated[bool, typer.Option("--no-download", help="Disable automatic CIFAR-10 download.", rich_help_panel="Execution & Logging")] = False,
    seeds: Annotated[list[str] | None, typer.Option("--seed", "--seeds", help="Random seed(s); repeat or comma-separate (default: 42).", rich_help_panel="Execution & Logging")] = None,
    device: Annotated[DeviceChoice | None, typer.Option(help="Compute device ('auto', 'cpu', 'cuda', or 'mps').", rich_help_panel="Execution & Logging")] = None,
    eval_every: Annotated[int | None, typer.Option(help="Evaluate test accuracy every N rounds (0 = final round only).", rich_help_panel="Execution & Logging")] = None,
    skip_existing: Annotated[bool, typer.Option("--skip-existing", help="Skip seeds that already have summary.json.", rich_help_panel="Execution & Logging")] = False,
    output_root: Annotated[Path, typer.Option(help="Root directory for single/<tag>/seed_<id> outputs.", rich_help_panel="Execution & Logging")] = Path("outputs/phase2"),
    log_level: Annotated[LogLevelChoice, typer.Option(help="Minimum loguru log level.", rich_help_panel="Execution & Logging")] = "INFO",
    log_file: Annotated[Path | None, typer.Option(help="Optional extra log file capturing all CLI logs.", rich_help_panel="Execution & Logging")] = None,
    quiet: Annotated[bool, typer.Option("--quiet", help="Suppress INFO logs on stderr.", rich_help_panel="Execution & Logging")] = False,
) -> None:
    """Run one single-process PeerSieve experiment across one or more random seeds."""
    configure_logging(level=log_level, log_file=log_file, quiet=quiet)
    base_cfg = _resolve_config(
        preset=preset,
        config_file=config,
        direct_overrides=_direct_overrides(
            dataset=dataset,
            model=model,
            n_nodes=n_nodes,
            samples_per_node=samples_per_node,
            rounds=rounds,
            topology=topology,
            attack=attack,
            byzantine_frac=byzantine_frac,
            val_split=val_split,
            val_grad_sign=val_grad_sign,
            delta_mode=delta_mode,
            sketch_enabled=sketch_enabled,
            sketch_margin=sketch_margin,
            quant_enabled=quant_enabled,
            quant_block_size=quant_block_size,
            quant_error_feedback=quant_error_feedback,
            no_download=no_download,
            device=device,
            eval_every=eval_every,
        ),
        set_items=set_override or [],
        quiet=quiet,
    )
    _execute_single(base_cfg, seeds=seeds, output_root=output_root, skip_existing=skip_existing)


@app.command("suite")
def suite_cmd(
    suite: Annotated[str, typer.Option(help="Named Phase 2 suite from suites.py (run 'list-suites' to inspect).", rich_help_panel="Suite Selection")] = "screening_smoke",
    seeds: Annotated[list[str] | None, typer.Option("--seed", "--seeds", help="Random seed(s); repeat or comma-separate (default: 42).", rich_help_panel="Suite Selection")] = None,
    shard_index: Annotated[int, typer.Option(min=0, help="Zero-based worker shard index for multi-GPU runs.", rich_help_panel="Sharding")] = 0,
    num_shards: Annotated[int, typer.Option(min=1, help="Total number of parallel worker shards.", rich_help_panel="Sharding")] = 1,
    skip_existing: Annotated[bool, typer.Option("--skip-existing", help="Skip runs that already have summary.json.", rich_help_panel="Sharding")] = False,
    dataset: Annotated[DatasetChoice, typer.Option(help="Dataset used by the suite.", rich_help_panel="Base Overrides")] = "cifar10",
    data_dir: Annotated[str, typer.Option(help="Directory storing or receiving CIFAR-10 batches.", rich_help_panel="Base Overrides")] = "data",
    no_download: Annotated[bool, typer.Option("--no-download", help="Disable automatic CIFAR-10 download.", rich_help_panel="Base Overrides")] = False,
    rounds: Annotated[int, typer.Option(min=1, help="Base communication rounds (50k suites pin 25).", rich_help_panel="Base Overrides")] = 25,
    eval_every: Annotated[int, typer.Option(help="Evaluate test accuracy every N rounds (0 = final round only).", rich_help_panel="Base Overrides")] = 5,
    device: Annotated[DeviceChoice, typer.Option(help="Compute device ('auto', 'cpu', 'cuda', or 'mps').", rich_help_panel="Execution & Logging")] = "auto",
    output_root: Annotated[Path, typer.Option(help="Root directory for <suite>/<run>/seed_<id> outputs.", rich_help_panel="Execution & Logging")] = Path("outputs/phase2"),
    log_level: Annotated[LogLevelChoice, typer.Option(help="Minimum loguru log level.", rich_help_panel="Execution & Logging")] = "INFO",
    log_file: Annotated[Path | None, typer.Option(help="Optional extra log file capturing all CLI logs.", rich_help_panel="Execution & Logging")] = None,
    quiet: Annotated[bool, typer.Option("--quiet", help="Suppress INFO logs on stderr.", rich_help_panel="Execution & Logging")] = False,
) -> None:
    """Run one worker shard of a Phase 2 pre-transfer screening suite."""
    configure_logging(level=log_level, log_file=log_file, quiet=quiet)
    _execute_suite(
        suite=suite,
        registry=SUITES,
        suite_builder=build_suite_runs,
        seeds=seeds,
        shard_index=shard_index,
        num_shards=num_shards,
        skip_existing=skip_existing,
        dataset=dataset,
        data_dir=data_dir,
        no_download=no_download,
        rounds=rounds,
        eval_every=eval_every,
        device=device,
        output_root=output_root,
        quiet=quiet,
    )


@app.command("distributed")
def distributed_cmd(
    preset: Annotated[PresetChoice, typer.Option(help="Base hyperparameter preset ('cnn_10k' or 'resnet18_50k').", rich_help_panel="Config & Overrides")] = "resnet18_50k",
    config: Annotated[Path | None, typer.Option(help="Optional JSON config file loaded over the preset.", rich_help_panel="Config & Overrides")] = None,
    set_override: Annotated[list[str] | None, typer.Option("--set", help="Override any ExperimentConfig field as key=value (repeatable).", rich_help_panel="Config & Overrides")] = None,
    dataset: Annotated[DatasetChoice | None, typer.Option(help="Dataset ('cifar10' or 'synthetic').", rich_help_panel="Core Options")] = None,
    model: Annotated[ModelChoice | None, typer.Option(help="Model architecture.", rich_help_panel="Core Options")] = None,
    n_nodes: Annotated[int | None, typer.Option(min=2, help="Logical peer count (overridden by torchrun/Slurm WORLD_SIZE).", rich_help_panel="Core Options")] = None,
    samples_per_node: Annotated[int | None, typer.Option(min=10, help="Train + validation samples per peer.", rich_help_panel="Core Options")] = None,
    rounds: Annotated[int | None, typer.Option(min=1, help="Number of communication rounds.", rich_help_panel="Core Options")] = None,
    topology: Annotated[TopologyChoice | None, typer.Option(help="Graph topology ('ring', 'random', 'small_world').", rich_help_panel="Core Options")] = None,
    attack: Annotated[AttackChoice | None, typer.Option(help="Byzantine attack mode.", rich_help_panel="Core Options")] = None,
    byzantine_frac: Annotated[float | None, typer.Option(min=0.0, max=1.0, help="Fraction of Byzantine peers.", rich_help_panel="Core Options")] = None,
    val_split: Annotated[ValSplitChoice | None, typer.Option(help="Validation split ('local' or 'iid').", rich_help_panel="Core Options")] = None,
    val_grad_sign: Annotated[ValGradSignChoice | None, typer.Option(help="Validation direction: 'descent' (-grad) or 'ascent' (+grad).", rich_help_panel="Core Options")] = None,
    delta_mode: Annotated[DeltaModeChoice | None, typer.Option("--delta-mode", "--trustgraph-delta-mode", help="Scoring anchor: 'sender' (2 vectors) or 'receiver' (rxdelta, 1 vector).", rich_help_panel="Core Options")] = None,
    sketch_enabled: Annotated[bool, typer.Option("--sketch/--no-sketch", help="Enable CountSketch pre-transfer screening.", rich_help_panel="Core Options")] = True,
    sketch_margin: Annotated[float | None, typer.Option("--sketch-margin", min=0.0, help="Margin subtracted from tau during CountSketch screening.", rich_help_panel="Core Options")] = None,
    quant_enabled: Annotated[bool, typer.Option("--quant/--no-quant", help="Enable 4-bit block compression.", rich_help_panel="Core Options")] = False,
    quant_block_size: Annotated[int | None, typer.Option("--quant-block-size", min=16, help="Block size for 4-bit quantization.", rich_help_panel="Core Options")] = None,
    quant_error_feedback: Annotated[bool | None, typer.Option("--quant-ef/--no-quant-ef", help="Enable residual error feedback for 4-bit compression.", rich_help_panel="Core Options")] = None,
    dist_iface: Annotated[str | None, typer.Option(help="Linux NIC name for inter-node TCP (e.g. 'enp68s0f0'; default loopback).", rich_help_panel="Distributed TCP")] = None,
    dist_port: Annotated[int, typer.Option(min=1024, max=65535, help="Base TCP port; rank r listens on dist_port + r.", rich_help_panel="Distributed TCP")] = 29600,
    no_download: Annotated[bool, typer.Option("--no-download", help="Disable automatic CIFAR-10 download.", rich_help_panel="Execution & Logging")] = False,
    seed: Annotated[int, typer.Option("--seed", "--seeds", help="Random seed for this distributed run.", rich_help_panel="Execution & Logging")] = 42,
    device: Annotated[DeviceChoice | None, typer.Option(help="Compute device ('auto', 'cpu', 'cuda', or 'mps').", rich_help_panel="Execution & Logging")] = None,
    eval_every: Annotated[int | None, typer.Option(help="Evaluate test accuracy every N rounds.", rich_help_panel="Execution & Logging")] = None,
    output_root: Annotated[Path, typer.Option(help="Root directory where rank 0 saves distributed/<tag>/seed_<id>.", rich_help_panel="Execution & Logging")] = Path("outputs/phase2"),
    log_level: Annotated[LogLevelChoice, typer.Option(help="Minimum loguru log level.", rich_help_panel="Execution & Logging")] = "INFO",
    log_file: Annotated[Path | None, typer.Option(help="Optional extra log file capturing all CLI logs.", rich_help_panel="Execution & Logging")] = None,
    quiet: Annotated[bool, typer.Option("--quiet", help="Suppress INFO logs on stderr.", rich_help_panel="Execution & Logging")] = False,
) -> None:
    """Launch this process's peer rank in a distributed PeerSieve TCP DFL run."""
    configure_logging(level=log_level, log_file=log_file, quiet=quiet)
    base_cfg = _resolve_config(
        preset=preset,
        config_file=config,
        direct_overrides=_direct_overrides(
            dataset=dataset,
            model=model,
            n_nodes=n_nodes,
            samples_per_node=samples_per_node,
            rounds=rounds,
            topology=topology,
            attack=attack,
            byzantine_frac=byzantine_frac,
            val_split=val_split,
            val_grad_sign=val_grad_sign,
            delta_mode=delta_mode,
            sketch_enabled=sketch_enabled,
            sketch_margin=sketch_margin,
            quant_enabled=quant_enabled,
            quant_block_size=quant_block_size,
            quant_error_feedback=quant_error_feedback,
            no_download=no_download,
            device=device,
            eval_every=eval_every,
        ),
        set_items=set_override or [],
        quiet=quiet,
    )
    _execute_distributed(base_cfg, seed=seed, output_root=output_root, dist_iface=dist_iface, dist_port=dist_port)


def main() -> None:
    """Run the Typer CLI for Phase 2 screening experiments.

    Returns:
        None.
    """
    app()


if __name__ == "__main__":
    main()
