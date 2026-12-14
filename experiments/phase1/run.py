from collections.abc import Callable
from dataclasses import asdict, fields, replace
import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

import typer

from experiments.phase1.suites import SUITES, build_suite_runs
from src.distributed import _resolve_distributed_rank, run_distributed_experiment
from src.logging_utils import configure_logging, get_logger
from src.simulator import ExperimentConfig, prepare_dataset, run_experiment
from src.transport import run_transfer_benchmark

__all__ = ["PRESETS", "SUITES", "app", "build_cli_app", "build_suite_runs", "main"]

logger = get_logger()

PresetChoice = Literal["cnn_10k", "resnet18_50k"]
DatasetChoice = Literal["cifar10", "synthetic"]
ValSplitChoice = Literal["local", "iid"]
ModelChoice = Literal["cnn2x2", "cnn2x2_gn", "resnet18_pretrained", "resnet18_scratch"]
TopologyChoice = Literal["ring", "random", "small_world"]
AttackChoice = Literal[
    "none",
    "label_flip",
    "label_flip_all",
    "model_poison",
    "random_noise",
    "sketch_spoof",
    "adaptive_sketch_spoof",
    "alie",
]
ValGradSignChoice = Literal["descent", "ascent"]
DeltaModeChoice = Literal["sender", "receiver"]
DeviceChoice = Literal["auto", "cpu", "cuda", "mps"]
LogLevelChoice = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
BenchRoleChoice = Literal["auto", "server", "client"]

PRESETS: dict[str, dict[str, object]] = {
    "cnn_10k": {},
    "resnet18_50k": {
        "model_name": "resnet18_pretrained",
        "samples_per_node": 2500,
        "rounds": 25,
        "lr": 0.005,
        "lr_schedule": "cosine",
        "augment": True,
        "grad_clip_norm": 10.0,
        "val_split": "iid",
        "val_grad_sign": "descent",
        "trustgraph_clip_norm": True,
        "trustgraph_clip_mode": "model",
        "trustgraph_clip_factor": 2.0,
        "trustgraph_score_threshold": 0.003,
        "eval_batch_size": 256,
    },
}

_CONFIG_FIELDS: dict[str, type] = {
    f.name: type(f.default) for f in fields(ExperimentConfig) if f.default is not None
}
_TAG_ENCODED_FIELDS: frozenset[str] = frozenset(
    {
        "dataset",
        "n_nodes",
        "model_name",
        "topology",
        "attack",
        "byzantine_frac",
        "aggregator",
        "val_grad_sign",
        "trustgraph_delta_mode",
        "sketch_enabled",
        "quant_enabled",
        "quant_mode",
        "quant_bits",
        "quant_error_feedback",
    }
)
_TAG_RUNTIME_FIELDS: frozenset[str] = frozenset(
    {"seed", "device", "eval_every", "eval_batch_size", "output_dir", "verbose", "data_dir", "download_data"}
)
_DEFAULT_CONFIG_DICT: dict[str, object] = asdict(ExperimentConfig())


def _parse_seeds(raw_seeds: list[str]) -> list[int]:
    """Parse repeated or comma-separated random seed strings into integers.

    Args:
        raw_seeds: List of seed strings such as ['42,43,44'] or ['42', '43'].

    Returns:
        Flat list of integer random seeds in input order.
    """
    parsed: list[int] = []
    for item in raw_seeds:
        for part in item.split(","):
            token = part.strip()
            if not token:
                continue
            try:
                parsed.append(int(token))
            except ValueError as exc:
                raise typer.BadParameter(f"Invalid integer seed {token!r}.") from exc
    if not parsed:
        raise typer.BadParameter("At least one integer seed is required.")
    return parsed


def _coerce_value(key: str, raw: str, target_type: type) -> object:
    """Convert a CLI string value into the target Python scalar type of an ExperimentConfig field.

    Args:
        key: ExperimentConfig field name.
        raw: Raw string value from --set key=value.
        target_type: Expected Python type (bool, int, float, or str).

    Returns:
        Coerced scalar value matching target_type.
    """
    if target_type is bool:
        low = raw.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
        raise typer.BadParameter(f"Field {key!r} expects a boolean (true/false), got {raw!r}.")
    try:
        return target_type(raw)
    except ValueError as exc:
        raise typer.BadParameter(f"Field {key!r} expects {target_type.__name__}, got {raw!r}.") from exc


def _resolve_config(
    preset: PresetChoice,
    config_file: Path | None,
    direct_overrides: dict[str, object],
    set_items: list[str],
    quiet: bool,
    base_defaults: dict[str, object] | None = None,
) -> ExperimentConfig:
    """Build an ExperimentConfig by layering preset, optional JSON file, flags, and --set overrides.

    Args:
        preset: Base hyperparameter preset ('cnn_10k' or 'resnet18_50k').
        config_file: Optional JSON file path (plain dict or saved config.json).
        direct_overrides: Explicit CLI flag overrides (keys with None values are ignored).
        set_items: List of 'key=value' overrides targeting any ExperimentConfig field.
        quiet: Suppress INFO logs on stderr when True.
        base_defaults: Optional app-level defaults applied before config_file and CLI flags.

    Returns:
        Resolved ExperimentConfig ready for training.
    """
    values: dict[str, object] = dict(PRESETS[preset])
    if base_defaults:
        values.update(base_defaults)

    if config_file is not None:
        raw_json = json.loads(config_file.read_text(encoding="utf-8"))
        if not isinstance(raw_json, dict):
            raise typer.BadParameter(f"Config file {config_file} must contain a JSON object.")
        cfg_dict = raw_json["config"] if "config" in raw_json else raw_json
        if not isinstance(cfg_dict, dict):
            raise typer.BadParameter(f"Config file {config_file} 'config' field must contain a JSON object.")
        unknown = sorted(k for k in cfg_dict if k not in _CONFIG_FIELDS and k != "output_dir")
        if unknown:
            raise typer.BadParameter(f"Unknown config field(s) in {config_file}: {', '.join(unknown)}")
        for k, v in cfg_dict.items():
            if k in _CONFIG_FIELDS:
                values[k] = v

    for k, v in direct_overrides.items():
        if v is not None:
            values[k] = v

    for item in set_items:
        if "=" not in item:
            raise typer.BadParameter(f"Expected --set key=value, got {item!r}.")
        key, raw_val = item.split("=", 1)
        key = key.strip().replace("-", "_")
        if key not in _CONFIG_FIELDS:
            valid = ", ".join(sorted(_CONFIG_FIELDS))
            raise typer.BadParameter(f"Unknown config field {key!r}. Valid fields: {valid}")
        values[key] = _coerce_value(key, raw_val.strip(), _CONFIG_FIELDS[key])

    values["verbose"] = not quiet
    return replace(ExperimentConfig(), **values)


def _run_tag(cfg: ExperimentConfig) -> str:
    """Build a unique directory tag from dataset, model, topology, attack, and scoring mode.

    Args:
        cfg: Populated ExperimentConfig for the run.

    Returns:
        Filesystem-safe tag string for single and distributed output folders.
    """
    node_tag = f"_n{cfg.n_nodes}" if cfg.n_nodes != _DEFAULT_CONFIG_DICT["n_nodes"] else ""
    extra_diffs = {
        k: v
        for k, v in asdict(cfg).items()
        if k not in _TAG_ENCODED_FIELDS and k not in _TAG_RUNTIME_FIELDS and v != _DEFAULT_CONFIG_DICT[k]
    }
    extra_tag = (
        "_" + hashlib.sha1(json.dumps(extra_diffs, sort_keys=True).encode("utf-8")).hexdigest()[:8]
        if extra_diffs
        else ""
    )
    delta_suffix = "_rxdelta" if cfg.trustgraph_delta_mode == "receiver" else ""
    sketch_suffix = "_sketch" if cfg.sketch_enabled else ""
    if cfg.quant_enabled:
        if cfg.quant_mode == "topk":
            q_label = "topk"
        elif cfg.quant_mode == "block_q8":
            q_label = "q8"
        else:
            q_label = f"q{cfg.quant_bits}"
        quant_suffix = f"_{q_label}" + ("" if cfg.quant_error_feedback else "_noef")
    else:
        quant_suffix = ""
    return (
        f"{cfg.dataset}_{cfg.model_name}_{cfg.topology}_{cfg.attack}"
        f"_byz{int(round(cfg.byzantine_frac * 100))}{node_tag}{extra_tag}"
        f"_{cfg.aggregator}_{cfg.val_grad_sign}{delta_suffix}{sketch_suffix}{quant_suffix}"
    )


def _direct_overrides(
    dataset: DatasetChoice | None,
    model: ModelChoice | None,
    n_nodes: int | None,
    samples_per_node: int | None,
    rounds: int | None,
    topology: TopologyChoice | None,
    attack: AttackChoice | None,
    byzantine_frac: float | None,
    val_split: ValSplitChoice | None,
    val_grad_sign: ValGradSignChoice | None,
    delta_mode: DeltaModeChoice | None,
    sketch_enabled: bool | None,
    sketch_margin: float | None,
    no_download: bool,
    device: DeviceChoice | None,
    eval_every: int | None,
    quant_enabled: bool | None = None,
    quant_block_size: int | None = None,
    quant_error_feedback: bool | None = None,
) -> dict[str, object]:
    """Assemble the CLI direct override mapping passed into _resolve_config.

    Args:
        dataset: Optional dataset override.
        model: Optional model architecture override.
        n_nodes: Optional peer count override.
        samples_per_node: Optional sample count per peer override.
        rounds: Optional communication rounds override.
        topology: Optional graph topology override.
        attack: Optional attack mode override.
        byzantine_frac: Optional Byzantine peer fraction override.
        val_split: Optional validation split override.
        val_grad_sign: Optional validation gradient direction override.
        delta_mode: Optional scoring anchor override.
        sketch_enabled: Optional CountSketch pre-transfer screening override.
        sketch_margin: Optional CountSketch screening margin override.
        no_download: Disable automatic CIFAR-10 download when True.
        device: Optional compute device override.
        eval_every: Optional evaluation cadence override.
        quant_enabled: Optional 4-bit block quantization enable override.
        quant_block_size: Optional 4-bit quantization block size override.
        quant_error_feedback: Optional residual error-feedback override.

    Returns:
        Dictionary of ExperimentConfig field names to override values or None.
    """
    return {
        "dataset": dataset,
        "model_name": model,
        "n_nodes": n_nodes,
        "samples_per_node": samples_per_node,
        "rounds": rounds,
        "topology": topology,
        "attack": attack,
        "byzantine_frac": byzantine_frac,
        "val_split": val_split,
        "val_grad_sign": val_grad_sign,
        "trustgraph_delta_mode": delta_mode,
        "sketch_enabled": sketch_enabled,
        "sketch_margin": sketch_margin,
        "quant_enabled": quant_enabled,
        "quant_block_size": quant_block_size,
        "quant_error_feedback": quant_error_feedback,
        "download_data": False if no_download else None,
        "device": device,
        "eval_every": eval_every,
    }


def _execute_single(
    base_cfg: ExperimentConfig,
    seeds: list[str] | None,
    output_root: Path,
    skip_existing: bool,
) -> None:
    """Execute one ExperimentConfig sequentially across one or more random seeds.

    Args:
        base_cfg: Resolved ExperimentConfig template.
        seeds: List of seed specification strings (defaults to ['42']).
        output_root: Root directory storing single/<tag>/seed_<id> folders.
        skip_existing: Skip any seed that already has summary.json.

    Returns:
        None.
    """
    tag = _run_tag(base_cfg)
    for seed in _parse_seeds(seeds or ["42"]):
        out_dir = output_root / "single" / tag / f"seed_{seed}"
        if skip_existing and (out_dir / "summary.json").exists():
            logger.info("Skipping completed {} (seed={})", tag, seed)
            continue
        cfg = replace(base_cfg, seed=seed, output_dir=str(out_dir))
        logger.info("Running {} (seed={}) -> {}", tag, seed, out_dir)
        res = run_experiment(cfg)
        s = res["summary"]
        logger.success(
            "DONE {} seed={}: final_acc={:.2f}% best_acc={:.2f}% fpr_cum={:.2f}% wall={:.1f}s",
            tag,
            seed,
            100.0 * float(s["final_benign_test_acc_mean"]),
            100.0 * float(s["best_benign_test_acc_mean"]),
            100.0 * float(s["fpr_cumulative"]),
            float(s["total_wall_sec"]),
        )


def _execute_suite(
    suite: str,
    registry: dict[str, Callable[[ExperimentConfig], list[tuple[str, ExperimentConfig]]]],
    suite_builder: Callable[[str, ExperimentConfig], list[tuple[str, ExperimentConfig]]],
    seeds: list[str] | None,
    shard_index: int,
    num_shards: int,
    skip_existing: bool,
    dataset: DatasetChoice,
    data_dir: str,
    no_download: bool,
    rounds: int,
    eval_every: int,
    device: DeviceChoice,
    output_root: Path,
    quiet: bool,
) -> None:
    """Execute one shard of a registered suite and save suite summary JSON.

    Args:
        suite: Suite name to execute.
        registry: Suite mapping used to validate suite existence.
        suite_builder: Function expanding (suite, base_cfg) into (run_name, cfg) pairs.
        seeds: List of seed specification strings (defaults to ['42']).
        shard_index: Zero-based worker shard index.
        num_shards: Total number of parallel worker shards.
        skip_existing: Skip runs that already have summary.json.
        dataset: Dataset name passed in the base config.
        data_dir: CIFAR-10 storage directory.
        no_download: Disable automatic CIFAR-10 download when True.
        rounds: Default round count in base config.
        eval_every: Evaluation stride in rounds.
        device: Compute device string.
        output_root: Root directory storing <suite>/<run_name>/seed_<id> folders.
        quiet: Suppress per-round INFO stderr logs when True.

    Returns:
        None.
    """
    if suite not in registry:
        raise typer.BadParameter(f"Unknown suite {suite!r}. Choose one of: {', '.join(sorted(registry))}")
    if not (0 <= shard_index < num_shards):
        raise typer.BadParameter(f"Invalid shard {shard_index}/{num_shards}: expected 0 <= shard_index < num_shards.")

    base_cfg = ExperimentConfig(
        dataset=dataset,
        data_dir=data_dir,
        download_data=not no_download,
        rounds=rounds,
        eval_every=eval_every,
        device=device,
        verbose=not quiet,
    )
    suite_root = output_root / suite
    suite_root.mkdir(parents=True, exist_ok=True)

    all_jobs: list[tuple[int, str, ExperimentConfig]] = []
    for seed in _parse_seeds(seeds or ["42"]):
        seed_base = replace(base_cfg, seed=seed)
        for run_name, cfg in suite_builder(suite, seed_base):
            all_jobs.append((seed, run_name, cfg))

    # Assign jobs to shards before checking skip_existing so parallel workers keep fixed indices.
    assigned_jobs = [job for idx, job in enumerate(all_jobs) if idx % num_shards == shard_index]
    summaries_by_key: dict[tuple[int, str], dict[str, object]] = {}
    shard_jobs: list[tuple[int, str, ExperimentConfig]] = []
    skipped = 0
    for seed, run_name, cfg in assigned_jobs:
        summary_path = suite_root / run_name / f"seed_{seed}" / "summary.json"
        if skip_existing and summary_path.exists():
            with open(summary_path, encoding="utf-8") as f:
                s = dict(json.load(f))
            s["run_name"] = run_name
            summaries_by_key[(seed, run_name)] = s
            skipped += 1
            continue
        shard_jobs.append((seed, run_name, cfg))
    logger.info(
        "Suite '{}': shard {}/{} running {}/{} assigned jobs (skipped {} completed)",
        suite,
        shard_index,
        num_shards,
        len(shard_jobs),
        len(assigned_jobs),
        skipped,
    )

    data_cache: dict[tuple[int, str, float, int, int, float], object] = {}
    last_seed: int | None = None
    for job_idx, (seed, run_name, cfg) in enumerate(shard_jobs, start=1):
        if last_seed is not None and seed != last_seed:
            data_cache.clear()
        last_seed = seed
        cache_key = (seed, cfg.val_split, cfg.alpha_dir, cfg.n_nodes, cfg.samples_per_node, cfg.val_frac)
        if cache_key not in data_cache:
            data_cache[cache_key] = prepare_dataset(cfg)
        out_dir = suite_root / run_name / f"seed_{seed}"
        run_cfg = replace(cfg, output_dir=str(out_dir))
        logger.info("[{} shard {} ({}/{})] {} (seed={})", suite, shard_index, job_idx, len(shard_jobs), run_name, seed)
        res = run_experiment(run_cfg, preloaded_data=data_cache[cache_key])
        s = dict(res["summary"])
        s["run_name"] = run_name
        summaries_by_key[(seed, run_name)] = s

    summaries = [summaries_by_key[(seed, run_name)] for seed, run_name, _ in assigned_jobs]
    summary_name = "suite_summaries.json" if num_shards == 1 else f"suite_summaries_shard{shard_index}.json"
    with open(suite_root / summary_name, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    logger.info("Suite '{}' shard {}/{} summary", suite, shard_index, num_shards)
    logger.info("{:44s} {:>5s} {:>9s} {:>9s} {:>9s} {:>8s} {:>8s} {:>8s}", "Run", "Seed", "FinalAcc", "ConsAcc", "FPR(cum)", "ByzAcc", "CosBen", "CosByz")
    for s in summaries:
        cb = f"{float(s['mean_benign_score']):+.3f}" if s.get("mean_benign_score") is not None else "   n/a"
        cm = f"{float(s['mean_byz_score']):+.3f}" if s.get("mean_byz_score") is not None else "   n/a"
        logger.info(
            "{:44s} {:5d} {:8.2f}% {:8.2f}% {:8.2f}% {:7.2f}% {:>8s} {:>8s}",
            str(s["run_name"]),
            int(s["config"]["seed"]),
            100.0 * float(s["final_benign_test_acc_mean"]),
            100.0 * float(s["final_consensus_test_acc"]),
            100.0 * float(s["fpr_cumulative"]),
            100.0 * float(s["byz_accept_cumulative"]),
            cb,
            cm,
        )


def _execute_distributed(
    base_cfg: ExperimentConfig,
    seed: int,
    output_root: Path,
    dist_iface: str | None,
    dist_port: int,
) -> None:
    """Launch this process's peer rank in a distributed TCP DFL experiment.

    Args:
        base_cfg: Resolved ExperimentConfig template.
        seed: Random seed shared across all ranks.
        output_root: Root directory where rank 0 stores distributed/<tag>/seed_<id>.
        dist_iface: Optional Linux NIC name for inter-node TCP sockets.
        dist_port: Base TCP port; rank r listens on dist_port + r.

    Returns:
        None.
    """
    _, world_size, _ = _resolve_distributed_rank()
    run_cfg = replace(base_cfg, n_nodes=world_size)
    tag = _run_tag(run_cfg)
    out_dir = output_root / "distributed" / tag / f"seed_{seed}"
    cfg = replace(run_cfg, seed=seed, output_dir=str(out_dir))
    res = run_distributed_experiment(cfg, iface=dist_iface, base_port=dist_port)
    if res is not None:
        s = res["summary"]
        logger.success(
            "DONE distributed {} seed={}: final_acc={:.2f}% cons_acc={:.2f}% fpr_cum={:.2f}% wall={:.1f}s",
            tag,
            seed,
            100.0 * float(s["final_benign_test_acc_mean"]),
            100.0 * float(s["final_consensus_test_acc"]),
            100.0 * float(s["fpr_cumulative"]),
            float(s["total_wall_sec"]),
        )


def _log_suites(
    registry: dict[str, Callable[[ExperimentConfig], list[tuple[str, ExperimentConfig]]]],
    suite_builder: Callable[[str, ExperimentConfig], list[tuple[str, ExperimentConfig]]],
) -> None:
    """Log every registered suite name and per-seed run count.

    Args:
        registry: Suite mapping to inspect.
        suite_builder: Function returning (run_name, cfg) pairs for each suite.

    Returns:
        None.
    """
    base = ExperimentConfig()
    logger.info("Registered experiment suites ({} total):", len(registry))
    for name in sorted(registry):
        n_runs = len(suite_builder(name, base))
        logger.info("  {:24s} ({:2d} runs / seed)", name, n_runs)


def build_cli_app(
    *,
    name: str = "peersieve-run",
    help_text: str = "Run TrustGraph-DFL single experiments, named benchmark suites, multi-process TCP runs, or link benchmarks.",
    registry: dict[str, Callable[[ExperimentConfig], list[tuple[str, ExperimentConfig]]]] = SUITES,
    suite_builder: Callable[[str, ExperimentConfig], list[tuple[str, ExperimentConfig]]] = build_suite_runs,
    default_suite: str = "smoke",
    default_rounds: int = 200,
    default_output_root: Path = Path("outputs/phase1"),
    base_defaults: dict[str, object] | None = None,
    sketch_help: str = "Enable or disable CountSketch pre-transfer screening.",
    include_transfer_bench: bool = False,
) -> typer.Typer:
    """Build a Typer experiment CLI app shared by Phase 1 and Phase 2 entry points."""
    cli = typer.Typer(
        name=name,
        help=help_text,
        no_args_is_help=True,
        add_completion=False,
        pretty_exceptions_enable=False,
    )

    @cli.command("list-suites")
    def list_suites() -> None:
        """List all registered named experiment suites and their run counts per seed."""
        configure_logging()
        _log_suites(registry, suite_builder)

    @cli.command("single")
    def single_cmd(
        preset: Annotated[PresetChoice, typer.Option(help="Base hyperparameter preset ('cnn_10k' or 'resnet18_50k').", rich_help_panel="Config & Overrides")] = "resnet18_50k",
        config: Annotated[Path | None, typer.Option(help="Optional JSON config file (or saved config.json) loaded over the preset.", rich_help_panel="Config & Overrides")] = None,
        set_override: Annotated[list[str] | None, typer.Option("--set", help="Override any ExperimentConfig field as key=value (repeatable, e.g. --set er_p=1.0).", rich_help_panel="Config & Overrides")] = None,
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
        sketch_enabled: Annotated[bool | None, typer.Option("--sketch/--no-sketch", help=sketch_help, rich_help_panel="Core Options")] = None,
        sketch_margin: Annotated[float | None, typer.Option("--sketch-margin", min=0.0, help="Margin subtracted from tau during CountSketch screening.", rich_help_panel="Core Options")] = None,
        quant_enabled: Annotated[bool | None, typer.Option("--quant/--no-quant", help="Enable or disable 4-bit block compression.", rich_help_panel="Core Options")] = None,
        quant_block_size: Annotated[int | None, typer.Option("--quant-block-size", min=16, help="Block size for 4-bit quantization.", rich_help_panel="Core Options")] = None,
        quant_error_feedback: Annotated[bool | None, typer.Option("--quant-ef/--no-quant-ef", help="Enable or disable residual error feedback for 4-bit compression.", rich_help_panel="Core Options")] = None,
        no_download: Annotated[bool, typer.Option("--no-download", help="Disable automatic CIFAR-10 download.", rich_help_panel="Execution & Logging")] = False,
        seeds: Annotated[list[str] | None, typer.Option("--seed", "--seeds", help="Random seed(s); repeat or comma-separate (default: 42).", rich_help_panel="Execution & Logging")] = None,
        device: Annotated[DeviceChoice | None, typer.Option(help="Compute device ('auto', 'cpu', 'cuda', or 'mps').", rich_help_panel="Execution & Logging")] = None,
        eval_every: Annotated[int | None, typer.Option(help="Evaluate test accuracy every N rounds (0 = final round only).", rich_help_panel="Execution & Logging")] = None,
        skip_existing: Annotated[bool, typer.Option("--skip-existing", help="Skip seeds that already have summary.json.", rich_help_panel="Execution & Logging")] = False,
        output_root: Annotated[Path, typer.Option(help="Root directory for single/<tag>/seed_<id> outputs.", rich_help_panel="Execution & Logging")] = default_output_root,
        log_level: Annotated[LogLevelChoice, typer.Option(help="Minimum loguru log level.", rich_help_panel="Execution & Logging")] = "INFO",
        log_file: Annotated[Path | None, typer.Option(help="Optional extra log file capturing all CLI logs.", rich_help_panel="Execution & Logging")] = None,
        quiet: Annotated[bool, typer.Option("--quiet", help="Suppress INFO logs on stderr (per-run run.log still writes INFO).", rich_help_panel="Execution & Logging")] = False,
    ) -> None:
        """Run one custom TrustGraph-DFL experiment in a single process across one or more seeds."""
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
            base_defaults=base_defaults,
        )
        _execute_single(base_cfg, seeds=seeds, output_root=output_root, skip_existing=skip_existing)

    @cli.command("suite")
    def suite_cmd(
        suite: Annotated[str, typer.Option(help="Named suite from suites.py (run 'list-suites' to see all names).", rich_help_panel="Suite Selection")] = default_suite,
        seeds: Annotated[list[str] | None, typer.Option("--seed", "--seeds", help="Random seed(s); repeat or comma-separate (default: 42).", rich_help_panel="Suite Selection")] = None,
        shard_index: Annotated[int, typer.Option(min=0, help="Zero-based worker shard index for multi-GPU runs.", rich_help_panel="Sharding")] = 0,
        num_shards: Annotated[int, typer.Option(min=1, help="Total number of parallel worker shards.", rich_help_panel="Sharding")] = 1,
        skip_existing: Annotated[bool, typer.Option("--skip-existing", help="Skip runs that already have summary.json.", rich_help_panel="Sharding")] = False,
        dataset: Annotated[DatasetChoice, typer.Option(help="Dataset used by the suite.", rich_help_panel="Base Overrides")] = "cifar10",
        data_dir: Annotated[str, typer.Option(help="Directory storing or receiving CIFAR-10 batches.", rich_help_panel="Base Overrides")] = "data",
        no_download: Annotated[bool, typer.Option("--no-download", help="Disable automatic CIFAR-10 download.", rich_help_panel="Base Overrides")] = False,
        rounds: Annotated[int, typer.Option(min=1, help="Base communication rounds (50k ResNet-18 suites pin 25).", rich_help_panel="Base Overrides")] = default_rounds,
        eval_every: Annotated[int, typer.Option(help="Evaluate test accuracy every N rounds (0 = final round only).", rich_help_panel="Base Overrides")] = 5,
        device: Annotated[DeviceChoice, typer.Option(help="Compute device ('auto', 'cpu', 'cuda', or 'mps').", rich_help_panel="Execution & Logging")] = "auto",
        output_root: Annotated[Path, typer.Option(help="Root directory for <suite>/<run>/seed_<id> outputs.", rich_help_panel="Execution & Logging")] = default_output_root,
        log_level: Annotated[LogLevelChoice, typer.Option(help="Minimum loguru log level.", rich_help_panel="Execution & Logging")] = "INFO",
        log_file: Annotated[Path | None, typer.Option(help="Optional extra log file capturing all CLI logs.", rich_help_panel="Execution & Logging")] = None,
        quiet: Annotated[bool, typer.Option("--quiet", help="Suppress INFO logs on stderr.", rich_help_panel="Execution & Logging")] = False,
    ) -> None:
        """Run one worker shard of a named benchmark suite across one or more random seeds."""
        configure_logging(level=log_level, log_file=log_file, quiet=quiet)
        _execute_suite(
            suite=suite,
            registry=registry,
            suite_builder=suite_builder,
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

    @cli.command("distributed")
    def distributed_cmd(
        preset: Annotated[PresetChoice, typer.Option(help="Base hyperparameter preset ('cnn_10k' or 'resnet18_50k').", rich_help_panel="Config & Overrides")] = "resnet18_50k",
        config: Annotated[Path | None, typer.Option(help="Optional JSON config file loaded over the preset.", rich_help_panel="Config & Overrides")] = None,
        set_override: Annotated[list[str] | None, typer.Option("--set", help="Override any ExperimentConfig field as key=value (repeatable, e.g. --set er_p=1.0).", rich_help_panel="Config & Overrides")] = None,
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
        delta_mode: Annotated[DeltaModeChoice | None, typer.Option("--delta-mode", "--trustgraph-delta-mode", help="Wire/scoring anchor: 'sender' (89.45 MB/nbr) or 'receiver' (44.73 MB/nbr).", rich_help_panel="Core Options")] = None,
        sketch_enabled: Annotated[bool | None, typer.Option("--sketch/--no-sketch", help=sketch_help, rich_help_panel="Core Options")] = None,
        sketch_margin: Annotated[float | None, typer.Option("--sketch-margin", min=0.0, help="Margin subtracted from tau during CountSketch screening.", rich_help_panel="Core Options")] = None,
        quant_enabled: Annotated[bool | None, typer.Option("--quant/--no-quant", help="Enable or disable 4-bit block compression.", rich_help_panel="Core Options")] = None,
        quant_block_size: Annotated[int | None, typer.Option("--quant-block-size", min=16, help="Block size for 4-bit quantization.", rich_help_panel="Core Options")] = None,
        quant_error_feedback: Annotated[bool | None, typer.Option("--quant-ef/--no-quant-ef", help="Enable or disable residual error feedback for 4-bit compression.", rich_help_panel="Core Options")] = None,
        dist_iface: Annotated[str | None, typer.Option(help="Linux NIC name for inter-node TCP (e.g. 'enp68s0f0'; default loopback).", rich_help_panel="Distributed TCP")] = None,
        dist_port: Annotated[int, typer.Option(min=1024, max=65535, help="Base TCP port; rank r listens on dist_port + r.", rich_help_panel="Distributed TCP")] = 29600,
        no_download: Annotated[bool, typer.Option("--no-download", help="Disable automatic CIFAR-10 download.", rich_help_panel="Execution & Logging")] = False,
        seed: Annotated[int, typer.Option("--seed", "--seeds", help="Random seed for this distributed run.", rich_help_panel="Execution & Logging")] = 42,
        device: Annotated[DeviceChoice | None, typer.Option(help="Compute device ('auto', 'cpu', 'cuda', or 'mps').", rich_help_panel="Execution & Logging")] = None,
        eval_every: Annotated[int | None, typer.Option(help="Evaluate test accuracy every N rounds.", rich_help_panel="Execution & Logging")] = None,
        output_root: Annotated[Path, typer.Option(help="Root directory where rank 0 saves distributed/<tag>/seed_<id>.", rich_help_panel="Execution & Logging")] = default_output_root,
        log_level: Annotated[LogLevelChoice, typer.Option(help="Minimum loguru log level.", rich_help_panel="Execution & Logging")] = "INFO",
        log_file: Annotated[Path | None, typer.Option(help="Optional extra log file capturing all CLI logs.", rich_help_panel="Execution & Logging")] = None,
        quiet: Annotated[bool, typer.Option("--quiet", help="Suppress INFO logs on stderr.", rich_help_panel="Execution & Logging")] = False,
    ) -> None:
        """Launch this process's peer rank in a multi-process TCP DFL run (torchrun or Slurm srun)."""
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
            base_defaults=base_defaults,
        )
        _execute_distributed(base_cfg, seed=seed, output_root=output_root, dist_iface=dist_iface, dist_port=dist_port)

    if include_transfer_bench:

        @cli.command("transfer-bench")
        def transfer_bench_cmd(
            role: Annotated[BenchRoleChoice, typer.Option("--role", "--bench-role", help="Process role ('auto' uses SLURM_PROCID==0 as server).")] = "auto",
            host: Annotated[str, typer.Option("--host", "--bench-host", help="Server hostname or IPv4 address for the client to dial.")] = "127.0.0.1",
            port: Annotated[int, typer.Option("--port", "--bench-port", min=1024, max=65535, help="TCP port bound by the server.")] = 29501,
            payload_bytes: Annotated[int, typer.Option("--payload-bytes", "--bench-payload-bytes", min=1024, help="Single FP32 model payload size in bytes (ResNet-18 = 44,726,568).")] = 11181642 * 4,
            repeats: Annotated[int, typer.Option("--repeats", "--bench-repeats", min=1, help="Measured repeats for single-update transfers.")] = 25,
            burst_repeats: Annotated[int, typer.Option("--burst-repeats", "--bench-burst-repeats", min=1, help="Measured repeats for multi-neighbor bursts.")] = 10,
            out: Annotated[Path | None, typer.Option("--out", "--bench-out", help="Optional JSON path where the client saves benchmark timings.")] = None,
            log_level: Annotated[LogLevelChoice, typer.Option(help="Minimum loguru log level.")] = "INFO",
            log_file: Annotated[Path | None, typer.Option(help="Optional extra log file path.")] = None,
        ) -> None:
            """Measure point-to-point TCP transfer goodput for ResNet-18 FP32 payload sizes."""
            configure_logging(level=log_level, log_file=log_file)
            run_transfer_benchmark(
                role=role,
                host=host,
                port=port,
                payload_bytes=payload_bytes,
                single_repeats=repeats,
                burst_repeats=burst_repeats,
                out_path=out,
            )

    return cli


app = build_cli_app(include_transfer_bench=True)


def main() -> None:
    """Run the Typer CLI for experiments.

    Returns:
        None.
    """
    app()


if __name__ == "__main__":
    main()
