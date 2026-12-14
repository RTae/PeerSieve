from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import typer

from experiments.phase1.summarize import method_label
from src.logging_utils import configure_logging, get_logger

__all__ = [
    "V2_OCTAVE_SUITES",
    "app",
    "collect_v2_octave_dataset",
    "export_v2_octave_json",
    "format_v2_octave_markdown_tables",
    "main",
]

V2_OCTAVE_SUITES: tuple[str, ...] = ("v2_50k", "v2_baselines_50k", "v2_adaptive_50k")

logger = get_logger()
app = typer.Typer(
    name="peersieve-v2-export",
    help="Aggregate raw octave PeerSieve v2 summary.json outputs into committed JSON and Markdown tables.",
    add_completion=False,
    pretty_exceptions_enable=False,
)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))


def _opt_mean(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return round(float(np.mean(clean)), 6) if clean else None


def _parse_suite_and_run_name(summary_path: Path) -> tuple[str, str] | None:
    parts = summary_path.parts
    # Match the deepest suite directory because `run.py suite` nests `<output_root>/<suite>/<run_name>`
    # where `run_name` itself begins with `<suite>/<tag>`.
    for idx in range(len(parts) - 2, -1, -1):
        part = parts[idx]
        if part in V2_OCTAVE_SUITES and parts[idx + 1] not in V2_OCTAVE_SUITES:
            tag = parts[idx + 1]
            return part, f"{part}/{tag}"
    return None


def _extract_wire_metrics(summary: dict[str, object]) -> dict[str, float]:
    sm = summary["system_metrics"]
    assert isinstance(sm, dict)
    scr = sm.get("screening_metrics")
    cm = sm.get("compression_metrics")
    if isinstance(cm, dict):
        unscr = float(cm["wire_mb_per_peer_round_fp32_unscreened"])
        actual = float(cm["wire_mb_per_peer_round_actual"])
        saved = float(cm["total_bandwidth_saved_pct"])
        ratio = float(cm.get("compression_ratio", 1.0))
        quant_sec = float(cm.get("quant_sec_per_peer", {}).get("median", 0.0))
    else:
        unscr = float(
            scr["wire_mb_per_peer_round_unscreened"]
            if isinstance(scr, dict)
            else sm["rx_mb_per_peer_round"]
        )
        actual = float(
            scr["wire_mb_per_peer_round_screened"]
            if isinstance(scr, dict)
            else sm["rx_mb_per_peer_round"]
        )
        saved = float(scr["bandwidth_saved_pct"]) if isinstance(scr, dict) else 0.0
        ratio = 1.0
        quant_sec = 0.0

    sketch_mb = float(scr.get("sketch_mb_per_peer_round", 0.0)) if isinstance(scr, dict) else 0.0
    payload_mb = max(actual - sketch_mb, 0.0)
    sketch_sec = float(scr.get("sketch_sec_per_peer", {}).get("median", 0.0)) if isinstance(scr, dict) else 0.0
    return {
        "unscr": unscr,
        "actual": actual,
        "sketch_mb": sketch_mb,
        "payload_mb": payload_mb,
        "saved": saved,
        "ratio": ratio,
        "quant_sec": quant_sec,
        "sketch_sec": sketch_sec,
    }


def collect_v2_octave_dataset(
    input_dirs: list[Path],
    *,
    commit: str = "",
    slurm_jobs: list[str] | None = None,
    sacct: list[str] | None = None,
    hardware: dict[str, object] | None = None,
    node: str = "octave",
    partition: str = "a100",
    account: str = "a100",
) -> dict[str, object]:
    """Scan raw summary.json runs and aggregate all PeerSieve v2 octave suites.

    Args:
        input_dirs: One or more root directories holding suite run folders.
        commit: Git commit SHA recorded for the runs.
        slurm_jobs: Slurm job IDs included in the export.
        sacct: Optional raw `sacct` table lines.
        hardware: Optional hardware metadata dict (GPU, driver, CUDA, Python, PyTorch).
        node: Cluster node name.
        partition: Slurm partition name.
        account: Slurm account name.

    Returns:
        Structured dataset dictionary matching `phase2_octave_quant_50k_3seed.json`.
    """
    seen: dict[tuple[str, int], tuple[str, dict[str, object]]] = {}
    for root in input_dirs:
        if not root.exists():
            continue
        for p in sorted(root.glob("**/summary.json")):
            parsed = _parse_suite_and_run_name(p)
            if parsed is None:
                continue
            suite_name, run_name = parsed
            summary = json.loads(p.read_text(encoding="utf-8"))
            seed = int(summary["config"]["seed"])
            seen[(run_name, seed)] = (suite_name, summary)

    by_suite_run: dict[str, dict[str, list[dict[str, object]]]] = {
        s: defaultdict(list) for s in V2_OCTAVE_SUITES
    }
    all_walls: list[float] = []
    nan_runs = 0
    for (run_name, _seed), (suite_name, summary) in sorted(seen.items()):
        by_suite_run[suite_name][run_name].append(summary)
        all_walls.append(float(summary.get("total_wall_sec", 0.0)))
        if bool(summary.get("had_nan", False)):
            nan_runs += 1

    suites_out: dict[str, dict[str, object]] = {}
    for suite_name in V2_OCTAVE_SUITES:
        run_groups = by_suite_run[suite_name]
        aggregated: list[dict[str, object]] = []
        raw_runs: list[dict[str, object]] = []
        for run_name in sorted(run_groups):
            runs = sorted(run_groups[run_name], key=lambda s: int(s["config"]["seed"]))
            cfg0 = runs[0]["config"]
            acc_m, acc_s = _mean_std([float(r["final_benign_test_acc_mean"]) * 100.0 for r in runs])
            cons_m, cons_s = _mean_std([float(r["final_consensus_test_acc"]) * 100.0 for r in runs])
            fpr_m, fpr_s = _mean_std([float(r["fpr_cumulative"]) * 100.0 for r in runs])
            byz_m, byz_s = _mean_std([float(r["byz_accept_cumulative"]) * 100.0 for r in runs])

            wires = [_extract_wire_metrics(r) for r in runs]
            sav_m, sav_s = _mean_std([w["saved"] for w in wires])

            scr_list = [r["system_metrics"].get("screening_metrics") or {} for r in runs]
            ben_scr = _opt_mean([s.get("benign_screened_out_pct") for s in scr_list])
            byz_scr = _opt_mean([s.get("byz_screened_out_pct") for s in scr_list])
            qed_m = float(np.mean([float(s.get("quarantined_edges", 0)) for s in scr_list]))
            vrej_vals = [int(s.get("verify_rejected_edges", 0)) for s in scr_list]
            ref_m = float(np.mean([float(s.get("peer_refused_edges", 0)) for s in scr_list]))
            alloc_gb = max(float(r["system_metrics"].get("peak_gpu_alloc_mib", 0.0)) for r in runs) / 1024.0
            resv_gb = max(float(r["system_metrics"].get("peak_gpu_reserved_mib", 0.0)) for r in runs) / 1024.0

            aggregated.append(
                {
                    "run_name": run_name,
                    "attack": str(cfg0["attack"]),
                    "byz_pct": 0 if str(cfg0["attack"]) == "none" else int(round(float(cfg0["byzantine_frac"]) * 100)),
                    "delta_mode": str(cfg0["trustgraph_delta_mode"]),
                    "sketch_enabled": bool(cfg0["sketch_enabled"]),
                    "sketch_commit_reveal": bool(cfg0.get("sketch_commit_reveal", False)),
                    "quant_enabled": bool(cfg0["quant_enabled"]),
                    "quant_mode": str(cfg0.get("quant_mode", "block_q4")),
                    "quant_bits": int(cfg0.get("quant_bits", 4)),
                    "quant_block_size": int(cfg0.get("quant_block_size", 64)),
                    "quant_error_feedback": bool(cfg0.get("quant_error_feedback", True)),
                    "quant_preserve_small_tensors": bool(cfg0.get("quant_preserve_small_tensors", False)),
                    "method": method_label(cfg0),
                    "seeds": len(runs),
                    "acc_mean": round(acc_m, 4),
                    "acc_std": round(acc_s, 4),
                    "cons_mean": round(cons_m, 4),
                    "cons_std": round(cons_s, 4),
                    "fpr_mean": round(fpr_m, 4),
                    "fpr_std": round(fpr_s, 4),
                    "byz_accept_mean": round(byz_m, 4),
                    "byz_accept_std": round(byz_s, 4),
                    "ben_cos_mean": _opt_mean([r.get("mean_benign_score") for r in runs]),
                    "byz_cos_mean": _opt_mean([r.get("mean_byz_score") for r in runs]),
                    "wire_unscreened_mb": round(float(np.mean([w["unscr"] for w in wires])), 2),
                    "wire_actual_mb": round(float(np.mean([w["actual"] for w in wires])), 2),
                    "sketch_mb": round(float(np.mean([w["sketch_mb"] for w in wires])), 2),
                    "payload_mb": round(float(np.mean([w["payload_mb"] for w in wires])), 2),
                    "compression_ratio": round(float(np.mean([w["ratio"] for w in wires])), 3),
                    "total_bandwidth_saved_pct_mean": round(sav_m, 2),
                    "total_bandwidth_saved_pct_std": round(sav_s, 2),
                    "quant_sec_median_mean": round(float(np.mean([w["quant_sec"] for w in wires])), 4),
                    "sketch_sec_median_mean": round(float(np.mean([w["sketch_sec"] for w in wires])), 4),
                    "benign_screened_out_pct_mean": round(ben_scr, 2) if ben_scr is not None else 0.0,
                    "byz_screened_out_pct_mean": round(byz_scr, 2) if byz_scr is not None else None,
                    "quarantined_edges_mean": round(qed_m, 1),
                    "verify_rejected_edges_mean": round(float(np.mean(vrej_vals)), 1),
                    "verify_rejected_edges_sum": int(sum(vrej_vals)),
                    "peer_refused_edges_mean": round(ref_m, 1),
                    "peak_gpu_alloc_gb_max": round(alloc_gb, 2),
                    "peak_gpu_reserved_gb_max": round(resv_gb, 2),
                    "wall_sec_mean": round(float(np.mean([float(r.get("total_wall_sec", 0.0)) for r in runs])), 1),
                    "nan_count": sum(1 for r in runs if bool(r.get("had_nan", False))),
                }
            )
            for r in runs:
                raw_runs.append({"run_name": run_name, "seed": int(r["config"]["seed"]), **r})
        suites_out[suite_name] = {
            "total_runs": len(raw_runs),
            "aggregated": aggregated,
            "runs": raw_runs,
        }

    timing = (
        {
            "count": len(all_walls),
            "median_sec": round(float(np.median(all_walls)), 2),
            "min_sec": round(float(np.min(all_walls)), 2),
            "max_sec": round(float(np.max(all_walls)), 2),
        }
        if all_walls
        else {"count": 0, "median_sec": 0.0, "min_sec": 0.0, "max_sec": 0.0}
    )

    return {
        "description": (
            "PeerSieve v2 full 50k CIFAR-10 ResNet-18 20-peer 3-seed rxdelta evaluation "
            "(v2_50k, v2_baselines_50k, v2_adaptive_50k on octave 8xA100, LocalTransport)"
        ),
        "commit": commit,
        "slurm_jobs": list(slurm_jobs or []),
        "partition": partition,
        "account": account,
        "node": node,
        "execution_mode": "local",
        "hardware": dict(hardware or {}),
        "sacct": list(sacct or []),
        "total_runs": len(seen),
        "nan_runs": nan_runs,
        "timing": timing,
        "suites": suites_out,
    }


def format_v2_octave_markdown_tables(dataset: dict[str, object]) -> str:
    """Format clean Markdown summary tables for all populated PeerSieve v2 octave suites.

    Args:
        dataset: Dataset dictionary produced by `collect_v2_octave_dataset`.

    Returns:
        Markdown string with one table per populated suite.
    """
    sections: list[str] = []
    titles = {
        "v2_50k": "### 5.1 Six-attack PeerSieve v2 convergence and bandwidth (`v2_50k`)",
        "v2_baselines_50k": "### 5.2 Compression baselines (`v2_baselines_50k`: INT8 and matched-budget Top-k)",
        "v2_adaptive_50k": "### 5.3 Adaptive nullspace spoof (`v2_adaptive_50k`: deterministic v1 versus commit-reveal v2)",
    }
    suites = dataset.get("suites", {})
    assert isinstance(suites, dict)
    for suite_name in V2_OCTAVE_SUITES:
        entry = suites.get(suite_name)
        if not isinstance(entry, dict) or not entry.get("aggregated"):
            continue
        lines = [
            titles[suite_name],
            "",
            "| Run (30% Byzantine on attacks, `rxdelta`, 3 seeds) | Final Acc (%) | Cons Acc (%) | FPR (%) | Byzantine accept (%) | Wire / round (MB) | Bandwidth saved (%) | Quarantined / verify rejected (mean/seed) | `NaN` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in entry["aggregated"]:
            tag = str(row["run_name"]).split("/", 1)[-1]
            lines.append(
                f"| `{tag}` "
                f"| {row['acc_mean']:.2f} ± {row['acc_std']:.2f} "
                f"| {row['cons_mean']:.2f} ± {row['cons_std']:.2f} "
                f"| {row['fpr_mean']:.2f} ± {row['fpr_std']:.2f} "
                f"| {row['byz_accept_mean']:.2f} ± {row['byz_accept_std']:.2f} "
                f"| {row['wire_actual_mb']:.2f} "
                f"| {row['total_bandwidth_saved_pct_mean']:.2f} ± {row['total_bandwidth_saved_pct_std']:.2f} "
                f"| {row['quarantined_edges_mean']:.1f} / {row['verify_rejected_edges_mean']:.1f} "
                f"| {row['nan_count']}/{row['seeds']} |"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections) + ("\n" if sections else "")


def export_v2_octave_json(
    input_dirs: list[Path],
    out_json: Path,
    *,
    out_md: Path | None = None,
    commit: str = "",
    slurm_jobs: list[str] | None = None,
    sacct: list[str] | None = None,
    hardware: dict[str, object] | None = None,
) -> dict[str, object]:
    """Collect raw PeerSieve v2 octave runs, write JSON, and optionally write Markdown tables.

    Args:
        input_dirs: Input directories containing raw `summary.json` files.
        out_json: Destination JSON path.
        out_md: Optional destination Markdown tables path.
        commit: Git commit SHA recorded for the runs.
        slurm_jobs: Slurm job IDs included in the export.
        sacct: Optional raw `sacct` lines.
        hardware: Optional hardware metadata dictionary.

    Returns:
        Exported dataset dictionary.
    """
    dataset = collect_v2_octave_dataset(
        input_dirs,
        commit=commit,
        slurm_jobs=slurm_jobs,
        sacct=sacct,
        hardware=hardware,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(format_v2_octave_markdown_tables(dataset), encoding="utf-8")
    return dataset


@app.command()
def export_cli(
    input_dir: Annotated[list[Path], typer.Option("--input-dir", help="Root directory containing v2_50k, v2_baselines_50k, or v2_adaptive_50k outputs.")],
    out_json: Annotated[Path, typer.Option(help="Output JSON path.")] = Path("report/data/phase2_v2_octave_50k_3seed.json"),
    out_md: Annotated[Path | None, typer.Option(help="Optional output Markdown table path.")] = None,
    commit: Annotated[str, typer.Option(help="Git commit SHA recorded in metadata.")] = "",
    slurm_jobs: Annotated[str, typer.Option(help="Comma-separated Slurm job IDs.")] = "",
    log_level: Annotated[Literal["DEBUG", "INFO", "WARNING", "ERROR"], typer.Option(help="Minimum loguru log level.")] = "INFO",
) -> None:
    """Export raw octave PeerSieve v2 suite directories to committed JSON and Markdown tables."""
    configure_logging(level=log_level)
    jobs = [j.strip() for j in slurm_jobs.split(",") if j.strip()]
    ds = export_v2_octave_json(input_dir, out_json, out_md=out_md, commit=commit, slurm_jobs=jobs)
    logger.info("Exported {} runs (nan_runs={}) to {}", ds["total_runs"], ds["nan_runs"], out_json)


def main() -> None:
    """Run the Typer CLI for PeerSieve v2 octave export."""
    app()


if __name__ == "__main__":
    main()
