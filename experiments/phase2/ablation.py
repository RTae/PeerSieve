"""Build and export the matched PeerSieve component ablation study."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import statistics
import subprocess
import sys

from experiments.phase1.run import _run_tag
from experiments.phase2.suites import ABLATION_ARMS, build_ablation_runs
from src.simulator import ExperimentConfig

ANCHORS = ("receiver", "sender")
ATTACKS = ("none", "label_flip_all", "model_poison", "random_noise", "sketch_spoof", "alie")
SEEDS = (42, 43, 44)
ARM_NAMES = tuple(arm[0] for arm in ABLATION_ARMS)


def build_v100_manifest(output_root: Path, commit: str, data_dir: str) -> dict[str, object]:
    """Return 72 seed-42 four-peer runs, in fixed two-run batches."""
    entries: list[dict[str, object]] = []
    for anchor in ANCHORS:
        for name, cfg in build_ablation_runs(ExperimentConfig(), anchor):
            cfg = replace(
                cfg,
                n_nodes=4,
                er_p=1.0,
                byzantine_frac=0.25,
                seed=42,
                eval_every=5,
                device="cuda",
                data_dir=data_dir,
                download_data=False,
            )
            tag = _run_tag(cfg)
            label = name.replace("ablation_50k_", "4p_")
            entries.append({
                "label": label,
                "tag": tag,
                "batch": len(entries) // 2,
                "config": asdict(cfg),
                "summary_path": str(output_root / "distributed" / tag / "seed_42" / "summary.json"),
            })
    if len(entries) != 72 or len({e["tag"] for e in entries}) != 72:
        raise ValueError("V100 ablation manifest must contain 72 unique run tags.")
    return {"commit": commit, "output_root": str(output_root), "entries": entries}


def write_v100_manifest(manifest: dict[str, object], path: Path) -> None:
    """Write the run manifest and one exact config file per distributed run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    configs = path.parent / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    for entry in manifest["entries"]:
        cfg_path = configs / f"{entry['tag']}.json"
        cfg_path.write_text(json.dumps(entry["config"], indent=2) + "\n", encoding="utf-8")
        entry["config_path"] = str(cfg_path)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def run_v100_batch(manifest_path: Path, batch: int) -> None:
    """Run two manifest entries sequentially inside an approved two-node Slurm allocation."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [e for e in manifest["entries"] if int(e["batch"]) == batch]
    if len(entries) != 2:
        raise ValueError(f"Batch {batch} must have exactly two runs.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if commit != manifest["commit"] or subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Run-of-record checkout must be clean and match the manifest commit.")
    for entry in entries:
        cmd = [
            "srun", "--nodes=2", "--ntasks=4", "--ntasks-per-node=2",
            sys.executable, "-m", "experiments.phase2.run", "distributed",
            "--config", str(entry["config_path"]), "--device", "cuda", "--no-download",
            "--dist-iface", "enp68s0f0", "--seed", "42",
            "--output-root", str(manifest["output_root"]),
        ]
        subprocess.run(cmd, check=True)


def _summary_metrics(summary: dict[str, object], history: list[dict[str, object]]) -> dict[str, object]:
    """Use the same summary fields and byte definitions as existing Phase 2 reports."""
    cfg = summary["config"]
    sm = summary["system_metrics"]
    scr = sm.get("screening_metrics") or {}
    comp = sm.get("compression_metrics") or {}
    if comp:
        actual_mb = float(comp["wire_mb_per_peer_round_actual"])
    elif scr:
        actual_mb = float(scr["wire_mb_per_peer_round_screened"])
    else:
        actual_mb = float(sm["rx_mb_per_peer_round"])
    sketch_mb = float(scr.get("sketch_mb_per_peer_round", 0.0))
    n_benign = int(cfg["n_nodes"]) if cfg["attack"] == "none" else int(cfg["n_nodes"]) - int(round(int(cfg["n_nodes"]) * float(cfg["byzantine_frac"])))
    metrics: dict[str, object] = {
        "final_acc_pct": 100.0 * float(summary["final_benign_test_acc_mean"]),
        "cons_acc_pct": 100.0 * float(summary["final_consensus_test_acc"]),
        "fpr_pct": 100.0 * float(summary["fpr_cumulative"]),
        "byz_accept_pct": 100.0 * float(summary["byz_accept_cumulative"]),
        "best_round": int(summary["best_round"]),
        "had_nan": bool(summary["had_nan"]),
        "wire_mb_per_peer_round": actual_mb,
        "sketch_control_mb_per_peer_round": sketch_mb,
        "payload_mb_per_peer_round": max(0.0, actual_mb - sketch_mb),
        "total_received_gb_benign": actual_mb * n_benign * int(cfg["rounds"]) / 1000.0,
        "screened_out_pct": float(scr.get("screened_out_pct", 0.0)),
        "benign_screened_out_pct": float(scr.get("benign_screened_out_pct", 0.0)),
        "byz_screened_out_pct": float(scr.get("byz_screened_out_pct") or 0.0),
        "quarantined_edges": int(scr.get("quarantined_edges", 0)),
        "verify_rejected_edges": int(scr.get("verify_rejected_edges", 0)),
        "peer_refused_edges": int(scr.get("peer_refused_edges", 0)),
        "pulled_edges": int(scr.get("pulled_edges", sm["total_transfers"])),
        "total_wall_sec": float(summary["total_wall_sec"]),
        "accuracy_history": [
            {"round": int(h["round"]), "final_acc_pct": 100.0 * float(h["benign_test_acc_mean"]),
             "cons_acc_pct": 100.0 * float(h["consensus_test_acc"])}
            for h in history if "benign_test_acc_mean" in h
        ],
    }
    if "measured_transport_sec" in sm:
        def med(key: str, source: dict[str, object] = sm) -> float:
            return float((source.get(key) or {}).get("median", 0.0))
        tx = sm["measured_transport_sec"]
        components = {
            "train": med("train_sec_per_peer"),
            "val": med("val_grad_sec_per_peer"),
            "agg": med("agg_sec_per_peer"),
            "quant": med("quant_sec_per_peer", comp),
            "screen": med("sketch_sec_per_peer", scr),
            "d2h": med("d2h_sec_per_peer", tx),
            "tcp": med("net_sec_per_peer", tx),
            "h2d": med("h2d_sec_per_peer", tx),
        }
        metrics["round_latency_sec"] = sum(components.values())
        metrics["round_components_sec"] = components
        round_values = [
            sum(float(h.get(key, 0.0)) for key in (
                "train_sec_per_peer", "val_grad_sec_per_peer", "agg_sec_per_peer",
                "quant_sec_per_peer", "sketch_sec_per_peer", "d2h_sec_per_peer",
                "net_sec_per_peer", "h2d_sec_per_peer",
            ))
            for h in history
        ]
        metrics["round_latency_range_sec"] = [min(round_values), max(round_values)] if round_values else []
        metrics["tcp_range_sec"] = [float(tx["net_sec_per_peer"]["min"]), float(tx["net_sec_per_peer"]["max"])]
        metrics["round_repeats"] = int(tx["net_sec_per_peer"]["repeats"])
    return metrics


def _load_run(
    path: Path, label: str, anchor: str, attack: str, arm: str, seed: int, commit: str, n_nodes: int
) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Missing ablation run: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    cfg = summary["config"]
    expect = {"attack": attack, "trustgraph_delta_mode": anchor, "seed": seed, "rounds": 25,
              "eval_every": 5, "n_nodes": n_nodes, "val_split": "iid", "val_grad_sign": "descent"}
    for key, value in expect.items():
        if cfg[key] != value:
            raise ValueError(f"{path}: expected {key}={value!r}, got {cfg[key]!r}.")
    if summary.get("git_commit") != commit:
        raise ValueError(f"{path}: run commit differs from ablation manifest commit {commit}.")
    if not summary.get("slurm_job_id") or not summary.get("hostname"):
        raise ValueError(f"{path}: missing Slurm job ID or node provenance.")
    arm_spec = next((item for item in ABLATION_ARMS if item[0] == arm), None)
    if arm_spec is None:
        raise ValueError(f"{path}: unknown arm {arm}.")
    _, sketch_on, quant_on, quarantine_on = arm_spec
    if bool(cfg["sketch_enabled"]) != sketch_on or bool(cfg["quant_enabled"]) != quant_on:
        raise ValueError(f"{path}: sketch/quant flags do not match arm {arm}.")
    if sketch_on and int(cfg["sketch_quarantine_rounds"]) != (10 if quarantine_on else 0):
        raise ValueError(f"{path}: quarantine setting does not match arm {arm}.")
    if bool(summary["had_nan"]):
        raise ValueError(f"{path}: non-finite run cannot enter completed ablation dataset.")
    hist_path = path.with_name("history.jsonl")
    history = [json.loads(line) for line in hist_path.read_text(encoding="utf-8").splitlines()] if hist_path.exists() else []
    if len(history) != 25:
        raise ValueError(f"{path}: expected 25 history records, got {len(history)}.")
    metrics = _summary_metrics(summary, history)
    if [h["round"] for h in metrics["accuracy_history"]] != [0, 4, 9, 14, 19, 24]:
        raise ValueError(f"{path}: expected evaluations after rounds 1, 5, 10, 15, 20, and 25.")
    if n_nodes == 4 and ("round_latency_sec" not in metrics or metrics["round_repeats"] != 25):
        raise ValueError(f"{path}: missing 25-round measured transport timing.")
    return {"label": label, "anchor": anchor, "attack": attack, "arm": arm, "seed": seed,
            "git_commit": commit, "slurm_job_id": summary.get("slurm_job_id", ""),
            "hostname": summary.get("hostname", ""),
            "metrics": metrics, "config": cfg}


def collect_ablation_data(octave_root: Path, v100_manifest: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    """Load and validate every planned run; missing records are never silently dropped."""
    octave_runs: list[dict[str, object]] = []
    for anchor in ANCHORS:
        suite = "ablation_50k_rxdelta" if anchor == "receiver" else "ablation_50k_sender"
        for seed in SEEDS:
            for name, _ in build_ablation_runs(ExperimentConfig(seed=seed), anchor):
                tail = name.split("/", 1)[1]
                attack, arm = tail.split("__", 1)
                path = octave_root / suite / name / f"seed_{seed}" / "summary.json"
                octave_runs.append(_load_run(path, name, anchor, attack, arm, seed, str(v100_manifest["commit"]), 20))
    v100_runs: list[dict[str, object]] = []
    expected_v100 = {
        f"4p_{'rxdelta' if anchor == 'receiver' else 'sender'}/{attack}__{arm}"
        for anchor in ANCHORS for attack in ATTACKS for arm in ARM_NAMES
    }
    if {entry["label"] for entry in v100_manifest["entries"]} != expected_v100:
        raise ValueError("V100 manifest does not contain the exact 72-arm grid.")
    for entry in v100_manifest["entries"]:
        anchor = "receiver" if entry["label"].startswith("4p_rxdelta/") else "sender"
        attack, arm = entry["label"].split("/", 1)[1].split("__", 1)
        v100_runs.append(_load_run(Path(entry["summary_path"]), entry["label"], anchor, attack, arm, 42,
                                   str(v100_manifest["commit"]), 4))
    if len(octave_runs) != 216 or len(v100_runs) != 72:
        raise ValueError("Ablation grid is incomplete.")
    commit = str(v100_manifest["commit"])
    return ({"commit": commit, "execution_mode": "LocalTransport", "runs": octave_runs},
            {"commit": commit, "execution_mode": "TCP 1 Gb/s", "runs": v100_runs})


def _mean_std(values: list[float]) -> str:
    return f"{statistics.mean(values):.2f} ± {statistics.pstdev(values):.2f}"


def format_ablation_report(octave: dict[str, object], v100: dict[str, object]) -> str:
    """Build one human-readable report from the two validated run datasets."""
    o = {(r["anchor"], r["attack"], r["arm"], r["seed"]): r["metrics"] for r in octave["runs"]}
    v = {(r["anchor"], r["attack"], r["arm"]): r["metrics"] for r in v100["runs"]}
    lines = [
        "# PeerSieve matched component ablation",
        "",
        f"Run-of-record commit: `{octave['commit']}`. Twenty-peer CIFAR-10 ResNet-18 runs use three seeds (42, 43, 44) under LocalTransport; four-peer timing uses seed 42 on two V100 nodes over 1 Gb/s Ethernet. All runs use 25 rounds. A100 wall time is not an Ethernet latency measurement.",
        "",
        "Arms: `basic` (FP32), `sketch` (FP32 sketch, no quarantine), `sketch_quarantine` (FP32 sketch + quarantine), `q4` (per-layer 4-bit EF), `q4_sketch` (4-bit + sketch, no quarantine), and `full` (4-bit + sketch + quarantine). All other defense and training settings match the Phase 2 50k method.",
        "",
        "Bandwidth savings use the same-anchor, same-attack FP32 `basic` arm. FPR excludes neighbor-initiated upload refusals, as in the existing reports. The V100 rows report one seed and 25 repeated rounds; no between-seed timing uncertainty is implied.",
        "",
        "A100 Slurm jobs: " + ", ".join(sorted({str(r["slurm_job_id"]) for r in octave["runs"]})),
        "V100 Slurm jobs: " + ", ".join(sorted({str(r["slurm_job_id"]) for r in v100["runs"]})),
        "Device, PCI-bus, driver, CUDA, and node allocation records are retained in each Slurm job log.",
    ]
    for anchor in ANCHORS:
        lines += ["", f"## {'Receiver-anchored rxdelta' if anchor == 'receiver' else 'Strict sender'}", "",
                  "| Attack | Arm | Final Acc (%) | Cons Acc (%) | FPR (%) | Byz accept (%) | Receive MB/peer/round | Sketch+payload MB | Total GB | Saved (%) | V100 round median [range] (s) | V100 wall (s) | Quar / verify reject | NaN |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for attack in ATTACKS:
            for arm in ARM_NAMES:
                ms = [o[(anchor, attack, arm, seed)] for seed in SEEDS]
                vm = v[(anchor, attack, arm)]
                base = [o[(anchor, attack, "basic", seed)]["wire_mb_per_peer_round"] for seed in SEEDS]
                saved = [100.0 * (1.0 - ms[i]["wire_mb_per_peer_round"] / base[i]) for i in range(3)]
                lines.append(
                    f"| `{attack}` | `{arm}` | {_mean_std([m['final_acc_pct'] for m in ms])} | "
                    f"{_mean_std([m['cons_acc_pct'] for m in ms])} | {_mean_std([m['fpr_pct'] for m in ms])} | "
                    f"{_mean_std([m['byz_accept_pct'] for m in ms])} | "
                    f"{_mean_std([m['wire_mb_per_peer_round'] for m in ms])} | "
                    f"{_mean_std([m['sketch_control_mb_per_peer_round'] for m in ms])} + "
                    f"{_mean_std([m['payload_mb_per_peer_round'] for m in ms])} | "
                    f"{_mean_std([m['total_received_gb_benign'] for m in ms])} | {_mean_std(saved)} | "
                    f"{vm['round_latency_sec']:.3f} [{vm['round_latency_range_sec'][0]:.3f}..{vm['round_latency_range_sec'][1]:.3f}] | "
                    f"{vm['total_wall_sec']:.1f} | "
                    f"{_mean_std([m['quarantined_edges'] for m in ms])} / {_mean_std([m['verify_rejected_edges'] for m in ms])} | "
                    f"{sum(bool(m['had_nan']) for m in ms)}/3 |"
                )
    lines += ["", "## Paired component effects", "",
              "All differences below are computed within each attack, anchor, and seed; positive values mean an increase in the displayed metric. Per-run metrics, accuracy checkpoints, byte breakdowns, and V100 latency components are in the paired JSON datasets.", "",
              "| Anchor | Attack | Contrast | Δ Final Acc (pp) | Δ Receive MB/peer/round | Δ V100 round (s) |",
              "|---|---|---|---:|---:|---:|"]
    contrasts = (("sketch on FP32", "sketch", "basic"), ("quarantine on FP32", "sketch_quarantine", "sketch"),
                 ("4-bit alone", "q4", "basic"), ("sketch on 4-bit", "q4_sketch", "q4"),
                 ("quarantine on 4-bit", "full", "q4_sketch"), ("4-bit with sketch", "q4_sketch", "sketch"),
                 ("4-bit with quarantine", "full", "sketch_quarantine"))
    for anchor in ANCHORS:
        for attack in ATTACKS:
            for title, treated, control in contrasts:
                acc = [o[(anchor, attack, treated, seed)]["final_acc_pct"] - o[(anchor, attack, control, seed)]["final_acc_pct"] for seed in SEEDS]
                wire = [o[(anchor, attack, treated, seed)]["wire_mb_per_peer_round"] - o[(anchor, attack, control, seed)]["wire_mb_per_peer_round"] for seed in SEEDS]
                latency = v[(anchor, attack, treated)]["round_latency_sec"] - v[(anchor, attack, control)]["round_latency_sec"]
                lines.append(f"| `{anchor}` | `{attack}` | {title} | {_mean_std(acc)} | {_mean_std(wire)} | {latency:+.3f} |")
    lines += ["", "## Accuracy progression", "",
              "Benign per-peer test accuracy is evaluated after rounds 1, 5, 10, 15, 20, and 25. Values are three-seed mean ± standard deviation; per-run accuracy and consensus checkpoints are in the A100 dataset.", "",
              "| Anchor | Attack | Arm | R1 | R5 | R10 | R15 | R20 | R25 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for anchor in ANCHORS:
        for attack in ATTACKS:
            for arm in ARM_NAMES:
                checkpoints = [o[(anchor, attack, arm, seed)]["accuracy_history"] for seed in SEEDS]
                cells = [
                    _mean_std([float(hist[idx]["final_acc_pct"]) for hist in checkpoints])
                    for idx in range(6)
                ]
                lines.append(f"| `{anchor}` | `{attack}` | `{arm}` | " + " | ".join(cells) + " |")
    lines += ["", "## Measurement limits", "",
              "The 20-peer study measures quality and logical receive volume under LocalTransport. Only the two-node V100 study measures physical TCP round latency. V100 timing uses one seed, and the six-arm grid does not test adaptive sketch forgery. Earlier EF, flat-versus-per-layer, INT8, and Top-k results remain separate historical ablations.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("make-v100-manifest")
    make.add_argument("--output-root", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--commit", required=True)
    make.add_argument("--data-dir", required=True)
    run = sub.add_parser("run-v100-batch")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--batch", type=int, required=True)
    export = sub.add_parser("export")
    export.add_argument("--octave-root", type=Path, required=True)
    export.add_argument("--v100-manifest", type=Path, required=True)
    export.add_argument("--out-octave", type=Path, required=True)
    export.add_argument("--out-v100", type=Path, required=True)
    export.add_argument("--out-report", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "make-v100-manifest":
        write_v100_manifest(build_v100_manifest(args.output_root, args.commit, args.data_dir), args.out)
    elif args.command == "run-v100-batch":
        run_v100_batch(args.manifest, args.batch)
    else:
        manifest = json.loads(args.v100_manifest.read_text(encoding="utf-8"))
        octave, v100 = collect_ablation_data(args.octave_root, manifest)
        for path, obj in ((args.out_octave, octave), (args.out_v100, v100)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(format_ablation_report(octave, v100), encoding="utf-8")


if __name__ == "__main__":
    main()
