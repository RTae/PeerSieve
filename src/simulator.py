from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import socket
import time

import numpy as np
import torch
import torch.nn as nn

from src.aggregators import AggregatorConfig
from src.attacks import (
    AttackConfig,
    apply_round_attack,
    is_sketch_spoof_attack,
    label_flip_mode_for_attack,
    spoof_sketch_vector,
)
from src.data import (
    PartitionedDataset,
    apply_label_flip,
    load_cifar10_tensors,
    make_synthetic_cifar_tensors,
    partition_dirichlet_balanced,
)
from src.logging_utils import current_git_commit, get_logger, run_log_sink
from src.metrics import MetricsTracker
from src.models import build_model, evaluate_accuracy, model_to_vector, vector_to_model
from src.peer import LocalStepResult, PeerNode, PeerPayload, sync_device
from src.quant import QuantConfig
from src.sketch import (
    COMMIT_BYTES,
    NONCE_BYTES,
    SketchConfig,
    compute_payload_commitment,
    derive_revealed_round_seed,
    make_round_nonce,
)
from src.topology import build_topology, select_byzantine_nodes, topology_summary
from src.transport import LocalTransport

logger = get_logger()


@dataclass
class ExperimentConfig:
    """Full configuration for one TrustGraph-DFL training and evaluation run."""

    # Dataset and partitioning (TrustGraph-DFL Section 5.1)
    dataset: str = "cifar10"  # cifar10 or synthetic
    data_dir: str = "data"
    download_data: bool = True
    n_nodes: int = 20
    samples_per_node: int = 500
    alpha_dir: float = 0.5
    val_frac: float = 0.1
    val_split: str = "local"  # local (paper) or iid (balanced validation)
    # Model and local training (TrustGraph-DFL Section 5.1)
    model_name: str = "cnn2x2"
    rounds: int = 200
    local_epochs: int = 1
    lr: float = 0.01
    lr_schedule: str = "constant"  # constant or cosine
    momentum: float = 0.9
    persist_momentum: bool = False
    weight_decay: float = 1e-4
    batch_size: int = 64
    augment: bool = False
    grad_clip_norm: float = 0.0
    val_grad_weight_decay: bool = False
    byz_local_epochs: int = 0
    # Topology
    topology: str = "random"  # ring, random, or small_world
    er_p: float = 0.3
    ws_k: int = 4
    ws_p: float = 0.3
    # Byzantine setup
    byzantine_frac: float = 0.3
    attack: str = "label_flip"  # none, label_flip, label_flip_all, model_poison, random_noise, sketch_spoof, adaptive_sketch_spoof, or alie
    poison_lambda: float = 10.0
    noise_sigma: float = 0.5
    alie_z: float = 1.5
    # Aggregator
    aggregator: str = "trustgraph"
    alpha: float = 0.5
    val_grad_sign: str = "descent"  # descent (-grad) or ascent (+grad)
    trustgraph_use_relu: bool = True
    trustgraph_metric: str = "cosine"
    trustgraph_score_threshold: float = 0.0
    trustgraph_clip_norm: bool = False
    trustgraph_clip_mode: str = "update"
    trustgraph_clip_factor: float = 2.0
    trustgraph_delta_mode: str = "sender"
    # Pre-transfer CountSketch screening
    sketch_enabled: bool = False
    sketch_rows: int = 5
    sketch_width: int = 16384
    sketch_margin: float = 0.0
    sketch_verify: bool = True
    sketch_verify_tol: float = 1e-3
    sketch_reciprocal: bool = True
    sketch_quarantine_rounds: int = 10
    sketch_quarantine_streak: int = 4
    sketch_commit_reveal: bool = False
    sketch_adaptive_margin_z: float = 0.0
    sketch_skip_quarantined: bool = False
    sketch_escalate_cosine_quarantine: bool = False
    sketch_shadow_probation_check: bool = False
    sketch_fast_hash: bool = True
    # Compression with residual error feedback (4-bit / 8-bit block quantization or Top-k)
    quant_enabled: bool = False
    quant_mode: str = "block_q4"
    quant_bits: int = 4
    quant_block_size: int = 64
    quant_error_feedback: bool = True
    quant_verify_tol_floor: float = 0.25
    quant_preserve_small_tensors: bool = False
    quant_analytical_verify_bound: bool = False
    quant_analytical_verify_sigma: float = 2.0
    quant_topk_ratio: float = 0.0
    # Execution and logging
    seed: int = 42
    device: str = "auto"  # auto, cpu, cuda, or mps
    eval_every: int = 5
    eval_batch_size: int = 512
    output_dir: str | None = None
    verbose: bool = True

    def aggregator_config(self) -> AggregatorConfig:
        """Build and validate the AggregatorConfig from this experiment configuration.

        Returns:
            Validated AggregatorConfig instance.
        """
        cfg = AggregatorConfig(
            name=self.aggregator,
            alpha=self.alpha,
            val_grad_sign=self.val_grad_sign,
            trustgraph_use_relu=self.trustgraph_use_relu,
            trustgraph_metric=self.trustgraph_metric,
            trustgraph_score_threshold=self.trustgraph_score_threshold,
            trustgraph_clip_norm=self.trustgraph_clip_norm,
            trustgraph_clip_mode=self.trustgraph_clip_mode,
            trustgraph_clip_factor=self.trustgraph_clip_factor,
            trustgraph_delta_mode=self.trustgraph_delta_mode,
        )
        cfg.validate()
        return cfg

    def attack_config(self) -> AttackConfig:
        """Build and validate the AttackConfig from this experiment configuration.

        Returns:
            Validated AttackConfig instance.
        """
        cfg = AttackConfig(
            name=self.attack,
            poison_lambda=self.poison_lambda,
            noise_sigma=self.noise_sigma,
            alie_z=self.alie_z,
        )
        cfg.validate()
        return cfg

    def sketch_config(self) -> SketchConfig:
        """Build and validate SketchConfig from this experiment configuration.

        Returns:
            SketchConfig instance validated when screening is enabled.
        """
        cfg = SketchConfig(
            enabled=self.sketch_enabled,
            rows=self.sketch_rows,
            width=self.sketch_width,
            margin=self.sketch_margin,
            verify=self.sketch_verify,
            verify_tol=self.sketch_verify_tol,
            reciprocal=self.sketch_reciprocal,
            quarantine_rounds=self.sketch_quarantine_rounds,
            quarantine_streak=self.sketch_quarantine_streak,
            seed=self.seed + 5000,
            commit_reveal=self.sketch_commit_reveal,
            adaptive_margin_z=self.sketch_adaptive_margin_z,
            skip_quarantined_sketches=self.sketch_skip_quarantined,
            escalate_cosine_quarantine=self.sketch_escalate_cosine_quarantine,
            shadow_probation_check=self.sketch_shadow_probation_check,
            fast_hash=self.sketch_fast_hash,
        )
        if cfg.enabled:
            cfg.validate()
            if self.trustgraph_metric != "cosine" or not self.trustgraph_use_relu:
                raise ValueError("CountSketch screening requires trustgraph_metric='cosine' and trustgraph_use_relu=True.")
        return cfg

    def quant_config(self) -> QuantConfig:
        """Build and validate QuantConfig from this experiment configuration.

        Returns:
            QuantConfig instance validated when compression is enabled.
        """
        eff_bits = 8 if (self.quant_mode == "block_q8" and self.quant_bits == 4) else self.quant_bits
        cfg = QuantConfig(
            enabled=self.quant_enabled,
            bits=eff_bits,
            block_size=self.quant_block_size,
            error_feedback=self.quant_error_feedback,
            verify_tol_floor=self.quant_verify_tol_floor,
            mode=self.quant_mode,
            preserve_small_tensors=self.quant_preserve_small_tensors,
            analytical_verify_bound=self.quant_analytical_verify_bound,
            analytical_verify_sigma=self.quant_analytical_verify_sigma,
            topk_ratio=self.quant_topk_ratio,
        )
        if cfg.enabled:
            cfg.validate()
        return cfg


def resolve_device(requested: str) -> torch.device:
    """Resolve 'auto' to CUDA, MPS, or CPU, or return the explicitly requested device.

    Args:
        requested: Device string ('auto', 'cpu', 'cuda', or 'mps').

    Returns:
        Resolved torch.device object.
    """
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators.

    Args:
        seed: Integer random seed.

    Returns:
        None.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_dataset(cfg: ExperimentConfig, only_rank: int | None = None) -> PartitionedDataset:
    """Load CIFAR-10 or synthetic tensors and split them across peers with balanced Dirichlet partitioning.

    Args:
        cfg: Experiment configuration specifying dataset, node count, shard size, and split mode.
        only_rank: Optional peer rank to materialize tensors for; other ranks receive empty shards.

    Returns:
        PartitionedDataset ready for peer training and evaluation.
    """
    if cfg.dataset == "cifar10":
        x_tr, y_tr, x_te, y_te = load_cifar10_tensors(cfg.data_dir, download=cfg.download_data)
    elif cfg.dataset == "synthetic":
        n_total = cfg.n_nodes * cfg.samples_per_node
        x_tr, y_tr, x_te, y_te = make_synthetic_cifar_tensors(
            n_train=max(n_total, 2000),
            n_test=1000,
            seed=cfg.seed,
        )
    else:
        raise ValueError(f"Unknown dataset: {cfg.dataset!r}")

    return partition_dirichlet_balanced(
        x_train=x_tr,
        y_train=y_tr,
        x_test=x_te,
        y_test=y_te,
        n_nodes=cfg.n_nodes,
        samples_per_node=cfg.samples_per_node,
        alpha_dir=cfg.alpha_dir,
        val_frac=cfg.val_frac,
        val_split=cfg.val_split,
        seed=cfg.seed,
        only_rank=only_rank,
    )


def learning_rate_for_round(cfg: ExperimentConfig, round_idx: int) -> float:
    """Return the SGD learning rate for round_idx under constant or cosine decay.

    Args:
        cfg: Experiment configuration specifying base lr, lr_schedule, and total rounds.
        round_idx: Zero-based round index.

    Returns:
        Learning rate float for the current round.
    """
    if cfg.lr_schedule == "constant":
        return cfg.lr
    if cfg.lr_schedule == "cosine":
        lr_min = 0.05 * cfg.lr
        frac = round_idx / max(cfg.rounds - 1, 1)
        return lr_min + 0.5 * (cfg.lr - lr_min) * (1.0 + math.cos(math.pi * frac))
    raise ValueError(f"Unknown lr_schedule: {cfg.lr_schedule!r}")


def should_eval(round_idx: int, total_rounds: int, eval_every: int) -> bool:
    """Check whether test evaluation should run on round_idx.

    Args:
        round_idx: Zero-based round index.
        total_rounds: Total number of rounds in the run.
        eval_every: Evaluation stride in rounds (<= 0 evaluates only the final round).

    Returns:
        True if evaluation should run on this round, False otherwise.
    """
    if eval_every <= 0:
        return round_idx == total_rounds - 1
    return (round_idx == 0) or ((round_idx + 1) % eval_every == 0) or (round_idx == total_rounds - 1)


def _evaluate_benign_peers(
    peers: list[PeerNode],
    benign_ids: list[int],
    work_model: nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    eval_batch_size: int,
) -> dict[str, float]:
    """Evaluate all benign peer models and their consensus parameter average on the test set.

    Args:
        peers: List of all PeerNode instances.
        benign_ids: List of benign peer IDs to evaluate.
        work_model: Reusable PyTorch model used to evaluate the consensus parameter average.
        x_test: Held-out test images on device.
        y_test: Held-out test labels on device.
        eval_batch_size: Evaluation mini-batch size.

    Returns:
        Dictionary of per-peer mean/std/min/max accuracy, mean loss, and consensus accuracy/loss.
    """
    accs: list[float] = []
    losses: list[float] = []
    for i in benign_ids:
        acc, loss = peers[i].evaluate(x_test, y_test, eval_batch_size)
        accs.append(acc)
        losses.append(loss)

    consensus_vec = torch.stack([peers[i].model_vec for i in benign_ids], dim=0).mean(dim=0)
    vector_to_model(consensus_vec, work_model)
    cons_acc, cons_loss = evaluate_accuracy(work_model, x_test, y_test, batch_size=eval_batch_size)
    return {
        "benign_test_acc_mean": float(np.mean(accs)),
        "benign_test_acc_std": float(np.std(accs)),
        "benign_test_acc_min": float(np.min(accs)),
        "benign_test_acc_max": float(np.max(accs)),
        "benign_test_loss_mean": float(np.mean(losses)),
        "consensus_test_acc": float(cons_acc),
        "consensus_test_loss": float(cons_loss),
    }


def run_experiment(
    cfg: ExperimentConfig,
    preloaded_data: PartitionedDataset | None = None,
) -> dict[str, object]:
    """Run one synchronous DFL experiment over PeerNode and LocalTransport.

    Args:
        cfg: Full experiment configuration.
        preloaded_data: Optional pre-partitioned dataset reused across suite runs.

    Returns:
        Dictionary with 'summary' (summary.json dict) and 'history' (list of per-round records).
    """
    agg_cfg = cfg.aggregator_config()
    atk_cfg = cfg.attack_config()
    sketch_cfg = cfg.sketch_config()
    quant_cfg = cfg.quant_config()
    byz_frac_eff = 0.0 if cfg.attack == "none" else cfg.byzantine_frac
    byzantine_ids = select_byzantine_nodes(cfg.n_nodes, byz_frac_eff, seed=cfg.seed + 1000)
    benign_ids = [i for i in range(cfg.n_nodes) if i not in byzantine_ids]
    if not benign_ids:
        raise ValueError(
            f"Configuration selects {len(byzantine_ids)}/{cfg.n_nodes} Byzantine peers "
            f"(byzantine_frac={byz_frac_eff}); at least 1 benign peer is required."
        )
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)

    data = preloaded_data if preloaded_data is not None else prepare_dataset(cfg)
    graph = build_topology(
        name=cfg.topology,
        n_nodes=cfg.n_nodes,
        er_p=cfg.er_p,
        ws_k=cfg.ws_k,
        ws_p=cfg.ws_p,
        seed=cfg.seed,
    )
    topo_info = topology_summary(graph, byzantine_ids)

    work_model = build_model(cfg.model_name, num_classes=data.num_classes).to(device)
    init_vec = model_to_vector(work_model)
    param_count = int(init_vec.numel())

    flip_mode = label_flip_mode_for_attack(cfg.attack)
    peers: list[PeerNode] = []
    for i, nd in enumerate(data.nodes):
        is_byz = i in byzantine_ids
        y_i = apply_label_flip(nd.y_train, mode=flip_mode) if (flip_mode and is_byz) else nd.y_train
        peers.append(
            PeerNode(
                peer_id=i,
                neighbors=list(graph.neighbors(i)),
                is_byzantine=is_byz,
                model=work_model,
                init_vec=init_vec,
                x_train=nd.x_train.to(device),
                y_train=y_i.to(device),
                x_val=nd.x_val.to(device),
                y_val=nd.y_val.to(device),
                device=device,
            )
        )

    x_test = data.x_test.to(device)
    y_test = data.y_test.to(device)
    transport = LocalTransport()
    send_both_vectors = cfg.trustgraph_delta_mode != "receiver"
    if quant_cfg.enabled:
        for peer in peers:
            peer.init_quant_state(init_vec, quant_cfg)
    tracker = MetricsTracker(
        graph,
        benign_ids,
        byzantine_ids,
        param_count,
        cfg.rounds,
        sketch_cfg=sketch_cfg,
        send_both_vectors=send_both_vectors,
        quant_cfg=quant_cfg,
        param_layout=(peers[0].param_layout if peers else None),
    )

    train_gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 2000)
    attack_gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 3000)

    out_path = Path(cfg.output_dir) if cfg.output_dir else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "config": asdict(cfg),
                    "execution_mode": "local",
                    "resolved_device": str(device),
                    "param_count": param_count,
                    "topology": topo_info,
                },
                f,
                indent=2,
            )

    had_nan = False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_run_start = time.perf_counter()
    log_file = (out_path / "run.log") if out_path is not None else None
    history_file = None

    with run_log_sink(log_file):
        if cfg.verbose:
            logger.info(
                "Start local run: model={} dataset={} n_nodes={} topo={} attack={} byz={:.0%} delta={} rounds={} seed={} device={}",
                cfg.model_name,
                cfg.dataset,
                cfg.n_nodes,
                cfg.topology,
                cfg.attack,
                byz_frac_eff,
                cfg.trustgraph_delta_mode,
                cfg.rounds,
                cfg.seed,
                device,
            )
        try:
            history_file = open(out_path / "history.jsonl", "w", encoding="utf-8") if out_path is not None else None
            for r in range(cfg.rounds):
                t_round_start = time.perf_counter()
                lr_now = learning_rate_for_round(cfg, r)

                steps: list[LocalStepResult] = []
                benign_train_sec = 0.0
                benign_val_sec = 0.0
                n_benign_seen = 0
                for i, peer in enumerate(peers):
                    skip = peer.is_byzantine and cfg.attack in {
                        "model_poison",
                        "random_noise",
                        "sketch_spoof",
                        "adaptive_sketch_spoof",
                        "alie",
                    }
                    node_epochs = (
                        cfg.byz_local_epochs if (peer.is_byzantine and cfg.byz_local_epochs > 0) else cfg.local_epochs
                    )
                    step = peer.local_step(
                        lr=lr_now,
                        momentum=cfg.momentum,
                        weight_decay=cfg.weight_decay,
                        batch_size=cfg.batch_size,
                        epochs=node_epochs,
                        augment=cfg.augment,
                        grad_clip_norm=cfg.grad_clip_norm,
                        val_grad_weight_decay=cfg.val_grad_weight_decay,
                        train_gen=train_gen,
                        skip_training=skip,
                        persist_momentum=cfg.persist_momentum,
                    )
                    steps.append(step)
                    if not peer.is_byzantine:
                        benign_train_sec += step.train_sec
                        benign_val_sec += step.val_grad_sec
                        n_benign_seen += 1

                prev_models = [s.prev_model for s in steps]
                post_models = [s.post_model for s in steps]
                updates = [s.update for s in steps]
                apply_round_attack(
                    attack_cfg=atk_cfg,
                    byzantine_ids=byzantine_ids,
                    benign_ids=benign_ids,
                    prev_models=prev_models,
                    post_models=post_models,
                    updates=updates,
                    generator=attack_gen,
                    sketch_cfg=sketch_cfg,
                    round_idx=r,
                    delta_mode=cfg.trustgraph_delta_mode,
                )

                outgoing = {
                    i: PeerPayload(sender_id=i, post_model=post_models[i], update=updates[i])
                    for i in range(cfg.n_nodes)
                }
                transport.stage_round(outgoing)

                serve_maps: dict[int, dict[int, bool]] = {
                    i: (peers[i].build_serve_map(sketch_cfg, r) if sketch_cfg.enabled else {j: True for j in peers[i].neighbors})
                    for i in range(cfg.n_nodes)
                }
                sk_recv_sources: dict[int, list[int]] = {i: list(peers[i].neighbors) for i in range(cfg.n_nodes)}
                sk_send_targets: dict[int, list[int]] = {i: list(peers[i].neighbors) for i in range(cfg.n_nodes)}
                sk_refused_by_peer: dict[int, frozenset[int]] = {i: frozenset() for i in range(cfg.n_nodes)}
                if sketch_cfg.enabled and sketch_cfg.skip_quarantined_sketches:
                    want_sketch: dict[int, dict[int, bool]] = {}
                    for i in range(cfg.n_nodes):
                        q_i = peers[i].quarantined_neighbors(r)
                        want_sketch[i] = {j: (j not in q_i) for j in peers[i].neighbors}
                    for i in range(cfg.n_nodes):
                        sk_recv_sources[i] = [
                            j for j in peers[i].neighbors if want_sketch[i][j] and serve_maps[j].get(i, True)
                        ]
                        sk_send_targets[i] = [
                            j for j in peers[i].neighbors if want_sketch[j].get(i, True) and serve_maps[i].get(j, True)
                        ]
                        sk_refused_by_peer[i] = frozenset(
                            j for j in peers[i].neighbors if want_sketch[i][j] and not serve_maps[j].get(i, True)
                        )

                active_receivers = set(benign_ids) | (
                    set(byzantine_ids) if cfg.attack in {"label_flip", "label_flip_all"} else set()
                )
                pre_compressed_from: dict[int, dict[int, torch.Tensor]] = {}
                pre_enc_sec_by_peer: dict[int, float] = {}
                round_seed: int | None = None
                round_commits: dict[int, dict[int, bytes]] | None = None
                round_nonces: dict[int, bytes] | None = None
                if sketch_cfg.enabled and sketch_cfg.commit_reveal:
                    round_nonces = {i: make_round_nonce() for i in range(cfg.n_nodes)}
                    round_commits = {i: {} for i in range(cfg.n_nodes)}
                    if quant_cfg.enabled:
                        for src in range(cfg.n_nodes):
                            cand_targets = [
                                dst
                                for dst in sk_send_targets[src]
                                if ((src not in byzantine_ids) or (dst in active_receivers))
                            ]
                            c_map, e_sec = peers[src].compress_for_neighbors(
                                cand_targets,
                                outgoing[src],
                                quant_cfg,
                                send_both_vectors,
                                commit_shadows=False,
                            )
                            pre_compressed_from[src] = c_map
                            pre_enc_sec_by_peer[src] = e_sec
                            for dst, wire_buf in c_map.items():
                                round_commits[src][dst] = compute_payload_commitment(
                                    wire_buf, round_nonces[src], r, src
                                )
                    else:
                        for src in range(cfg.n_nodes):
                            commit_vec = (
                                outgoing[src].post_model
                                if cfg.trustgraph_delta_mode == "receiver"
                                else outgoing[src].update
                            )
                            digest = compute_payload_commitment(commit_vec, round_nonces[src], r, src)
                            for dst in peers[src].neighbors:
                                round_commits[src][dst] = digest
                    round_seed = derive_revealed_round_seed(sketch_cfg.seed, r, round_nonces)

                outgoing_sketches: dict[int, torch.Tensor] = {}
                out_sketch_secs: dict[int, float] = {}
                if sketch_cfg.enabled:
                    spoof_vec: torch.Tensor | None = None
                    if byzantine_ids and is_sketch_spoof_attack(cfg.attack):
                        benign_prev_mean = torch.stack([prev_models[i] for i in benign_ids], dim=0).mean(dim=0)
                        benign_update_mean = torch.stack([updates[i] for i in benign_ids], dim=0).mean(dim=0)
                        spoof_vec = spoof_sketch_vector(
                            benign_prev_mean,
                            benign_update_mean,
                            cfg.trustgraph_delta_mode,
                        )
                    for i in range(cfg.n_nodes):
                        if sketch_cfg.skip_quarantined_sketches and not sk_send_targets[i]:
                            outgoing_sketches[i] = torch.zeros(
                                (sketch_cfg.rows, sketch_cfg.width), dtype=torch.float32, device=device
                            )
                            out_sketch_secs[i] = 0.0
                            continue
                        sk_i, sk_t = peers[i].compute_outgoing_sketch(
                            outgoing[i],
                            cfg.trustgraph_delta_mode,
                            sketch_cfg,
                            r,
                            spoof_vec=(spoof_vec if i in byzantine_ids else None),
                            round_seed=round_seed,
                        )
                        outgoing_sketches[i] = sk_i
                        out_sketch_secs[i] = sk_t
                    transport.stage_sketches(outgoing_sketches)

                benign_reports: list[dict[str, object]] = []
                sketch_sec_sum = 0.0
                agg_sec_sum = 0.0
                quant_sec_sum = 0.0
                sketch_bytes_sum = 0.0
                payload_bytes_sum = 0.0

                benign_screen_results: dict[
                    int, tuple[dict[int, bool], dict[int, float], float, dict[int, torch.Tensor], int]
                ] = {}
                all_requests: dict[int, dict[int, bool]] = {
                    i: {j: True for j in peers[i].neighbors} for i in range(cfg.n_nodes)
                }
                if sketch_cfg.enabled:
                    stage0_bytes = (COMMIT_BYTES + NONCE_BYTES) if sketch_cfg.commit_reveal else 0
                    sk_ctrl_bytes = 1 if sketch_cfg.skip_quarantined_sketches else 0
                    for i in benign_ids:
                        peer = peers[i]
                        nbr_sketches, _, _, _, sk_rx_raw = transport.exchange_sketches(
                            i,
                            peer.neighbors,
                            outgoing_sketches[i],
                            active_recv_neighbors=(sk_recv_sources[i] if sketch_cfg.skip_quarantined_sketches else None),
                        )
                        request_map, est_scores, scr_sec = peer.screen_neighbors(
                            steps[i], nbr_sketches, agg_cfg, sketch_cfg, r, round_seed=round_seed
                        )
                        sk_rx_total = sk_rx_raw + len(peer.neighbors) * (stage0_bytes + sk_ctrl_bytes + 1)
                        benign_screen_results[i] = (request_map, est_scores, scr_sec, nbr_sketches, sk_rx_total)
                        all_requests[i] = request_map

                compressed_from: dict[int, dict[int, torch.Tensor]] = {}
                enc_sec_by_peer: dict[int, float] = {}
                if quant_cfg.enabled:
                    for src in range(cfg.n_nodes):
                        targets = [
                            dst
                            for dst in peers[src].neighbors
                            if ((src not in byzantine_ids) or (dst in active_receivers))
                            and all_requests[dst].get(src, False)
                            and serve_maps[src].get(dst, True)
                        ]
                        if sketch_cfg.enabled and sketch_cfg.commit_reveal:
                            compressed_from[src] = {
                                dst: pre_compressed_from[src][dst]
                                for dst in targets
                                if dst in pre_compressed_from[src]
                            }
                            peers[src].commit_tx_shadow_updates(targets, outgoing[src], quant_cfg)
                            enc_sec_by_peer[src] = pre_enc_sec_by_peer.get(src, 0.0)
                        else:
                            comp_map, enc_sec = peers[src].compress_for_neighbors(
                                targets, outgoing[src], quant_cfg, send_both_vectors
                            )
                            compressed_from[src] = comp_map
                            enc_sec_by_peer[src] = enc_sec

                sync_device(device)
                t_agg0 = time.perf_counter()
                for i in benign_ids:
                    peer = peers[i]
                    nbr_commits_i = (
                        {j: round_commits[j][i] for j in peer.neighbors if i in round_commits[j]}
                        if round_commits is not None
                        else None
                    )
                    nbr_nonces_i = (
                        {j: round_nonces[j] for j in peer.neighbors} if round_nonces is not None else None
                    )
                    if quant_cfg.enabled:
                        rx_wire = {j: compressed_from[j][i] for j in peer.neighbors if i in compressed_from[j]}
                        received, dec_sec = peer.decompress_from_neighbors(
                            rx_wire,
                            quant_cfg,
                            send_both_vectors,
                            neighbor_commitments=nbr_commits_i,
                            neighbor_nonces=nbr_nonces_i,
                            round_idx=r,
                            require_commitment=sketch_cfg.commit_reveal,
                        )
                        quant_sec_sum += enc_sec_by_peer[i] + dec_sec
                        payload_bytes_sum += float(sum(int(b.numel()) for b in rx_wire.values()))
                        if sketch_cfg.enabled:
                            request_map, est_scores, scr_sec, nbr_sketches, sk_rx_total = benign_screen_results[i]
                            sketch_bytes_sum += float(sk_rx_total)
                            refused_ids = sk_refused_by_peer[i] | frozenset(
                                j
                                for j in peer.neighbors
                                if request_map.get(j, False) and not serve_maps[j].get(i, True)
                            )
                            res, a_sec = peer.aggregate_received(
                                steps[i],
                                received,
                                agg_cfg,
                                cfg.attack,
                                sketch_cfg=sketch_cfg,
                                neighbor_sketches=nbr_sketches,
                                est_scores=est_scores,
                                round_idx=r,
                                quant_cfg=quant_cfg,
                                peer_refused_ids=refused_ids,
                                round_seed=round_seed,
                                neighbor_commitments=None,
                                neighbor_nonces=None,
                                received_wire=rx_wire,
                                commitment_preverified=sketch_cfg.commit_reveal,
                            )
                            sketch_sec_sum += out_sketch_secs[i] + scr_sec
                            agg_sec_sum += a_sec
                        else:
                            res, a_sec = peer.aggregate_received(
                                steps[i], received, agg_cfg, cfg.attack, quant_cfg=quant_cfg
                            )
                            agg_sec_sum += a_sec
                    elif sketch_cfg.enabled:
                        request_map, est_scores, scr_sec, nbr_sketches, sk_rx_total = benign_screen_results[i]
                        received, tx_stats = transport.pull_payloads(
                            i,
                            peer.neighbors,
                            outgoing[i],
                            request_map,
                            send_both_vectors=send_both_vectors,
                            sketch_bytes_per_nbr=sketch_cfg.sketch_bytes,
                            peer_allow_send={j: serve_maps[j].get(i, True) for j in peer.neighbors},
                            serve_map=serve_maps[i],
                            peer_wants={j: all_requests[j].get(i, False) for j in peer.neighbors},
                            sketch_bytes_recv_override=sk_rx_total,
                            sketch_bytes_sent_override=sk_rx_total,
                        )
                        res, a_sec = peer.aggregate_received(
                            steps[i],
                            received,
                            agg_cfg,
                            cfg.attack,
                            sketch_cfg=sketch_cfg,
                            neighbor_sketches=nbr_sketches,
                            est_scores=est_scores,
                            round_idx=r,
                            peer_refused_ids=(sk_refused_by_peer[i] | tx_stats.peer_refused_ids),
                            round_seed=round_seed,
                            neighbor_commitments=nbr_commits_i,
                            neighbor_nonces=nbr_nonces_i,
                        )
                        sketch_sec_sum += out_sketch_secs[i] + scr_sec
                        agg_sec_sum += a_sec
                        sketch_bytes_sum += float(tx_stats.sketch_bytes_recv)
                        payload_bytes_sum += float(tx_stats.payload_bytes_recv)
                    else:
                        received, _ = transport.exchange(
                            i, peer.neighbors, outgoing[i], send_both_vectors=send_both_vectors
                        )
                        res, _ = peer.aggregate_received(steps[i], received, agg_cfg, cfg.attack)
                    assert res is not None
                    total_nbr_w = sum(res.neighbor_weights.values())
                    byz_w = sum(res.neighbor_weights[j] for j in peer.neighbors if j in byzantine_ids)
                    benign_reports.append(
                        {
                            "rank": i,
                            "self_fallback": res.self_fallback,
                            "byz_weight_share": (byz_w / total_nbr_w) if total_nbr_w > 0.0 else 0.0,
                            "edges": [
                                {
                                    "sender_id": j,
                                    "zero_frac": res.neighbor_zero_weight_frac[j],
                                    "score": res.scores.get(j),
                                    "screened_out": j in res.screened_out_ids,
                                    "verify_rejected": j in res.verify_rejected_ids,
                                    "quarantined": j in res.quarantined_ids,
                                    "peer_refused": j in res.peer_refused_ids,
                                }
                                for j in peer.neighbors
                            ],
                        }
                    )
                sync_device(device)
                n_ben = max(len(benign_ids), 1)
                agg_sec_per_peer = (
                    (agg_sec_sum / n_ben)
                    if (sketch_cfg.enabled or quant_cfg.enabled)
                    else ((time.perf_counter() - t_agg0) / n_ben)
                )

                if byzantine_ids:
                    if cfg.attack in {"label_flip", "label_flip_all"}:
                        for m in byzantine_ids:
                            if quant_cfg.enabled:
                                rx_wire_m = {
                                    j: compressed_from[j][m] for j in peers[m].neighbors if m in compressed_from[j]
                                }
                                received_m, _ = peers[m].decompress_from_neighbors(
                                    rx_wire_m, quant_cfg, send_both_vectors
                                )
                                peers[m].aggregate_received(
                                    steps[m], received_m, agg_cfg, cfg.attack, quant_cfg=quant_cfg
                                )
                            elif sketch_cfg.enabled:
                                received, _ = transport.pull_payloads(
                                    m,
                                    peers[m].neighbors,
                                    outgoing[m],
                                    all_requests[m],
                                    send_both_vectors=send_both_vectors,
                                    sketch_bytes_per_nbr=sketch_cfg.sketch_bytes,
                                    peer_allow_send={j: serve_maps[j].get(m, True) for j in peers[m].neighbors},
                                    serve_map=serve_maps[m],
                                    peer_wants={j: all_requests[j].get(m, False) for j in peers[m].neighbors},
                                )
                                peers[m].aggregate_received(steps[m], received, agg_cfg, cfg.attack)
                            else:
                                received, _ = transport.exchange(
                                    m, peers[m].neighbors, outgoing[m], send_both_vectors=send_both_vectors
                                )
                                peers[m].aggregate_received(steps[m], received, agg_cfg, cfg.attack)
                    else:
                        benign_next_mean = torch.stack([peers[i].model_vec for i in benign_ids], dim=0).mean(dim=0)
                        for m in byzantine_ids:
                            peers[m].model_vec = benign_next_mean.clone()

                if not had_nan and any(not peers[i].has_finite_weights() for i in benign_ids):
                    had_nan = True
                    logger.warning("Non-finite weights detected on round {}/{}", r + 1, cfg.rounds)

                agg_stats = tracker.summarize_benign_round(
                    benign_reports=benign_reports,
                    agg_sec_per_peer=agg_sec_per_peer,
                    sketch_sec_per_peer=(sketch_sec_sum / n_ben) if sketch_cfg.enabled else 0.0,
                    sketch_bytes_recv_per_peer=(sketch_bytes_sum / n_ben) if sketch_cfg.enabled else 0.0,
                    payload_bytes_recv_per_peer=(payload_bytes_sum / n_ben)
                    if (sketch_cfg.enabled or quant_cfg.enabled)
                    else 0.0,
                    quant_sec_per_peer=(quant_sec_sum / n_ben) if quant_cfg.enabled else 0.0,
                )

                do_eval = should_eval(r, cfg.rounds, cfg.eval_every)
                eval_metrics = (
                    _evaluate_benign_peers(peers, benign_ids, work_model, x_test, y_test, cfg.eval_batch_size)
                    if do_eval
                    else None
                )
                denom = max(n_benign_seen, 1)
                record = tracker.record_round(
                    round_idx=r,
                    train_sec_per_peer=benign_train_sec / denom,
                    val_grad_sec_per_peer=benign_val_sec / denom,
                    agg_stats=agg_stats,
                    eval_metrics=eval_metrics,
                    round_wall_sec=time.perf_counter() - t_round_start,
                )
                if round_seed is not None:
                    record["sketch_round_seed"] = round_seed
                if history_file is not None:
                    history_file.write(json.dumps(record) + "\n")
                    history_file.flush()

                if cfg.verbose and do_eval:
                    score_str = ""
                    if record["benign_score_mean"] is not None:
                        b_s = float(record["benign_score_mean"])
                        m_s = record["byz_score_mean"]
                        m_txt = f"{float(m_s):+.3f}" if m_s is not None else "n/a"
                        score_str = f" cos(ben={b_s:+.3f},byz={m_txt})"
                    logger.info(
                        "[round {:3d}/{}] acc={:5.2f}% cons={:5.2f}% fpr={:5.1f}% byz_acc={:5.1f}%{} wall={:.2f}s",
                        r + 1,
                        cfg.rounds,
                        100.0 * float(record["benign_test_acc_mean"]),
                        100.0 * float(record["consensus_test_acc"]),
                        100.0 * float(record["fpr_round"]),
                        100.0 * float(record["byz_accept_rate"]),
                        score_str,
                        float(record["round_wall_sec"]),
                    )
        finally:
            if history_file is not None:
                history_file.close()

        peak_alloc = (
            round(float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2), 2)
            if device.type == "cuda"
            else None
        )
        peak_resv = (
            round(float(torch.cuda.max_memory_reserved(device)) / float(1024 ** 2), 2)
            if device.type == "cuda"
            else None
        )
        summary = tracker.finalize_summary(
            config_dict=asdict(cfg),
            resolved_device=str(device),
            topo_info=topo_info,
            total_wall_sec=time.perf_counter() - t_run_start,
            had_nan=had_nan,
            peak_gpu_alloc_mib=peak_alloc,
            peak_gpu_reserved_mib=peak_resv,
        )
        summary["execution_mode"] = "local"
        summary["git_commit"] = current_git_commit()
        summary["slurm_job_id"] = os.environ.get("SLURM_JOB_ID", "")
        summary["hostname"] = socket.gethostname()
        if out_path is not None:
            tmp_summary = out_path / "summary.json.tmp"
            with open(tmp_summary, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            tmp_summary.replace(out_path / "summary.json")
        if cfg.verbose:
            scr = summary["system_metrics"].get("screening_metrics")
            comp = summary["system_metrics"].get("compression_metrics")
            extra = (
                f" scr_saved={float(scr['bandwidth_saved_pct']):.1f}% verify_rej={int(scr['verify_rejected_edges'])}"
                if scr is not None
                else ""
            )
            if comp is not None:
                extra += f" comp={float(comp['compression_ratio']):.2f}x tot_saved={float(comp['total_bandwidth_saved_pct']):.1f}%"
            logger.success(
                "Finished local run in {:.1f}s: acc={:.2f}% cons={:.2f}% fpr={:.2f}% byz_acc={:.2f}%{} nan={}",
                float(summary["total_wall_sec"]),
                100.0 * float(summary["final_benign_test_acc_mean"]),
                100.0 * float(summary["final_consensus_test_acc"]),
                100.0 * float(summary["fpr_cumulative"]),
                100.0 * float(summary["byz_accept_cumulative"]),
                extra,
                had_nan,
            )

    return {"summary": summary, "history": tracker.history}
