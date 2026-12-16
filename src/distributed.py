from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import time

import numpy as np
import torch

from src.attacks import label_flip_mode_for_attack
from src.data import PartitionedDataset, apply_label_flip
from src.logging_utils import current_git_commit, get_logger, run_log_sink
from src.metrics import MetricsTracker
from src.models import build_model, evaluate_accuracy, model_to_vector, vector_to_model
from src.peer import PeerNode
from src.simulator import (
    ExperimentConfig,
    learning_rate_for_round,
    prepare_dataset,
    resolve_device,
    seed_everything,
    should_eval,
)
from src.sketch import COMMIT_BYTES, NONCE_BYTES, compute_payload_commitment, make_round_nonce
from src.topology import build_topology, select_byzantine_nodes, topology_summary
from src.transport import TcpPeerTransport, probe_interface_info


def _resolve_distributed_rank() -> tuple[int, int, int]:
    """Read distributed process rank metadata from torchrun or Slurm environment variables.

    Returns:
        Tuple of (rank, world_size, local_rank) integers.
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        return rank, world_size, local_rank
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    world_size = int(os.environ.get("SLURM_NTASKS", "1"))
    local_rank = int(os.environ.get("SLURM_LOCALID", str(rank)))
    return rank, world_size, local_rank


def _resolve_rank_device(requested: str, local_rank: int) -> torch.device:
    """Select the compute device for this rank and bind CUDA ranks by local_rank.

    Args:
        requested: Device string ('auto', 'cpu', 'cuda', or 'mps').
        local_rank: Node-local rank used to pick a visible CUDA GPU.

    Returns:
        Resolved torch.device for this peer process.
    """
    base = resolve_device(requested)
    if base.type == "cuda":
        n_gpu = max(1, torch.cuda.device_count())
        gpu_idx = local_rank % n_gpu
        torch.cuda.set_device(gpu_idx)
        return torch.device(f"cuda:{gpu_idx}")
    return base


@contextmanager
def _serialized_download_lock(data_dir: str | Path) -> Iterator[None]:
    """Serialize dataset and pretrained-weight downloads across concurrent local ranks."""
    lock_dir = Path(data_dir)
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / ".download.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _register_and_discover_peers(
    rank: int,
    world_size: int,
    coord_dir: Path,
    iface: str | None,
    base_port: int,
    device: torch.device,
    timeout_sec: float = 90.0,
) -> list[dict[str, object]]:
    """Publish this peer's TCP endpoint into a shared directory and wait for all ranks.

    Args:
        rank: Global peer rank in [0, world_size - 1].
        world_size: Total number of participating peers.
        coord_dir: Shared filesystem directory used for peer endpoint files.
        iface: Optional Linux network interface name (defaults to loopback).
        base_port: Base TCP port; rank listens on base_port + rank.
        device: Compute device assigned to this peer.
        timeout_sec: Maximum seconds to wait for all peers to register.

    Returns:
        Ordered list of peer endpoint dictionaries for ranks 0..world_size-1.
    """
    coord_dir.mkdir(parents=True, exist_ok=True)
    net_info = probe_interface_info(iface)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    my_record: dict[str, object] = {
        "rank": rank,
        "local_rank": int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", str(rank)))),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "port": base_port + rank,
        "device": str(device),
        "gpu_name": gpu_name,
        **net_info,
    }
    tmp_p = coord_dir / f"peer_{rank}.tmp"
    fin_p = coord_dir / f"peer_{rank}.json"
    tmp_p.write_text(json.dumps(my_record), encoding="utf-8")
    tmp_p.replace(fin_p)

    max_checks = max(1, int(timeout_sec / 0.25))
    for _ in range(max_checks):
        if all((coord_dir / f"peer_{r}.json").exists() for r in range(world_size)):
            return [
                json.loads((coord_dir / f"peer_{r}.json").read_text(encoding="utf-8"))
                for r in range(world_size)
            ]
        time.sleep(0.25)
    raise RuntimeError(f"Rank {rank} timed out waiting for {world_size} peer endpoints in {coord_dir}.")


def run_distributed_peer(
    cfg: ExperimentConfig,
    rank: int,
    world_size: int,
    local_rank: int,
    transport: TcpPeerTransport | None = None,
    preloaded_data: PartitionedDataset | None = None,
    init_vec: torch.Tensor | None = None,
    iface: str | None = None,
    base_port: int = 29600,
    coord_dir: Path | None = None,
) -> dict[str, object] | None:
    """Run one decentralized FL peer process (one rank per PeerNode).

    Args:
        cfg: Base experiment configuration; world_size overrides n_nodes.
        rank: Global peer rank in [0, world_size - 1].
        world_size: Total number of peer processes.
        local_rank: Node-local rank used for GPU assignment.
        transport: Optional pre-built TcpPeerTransport (used by offline socketpair tests).
        preloaded_data: Optional pre-partitioned dataset shared across threads in tests.
        init_vec: Optional shared initial parameter vector to bypass per-rank model init RNG.
        iface: Optional Linux network interface name for TCP sockets.
        base_port: Base TCP port for peer listeners.
        coord_dir: Optional coordination directory for endpoint discovery.

    Returns:
        Dictionary with 'summary' and 'history' on rank 0, or None on non-zero ranks.
    """
    run_cfg = replace(cfg, n_nodes=world_size)
    log = get_logger(rank=rank, include_host=True)
    agg_cfg = run_cfg.aggregator_config()
    atk_cfg = run_cfg.attack_config()
    sketch_cfg = run_cfg.sketch_config()
    quant_cfg = run_cfg.quant_config()
    byz_frac_eff = 0.0 if run_cfg.attack == "none" else run_cfg.byzantine_frac
    byzantine_ids = select_byzantine_nodes(world_size, byz_frac_eff, seed=run_cfg.seed + 1000)
    benign_ids = [i for i in range(world_size) if i not in byzantine_ids]
    if not benign_ids:
        raise ValueError(
            f"Configuration selects {len(byzantine_ids)}/{world_size} Byzantine peers "
            f"(byzantine_frac={byz_frac_eff}); at least 1 benign peer is required."
        )
    if init_vec is None:
        seed_everything(run_cfg.seed)
    device = _resolve_rank_device(run_cfg.device, local_rank)

    needs_download_lock = (
        preloaded_data is None
        and world_size > 1
        and run_cfg.download_data
        and (run_cfg.dataset == "cifar10" or run_cfg.model_name == "resnet18_pretrained")
    )
    lock_ctx = _serialized_download_lock(run_cfg.data_dir) if needs_download_lock else nullcontext()
    with lock_ctx:
        data = preloaded_data if preloaded_data is not None else prepare_dataset(run_cfg, only_rank=rank)
        num_classes = data.num_classes
        model = build_model(run_cfg.model_name, num_classes=num_classes).to(device)

    graph = build_topology(
        name=run_cfg.topology,
        n_nodes=world_size,
        er_p=run_cfg.er_p,
        ws_k=run_cfg.ws_k,
        ws_p=run_cfg.ws_p,
        seed=run_cfg.seed,
    )
    topo_info = topology_summary(graph, byzantine_ids)

    neighbors = list(graph.neighbors(rank))
    is_byz = rank in byzantine_ids
    shard = data.nodes[rank]
    flip_mode = label_flip_mode_for_attack(run_cfg.attack)
    y_train_local = apply_label_flip(shard.y_train, mode=flip_mode) if (flip_mode and is_byz) else shard.y_train
    x_tr_dev = shard.x_train.to(device)
    y_tr_dev = y_train_local.to(device)
    x_va_dev = shard.x_val.to(device)
    y_va_dev = shard.y_val.to(device)
    x_test = data.x_test.to(device)
    y_test = data.y_test.to(device)
    if preloaded_data is None:
        del data, shard, y_train_local

    peer_init_vec = init_vec.clone().to(device) if init_vec is not None else model_to_vector(model)
    param_count = int(peer_init_vec.numel())

    peer = PeerNode(
        peer_id=rank,
        neighbors=neighbors,
        is_byzantine=is_byz,
        model=model,
        init_vec=peer_init_vec,
        x_train=x_tr_dev,
        y_train=y_tr_dev,
        x_val=x_va_dev,
        y_val=y_va_dev,
        device=device,
    )
    if quant_cfg.enabled:
        peer.init_quant_state(peer_init_vec, quant_cfg)

    owns_transport = transport is None
    owns_coord_dir = coord_dir is None and owns_transport
    cdir: Path | None = None
    peer_endpoints: list[dict[str, object]] = []
    if transport is None:
        out_base = Path(run_cfg.output_dir) if run_cfg.output_dir else Path("outputs/distributed_tmp")
        slurm_job = os.environ.get("SLURM_JOB_ID")
        slurm_step = os.environ.get("SLURM_STEP_ID")
        slurm_nonce = f"{slurm_job}_s{slurm_step}" if (slurm_job and slurm_step) else slurm_job
        run_nonce = (
            os.environ.get("DIST_RUN_ID")
            or slurm_nonce
            or os.environ.get("TORCHELASTIC_RUN_ID")
            or f"port{base_port}_ppid{os.getppid()}"
        )
        cdir = coord_dir if coord_dir is not None else out_base / f"coord_{run_nonce}"
        try:
            peer_endpoints = _register_and_discover_peers(
                rank=rank,
                world_size=world_size,
                coord_dir=cdir,
                iface=iface,
                base_port=base_port,
                device=device,
            )
            send_both = run_cfg.trustgraph_delta_mode != "receiver"
            transport = TcpPeerTransport.connect_tcp(
                rank=rank,
                world_size=world_size,
                neighbors=neighbors,
                param_count=param_count,
                device=device,
                peers=peer_endpoints,
                send_both_vectors=send_both,
                sketch_elems=(sketch_cfg.sketch_elems if sketch_cfg.enabled else 0),
                quant_wire_bytes_per_vec=(
                    quant_cfg.wire_bytes(param_count, layout=peer.param_layout) if quant_cfg.enabled else 0
                ),
            )
        except BaseException:
            if owns_coord_dir and rank == 0:
                shutil.rmtree(cdir, ignore_errors=True)
            raise

    out_path = Path(run_cfg.output_dir) if (rank == 0 and run_cfg.output_dir) else None
    tracker = (
        MetricsTracker(
            graph,
            benign_ids,
            byzantine_ids,
            param_count,
            run_cfg.rounds,
            sketch_cfg=sketch_cfg,
            send_both_vectors=bool(transport.send_both_vectors),
            quant_cfg=quant_cfg,
            param_layout=peer.param_layout,
        )
        if rank == 0
        else None
    )
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "config": asdict(run_cfg),
                    "execution_mode": "distributed",
                    "world_size": world_size,
                    "resolved_device": str(device),
                    "param_count": param_count,
                    "topology": topo_info,
                    "peers": peer_endpoints,
                },
                f,
                indent=2,
            )

    train_gen = torch.Generator(device="cpu").manual_seed(run_cfg.seed + 2000 + rank)
    attack_gen = torch.Generator(device="cpu").manual_seed(run_cfg.seed + 3000 + rank)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    had_nan = False
    t_run_start = time.perf_counter()
    log_file = (out_path / "run.log") if (rank == 0 and out_path is not None) else None
    history_file = None

    with run_log_sink(log_file):
        try:
            history_file = open(out_path / "history.jsonl", "w", encoding="utf-8") if out_path is not None else None
            if rank == 0 and run_cfg.verbose:
                log.info(
                    "Start distributed run: world={} model={} topo={} attack={} byz={:.0%} delta={} wire={:.2f}MB/nbr rounds={} seed={} device={}",
                    world_size,
                    run_cfg.model_name,
                    run_cfg.topology,
                    run_cfg.attack,
                    byz_frac_eff,
                    run_cfg.trustgraph_delta_mode,
                    float(transport.wire_bytes_per_neighbor) / 1e6,
                    run_cfg.rounds,
                    run_cfg.seed,
                    device,
                )
            transport.barrier()
            if owns_coord_dir and rank == 0 and cdir is not None:
                shutil.rmtree(cdir, ignore_errors=True)
            for r in range(run_cfg.rounds):
                t_round_start = time.perf_counter()
                lr_now = learning_rate_for_round(run_cfg, r)
                node_epochs = (
                    run_cfg.byz_local_epochs if (is_byz and run_cfg.byz_local_epochs > 0) else run_cfg.local_epochs
                )
                step = peer.local_step(
                    lr=lr_now,
                    momentum=run_cfg.momentum,
                    persist_momentum=run_cfg.persist_momentum,
                    weight_decay=run_cfg.weight_decay,
                    batch_size=run_cfg.batch_size,
                    epochs=node_epochs,
                    augment=run_cfg.augment,
                    grad_clip_norm=run_cfg.grad_clip_norm,
                    val_grad_weight_decay=run_cfg.val_grad_weight_decay,
                    train_gen=train_gen,
                    skip_training=False,
                )
                payload = peer.prepare_decentralized_payload(
                    step,
                    atk_cfg,
                    attack_gen,
                    sketch_cfg=sketch_cfg,
                    round_idx=r,
                    delta_mode=run_cfg.trustgraph_delta_mode,
                )
                round_seed: int | None = None
                if sketch_cfg.enabled:
                    serve_map = peer.build_serve_map(sketch_cfg, r) if (sketch_cfg.reciprocal and not is_byz) else None
                    sk_send_targets = list(neighbors)
                    sk_recv_sources = list(neighbors)
                    net_sk_ctrl = 0.0
                    sk_refused: frozenset[int] = frozenset()
                    if sketch_cfg.skip_quarantined_sketches:
                        q_ids = peer.quarantined_neighbors(r)
                        want_sk = {j: (j not in q_ids) for j in neighbors}
                        sk_send_targets, sk_recv_sources, net_sk_ctrl, sk_refused = transport.negotiate_pull(
                            neighbors, want_sk, serve_map=serve_map
                        )

                    pre_comp_map: dict[int, torch.Tensor] | None = None
                    enc_sec = 0.0
                    nbr_commits: dict[int, bytes] | None = None
                    nbr_nonces: dict[int, bytes] | None = None
                    net_commit_sec = 0.0
                    if sketch_cfg.commit_reveal:
                        local_nonce = make_round_nonce()
                        commits_out: dict[int, bytes] = {}
                        if quant_cfg.enabled:
                            pre_comp_map, enc_sec = peer.compress_for_neighbors(
                                sk_send_targets,
                                payload,
                                quant_cfg,
                                bool(transport.send_both_vectors),
                                commit_shadows=False,
                            )
                            for j in sk_send_targets:
                                commits_out[j] = compute_payload_commitment(pre_comp_map[j], local_nonce, r, rank)
                        else:
                            commit_vec = (
                                payload.post_model
                                if run_cfg.trustgraph_delta_mode == "receiver"
                                else payload.update
                            )
                            digest = compute_payload_commitment(commit_vec, local_nonce, r, rank)
                            commits_out = {j: digest for j in neighbors}
                        nbr_commits, nbr_nonces, round_seed, net_commit_sec = transport.commit_reveal_round(
                            neighbors, commits_out, local_nonce, sketch_cfg.seed, r
                        )

                    spoof_vec = peer.prepare_decentralized_spoof_vec(step, atk_cfg, run_cfg.trustgraph_delta_mode)
                    if sketch_cfg.skip_quarantined_sketches and not sk_send_targets:
                        my_sketch = torch.zeros(
                            (sketch_cfg.rows, sketch_cfg.width), dtype=torch.float32, device=device
                        )
                        out_sk_sec = 0.0
                    else:
                        my_sketch, out_sk_sec = peer.compute_outgoing_sketch(
                            payload,
                            run_cfg.trustgraph_delta_mode,
                            sketch_cfg,
                            r,
                            spoof_vec=spoof_vec,
                            round_seed=round_seed,
                        )
                    nbr_sketches, sk_d2h_sec, sk_net_sec, sk_h2d_sec, sk_rx_raw = transport.exchange_sketches(
                        rank,
                        neighbors,
                        my_sketch,
                        send_targets=(sk_send_targets if sketch_cfg.skip_quarantined_sketches else None),
                        recv_sources=(sk_recv_sources if sketch_cfg.skip_quarantined_sketches else None),
                    )
                    request_map, est_scores, scr_sec = peer.screen_neighbors(
                        step, nbr_sketches, agg_cfg, sketch_cfg, r, round_seed=round_seed
                    )
                    stage0_bytes = (COMMIT_BYTES + NONCE_BYTES) if sketch_cfg.commit_reveal else 0
                    sk_ctrl_bytes = 1 if sketch_cfg.skip_quarantined_sketches else 0
                    sk_rx_override = sk_rx_raw + len(neighbors) * (stage0_bytes + sk_ctrl_bytes + 1)
                    sk_tx_override = (
                        len(sk_send_targets) * sketch_cfg.sketch_bytes
                        + len(neighbors) * (stage0_bytes + sk_ctrl_bytes + 1)
                    )
                    pre_net_sec = net_sk_ctrl + net_commit_sec + sk_net_sec

                    if quant_cfg.enabled:
                        send_targets, recv_sources, net_ctrl_sec, refused = transport.negotiate_pull(
                            neighbors, request_map, serve_map=serve_map
                        )
                        refused = sk_refused | refused
                        if pre_comp_map is not None:
                            comp_map = {j: pre_comp_map[j] for j in send_targets}
                            peer.commit_tx_shadow_updates(send_targets, payload, quant_cfg)
                        else:
                            comp_map, enc_sec = peer.compress_for_neighbors(
                                send_targets, payload, quant_cfg, bool(transport.send_both_vectors)
                            )
                        rx_wire, tx_stats = transport.exchange_compressed(
                            send_targets,
                            recv_sources,
                            comp_map,
                            sketch_d2h_sec=sk_d2h_sec,
                            sketch_net_sec=pre_net_sec + net_ctrl_sec,
                            sketch_h2d_sec=sk_h2d_sec,
                            sketch_bytes_per_nbr=sketch_cfg.sketch_bytes,
                            peer_refused_ids=refused,
                            sketch_bytes_recv_override=sk_rx_override,
                            sketch_bytes_sent_override=sk_tx_override,
                        )
                        received, dec_sec = peer.decompress_from_neighbors(
                            rx_wire,
                            quant_cfg,
                            bool(transport.send_both_vectors),
                            neighbor_commitments=nbr_commits,
                            neighbor_nonces=nbr_nonces,
                            round_idx=r,
                            require_commitment=sketch_cfg.commit_reveal,
                        )
                        agg_res, agg_sec = peer.aggregate_received(
                            step,
                            received,
                            agg_cfg,
                            run_cfg.attack,
                            sketch_cfg=sketch_cfg,
                            neighbor_sketches=nbr_sketches,
                            est_scores=est_scores,
                            round_idx=r,
                            quant_cfg=quant_cfg,
                            peer_refused_ids=tx_stats.peer_refused_ids,
                            round_seed=round_seed,
                            neighbor_commitments=None,
                            neighbor_nonces=None,
                            received_wire=rx_wire,
                            commitment_preverified=sketch_cfg.commit_reveal,
                        )
                        sketch_sec = out_sk_sec + scr_sec
                        quant_sec = enc_sec + dec_sec
                    else:
                        received, tx_stats = transport.pull_payloads(
                            rank,
                            neighbors,
                            payload,
                            request_map,
                            sketch_d2h_sec=sk_d2h_sec,
                            sketch_net_sec=pre_net_sec,
                            sketch_h2d_sec=sk_h2d_sec,
                            sketch_bytes_per_nbr=sketch_cfg.sketch_bytes,
                            serve_map=serve_map,
                            sketch_bytes_recv_override=sk_rx_override,
                            sketch_bytes_sent_override=sk_tx_override,
                        )
                        agg_res, agg_sec = peer.aggregate_received(
                            step,
                            received,
                            agg_cfg,
                            run_cfg.attack,
                            sketch_cfg=sketch_cfg,
                            neighbor_sketches=nbr_sketches,
                            est_scores=est_scores,
                            round_idx=r,
                            peer_refused_ids=(sk_refused | tx_stats.peer_refused_ids),
                            round_seed=round_seed,
                            neighbor_commitments=nbr_commits,
                            neighbor_nonces=nbr_nonces,
                        )
                        sketch_sec = out_sk_sec + scr_sec
                        quant_sec = 0.0
                elif quant_cfg.enabled:
                    comp_map, enc_sec = peer.compress_for_neighbors(
                        neighbors, payload, quant_cfg, bool(transport.send_both_vectors)
                    )
                    rx_wire, tx_stats = transport.exchange_compressed(neighbors, neighbors, comp_map)
                    received, dec_sec = peer.decompress_from_neighbors(
                        rx_wire, quant_cfg, bool(transport.send_both_vectors)
                    )
                    agg_res, agg_sec = peer.aggregate_received(
                        step, received, agg_cfg, run_cfg.attack, quant_cfg=quant_cfg
                    )
                    sketch_sec = 0.0
                    quant_sec = enc_sec + dec_sec
                else:
                    received, tx_stats = transport.exchange(rank, neighbors, payload)
                    agg_res, agg_sec = peer.aggregate_received(step, received, agg_cfg, run_cfg.attack)
                    sketch_sec = 0.0
                    quant_sec = 0.0

                local_finite = peer.has_finite_weights()
                do_eval = should_eval(r, run_cfg.rounds, run_cfg.eval_every)
                local_eval: tuple[float, float] | None = None
                if do_eval and not is_byz:
                    local_eval = peer.evaluate(x_test, y_test, run_cfg.eval_batch_size)

                edge_report: list[dict[str, object]] = []
                byz_w_share = 0.0
                self_fallback = False
                if agg_res is not None:
                    self_fallback = agg_res.self_fallback
                    total_w = sum(agg_res.neighbor_weights.values())
                    byz_w = sum(agg_res.neighbor_weights[j] for j in neighbors if j in byzantine_ids)
                    byz_w_share = (byz_w / total_w) if total_w > 0.0 else 0.0
                    for j in neighbors:
                        edge_report.append(
                            {
                                "sender_id": j,
                                "zero_frac": agg_res.neighbor_zero_weight_frac[j],
                                "score": agg_res.scores.get(j),
                                "screened_out": j in agg_res.screened_out_ids,
                                "verify_rejected": j in agg_res.verify_rejected_ids,
                                "quarantined": j in agg_res.quarantined_ids,
                                "peer_refused": j in agg_res.peer_refused_ids,
                            }
                        )

                peer_round_msg: dict[str, object] = {
                    "rank": rank,
                    "is_byzantine": is_byz,
                    "finite": local_finite,
                    "train_sec": step.train_sec,
                    "val_grad_sec": step.val_grad_sec,
                    "agg_sec": agg_sec,
                    "sketch_sec": sketch_sec,
                    "quant_sec": quant_sec,
                    "d2h_sec": tx_stats.d2h_sec,
                    "net_sec": tx_stats.net_sec,
                    "net_sketch_sec": tx_stats.net_sketch_sec,
                    "net_payload_sec": tx_stats.net_payload_sec,
                    "h2d_sec": tx_stats.h2d_sec,
                    "wire_bytes_recv": tx_stats.bytes_recv,
                    "sketch_bytes_recv": tx_stats.sketch_bytes_recv,
                    "payload_bytes_recv": tx_stats.payload_bytes_recv,
                    "self_fallback": self_fallback,
                    "byz_weight_share": byz_w_share,
                    "edges": edge_report,
                    "eval_acc": local_eval[0] if local_eval is not None else None,
                    "eval_loss": local_eval[1] if local_eval is not None else None,
                }
                gathered_msgs = transport.gather_json(peer_round_msg)
                gathered_vecs = transport.gather_tensors(peer.model_vec) if do_eval else None

                if rank == 0 and tracker is not None and gathered_msgs is not None:
                    ben_msgs = [m for m in gathered_msgs if not m["is_byzantine"]]
                    if not had_nan and any(not bool(m["finite"]) for m in ben_msgs):
                        had_nan = True
                        log.warning("Non-finite weights detected on round {}/{}", r + 1, run_cfg.rounds)

                    n_ben = max(len(ben_msgs), 1)
                    train_mean = sum(float(m["train_sec"]) for m in ben_msgs) / n_ben
                    val_mean = sum(float(m["val_grad_sec"]) for m in ben_msgs) / n_ben
                    agg_stats = tracker.summarize_benign_round(
                        benign_reports=ben_msgs,
                        agg_sec_per_peer=sum(float(m["agg_sec"]) for m in ben_msgs) / n_ben,
                        d2h_sec_per_peer=sum(float(m["d2h_sec"]) for m in ben_msgs) / n_ben,
                        net_sec_per_peer=sum(float(m["net_sec"]) for m in ben_msgs) / n_ben,
                        h2d_sec_per_peer=sum(float(m["h2d_sec"]) for m in ben_msgs) / n_ben,
                        wire_bytes_recv_per_peer=sum(float(m["wire_bytes_recv"]) for m in ben_msgs) / n_ben,
                        sketch_sec_per_peer=sum(float(m["sketch_sec"]) for m in ben_msgs) / n_ben,
                        net_sketch_sec_per_peer=sum(float(m["net_sketch_sec"]) for m in ben_msgs) / n_ben,
                        net_payload_sec_per_peer=sum(float(m["net_payload_sec"]) for m in ben_msgs) / n_ben,
                        sketch_bytes_recv_per_peer=sum(float(m["sketch_bytes_recv"]) for m in ben_msgs) / n_ben,
                        payload_bytes_recv_per_peer=sum(float(m["payload_bytes_recv"]) for m in ben_msgs) / n_ben,
                        quant_sec_per_peer=sum(float(m["quant_sec"]) for m in ben_msgs) / n_ben,
                    )

                    eval_metrics: dict[str, float] | None = None
                    if do_eval and gathered_vecs is not None:
                        accs = [float(m["eval_acc"]) for m in ben_msgs if m["eval_acc"] is not None]
                        losses = [float(m["eval_loss"]) for m in ben_msgs if m["eval_loss"] is not None]
                        cons_vec = torch.stack([gathered_vecs[i] for i in benign_ids], dim=0).mean(dim=0).to(device)
                        vector_to_model(cons_vec, peer.model)
                        cons_acc, cons_loss = evaluate_accuracy(peer.model, x_test, y_test, batch_size=run_cfg.eval_batch_size)
                        eval_metrics = {
                            "benign_test_acc_mean": float(np.mean(accs)),
                            "benign_test_acc_std": float(np.std(accs)),
                            "benign_test_acc_min": float(np.min(accs)),
                            "benign_test_acc_max": float(np.max(accs)),
                            "benign_test_loss_mean": float(np.mean(losses)),
                            "consensus_test_acc": float(cons_acc),
                            "consensus_test_loss": float(cons_loss),
                        }

                    rec = tracker.record_round(
                        round_idx=r,
                        train_sec_per_peer=train_mean,
                        val_grad_sec_per_peer=val_mean,
                        agg_stats=agg_stats,
                        eval_metrics=eval_metrics,
                        round_wall_sec=time.perf_counter() - t_round_start,
                    )
                    if round_seed is not None:
                        rec["sketch_round_seed"] = round_seed
                    if history_file is not None:
                        history_file.write(json.dumps(rec) + "\n")
                        history_file.flush()
                    if run_cfg.verbose and do_eval:
                        log.info(
                            "[round {:3d}/{}] acc={:5.2f}% cons={:5.2f}% fpr={:5.1f}% byz_acc={:5.1f}% net={:.3f}s wall={:.2f}s",
                            r + 1,
                            run_cfg.rounds,
                            100.0 * float(rec["benign_test_acc_mean"]),
                            100.0 * float(rec["consensus_test_acc"]),
                            100.0 * float(rec["fpr_round"]),
                            100.0 * float(rec["byz_accept_rate"]),
                            float(rec.get("net_sec_per_peer", 0.0)),
                            float(rec["round_wall_sec"]),
                        )
                transport.barrier()

            local_peak_alloc = (
                round(float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2), 2)
                if device.type == "cuda"
                else None
            )
            local_peak_res = (
                round(float(torch.cuda.max_memory_reserved(device)) / float(1024 ** 2), 2)
                if device.type == "cuda"
                else None
            )
            mem_reports = transport.gather_json(
                {"rank": rank, "peak_gpu_alloc_mib": local_peak_alloc, "peak_gpu_reserved_mib": local_peak_res}
            )

            if rank == 0 and tracker is not None:
                allocs = [float(m["peak_gpu_alloc_mib"]) for m in (mem_reports or []) if m["peak_gpu_alloc_mib"] is not None]
                resvs = [float(m["peak_gpu_reserved_mib"]) for m in (mem_reports or []) if m["peak_gpu_reserved_mib"] is not None]
                summary = tracker.finalize_summary(
                    config_dict=asdict(run_cfg),
                    resolved_device=str(device),
                    topo_info=topo_info,
                    total_wall_sec=time.perf_counter() - t_run_start,
                    had_nan=had_nan,
                    peak_gpu_alloc_mib=round(max(allocs), 2) if allocs else None,
                    peak_gpu_reserved_mib=round(max(resvs), 2) if resvs else None,
                )
                summary["execution_mode"] = "distributed"
                summary["git_commit"] = current_git_commit()
                summary["slurm_job_id"] = os.environ.get("SLURM_JOB_ID", "")
                summary["hostname"] = socket.gethostname()
                summary["world_size"] = world_size
                summary["send_both_vectors"] = bool(transport.send_both_vectors)
                summary["wire_bytes_per_neighbor"] = int(transport.wire_bytes_per_neighbor)
                summary["peers"] = peer_endpoints
                if out_path is not None:
                    tmp_summary = out_path / "summary.json.tmp"
                    with open(tmp_summary, "w", encoding="utf-8") as f:
                        json.dump(summary, f, indent=2)
                    tmp_summary.replace(out_path / "summary.json")
                if run_cfg.verbose:
                    scr = summary["system_metrics"].get("screening_metrics")
                    comp = summary["system_metrics"].get("compression_metrics")
                    waste_part = (
                        ""
                        if scr is not None
                        else f" waste={float(summary['system_metrics']['wasted_transfer_pct']):.1f}%"
                    )
                    extra = (
                        f" scr_saved={float(scr['bandwidth_saved_pct']):.1f}% verify_rej={int(scr['verify_rejected_edges'])}"
                        if scr is not None
                        else ""
                    )
                    if comp is not None:
                        extra += f" comp={float(comp['compression_ratio']):.2f}x tot_saved={float(comp['total_bandwidth_saved_pct']):.1f}%"
                    log.success(
                        "Finished distributed run in {:.1f}s: acc={:.2f}% cons={:.2f}% fpr={:.2f}% byz_acc={:.2f}%{}{} nan={}",
                        float(summary["total_wall_sec"]),
                        100.0 * float(summary["final_benign_test_acc_mean"]),
                        100.0 * float(summary["final_consensus_test_acc"]),
                        100.0 * float(summary["fpr_cumulative"]),
                        100.0 * float(summary["byz_accept_cumulative"]),
                        waste_part,
                        extra,
                        had_nan,
                    )
                return {"summary": summary, "history": tracker.history}
            return None
        finally:
            if history_file is not None:
                history_file.close()
            if owns_transport and transport is not None:
                transport.close()
            if owns_coord_dir and rank == 0 and cdir is not None:
                shutil.rmtree(cdir, ignore_errors=True)


def run_distributed_experiment(
    cfg: ExperimentConfig,
    iface: str | None = None,
    base_port: int = 29600,
) -> dict[str, object] | None:
    """Entry point for srun or torchrun distributed DFL execution.

    Args:
        cfg: Base experiment configuration.
        iface: Optional Linux network interface name for TCP transport.
        base_port: Base TCP port for peer listeners.

    Returns:
        Dictionary with 'summary' and 'history' on rank 0, or None on other ranks.
    """
    rank, world_size, local_rank = _resolve_distributed_rank()
    return run_distributed_peer(
        cfg=cfg,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        iface=iface,
        base_port=base_port,
    )
