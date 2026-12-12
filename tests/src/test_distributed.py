from __future__ import annotations

from pathlib import Path
import threading

import pytest
import torch

from src.distributed import (
    _register_and_discover_peers,
    _resolve_distributed_rank,
    _serialized_download_lock,
    run_distributed_peer,
)
from src.models import build_model, model_to_vector
from src.quant import build_param_layout
from src.simulator import ExperimentConfig, prepare_dataset, seed_everything
from src.topology import build_topology, select_byzantine_nodes
from src.transport import TcpPeerTransport


def test_resolve_distributed_rank_torchrun_and_slurm(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("SLURM_PROCID", "3")
    monkeypatch.setenv("SLURM_NTASKS", "4")
    monkeypatch.setenv("SLURM_LOCALID", "1")
    assert _resolve_distributed_rank() == (3, 4, 1)

    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert _resolve_distributed_rank() == (2, 8, 0)


def test_distributed_peers_end_to_end_socketpair(tmp_path: Path) -> None:
    world_size = 4
    cfg = ExperimentConfig(
        dataset="synthetic",
        n_nodes=world_size,
        samples_per_node=200,
        alpha_dir=5.0,
        val_split="iid",
        rounds=4,
        model_name="cnn2x2",
        topology="ring",
        byzantine_frac=0.25,
        attack="model_poison",
        aggregator="trustgraph",
        val_grad_sign="descent",
        trustgraph_clip_norm=True,
        device="cpu",
        eval_every=4,
        seed=11,
        output_dir=str(tmp_path / "dist_run"),
        verbose=False,
    )
    seed_everything(cfg.seed)
    preloaded = prepare_dataset(cfg)
    shared_init = model_to_vector(build_model(cfg.model_name))
    graph = build_topology("ring", n_nodes=world_size, seed=cfg.seed)
    param_count = int(shared_init.numel())
    transports = TcpPeerTransport.build_socketpair_group(
        graph_neighbors={r: list(graph.neighbors(r)) for r in range(world_size)},
        param_count=param_count,
        device=torch.device("cpu"),
        send_both_vectors=True,
    )
    barrier_counts = [0] * world_size
    for idx, tr in enumerate(transports):
        orig_barrier = tr.barrier

        def _counting_barrier(orig=orig_barrier, i=idx) -> None:
            barrier_counts[i] += 1
            orig()

        tr.barrier = _counting_barrier  # type: ignore[method-assign]

    results: list[dict[str, object] | None] = [None] * world_size
    errors: list[BaseException] = []

    def _peer_worker(r: int) -> None:
        try:
            results[r] = run_distributed_peer(
                cfg=cfg,
                rank=r,
                world_size=world_size,
                local_rank=0,
                transport=transports[r],
                preloaded_data=preloaded,
                init_vec=shared_init,
            )
        except BaseException as exc:
            errors.append(exc)

    try:
        threads = [threading.Thread(target=_peer_worker, args=(r,)) for r in range(world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60.0)
    finally:
        for tr in transports:
            tr.close()

    assert not errors, f"Distributed peer errors: {errors}"
    assert barrier_counts == [1 + 2 * cfg.rounds] * world_size
    assert results[0] is not None
    assert all(results[r] is None for r in range(1, world_size))
    summary = results[0]["summary"]
    assert summary["execution_mode"] == "distributed"
    assert summary["world_size"] == world_size
    assert summary["had_nan"] is False
    assert (tmp_path / "dist_run" / "summary.json").exists()
    assert (tmp_path / "dist_run" / "history.jsonl").exists()
    sm = summary["system_metrics"]
    assert "measured_transport_sec" in sm
    assert sm["measured_transport_sec"]["net_sec_per_peer"]["repeats"] == 4
    assert sm["measured_transport_sec"]["wire_mb_per_peer_round"] > 0.0
    assert summary["send_both_vectors"] is True
    assert summary["wire_bytes_per_neighbor"] == param_count * 8
    assert float(summary["mean_benign_score"]) > 0.0
    assert float(summary["mean_byz_score"]) < 0.0
    assert float(summary["byz_accept_cumulative"]) == 0.0


def test_distributed_rxdelta_wire_bytes_and_adjacent_byzantine_stability(tmp_path: Path) -> None:
    """Check that receiver-anchored mode sends one vector and adjacent attackers stay finite when rank 0 is Byzantine."""
    world_size = 4
    chosen_seed = next(
        s for s in range(1, 200) if 0 in select_byzantine_nodes(world_size, 0.5, seed=s + 1000)
    )
    cfg = ExperimentConfig(
        dataset="synthetic",
        n_nodes=world_size,
        samples_per_node=80,
        alpha_dir=5.0,
        val_split="iid",
        rounds=4,
        model_name="cnn2x2",
        topology="ring",
        byzantine_frac=0.5,
        attack="model_poison",
        aggregator="trustgraph",
        val_grad_sign="descent",
        trustgraph_clip_norm=True,
        trustgraph_clip_mode="model",
        trustgraph_delta_mode="receiver",
        device="cpu",
        eval_every=4,
        seed=chosen_seed,
        output_dir=str(tmp_path / "dist_rxdelta"),
        verbose=False,
    )
    seed_everything(cfg.seed)
    preloaded = prepare_dataset(cfg)
    shared_init = model_to_vector(build_model(cfg.model_name))
    graph = build_topology("ring", n_nodes=world_size, seed=cfg.seed)
    param_count = int(shared_init.numel())
    transports = TcpPeerTransport.build_socketpair_group(
        graph_neighbors={r: list(graph.neighbors(r)) for r in range(world_size)},
        param_count=param_count,
        device=torch.device("cpu"),
        send_both_vectors=False,
    )

    results: list[dict[str, object] | None] = [None] * world_size
    errors: list[BaseException] = []

    def _peer_worker(r: int) -> None:
        try:
            results[r] = run_distributed_peer(
                cfg=cfg,
                rank=r,
                world_size=world_size,
                local_rank=0,
                transport=transports[r],
                preloaded_data=preloaded,
                init_vec=shared_init,
            )
        except BaseException as exc:
            errors.append(exc)

    try:
        threads = [threading.Thread(target=_peer_worker, args=(r,)) for r in range(world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60.0)
    finally:
        for tr in transports:
            tr.close()

    assert not errors, f"Distributed peer errors: {errors}"
    assert results[0] is not None
    summary = results[0]["summary"]
    assert 0 in summary["topology"]["byzantine_ids"]
    assert summary["had_nan"] is False
    assert summary["send_both_vectors"] is False
    assert summary["wire_bytes_per_neighbor"] == param_count * 4
    expected_wire_mb = round((2 * param_count * 4) / 1e6, 2)
    assert summary["system_metrics"]["measured_transport_sec"]["wire_mb_per_peer_round"] == expected_wire_mb


def _run_socketpair_distributed_case(cfg: ExperimentConfig) -> dict[str, object]:
    """Run an in-memory multi-thread TcpPeerTransport experiment using Unix socketpairs."""
    seed_everything(cfg.seed)
    preloaded = prepare_dataset(cfg)
    model = build_model(cfg.model_name)
    shared_init = model_to_vector(model)
    layout = build_param_layout(model)
    graph = build_topology(cfg.topology, n_nodes=cfg.n_nodes, er_p=cfg.er_p, seed=cfg.seed)
    param_count = int(shared_init.numel())
    sketch_cfg = cfg.sketch_config()
    quant_cfg = cfg.quant_config()
    send_both = cfg.trustgraph_delta_mode != "receiver"
    transports = TcpPeerTransport.build_socketpair_group(
        graph_neighbors={r: list(graph.neighbors(r)) for r in range(cfg.n_nodes)},
        param_count=param_count,
        device=torch.device("cpu"),
        send_both_vectors=send_both,
        sketch_elems=(sketch_cfg.sketch_elems if sketch_cfg.enabled else 0),
        quant_wire_bytes_per_vec=(quant_cfg.wire_bytes(param_count, layout=layout) if quant_cfg.enabled else 0),
    )

    results: list[dict[str, object] | None] = [None] * cfg.n_nodes
    errors: list[BaseException] = []

    def _peer_worker(r: int) -> None:
        try:
            results[r] = run_distributed_peer(
                cfg=cfg,
                rank=r,
                world_size=cfg.n_nodes,
                local_rank=0,
                transport=transports[r],
                preloaded_data=preloaded,
                init_vec=shared_init,
            )
        except BaseException as exc:
            errors.append(exc)

    try:
        threads = [threading.Thread(target=_peer_worker, args=(r,)) for r in range(cfg.n_nodes)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60.0)
    finally:
        for tr in transports:
            tr.close()

    assert not errors, f"Distributed peer errors: {errors}"
    assert results[0] is not None
    assert all(results[r] is None for r in range(1, cfg.n_nodes))
    return results[0]["summary"]


def test_distributed_sketch_screening_and_spoof_verification(tmp_path: Path) -> None:
    """Verify two-stage CountSketch screening and spoof rejection over TcpPeerTransport."""
    for delta_mode in ("receiver", "sender"):
        cfg_mp = ExperimentConfig(
            dataset="synthetic",
            n_nodes=4,
            samples_per_node=200,
            alpha_dir=5.0,
            val_split="iid",
            rounds=4,
            model_name="cnn2x2",
            topology="random",
            er_p=1.0,
            byzantine_frac=0.25,
            attack="model_poison",
            aggregator="trustgraph",
            val_grad_sign="descent",
            trustgraph_clip_norm=True,
            trustgraph_clip_mode="model",
            trustgraph_delta_mode=delta_mode,
            trustgraph_score_threshold=0.003,
            sketch_enabled=True,
            sketch_rows=5,
            sketch_width=4096,
            sketch_margin=0.01,
            sketch_verify=True,
            sketch_verify_tol=0.05,
            device="cpu",
            eval_every=4,
            seed=11,
            output_dir=str(tmp_path / f"dist_mp_{delta_mode}"),
            verbose=False,
        )
        summary = _run_socketpair_distributed_case(cfg_mp)
        assert summary["had_nan"] is False
        assert float(summary["byz_accept_cumulative"]) == 0.0
        sm = summary["system_metrics"]
        scr = sm["screening_metrics"]
        assert scr["wire_mb_per_peer_round_screened"] < scr["wire_mb_per_peer_round_unscreened"]
        assert float(scr["byz_screened_out_pct"]) > 50.0
        assert "net_sketch_sec_per_peer" in sm["measured_transport_sec"]
        assert "net_payload_sec_per_peer" in sm["measured_transport_sec"]

    cfg_spoof = ExperimentConfig(
        dataset="synthetic",
        n_nodes=4,
        samples_per_node=200,
        alpha_dir=5.0,
        val_split="iid",
        rounds=4,
        model_name="cnn2x2",
        topology="random",
        er_p=1.0,
        byzantine_frac=0.25,
        attack="sketch_spoof",
        aggregator="trustgraph",
        val_grad_sign="descent",
        trustgraph_clip_norm=True,
        trustgraph_clip_mode="model",
        trustgraph_delta_mode="receiver",
        trustgraph_score_threshold=0.003,
        sketch_enabled=True,
        sketch_rows=5,
        sketch_width=4096,
        sketch_margin=0.0,
        sketch_verify=True,
        sketch_verify_tol=0.05,
        sketch_reciprocal=True,
        sketch_quarantine_rounds=2,
        device="cpu",
        eval_every=4,
        seed=11,
        output_dir=str(tmp_path / "dist_spoof"),
        verbose=False,
    )
    summary_spoof = _run_socketpair_distributed_case(cfg_spoof)
    assert summary_spoof["had_nan"] is False
    assert float(summary_spoof["byz_accept_cumulative"]) == 0.0
    scr_spoof = summary_spoof["system_metrics"]["screening_metrics"]
    assert int(scr_spoof["verify_rejected_edges"]) > 0
    assert int(scr_spoof["quarantined_edges"]) > 0
    assert float(scr_spoof["byz_screened_out_pct"]) > 30.0
    assert float(scr_spoof["bandwidth_saved_pct"]) > 10.0


def test_distributed_quant_and_combined_sketch_compression_socketpair(tmp_path: Path) -> None:
    """Verify standalone 4-bit compression and combined screening+4-bit over TcpPeerTransport."""
    common = dict(
        dataset="synthetic",
        n_nodes=4,
        samples_per_node=200,
        alpha_dir=5.0,
        val_split="iid",
        rounds=4,
        model_name="cnn2x2",
        topology="random",
        er_p=1.0,
        byzantine_frac=0.25,
        aggregator="trustgraph",
        val_grad_sign="descent",
        trustgraph_clip_norm=True,
        trustgraph_clip_mode="model",
        trustgraph_score_threshold=0.003,
        quant_enabled=True,
        quant_block_size=64,
        quant_error_feedback=True,
        quant_verify_tol_floor=0.25,
        device="cpu",
        eval_every=4,
        seed=11,
        verbose=False,
    )

    # 1. Standalone 4-bit compression (no screening).
    sum_q = _run_socketpair_distributed_case(
        ExperimentConfig(
            attack="model_poison",
            trustgraph_delta_mode="receiver",
            sketch_enabled=False,
            output_dir=str(tmp_path / "dist_q_only"),
            **common,
        )
    )
    assert sum_q["had_nan"] is False
    assert float(sum_q["byz_accept_cumulative"]) == 0.0
    cm_q = sum_q["system_metrics"]["compression_metrics"]
    assert float(cm_q["total_bandwidth_saved_pct"]) > 80.0
    assert "screening_metrics" not in sum_q["system_metrics"]

    # 2. Combined screening + 4-bit compression across receiver and sender modes.
    for delta_mode in ("receiver", "sender"):
        sum_both = _run_socketpair_distributed_case(
            ExperimentConfig(
                attack="model_poison",
                trustgraph_delta_mode=delta_mode,
                sketch_enabled=True,
                sketch_rows=5,
                sketch_width=4096,
                sketch_margin=0.0,
                sketch_verify=True,
                sketch_verify_tol=0.05,
                output_dir=str(tmp_path / f"dist_sq_{delta_mode}"),
                **common,
            )
        )
        assert sum_both["had_nan"] is False
        assert float(sum_both["byz_accept_cumulative"]) == 0.0
        sm_b = sum_both["system_metrics"]
        assert int(sm_b["screening_metrics"]["verify_rejected_edges"]) == 0
        assert float(sm_b["compression_metrics"]["total_bandwidth_saved_pct"]) > 75.0

    # 3. Combined screening + 4-bit compression defeats sketch_spoof.
    sum_sp = _run_socketpair_distributed_case(
        ExperimentConfig(
            attack="sketch_spoof",
            trustgraph_delta_mode="receiver",
            sketch_enabled=True,
            sketch_rows=5,
            sketch_width=4096,
            sketch_margin=0.0,
            sketch_verify=True,
            sketch_verify_tol=0.05,
            sketch_quarantine_rounds=2,
            output_dir=str(tmp_path / "dist_sq_spoof"),
            **common,
        )
    )
    assert sum_sp["had_nan"] is False
    assert float(sum_sp["byz_accept_cumulative"]) == 0.0
    sm_sp = sum_sp["system_metrics"]
    assert int(sm_sp["screening_metrics"]["verify_rejected_edges"]) > 0
    assert int(sm_sp["screening_metrics"]["quarantined_edges"]) > 0
    assert float(sm_sp["compression_metrics"]["total_bandwidth_saved_pct"]) > 75.0


def test_register_and_discover_peers_coord_cleanup_and_download_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    def _locked_worker(tag: str) -> None:
        with _serialized_download_lock(tmp_path / "dl"):
            events.append(f"enter_{tag}")
            events.append(f"exit_{tag}")

    t_dl0 = threading.Thread(target=_locked_worker, args=("a",))
    t_dl1 = threading.Thread(target=_locked_worker, args=("b",))
    t_dl0.start()
    t_dl1.start()
    t_dl0.join(timeout=5.0)
    t_dl1.join(timeout=5.0)
    assert events[:2] in (["enter_a", "exit_a"], ["enter_b", "exit_b"])
    assert (tmp_path / "dl" / ".download.lock").exists()

    coord = tmp_path / "coord"
    disc: list[list[dict[str, object]] | None] = [None, None]
    threads = [
        threading.Thread(
            target=lambda r=r: disc.__setitem__(
                r, _register_and_discover_peers(r, 2, coord, None, 29800, torch.device("cpu"), timeout_sec=2.0)
            )
        )
        for r in (0, 1)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert disc[0] is not None and disc[1] is not None
    assert [ep["port"] for ep in disc[0]] == [29800, 29801]

    with pytest.raises(RuntimeError, match="timed out"):
        _register_and_discover_peers(0, 2, tmp_path / "coord_timeout", None, 29800, torch.device("cpu"), timeout_sec=0.1)

    # Owned coord_<nonce> directory is cleaned up after connect_tcp and on connect_tcp failure.
    cfg = ExperimentConfig(
        dataset="synthetic",
        n_nodes=2,
        samples_per_node=40,
        rounds=1,
        model_name="cnn2x2",
        topology="ring",
        byzantine_frac=0.0,
        attack="none",
        val_split="iid",
        device="cpu",
        eval_every=1,
        seed=5,
        output_dir=str(tmp_path / "owned_ok"),
        verbose=False,
    )
    seed_everything(cfg.seed)
    shared_init = model_to_vector(build_model(cfg.model_name))
    group = TcpPeerTransport.build_socketpair_group(
        graph_neighbors={0: [1], 1: [0]},
        param_count=int(shared_init.numel()),
        device=torch.device("cpu"),
        send_both_vectors=True,
    )
    monkeypatch.setattr(TcpPeerTransport, "connect_tcp", classmethod(lambda cls, rank, **kwargs: group[rank]))
    res_ok: list[object] = [None, None]
    t0 = threading.Thread(
        target=lambda: res_ok.__setitem__(0, run_distributed_peer(cfg, 0, 2, 0, init_vec=shared_init, base_port=29810))
    )
    t1 = threading.Thread(
        target=lambda: res_ok.__setitem__(1, run_distributed_peer(cfg, 1, 2, 0, init_vec=shared_init, base_port=29810))
    )
    t0.start()
    t1.start()
    t0.join(timeout=30.0)
    t1.join(timeout=30.0)
    assert res_ok[0] is not None
    assert not list((tmp_path / "owned_ok").glob("coord_*"))

    monkeypatch.setattr(
        TcpPeerTransport, "connect_tcp", classmethod(lambda cls, rank, **kwargs: (_ for _ in ()).throw(OSError("dial fail")))
    )
    cfg_fail = ExperimentConfig(**{**cfg.__dict__, "output_dir": str(tmp_path / "owned_fail")})
    with pytest.raises(OSError, match="dial fail"):
        run_distributed_peer(cfg_fail, 0, 1, 0, init_vec=shared_init, base_port=29820)
    assert not list((tmp_path / "owned_fail").glob("coord_*"))


def test_distributed_rejects_zero_benign_peers(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        dataset="synthetic",
        n_nodes=2,
        samples_per_node=20,
        rounds=1,
        model_name="cnn2x2",
        attack="model_poison",
        byzantine_frac=1.0,
        device="cpu",
        output_dir=str(tmp_path / "zero_benign"),
        verbose=False,
    )
    with pytest.raises(ValueError, match="at least 1 benign peer"):
        run_distributed_peer(cfg, rank=0, world_size=2, local_rank=0)


def test_distributed_combined_sketch_quant_peer_refused_socketpair(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        dataset="synthetic",
        n_nodes=4,
        samples_per_node=80,
        alpha_dir=0.05,
        val_split="local",
        rounds=5,
        model_name="cnn2x2",
        topology="random",
        er_p=1.0,
        byzantine_frac=0.0,
        attack="none",
        aggregator="trustgraph",
        val_grad_sign="descent",
        trustgraph_clip_norm=True,
        trustgraph_clip_mode="model",
        trustgraph_delta_mode="receiver",
        trustgraph_score_threshold=-0.05,
        sketch_enabled=True,
        sketch_rows=5,
        sketch_width=4096,
        sketch_margin=0.0,
        sketch_verify=True,
        sketch_quarantine_rounds=4,
        sketch_quarantine_streak=1,
        sketch_reciprocal=True,
        quant_enabled=True,
        quant_block_size=64,
        quant_error_feedback=True,
        quant_verify_tol_floor=0.25,
        device="cpu",
        eval_every=5,
        seed=7,
        output_dir=str(tmp_path / "dist_sq_peer_refused"),
        verbose=False,
    )
    summary = _run_socketpair_distributed_case(cfg)
    assert summary["had_nan"] is False
    sm = summary["system_metrics"]
    scr = sm["screening_metrics"]
    cm = sm["compression_metrics"]
    assert int(scr["peer_refused_edges"]) > 0
    assert int(scr["verify_rejected_edges"]) == 0
    assert float(cm["total_bandwidth_saved_pct"]) > 75.0


def test_distributed_v2_commit_reveal_stops_adaptive_spoof_and_skips_quarantined_sketches(tmp_path: Path) -> None:
    base = ExperimentConfig(
        dataset="synthetic",
        n_nodes=4,
        samples_per_node=80,
        alpha_dir=5.0,
        val_split="iid",
        rounds=4,
        model_name="cnn2x2",
        topology="random",
        er_p=1.0,
        byzantine_frac=0.25,
        attack="adaptive_sketch_spoof",
        aggregator="trustgraph",
        val_grad_sign="descent",
        trustgraph_clip_norm=True,
        trustgraph_clip_mode="model",
        trustgraph_delta_mode="receiver",
        trustgraph_score_threshold=0.0,
        sketch_enabled=True,
        sketch_rows=5,
        sketch_width=1024,
        sketch_margin=0.0,
        sketch_verify=True,
        sketch_verify_tol=1e-3,
        sketch_quarantine_rounds=5,
        sketch_quarantine_streak=4,
        sketch_reciprocal=True,
        device="cpu",
        eval_every=4,
        seed=19,
        verbose=False,
    )

    # Without commit-reveal (v1 deterministic seeds), adaptive_sketch_spoof bypasses verification (0 verify rejections).
    s_det = _run_socketpair_distributed_case(
        ExperimentConfig(**{**base.__dict__, "sketch_commit_reveal": False, "output_dir": str(tmp_path / "det")})
    )
    assert s_det["had_nan"] is False
    assert int(s_det["system_metrics"]["screening_metrics"]["verify_rejected_edges"]) == 0

    # With PeerSieve v2 (commit-reveal + skip_quarantined + 4-bit per-layer + analytical bound),
    # adaptive_sketch_spoof is caught on round 0 and quarantined across rounds 1..3 with reduced sketch bytes.
    s_v2 = _run_socketpair_distributed_case(
        ExperimentConfig(
            **{
                **base.__dict__,
                "sketch_commit_reveal": True,
                "sketch_adaptive_margin_z": 1.0,
                "sketch_skip_quarantined": True,
                "sketch_escalate_cosine_quarantine": True,
                "sketch_shadow_probation_check": True,
                "quant_enabled": True,
                "quant_mode": "block_q4",
                "quant_bits": 4,
                "quant_error_feedback": True,
                "quant_preserve_small_tensors": True,
                "quant_analytical_verify_bound": True,
                "output_dir": str(tmp_path / "v2_cr"),
            }
        )
    )
    assert s_v2["had_nan"] is False
    scr_v2 = s_v2["system_metrics"]["screening_metrics"]
    cm_v2 = s_v2["system_metrics"]["compression_metrics"]
    assert int(scr_v2["verify_rejected_edges"]) == 3
    assert int(scr_v2["quarantined_edges"]) == 9
    assert float(s_v2["byz_accept_cumulative"]) == 0.0
    # Skipping quarantined sketches lowers sketch_mb_per_peer_round below the all-edges baseline (3 * 20.48 KB).
    assert float(scr_v2["sketch_mb_per_peer_round"]) < 0.055
    assert float(cm_v2["total_bandwidth_saved_pct"]) > 80.0
