from __future__ import annotations

from pathlib import Path
import socket
import threading

import pytest
import torch

from src.peer import PeerPayload
from src.quant import QuantConfig, quantize_pack_4bit
from src.transport import (
    LocalTransport,
    TcpPeerTransport,
    probe_interface_info,
    recv_exact,
    recv_json_frame,
    recv_tensor_frame,
    run_transfer_benchmark,
    send_json_frame,
    send_tensor_frame,
)


def test_local_transport_exchange_and_byte_accounting() -> None:
    tr = LocalTransport()
    p0 = PeerPayload(sender_id=0, post_model=torch.ones(10), update=torch.zeros(10))
    p1 = PeerPayload(sender_id=1, post_model=torch.full((10,), 2.0), update=torch.ones(10))
    tr.stage_round({0: p0, 1: p1})

    recv, stats = tr.exchange(peer_id=0, neighbors=[1], payload=p0)
    assert list(recv.keys()) == [1]
    assert torch.equal(recv[1].post_model, p1.post_model)
    assert stats.bytes_sent == 40
    assert stats.bytes_recv == 40
    assert probe_interface_info(None)["ip"] == "127.0.0.1"


def test_socket_framing_json_tensor_and_eof() -> None:
    s_a, s_b = socket.socketpair()
    try:
        send_json_frame(s_a, {"rank": 1, "ok": True})
        assert recv_json_frame(s_b) == {"rank": 1, "ok": True}

        t_out = torch.tensor([1.5, -2.25, 3.0], dtype=torch.float32)
        send_tensor_frame(s_a, t_out)
        t_in = recv_tensor_frame(s_b)
        assert torch.equal(t_in, t_out)

        s_a.close()
        with pytest.raises(ConnectionError, match="Socket closed"):
            recv_exact(s_b, memoryview(bytearray(4)))
    finally:
        s_a.close()
        s_b.close()


def test_tcp_peer_transport_primitives_over_socketpair() -> None:
    for send_both in (True, False):
        param_count = 8
        transports = TcpPeerTransport.build_socketpair_group(
            graph_neighbors={0: [1], 1: [0]},
            param_count=param_count,
            device=torch.device("cpu"),
            send_both_vectors=send_both,
        )
        expected_wire = param_count * (8 if send_both else 4)
        assert transports[0].wire_bytes_per_neighbor == expected_wire

        p0 = PeerPayload(sender_id=0, post_model=torch.arange(param_count, dtype=torch.float32), update=torch.ones(param_count))
        p1 = PeerPayload(sender_id=1, post_model=torch.full((param_count,), 5.0), update=torch.full((param_count,), -1.0))
        out_rx: list[dict[int, PeerPayload] | None] = [None, None]
        gathered_json: list[object] = [None, None]
        gathered_tensors: list[object] = [None, None]

        def _worker(rank: int, payload: PeerPayload) -> None:
            tr = transports[rank]
            rx, stats = tr.exchange(rank, tr.neighbors, payload)
            assert stats.bytes_sent == expected_wire and stats.bytes_recv == expected_wire
            out_rx[rank] = rx
            gathered_json[rank] = tr.gather_json({"rank": rank})
            gathered_tensors[rank] = tr.gather_tensors(payload.post_model)

        try:
            t0 = threading.Thread(target=_worker, args=(0, p0))
            t1 = threading.Thread(target=_worker, args=(1, p1))
            t0.start()
            t1.start()
            t0.join(timeout=10.0)
            t1.join(timeout=10.0)
        finally:
            for tr in transports:
                tr.close()

        assert out_rx[0] is not None and out_rx[1] is not None
        assert torch.equal(out_rx[0][1].post_model, p1.post_model)
        assert torch.equal(out_rx[1][0].post_model, p0.post_model)
        if send_both:
            assert torch.equal(out_rx[0][1].update, p1.update)
        else:
            assert torch.equal(out_rx[0][1].update, p1.post_model)
        assert gathered_json[0] == [{"rank": 0}, {"rank": 1}]
        assert gathered_json[1] is None
        assert gathered_tensors[0] is not None and len(gathered_tensors[0]) == 2
        assert gathered_tensors[1] is None


def test_transfer_benchmark_socketpair(tmp_path: Path) -> None:
    srv_sock, cli_sock = socket.socketpair()
    try:
        server_thread = threading.Thread(
            target=run_transfer_benchmark,
            kwargs={
                "role": "server",
                "host": "127.0.0.1",
                "port": 0,
                "payload_bytes": 4096,
                "single_repeats": 3,
                "burst_repeats": 2,
                "warmups": 1,
                "useful_bytes": 2048,
                "wasted_bytes": 3072,
                "connected_sock": srv_sock,
            },
            daemon=True,
        )
        server_thread.start()
        out_file = tmp_path / "transfer.json"
        result = run_transfer_benchmark(
            role="client",
            host="127.0.0.1",
            port=0,
            payload_bytes=4096,
            single_repeats=3,
            burst_repeats=2,
            warmups=1,
            useful_bytes=2048,
            wasted_bytes=3072,
            out_path=out_file,
            connected_sock=cli_sock,
        )
        server_thread.join(timeout=5.0)
    finally:
        srv_sock.close()
        cli_sock.close()
    assert result is not None and out_file.exists()
    w = result["workloads"]
    assert set(w.keys()) == {"single_update", "round_6_neighbors", "model_poison_useful", "model_poison_wasted"}
    assert w["single_update"]["repeats"] == 3 and w["single_update"]["median_sec"] > 0.0
    assert w["round_6_neighbors"]["bytes"] == 4096 * 6 and w["round_6_neighbors"]["goodput_mbps"] > 0.0


def test_local_transport_two_stage_sketch_screening() -> None:
    tr = LocalTransport()
    p0 = PeerPayload(sender_id=0, post_model=torch.ones(10), update=torch.ones(10))
    p1 = PeerPayload(sender_id=1, post_model=torch.full((10,), 2.0), update=torch.ones(10))
    p2 = PeerPayload(sender_id=2, post_model=torch.full((10,), -5.0), update=-torch.ones(10))
    tr.stage_round({0: p0, 1: p1, 2: p2})
    sk0 = torch.ones((5, 16), dtype=torch.float32)
    sk1 = torch.ones((5, 16), dtype=torch.float32)
    sk2 = -torch.ones((5, 16), dtype=torch.float32)
    tr.stage_sketches({0: sk0, 1: sk1, 2: sk2})

    rx_sk, _, _, _, sk_bytes = tr.exchange_sketches(0, [1, 2], sk0)
    assert torch.equal(rx_sk[1], sk1) and torch.equal(rx_sk[2], sk2)
    assert sk_bytes == 2 * 5 * 16 * 4

    received, stats = tr.pull_payloads(
        peer_id=0,
        neighbors=[1, 2],
        payload=p0,
        request_map={1: True, 2: False},
        send_both_vectors=False,
        sketch_bytes_per_nbr=5 * 16 * 4,
    )
    assert list(received.keys()) == [1]
    assert stats.payload_bytes_recv == 40
    assert stats.sketch_bytes_recv == 2 * (5 * 16 * 4 + 1)


def test_tcp_peer_transport_asymmetric_pull_and_all_skip_socketpair() -> None:
    param_count = 16
    sketch_shape = (5, 16)
    sketch_elems = sketch_shape[0] * sketch_shape[1]
    sketch_bytes = sketch_elems * 4
    transports = TcpPeerTransport.build_socketpair_group(
        graph_neighbors={0: [1, 2], 1: [0, 2], 2: [0, 1]},
        param_count=param_count,
        device=torch.device("cpu"),
        send_both_vectors=False,
        sketch_elems=sketch_elems,
    )
    payloads = {
        r: PeerPayload(
            sender_id=r,
            post_model=torch.full((param_count,), float(r + 1)),
            update=torch.ones(param_count),
        )
        for r in range(3)
    }
    sketches = {r: torch.full(sketch_shape, float(r + 1)) for r in range(3)}

    # Case A: Asymmetric pull pattern (0 pulls 1 only, 1 pulls both, 2 skips both).
    requests_a = {
        0: {1: True, 2: False},
        1: {0: True, 2: True},
        2: {0: False, 1: False},
    }
    # Case B: All-skip (0 payload bytes sent or received by every peer).
    requests_b = {r: {j: False for j in transports[r].neighbors} for r in range(3)}

    results_a: list[tuple[dict[int, PeerPayload], object] | None] = [None] * 3
    results_b: list[tuple[dict[int, PeerPayload], object] | None] = [None] * 3
    errors: list[BaseException] = []

    def _worker(r: int) -> None:
        try:
            tr = transports[r]
            rx_sk, d2h, net, h2d, _ = tr.exchange_sketches(r, tr.neighbors, sketches[r])
            assert all(torch.equal(rx_sk[j], sketches[j]) for j in tr.neighbors)
            results_a[r] = tr.pull_payloads(
                r,
                tr.neighbors,
                payloads[r],
                requests_a[r],
                sketch_d2h_sec=d2h,
                sketch_net_sec=net,
                sketch_h2d_sec=h2d,
                sketch_bytes_per_nbr=sketch_bytes,
            )

            rx_sk_b, d2h_b, net_b, h2d_b, _ = tr.exchange_sketches(r, tr.neighbors, sketches[r])
            assert len(rx_sk_b) == 2
            results_b[r] = tr.pull_payloads(
                r,
                tr.neighbors,
                payloads[r],
                requests_b[r],
                sketch_d2h_sec=d2h_b,
                sketch_net_sec=net_b,
                sketch_h2d_sec=h2d_b,
                sketch_bytes_per_nbr=sketch_bytes,
            )
        except BaseException as exc:
            errors.append(exc)

    try:
        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
    finally:
        for tr in transports:
            tr.close()

    assert not errors, f"Socketpair screening errors: {errors}"
    rx0, st0 = results_a[0]  # type: ignore[misc]
    rx1, st1 = results_a[1]  # type: ignore[misc]
    rx2, st2 = results_a[2]  # type: ignore[misc]
    wire_one = param_count * 4
    assert list(rx0.keys()) == [1] and torch.equal(rx0[1].post_model, payloads[1].post_model)
    assert set(rx1.keys()) == {0, 2}
    assert rx2 == {}
    assert st0.payload_bytes_recv == wire_one and st0.payload_bytes_sent == wire_one
    assert st1.payload_bytes_recv == 2 * wire_one and st1.payload_bytes_sent == wire_one
    assert st2.payload_bytes_recv == 0 and st2.payload_bytes_sent == wire_one

    for r in range(3):
        rx_b, st_b = results_b[r]  # type: ignore[misc]
        assert rx_b == {}
        assert st_b.payload_bytes_sent == 0 and st_b.payload_bytes_recv == 0
        assert st_b.sketch_bytes_recv == 2 * (sketch_bytes + 1)


def test_tcp_peer_transport_reciprocal_serve_map_socketpair() -> None:
    param_count = 16
    sketch_shape = (5, 16)
    sketch_elems = sketch_shape[0] * sketch_shape[1]
    sketch_bytes = sketch_elems * 4
    transports = TcpPeerTransport.build_socketpair_group(
        graph_neighbors={0: [1, 2], 1: [0, 2], 2: [0, 1]},
        param_count=param_count,
        device=torch.device("cpu"),
        send_both_vectors=False,
        sketch_elems=sketch_elems,
    )
    payloads = {
        r: PeerPayload(
            sender_id=r,
            post_model=torch.full((param_count,), float(r + 1)),
            update=torch.ones(param_count),
        )
        for r in range(3)
    }
    sketches = {r: torch.full(sketch_shape, float(r + 1)) for r in range(3)}
    # Peers 0 and 1 reject peer 2 both on pull and upload; peer 2 requests both 0 and 1.
    requests = {
        0: {1: True, 2: False},
        1: {0: True, 2: False},
        2: {0: True, 1: True},
    }
    serve_maps: dict[int, dict[int, bool] | None] = {
        0: {1: True, 2: False},
        1: {0: True, 2: False},
        2: None,
    }
    results: list[tuple[dict[int, PeerPayload], object] | None] = [None] * 3
    errors: list[BaseException] = []

    def _worker(r: int) -> None:
        try:
            tr = transports[r]
            _, d2h, net, h2d, _ = tr.exchange_sketches(r, tr.neighbors, sketches[r])
            results[r] = tr.pull_payloads(
                r,
                tr.neighbors,
                payloads[r],
                requests[r],
                sketch_d2h_sec=d2h,
                sketch_net_sec=net,
                sketch_h2d_sec=h2d,
                sketch_bytes_per_nbr=sketch_bytes,
                serve_map=serve_maps[r],
            )
        except BaseException as exc:
            errors.append(exc)

    try:
        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
    finally:
        for tr in transports:
            tr.close()

    assert not errors, f"Reciprocal socketpair errors: {errors}"
    wire_one = param_count * 4
    rx0, st0 = results[0]  # type: ignore[misc]
    rx1, st1 = results[1]  # type: ignore[misc]
    rx2, st2 = results[2]  # type: ignore[misc]
    assert list(rx0.keys()) == [1] and st0.payload_bytes_sent == wire_one and st0.payload_bytes_recv == wire_one
    assert list(rx1.keys()) == [0] and st1.payload_bytes_sent == wire_one and st1.payload_bytes_recv == wire_one
    assert rx2 == {} and st2.payload_bytes_recv == 0 and st2.payload_bytes_sent == 0


def test_tcp_peer_transport_quant_exchange_and_screening_socketpair() -> None:
    param_count = 128
    q_cfg = QuantConfig(enabled=True, bits=4, block_size=64)
    q_vec_bytes = q_cfg.wire_bytes(param_count)
    sketch_shape = (5, 16)
    sketch_elems = sketch_shape[0] * sketch_shape[1]
    sketch_bytes = sketch_elems * 4

    transports = TcpPeerTransport.build_socketpair_group(
        graph_neighbors={0: [1, 2], 1: [0, 2], 2: [0, 1]},
        param_count=param_count,
        device=torch.device("cpu"),
        send_both_vectors=False,
        sketch_elems=sketch_elems,
        quant_wire_bytes_per_vec=q_vec_bytes,
    )
    assert transports[0].wire_bytes_per_neighbor == q_vec_bytes

    torch.manual_seed(7)
    wires = {
        r: quantize_pack_4bit(torch.randn(param_count) * (r + 1), q_cfg)[0]
        for r in range(3)
    }
    sketches = {r: torch.full(sketch_shape, float(r + 1)) for r in range(3)}
    requests = {0: {1: True, 2: False}, 1: {0: True, 2: False}, 2: {0: True, 1: True}}
    serve_maps: dict[int, dict[int, bool] | None] = {
        0: {1: True, 2: False},
        1: {0: True, 2: False},
        2: None,
    }
    res_scr: list[tuple[dict[int, torch.Tensor], object] | None] = [None] * 3
    res_full: list[tuple[dict[int, torch.Tensor], object] | None] = [None] * 3
    errors: list[BaseException] = []

    def _worker(r: int) -> None:
        try:
            tr = transports[r]
            _, d2h, net, h2d, _ = tr.exchange_sketches(r, tr.neighbors, sketches[r])
            send_t, recv_s, net_ctrl = tr.negotiate_pull(tr.neighbors, requests[r], serve_map=serve_maps[r])
            comp_send = {j: wires[r] for j in send_t}
            res_scr[r] = tr.exchange_compressed(
                send_t,
                recv_s,
                comp_send,
                sketch_d2h_sec=d2h,
                sketch_net_sec=net + net_ctrl,
                sketch_h2d_sec=h2d,
                sketch_bytes_per_nbr=sketch_bytes,
            )
            comp_all = {j: wires[r] for j in tr.neighbors}
            res_full[r] = tr.exchange_compressed(tr.neighbors, tr.neighbors, comp_all)
        except BaseException as exc:
            errors.append(exc)

    try:
        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
    finally:
        for tr in transports:
            tr.close()

    assert not errors, f"Quant socketpair errors: {errors}"
    rx0, st0 = res_scr[0]  # type: ignore[misc]
    rx1, st1 = res_scr[1]  # type: ignore[misc]
    rx2, st2 = res_scr[2]  # type: ignore[misc]
    assert list(rx0.keys()) == [1] and torch.equal(rx0[1], wires[1])
    assert list(rx1.keys()) == [0] and torch.equal(rx1[0], wires[0])
    assert rx2 == {} and st2.payload_bytes_recv == 0 and st2.payload_bytes_sent == 0
    assert st0.payload_bytes_sent == q_vec_bytes and st0.payload_bytes_recv == q_vec_bytes
    assert st1.sketch_bytes_recv == 2 * (sketch_bytes + 1)

    for r in range(3):
        rf, sf = res_full[r]  # type: ignore[misc]
        assert set(rf.keys()) == set(transports[r].neighbors)
        for j in transports[r].neighbors:
            assert torch.equal(rf[j], wires[j])
        assert sf.sketch_bytes_recv == 0
        assert sf.payload_bytes_recv == 2 * q_vec_bytes
