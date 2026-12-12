from __future__ import annotations

from pathlib import Path
import queue
import socket
import struct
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
    _, stats_both = tr.exchange(peer_id=0, neighbors=[1], payload=p0, send_both_vectors=True)
    assert stats_both.bytes_sent == 80
    assert stats_both.bytes_recv == 80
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

    # Reject non-4-byte-aligned wire frames and oversized or mismatched frame headers before allocating.
    s_bad_a, s_bad_b = socket.socketpair()
    try:
        s_bad_a.sendall(struct.pack("!Q", 6) + b"\x00" * 6)
        with pytest.raises(ValueError, match="4-byte aligned"):
            recv_tensor_frame(s_bad_b)
    finally:
        s_bad_a.close()
        s_bad_b.close()

    s_cap_a, s_cap_b = socket.socketpair()
    try:
        s_cap_a.sendall(struct.pack("!Q", 64))
        with pytest.raises(ValueError, match="exceeds maximum"):
            recv_json_frame(s_cap_b, max_bytes=16)
        s_cap_a.sendall(struct.pack("!Q", 12))
        with pytest.raises(ValueError, match="Expected tensor frame of 16 bytes"):
            recv_tensor_frame(s_cap_b, expected_bytes=16)
    finally:
        s_cap_a.close()
        s_cap_b.close()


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
            send_t, recv_s, net_ctrl, refused = tr.negotiate_pull(
                tr.neighbors, requests[r], serve_map=serve_maps[r]
            )
            comp_send = {j: wires[r] for j in send_t}
            res_scr[r] = tr.exchange_compressed(
                send_t,
                recv_s,
                comp_send,
                sketch_d2h_sec=d2h,
                sketch_net_sec=net + net_ctrl,
                sketch_h2d_sec=h2d,
                sketch_bytes_per_nbr=sketch_bytes,
                peer_refused_ids=refused,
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
    assert st0.peer_refused_ids == frozenset()
    assert st2.peer_refused_ids == frozenset({0, 1})
    assert st0.payload_bytes_sent == q_vec_bytes and st0.payload_bytes_recv == q_vec_bytes
    assert st1.sketch_bytes_recv == 2 * (sketch_bytes + 1)

    for r in range(3):
        rf, sf = res_full[r]  # type: ignore[misc]
        assert set(rf.keys()) == set(transports[r].neighbors)
        for j in transports[r].neighbors:
            assert torch.equal(rf[j], wires[j])
        assert sf.sketch_bytes_recv == 0
        assert sf.payload_bytes_recv == 2 * q_vec_bytes


def test_tcp_peer_transport_connect_tcp_and_failure_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    import _socket

    real_socket = socket.socket

    def _real_pair() -> tuple[socket.socket, socket.socket]:
        s1, s2 = _socket.socketpair()
        return (
            real_socket(s1.family, s1.type, s1.proto, fileno=s1.detach()),
            real_socket(s2.family, s2.type, s2.proto, fileno=s2.detach()),
        )

    lock = threading.Lock()
    listeners: dict[tuple[str, int], queue.Queue[object]] = {}
    created_listeners: list[object] = []

    class _FakeTcpSocket:
        def __init__(self, wrapped: socket.socket | None = None) -> None:
            self._sock = wrapped
            self._q: queue.Queue[object] | None = None
            self._addr: tuple[str, int] | None = None
            self._timeout: float | None = None
            self.closed = False

        def setsockopt(self, level: int, optname: int, value: int) -> None:
            return None

        def settimeout(self, timeout: float | None) -> None:
            self._timeout = timeout
            if self._sock is not None:
                self._sock.settimeout(timeout)

        def bind(self, addr: tuple[str, int]) -> None:
            self._addr = addr

        def listen(self, backlog: int) -> None:
            assert self._addr is not None
            q: queue.Queue[object] = queue.Queue()
            with lock:
                listeners[self._addr] = q
            self._q = q
            created_listeners.append(self)

        def accept(self) -> tuple[object, tuple[str, int]]:
            assert self._q is not None
            try:
                conn = self._q.get(timeout=self._timeout)
            except queue.Empty as exc:
                raise TimeoutError("accept timeout") from exc
            if conn is None or self.closed:
                raise OSError("listener closed")
            return conn, ("127.0.0.1", 0)

        def connect(self, addr: tuple[str, int]) -> None:
            with lock:
                q = listeners.get(addr)
            if q is None:
                raise ConnectionRefusedError(f"No listener on {addr}")
            a, b = _real_pair()
            self._sock = a
            if self._timeout is not None:
                a.settimeout(self._timeout)
            q.put(_FakeTcpSocket(b))

        def sendall(self, data: bytes | memoryview) -> None:
            assert self._sock is not None
            self._sock.sendall(data)

        def recv_into(self, buf: memoryview) -> int:
            assert self._sock is not None
            return self._sock.recv_into(buf)

        def close(self) -> None:
            self.closed = True
            if self._addr is not None:
                with lock:
                    listeners.pop(self._addr, None)
            if self._q is not None:
                self._q.put(None)
            if self._sock is not None:
                self._sock.close()

    monkeypatch.setattr("src.transport.socket.socket", lambda *args, **kwargs: _FakeTcpSocket())

    peers = [{"ip": "127.0.0.1", "port": 29700}, {"ip": "127.0.0.1", "port": 29701}]
    transports: list[TcpPeerTransport | None] = [None, None]
    errors: list[BaseException] = []

    def _connect(r: int) -> None:
        try:
            transports[r] = TcpPeerTransport.connect_tcp(
                rank=r,
                world_size=2,
                neighbors=[1 - r],
                param_count=4,
                device=torch.device("cpu"),
                peers=peers,
                send_both_vectors=False,
                timeout_sec=2.0,
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_connect, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert not errors
    tr0, tr1 = transports[0], transports[1]
    assert tr0 is not None and tr1 is not None

    out_rx: list[dict[int, PeerPayload] | None] = [None, None]

    def _ex(r: int, tr: TcpPeerTransport) -> None:
        p = PeerPayload(r, torch.full((4,), float(r + 1)), torch.ones(4))
        out_rx[r], _ = tr.exchange(r, [1 - r], p)
        tr.barrier()

    ex_threads = [threading.Thread(target=_ex, args=(r, transports[r])) for r in (0, 1)]
    for t in ex_threads:
        t.start()
    for t in ex_threads:
        t.join(timeout=5.0)
    tr0.close()
    tr1.close()
    assert out_rx[0] is not None and torch.equal(out_rx[0][1].post_model, torch.full((4,), 2.0))
    assert out_rx[1] is not None and torch.equal(out_rx[1][0].post_model, torch.ones(4))

    # Stray connection with an unexpected rank is rejected without breaking the real 2-peer mesh.
    peers_stray = [{"ip": "127.0.0.1", "port": 29710}, {"ip": "127.0.0.1", "port": 29711}]
    stray_transports: list[TcpPeerTransport | None] = [None, None]
    stray_errors: list[BaseException] = []

    def _connect_stray(r: int) -> None:
        try:
            stray_transports[r] = TcpPeerTransport.connect_tcp(
                rank=r,
                world_size=2,
                neighbors=[1 - r],
                param_count=4,
                device=torch.device("cpu"),
                peers=peers_stray,
                send_both_vectors=False,
                timeout_sec=2.0,
            )
        except BaseException as exc:
            stray_errors.append(exc)

    def _send_stray() -> None:
        for _ in range(40):
            s = _FakeTcpSocket()
            try:
                s.connect(("127.0.0.1", 29710))
                s.sendall(struct.pack("!BI", 0, 99))
                s.close()
                return
            except OSError:
                continue

    t_s0 = threading.Thread(target=_connect_stray, args=(0,))
    t_stray = threading.Thread(target=_send_stray)
    t_s1 = threading.Thread(target=_connect_stray, args=(1,))
    t_s0.start()
    t_stray.start()
    t_s1.start()
    for t in (t_s0, t_stray, t_s1):
        t.join(timeout=5.0)
    assert not stray_errors
    assert stray_transports[0] is not None and stray_transports[1] is not None
    stray_transports[0].close()
    stray_transports[1].close()

    # Failure during dial closes the listening socket cleanly and leaves no listener active.
    before_count = len(created_listeners)
    with pytest.raises(OSError):
        TcpPeerTransport.connect_tcp(
            rank=0,
            world_size=2,
            neighbors=[1],
            param_count=4,
            device=torch.device("cpu"),
            peers=[{"ip": "127.0.0.1", "port": 29702}, {"ip": "127.0.0.1", "port": 29799}],
            timeout_sec=0.3,
        )
    assert len(created_listeners) == before_count + 1
    assert created_listeners[-1].closed is True
    assert ("127.0.0.1", 29702) not in listeners
