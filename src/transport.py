from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import threading
import time

import numpy as np
import torch

from src.logging_utils import get_logger
from src.peer import PeerPayload, sync_device
from src.sketch import COMMIT_BYTES, NONCE_BYTES, derive_revealed_round_seed

logger = get_logger()

MAX_JSON_FRAME_BYTES: int = 16 * 1024 * 1024
MAX_TENSOR_FRAME_BYTES: int = 1024 * 1024 * 1024


@dataclass
class TransportStats:
    """Byte counts and wall-clock transfer timings for one peer's round exchange."""

    bytes_sent: int = 0
    bytes_recv: int = 0
    d2h_sec: float = 0.0
    net_sec: float = 0.0
    h2d_sec: float = 0.0
    sketch_bytes_sent: int = 0
    sketch_bytes_recv: int = 0
    payload_bytes_sent: int = 0
    payload_bytes_recv: int = 0
    net_sketch_sec: float = 0.0
    net_payload_sec: float = 0.0
    peer_refused_ids: frozenset[int] = frozenset()


class LocalTransport:
    """In-process transport for single-GPU multi-peer sweeps with byte accounting."""

    def __init__(self) -> None:
        """Create empty in-process payload and sketch tables for synchronous rounds.

        Returns:
            None.
        """
        self._round_payloads: dict[int, PeerPayload] = {}
        self._round_sketches: dict[int, torch.Tensor] = {}

    def stage_round(self, payloads: dict[int, PeerPayload]) -> None:
        """Publish all peers' outgoing payloads for the current synchronous round.

        Args:
            payloads: Map from peer ID to outgoing PeerPayload.

        Returns:
            None.
        """
        self._round_payloads = payloads

    def stage_sketches(self, sketches: dict[int, torch.Tensor]) -> None:
        """Publish all peers' outgoing CountSketches for Stage 1 screening.

        Args:
            sketches: Map from peer ID to outgoing FP32 CountSketch tensor.

        Returns:
            None.
        """
        self._round_sketches = sketches

    def exchange_sketches(
        self,
        peer_id: int,
        neighbors: list[int],
        sketch: torch.Tensor,
        active_recv_neighbors: list[int] | None = None,
    ) -> tuple[dict[int, torch.Tensor], float, float, float, int]:
        """Look up neighbor CountSketches staged for Stage 1 screening.

        Args:
            peer_id: Local peer ID.
            neighbors: Adjacent neighbor IDs to fetch sketches from.
            sketch: Outgoing CountSketch tensor for peer_id.
            active_recv_neighbors: Optional subset of neighbors whose sketches are transferred
                (when skipping OPEN-quarantined edges).

        Returns:
            Tuple of (neighbor_sketches, d2h_sec, net_sec, h2d_sec, sketch_bytes_recv).
        """
        recv_list = neighbors if active_recv_neighbors is None else active_recv_neighbors
        received = {j: self._round_sketches[j] for j in recv_list}
        sketch_bytes = sum(int(s.numel()) * 4 for s in received.values())
        return received, 0.0, 0.0, 0.0, sketch_bytes

    def pull_payloads(
        self,
        peer_id: int,
        neighbors: list[int],
        payload: PeerPayload,
        request_map: dict[int, bool],
        send_both_vectors: bool = True,
        sketch_bytes_per_nbr: int = 0,
        peer_allow_send: dict[int, bool] | None = None,
        serve_map: dict[int, bool] | None = None,
        peer_wants: dict[int, bool] | None = None,
        sketch_bytes_recv_override: int | None = None,
        sketch_bytes_sent_override: int | None = None,
    ) -> tuple[dict[int, PeerPayload], TransportStats]:
        """Fetch only requested neighbor payloads and count selective wire bytes.

        Args:
            peer_id: Local peer ID.
            neighbors: Ordered neighbor IDs screened in Stage 1.
            payload: Outgoing PeerPayload for peer_id.
            request_map: Map of neighbor ID to Stage 2 pull decision.
            send_both_vectors: True for sender mode (2 vectors), False for receiver mode (1 vector).
            sketch_bytes_per_nbr: Wire bytes per neighbor transferred in Stage 1 sketch exchange.
            peer_allow_send: Optional map indicating whether each neighbor agrees to upload to peer_id.
            serve_map: Optional map indicating whether peer_id agrees to upload to each neighbor.
            peer_wants: Optional map indicating whether each neighbor requested peer_id's payload.
            sketch_bytes_recv_override: Optional exact Stage 0+1+2 received control/sketch bytes.
            sketch_bytes_sent_override: Optional exact Stage 0+1+2 sent control/sketch bytes.

        Returns:
            Tuple of (received payloads for accepted neighbors, TransportStats).
        """
        received = {
            j: self._round_payloads[j]
            for j in neighbors
            if request_map.get(j, False)
            and (True if peer_allow_send is None else bool(peer_allow_send.get(j, True)))
        }
        refused = frozenset(
            j
            for j in neighbors
            if request_map.get(j, False)
            and peer_allow_send is not None
            and not bool(peer_allow_send.get(j, True))
        )
        vec_mult = 2 if send_both_vectors else 1
        default_sk_bytes = len(neighbors) * (sketch_bytes_per_nbr + 1)
        sk_recv = default_sk_bytes if sketch_bytes_recv_override is None else sketch_bytes_recv_override
        sk_sent = default_sk_bytes if sketch_bytes_sent_override is None else sketch_bytes_sent_override
        pl_recv = sum(p.payload_bytes() * vec_mult for p in received.values())
        if serve_map is not None and peer_wants is not None:
            sent_count = sum(1 for j in neighbors if bool(peer_wants.get(j, False)) and bool(serve_map.get(j, True)))
        elif serve_map is not None:
            sent_count = sum(1 for j in neighbors if bool(request_map.get(j, False)) and bool(serve_map.get(j, True)))
        else:
            sent_count = len(received)
        pl_sent = payload.payload_bytes() * vec_mult * sent_count
        return received, TransportStats(
            bytes_sent=sk_sent + pl_sent,
            bytes_recv=sk_recv + pl_recv,
            sketch_bytes_sent=sk_sent,
            sketch_bytes_recv=sk_recv,
            payload_bytes_sent=pl_sent,
            payload_bytes_recv=pl_recv,
            peer_refused_ids=refused,
        )

    def exchange(
        self,
        peer_id: int,
        neighbors: list[int],
        payload: PeerPayload,
        send_both_vectors: bool = False,
    ) -> tuple[dict[int, PeerPayload], TransportStats]:
        """Look up neighbor payloads staged for this round and count logical byte volume.

        Args:
            peer_id: Local peer ID.
            neighbors: Adjacent neighbor IDs to fetch.
            payload: Outgoing PeerPayload for peer_id.
            send_both_vectors: True for sender mode (2 vectors), False for receiver mode (1 vector).

        Returns:
            Tuple of (received neighbor payloads dict, TransportStats with byte counts).
        """
        received = {j: self._round_payloads[j] for j in neighbors}
        vec_mult = 2 if send_both_vectors else 1
        out_bytes = payload.payload_bytes() * vec_mult * len(neighbors)
        in_bytes = sum(p.payload_bytes() * vec_mult for p in received.values())
        return received, TransportStats(bytes_sent=out_bytes, bytes_recv=in_bytes)


def recv_exact(conn: socket.socket, view: memoryview) -> None:
    """Read len(view) bytes from conn directly into view without intermediate copies.

    Args:
        conn: Connected stream socket to read from.
        view: Writable memoryview receiving the exact byte count.

    Returns:
        None.
    """
    received = 0
    total = len(view)
    while received < total:
        n = conn.recv_into(view[received:])
        if n == 0:
            raise ConnectionError(f"Socket closed after {received}/{total} bytes.")
        received += n


def probe_interface_info(iface: str | None = None) -> dict[str, str]:
    """Query IPv4 address, link speed, and MTU for a Linux network interface or loopback.

    Args:
        iface: Linux interface name (e.g., 'enp68s0f0'), or None/'lo' for loopback.

    Returns:
        Dictionary with hostname, interface, ip, link_speed_mbps, and mtu strings.
    """
    info = {
        "hostname": socket.gethostname(),
        "interface": iface or "lo",
        "ip": "127.0.0.1",
        "link_speed_mbps": "unknown",
        "mtu": "unknown",
    }
    if not iface or iface == "lo":
        return info
    try:
        out = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show", "dev", iface],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        tokens = out.strip().split()
        if "inet" in tokens:
            info["ip"] = tokens[tokens.index("inet") + 1].split("/")[0]
    except (OSError, subprocess.SubprocessError):
        pass
    for key, fname in (("link_speed_mbps", "speed"), ("mtu", "mtu")):
        p = Path(f"/sys/class/net/{iface}/{fname}")
        if p.exists():
            info[key] = p.read_text(encoding="utf-8").strip()
    return info


def probe_route_info(peer_host: str) -> dict[str, object]:
    """Query the active route interface, link speed, and MTU toward peer_host.

    Args:
        peer_host: Target hostname or IPv4 address.

    Returns:
        Dictionary with hostname, peer_host, and any resolved IP/interface/speed/MTU fields.
    """
    info: dict[str, object] = {"hostname": socket.gethostname(), "peer_host": peer_host}
    try:
        peer_ip = socket.gethostbyname(peer_host)
        info["peer_ip"] = peer_ip
    except OSError:
        return info
    try:
        out = subprocess.check_output(["ip", "route", "get", peer_ip], text=True, stderr=subprocess.DEVNULL)
        info["ip_route"] = out.strip().splitlines()[0]
        tokens = str(info["ip_route"]).split()
        if "dev" in tokens:
            dev = tokens[tokens.index("dev") + 1]
            info["interface"] = dev
            speed_file = Path(f"/sys/class/net/{dev}/speed")
            if speed_file.exists():
                info["link_speed_mbps"] = speed_file.read_text(encoding="utf-8").strip()
            mtu_file = Path(f"/sys/class/net/{dev}/mtu")
            if mtu_file.exists():
                info["mtu"] = mtu_file.read_text(encoding="utf-8").strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def send_json_frame(conn: socket.socket, obj: dict[str, object]) -> None:
    """Send a length-prefixed UTF-8 JSON object over a connected socket.

    Args:
        conn: Connected stream socket.
        obj: JSON-serializable dictionary to send.

    Returns:
        None.
    """
    raw = json.dumps(obj).encode("utf-8")
    conn.sendall(struct.pack("!Q", len(raw)))
    conn.sendall(raw)


def recv_json_frame(conn: socket.socket, max_bytes: int = MAX_JSON_FRAME_BYTES) -> dict[str, object]:
    """Receive a length-prefixed UTF-8 JSON object from a connected socket.

    Args:
        conn: Connected stream socket.
        max_bytes: Maximum allowed UTF-8 frame length in bytes.

    Returns:
        Decoded dictionary parsed from JSON.
    """
    hdr = bytearray(8)
    recv_exact(conn, memoryview(hdr))
    length = struct.unpack("!Q", hdr)[0]
    if length > max_bytes:
        raise ValueError(f"JSON frame length {length} exceeds maximum {max_bytes} bytes.")
    body = bytearray(length)
    recv_exact(conn, memoryview(body))
    return json.loads(body.decode("utf-8"))


def send_tensor_frame(conn: socket.socket, tensor: torch.Tensor) -> None:
    """Send a 1D FP32 tensor over a connected socket with an 8-byte length header.

    Args:
        conn: Connected stream socket.
        tensor: Tensor to convert to contiguous CPU FP32 and transmit.

    Returns:
        None.
    """
    cpu_flat = tensor.detach().contiguous().float().cpu()
    raw = memoryview(cpu_flat.view(torch.uint8).numpy())
    conn.sendall(struct.pack("!Q", len(raw)))
    conn.sendall(raw)


def recv_tensor_frame(
    conn: socket.socket,
    expected_bytes: int | None = None,
    max_bytes: int = MAX_TENSOR_FRAME_BYTES,
) -> torch.Tensor:
    """Receive a length-prefixed 1D FP32 CPU tensor from a connected socket.

    Args:
        conn: Connected stream socket.
        expected_bytes: Optional exact expected byte count for the tensor payload.
        max_bytes: Maximum allowed frame length in bytes.

    Returns:
        1D FP32 CPU tensor reconstructed from incoming wire bytes.
    """
    hdr = bytearray(8)
    recv_exact(conn, memoryview(hdr))
    n_bytes = struct.unpack("!Q", hdr)[0]
    if n_bytes % 4 != 0:
        raise ValueError(f"Expected 4-byte aligned tensor frame, got {n_bytes} bytes.")
    if expected_bytes is not None and n_bytes != expected_bytes:
        raise ValueError(f"Expected tensor frame of {expected_bytes} bytes, got {n_bytes} bytes.")
    if n_bytes > max_bytes:
        raise ValueError(f"Tensor frame length {n_bytes} exceeds maximum {max_bytes} bytes.")
    out = torch.empty(n_bytes // 4, dtype=torch.float32)
    recv_exact(conn, memoryview(out.view(torch.uint8).numpy()))
    return out


class TcpPeerTransport:
    """Multi-process, multi-GPU, and multi-node TCP peer transport."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        neighbors: list[int],
        param_count: int,
        device: torch.device,
        send_conns: dict[int, socket.socket],
        recv_conns: dict[int, socket.socket],
        ctrl_send: dict[int, socket.socket],
        ctrl_recv: dict[int, socket.socket],
        send_both_vectors: bool = True,
        sketch_elems: int = 0,
        quant_wire_bytes_per_vec: int = 0,
    ) -> None:
        """Bind connected neighbor and control sockets and allocate host staging buffers.

        Args:
            rank: Global peer rank.
            world_size: Total peer count.
            neighbors: Graph neighbor IDs for this rank.
            param_count: Scalar parameter count of one model vector.
            device: Compute device assigned to this peer.
            send_conns: Outgoing data sockets keyed by neighbor ID.
            recv_conns: Incoming data sockets keyed by neighbor ID.
            ctrl_send: Outgoing rank-0 control sockets keyed by peer ID.
            ctrl_recv: Incoming rank-0 control sockets keyed by peer ID.
            send_both_vectors: True to transmit post_model and update; False for post_model only.
            sketch_elems: Number of FP32 scalars per outgoing CountSketch (0 disables sketch buffers).
            quant_wire_bytes_per_vec: Compressed byte size per vector (0 allocates FP32 buffers).

        Returns:
            None.
        """
        self.rank = rank
        self.world_size = world_size
        self.neighbors = list(neighbors)
        self.param_count = param_count
        self.device = device
        self.send_conns = send_conns
        self.recv_conns = recv_conns
        self.ctrl_send = ctrl_send
        self.ctrl_recv = ctrl_recv
        self.send_both_vectors = send_both_vectors
        self.sketch_elems = sketch_elems
        self.quant_wire_bytes_per_vec = quant_wire_bytes_per_vec

        vec_mult = 2 if send_both_vectors else 1
        pin = device.type == "cuda"
        if quant_wire_bytes_per_vec > 0:
            q_bytes = quant_wire_bytes_per_vec * vec_mult
            self._send_host: torch.Tensor | None = None
            self._recv_hosts: dict[int, torch.Tensor] = {}
            self._send_view: memoryview | None = None
            self._recv_views: dict[int, memoryview] = {}
            self._q_send_hosts: dict[int, torch.Tensor] = {
                nbr: torch.empty(q_bytes, dtype=torch.uint8, pin_memory=pin) for nbr in self.neighbors
            }
            self._q_recv_hosts: dict[int, torch.Tensor] = {
                nbr: torch.empty(q_bytes, dtype=torch.uint8, pin_memory=pin) for nbr in self.neighbors
            }
            self._q_send_views: dict[int, memoryview] = {
                nbr: memoryview(buf.numpy()) for nbr, buf in self._q_send_hosts.items()
            }
            self._q_recv_views: dict[int, memoryview] = {
                nbr: memoryview(buf.numpy()) for nbr, buf in self._q_recv_hosts.items()
            }
        else:
            self._send_host = torch.empty(param_count * vec_mult, dtype=torch.float32, pin_memory=pin)
            self._recv_hosts = {
                nbr: torch.empty(param_count * vec_mult, dtype=torch.float32, pin_memory=pin)
                for nbr in self.neighbors
            }
            self._send_view = memoryview(self._send_host.view(torch.uint8).numpy())
            self._recv_views = {
                nbr: memoryview(buf.view(torch.uint8).numpy())
                for nbr, buf in self._recv_hosts.items()
            }
            self._q_send_hosts = {}
            self._q_recv_hosts = {}
            self._q_send_views = {}
            self._q_recv_views = {}
        if sketch_elems > 0:
            self._sketch_send_host: torch.Tensor | None = torch.empty(
                sketch_elems, dtype=torch.float32, pin_memory=pin
            )
            self._sketch_recv_hosts: dict[int, torch.Tensor] = {
                nbr: torch.empty(sketch_elems, dtype=torch.float32, pin_memory=pin)
                for nbr in self.neighbors
            }
            self._sketch_send_view: memoryview | None = memoryview(self._sketch_send_host.view(torch.uint8).numpy())
            self._sketch_recv_views: dict[int, memoryview] = {
                nbr: memoryview(buf.view(torch.uint8).numpy())
                for nbr, buf in self._sketch_recv_hosts.items()
            }
        else:
            self._sketch_send_host = None
            self._sketch_recv_hosts = {}
            self._sketch_send_view = None
            self._sketch_recv_views = {}

    @property
    def wire_bytes_per_neighbor(self) -> int:
        """Return the number of bytes sent to each neighbor per round.

        Returns:
            Wire payload size in bytes for one directed neighbor transfer.
        """
        if self.quant_wire_bytes_per_vec > 0:
            return self.quant_wire_bytes_per_vec * (2 if self.send_both_vectors else 1)
        assert self._send_view is not None
        return len(self._send_view)

    @classmethod
    def connect_tcp(
        cls,
        rank: int,
        world_size: int,
        neighbors: list[int],
        param_count: int,
        device: torch.device,
        peers: list[dict[str, object]],
        send_both_vectors: bool = True,
        timeout_sec: float = 90.0,
        sketch_elems: int = 0,
        quant_wire_bytes_per_vec: int = 0,
    ) -> TcpPeerTransport:
        """Establish topology-scoped data sockets and rank-0 control sockets over TCP.

        Args:
            rank: Global peer rank.
            world_size: Total number of peers.
            neighbors: Graph neighbor IDs for this rank.
            param_count: Scalar parameter count of one model vector.
            device: Compute device for this peer.
            peers: Ordered list of peer endpoint dicts containing 'ip' and 'port'.
            send_both_vectors: True to send post_model and update; False for post_model only.
            timeout_sec: Handshake and socket timeout in seconds.
            sketch_elems: Number of FP32 scalars per CountSketch (0 disables sketch buffers).
            quant_wire_bytes_per_vec: Compressed byte size per vector (0 disables quant buffers).

        Returns:
            Connected TcpPeerTransport ready for round exchanges and barriers.
        """
        my_ip = str(peers[rank]["ip"])
        my_port = int(peers[rank]["port"])

        # Each peer connects data sockets only to its graph neighbors, plus control sockets with rank 0.
        expected_in_data = set(neighbors)
        expected_in_ctrl = set(range(1, world_size)) if rank == 0 else {0}
        total_expected = len(expected_in_data) + len(expected_in_ctrl)

        recv_conns: dict[int, socket.socket] = {}
        ctrl_recv: dict[int, socket.socket] = {}
        accept_errors: list[BaseException] = []

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.settimeout(0.5)
        srv.bind((my_ip, my_port))
        srv.listen(max(total_expected * 2, 8))
        stop_accept = threading.Event()
        deadline = time.monotonic() + timeout_sec

        def _accept_loop() -> None:
            """Accept incoming neighbor data sockets and rank-0 control sockets.

            Returns:
                None.
            """
            accepted = 0
            try:
                while accepted < total_expected and not stop_accept.is_set():
                    try:
                        conn, _ = srv.accept()
                    except (TimeoutError, socket.timeout):
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Rank {rank} timed out waiting for peer connections.")
                        continue
                    conn.settimeout(timeout_sec)
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    hdr = bytearray(5)
                    try:
                        recv_exact(conn, memoryview(hdr))
                    except OSError:
                        conn.close()
                        continue
                    kind, src_rank = struct.unpack("!BI", hdr)
                    if kind == 0 and src_rank in expected_in_data and src_rank not in recv_conns:
                        recv_conns[src_rank] = conn
                        accepted += 1
                    elif kind == 1 and src_rank in expected_in_ctrl and src_rank not in ctrl_recv:
                        ctrl_recv[src_rank] = conn
                        accepted += 1
                    else:
                        conn.close()
            except BaseException as exc:
                if not stop_accept.is_set():
                    accept_errors.append(exc)
            finally:
                try:
                    srv.close()
                except OSError:
                    pass

        acc_thread = threading.Thread(target=_accept_loop, daemon=True)
        acc_thread.start()

        def _dial(dst: int, kind: int) -> socket.socket:
            """Connect to peer dst with retries and send the 5-byte (kind, rank) header.

            Args:
                dst: Target peer rank.
                kind: Channel type (0 for neighbor data, 1 for rank-0 control).

            Returns:
                Connected TCP socket to peer dst.
            """
            dst_ip = str(peers[dst]["ip"])
            dst_port = int(peers[dst]["port"])
            hdr = struct.pack("!BI", kind, rank)
            max_attempts = max(1, int(timeout_sec / 0.25))
            for attempt in range(max_attempts):
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(timeout_sec)
                try:
                    s.connect((dst_ip, dst_port))
                    s.sendall(hdr)
                    return s
                except OSError:
                    s.close()
                    if attempt == max_attempts - 1:
                        raise
                    time.sleep(0.25)
            raise RuntimeError(f"Rank {rank} failed to connect to rank {dst}.")

        send_conns: dict[int, socket.socket] = {}
        ctrl_send: dict[int, socket.socket] = {}
        try:
            for nbr in neighbors:
                send_conns[nbr] = _dial(nbr, kind=0)
            ctrl_targets = list(range(1, world_size)) if rank == 0 else [0]
            for dst in ctrl_targets:
                ctrl_send[dst] = _dial(dst, kind=1)

            acc_thread.join(timeout=timeout_sec + 5.0)
            if accept_errors:
                raise accept_errors[0]
            if set(recv_conns.keys()) != expected_in_data or set(ctrl_recv.keys()) != expected_in_ctrl:
                raise RuntimeError(
                    f"Rank {rank} incomplete mesh: data={sorted(recv_conns)}, ctrl={sorted(ctrl_recv)}"
                )
        except BaseException:
            stop_accept.set()
            try:
                srv.close()
            except OSError:
                pass
            acc_thread.join(timeout=2.0)
            for sock_map in (send_conns, recv_conns, ctrl_send, ctrl_recv):
                for s in list(sock_map.values()):
                    try:
                        s.close()
                    except OSError:
                        pass
            raise

        return cls(
            rank=rank,
            world_size=world_size,
            neighbors=neighbors,
            param_count=param_count,
            device=device,
            send_conns=send_conns,
            recv_conns=recv_conns,
            ctrl_send=ctrl_send,
            ctrl_recv=ctrl_recv,
            send_both_vectors=send_both_vectors,
            sketch_elems=sketch_elems,
            quant_wire_bytes_per_vec=quant_wire_bytes_per_vec,
        )

    @classmethod
    def build_socketpair_group(
        cls,
        graph_neighbors: dict[int, list[int]],
        param_count: int,
        device: torch.device,
        send_both_vectors: bool = True,
        sketch_elems: int = 0,
        quant_wire_bytes_per_vec: int = 0,
    ) -> list[TcpPeerTransport]:
        """Build an offline group of TcpPeerTransports backed by Unix socketpairs for tests.

        Args:
            graph_neighbors: Map from peer rank to list of neighbor ranks.
            param_count: Scalar parameter count of one model vector.
            device: Compute device for the test peers.
            send_both_vectors: True to send post_model and update; False for post_model only.
            sketch_elems: Number of FP32 scalars per CountSketch (0 disables sketch buffers).
            quant_wire_bytes_per_vec: Compressed byte size per vector (0 allocates FP32 buffers).

        Returns:
            List of connected TcpPeerTransport instances, indexed by rank.
        """
        world_size = len(graph_neighbors)
        send_maps: list[dict[int, socket.socket]] = [{} for _ in range(world_size)]
        recv_maps: list[dict[int, socket.socket]] = [{} for _ in range(world_size)]
        ctrl_send_maps: list[dict[int, socket.socket]] = [{} for _ in range(world_size)]
        ctrl_recv_maps: list[dict[int, socket.socket]] = [{} for _ in range(world_size)]

        for src, nbrs in graph_neighbors.items():
            for dst in nbrs:
                s_a, s_b = socket.socketpair()
                send_maps[src][dst] = s_a
                recv_maps[dst][src] = s_b
        for peer in range(1, world_size):
            c_up_a, c_up_b = socket.socketpair()
            ctrl_send_maps[peer][0] = c_up_a
            ctrl_recv_maps[0][peer] = c_up_b
            c_dn_a, c_dn_b = socket.socketpair()
            ctrl_send_maps[0][peer] = c_dn_a
            ctrl_recv_maps[peer][0] = c_dn_b

        return [
            cls(
                rank=r,
                world_size=world_size,
                neighbors=graph_neighbors[r],
                param_count=param_count,
                device=device,
                send_conns=send_maps[r],
                recv_conns=recv_maps[r],
                ctrl_send=ctrl_send_maps[r],
                ctrl_recv=ctrl_recv_maps[r],
                send_both_vectors=send_both_vectors,
                sketch_elems=sketch_elems,
                quant_wire_bytes_per_vec=quant_wire_bytes_per_vec,
            )
            for r in range(world_size)
        ]

    def barrier(self) -> None:
        """Synchronize all peer ranks over the rank-0 control sockets.

        Returns:
            None.
        """
        buf = bytearray(1)
        if self.rank == 0:
            for src in range(1, self.world_size):
                recv_exact(self.ctrl_recv[src], memoryview(buf))
            for dst in range(1, self.world_size):
                self.ctrl_send[dst].sendall(b"G")
        else:
            self.ctrl_send[0].sendall(b"B")
            recv_exact(self.ctrl_recv[0], memoryview(buf))

    def gather_json(self, local_obj: dict[str, object]) -> list[dict[str, object]] | None:
        """Gather one JSON dictionary from every rank onto rank 0.

        Args:
            local_obj: JSON-serializable dictionary produced by this rank.

        Returns:
            Ordered list of dictionaries from all ranks on rank 0, or None on other ranks.
        """
        if self.rank == 0:
            gathered = [local_obj]
            for src in range(1, self.world_size):
                gathered.append(recv_json_frame(self.ctrl_recv[src]))
            return gathered
        send_json_frame(self.ctrl_send[0], local_obj)
        return None

    def gather_tensors(self, local_tensor: torch.Tensor) -> list[torch.Tensor] | None:
        """Gather one 1D FP32 tensor from every rank onto rank 0 on CPU.

        Args:
            local_tensor: Local 1D parameter tensor to send.

        Returns:
            Ordered list of CPU FP32 tensors from all ranks on rank 0, or None on other ranks.
        """
        if self.rank == 0:
            out = [local_tensor.detach().float().cpu()]
            expected = self.param_count * 4
            for src in range(1, self.world_size):
                out.append(recv_tensor_frame(self.ctrl_recv[src], expected_bytes=expected))
            return out
        send_tensor_frame(self.ctrl_send[0], local_tensor)
        return None

    def _run_socket_transfers(
        self,
        send_tasks: list[tuple[socket.socket, bytes | memoryview]],
        recv_tasks: list[tuple[socket.socket, memoryview]],
    ) -> None:
        """Execute socket sends and receives concurrently and re-raise any worker failure.

        Args:
            send_tasks: List of (socket, buffer) pairs to transmit with sendall().
            recv_tasks: List of (socket, writable_view) pairs to populate with recv_exact().

        Returns:
            None.
        """
        if not send_tasks and not recv_tasks:
            return
        errors: list[BaseException] = []

        def _do_send(conn: socket.socket, buf: bytes | memoryview) -> None:
            """Send the complete buffer over conn.

            Args:
                conn: Outgoing stream socket.
                buf: Byte buffer or memoryview to transmit.

            Returns:
                None.
            """
            try:
                conn.sendall(buf)
            except BaseException as exc:
                errors.append(exc)

        def _do_recv(conn: socket.socket, view: memoryview) -> None:
            """Receive len(view) bytes from conn into view.

            Args:
                conn: Incoming stream socket.
                view: Writable memoryview of the destination host buffer.

            Returns:
                None.
            """
            try:
                recv_exact(conn, view)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_do_send, args=(conn, buf)) for conn, buf in send_tasks]
        threads.extend(threading.Thread(target=_do_recv, args=(conn, view)) for conn, view in recv_tasks)
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]

    def _stage_payload_to_host(self, payload: PeerPayload) -> float:
        """Copy outgoing payload tensor(s) onto the pinned host send buffer and return elapsed seconds.

        Args:
            payload: Outgoing PeerPayload on the peer compute device.

        Returns:
            Synchronized device-to-host staging duration in seconds.
        """
        if self._send_host is None:
            raise RuntimeError("TcpPeerTransport FP32 send buffer is not allocated when quant_wire_bytes_per_vec > 0.")
        sync_device(self.device)
        t_d2h0 = time.perf_counter()
        if self.send_both_vectors:
            self._send_host[: self.param_count].copy_(payload.post_model, non_blocking=False)
            self._send_host[self.param_count :].copy_(payload.update, non_blocking=False)
        else:
            self._send_host.copy_(payload.post_model, non_blocking=False)
        sync_device(self.device)
        return time.perf_counter() - t_d2h0

    def _copy_received_hosts_to_device(self, sources: list[int]) -> tuple[dict[int, PeerPayload], float]:
        """Copy received host payload buffers onto the compute device and return payloads plus elapsed seconds.

        Args:
            sources: Neighbor IDs whose host receive buffers contain valid wire payloads.

        Returns:
            Tuple of (map from neighbor ID to PeerPayload on device, elapsed H2D seconds).
        """
        sync_device(self.device)
        t_h2d0 = time.perf_counter()
        received: dict[int, PeerPayload] = {}
        for j in sources:
            gpu_buf = self._recv_hosts[j].to(self.device, copy=True, non_blocking=False)
            if self.send_both_vectors:
                p_j = gpu_buf[: self.param_count]
                u_j = gpu_buf[self.param_count :]
            else:
                p_j = gpu_buf
                u_j = gpu_buf
            received[j] = PeerPayload(sender_id=j, post_model=p_j, update=u_j)
        sync_device(self.device)
        return received, time.perf_counter() - t_h2d0

    def commit_reveal_round(
        self,
        neighbors: list[int],
        commits_to_neighbors: dict[int, bytes],
        local_nonce: bytes,
        base_seed: int,
        round_idx: int,
    ) -> tuple[dict[int, bytes], dict[int, bytes], int, float]:
        """Run Stage 0 commit-then-reveal over neighbor and control sockets to derive an unpredictable seed.

        Phase 0a exchanges 32-byte SHA-256 payload commitments with every neighbor followed by a barrier
        so every peer locks in its payload before any nonce is disclosed. Phase 0b reveals 32-byte nonces
        across neighbors and derives the shared 64-bit round hash seed from all peer nonces.

        Args:
            neighbors: Graph neighbor IDs for this peer.
            commits_to_neighbors: Map of neighbor ID to 32-byte SHA-256 commitment digest.
            local_nonce: 32-byte random nonce generated by this peer for round_idx.
            base_seed: Base CountSketch seed.
            round_idx: Zero-based round index.

        Returns:
            Tuple of (neighbor_commits, neighbor_nonces, revealed_round_seed, net_commit_sec).
        """
        if len(local_nonce) != NONCE_BYTES:
            raise ValueError(f"Expected {NONCE_BYTES}-byte local_nonce, got {len(local_nonce)}.")

        t0 = time.perf_counter()
        # Phase 0a: lock in 32-byte SHA-256 commitments before revealing any nonces.
        commit_recv_bufs = {j: bytearray(COMMIT_BYTES) for j in neighbors}
        commit_send_tasks = [
            (self.send_conns[j], commits_to_neighbors.get(j, bytes(COMMIT_BYTES))) for j in neighbors
        ]
        commit_recv_tasks = [(self.recv_conns[j], memoryview(commit_recv_bufs[j])) for j in neighbors]
        self._run_socket_transfers(commit_send_tasks, commit_recv_tasks)
        self.barrier()

        # Phase 0b: reveal 32-byte nonces over neighbor links and collect all world nonces for shared seed.
        nonce_recv_bufs = {j: bytearray(NONCE_BYTES) for j in neighbors}
        nonce_send_tasks = [(self.send_conns[j], local_nonce) for j in neighbors]
        nonce_recv_tasks = [(self.recv_conns[j], memoryview(nonce_recv_bufs[j])) for j in neighbors]
        self._run_socket_transfers(nonce_send_tasks, nonce_recv_tasks)
        nbr_commits = {j: bytes(commit_recv_bufs[j]) for j in neighbors}
        nbr_nonces = {j: bytes(nonce_recv_bufs[j]) for j in neighbors}

        # Aggregate all world_size nonces via rank-0 control channel and broadcast all nonces back
        # so every peer verifies its neighbors' nonces and computes round_seed locally.
        if self.rank == 0:
            all_nonces_blob = bytearray(self.world_size * NONCE_BYTES)
            all_nonces_blob[:NONCE_BYTES] = local_nonce
            mv_all = memoryview(all_nonces_blob)
            for src in range(1, self.world_size):
                recv_exact(self.ctrl_recv[src], mv_all[src * NONCE_BYTES : (src + 1) * NONCE_BYTES])
            for dst in range(1, self.world_size):
                self.ctrl_send[dst].sendall(all_nonces_blob)
        else:
            self.ctrl_send[0].sendall(local_nonce)
            all_nonces_blob = bytearray(self.world_size * NONCE_BYTES)
            recv_exact(self.ctrl_recv[0], memoryview(all_nonces_blob))

        all_nonces = {
            pid: bytes(all_nonces_blob[pid * NONCE_BYTES : (pid + 1) * NONCE_BYTES])
            for pid in range(self.world_size)
        }
        for j in neighbors:
            if all_nonces[j] != nbr_nonces[j]:
                raise RuntimeError(f"Rank {self.rank} observed mismatched revealed nonce from neighbor {j}.")
        round_seed = derive_revealed_round_seed(base_seed, round_idx, all_nonces)
        return nbr_commits, nbr_nonces, round_seed, time.perf_counter() - t0

    def exchange_sketches(
        self,
        peer_id: int,
        neighbors: list[int],
        sketch: torch.Tensor,
        send_targets: list[int] | None = None,
        recv_sources: list[int] | None = None,
    ) -> tuple[dict[int, torch.Tensor], float, float, float, int]:
        """Exchange fixed-size CountSketch advertisements along active (non-quarantined) edges (Stage 1).

        Args:
            peer_id: Local peer rank.
            neighbors: Graph neighbor IDs for this peer.
            sketch: Outgoing FP32 CountSketch tensor of shape (rows, width).
            send_targets: Optional subset of neighbors to upload sketches to (defaults to all neighbors).
            recv_sources: Optional subset of neighbors to download sketches from (defaults to all neighbors).

        Returns:
            Tuple of (neighbor_sketches, d2h_sec, net_sketch_sec, h2d_sec, sketch_bytes_recv).
        """
        if self.sketch_elems <= 0 or self._sketch_send_host is None or self._sketch_send_view is None:
            raise RuntimeError("TcpPeerTransport was initialized with sketch_elems=0.")
        tx_list = neighbors if send_targets is None else send_targets
        rx_list = neighbors if recv_sources is None else recv_sources
        sketch_shape = sketch.shape

        d2h_sec = 0.0
        if tx_list:
            sync_device(self.device)
            t_d2h0 = time.perf_counter()
            self._sketch_send_host.copy_(sketch.detach().reshape(-1).float(), non_blocking=False)
            sync_device(self.device)
            d2h_sec = time.perf_counter() - t_d2h0

        self.barrier()
        t_net0 = time.perf_counter()
        if tx_list or rx_list:
            send_tasks = [(self.send_conns[j], self._sketch_send_view) for j in tx_list]
            recv_tasks = [(self.recv_conns[j], self._sketch_recv_views[j]) for j in rx_list]
            self._run_socket_transfers(send_tasks, recv_tasks)
        net_sketch_sec = time.perf_counter() - t_net0

        h2d_sec = 0.0
        neighbor_sketches: dict[int, torch.Tensor] = {}
        if rx_list:
            sync_device(self.device)
            t_h2d0 = time.perf_counter()
            neighbor_sketches = {
                j: self._sketch_recv_hosts[j].to(self.device, copy=True, non_blocking=False).view(sketch_shape)
                for j in rx_list
            }
            sync_device(self.device)
            h2d_sec = time.perf_counter() - t_h2d0

        sketch_bytes = len(self._sketch_send_view) * len(rx_list)
        return neighbor_sketches, d2h_sec, net_sketch_sec, h2d_sec, sketch_bytes

    def negotiate_pull(
        self,
        neighbors: list[int],
        request_map: dict[int, bool],
        serve_map: dict[int, bool] | None = None,
    ) -> tuple[list[int], list[int], float, frozenset[int]]:
        """Exchange 1-byte pull/serve bits and return mutually enabled send/recv neighbor lists.

        Args:
            neighbors: Graph neighbor IDs for this peer.
            request_map: Map of neighbor ID to True (want to receive) or False (skip).
            serve_map: Optional map of neighbor ID to whether peer_id agrees to upload to it.

        Returns:
            Tuple of (send_targets, recv_sources, net_ctrl_sec, peer_refused_ids).
        """
        will_send_map = {
            j: (True if serve_map is None else bool(serve_map.get(j, True)))
            for j in neighbors
        }
        dec_recv_bufs = {j: bytearray(1) for j in neighbors}
        dec_send_tasks = [
            (
                self.send_conns[j],
                bytes([(1 if request_map.get(j, False) else 0) | (2 if will_send_map[j] else 0)]),
            )
            for j in neighbors
        ]
        dec_recv_tasks = [(self.recv_conns[j], memoryview(dec_recv_bufs[j])) for j in neighbors]
        t_dec0 = time.perf_counter()
        self._run_socket_transfers(dec_send_tasks, dec_recv_tasks)
        net_ctrl_sec = time.perf_counter() - t_dec0
        peer_wants_mine = {j: bool(dec_recv_bufs[j][0] & 1) for j in neighbors}
        peer_will_send = {j: bool(dec_recv_bufs[j][0] & 2) for j in neighbors}
        send_targets = [j for j in neighbors if peer_wants_mine[j] and will_send_map[j]]
        recv_sources = [j for j in neighbors if request_map.get(j, False) and peer_will_send[j]]
        refused = frozenset(j for j in neighbors if request_map.get(j, False) and not peer_will_send[j])
        return send_targets, recv_sources, net_ctrl_sec, refused

    def pull_payloads(
        self,
        peer_id: int,
        neighbors: list[int],
        payload: PeerPayload,
        request_map: dict[int, bool],
        sketch_d2h_sec: float = 0.0,
        sketch_net_sec: float = 0.0,
        sketch_h2d_sec: float = 0.0,
        sketch_bytes_per_nbr: int = 0,
        serve_map: dict[int, bool] | None = None,
        sketch_bytes_recv_override: int | None = None,
        sketch_bytes_sent_override: int | None = None,
    ) -> tuple[dict[int, PeerPayload], TransportStats]:
        """Exchange 1-byte pull/serve decisions and transfer payloads along mutually enabled edges.

        Args:
            peer_id: Local peer rank.
            neighbors: Graph neighbor IDs for this peer.
            payload: Outgoing PeerPayload on device (staged only if at least one neighbor receives it).
            request_map: Map of neighbor ID to True (pull) or False (skip).
            sketch_d2h_sec: Stage 1 D2H staging time in seconds.
            sketch_net_sec: Stage 1 TCP sketch exchange time in seconds.
            sketch_h2d_sec: Stage 1 H2D copy time in seconds.
            sketch_bytes_per_nbr: CountSketch byte size per neighbor from Stage 1.
            serve_map: Optional map of neighbor ID to whether peer_id agrees to upload to it.
            sketch_bytes_recv_override: Optional exact Stage 0+1+2 received control/sketch bytes.
            sketch_bytes_sent_override: Optional exact Stage 0+1+2 sent control/sketch bytes.

        Returns:
            Tuple of (received PeerPayloads for mutually enabled edges, TransportStats).
        """
        assert self._send_view is not None
        send_targets, recv_sources, net_ctrl_sec, refused = self.negotiate_pull(
            neighbors, request_map, serve_map=serve_map
        )
        net_sketch_sec = sketch_net_sec + net_ctrl_sec
        payload_d2h_sec = self._stage_payload_to_host(payload) if send_targets else 0.0

        self.barrier()
        t_net0 = time.perf_counter()
        if send_targets or recv_sources:
            send_tasks = [(self.send_conns[j], self._send_view) for j in send_targets]
            recv_tasks = [(self.recv_conns[j], self._recv_views[j]) for j in recv_sources]
            self._run_socket_transfers(send_tasks, recv_tasks)
        net_payload_sec = time.perf_counter() - t_net0

        if recv_sources:
            received, payload_h2d_sec = self._copy_received_hosts_to_device(recv_sources)
        else:
            received, payload_h2d_sec = {}, 0.0

        default_sk = len(neighbors) * (sketch_bytes_per_nbr + 1)
        sk_recv = default_sk if sketch_bytes_recv_override is None else sketch_bytes_recv_override
        sk_sent = default_sk if sketch_bytes_sent_override is None else sketch_bytes_sent_override
        wire_bytes = len(self._send_view)
        pl_sent = wire_bytes * len(send_targets)
        pl_recv = wire_bytes * len(recv_sources)
        return received, TransportStats(
            bytes_sent=sk_sent + pl_sent,
            bytes_recv=sk_recv + pl_recv,
            d2h_sec=sketch_d2h_sec + payload_d2h_sec,
            net_sec=net_sketch_sec + net_payload_sec,
            h2d_sec=sketch_h2d_sec + payload_h2d_sec,
            sketch_bytes_sent=sk_sent,
            sketch_bytes_recv=sk_recv,
            payload_bytes_sent=pl_sent,
            payload_bytes_recv=pl_recv,
            net_sketch_sec=net_sketch_sec,
            net_payload_sec=net_payload_sec,
            peer_refused_ids=refused,
        )

    def exchange_compressed(
        self,
        send_targets: list[int],
        recv_sources: list[int],
        compressed_send_map: dict[int, torch.Tensor],
        sketch_d2h_sec: float = 0.0,
        sketch_net_sec: float = 0.0,
        sketch_h2d_sec: float = 0.0,
        sketch_bytes_per_nbr: int = 0,
        peer_refused_ids: frozenset[int] = frozenset(),
        sketch_bytes_recv_override: int | None = None,
        sketch_bytes_sent_override: int | None = None,
    ) -> tuple[dict[int, torch.Tensor], TransportStats]:
        """Stage per-edge compressed wire buffers to host, transfer concurrently over TCP, and copy to device.

        Args:
            send_targets: Neighbor peer IDs to upload compressed buffers to.
            recv_sources: Neighbor peer IDs to download compressed buffers from.
            compressed_send_map: Map of neighbor ID to packed uint8 wire tensor for send_targets.
            sketch_d2h_sec: Optional Stage 1 D2H staging duration in seconds.
            sketch_net_sec: Optional Stage 0+1+2 TCP duration in seconds.
            sketch_h2d_sec: Optional Stage 1 H2D copy duration in seconds.
            sketch_bytes_per_nbr: CountSketch byte size per neighbor (0 when screening is disabled).
            peer_refused_ids: Requested neighbors that refused upload under their own quarantine.
            sketch_bytes_recv_override: Optional exact Stage 0+1+2 received control/sketch bytes.
            sketch_bytes_sent_override: Optional exact Stage 0+1+2 sent control/sketch bytes.

        Returns:
            Tuple of ({neighbor_id: received uint8 tensor on device}, TransportStats).
        """
        if self.quant_wire_bytes_per_vec <= 0:
            raise RuntimeError("TcpPeerTransport was initialized with quant_wire_bytes_per_vec=0.")

        payload_d2h_sec = 0.0
        if send_targets:
            sync_device(self.device)
            t_d2h0 = time.perf_counter()
            for j in send_targets:
                self._q_send_hosts[j].copy_(compressed_send_map[j].detach().reshape(-1), non_blocking=False)
            sync_device(self.device)
            payload_d2h_sec = time.perf_counter() - t_d2h0

        self.barrier()
        t_net0 = time.perf_counter()
        if send_targets or recv_sources:
            send_tasks = [(self.send_conns[j], self._q_send_views[j]) for j in send_targets]
            recv_tasks = [(self.recv_conns[j], self._q_recv_views[j]) for j in recv_sources]
            self._run_socket_transfers(send_tasks, recv_tasks)
        net_payload_sec = time.perf_counter() - t_net0

        received_wire: dict[int, torch.Tensor] = {}
        payload_h2d_sec = 0.0
        if recv_sources:
            sync_device(self.device)
            t_h2d0 = time.perf_counter()
            for j in recv_sources:
                received_wire[j] = self._q_recv_hosts[j].to(self.device, copy=True, non_blocking=False)
            sync_device(self.device)
            payload_h2d_sec = time.perf_counter() - t_h2d0

        default_sk = len(self.neighbors) * (sketch_bytes_per_nbr + 1) if sketch_bytes_per_nbr > 0 else 0
        sk_recv = default_sk if sketch_bytes_recv_override is None else sketch_bytes_recv_override
        sk_sent = default_sk if sketch_bytes_sent_override is None else sketch_bytes_sent_override
        wire_bytes = self.wire_bytes_per_neighbor
        pl_sent = wire_bytes * len(send_targets)
        pl_recv = wire_bytes * len(recv_sources)
        return received_wire, TransportStats(
            bytes_sent=sk_sent + pl_sent,
            bytes_recv=sk_recv + pl_recv,
            d2h_sec=sketch_d2h_sec + payload_d2h_sec,
            net_sec=sketch_net_sec + net_payload_sec,
            h2d_sec=sketch_h2d_sec + payload_h2d_sec,
            sketch_bytes_sent=sk_sent,
            sketch_bytes_recv=sk_recv,
            payload_bytes_sent=pl_sent,
            payload_bytes_recv=pl_recv,
            net_sketch_sec=sketch_net_sec,
            net_payload_sec=net_payload_sec,
            peer_refused_ids=peer_refused_ids,
        )

    def exchange(
        self,
        peer_id: int,
        neighbors: list[int],
        payload: PeerPayload,
    ) -> tuple[dict[int, PeerPayload], TransportStats]:
        """Stage payload to pinned host memory, exchange concurrently with neighbors, and copy to GPU.

        Args:
            peer_id: Local peer rank.
            neighbors: Graph neighbor IDs to exchange payloads with.
            payload: Outgoing PeerPayload on device.

        Returns:
            Tuple of (map from neighbor ID to received PeerPayload on device, TransportStats with timings).
        """
        assert self._send_view is not None
        d2h_sec = self._stage_payload_to_host(payload)

        self.barrier()
        t_net0 = time.perf_counter()
        send_tasks = [(self.send_conns[j], self._send_view) for j in neighbors]
        recv_tasks = [(self.recv_conns[j], self._recv_views[j]) for j in neighbors]
        self._run_socket_transfers(send_tasks, recv_tasks)
        net_sec = time.perf_counter() - t_net0

        received, h2d_sec = self._copy_received_hosts_to_device(neighbors)
        wire_bytes = len(self._send_view)
        return received, TransportStats(
            bytes_sent=wire_bytes * len(neighbors),
            bytes_recv=wire_bytes * len(neighbors),
            d2h_sec=d2h_sec,
            net_sec=net_sec,
            h2d_sec=h2d_sec,
        )

    def close(self) -> None:
        """Close all open neighbor data sockets and rank-0 control sockets.

        Returns:
            None.
        """
        for sock_map in (self.send_conns, self.recv_conns, self.ctrl_send, self.ctrl_recv):
            for s in sock_map.values():
                try:
                    s.close()
                except OSError:
                    pass


def _serve_transfer_workloads(conn: socket.socket, workloads: list[tuple[str, int, int, int]]) -> None:
    """Receive each benchmark payload from the client and send a 1-byte completion ack.

    Args:
        conn: Accepted client socket.
        workloads: List of (name, byte_count, warmups, repeats) tuples.

    Returns:
        None.
    """
    max_bytes = max(n_bytes for _, n_bytes, _, _ in workloads)
    view = memoryview(bytearray(max_bytes))
    for _, n_bytes, n_warm, n_rep in workloads:
        slice_view = view[:n_bytes]
        for _ in range(n_warm + n_rep):
            conn.sendall(b"G")
            recv_exact(conn, slice_view)
            conn.sendall(b"D")


def _time_transfer_workloads(
    sock: socket.socket,
    host: str,
    workloads: list[tuple[str, int, int, int]],
) -> dict[str, dict[str, object]]:
    """Send each benchmark payload over sock, wait for server ack, and summarize timings.

    Args:
        sock: Connected client socket to the benchmark server.
        host: Target server host string used in log output.
        workloads: List of (name, byte_count, warmups, repeats) tuples.

    Returns:
        Dictionary keyed by workload name containing median/min/max seconds and goodput in Mb/s.
    """
    max_bytes = max(n_bytes for _, n_bytes, _, _ in workloads)
    view = memoryview(bytearray(max_bytes))
    go_buf = bytearray(1)
    done_buf = bytearray(1)
    results: dict[str, dict[str, object]] = {}
    for name, n_bytes, n_warm, n_rep in workloads:
        slice_view = view[:n_bytes]
        times: list[float] = []
        for step in range(n_warm + n_rep):
            recv_exact(sock, memoryview(go_buf))
            t0 = time.perf_counter()
            sock.sendall(slice_view)
            recv_exact(sock, memoryview(done_buf))
            dt = time.perf_counter() - t0
            if step >= n_warm:
                times.append(dt)
        med = float(np.median(times))
        mn = float(np.min(times))
        mx = float(np.max(times))
        mbps = (n_bytes * 8.0) / (med * 1e6)
        results[name] = {
            "bytes": n_bytes,
            "mb": round(n_bytes / 1e6, 3),
            "repeats": len(times),
            "warmups": n_warm,
            "median_sec": round(med, 6),
            "min_sec": round(mn, 6),
            "max_sec": round(mx, 6),
            "goodput_mbps": round(mbps, 2),
            "samples_sec": [round(t, 6) for t in times],
        }
        logger.info(
            "[client {} -> {}] {:20s} ({:6.2f} MB): median={:.4f}s (min={:.4f}s, max={:.4f}s, n={}) -> {:.1f} Mb/s",
            socket.gethostname(),
            host,
            name,
            n_bytes / 1e6,
            med,
            mn,
            mx,
            len(times),
            mbps,
        )
    return results


def run_transfer_benchmark(
    role: str,
    host: str,
    port: int,
    payload_bytes: int = 11181642 * 4,
    single_repeats: int = 25,
    burst_repeats: int = 10,
    warmups: int = 3,
    useful_bytes: int = 119100000,
    wasted_bytes: int = 149260000,
    out_path: str | Path | None = None,
    connected_sock: socket.socket | None = None,
) -> dict[str, object] | None:
    """Measure point-to-point TCP transfer durations for ResNet-18 FP32 payload sizes.

    Args:
        role: Benchmark role ('auto', 'server', or 'client').
        host: Server hostname or IPv4 address for the client to connect to.
        port: TCP listening port on the server.
        payload_bytes: Single-update payload size in bytes.
        single_repeats: Measured repeat count for single-update transfers.
        burst_repeats: Measured repeat count for multi-neighbor and useful/wasted bursts.
        warmups: Unmeasured warmup iterations before timing.
        useful_bytes: Model-poison useful-share payload size in bytes.
        wasted_bytes: Model-poison wasted-share payload size in bytes.
        out_path: Optional JSON output path written on the client.
        connected_sock: Optional pre-connected socket (used by offline socketpair tests).

    Returns:
        Benchmark report dictionary on the client, or None on the server.
    """
    if role == "auto":
        proc_id = int(os.environ.get("SLURM_PROCID", "0"))
        role = "server" if proc_id == 0 else "client"

    workloads: list[tuple[str, int, int, int]] = [
        ("single_update", payload_bytes, warmups, single_repeats),
        ("round_6_neighbors", payload_bytes * 6, min(warmups, 2), burst_repeats),
        ("model_poison_useful", useful_bytes, min(warmups, 2), burst_repeats),
        ("model_poison_wasted", wasted_bytes, min(warmups, 2), burst_repeats),
    ]

    if role == "server":
        if connected_sock is not None:
            _serve_transfer_workloads(connected_sock, workloads)
            return None
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.settimeout(90.0)
        srv.bind(("0.0.0.0", port))
        srv.listen(1)
        logger.info("[server {}] listening on 0.0.0.0:{}", socket.gethostname(), port)
        conn, addr = srv.accept()
        conn.settimeout(90.0)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        logger.info("[server {}] accepted connection from {}:{}", socket.gethostname(), addr[0], addr[1])
        try:
            _serve_transfer_workloads(conn, workloads)
        finally:
            conn.close()
            srv.close()
        return None

    if connected_sock is not None:
        results = _time_transfer_workloads(connected_sock, host, workloads)
    else:
        logger.info("[client {}] connecting to {}:{}", socket.gethostname(), host, port)
        sock: socket.socket | None = None
        for attempt in range(180):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(90.0)
            try:
                s.connect((host, port))
                sock = s
                break
            except OSError:
                s.close()
                if attempt == 179:
                    raise
                time.sleep(0.5)
        assert sock is not None
        try:
            results = _time_transfer_workloads(sock, host, workloads)
        finally:
            sock.close()

    report: dict[str, object] = {
        "client_link": probe_route_info(host),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "port": port,
        "workloads": results,
    }
    if out_path is not None:
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
