from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
import struct
import threading

import numpy as np
import torch

MERSENNE_PRIME: int = (1 << 31) - 1
COMMIT_BYTES: int = 32
NONCE_BYTES: int = 32
_INT32_AVALANCHE_MUL: int = 0x27D4EB2D  # 668265261: odd Murmur3/xxHash32 mixer fitting positive signed int32.

_HASH_PLAN_CACHE: OrderedDict[tuple[int, int, int, int, int, str, int, bool], tuple[torch.Tensor, torch.Tensor]] = (
    OrderedDict()
)
_HASH_CACHE_LOCK = threading.Lock()


@dataclass
class SketchConfig:
    """Configuration for pre-transfer CountSketch screening, commit-reveal, and quarantine."""

    enabled: bool = False
    rows: int = 5
    width: int = 16384
    margin: float = 0.0
    verify: bool = True
    verify_tol: float = 1e-3
    reciprocal: bool = True
    quarantine_rounds: int = 10
    quarantine_streak: int = 4
    seed: int = 0
    chunk_size: int = 2_097_152
    commit_reveal: bool = False
    adaptive_margin_z: float = 0.0
    skip_quarantined_sketches: bool = False
    escalate_cosine_quarantine: bool = False
    shadow_probation_check: bool = False
    fast_hash: bool = True

    def validate(self) -> None:
        """Check that all CountSketch configuration fields have valid values.

        Returns:
            None.
        """
        if self.rows < 1:
            raise ValueError(f"sketch rows must be >= 1, got {self.rows}.")
        if self.width < 16 or (self.width & (self.width - 1)) != 0:
            raise ValueError(f"sketch width must be a power of 2 >= 16, got {self.width}.")
        if self.margin < 0.0:
            raise ValueError(f"sketch margin must be >= 0.0, got {self.margin}.")
        if self.verify_tol < 0.0:
            raise ValueError(f"sketch verify_tol must be >= 0.0, got {self.verify_tol}.")
        if self.quarantine_rounds < 0:
            raise ValueError(f"sketch quarantine_rounds must be >= 0, got {self.quarantine_rounds}.")
        if self.quarantine_streak < 0:
            raise ValueError(f"sketch quarantine_streak must be >= 0, got {self.quarantine_streak}.")
        if self.chunk_size < 1:
            raise ValueError(f"sketch chunk_size must be >= 1, got {self.chunk_size}.")
        if self.adaptive_margin_z < 0.0:
            raise ValueError(f"sketch adaptive_margin_z must be >= 0.0, got {self.adaptive_margin_z}.")

    @property
    def sketch_elems(self) -> int:
        """Return total number of FP32 scalars in one sketch table.

        Returns:
            Product of rows and width.
        """
        return self.rows * self.width

    @property
    def sketch_bytes(self) -> int:
        """Return serialized wire size in bytes of one FP32 sketch table.

        Returns:
            Byte size equal to 4 * rows * width.
        """
        return self.rows * self.width * 4


def clear_sketch_cache() -> None:
    """Clear all cached per-round CountSketch hash-plan tensors.

    Returns:
        None.
    """
    with _HASH_CACHE_LOCK:
        _HASH_PLAN_CACHE.clear()


def _mersenne_mod(x: torch.Tensor) -> torch.Tensor:
    """Compute x mod (2^31 - 1) using bitshifts without 64-bit integer division.

    Args:
        x: Non-negative int64 tensor with entries strictly below 2^62.

    Returns:
        Int64 tensor containing exact values x % MERSENNE_PRIME in [0, MERSENNE_PRIME).
    """
    t = (x >> 31) + (x & MERSENNE_PRIME)
    t = (t >> 31) + (t & MERSENNE_PRIME)
    return torch.where(t >= MERSENNE_PRIME, t - MERSENNE_PRIME, t)


def make_round_hash_params(rows: int, base_seed: int, round_idx: int) -> list[tuple[int, int, int, int]]:
    """Generate deterministic Carter-Wegman hash parameters for one communication round.

    Args:
        rows: Number of independent sketch rows.
        base_seed: Base integer seed shared across all peers.
        round_idx: Zero-based communication round index used as salt.

    Returns:
        List of (a, b, sa, sb) tuples modulo MERSENNE_PRIME, one per row.
    """
    seq = np.random.SeedSequence(
        [base_seed & 0xFFFFFFFF, (base_seed >> 32) & 0xFFFFFFFF, round_idx & 0xFFFFFFFF]
    )
    rng = np.random.default_rng(seq)
    params: list[tuple[int, int, int, int]] = []
    for _ in range(rows):
        a = int(rng.integers(1, MERSENNE_PRIME))
        b = int(rng.integers(0, MERSENNE_PRIME))
        sa = int(rng.integers(1, MERSENNE_PRIME))
        sb = int(rng.integers(0, MERSENNE_PRIME))
        params.append((a, b, sa, sb))
    return params


def make_fast_hash_params(rows: int, base_seed: int, round_idx: int) -> list[tuple[int, int]]:
    """Generate 32-bit Dietzfelbinger multiply-shift hash parameters for one round.

    Args:
        rows: Number of independent sketch rows.
        base_seed: Base or commit-revealed round integer seed.
        round_idx: Zero-based communication round index used as salt.

    Returns:
        List of (a_odd, b) 32-bit integer pairs, one per row.
    """
    seq = np.random.SeedSequence(
        [base_seed & 0xFFFFFFFF, (base_seed >> 32) & 0xFFFFFFFF, round_idx & 0xFFFFFFFF, 0x517CC1B7]
    )
    rng = np.random.default_rng(seq)
    params: list[tuple[int, int]] = []
    for _ in range(rows):
        # Odd multiplier a in [1, 2^31 - 1] and offset b in [0, 2^31 - 1] fit in signed int32.
        a = int(rng.integers(0, 1 << 30)) * 2 + 1
        b = int(rng.integers(0, 1 << 31))
        params.append((a, b))
    return params


def make_round_nonce(base_seed: int, peer_id: int, round_idx: int) -> bytes:
    """Derive a deterministic 32-byte per-peer round nonce for reproducible commit-reveal runs.

    Args:
        base_seed: Experiment or sketch base seed.
        peer_id: Sender peer ID.
        round_idx: Zero-based round index.

    Returns:
        32-byte digest used as this peer's random nonce for commit-then-reveal.
    """
    h = hashlib.sha256()
    h.update(b"peersieve-v2-nonce")
    h.update(struct.pack("!QII", base_seed & 0xFFFFFFFFFFFFFFFF, peer_id, round_idx))
    return h.digest()


def compute_payload_commitment(
    tensor: torch.Tensor,
    nonce: bytes,
    round_idx: int,
    sender_id: int,
) -> bytes:
    """Compute a 32-byte SHA-256 commitment binding a payload or wire buffer before seed reveal.

    Args:
        tensor: Outgoing FP32 model/update tensor or packed uint8 compressed wire buffer.
        nonce: 32-byte sender nonce revealed only after all commitments are exchanged.
        round_idx: Zero-based communication round index.
        sender_id: Sender peer ID.

    Returns:
        32-byte SHA-256 commitment digest.
    """
    if len(nonce) != NONCE_BYTES:
        raise ValueError(f"Expected {NONCE_BYTES}-byte nonce, got {len(nonce)} bytes.")
    raw_t = tensor.detach().contiguous()
    if raw_t.dtype != torch.uint8:
        raw_t = raw_t.float()
    raw_bytes = raw_t.cpu().view(torch.uint8).numpy().tobytes()
    h = hashlib.sha256()
    h.update(b"peersieve-v2-commit")
    h.update(struct.pack("!II", round_idx, sender_id))
    h.update(nonce)
    h.update(raw_bytes)
    return h.digest()


def verify_payload_commitment(
    tensor: torch.Tensor,
    nonce: bytes,
    expected_commit: bytes,
    round_idx: int,
    sender_id: int,
) -> bool:
    """Verify that a received payload or wire buffer matches its pre-reveal SHA-256 commitment.

    Args:
        tensor: Received FP32 payload tensor or packed uint8 wire buffer.
        nonce: Revealed 32-byte sender nonce.
        expected_commit: 32-byte commitment received in Stage 0 before seed reveal.
        round_idx: Zero-based communication round index.
        sender_id: Sender peer ID.

    Returns:
        True if the SHA-256 commitment matches exactly, False otherwise.
    """
    if len(nonce) != NONCE_BYTES or len(expected_commit) != COMMIT_BYTES:
        return False
    actual = compute_payload_commitment(tensor, nonce, round_idx, sender_id)
    return actual == expected_commit


def derive_revealed_round_seed(base_seed: int, round_idx: int, revealed_nonces: dict[int, bytes]) -> int:
    """Derive a 64-bit round CountSketch hash seed from all revealed peer nonces.

    Args:
        base_seed: Base CountSketch seed.
        round_idx: Zero-based round index.
        revealed_nonces: Map from peer ID to revealed 32-byte nonce.

    Returns:
        Unsigned 64-bit integer seed unpredictable before commitments lock in.
    """
    h = hashlib.sha256()
    h.update(b"peersieve-v2-round-seed")
    h.update(struct.pack("!QI", base_seed & 0xFFFFFFFFFFFFFFFF, round_idx))
    for pid in sorted(revealed_nonces):
        h.update(struct.pack("!I", pid))
        h.update(revealed_nonces[pid])
    return int.from_bytes(h.digest()[:8], "big")


@torch.no_grad()
def _get_round_hash_plan(
    n: int,
    rows: int,
    width: int,
    seed: int,
    round_idx: int,
    device: torch.device,
    chunk_size: int,
    fast_hash: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (buckets, signs) hash tables for one round and tensor length.

    Args:
        n: Number of flattened parameter scalars.
        rows: Number of independent CountSketch rows.
        width: Power-of-two number of buckets per row.
        seed: Base or revealed round CountSketch seed.
        round_idx: Zero-based round index.
        device: Target compute device for cached index/sign tensors.
        chunk_size: Chunk size used while building tables to bound peak temporary memory.
        fast_hash: Use fast int32 multiply-shift single-hash when True; Carter-Wegman when False.

    Returns:
        Tuple of (buckets, signs) of shape (rows, n). When fast_hash=True, buckets stores
        flat int32 indices r * width + bucket ready for index_add_ without int64 casts.
    """
    key = (n, rows, width, seed, round_idx, str(device), chunk_size, fast_hash)
    with _HASH_CACHE_LOCK:
        cached = _HASH_PLAN_CACHE.get(key)
        if cached is not None:
            _HASH_PLAN_CACHE.move_to_end(key)
            return cached

        mask = width - 1
        if fast_hash:
            k_bits = int(math.log2(width))
            shift_b = 31 - k_bits
            shift_s = shift_b - 1
            buckets = torch.empty((rows, n), dtype=torch.int32, device=device)
            signs = torch.empty((rows, n), dtype=torch.int8, device=device)
            params_fast = make_fast_hash_params(rows, seed, round_idx)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                idx = torch.arange(start, end, dtype=torch.int32, device=device)
                for r, (a, b) in enumerate(params_fast):
                    h = idx.mul(a).add_(b)
                    # Mix sequential indices with a pure-int32 avalanche pass to eliminate lattice gaps.
                    h.bitwise_xor_(h >> 16)
                    h.mul_(_INT32_AVALANCHE_MUL)
                    h.bitwise_xor_(h >> 15)
                    buckets[r, start:end] = ((h >> shift_b) & mask).add_(r * width)
                    signs[r, start:end] = (((h >> shift_s) & 1).mul_(2).sub_(1)).to(torch.int8)
        else:
            bucket_dtype = torch.int16 if width <= 32768 else torch.int32
            buckets = torch.empty((rows, n), dtype=bucket_dtype, device=device)
            signs = torch.empty((rows, n), dtype=torch.int8, device=device)
            params = make_round_hash_params(rows, seed, round_idx)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                idx = torch.arange(start, end, dtype=torch.int64, device=device)
                for r, (a, b, sa, sb) in enumerate(params):
                    buckets[r, start:end] = (_mersenne_mod(idx * a + b) & mask).to(bucket_dtype)
                    signs[r, start:end] = (((_mersenne_mod(idx * sa + sb) & 1) * 2) - 1).to(torch.int8)

        plan = (buckets, signs)
        max_entries = 1 if n * rows > 1_000_000 else 2
        _HASH_PLAN_CACHE[key] = plan
        while len(_HASH_PLAN_CACHE) > max_entries:
            _HASH_PLAN_CACHE.popitem(last=False)
        return plan


@torch.no_grad()
def compute_countsketch(
    vec: torch.Tensor,
    cfg: SketchConfig,
    round_idx: int,
    round_seed: int | None = None,
) -> torch.Tensor:
    """Project a 1D tensor into a (rows, width) FP32 CountSketch table in chunks.

    Args:
        vec: Input parameter, update, or gradient tensor on CPU or CUDA.
        cfg: Validated SketchConfig controlling table dimensions and chunking.
        round_idx: Zero-based round index for salted hashing.
        round_seed: Optional revealed round seed overriding cfg.seed.

    Returns:
        FP32 tensor of shape (cfg.rows, cfg.width) on the same device as vec.
    """
    flat = vec.detach().reshape(-1)
    n = int(flat.numel())
    if n == 0:
        return torch.zeros((cfg.rows, cfg.width), dtype=torch.float32, device=flat.device)

    eff_seed = cfg.seed if round_seed is None else round_seed
    buckets, signs = _get_round_hash_plan(
        n=n,
        rows=cfg.rows,
        width=cfg.width,
        seed=eff_seed,
        round_idx=round_idx,
        device=flat.device,
        chunk_size=cfg.chunk_size,
        fast_hash=cfg.fast_hash,
    )
    if cfg.fast_hash:
        out_flat = torch.zeros(cfg.rows * cfg.width, dtype=torch.float32, device=flat.device)
        for start in range(0, n, cfg.chunk_size):
            end = min(start + cfg.chunk_size, n)
            chunk = flat[start:end].float()
            for r in range(cfg.rows):
                out_flat.index_add_(0, buckets[r, start:end], chunk * signs[r, start:end])
        return out_flat.view(cfg.rows, cfg.width)

    out = torch.zeros((cfg.rows, cfg.width), dtype=torch.float32, device=flat.device)
    for start in range(0, n, cfg.chunk_size):
        end = min(start + cfg.chunk_size, n)
        chunk = flat[start:end].float()
        for r in range(cfg.rows):
            out[r].scatter_add_(
                0,
                buckets[r, start:end].to(torch.int64),
                chunk * signs[r, start:end].to(torch.float32),
            )
    return out


@torch.no_grad()
def compute_countsketch_batch(
    vecs: list[torch.Tensor],
    cfg: SketchConfig,
    round_idx: int,
    round_seed: int | None = None,
) -> list[torch.Tensor]:
    """Project multiple equal-length 1D tensors in a single pass over the cached hash plan.

    Args:
        vecs: Non-empty list of equal-length 1D tensors on the same device.
        cfg: Validated SketchConfig controlling table dimensions and chunking.
        round_idx: Zero-based round index for salted hashing.
        round_seed: Optional revealed round seed overriding cfg.seed.

    Returns:
        List of (rows, width) FP32 CountSketch tensors matching the input order.
    """
    if not vecs:
        return []
    if len(vecs) == 1:
        return [compute_countsketch(vecs[0], cfg, round_idx, round_seed=round_seed)]

    flats = [v.detach().reshape(-1) for v in vecs]
    n = int(flats[0].numel())
    device = flats[0].device
    if n == 0:
        return [torch.zeros((cfg.rows, cfg.width), dtype=torch.float32, device=device) for _ in flats]

    eff_seed = cfg.seed if round_seed is None else round_seed
    buckets, signs = _get_round_hash_plan(
        n=n,
        rows=cfg.rows,
        width=cfg.width,
        seed=eff_seed,
        round_idx=round_idx,
        device=device,
        chunk_size=cfg.chunk_size,
        fast_hash=cfg.fast_hash,
    )
    k = len(flats)
    if cfg.fast_hash:
        outs = [torch.zeros(cfg.rows * cfg.width, dtype=torch.float32, device=device) for _ in range(k)]
        for start in range(0, n, cfg.chunk_size):
            end = min(start + cfg.chunk_size, n)
            chunks = [f[start:end].float() for f in flats]
            for r in range(cfg.rows):
                b_rc = buckets[r, start:end]
                s_rc = signs[r, start:end]
                for idx_v in range(k):
                    outs[idx_v].index_add_(0, b_rc, chunks[idx_v] * s_rc)
        return [o.view(cfg.rows, cfg.width) for o in outs]

    return [compute_countsketch(v, cfg, round_idx, round_seed=round_seed) for v in vecs]


@torch.no_grad()
def transpose_countsketch(
    sketch: torch.Tensor,
    n: int,
    cfg: SketchConfig,
    round_idx: int,
    round_seed: int | None = None,
) -> torch.Tensor:
    """Apply the exact linear adjoint S_t^T mapping a (rows, width) sketch back to length n.

    Args:
        sketch: FP32 tensor of shape (cfg.rows, cfg.width).
        n: Target 1D parameter vector length.
        cfg: Validated SketchConfig matching the forward sketch.
        round_idx: Zero-based round index matching the forward sketch.
        round_seed: Optional revealed round seed overriding cfg.seed.

    Returns:
        1D FP32 tensor of length n equal to S_t^T sketch.
    """
    sk = sketch.detach().float()
    if n == 0:
        return torch.empty(0, dtype=torch.float32, device=sk.device)

    eff_seed = cfg.seed if round_seed is None else round_seed
    buckets, signs = _get_round_hash_plan(
        n=n,
        rows=cfg.rows,
        width=cfg.width,
        seed=eff_seed,
        round_idx=round_idx,
        device=sk.device,
        chunk_size=cfg.chunk_size,
        fast_hash=cfg.fast_hash,
    )
    out = torch.zeros(n, dtype=torch.float32, device=sk.device)
    if cfg.fast_hash:
        sk_flat = sk.reshape(-1)
        for start in range(0, n, cfg.chunk_size):
            end = min(start + cfg.chunk_size, n)
            acc = torch.zeros(end - start, dtype=torch.float32, device=sk.device)
            for r in range(cfg.rows):
                acc.add_(sk_flat[buckets[r, start:end]] * signs[r, start:end])
            out[start:end] = acc
        return out

    for start in range(0, n, cfg.chunk_size):
        end = min(start + cfg.chunk_size, n)
        acc = torch.zeros(end - start, dtype=torch.float32, device=sk.device)
        for r in range(cfg.rows):
            acc.add_(sk[r, buckets[r, start:end].to(torch.int64)] * signs[r, start:end])
        out[start:end] = acc
    return out


@torch.no_grad()
def estimate_cosine_and_spread(sketch_a: torch.Tensor, sketch_b: torch.Tensor) -> tuple[float, float]:
    """Estimate cosine similarity and robust row-wise IQR spread from two CountSketch tables.

    Args:
        sketch_a: First CountSketch table of shape (rows, width).
        sketch_b: Second CountSketch table of shape (rows, width).

    Returns:
        Tuple of (median_cosine in [-1, 1], row_iqr >= 0.0).
    """
    sa = sketch_a.detach().float()
    sb = sketch_b.detach().float().to(sa.device)
    dots = (sa * sb).sum(dim=1)
    na = (sa * sa).sum(dim=1).sqrt()
    nb = (sb * sb).sum(dim=1).sqrt()
    denom = na * nb
    valid = denom > 0.0
    cos = torch.where(valid, dots / torch.clamp(denom, min=1e-12), torch.zeros_like(dots)).clamp(-1.0, 1.0)
    sorted_cos, _ = torch.sort(cos)
    rows = int(sorted_cos.numel())
    if rows == 0:
        return 0.0, 0.0
    med = float(sorted_cos[rows // 2].item()) if (rows % 2 == 1) else float(
        0.5 * (sorted_cos[rows // 2 - 1] + sorted_cos[rows // 2]).item()
    )
    if rows < 3:
        return med, 0.0
    lo_idx = rows // 4
    hi_idx = rows - 1 - lo_idx
    iqr = max(0.0, float((sorted_cos[hi_idx] - sorted_cos[lo_idx]).item()))
    return med, iqr


@torch.no_grad()
def estimate_cosine_from_sketches(sketch_a: torch.Tensor, sketch_b: torch.Tensor) -> float:
    """Estimate cosine similarity from two CountSketch tables using row-wise medians.

    Args:
        sketch_a: First CountSketch table of shape (rows, width).
        sketch_b: Second CountSketch table of shape (rows, width).

    Returns:
        Median row-wise cosine similarity clamped to [-1.0, 1.0].
    """
    med, _ = estimate_cosine_and_spread(sketch_a, sketch_b)
    return med


@torch.no_grad()
def verify_sketch_match(
    received_vec: torch.Tensor,
    advertised_sketch: torch.Tensor,
    cfg: SketchConfig,
    round_idx: int,
    self_prev_sketch: torch.Tensor | None = None,
    round_seed: int | None = None,
    quant_rms_bound: float = 0.0,
) -> tuple[bool, float]:
    """Verify that a received full payload matches the sender's advertised CountSketch.

    Args:
        received_vec: Downloaded full vector (post_model in rxdelta mode, update in sender mode).
        advertised_sketch: CountSketch table received earlier during screening.
        cfg: SketchConfig defining hash geometry and relative-error tolerance.
        round_idx: Zero-based round index matching the advertised sketch.
        self_prev_sketch: Optional receiver anchor sketch subtracted before norm comparison in rxdelta mode.
        round_seed: Optional revealed round seed overriding cfg.seed.
        quant_rms_bound: Optional analytical Frobenius-norm error bound from 4-bit block scales.

    Returns:
        Tuple of (is_valid, relative_l2_error).
    """
    act = compute_countsketch(received_vec, cfg, round_idx, round_seed=round_seed)
    adv = advertised_sketch.detach().float().to(act.device)
    diff_norm = float(torch.linalg.vector_norm(act - adv).item())
    if self_prev_sketch is not None:
        anchor = self_prev_sketch.detach().float().to(act.device)
        act = act - anchor
        adv = adv - anchor
    norm_act = float(torch.linalg.vector_norm(act).item())
    norm_adv = float(torch.linalg.vector_norm(adv).item())
    if norm_act == 0.0 and norm_adv == 0.0 and diff_norm == 0.0:
        return True, 0.0
    denom = max(norm_act, norm_adv, 1e-12)
    rel_err = diff_norm / denom
    max_diff = max(cfg.verify_tol * denom, quant_rms_bound)
    return diff_norm <= max_diff, rel_err


@torch.no_grad()
def screen_neighbor_sketches(
    neighbor_ids: list[int],
    neighbor_sketches: dict[int, torch.Tensor],
    ref_sketch: torch.Tensor,
    score_threshold: float,
    cfg: SketchConfig,
    self_prev_sketch: torch.Tensor | None = None,
) -> tuple[dict[int, bool], dict[int, float]]:
    """Decide which neighbor payloads to request using estimated CountSketch cosine scores.

    Args:
        neighbor_ids: Neighbor peer IDs to evaluate.
        neighbor_sketches: Map from neighbor ID to received CountSketch table.
        ref_sketch: Receiver's validation reference CountSketch.
        score_threshold: Exact TrustGraph cosine threshold tau.
        cfg: SketchConfig supplying static and optional row-IQR adaptive screening margin.
        self_prev_sketch: Receiver's pre-SGD model sketch when using receiver-anchored scoring.

    Returns:
        Tuple of (request_map {neighbor_id: bool}, est_scores {neighbor_id: float}).
    """
    cutoff = score_threshold - cfg.margin
    request_map: dict[int, bool] = {}
    est_scores: dict[int, float] = {}
    for j in neighbor_ids:
        cand = (neighbor_sketches[j] - self_prev_sketch) if self_prev_sketch is not None else neighbor_sketches[j]
        est, spread = estimate_cosine_and_spread(cand, ref_sketch)
        est_scores[j] = est
        effective_est = est + cfg.adaptive_margin_z * spread
        request_map[j] = effective_est > cutoff
    return request_map, est_scores
