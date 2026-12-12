from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading

import numpy as np
import torch

MERSENNE_PRIME: int = (1 << 31) - 1

_HASH_PLAN_CACHE: OrderedDict[tuple[int, int, int, int, int, str, int], tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
_HASH_CACHE_LOCK = threading.Lock()


@dataclass
class SketchConfig:
    """Configuration for pre-transfer CountSketch screening and verification."""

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
    seq = np.random.SeedSequence([base_seed & 0xFFFFFFFF, round_idx & 0xFFFFFFFF])
    rng = np.random.default_rng(seq)
    params: list[tuple[int, int, int, int]] = []
    for _ in range(rows):
        a = int(rng.integers(1, MERSENNE_PRIME))
        b = int(rng.integers(0, MERSENNE_PRIME))
        sa = int(rng.integers(1, MERSENNE_PRIME))
        sb = int(rng.integers(0, MERSENNE_PRIME))
        params.append((a, b, sa, sb))
    return params


@torch.no_grad()
def _get_round_hash_plan(
    n: int,
    rows: int,
    width: int,
    seed: int,
    round_idx: int,
    device: torch.device,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (buckets, signs) hash tables for one round and tensor length.

    Args:
        n: Number of flattened parameter scalars.
        rows: Number of independent CountSketch rows.
        width: Power-of-two number of buckets per row.
        seed: Base CountSketch seed.
        round_idx: Zero-based round index.
        device: Target compute device for cached index/sign tensors.
        chunk_size: Chunk size used while building tables to bound int64 peak memory.

    Returns:
        Tuple of (buckets, signs) of shape (rows, n) with compact integer dtypes.
    """
    key = (n, rows, width, seed, round_idx, str(device), chunk_size)
    with _HASH_CACHE_LOCK:
        cached = _HASH_PLAN_CACHE.get(key)
        if cached is not None:
            _HASH_PLAN_CACHE.move_to_end(key)
            return cached

        bucket_dtype = torch.int16 if width <= 32768 else torch.int32
        buckets = torch.empty((rows, n), dtype=bucket_dtype, device=device)
        signs = torch.empty((rows, n), dtype=torch.int8, device=device)
        params = make_round_hash_params(rows, seed, round_idx)
        mask = width - 1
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
def compute_countsketch(vec: torch.Tensor, cfg: SketchConfig, round_idx: int) -> torch.Tensor:
    """Project a 1D tensor into a (rows, width) FP32 CountSketch table in chunks.

    Args:
        vec: Input parameter, update, or gradient tensor on CPU or CUDA.
        cfg: Validated SketchConfig controlling table dimensions and chunking.
        round_idx: Zero-based round index for salted hashing.

    Returns:
        FP32 tensor of shape (cfg.rows, cfg.width) on the same device as vec.
    """
    flat = vec.detach().reshape(-1)
    n = int(flat.numel())
    out = torch.zeros((cfg.rows, cfg.width), dtype=torch.float32, device=flat.device)
    if n == 0:
        return out

    buckets, signs = _get_round_hash_plan(
        n=n,
        rows=cfg.rows,
        width=cfg.width,
        seed=cfg.seed,
        round_idx=round_idx,
        device=flat.device,
        chunk_size=cfg.chunk_size,
    )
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
def estimate_cosine_from_sketches(sketch_a: torch.Tensor, sketch_b: torch.Tensor) -> float:
    """Estimate cosine similarity from two CountSketch tables using row-wise medians.

    Args:
        sketch_a: First CountSketch table of shape (rows, width).
        sketch_b: Second CountSketch table of shape (rows, width).

    Returns:
        Median row-wise cosine similarity clamped to [-1.0, 1.0].
    """
    sa = sketch_a.detach().float()
    sb = sketch_b.detach().float().to(sa.device)
    dots = (sa * sb).sum(dim=1)
    na = (sa * sa).sum(dim=1).sqrt()
    nb = (sb * sb).sum(dim=1).sqrt()
    denom = na * nb
    valid = denom > 0.0
    cos = torch.where(valid, dots / torch.clamp(denom, min=1e-12), torch.zeros_like(dots))
    return float(torch.median(cos).clamp(-1.0, 1.0).item())


@torch.no_grad()
def verify_sketch_match(
    received_vec: torch.Tensor,
    advertised_sketch: torch.Tensor,
    cfg: SketchConfig,
    round_idx: int,
    self_prev_sketch: torch.Tensor | None = None,
) -> tuple[bool, float]:
    """Verify that a received full payload matches the sender's advertised CountSketch.

    Args:
        received_vec: Downloaded full vector (post_model in rxdelta mode, update in sender mode).
        advertised_sketch: CountSketch table received earlier during screening.
        cfg: SketchConfig defining hash geometry and relative-error tolerance.
        round_idx: Zero-based round index matching the advertised sketch.
        self_prev_sketch: Optional receiver anchor sketch subtracted before norm comparison in rxdelta mode.

    Returns:
        Tuple of (is_valid, relative_l2_error).
    """
    act = compute_countsketch(received_vec, cfg, round_idx)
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
    return rel_err <= cfg.verify_tol, rel_err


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
        cfg: SketchConfig supplying screening margin.
        self_prev_sketch: Receiver's pre-SGD model sketch when using receiver-anchored scoring.

    Returns:
        Tuple of (request_map {neighbor_id: bool}, est_scores {neighbor_id: float}).
    """
    cutoff = score_threshold - cfg.margin
    request_map: dict[int, bool] = {}
    est_scores: dict[int, float] = {}
    for j in neighbor_ids:
        cand = (neighbor_sketches[j] - self_prev_sketch) if self_prev_sketch is not None else neighbor_sketches[j]
        est = estimate_cosine_from_sketches(cand, ref_sketch)
        est_scores[j] = est
        request_map[j] = est > cutoff
    return request_map, est_scores
