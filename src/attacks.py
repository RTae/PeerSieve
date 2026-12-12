from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from src.sketch import SketchConfig, compute_countsketch, transpose_countsketch

VALID_ATTACK_NAMES = (
    "none",
    "label_flip",
    "label_flip_all",
    "model_poison",
    "random_noise",
    "sketch_spoof",
    "adaptive_sketch_spoof",
    "alie",
)


@dataclass
class AttackConfig:
    """Attack settings matching TrustGraph-DFL Sections 3.2 and 5.1 plus adaptive PeerSieve attacks."""

    name: str = "none"
    poison_lambda: float = 10.0
    noise_sigma: float = 0.5
    alie_z: float = 1.5

    def validate(self) -> None:
        """Check that the configured attack name is supported.

        Returns:
            None.
        """
        valid = set(VALID_ATTACK_NAMES)
        if self.name not in valid:
            raise ValueError(f"Unknown attack {self.name!r}; expected one of {sorted(valid)}.")
        if self.alie_z < 0.0:
            raise ValueError(f"alie_z must be >= 0.0, got {self.alie_z}.")


def is_sketch_spoof_attack(attack_name: str) -> bool:
    """Check whether an attack advertises a benign sketch while sending a poisoned payload.

    Args:
        attack_name: Configured attack name.

    Returns:
        True for sketch_spoof or adaptive_sketch_spoof, False otherwise.
    """
    return attack_name in {"sketch_spoof", "adaptive_sketch_spoof"}


@torch.no_grad()
def spoof_sketch_vector(
    benign_prev_mean: torch.Tensor,
    benign_update_mean: torch.Tensor,
    delta_mode: str,
) -> torch.Tensor:
    """Construct the benign reference vector hashed into a spoofed outgoing sketch.

    Args:
        benign_prev_mean: Mean pre-SGD model vector across benign peers.
        benign_update_mean: Mean SGD update vector across benign peers.
        delta_mode: Active scoring anchor ('sender' or 'receiver').

    Returns:
        Benign vector to sketch as a forged advertisement for sketch_spoof.
    """
    if delta_mode == "receiver":
        return benign_prev_mean + benign_update_mean
    return benign_update_mean.clone()


@torch.no_grad()
def craft_nullspace_collision(
    benign_vec: torch.Tensor,
    poison_vec: torch.Tensor,
    sketch_cfg: SketchConfig,
    round_idx: int,
    round_seed: int | None = None,
    max_iters: int = 12,
    rel_tol: float = 1e-5,
) -> torch.Tensor:
    """Project (poison_vec - benign_vec) onto ker(S_t) via Conjugate Gradient so S_t(forged) == S_t(benign).

    Args:
        benign_vec: Benign target vector whose CountSketch the adversary wants to match.
        poison_vec: Desired poisoned vector before nullspace projection.
        sketch_cfg: Known CountSketch geometry and seed that the adversary solves against.
        round_idx: Zero-based round index.
        round_seed: Optional seed known to the adversary (deterministic cfg.seed when commit_reveal=False).
        max_iters: Maximum Conjugate Gradient iterations on (S_t S_t^T) y = S_t delta.
        rel_tol: Stopping tolerance on relative sketch residual.

    Returns:
        Forged 1D FP32 vector satisfying S_t(forged) ~= S_t(benign_vec) while preserving >97% of poison direction.
    """
    b_vec = benign_vec.detach().reshape(-1).float()
    p_vec = poison_vec.detach().reshape(-1).float().to(b_vec.device)
    n = int(b_vec.numel())
    if n == 0:
        return b_vec.clone()

    delta = p_vec - b_vec
    rhs = compute_countsketch(delta, sketch_cfg, round_idx, round_seed=round_seed)
    rhs_norm = float(torch.linalg.vector_norm(rhs).item())
    if rhs_norm == 0.0:
        return p_vec.clone()

    # Jacobi preconditioner inv_diag = 1 / diag(S_t S_t^T) = 1 / bucket_counts keeps CG well-conditioned.
    diag = torch.full_like(rhs, float(n) / float(sketch_cfg.width))
    inv_diag = 1.0 / torch.clamp(diag, min=1.0)
    y = torch.zeros_like(rhs)
    r = rhs.clone()
    z = inv_diag * r
    p = z.clone()
    rz_old = float((r * z).sum().item())
    for _ in range(max_iters):
        st_p = transpose_countsketch(p, n, sketch_cfg, round_idx, round_seed=round_seed)
        ap = compute_countsketch(st_p, sketch_cfg, round_idx, round_seed=round_seed)
        denom = float((p * ap).sum().item())
        if denom <= 1e-18:
            break
        alpha = rz_old / denom
        y.add_(p, alpha=alpha)
        r.add_(ap, alpha=-alpha)
        if float(torch.linalg.vector_norm(r).item()) / rhs_norm <= rel_tol:
            break
        z = inv_diag * r
        rz_new = float((r * z).sum().item())
        p = z + (rz_new / max(rz_old, 1e-18)) * p
        rz_old = rz_new

    correction = transpose_countsketch(y, n, sketch_cfg, round_idx, round_seed=round_seed)
    return b_vec + (delta - correction)


def label_flip_mode_for_attack(attack_name: str) -> str | None:
    """Map a label-flipping attack name to its label-remapping mode.

    Args:
        attack_name: Configured attack name.

    Returns:
        'pair_0_1', 'all_classes', or None if the attack does not flip labels.
    """
    if attack_name == "label_flip":
        return "pair_0_1"
    if attack_name == "label_flip_all":
        return "all_classes"
    return None


@torch.no_grad()
def apply_round_attack(
    attack_cfg: AttackConfig,
    byzantine_ids: set[int],
    benign_ids: list[int],
    prev_models: list[torch.Tensor],
    post_models: list[torch.Tensor],
    updates: list[torch.Tensor],
    generator: torch.Generator,
    sketch_cfg: SketchConfig | None = None,
    round_idx: int = 0,
    delta_mode: str = "receiver",
) -> None:
    """Overwrite Byzantine peers' post_models and updates in-place for round-level attacks.

    Args:
        attack_cfg: Attack configuration.
        byzantine_ids: Set of Byzantine peer IDs to overwrite.
        benign_ids: List of benign peer IDs used to form the reference mean.
        prev_models: Pre-SGD model vectors for all peers.
        post_models: Post-SGD model vectors modified in-place for Byzantine peers.
        updates: Per-peer update vectors modified in-place for Byzantine peers.
        generator: CPU random generator for Gaussian noise draws.
        sketch_cfg: Optional SketchConfig used by adaptive_sketch_spoof to solve against deterministic seeds.
        round_idx: Zero-based round index for adaptive_sketch_spoof.
        delta_mode: Scoring anchor ('sender' or 'receiver') for adaptive_sketch_spoof.

    Returns:
        None.
    """
    if not byzantine_ids or attack_cfg.name in {"none", "label_flip", "label_flip_all"}:
        return

    if not benign_ids:
        raise ValueError("Cannot craft Byzantine payloads with zero benign peers.")

    benign_prev_mean = torch.stack([prev_models[i] for i in benign_ids], dim=0).mean(dim=0)

    if attack_cfg.name in {"model_poison", "sketch_spoof"}:
        benign_update_mean = torch.stack([updates[i] for i in benign_ids], dim=0).mean(dim=0)
        mal_update = -attack_cfg.poison_lambda * benign_update_mean
        mal_post = benign_prev_mean + mal_update
        for m in sorted(byzantine_ids):
            updates[m] = mal_update.clone()
            post_models[m] = mal_post.clone()
        return

    if attack_cfg.name == "adaptive_sketch_spoof":
        benign_update_mean = torch.stack([updates[i] for i in benign_ids], dim=0).mean(dim=0)
        raw_mal_update = -attack_cfg.poison_lambda * benign_update_mean
        raw_mal_post = benign_prev_mean + raw_mal_update
        if sketch_cfg is not None and sketch_cfg.enabled:
            # Adversary solves against the deterministic pre-reveal seed cfg.seed.
            # When commit_reveal=False this matches the actual round seed and defeats verification;
            # when commit_reveal=True the revealed seed is unknown at commit time so collision fails.
            if delta_mode == "receiver":
                benign_post = benign_prev_mean + benign_update_mean
                forged_post = craft_nullspace_collision(
                    benign_vec=benign_post,
                    poison_vec=raw_mal_post,
                    sketch_cfg=sketch_cfg,
                    round_idx=round_idx,
                    round_seed=sketch_cfg.seed,
                )
                mal_post = forged_post
                mal_update = forged_post - benign_prev_mean
            else:
                forged_upd = craft_nullspace_collision(
                    benign_vec=benign_update_mean,
                    poison_vec=raw_mal_update,
                    sketch_cfg=sketch_cfg,
                    round_idx=round_idx,
                    round_seed=sketch_cfg.seed,
                )
                mal_update = forged_upd
                mal_post = benign_prev_mean + forged_upd
        else:
            mal_update = raw_mal_update
            mal_post = raw_mal_post
        for m in sorted(byzantine_ids):
            updates[m] = mal_update.clone()
            post_models[m] = mal_post.clone()
        return

    if attack_cfg.name == "alie":
        benign_updates = torch.stack([updates[i] for i in benign_ids], dim=0)
        mu = benign_updates.mean(dim=0)
        if len(benign_ids) >= 2:
            sigma = benign_updates.std(dim=0, unbiased=False)
            mal_update = mu - attack_cfg.alie_z * sigma
        else:
            mal_update = -attack_cfg.alie_z * mu
        mal_post = benign_prev_mean + mal_update
        for m in sorted(byzantine_ids):
            updates[m] = mal_update.clone()
            post_models[m] = mal_post.clone()
        return

    if attack_cfg.name == "random_noise":
        dim = benign_prev_mean.shape
        device = benign_prev_mean.device
        dtype = benign_prev_mean.dtype
        for m in sorted(byzantine_ids):
            noise = torch.randn(dim, generator=generator, device="cpu", dtype=dtype).to(device)
            noise.mul_(attack_cfg.noise_sigma)
            updates[m] = noise
            post_models[m] = benign_prev_mean + noise
        return

    raise ValueError(f"Unhandled attack name: {attack_cfg.name!r}")
