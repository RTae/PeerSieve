from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class AttackConfig:
    """Attack settings matching TrustGraph-DFL Sections 3.2 and 5.1."""

    name: str = "none"  # One of none, label_flip, label_flip_all, model_poison, random_noise, or sketch_spoof.
    poison_lambda: float = 10.0
    noise_sigma: float = 0.5

    def validate(self) -> None:
        """Check that the configured attack name is supported.

        Returns:
            None.
        """
        valid = {"none", "label_flip", "label_flip_all", "model_poison", "random_noise", "sketch_spoof"}
        if self.name not in valid:
            raise ValueError(f"Unknown attack {self.name!r}; expected one of {sorted(valid)}.")


def is_data_poisoning_attack(attack_name: str) -> bool:
    """Check whether an attack modifies local training labels instead of model updates.

    Args:
        attack_name: Configured attack name.

    Returns:
        True for label-flipping attacks, False otherwise.
    """
    return attack_name in {"label_flip", "label_flip_all"}


def is_sketch_spoof_attack(attack_name: str) -> bool:
    """Check whether an attack sends a benign sketch followed by a poisoned payload.

    Args:
        attack_name: Configured attack name.

    Returns:
        True for sketch_spoof, False otherwise.
    """
    return attack_name == "sketch_spoof"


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
) -> None:
    """Overwrite Byzantine peers' post_models and updates in-place for round-level attacks.

    Args:
        attack_cfg: Attack configuration (model_poison, sketch_spoof, or random_noise).
        byzantine_ids: Set of Byzantine peer IDs to overwrite.
        benign_ids: List of benign peer IDs used to form the reference mean.
        prev_models: Pre-SGD model vectors for all peers.
        post_models: Post-SGD model vectors modified in-place for Byzantine peers.
        updates: Per-peer update vectors modified in-place for Byzantine peers.
        generator: CPU random generator for Gaussian noise draws.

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
