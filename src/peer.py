from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time

import torch
import torch.nn as nn

from src.aggregators import AggregationResult, AggregatorConfig, _cosine_similarity, aggregate_trustgraph
from src.attacks import AttackConfig, craft_nullspace_collision
from src.models import (
    compute_validation_gradient,
    evaluate_accuracy,
    model_to_vector,
    train_local_epoch,
    vector_to_model,
)
from src.quant import (
    ParamLayout,
    QuantConfig,
    build_param_layout,
    compress_vector,
    decompress_vector,
    dequantize_unpack_4bit,
    quantize_pack_4bit,
)
from src.sketch import (
    SketchConfig,
    compute_countsketch,
    compute_countsketch_batch,
    screen_neighbor_sketches,
    verify_payload_commitment,
    verify_sketch_match,
)


def sync_device(device: torch.device) -> None:
    """Block until pending CUDA kernels finish on device.

    Args:
        device: Torch device to synchronize when using CUDA.

    Returns:
        None.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class PeerPayload:
    """Update message exchanged between neighboring peers in one DFL round."""

    sender_id: int
    post_model: torch.Tensor
    update: torch.Tensor

    def payload_bytes(self) -> int:
        """Return the byte size of one model parameter vector in this payload.

        Returns:
            Number of bytes occupied by post_model.
        """
        return int(self.post_model.numel()) * self.post_model.element_size()


@dataclass
class LocalStepResult:
    """Outputs and synchronized timings of one peer's local training step."""

    prev_model: torch.Tensor
    post_model: torch.Tensor
    update: torch.Tensor
    val_grad: torch.Tensor | None
    train_sec: float
    val_grad_sec: float


class PeerNode:
    """Decentralized FL peer holding local data, model weights, and neighbor IDs."""

    def __init__(
        self,
        peer_id: int,
        neighbors: list[int],
        is_byzantine: bool,
        model: nn.Module,
        init_vec: torch.Tensor,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
        device: torch.device,
    ) -> None:
        """Initialize a peer with its local shards, graph neighbors, and initial weights.

        Args:
            peer_id: Unique integer rank of this peer.
            neighbors: List of adjacent peer IDs in the communication graph.
            is_byzantine: Whether this peer behaves maliciously.
            model: PyTorch module instance used for training, validation, and evaluation.
            init_vec: Initial 1D parameter vector copied onto device.
            x_train: Local training images on device.
            y_train: Local training labels on device.
            x_val: Local validation images on device.
            y_val: Local validation labels on device.
            device: Compute device assigned to this peer.

        Returns:
            None.
        """
        self.peer_id = peer_id
        self.neighbors = list(neighbors)
        self.is_byzantine = is_byzantine
        self.model = model
        self.param_layout: ParamLayout = build_param_layout(model)
        self.model_vec = init_vec.clone().to(device)
        self.x_train = x_train
        self.y_train = y_train
        self.x_val = x_val
        self.y_val = y_val
        self.device = device
        self._cached_prev_sketch: tuple[int, torch.Tensor] | None = None
        self._quarantine_until: dict[int, int] = {}
        self._last_quarantined_ids: tuple[int, set[int]] | None = None
        self._reject_streak: dict[int, int] = {}
        self._quarantine_offenses: dict[int, int] = {}
        self._cosine_offenses: dict[int, int] = {}
        self._probation_left: dict[int, int] = {}
        self._tx_shadow: dict[int, torch.Tensor] = {}
        self._rx_shadow: dict[int, torch.Tensor] = {}
        self._tx_exact_last: dict[int, torch.Tensor] = {}
        self._rx_last_rms_err: dict[int, float] = {}
        self._rx_last_delta: dict[int, torch.Tensor] = {}
        self._last_rx_post: dict[int, torch.Tensor] = {}
        self._pending_tx_qpost: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._hard_banned_ids: set[int] = set()
        self._hard_faults_pending: set[int] = set()

    def init_quant_state(self, init_vec: torch.Tensor, quant_cfg: QuantConfig) -> None:
        """Initialize copy-on-write shared sender shadows and per-neighbor receiver shadows.

        Args:
            init_vec: Initial synchronized parameter vector shared across all peers.
            quant_cfg: Validated QuantConfig controlling error_feedback behavior.

        Returns:
            None.
        """
        base = init_vec.detach().clone().to(self.device)
        shared_tx = base.clone()
        if quant_cfg.error_feedback:
            self._tx_shadow = {j: shared_tx for j in self.neighbors}
            self._tx_exact_last = {}
        else:
            self._tx_shadow = {}
            self._tx_exact_last = {j: shared_tx for j in self.neighbors}
        self._rx_shadow = {j: base.clone() for j in self.neighbors}
        self._rx_last_rms_err = {}
        self._rx_last_delta = {}
        self._pending_tx_qpost = {}

    @property
    def param_count(self) -> int:
        """Return the total number of scalar parameters in this peer's model.

        Returns:
            Integer count of parameters in model_vec.
        """
        return int(self.model_vec.numel())

    def has_finite_weights(self) -> bool:
        """Check whether every weight in model_vec is finite.

        Returns:
            True if model_vec contains no NaN or Inf values, False otherwise.
        """
        return bool(torch.isfinite(self.model_vec).all().item())

    def _encode_one_vec(self, vec: torch.Tensor, quant_cfg: QuantConfig) -> tuple[torch.Tensor, torch.Tensor]:
        """Dispatch single-vector compression while preserving quantize_pack_4bit hook for flat q4."""
        if quant_cfg.mode == "block_q4" and not quant_cfg.preserve_small_tensors:
            return quantize_pack_4bit(vec, quant_cfg)
        return compress_vector(vec, quant_cfg, layout=self.param_layout)

    def _decode_one_vec(self, wire_buf: torch.Tensor, quant_cfg: QuantConfig) -> tuple[torch.Tensor, float]:
        """Dispatch single-vector decompression and return (reconstructed FP32, analytical L2 RMS error)."""
        if quant_cfg.mode == "block_q4" and not quant_cfg.preserve_small_tensors and not quant_cfg.analytical_verify_bound:
            return dequantize_unpack_4bit(wire_buf, self.param_count, quant_cfg), 0.0
        return decompress_vector(wire_buf, self.param_count, quant_cfg, layout=self.param_layout)

    def local_step(
        self,
        lr: float,
        momentum: float,
        weight_decay: float,
        batch_size: int,
        epochs: int,
        augment: bool,
        grad_clip_norm: float,
        val_grad_weight_decay: bool,
        train_gen: torch.Generator,
        skip_training: bool = False,
        persist_momentum: bool = False,
    ) -> LocalStepResult:
        """Compute the pre-update validation gradient and run local SGD on this peer's shard.

        Args:
            lr: Learning rate for this round.
            momentum: SGD momentum factor.
            weight_decay: L2 regularization weight decay.
            batch_size: Mini-batch size for validation gradient and SGD.
            epochs: Number of local training epochs.
            augment: Whether to apply CIFAR flip and crop augmentation.
            grad_clip_norm: Max gradient L2 norm (disabled when <= 0).
            val_grad_weight_decay: Whether to add L2 decay term to the validation gradient.
            train_gen: CPU random generator for shuffling and augmentation.
            skip_training: If True, skip SGD and return empty post_model/update placeholders.
            persist_momentum: Keep this peer's SGD momentum across communication rounds.

        Returns:
            LocalStepResult containing pre/post weights, update vector, validation gradient, and timings.
        """
        prev_model = self.model_vec.clone()
        if skip_training:
            empty = torch.empty(0, device=self.device)
            return LocalStepResult(
                prev_model=prev_model,
                post_model=empty,
                update=empty,
                val_grad=None,
                train_sec=0.0,
                val_grad_sec=0.0,
            )

        vector_to_model(prev_model, self.model)
        val_grad: torch.Tensor | None = None
        val_sec = 0.0
        if not self.is_byzantine:
            sync_device(self.device)
            t_v0 = time.perf_counter()
            val_grad = compute_validation_gradient(
                self.model,
                self.x_val,
                self.y_val,
                batch_size=batch_size,
                weight_decay=(weight_decay if val_grad_weight_decay else 0.0),
            )
            sync_device(self.device)
            val_sec = time.perf_counter() - t_v0

        sync_device(self.device)
        t_tr0 = time.perf_counter()
        self._optimizer_state = train_local_epoch(
            self.model,
            self.x_train,
            self.y_train,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=epochs,
            augment=augment,
            grad_clip_norm=grad_clip_norm,
            generator=train_gen,
            optimizer_state=self._optimizer_state if persist_momentum else None,
            return_optimizer_state=persist_momentum,
        )
        sync_device(self.device)
        train_sec = time.perf_counter() - t_tr0

        post_vec = model_to_vector(self.model)
        update_vec = post_vec - prev_model
        return LocalStepResult(
            prev_model=prev_model,
            post_model=post_vec,
            update=update_vec,
            val_grad=val_grad,
            train_sec=train_sec,
            val_grad_sec=val_sec,
        )

    @torch.no_grad()
    def prepare_decentralized_payload(
        self,
        step: LocalStepResult,
        attack_cfg: AttackConfig,
        attack_gen: torch.Generator,
        sketch_cfg: SketchConfig | None = None,
        round_idx: int = 0,
        delta_mode: str = "receiver",
    ) -> PeerPayload:
        """Build this peer's outgoing payload using only local state for distributed runs.

        Args:
            step: Output of local_step() for the current round.
            attack_cfg: Configured attack settings.
            attack_gen: CPU random generator for noise attacks.
            sketch_cfg: Optional SketchConfig used by adaptive_sketch_spoof against deterministic seeds.
            round_idx: Zero-based round index for adaptive_sketch_spoof.
            delta_mode: Scoring anchor ('sender' or 'receiver') for adaptive_sketch_spoof.

        Returns:
            PeerPayload to transmit to graph neighbors.
        """
        if not self.is_byzantine or attack_cfg.name in {"none", "label_flip", "label_flip_all"}:
            return PeerPayload(sender_id=self.peer_id, post_model=step.post_model, update=step.update)

        if attack_cfg.name in {"model_poison", "sketch_spoof"}:
            mal_update = -attack_cfg.poison_lambda * step.update
            return PeerPayload(
                sender_id=self.peer_id,
                post_model=step.prev_model + mal_update,
                update=mal_update,
            )

        if attack_cfg.name == "adaptive_sketch_spoof":
            raw_mal_update = -attack_cfg.poison_lambda * step.update
            raw_mal_post = step.prev_model + raw_mal_update
            if sketch_cfg is not None and sketch_cfg.enabled:
                if delta_mode == "receiver":
                    forged_post = craft_nullspace_collision(
                        benign_vec=step.post_model,
                        poison_vec=raw_mal_post,
                        sketch_cfg=sketch_cfg,
                        round_idx=round_idx,
                        round_seed=sketch_cfg.seed,
                    )
                    return PeerPayload(
                        sender_id=self.peer_id,
                        post_model=forged_post,
                        update=forged_post - step.prev_model,
                    )
                forged_upd = craft_nullspace_collision(
                    benign_vec=step.update,
                    poison_vec=raw_mal_update,
                    sketch_cfg=sketch_cfg,
                    round_idx=round_idx,
                    round_seed=sketch_cfg.seed,
                )
                return PeerPayload(
                    sender_id=self.peer_id,
                    post_model=step.prev_model + forged_upd,
                    update=forged_upd,
                )
            return PeerPayload(sender_id=self.peer_id, post_model=raw_mal_post, update=raw_mal_update)

        if attack_cfg.name == "alie":
            coord_std = float(step.update.std(unbiased=False).item())
            mal_update = step.update - attack_cfg.alie_z * coord_std * torch.sign(step.update)
            return PeerPayload(
                sender_id=self.peer_id,
                post_model=step.prev_model + mal_update,
                update=mal_update,
            )

        if attack_cfg.name == "random_noise":
            noise = torch.randn(
                step.prev_model.shape,
                generator=attack_gen,
                device="cpu",
                dtype=step.prev_model.dtype,
            ).to(self.device)
            noise.mul_(attack_cfg.noise_sigma)
            return PeerPayload(
                sender_id=self.peer_id,
                post_model=step.prev_model + noise,
                update=noise,
            )

        raise ValueError(f"Unhandled attack name: {attack_cfg.name!r}")

    @torch.no_grad()
    def prepare_decentralized_spoof_vec(
        self,
        step: LocalStepResult,
        attack_cfg: AttackConfig,
        delta_mode: str,
    ) -> torch.Tensor | None:
        """Return a benign-looking vector to advertise when executing sketch_spoof or adaptive_sketch_spoof.

        Args:
            step: Output of local_step() for the current round.
            attack_cfg: Configured attack settings.
            delta_mode: Active scoring anchor ('sender' or 'receiver').

        Returns:
            Local benign vector to hash if attacker runs a spoof attack, else None.
        """
        if not self.is_byzantine or attack_cfg.name not in {"sketch_spoof", "adaptive_sketch_spoof"}:
            return None
        return step.post_model if delta_mode == "receiver" else step.update

    def quarantined_neighbors(self, round_idx: int) -> set[int]:
        """Return neighbor IDs currently inside an OPEN quarantine cooldown window on round_idx.

        Args:
            round_idx: Zero-based communication round index.

        Returns:
            Set of neighbor IDs skipped by this peer during round_idx.
        """
        if self.is_byzantine:
            return set()
        return self._hard_banned_ids | {j for j in self.neighbors if self._quarantine_until.get(j, -1) >= round_idx}

    @torch.no_grad()
    def compute_outgoing_sketch(
        self,
        payload: PeerPayload,
        delta_mode: str,
        sketch_cfg: SketchConfig,
        round_idx: int,
        spoof_vec: torch.Tensor | None = None,
        round_seed: int | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Compute this peer's CountSketch advertisement and synchronized elapsed time.

        Args:
            payload: Outgoing PeerPayload built for this round.
            delta_mode: Scoring anchor ('sender' hashes update; 'receiver' hashes post_model).
            sketch_cfg: Validated SketchConfig specifying CountSketch dimensions and seed.
            round_idx: Zero-based round index for salted hashing.
            spoof_vec: Optional forged vector substituted for payload under spoof attacks.
            round_seed: Optional revealed round seed overriding sketch_cfg.seed.

        Returns:
            Tuple of (FP32 sketch tensor of shape (rows, width), elapsed seconds).
        """
        vec = spoof_vec if spoof_vec is not None else (payload.post_model if delta_mode == "receiver" else payload.update)
        sync_device(self.device)
        t0 = time.perf_counter()
        sketch = compute_countsketch(vec, sketch_cfg, round_idx, round_seed=round_seed)
        sync_device(self.device)
        return sketch, time.perf_counter() - t0

    @torch.no_grad()
    def screen_neighbors(
        self,
        step: LocalStepResult,
        neighbor_sketches: dict[int, torch.Tensor],
        agg_cfg: AggregatorConfig,
        sketch_cfg: SketchConfig,
        round_idx: int,
        round_seed: int | None = None,
    ) -> tuple[dict[int, bool], dict[int, float], float]:
        """Estimate neighbor cosine scores from sketches and select which payloads to pull.

        Args:
            step: Output of local_step() for the current round.
            neighbor_sketches: Map from neighbor ID to received CountSketch table.
            agg_cfg: TrustGraph aggregation config providing val_grad_sign and score threshold.
            sketch_cfg: CountSketch screening configuration.
            round_idx: Zero-based round index matching incoming sketches.
            round_seed: Optional revealed round seed overriding sketch_cfg.seed.

        Returns:
            Tuple of (request_map {neighbor_id: bool}, est_scores {neighbor_id: float}, elapsed_sec).
        """
        if self.is_byzantine:
            return {j: True for j in self.neighbors}, {}, 0.0
        if step.val_grad is None:
            raise RuntimeError(f"Benign peer {self.peer_id} is missing its validation gradient.")

        quarantined = self.quarantined_neighbors(round_idx)
        active_neighbors = [j for j in self.neighbors if j not in quarantined and j in neighbor_sketches]
        request_map = {j: False for j in self.neighbors}
        est_scores: dict[int, float] = {}
        self._cached_prev_sketch = None
        self._last_quarantined_ids = (round_idx, quarantined)
        if not active_neighbors:
            return request_map, est_scores, 0.0

        sync_device(self.device)
        t0 = time.perf_counter()
        ref_vec = -step.val_grad if agg_cfg.val_grad_sign == "descent" else step.val_grad
        if agg_cfg.trustgraph_delta_mode == "receiver":
            ref_sketch, self_prev_sketch = compute_countsketch_batch(
                [ref_vec, step.prev_model], sketch_cfg, round_idx, round_seed=round_seed
            )
        else:
            ref_sketch = compute_countsketch(ref_vec, sketch_cfg, round_idx, round_seed=round_seed)
            self_prev_sketch = None
        self._cached_prev_sketch = (round_idx, self_prev_sketch) if self_prev_sketch is not None else None
        active_req, est_scores = screen_neighbor_sketches(
            neighbor_ids=active_neighbors,
            neighbor_sketches=neighbor_sketches,
            ref_sketch=ref_sketch,
            score_threshold=agg_cfg.trustgraph_score_threshold,
            cfg=sketch_cfg,
            self_prev_sketch=self_prev_sketch,
        )
        request_map.update(active_req)
        sync_device(self.device)
        return request_map, est_scores, time.perf_counter() - t0

    def _enter_quarantine(
        self,
        neighbor_id: int,
        round_idx: int,
        quarantine_rounds: int,
        *,
        escalate: bool = True,
        cosine_escalate: bool = False,
    ) -> None:
        """Place neighbor_id into OPEN quarantine with exponential or capped backoff.

        Args:
            neighbor_id: Neighbor peer rank entering quarantine.
            round_idx: Current zero-based round index.
            quarantine_rounds: Base cooldown duration in rounds.
            escalate: Whether to double cooldown on verification offenses.
            cosine_escalate: Whether to apply bounded exponential backoff (1x, 2x, 4x) on cosine probation failures.

        Returns:
            None.
        """
        if escalate:
            offenses = self._quarantine_offenses.get(neighbor_id, 0) + 1
            self._quarantine_offenses[neighbor_id] = offenses
            cooldown = quarantine_rounds * (1 << (offenses - 1))
        elif cosine_escalate:
            c_off = self._cosine_offenses.get(neighbor_id, 0) + 1
            self._cosine_offenses[neighbor_id] = c_off
            cooldown = quarantine_rounds * (1 << min(c_off - 1, 2))
        else:
            cooldown = quarantine_rounds
        self._quarantine_until[neighbor_id] = round_idx + cooldown
        self._reject_streak[neighbor_id] = 0
        self._probation_left[neighbor_id] = 2

    def build_serve_map(self, sketch_cfg: SketchConfig, round_idx: int) -> dict[int, bool]:
        """Return per-neighbor upload permissions, refusing only quarantined peers.

        Args:
            sketch_cfg: CountSketch screening configuration controlling reciprocal blocking.
            round_idx: Zero-based round index.

        Returns:
            Map from neighbor ID to True if uploads are allowed, False if quarantined.
        """
        if self.is_byzantine:
            return {j: True for j in self.neighbors}
        return {
            j: j not in self._hard_banned_ids
            and (not sketch_cfg.reciprocal or self._quarantine_until.get(j, -1) < round_idx)
            for j in self.neighbors
        }

    @torch.no_grad()
    def compress_for_neighbors(
        self,
        target_ids: list[int],
        payload: PeerPayload,
        quant_cfg: QuantConfig,
        send_both_vectors: bool,
        *,
        commit_shadows: bool = True,
    ) -> tuple[dict[int, torch.Tensor], float]:
        """Compress outgoing deltas for target neighbors, deduplicating shared copy-on-write shadows.

        Args:
            target_ids: Neighbor peer IDs that will receive compressed payloads this round.
            payload: Uncompressed outgoing PeerPayload for this peer.
            quant_cfg: Validated QuantConfig specifying compression mode, block_size, and error_feedback.
            send_both_vectors: True for sender mode (compress both delta_post and update).
            commit_shadows: When True, advance sender shadow state for target_ids immediately;
                when False, stash pending shadow deltas for commit_tx_shadow_updates().

        Returns:
            Tuple of ({neighbor_id: uint8 wire buffer}, elapsed_sec).
        """
        if not target_ids:
            if not commit_shadows:
                self._pending_tx_qpost = {}
            return {}, 0.0
        sync_device(self.device)
        t0 = time.perf_counter()
        compressed: dict[int, torch.Tensor] = {}
        shadow_map = self._tx_shadow if quant_cfg.error_feedback else self._tx_exact_last

        # Single-round update vectors are identical for all targets and never error-accumulated across skipped rounds.
        w_upd = self._encode_one_vec(payload.update, quant_cfg)[0] if send_both_vectors else None

        # Group target neighbors sharing the exact same copy-on-write shadow tensor to quantize once per group.
        groups: dict[int, tuple[torch.Tensor, list[int]]] = {}
        for j in target_ids:
            base = shadow_map[j]
            key = id(base)
            if key not in groups:
                groups[key] = (base, [j])
            else:
                groups[key][1].append(j)

        if not commit_shadows:
            self._pending_tx_qpost = {}

        for base, grp_targets in groups.values():
            w_post, q_post = self._encode_one_vec(payload.post_model - base, quant_cfg)
            wire_buf = torch.cat([w_post, w_upd], dim=0) if w_upd is not None else w_post
            for j in grp_targets:
                compressed[j] = wire_buf
            if commit_shadows:
                self._apply_shadow_group_update(shadow_map, base, grp_targets, payload.post_model, q_post, quant_cfg)
            else:
                for j in grp_targets:
                    self._pending_tx_qpost[j] = (base, q_post)

        sync_device(self.device)
        return compressed, time.perf_counter() - t0

    def _apply_shadow_group_update(
        self,
        shadow_map: dict[int, torch.Tensor],
        base: torch.Tensor,
        grp_targets: list[int],
        post_model: torch.Tensor,
        q_post: torch.Tensor,
        quant_cfg: QuantConfig,
    ) -> None:
        """Update copy-on-write shadow tensor in-place if all sharers sent, else fork for grp_targets."""
        all_sharing = [nbr for nbr, t in shadow_map.items() if t is base]
        if len(grp_targets) == len(all_sharing):
            if quant_cfg.error_feedback:
                base.add_(q_post)
            else:
                base.copy_(post_model)
        else:
            new_t = (base + q_post) if quant_cfg.error_feedback else post_model.clone()
            for j in grp_targets:
                shadow_map[j] = new_t

    @torch.no_grad()
    def commit_tx_shadow_updates(
        self,
        sent_targets: list[int],
        payload: PeerPayload,
        quant_cfg: QuantConfig,
    ) -> None:
        """Advance sender shadows only for neighbors that actually received payloads after Stage 2.

        Args:
            sent_targets: Mutually enabled Stage 3 send targets.
            payload: Outgoing PeerPayload for this round.
            quant_cfg: Validated QuantConfig.

        Returns:
            None.
        """
        if not sent_targets or not self._pending_tx_qpost:
            self._pending_tx_qpost = {}
            return
        shadow_map = self._tx_shadow if quant_cfg.error_feedback else self._tx_exact_last
        by_base: dict[int, tuple[torch.Tensor, torch.Tensor, list[int]]] = {}
        for j in sent_targets:
            if j not in self._pending_tx_qpost:
                continue
            base, q_post = self._pending_tx_qpost[j]
            key = id(base)
            if key not in by_base:
                by_base[key] = (base, q_post, [j])
            else:
                by_base[key][2].append(j)
        for base, q_post, grp_targets in by_base.values():
            self._apply_shadow_group_update(shadow_map, base, grp_targets, payload.post_model, q_post, quant_cfg)
        self._pending_tx_qpost = {}

    @torch.no_grad()
    def decompress_from_neighbors(
        self,
        received_wire: dict[int, torch.Tensor],
        quant_cfg: QuantConfig,
        send_both_vectors: bool,
        *,
        neighbor_commitments: dict[int, bytes] | None = None,
        neighbor_nonces: dict[int, bytes] | None = None,
        round_idx: int = 0,
        require_commitment: bool = False,
    ) -> tuple[dict[int, PeerPayload], float]:
        """Decompress received compressed wire buffers into neighbor PeerPayloads and track RMS bounds.

        Args:
            received_wire: Map of neighbor ID to packed uint8 wire buffer.
            quant_cfg: Validated QuantConfig specifying mode and block_size.
            send_both_vectors: True when wire buffer contains packed update after delta_post.
            neighbor_commitments: Optional pre-reveal commitments; when present, authenticate before decoding.
            neighbor_nonces: Revealed per-sender nonces paired with neighbor_commitments.
            round_idx: Communication round bound into each commitment.
            require_commitment: Reject a payload if its commitment or nonce is missing.

        Returns:
            Tuple of ({neighbor_id: PeerPayload}, elapsed_sec).
        """
        self._rx_last_rms_err = {}
        self._rx_last_delta = {}
        if not received_wire:
            return {}, 0.0
        sync_device(self.device)
        t0 = time.perf_counter()
        n = self.param_count
        vec_bytes = quant_cfg.wire_bytes(n, layout=self.param_layout)
        expected_len = vec_bytes * (2 if send_both_vectors else 1)
        payloads: dict[int, PeerPayload] = {}
        for j, wire_buf in received_wire.items():
            if j in self._hard_banned_ids:
                continue
            if require_commitment or neighbor_commitments is not None:
                if (
                    neighbor_commitments is None
                    or neighbor_nonces is None
                    or j not in neighbor_commitments
                    or j not in neighbor_nonces
                    or not verify_payload_commitment(
                        wire_buf, neighbor_nonces[j], neighbor_commitments[j], round_idx, j
                    )
                ):
                    self._hard_banned_ids.add(j)
                    self._hard_faults_pending.add(j)
                    continue
            try:
                if wire_buf.numel() != expected_len:
                    raise ValueError(f"Neighbor {j} sent {wire_buf.numel()} wire bytes, expected {expected_len}.")
                q_post, rms_post = self._decode_one_vec(wire_buf[:vec_bytes], quant_cfg)
                if send_both_vectors:
                    upd_j, rms_upd = self._decode_one_vec(wire_buf[vec_bytes : 2 * vec_bytes], quant_cfg)
                else:
                    upd_j, rms_upd = None, rms_post
                if not bool(torch.isfinite(q_post).all().item()) or (
                    upd_j is not None and not bool(torch.isfinite(upd_j).all().item())
                ):
                    raise ValueError(f"Neighbor {j} sent a non-finite compressed payload.")
            except (ValueError, RuntimeError, IndexError):
                self._hard_banned_ids.add(j)
                self._hard_faults_pending.add(j)
                continue
            self._rx_shadow[j].add_(q_post)
            post_j = self._rx_shadow[j].clone()
            self._rx_last_delta[j] = q_post
            self._rx_last_rms_err[j] = rms_upd
            payloads[j] = PeerPayload(sender_id=j, post_model=post_j, update=upd_j if upd_j is not None else post_j)
        sync_device(self.device)
        return payloads, time.perf_counter() - t0

    @torch.no_grad()
    def aggregate_received(
        self,
        step: LocalStepResult,
        received: dict[int, PeerPayload],
        agg_cfg: AggregatorConfig,
        attack_name: str,
        sketch_cfg: SketchConfig | None = None,
        neighbor_sketches: dict[int, torch.Tensor] | None = None,
        est_scores: dict[int, float] | None = None,
        round_idx: int = 0,
        quant_cfg: QuantConfig | None = None,
        peer_refused_ids: set[int] | frozenset[int] | None = None,
        round_seed: int | None = None,
        neighbor_commitments: dict[int, bytes] | None = None,
        neighbor_nonces: dict[int, bytes] | None = None,
        received_wire: dict[int, torch.Tensor] | None = None,
        commitment_preverified: bool = False,
    ) -> tuple[AggregationResult | None, float]:
        """Verify and aggregate received neighbor payloads and update model_vec in-place.

        Args:
            step: Output of local_step() for the current round.
            received: Map of neighbor ID to received PeerPayload (pulled neighbors).
            agg_cfg: TrustGraph aggregation configuration.
            attack_name: Active attack name used to pick Byzantine state update behavior.
            sketch_cfg: Optional SketchConfig for post-download commitment verification.
            neighbor_sketches: Optional map of advertised neighbor CountSketches for verification.
            est_scores: Optional map of Stage 1 estimated cosine scores for all neighbors.
            round_idx: Zero-based round index for CountSketch verification.
            quant_cfg: Optional QuantConfig supplying verification tolerance or analytical bound.
            peer_refused_ids: Optional set of neighbor IDs that refused upload due to their own quarantine.
            round_seed: Optional commit-revealed round hash seed overriding sketch_cfg.seed.
            neighbor_commitments: Optional Stage 0 SHA-256 commitments keyed by neighbor ID.
            neighbor_nonces: Optional revealed Stage 0 nonces keyed by neighbor ID.
            received_wire: Optional raw compressed uint8 wire buffers checked against neighbor_commitments.
            commitment_preverified: True when compressed bytes were authenticated before decompression.

        Returns:
            Tuple of (AggregationResult for benign peers or None for Byzantine peers, elapsed seconds).
        """
        sync_device(self.device)
        t0 = time.perf_counter()
        cached_prev_sketch = self._cached_prev_sketch
        self._cached_prev_sketch = None
        cached_quarantined = self._last_quarantined_ids
        self._last_quarantined_ids = None
        hard_fault_ids = self._hard_faults_pending
        self._hard_faults_pending = set()

        if not self.is_byzantine:
            if step.val_grad is None:
                raise RuntimeError(f"Benign peer {self.peer_id} is missing its validation gradient.")
            pulled_ids = [j for j in self.neighbors if j in received]
            refused_ids = set(peer_refused_ids or ())
            screened_out_ids = {
                j for j in self.neighbors if j not in received and j not in refused_ids and j not in hard_fault_ids
            }
            quarantined_ids = (
                set(cached_quarantined[1])
                if (cached_quarantined is not None and cached_quarantined[0] == round_idx)
                else set()
            )
            verify_rejected_ids: set[int] = set(hard_fault_ids)
            if sketch_cfg is not None and sketch_cfg.enabled and sketch_cfg.verify and neighbor_sketches is not None:
                use_analytical = (
                    quant_cfg is not None
                    and quant_cfg.enabled
                    and quant_cfg.analytical_verify_bound
                    and quant_cfg.mode != "topk"
                )
                verify_cfg = (
                    replace(sketch_cfg, verify_tol=max(sketch_cfg.verify_tol, quant_cfg.verify_tol_floor))
                    if (quant_cfg is not None and quant_cfg.enabled and not use_analytical)
                    else sketch_cfg
                )
                prev_sketch = None
                if agg_cfg.trustgraph_delta_mode == "receiver":
                    if cached_prev_sketch is not None and cached_prev_sketch[0] == round_idx:
                        prev_sketch = cached_prev_sketch[1]
                    else:
                        prev_sketch = compute_countsketch(
                            step.prev_model, verify_cfg, round_idx, round_seed=round_seed
                        )
                for j in pulled_ids:
                    cand_vec = received[j].post_model if agg_cfg.trustgraph_delta_mode == "receiver" else received[j].update
                    # Stage 0 SHA-256 commitment check blocks post-reveal payload substitution.
                    if sketch_cfg.commit_reveal and not commitment_preverified:
                        if (
                            neighbor_commitments is None or neighbor_nonces is None
                            or j not in neighbor_commitments or j not in neighbor_nonces
                        ):
                            verify_rejected_ids.add(j)
                            self._hard_banned_ids.add(j)
                            continue
                        commit_tensor = (
                            received_wire[j]
                            if (received_wire is not None and j in received_wire)
                            else cand_vec
                        )
                        if not verify_payload_commitment(
                            commit_tensor,
                            neighbor_nonces[j],
                            neighbor_commitments[j],
                            round_idx,
                            j,
                        ):
                            verify_rejected_ids.add(j)
                            self._hard_banned_ids.add(j)
                            continue

                    q_bound = (
                        quant_cfg.analytical_verify_sigma
                        * math.sqrt(verify_cfg.rows)
                        * self._rx_last_rms_err.get(j, 0.0)
                        if (use_analytical and quant_cfg is not None)
                        else 0.0
                    )
                    ok, _ = verify_sketch_match(
                        cand_vec,
                        neighbor_sketches[j],
                        verify_cfg,
                        round_idx,
                        self_prev_sketch=prev_sketch,
                        round_seed=round_seed,
                        quant_rms_bound=q_bound,
                    )
                    if not ok:
                        verify_rejected_ids.add(j)

            verified_ids = [j for j in pulled_ids if j not in verify_rejected_ids]

            # Unified C1+C2 shadow-delta check during HALF-OPEN probation catches drifted attackers in rxdelta mode.
            probation_rejected_ids: set[int] = set()
            if (
                sketch_cfg is not None
                and sketch_cfg.enabled
                and sketch_cfg.shadow_probation_check
                and agg_cfg.trustgraph_delta_mode == "receiver"
                and agg_cfg.trustgraph_metric == "cosine"
                and agg_cfg.trustgraph_use_relu
            ):
                ref_vec = -step.val_grad if agg_cfg.val_grad_sign == "descent" else step.val_grad
                for j in verified_ids:
                    if self._probation_left.get(j, 0) <= 0:
                        continue
                    inc_delta = self._rx_last_delta.get(j)
                    if inc_delta is None and j in self._last_rx_post:
                        inc_delta = received[j].post_model - self._last_rx_post[j]
                    if inc_delta is not None:
                        inc_cos = _cosine_similarity(inc_delta, ref_vec)
                        if inc_cos <= agg_cfg.trustgraph_score_threshold:
                            probation_rejected_ids.add(j)
                if probation_rejected_ids:
                    verified_ids = [j for j in verified_ids if j not in probation_rejected_ids]

            nbr_posts = {j: received[j].post_model for j in verified_ids}
            nbr_updates = {j: received[j].update for j in verified_ids}
            inner_res = aggregate_trustgraph(
                self_post=step.post_model,
                val_grad=step.val_grad,
                neighbor_ids=verified_ids,
                neighbor_posts=nbr_posts,
                neighbor_updates=nbr_updates,
                cfg=agg_cfg,
                self_prev=step.prev_model,
                self_update=step.update,
            )
            weights = {j: inner_res.neighbor_weights.get(j, 0.0) for j in self.neighbors}
            zero_frac = {j: inner_res.neighbor_zero_weight_frac.get(j, 1.0) for j in self.neighbors}

            if (
                sketch_cfg is not None
                and sketch_cfg.enabled
                and sketch_cfg.shadow_probation_check
                and (quant_cfg is None or not quant_cfg.enabled)
            ):
                for j in verified_ids:
                    if weights[j] > 0.0 and bool(torch.isfinite(received[j].post_model).all().item()):
                        self._last_rx_post[j] = received[j].post_model.detach().clone()

            if sketch_cfg is not None and sketch_cfg.enabled and sketch_cfg.quarantine_rounds > 0:
                for j in self.neighbors:
                    if j in quarantined_ids or j in refused_ids or j in self._hard_banned_ids:
                        continue
                    if j in verify_rejected_ids:
                        self._enter_quarantine(j, round_idx, sketch_cfg.quarantine_rounds, escalate=True)
                    elif zero_frac[j] >= 0.5:
                        if self._probation_left.get(j, 0) > 0:
                            has_verify_offense = self._quarantine_offenses.get(j, 0) > 0
                            self._enter_quarantine(
                                j,
                                round_idx,
                                sketch_cfg.quarantine_rounds,
                                escalate=has_verify_offense,
                                cosine_escalate=(not has_verify_offense and sketch_cfg.escalate_cosine_quarantine),
                            )
                        else:
                            streak = self._reject_streak.get(j, 0) + 1
                            self._reject_streak[j] = streak
                            if sketch_cfg.quarantine_streak > 0 and streak >= sketch_cfg.quarantine_streak:
                                self._enter_quarantine(
                                    j,
                                    round_idx,
                                    sketch_cfg.quarantine_rounds,
                                    escalate=False,
                                    cosine_escalate=sketch_cfg.escalate_cosine_quarantine,
                                )
                    else:
                        self._reject_streak[j] = 0
                        prob_left = self._probation_left.get(j, 0)
                        if prob_left > 0:
                            prob_left -= 1
                            self._probation_left[j] = prob_left
                            if prob_left == 0:
                                self._quarantine_offenses[j] = 0
                                self._cosine_offenses[j] = 0
            scores = dict(inner_res.scores)
            res = AggregationResult(
                new_model=inner_res.new_model,
                neighbor_weights=weights,
                neighbor_zero_weight_frac=zero_frac,
                scores=scores,
                self_fallback=inner_res.self_fallback,
                screened_out_ids=screened_out_ids,
                verify_rejected_ids=verify_rejected_ids,
                quarantined_ids=quarantined_ids,
                peer_refused_ids=refused_ids,
                sketch_scores=dict(est_scores or {}),
            )
            self.model_vec = res.new_model
            sync_device(self.device)
            return res, time.perf_counter() - t0

        avail_neighbors = [j for j in self.neighbors if j in received]
        if attack_name in {"label_flip", "label_flip_all"} and avail_neighbors:
            valid_nbrs = [
                received[j].post_model
                for j in avail_neighbors
                if bool(torch.isfinite(received[j].post_model).all().item())
            ]
            tensors = [step.post_model] + valid_nbrs
            self.model_vec = torch.stack(tensors, dim=0).mean(dim=0)
        elif avail_neighbors:
            # Average with nearby neighbors and drop outlier payloads from other attackers.
            ref_norm = max(float(torch.linalg.vector_norm(step.update).item()), 1e-6)
            max_dist = 4.0 * ref_norm
            inliers = [
                received[j].post_model
                for j in avail_neighbors
                if bool(torch.isfinite(received[j].post_model).all().item())
                and float(torch.linalg.vector_norm(received[j].post_model - step.post_model).item()) <= max_dist
            ]
            if inliers:
                self.model_vec = torch.stack([step.post_model] + inliers, dim=0).mean(dim=0)
            else:
                self.model_vec = step.post_model.clone()
        else:
            self.model_vec = step.post_model.clone()
        sync_device(self.device)
        return None, time.perf_counter() - t0

    @torch.no_grad()
    def evaluate(self, x_test: torch.Tensor, y_test: torch.Tensor, eval_batch_size: int) -> tuple[float, float]:
        """Evaluate this peer's local model on the held-out test set.

        Args:
            x_test: Test image tensor on device.
            y_test: Test label tensor on device.
            eval_batch_size: Mini-batch size for evaluation.

        Returns:
            Tuple of (accuracy in [0, 1], mean cross-entropy loss).
        """
        vector_to_model(self.model_vec, self.model)
        return evaluate_accuracy(self.model, x_test, y_test, batch_size=eval_batch_size)
