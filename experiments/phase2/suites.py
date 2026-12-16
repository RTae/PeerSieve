from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from experiments.phase1.suites import _default_resnet18_config, _default_trustgraph_overrides
from src.simulator import ExperimentConfig

_FIVE_ATTACKS: tuple[tuple[str, int], ...] = (
    ("none", 0),
    ("label_flip_all", 2),
    ("model_poison", 0),
    ("random_noise", 0),
    ("sketch_spoof", 0),
)

_SIX_V2_ATTACKS: tuple[tuple[str, int], ...] = (
    *_FIVE_ATTACKS,
    ("alie", 0),
)

# Quarantine is nested under screening: a no-sketch quarantine arm has no operational meaning.
ABLATION_ARMS: tuple[tuple[str, bool, bool, bool], ...] = (
    ("basic", False, False, False),
    ("sketch", True, False, False),
    ("sketch_quarantine", True, False, True),
    ("q4", False, True, False),
    ("q4_sketch", True, True, False),
    ("full", True, True, True),
)


def _v2_sketch_overrides() -> dict[str, object]:
    """Return canonical PeerSieve v2 screening overrides (commit-reveal, adaptive margin, quarantine skip, probation)."""
    return {
        "sketch_enabled": True,
        "sketch_commit_reveal": True,
        "sketch_adaptive_margin_z": 1.0,
        "sketch_skip_quarantined": True,
        "sketch_escalate_cosine_quarantine": True,
        "sketch_shadow_probation_check": True,
        "sketch_fast_hash": True,
    }


def _v2_q4_overrides() -> dict[str, object]:
    """Return canonical PeerSieve v2 4-bit block quantization overrides (per-layer small-tensor preservation + analytical bound)."""
    return {
        "quant_enabled": True,
        "quant_mode": "block_q4",
        "quant_bits": 4,
        "quant_error_feedback": True,
        "quant_preserve_small_tensors": True,
        "quant_analytical_verify_bound": True,
    }


def build_ablation_runs(base: ExperimentConfig, anchor: str) -> list[tuple[str, ExperimentConfig]]:
    """Build the matched six-arm, six-attack grid for one scoring anchor."""
    if anchor not in {"receiver", "sender"}:
        raise ValueError(f"Unknown ablation anchor {anchor!r}.")
    prefix = "ablation_50k_rxdelta" if anchor == "receiver" else "ablation_50k_sender"
    common = _default_resnet18_config(base, **_default_trustgraph_overrides(trustgraph_delta_mode=anchor))
    runs: list[tuple[str, ExperimentConfig]] = []
    for attack, byz_epochs in _SIX_V2_ATTACKS:
        for arm, sketch_on, quant_on, quarantine_on in ABLATION_ARMS:
            overrides: dict[str, object] = {
                "attack": attack,
                "byz_local_epochs": byz_epochs,
                "sketch_enabled": sketch_on,
                "quant_enabled": quant_on,
            }
            if sketch_on:
                overrides.update(_v2_sketch_overrides())
                if not quarantine_on:
                    overrides["sketch_quarantine_rounds"] = 0
                    overrides["sketch_quarantine_streak"] = 0
            if quant_on:
                overrides.update(_v2_q4_overrides())
            runs.append((f"{prefix}/{attack}__{arm}", replace(common, **overrides)))
    return runs


def _build_ablation_50k_rxdelta(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    return build_ablation_runs(base, "receiver")


def _build_ablation_50k_sender(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    return build_ablation_runs(base, "sender")


def _build_ablation_smoke(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Exercise all six arms and both anchors on short synthetic four-peer runs."""
    runs = [run for anchor in ("receiver", "sender") for run in build_ablation_runs(base, anchor)]
    return [
        (name.replace("ablation_50k_rxdelta/", "ablation_smoke/rxdelta/").replace(
            "ablation_50k_sender/", "ablation_smoke/sender/"
        ), replace(
            cfg, model_name="cnn2x2", n_nodes=4, samples_per_node=40,
            rounds=2, eval_every=1, er_p=1.0, byzantine_frac=0.25,
        ))
        for name, cfg in runs if cfg.attack == "model_poison"
    ]


def _build_screening_smoke(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Build 4 quick screening sanity runs covering model_poison and sketch_spoof.

    Args:
        base: Base ExperimentConfig carrying seed, rounds, dataset, and device.

    Returns:
        List of 4 (run_name, ExperimentConfig) pairs.
    """
    smoke_base = replace(
        base,
        topology="random",
        byzantine_frac=0.3,
        val_split="iid",
        eval_every=base.eval_every if base.eval_every <= 0 else min(base.eval_every, base.rounds),
        **_default_trustgraph_overrides(trustgraph_delta_mode="receiver"),
    )
    runs: list[tuple[str, ExperimentConfig]] = []
    for atk in ("model_poison", "sketch_spoof"):
        for enabled, tag in ((False, "unscreened"), (True, "screened")):
            runs.append((f"{atk}__{tag}", replace(smoke_base, attack=atk, sketch_enabled=enabled)))
    return runs


def _build_screening_50k_for_mode(
    base: ExperimentConfig,
    prefix: str,
    delta_mode: str,
) -> list[tuple[str, ExperimentConfig]]:
    """Build 10 50k ResNet-18 screening comparison runs for one delta anchor mode.

    Args:
        base: Base ExperimentConfig carrying seed and device.
        prefix: Suite subdirectory prefix prepended to run names.
        delta_mode: Scoring anchor ('receiver' or 'sender').

    Returns:
        List of 10 (run_name, ExperimentConfig) pairs across five attack regimes.
    """
    base_50k = _default_resnet18_config(
        base,
        **_default_trustgraph_overrides(trustgraph_delta_mode=delta_mode),
    )
    runs: list[tuple[str, ExperimentConfig]] = []
    for atk, byz_ep in _FIVE_ATTACKS:
        for enabled, tag in ((False, "unscreened"), (True, "screened")):
            runs.append(
                (
                    f"{prefix}/{atk}__{tag}",
                    replace(
                        base_50k,
                        attack=atk,
                        byz_local_epochs=byz_ep,
                        sketch_enabled=enabled,
                    ),
                )
            )
    return runs


def _build_screening_50k(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Build 10 50k ResNet-18 screening comparison runs in receiver-anchored (rxdelta) mode.

    Args:
        base: Base ExperimentConfig carrying seed and device.

    Returns:
        List of 10 (run_name, ExperimentConfig) pairs.
    """
    return _build_screening_50k_for_mode(base, "screening_50k", "receiver")


def _build_screening_50k_sender(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Build 10 50k ResNet-18 screening comparison runs in strict sender mode.

    Args:
        base: Base ExperimentConfig carrying seed and device.

    Returns:
        List of 10 (run_name, ExperimentConfig) pairs.
    """
    return _build_screening_50k_for_mode(base, "screening_50k_sender", "sender")


def _build_screening_margin_sweep(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Build 8 50k ResNet-18 rxdelta runs sweeping CountSketch screening margin.

    Args:
        base: Base ExperimentConfig carrying seed and device.

    Returns:
        List of 8 (run_name, ExperimentConfig) pairs.
    """
    base_50k = _default_resnet18_config(
        base,
        **_default_trustgraph_overrides(trustgraph_delta_mode="receiver"),
    )
    runs: list[tuple[str, ExperimentConfig]] = []
    for atk in ("none", "model_poison"):
        for margin, mtag in ((0.0, "m000"), (0.005, "m005"), (0.01, "m010"), (0.02, "m020")):
            runs.append(
                (
                    f"screening_margin_sweep/{atk}__{mtag}",
                    replace(base_50k, attack=atk, sketch_enabled=True, sketch_margin=margin),
                )
            )
    return runs


def _build_quant_smoke(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Build 4 quick rxdelta model_poison sanity runs comparing FP32, q4 EF, q4 no-EF, and combined screening+q4.

    Args:
        base: Base ExperimentConfig carrying seed, rounds, dataset, and device.

    Returns:
        List of 4 (run_name, ExperimentConfig) pairs.
    """
    smoke_base = replace(
        base,
        topology="random",
        byzantine_frac=0.3,
        attack="model_poison",
        val_split="iid",
        eval_every=base.eval_every if base.eval_every <= 0 else min(base.eval_every, base.rounds),
        **_default_trustgraph_overrides(trustgraph_delta_mode="receiver"),
    )
    return [
        ("quant_smoke/model_poison__fp32", replace(smoke_base, sketch_enabled=False, quant_enabled=False)),
        (
            "quant_smoke/model_poison__q4_ef",
            replace(smoke_base, sketch_enabled=False, quant_enabled=True, quant_error_feedback=True),
        ),
        (
            "quant_smoke/model_poison__q4_noef",
            replace(smoke_base, sketch_enabled=False, quant_enabled=True, quant_error_feedback=False),
        ),
        (
            "quant_smoke/model_poison__sketch_q4_ef",
            replace(smoke_base, sketch_enabled=True, quant_enabled=True, quant_error_feedback=True),
        ),
    ]


def _build_quant_50k(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Build 10 50k ResNet-18 rxdelta runs comparing 4-bit compression alone vs. screening + 4-bit compression.

    Args:
        base: Base ExperimentConfig carrying seed and device.

    Returns:
        List of 10 (run_name, ExperimentConfig) pairs across five attack regimes.
    """
    base_50k = _default_resnet18_config(
        base,
        **_default_trustgraph_overrides(trustgraph_delta_mode="receiver"),
    )
    runs: list[tuple[str, ExperimentConfig]] = []
    for atk, byz_ep in _FIVE_ATTACKS:
        for sketch_on, tag in ((False, "q4_ef"), (True, "sketch_q4_ef")):
            runs.append(
                (
                    f"quant_50k/{atk}__{tag}",
                    replace(
                        base_50k,
                        attack=atk,
                        byz_local_epochs=byz_ep,
                        sketch_enabled=sketch_on,
                        quant_enabled=True,
                        quant_error_feedback=True,
                    ),
                )
            )
    return runs


def _build_v2_smoke(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Build 4 quick PeerSieve v2 sanity runs including adaptive nullspace spoof before/after commit-reveal.

    Args:
        base: Base ExperimentConfig carrying seed, rounds, dataset, and device.

    Returns:
        List of 4 (run_name, ExperimentConfig) pairs.
    """
    smoke_base = replace(
        base,
        topology="random",
        byzantine_frac=0.3,
        val_split="iid",
        eval_every=base.eval_every if base.eval_every <= 0 else min(base.eval_every, base.rounds),
        **_default_trustgraph_overrides(trustgraph_delta_mode="receiver"),
    )
    return [
        ("v2_smoke/model_poison__v2_q4_ef", replace(smoke_base, attack="model_poison", **_v2_q4_overrides())),
        (
            "v2_smoke/model_poison__v2_full",
            replace(smoke_base, attack="model_poison", **_v2_sketch_overrides(), **_v2_q4_overrides()),
        ),
        (
            "v2_smoke/adaptive_sketch_spoof__v1_det",
            replace(smoke_base, attack="adaptive_sketch_spoof", sketch_enabled=True, sketch_commit_reveal=False),
        ),
        (
            "v2_smoke/adaptive_sketch_spoof__v2_cr",
            replace(smoke_base, attack="adaptive_sketch_spoof", **_v2_sketch_overrides(), **_v2_q4_overrides()),
        ),
    ]


def _build_v2_50k(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Build 12 50k ResNet-18 rxdelta runs evaluating PeerSieve v2 q4_ef and unified sketch+q4_ef across 6 attacks.

    Args:
        base: Base ExperimentConfig carrying seed and device.

    Returns:
        List of 12 (run_name, ExperimentConfig) pairs.
    """
    base_50k = _default_resnet18_config(
        base,
        **_default_trustgraph_overrides(trustgraph_delta_mode="receiver"),
    )
    runs: list[tuple[str, ExperimentConfig]] = []
    for atk, byz_ep in _SIX_V2_ATTACKS:
        runs.append(
            (
                f"v2_50k/{atk}__v2_q4_ef",
                replace(base_50k, attack=atk, byz_local_epochs=byz_ep, sketch_enabled=False, **_v2_q4_overrides()),
            )
        )
        runs.append(
            (
                f"v2_50k/{atk}__v2_full",
                replace(base_50k, attack=atk, byz_local_epochs=byz_ep, **_v2_sketch_overrides(), **_v2_q4_overrides()),
            )
        )
    return runs


def _build_v2_baselines_50k(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Build 12 50k ResNet-18 rxdelta compression baseline runs (INT8 block and matched-budget Top-k + EF).

    Args:
        base: Base ExperimentConfig carrying seed and device.

    Returns:
        List of 12 (run_name, ExperimentConfig) pairs across none, model_poison, and alie.
    """
    base_50k = _default_resnet18_config(
        base,
        **_default_trustgraph_overrides(trustgraph_delta_mode="receiver"),
    )
    runs: list[tuple[str, ExperimentConfig]] = []
    q8_kw = {
        "quant_enabled": True,
        "quant_mode": "block_q8",
        "quant_bits": 8,
        "quant_error_feedback": True,
        "quant_preserve_small_tensors": True,
        "quant_analytical_verify_bound": True,
    }
    topk_kw = {
        "quant_enabled": True,
        "quant_mode": "topk",
        "quant_bits": 4,
        "quant_error_feedback": True,
        "quant_preserve_small_tensors": False,
        "quant_analytical_verify_bound": False,
        "quant_verify_tol_floor": 0.80,
    }
    for atk in ("none", "model_poison", "alie"):
        runs.append((f"v2_baselines_50k/{atk}__q8_ef", replace(base_50k, attack=atk, sketch_enabled=False, **q8_kw)))
        runs.append(
            (
                f"v2_baselines_50k/{atk}__v2_sketch_q8_ef",
                replace(base_50k, attack=atk, **_v2_sketch_overrides(), **q8_kw),
            )
        )
        runs.append(
            (f"v2_baselines_50k/{atk}__topk_ef", replace(base_50k, attack=atk, sketch_enabled=False, **topk_kw))
        )
        runs.append(
            (
                f"v2_baselines_50k/{atk}__v2_sketch_topk_ef",
                replace(base_50k, attack=atk, **_v2_sketch_overrides(), **topk_kw),
            )
        )
    return runs


def _build_v2_adaptive_50k(base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Build 4 50k ResNet-18 rxdelta runs testing adaptive_sketch_spoof against v1 deterministic vs. v2 commit-reveal.

    Args:
        base: Base ExperimentConfig carrying seed and device.

    Returns:
        List of 4 (run_name, ExperimentConfig) pairs.
    """
    base_50k = _default_resnet18_config(
        base,
        attack="adaptive_sketch_spoof",
        **_default_trustgraph_overrides(trustgraph_delta_mode="receiver"),
    )
    return [
        (
            "v2_adaptive_50k/adaptive_sketch_spoof__v1_det_fp32",
            replace(base_50k, sketch_enabled=True, sketch_commit_reveal=False, quant_enabled=False),
        ),
        (
            "v2_adaptive_50k/adaptive_sketch_spoof__v2_cr_fp32",
            replace(base_50k, **_v2_sketch_overrides(), quant_enabled=False),
        ),
        (
            "v2_adaptive_50k/adaptive_sketch_spoof__v1_det_q4",
            replace(
                base_50k,
                sketch_enabled=True,
                sketch_commit_reveal=False,
                quant_enabled=True,
                quant_error_feedback=True,
            ),
        ),
        (
            "v2_adaptive_50k/adaptive_sketch_spoof__v2_full_q4",
            replace(base_50k, **_v2_sketch_overrides(), **_v2_q4_overrides()),
        ),
    ]


SUITES: dict[str, Callable[[ExperimentConfig], list[tuple[str, ExperimentConfig]]]] = {
    "ablation_smoke": _build_ablation_smoke,
    "ablation_50k_rxdelta": _build_ablation_50k_rxdelta,
    "ablation_50k_sender": _build_ablation_50k_sender,
    "screening_smoke": _build_screening_smoke,
    "screening_50k": _build_screening_50k,
    "screening_50k_sender": _build_screening_50k_sender,
    "screening_margin_sweep": _build_screening_margin_sweep,
    "quant_smoke": _build_quant_smoke,
    "quant_50k": _build_quant_50k,
    "v2_smoke": _build_v2_smoke,
    "v2_50k": _build_v2_50k,
    "v2_baselines_50k": _build_v2_baselines_50k,
    "v2_adaptive_50k": _build_v2_adaptive_50k,
}


def build_suite_runs(suite: str, base: ExperimentConfig) -> list[tuple[str, ExperimentConfig]]:
    """Return the ordered list of (run_name, config) entries for a Phase 2 screening suite.

    Args:
        suite: Suite key registered in SUITES.
        base: Base ExperimentConfig carrying shared execution settings.

    Returns:
        Ordered list of (run_name, ExperimentConfig) tuples.
    """
    if suite not in SUITES:
        raise ValueError(f"Unknown suite {suite!r}; expected one of {sorted(SUITES)}.")
    return SUITES[suite](base)
