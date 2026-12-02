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


SUITES: dict[str, Callable[[ExperimentConfig], list[tuple[str, ExperimentConfig]]]] = {
    "screening_smoke": _build_screening_smoke,
    "screening_50k": _build_screening_50k,
    "screening_50k_sender": _build_screening_50k_sender,
    "screening_margin_sweep": _build_screening_margin_sweep,
    "quant_smoke": _build_quant_smoke,
    "quant_50k": _build_quant_50k,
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
