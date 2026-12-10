from pathlib import Path

from experiments.phase1.run import build_cli_app
from experiments.phase2.suites import SUITES, build_suite_runs

__all__ = ["SUITES", "app", "build_suite_runs", "main"]

app = build_cli_app(
    name="peersieve-phase2-run",
    help_text="Run PeerSieve Phase 2 CountSketch screening and 4-bit compression experiments.",
    registry=SUITES,
    suite_builder=build_suite_runs,
    default_suite="screening_smoke",
    default_rounds=25,
    default_output_root=Path("outputs/phase2"),
    base_defaults={"sketch_enabled": True},
    sketch_help="Enable CountSketch pre-transfer screening.",
)


def main() -> None:
    """Run the Typer CLI for Phase 2 screening and compression experiments.

    Returns:
        None.
    """
    app()


if __name__ == "__main__":
    main()
