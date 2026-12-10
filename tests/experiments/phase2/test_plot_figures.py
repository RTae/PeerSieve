from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from experiments.phase2 import plot_figures


def test_phase2_plot_figures_cli_renders_wire_and_speedup_figures(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(plot_figures.app, ["--out-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    for stem in (
        "fig7-phase2-v100-wire-savings",
        "fig8-phase2-v100-ethernet-speedup",
        "fig9-phase2-octave-50k-screening",
        "fig10-phase2-v100-quant-wire-savings",
        "fig11-phase2-v100-quant-ethernet-speedup",
        "fig12-phase2-octave-50k-quant",
    ):
        assert (tmp_path / f"{stem}.png").exists()
        assert (tmp_path / f"{stem}.pdf").exists()
