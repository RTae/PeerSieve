from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from experiments.phase2 import export_v2_octave, plot_figures
from tests.experiments.phase2.test_export_v2 import populate_synthetic_v2_octave_outputs


def test_phase2_plot_figures_cli_renders_wire_and_speedup_figures(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_v2_octave"
    populate_synthetic_v2_octave_outputs(raw_dir, seeds=(42, 43))
    synth_v2_octave = tmp_path / "phase2_v2_octave_50k_3seed.json"
    export_v2_octave.export_v2_octave_json([raw_dir], synth_v2_octave, commit="6534789", slurm_jobs=["332081", "332082", "332083"])

    runner = CliRunner()
    res = runner.invoke(
        plot_figures.app,
        ["--out-dir", str(tmp_path / "figs"), "--data-octave-v2", str(synth_v2_octave)],
    )
    assert res.exit_code == 0, res.output
    for stem in (
        "fig0-peersieve-v2-protocol",
        "fig7-phase2-v100-wire-savings",
        "fig8-phase2-v100-ethernet-speedup",
        "fig9-phase2-octave-50k-screening",
        "fig10-phase2-v100-quant-wire-savings",
        "fig11-phase2-v100-quant-ethernet-speedup",
        "fig12-phase2-octave-50k-quant",
        "fig13-phase2-v2-v100-accuracy-wire",
        "fig14-phase2-v2-v100-adaptive-speedup",
        "fig15-phase2-v2-octave-50k",
        "fig16-phase2-ablation-v100-ethernet",
        "fig17-phase2-ablation-20peer-50k",
        "fig18-phase2-baselines-and-controls",
        "fig19-phase2-e2e-summary",
        "fig20-phase2-v100-bandwidth",
    ):
        assert (tmp_path / "figs" / f"{stem}.png").exists()
        assert (tmp_path / "figs" / f"{stem}.pdf").exists()
