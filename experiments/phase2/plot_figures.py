import json
from pathlib import Path
from typing import Annotated, Literal

import matplotlib.pyplot as plt
import numpy as np
import typer

from experiments.phase1 import figstyle as fs
from src.logging_utils import configure_logging, get_logger

__all__ = [
    "app",
    "main",
    "plot_phase2_ethernet_speedup",
    "plot_phase2_octave_50k",
    "plot_phase2_wire_savings",
]

logger = get_logger()
app = typer.Typer(
    name="peersieve-phase2-plot",
    help="Generate 300 dpi PNG and header-free PDF figures for Phase 2 CountSketch screening.",
    add_completion=False,
    pretty_exceptions_enable=False,
)


def _median_val(mapping: dict[str, object], key: str) -> float:
    """Return the scalar median value for a timing field from summary JSON.

    Args:
        mapping: Dictionary containing either a nested stats dict or float value.
        key: Key inside mapping to extract.

    Returns:
        Median scalar float (0.0 if absent).
    """
    raw = mapping.get(key, 0.0)
    if isinstance(raw, dict):
        return float(raw.get("median", 0.0))
    return float(raw)


def _extract_wire_series(
    runs_by_label: dict[str, dict[str, object]],
    specs: list[tuple[str, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Extract unscreened MB, screened payload MB, sketch MB, and savings percentages.

    Args:
        runs_by_label: Mapping from Phase 2 run label to run summary dictionary.
        specs: Ordered list of (run_label, tick_label) tuples.

    Returns:
        Tuple of (unscreened_mb, payload_mb, sketch_mb, savings_pcts).
    """
    unscreened_l, payload_l, sketch_l, sav_l = [], [], [], []
    for key, _ in specs:
        r = runs_by_label[key]
        sc = r["system_metrics"]["screening_metrics"]
        un_mb = float(sc["wire_mb_per_peer_round_unscreened"])
        pl_mb = float(sc["pulled_payload_mb_per_peer_round"])
        sk_mb = float(sc["sketch_mb_per_peer_round"])
        sc_tot = float(sc["wire_mb_per_peer_round_screened"])
        bw_sav = float(sc["bandwidth_saved_pct"])
        unscreened_l.append(un_mb)
        payload_l.append(pl_mb)
        sketch_l.append(sk_mb)
        sav_l.append(bw_sav)
        logger.info(
            "  {:34s}: unscreened={:6.2f} MB | screened={:6.2f} MB (payload={:6.2f}, sketch={:4.2f}) | saved={:6.2f}% | byz_scr={:5.1f}% | v_rej={}",
            key,
            un_mb,
            sc_tot,
            pl_mb,
            sk_mb,
            bw_sav,
            float(sc.get("byz_screened_out_pct", 0.0)),
            int(sc.get("verify_rejected_edges", 0)),
        )
    return np.array(unscreened_l), np.array(payload_l), np.array(sketch_l), sav_l


def _extract_timing_tuple(run: dict[str, object], *, screened: bool) -> tuple[float, float, float, float]:
    """Extract (compute_sec, screen_sec, sketch_net_sec, payload_plus_copy_sec) for one run.

    Args:
        run: Run summary dictionary.
        screened: Whether this run uses Phase 2 screening breakdown fields.

    Returns:
        Tuple of median per-peer seconds per round.
    """
    sm = run["system_metrics"]
    mt = sm["measured_transport_sec"]
    comp = (
        _median_val(sm, "train_sec_per_peer")
        + _median_val(sm, "val_grad_sec_per_peer")
        + _median_val(sm, "agg_sec_per_peer")
    )
    copy_sec = _median_val(mt, "d2h_sec_per_peer") + _median_val(mt, "h2d_sec_per_peer")
    if screened:
        sc = sm.get("screening_metrics", {})
        scr_sec = _median_val(sc, "sketch_sec_per_peer")
        sk_net = _median_val(mt, "net_sketch_sec_per_peer")
        pl_net = _median_val(mt, "net_payload_sec_per_peer")
        return comp, scr_sec, sk_net, pl_net + copy_sec
    net_sec = _median_val(mt, "net_sec_per_peer")
    return comp, 0.0, 0.0, net_sec + copy_sec


def plot_phase2_wire_savings(data: dict[str, object], out_dir: Path) -> None:
    """Plot Phase 2 V100 unscreened vs. screened bandwidth traffic per round (Figure 7).

    Args:
        data: Full parsed phase2_v100_screening_2node.json dataset.
        out_dir: Output directory for PNG and PDF figures.

    Returns:
        None.
    """
    runs_by_label = {str(r["label"]): r for r in data["runs"]}
    hw = data.get("hardware", {})
    gpu_name = str(hw.get("gpu", "Tesla V100-PCIE-16GB"))
    iface = str(hw.get("interface", "enp68s0f0"))
    speed = hw.get("link_speed_mbps", 1000)
    mtu = hw.get("mtu", 1500)
    nodes = "+".join(str(n) for n in data.get("nodes", ["ja3", "ja4"]))

    fig, (ax_4p, ax_2p) = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fs.light_grid(ax_4p, "y")
    fs.light_grid(ax_2p, "y")

    specs_4p = [
        ("4p_none_sender_sketch", "No Attack\n(sender)"),
        ("4p_label_flip_sender_sketch", "Label Flip\n(sender)"),
        ("4p_model_poison_sender_sketch", "Model Poison\n(sender)"),
        ("4p_random_noise_sender_sketch", "Random Noise\n(sender)"),
        ("4p_model_poison_rxdelta_sketch", "Model Poison\n(rxdelta)"),
        ("4p_sketch_spoof_rxdelta_sketch", "Sketch Spoof\n(rxdelta)"),
    ]
    logger.info("Fig. 7(a) Real 4-Peer V100 Bandwidth Traffic: Unscreened vs. PeerSieve Screened (MB/peer/round)")
    u4, pl4, sk4, sv4 = _extract_wire_series(runs_by_label, specs_4p)
    x4 = np.arange(len(specs_4p), dtype=float)
    bw4 = 0.34
    off4 = 0.19
    tot_sc4 = pl4 + sk4
    sk4_mb = float(np.mean(sk4))
    ax_4p.bar(
        x4 - off4,
        u4,
        width=bw4,
        color=fs.PALETTE["red_2"],
        edgecolor="black",
        linewidth=1.5,
        label="Unscreened Baseline",
        zorder=3,
    )
    ax_4p.bar(
        x4 + off4,
        tot_sc4,
        width=bw4,
        color=fs.PALETTE["blue_main"],
        edgecolor="black",
        linewidth=1.5,
        label=f"Screened (incl. {sk4_mb:.2f} MB sketch)",
        zorder=3,
    )
    for xi, sc_v, sv in zip(x4, tot_sc4, sv4):
        lbl = f"-{sv:.1f}%" if sv >= 0 else f"+{-sv:.1f}%"
        ax_4p.text(
            xi + off4 + 0.02,
            sc_v + 5.0,
            lbl,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=fs.PALETTE["blue_main"],
        )
    ax_4p.set_xticks(x4)
    ax_4p.set_xticklabels([lbl for _, lbl in specs_4p], fontsize=11.0)
    ax_4p.set_ylabel("Received traffic / round (MB)")
    ax_4p.set_title("(a) 4 Peers Across 2 V100 Nodes (Degree 3)", pad=10, fontweight="bold")
    ax_4p.set_ylim(0, max(u4) * 1.28)
    ax_4p.legend(loc="upper right", ncol=1, fontsize=10.5)

    specs_2p = [
        ("2p_none_sender_sketch", "No Attack\n(sender)"),
        ("2p_model_poison_sender_sketch", "Model Poison\n(sender)"),
        ("2p_model_poison_rxdelta_sketch", "Model Poison\n(rxdelta)"),
        ("2p_sketch_spoof_rxdelta_sketch", "Sketch Spoof\n(rxdelta)"),
    ]
    logger.info("Fig. 7(b) Real 2-Peer V100 Bandwidth Traffic: Unscreened vs. PeerSieve Screened (MB/peer/round)")
    u2, pl2, sk2, sv2 = _extract_wire_series(runs_by_label, specs_2p)
    x2 = np.arange(len(specs_2p), dtype=float)
    bw2 = 0.34
    off2 = 0.19
    tot_sc2 = pl2 + sk2
    sk2_mb = float(np.mean(sk2))
    ax_2p.bar(
        x2 - off2,
        u2,
        width=bw2,
        color=fs.PALETTE["red_2"],
        edgecolor="black",
        linewidth=1.5,
        label="Unscreened Baseline",
        zorder=3,
    )
    ax_2p.bar(
        x2 + off2,
        tot_sc2,
        width=bw2,
        color=fs.PALETTE["blue_main"],
        edgecolor="black",
        linewidth=1.5,
        label=f"Screened (incl. {sk2_mb:.2f} MB sketch)",
        zorder=3,
    )
    for xi, sc_v, sv in zip(x2, tot_sc2, sv2):
        lbl = f"-{sv:.1f}%" if sv >= 0 else f"+{-sv:.1f}%"
        ax_2p.text(
            xi + off2 + 0.02,
            sc_v + 1.8,
            lbl,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=fs.PALETTE["blue_main"] if sv >= 0 else fs.PALETTE["red_strong"],
        )
    ax_2p.set_xticks(x2)
    ax_2p.set_xticklabels([lbl for _, lbl in specs_2p], fontsize=11.0)
    ax_2p.set_ylabel("Received traffic / round (MB)")
    ax_2p.set_title("(b) Dedicated 1 Peer / V100 (Degree 1)", pad=10, fontweight="bold")
    ax_2p.set_ylim(0, max(u2) * 1.28)
    ax_2p.legend(loc="upper right", ncol=1, fontsize=10.5)

    top = fs.header(
        fig,
        "Pre-Transfer CountSketch Screening Bandwidth Savings on Multi-Node V100",
        f"2x {gpu_name} ({nodes}, {iface} {speed} Mb/s MTU {mtu}, ResNet-18, 2,500 images/peer, 25 rounds, seed 42)",
    )
    bot = fs.footnote(
        fig,
        "CountSketch screening + circuit-breaker quarantine cuts 4p bandwidth by 30.4-52.1% under attacks and 2p bandwidth by 91.3-99.6% (0.0% Byz accept on sketch_spoof).",
    )
    fig.subplots_adjust(left=0.065, right=0.985, top=top - 0.08, bottom=bot + 0.90 / 6.8, wspace=0.20)
    fs.save(fig, out_dir, "fig7-phase2-v100-wire-savings")


def plot_phase2_ethernet_speedup(
    p1_data: dict[str, object],
    p2_data: dict[str, object],
    out_dir: Path,
) -> None:
    """Plot Phase 1 unscreened vs. Phase 2 screened V100 round time on 1 Gb/s Ethernet (Figure 8).

    Args:
        p1_data: Full parsed phase1_v100_distributed_2node.json dataset.
        p2_data: Full parsed phase2_v100_screening_2node.json dataset.
        out_dir: Output directory for PNG and PDF figures.

    Returns:
        None.
    """
    p1_by_label = {str(r["label"]): r for r in p1_data["runs"]}
    p2_by_label = {str(r["label"]): r for r in p2_data["runs"]}
    hw = p2_data.get("hardware", {})
    gpu_name = str(hw.get("gpu", "Tesla V100-PCIE-16GB"))
    iface = str(hw.get("interface", "enp68s0f0"))
    speed = hw.get("link_speed_mbps", 1000)
    mtu = hw.get("mtu", 1500)
    nodes = "+".join(str(n) for n in p2_data.get("nodes", ["ja3", "ja4"]))

    def _resolve(ref: str) -> dict[str, object]:
        """Resolve a prefixed Phase 1 or Phase 2 run reference to its summary dictionary.

        Args:
            ref: Reference formatted as 'p1:<label>' or 'p2:<label>'.

        Returns:
            Run summary dictionary matching the label.
        """
        src, lbl = ref.split(":", 1)
        return p1_by_label[lbl] if src == "p1" else p2_by_label[lbl]

    fig, (ax_4p, ax_2p) = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fs.light_grid(ax_4p, "y")
    fs.light_grid(ax_2p, "y")

    specs_4p = [
        ("p1:4p_none_sender", "4p_none_sender_sketch", "No Attack\n(sender)"),
        ("p1:4p_label_flip_sender", "4p_label_flip_sender_sketch", "Label Flip\n(sender)"),
        ("p1:4p_model_poison_sender", "4p_model_poison_sender_sketch", "Model Poison\n(sender)"),
        ("p1:4p_random_noise_sender", "4p_random_noise_sender_sketch", "Random Noise\n(sender)"),
        ("p1:4p_model_poison_rxdelta", "4p_model_poison_rxdelta_sketch", "Model Poison\n(rxdelta)"),
        ("p2:4p_sketch_spoof_rxdelta_unscreened", "4p_sketch_spoof_rxdelta_sketch", "Sketch Spoof\n(rxdelta)"),
    ]
    logger.info("Fig. 8(a) Real 4-Peer V100 Round Time: Unscreened vs. PeerSieve Screened (seconds)")
    u4_c, u4_tx = [], []
    s4_c, s4_scr, s4_skn, s4_pln = [], [], [], []
    for un_ref, sc_lbl, _ in specs_4p:
        uc, _, _, utx = _extract_timing_tuple(_resolve(un_ref), screened=False)
        sc, sscr, sskn, spln = _extract_timing_tuple(p2_by_label[sc_lbl], screened=True)
        u4_c.append(uc)
        u4_tx.append(utx)
        s4_c.append(sc)
        s4_scr.append(sscr)
        s4_skn.append(sskn)
        s4_pln.append(spln)
        u_tot = uc + utx
        s_tot = sc + sscr + sskn + spln
        delta_pct = 100.0 * (s_tot - u_tot) / max(u_tot, 1e-9)
        logger.info(
            "  {:34s}: unscr={:.3f}s (comp={:.3f}, tx={:.3f}) -> scr={:.3f}s (comp={:.3f}, scr={:.3f}, sk_net={:.3f}, pl_tx={:.3f}, delta={:+.1f}%)",
            sc_lbl,
            u_tot,
            uc,
            utx,
            s_tot,
            sc,
            sscr,
            sskn,
            spln,
            delta_pct,
        )

    specs_2p: list[tuple[str | None, str, str]] = [
        ("p1:2p_none_sender", "2p_none_sender_sketch", "No Attack\n(sender)"),
        ("p1:2p_model_poison_sender", "2p_model_poison_sender_sketch", "Model Poison\n(sender)"),
        ("p1:2p_model_poison_rxdelta", "2p_model_poison_rxdelta_sketch", "Model Poison\n(rxdelta)"),
        (None, "2p_sketch_spoof_rxdelta_sketch", "Sketch Spoof\n(rxdelta, scr.)"),
    ]
    rows_2p: list[tuple[str | None, str, tuple[float, float, float, float], tuple[float, float, float, float] | None]] = []
    ov_vals: list[float] = list((np.array(s4_scr) + np.array(s4_skn)).tolist())
    for un_ref, sc_lbl, _ in specs_2p:
        scr_tuple = _extract_timing_tuple(p2_by_label[sc_lbl], screened=True)
        ov_vals.append(scr_tuple[1] + scr_tuple[2])
        un_tuple = _extract_timing_tuple(_resolve(un_ref), screened=False) if un_ref is not None else None
        rows_2p.append((un_ref, sc_lbl, scr_tuple, un_tuple))
    ov_min = min(ov_vals)
    ov_max = max(ov_vals)

    u4_c_a, u4_tx_a = np.array(u4_c), np.array(u4_tx)
    s4_c_a = np.array(s4_c)
    s4_ov_a = np.array(s4_scr) + np.array(s4_skn)
    s4_pln_a = np.array(s4_pln)
    x4 = np.arange(len(specs_4p), dtype=float)
    bw4 = 0.34
    off4 = 0.19

    ax_4p.bar(x4 - off4, u4_c_a, width=bw4, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, label="V100 Compute", zorder=3)
    ax_4p.bar(x4 - off4, u4_tx_a, bottom=u4_c_a, width=bw4, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.5, label="Unscreened TCP + PCIe", zorder=3)

    ax_4p.bar(x4 + off4, s4_c_a, width=bw4, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
    ax_4p.bar(
        x4 + off4,
        s4_ov_a,
        bottom=s4_c_a,
        width=bw4,
        color=fs.PALETTE["green_3"],
        edgecolor="black",
        linewidth=1.5,
        label=f"CountSketch Overhead ({ov_min:.2f}-{ov_max:.2f} s)",
        zorder=3,
    )
    ax_4p.bar(x4 + off4, s4_pln_a, bottom=s4_c_a + s4_ov_a, width=bw4, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.5, label="Screened Payload TCP + PCIe", zorder=3)

    u4_tot = u4_c_a + u4_tx_a
    s4_tot = s4_c_a + s4_ov_a + s4_pln_a
    for xi, ut, st, sc_b, sc_ov, sc_p in zip(x4, u4_tot, s4_tot, s4_c_a, s4_ov_a, s4_pln_a):
        ax_4p.text(xi - off4, ut + 0.10, f"{ut:.2f}s", ha="center", va="bottom", fontsize=9.2, color=fs.INK)
        diff = 100.0 * (st - ut) / max(ut, 1e-9)
        col = fs.PALETTE["blue_main"] if diff <= -5.0 else fs.INK
        ax_4p.text(xi + off4, st + 0.10, f"{st:.2f}s", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=col)
        if diff <= -5.0:
            ax_4p.text(
                xi + off4,
                sc_b + sc_ov + sc_p * 0.5,
                f"{diff:.1f}%",
                ha="center",
                va="center",
                fontsize=9.2,
                fontweight="bold",
                color="white",
            )

    ax_4p.set_xticks(x4)
    ax_4p.set_xticklabels([lbl for _, _, lbl in specs_4p], fontsize=11.0)
    ax_4p.set_ylabel("Median Per-Peer Round Time (seconds)")
    ax_4p.set_title("(a) 4 Peers Across 2 V100 Nodes (Degree 3)", pad=10, fontweight="bold")
    ax_4p.set_ylim(0, max(max(u4_tot), max(s4_tot)) * 1.35)
    ax_4p.legend(loc="upper right", ncol=2, fontsize=9.5, columnspacing=1.0, handletextpad=0.5)

    logger.info("Fig. 8(b) Real 2-Peer V100 Round Time: Unscreened vs. PeerSieve Screened (seconds)")
    x2 = np.arange(len(specs_2p), dtype=float)
    bw2 = 0.34
    off2 = 0.19
    ymax2 = 0.0
    for idx, (un_ref, sc_lbl, scr_tuple, un_tuple) in enumerate(rows_2p):
        sc, sscr, sskn, spln = scr_tuple
        sov = sscr + sskn
        st = sc + sov + spln
        ymax2 = max(ymax2, st)
        diff2 = 0.0
        if un_tuple is not None:
            uc, _, _, utx = un_tuple
            ut = uc + utx
            diff2 = 100.0 * (st - ut) / max(ut, 1e-9)
            ymax2 = max(ymax2, ut)
            ax_2p.bar(idx - off2, uc, width=bw2, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
            ax_2p.bar(idx - off2, utx, bottom=uc, width=bw2, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.5, zorder=3)
            ax_2p.text(idx - off2, ut + 0.04, f"{ut:.2f}s", ha="center", va="bottom", fontsize=9.2, color=fs.INK)
            sx = idx + off2
            logger.info(
                "  {:34s}: unscr={:.3f}s -> scr={:.3f}s (comp={:.3f}, scr={:.3f}, sk_net={:.3f}, pl_tx={:.3f}, delta={:+.1f}%)",
                sc_lbl,
                ut,
                st,
                sc,
                sscr,
                sskn,
                spln,
                diff2,
            )
        else:
            sx = float(idx)
            logger.info(
                "  {:34s}: scr={:.3f}s (comp={:.3f}, scr={:.3f}, sk_net={:.3f}, pl_tx={:.3f}, no unscr baseline)",
                sc_lbl,
                st,
                sc,
                sscr,
                sskn,
                spln,
            )
        ax_2p.bar(sx, sc, width=bw2, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
        ax_2p.bar(sx, sov, bottom=sc, width=bw2, color=fs.PALETTE["green_3"], edgecolor="black", linewidth=1.5, zorder=3)
        if spln > 1e-9:
            ax_2p.bar(sx, spln, bottom=sc + sov, width=bw2, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.5, zorder=3)
        if un_ref is not None and diff2 <= -5.0:
            ax_2p.text(
                sx,
                st + 0.04,
                f"{st:.2f}s\n({diff2:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color=fs.PALETTE["blue_main"],
            )
        else:
            ax_2p.text(sx, st + 0.04, f"{st:.2f}s", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.INK)

    ax_2p.set_xticks(x2)
    ax_2p.set_xticklabels([lbl for _, _, lbl in specs_2p], fontsize=11.0)
    ax_2p.set_ylabel("Median Per-Peer Round Time (seconds)")
    ax_2p.set_title("(b) Dedicated 1 Peer / V100 (Degree 1)", pad=10, fontweight="bold")
    ax_2p.set_ylim(0, ymax2 * 1.32)

    top = fs.header(
        fig,
        "Per-Peer Round Time Breakdown Over Real 1 Gb/s Ethernet (Unscreened vs. Screened)",
        f"2x {gpu_name} ({nodes}, {iface} {speed} Mb/s MTU {mtu}, ResNet-18, 2,500 images/peer, 25 rounds, seed 42)",
    )
    bot = fs.footnote(
        fig,
        "CountSketch (0.04-0.10 s GPU compute) + quarantine cuts 4p quarantined-attack round time by 17.8-27.8% (-49% to -50% TCP) and 2p attack round time by 27.4-43.9% (0.005 s TCP).",
    )
    fig.subplots_adjust(left=0.060, right=0.985, top=top - 0.08, bottom=bot + 0.90 / 6.8, wspace=0.20)
    fs.save(fig, out_dir, "fig8-phase2-v100-ethernet-speedup")


def plot_phase2_octave_50k(octave_data: dict[str, object], out_dir: Path) -> None:
    """Plot 20-peer 3-seed 50k CountSketch wire savings and margin sensitivity (Figure 9).

    Args:
        octave_data: Full parsed phase2_octave_50k_3seed.json dataset.
        out_dir: Output directory for PNG and PDF figures.

    Returns:
        None.
    """
    hw = octave_data.get("hardware", {})
    gpu_name = str(hw.get("gpu", "NVIDIA A100-PCIE-40GB"))
    gpus_per_job = int(hw.get("gpus_per_job", 4))
    node = str(octave_data.get("node", "octave"))
    total_runs = int(octave_data.get("total_runs", 84))

    suites = octave_data["suites"]
    rx_agg = {(str(r["attack"]), bool(r["sketch_enabled"])): r for r in suites["screening_50k"]["aggregated"]}
    tx_agg = {(str(r["attack"]), bool(r["sketch_enabled"])): r for r in suites["screening_50k_sender"]["aggregated"]}
    mg_agg = {(str(r["attack"]), float(r["sketch_margin"])): r for r in suites["screening_margin_sweep"]["aggregated"]}

    fig, (ax_wire, ax_margin) = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fs.light_grid(ax_wire, "y")
    fs.light_grid(ax_margin, "y")

    specs_50k = [
        ("none", "No Attack"),
        ("label_flip_all", "Label Flip"),
        ("model_poison", "Model Poison"),
        ("random_noise", "Random Noise"),
        ("sketch_spoof", "Sketch Spoof"),
    ]
    tx_unscr, tx_scr, rx_unscr, rx_scr, rx_sav = [], [], [], [], []
    logger.info("Fig. 9(a) 20-Peer 50k Wire Traffic: sender vs. rxdelta (MB/peer/round, 3 seeds)")
    for atk, _ in specs_50k:
        tx_u = tx_agg[(atk, False)]
        tx_s = tx_agg[(atk, True)]
        rx_u = rx_agg[(atk, False)]
        rx_s = rx_agg[(atk, True)]
        tx_u_mb = float(tx_u["wire_unscreened_mb"])
        tx_s_mb = float(tx_s["wire_screened_mb"])
        rx_u_mb = float(rx_u["wire_unscreened_mb"])
        rx_s_mb = float(rx_s["wire_screened_mb"])
        sav_pct = float(rx_s["bandwidth_saved_pct_mean"])
        tx_unscr.append(tx_u_mb)
        tx_scr.append(tx_s_mb)
        rx_unscr.append(rx_u_mb)
        rx_scr.append(rx_s_mb)
        rx_sav.append(sav_pct)
        logger.info(
            "  {:15s}: sender {:.2f} -> {:.2f} MB ({:.1f}% saved, acc={:.2f}%) | rxdelta {:.2f} -> {:.2f} MB ({:.1f}% saved, acc={:.2f}%)",
            atk,
            tx_u_mb,
            tx_s_mb,
            float(tx_s["bandwidth_saved_pct_mean"]),
            float(tx_s["acc_mean"]),
            rx_u_mb,
            rx_s_mb,
            sav_pct,
            float(rx_s["acc_mean"]),
        )

    x5 = np.arange(len(specs_50k), dtype=float)
    bw = 0.19
    series_bars = [
        (-0.31, np.array(tx_unscr), fs.PALETTE["red_2"], "sender Unscreened"),
        (-0.11, np.array(tx_scr), fs.PALETTE["green_3"], "sender Screened"),
        (+0.10, np.array(rx_unscr), fs.PALETTE["neutral"], "rxdelta Unscreened"),
        (+0.33, np.array(rx_scr), fs.PALETTE["blue_main"], "rxdelta Screened (PeerSieve)"),
    ]
    for offset, vals, col, lbl in series_bars:
        ax_wire.bar(x5 + offset, vals, width=bw, color=col, edgecolor="black", linewidth=1.5, label=lbl, zorder=3)

    for xi, rx_s_v, sv in zip(x5, rx_scr, rx_sav):
        ax_wire.text(
            xi + 0.34,
            rx_s_v + 8.0,
            f"-{sv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=fs.PALETTE["blue_main"],
        )

    ax_wire.set_xticks(x5)
    ax_wire.set_xticklabels([lbl for _, lbl in specs_50k], fontsize=11.0)
    ax_wire.set_ylabel("Received traffic / round (MB)")
    ax_wire.set_title("(a) 20-Peer Wire Traffic: sender vs. rxdelta (5 Attacks)", pad=10, fontweight="bold")
    ax_wire.set_ylim(0, max(tx_unscr) * 1.24)
    ax_wire.legend(loc="upper right", ncol=2, fontsize=9.8, columnspacing=1.1, handletextpad=0.5)

    margins = [0.0, 0.005, 0.01, 0.02]
    x_m = np.arange(len(margins), dtype=float)
    bw_m, bw_s, bz_m, bz_s, fp_m, fp_s = [], [], [], [], [], []
    logger.info("Fig. 9(b) rxdelta Screening Margin Sweep under Model Poisoning (3 seeds)")
    for m in margins:
        row = mg_agg[("model_poison", m)]
        bw_m.append(float(row["bandwidth_saved_pct_mean"]))
        bw_s.append(float(row["bandwidth_saved_pct_std"]))
        bz_m.append(float(row["byz_accept_mean"]))
        bz_s.append(float(row["byz_accept_std"]))
        fp_m.append(float(row["fpr_mean"]))
        fp_s.append(float(row["fpr_std"]))
        logger.info(
            "  m={:.3f}: bw_saved={:.2f}±{:.2f}% | byz_accept={:.2f}±{:.2f}% | fpr={:.2f}±{:.2f}% | acc={:.2f}%",
            m,
            bw_m[-1],
            bw_s[-1],
            bz_m[-1],
            bz_s[-1],
            fp_m[-1],
            fp_s[-1],
            float(row["acc_mean"]),
        )

    bw_ma, bw_sa = np.array(bw_m), np.array(bw_s)
    bz_ma, bz_sa = np.array(bz_m), np.array(bz_s)
    fp_ma, fp_sa = np.array(fp_m), np.array(fp_s)
    unscr_fpr = float(rx_agg[("model_poison", False)]["fpr_mean"])

    curve_specs = [
        (bw_ma, bw_sa, fs.PALETTE["blue_main"], "o", "-", "BW Saved (%)"),
        (bz_ma, bz_sa, fs.PALETTE["teal"], "D", "-.", "Byzantine Accept (%)"),
        (fp_ma, fp_sa, fs.PALETTE["red_strong"], "^", "--", "Cumulative FPR (%)"),
    ]
    for vals, errs, col, marker, ls, lbl in curve_specs:
        ax_margin.fill_between(x_m, vals - errs, vals + errs, color=col, alpha=0.14, zorder=2)
        ax_margin.plot(x_m, vals, color=col, marker=marker, linestyle=ls, linewidth=2.5, markersize=8.5, label=lbl, zorder=4)

    ax_margin.axhline(
        unscr_fpr,
        color=fs.PALETTE["gray"],
        linestyle=":",
        linewidth=1.8,
        label=f"Unscreened FPR ({unscr_fpr:.1f}%)",
        zorder=2,
    )

    # Place endpoint value labels cleanly outside points without touching adjacent lines.
    ax_margin.text(x_m[0], bw_ma[0] + 2.2, f"{bw_ma[0]:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.PALETTE["blue_main"])
    ax_margin.text(x_m[-1], bw_ma[-1] + 2.4, f"{bw_ma[-1]:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.PALETTE["blue_main"])
    ax_margin.text(x_m[0], bz_ma[0] + 2.0, f"{bz_ma[0]:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.PALETTE["teal"])
    ax_margin.text(x_m[-1], bz_ma[-1] - 2.3, f"{bz_ma[-1]:.1f}%", ha="center", va="top", fontsize=9.2, fontweight="bold", color=fs.PALETTE["teal"])
    ax_margin.text(x_m[0], fp_ma[0] + 1.8, f"{fp_ma[0]:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.PALETTE["red_strong"])
    ax_margin.text(x_m[-1], fp_ma[-1] + 1.8, f"{fp_ma[-1]:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.PALETTE["red_strong"])

    ax_margin.set_xticks(x_m)
    ax_margin.set_xticklabels([f"{m:.3f}" for m in margins], fontsize=11.0)
    ax_margin.set_xlabel("CountSketch screening margin $m$")
    ax_margin.set_ylabel("Share across 25 rounds (%)")
    ax_margin.set_title("(b) rxdelta Screening Margin Sweep (Model Poison)", pad=10, fontweight="bold")
    ax_margin.set_xlim(-0.34, 3.34)
    ax_margin.set_ylim(0, 56)
    ax_margin.legend(loc="upper center", ncol=2, fontsize=9.2, columnspacing=1.0, handletextpad=0.5)

    top = fs.header(
        fig,
        "Full 20-Peer 50k CountSketch Screening and Margin Sensitivity",
        f"{gpus_per_job}x {gpu_name} ({node}, {total_runs} LocalTransport runs, ResNet-18, 2,500 images/peer, 25 rounds, 3 seeds)",
    )
    bot = fs.footnote(
        fig,
        "Panel (a): rxdelta + screening cuts attack wire by 20.2-42.6% (0.0% Byz accept on sketch_spoof) with +1.4 to +4.5 pp higher Final Acc than sender screened.",
        "Panel (b): widening margin m to 0.020 restores cumulative FPR to unscreened 9.1% while Final Acc stays 90.6-90.9%.",
    )
    fig.subplots_adjust(left=0.060, right=0.985, top=top - 0.08, bottom=bot + 0.90 / 6.8, wspace=0.20)
    fs.save(fig, out_dir, "fig9-phase2-octave-50k-screening")


@app.command()
def plot_cli(
    data_phase1: Annotated[Path, typer.Option(help="Committed Phase 1 multi-node V100 Ethernet JSON dataset.")] = Path("report/data/phase1_v100_distributed_2node.json"),
    data_phase2: Annotated[Path, typer.Option(help="Committed Phase 2 multi-node V100 screening JSON dataset.")] = Path("report/data/phase2_v100_screening_2node.json"),
    data_octave: Annotated[Path, typer.Option(help="Committed Phase 2 20-peer 50k 3-seed octave JSON dataset.")] = Path("report/data/phase2_octave_50k_3seed.json"),
    out_dir: Annotated[Path, typer.Option(help="Output directory for PNG and header-free PDF figures.")] = Path("report/figures"),
    log_level: Annotated[Literal["DEBUG", "INFO", "WARNING", "ERROR"], typer.Option(help="Minimum loguru log level.")] = "INFO",
) -> None:
    """Load committed V100 and octave datasets and generate Phase 2 screening figures."""
    configure_logging(level=log_level)
    p1_data = json.loads(data_phase1.read_text(encoding="utf-8"))
    p2_data = json.loads(data_phase2.read_text(encoding="utf-8"))
    octave_data = json.loads(data_octave.read_text(encoding="utf-8"))

    fs.apply("compact")
    plot_phase2_wire_savings(p2_data, out_dir)
    plot_phase2_ethernet_speedup(p1_data, p2_data, out_dir)
    plot_phase2_octave_50k(octave_data, out_dir)


def main() -> None:
    """Run the Typer CLI for Phase 2 figure generation.

    Returns:
        None.
    """
    app()


if __name__ == "__main__":
    main()
