import json
from pathlib import Path
from typing import Annotated, Literal

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import typer

from experiments.phase1 import figstyle as fs
from src.logging_utils import configure_logging, get_logger

__all__ = [
    "app",
    "main",
    "plot_phase2_ethernet_speedup",
    "plot_phase2_octave_50k",
    "plot_phase2_octave_quant_50k",
    "plot_phase2_quant_ethernet_speedup",
    "plot_phase2_quant_wire_savings",
    "plot_phase2_v2_octave_50k",
    "plot_phase2_v2_protocol_diagram",
    "plot_phase2_v2_v100_accuracy_wire",
    "plot_phase2_v2_v100_adaptive_speedup",
    "plot_phase2_wire_savings",
]

logger = get_logger()
app = typer.Typer(
    name="peersieve-phase2-plot",
    help="Generate 300 dpi PNG and header-free PDF figures for Phase 2 CountSketch screening and 4-bit compression.",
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


def _v100_hardware_meta(data: dict[str, object]) -> tuple[str, str, int, int, str]:
    """Extract hardware and NIC metadata strings from a V100 run summary JSON.

    Args:
        data: Parsed V100 JSON dataset containing hardware and nodes fields.

    Returns:
        Tuple of (gpu_name, iface, speed_mbps, mtu, nodes_str).
    """
    hw = data.get("hardware", {})
    gpu_name = str(hw.get("gpu", "Tesla V100-PCIE-16GB"))
    iface = str(hw.get("interface", "enp68s0f0"))
    speed = int(hw.get("link_speed_mbps", 1000))
    mtu = int(hw.get("mtu", 1500))
    nodes = "+".join(str(n) for n in data.get("nodes", ["ja3", "ja4"]))
    return gpu_name, iface, speed, mtu, nodes


def _extract_timing_tuple(run: dict[str, object]) -> tuple[float, float, float, float]:
    """Extract (compute_sec, codec_and_screen_sec, sketch_net_sec, payload_plus_copy_sec) for one run.

    Args:
        run: Run summary dictionary from Phase 1, Contribution 1, or Contribution 2 JSON.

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
    sc = sm.get("screening_metrics", {})
    cm = sm.get("compression_metrics", {})
    scr_q_sec = _median_val(sc, "sketch_sec_per_peer") + _median_val(cm, "quant_sec_per_peer")
    sk_net = _median_val(mt, "net_sketch_sec_per_peer")
    pl_net = (
        _median_val(mt, "net_payload_sec_per_peer")
        if "net_payload_sec_per_peer" in mt
        else _median_val(mt, "net_sec_per_peer")
    )
    return comp, scr_q_sec, sk_net, pl_net + copy_sec


def _extract_three_part_timing(run: dict[str, object]) -> tuple[float, float, float]:
    """Group timing components into (compute_sec, overhead_sec, payload_plus_copy_sec).

    Args:
        run: Run summary dictionary from Phase 1, Contribution 1, or Contribution 2 JSON.

    Returns:
        Tuple of median per-peer seconds per round.
    """
    comp, scr_q_sec, sk_net, pl_copy_sec = _extract_timing_tuple(run)
    return comp, scr_q_sec + sk_net, pl_copy_sec


def plot_phase2_wire_savings(data: dict[str, object], out_dir: Path) -> None:
    """Plot Phase 2 V100 unscreened vs. screened bandwidth traffic per round (Figure 7).

    Args:
        data: Full parsed phase2_v100_screening_2node.json dataset.
        out_dir: Output directory for PNG and PDF figures.

    Returns:
        None.
    """
    runs_by_label = {str(r["label"]): r for r in data["runs"]}
    gpu_name, iface, speed, mtu, nodes = _v100_hardware_meta(data)

    fig, (ax_4p, ax_2p) = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fs.light_grid(ax_4p, "y")
    fs.light_grid(ax_2p, "y")

    specs_4p = [
        ("4p_none_sender_sketch", "No Attack\n(sender)"),
        ("4p_label_flip_sender_sketch", "Label Flip\n(sender)"),
        ("4p_model_poison_sender_sketch", "Model Poison\n(sender)"),
        ("4p_random_noise_sender_sketch", "Random Noise\n(sender)"),
        ("4p_model_poison_rxdelta_sketch", "Model Poison\n(rxdelta)"),
        ("4p_sketch_spoof_rxdelta_sketch", "Sketch Forgery\n(rxdelta)"),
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
        ("2p_sketch_spoof_rxdelta_sketch", "Sketch Forgery\n(rxdelta)"),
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
    atk_sv4 = sv4[1:]
    atk_sv2 = sv2[1:]
    bot = fs.footnote(
        fig,
        (
            f"CountSketch screening + circuit-breaker quarantine cuts plotted 4p attack bandwidth by "
            f"{min(atk_sv4):.1f}-{max(atk_sv4):.1f}% and 2p bandwidth by {min(atk_sv2):.1f}-{max(atk_sv2):.1f}% "
            "(0.0% Byzantine acceptance on sketch forgery)."
        ),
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
    gpu_name, iface, speed, mtu, nodes = _v100_hardware_meta(p2_data)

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
        ("p2:4p_sketch_spoof_rxdelta_unscreened", "4p_sketch_spoof_rxdelta_sketch", "Sketch Forgery\n(rxdelta)"),
    ]
    logger.info("Fig. 8(a) Real 4-Peer V100 Round Time: Unscreened vs. PeerSieve Screened (seconds)")
    u4_c, u4_tx = [], []
    s4_c, s4_scr, s4_skn, s4_pln = [], [], [], []
    for un_ref, sc_lbl, _ in specs_4p:
        uc, _, _, utx = _extract_timing_tuple(_resolve(un_ref))
        sc, sscr, sskn, spln = _extract_timing_tuple(p2_by_label[sc_lbl])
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
        (None, "2p_sketch_spoof_rxdelta_sketch", "Sketch Forgery\n(rxdelta, C1 only)"),
    ]
    rows_2p: list[tuple[str | None, str, tuple[float, float, float, float], tuple[float, float, float, float] | None]] = []
    ov_vals: list[float] = list((np.array(s4_scr) + np.array(s4_skn)).tolist())
    for un_ref, sc_lbl, _ in specs_2p:
        scr_tuple = _extract_timing_tuple(p2_by_label[sc_lbl])
        ov_vals.append(scr_tuple[1] + scr_tuple[2])
        un_tuple = _extract_timing_tuple(_resolve(un_ref)) if un_ref is not None else None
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

    ax_4p.bar(x4 - off4, u4_c_a, width=bw4, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, label="GPU Compute", zorder=3)
    ax_4p.bar(x4 - off4, u4_tx_a, bottom=u4_c_a, width=bw4, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.5, label="Transfer: Baseline (FP32)", zorder=3)

    ax_4p.bar(x4 + off4, s4_c_a, width=bw4, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
    ax_4p.bar(
        x4 + off4,
        s4_ov_a,
        bottom=s4_c_a,
        width=bw4,
        color=fs.PALETTE["green_3"],
        edgecolor="black",
        linewidth=1.5,
        label="Screening Overhead",
        zorder=3,
    )
    ax_4p.bar(x4 + off4, s4_pln_a, bottom=s4_c_a + s4_ov_a, width=bw4, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.5, label="Transfer: C1 (Screening)", zorder=3)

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
        f"Transfer includes Stage 3 TCP + PCIe copies; Screening Overhead ({ov_min:.2f}-{ov_max:.2f} s) includes GPU hashing + Stage 1 sketch TCP. Cuts 4p attack round time 17.8-27.8% and 2p 27.4-43.9%.",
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
        ("sketch_spoof", "Sketch Forgery"),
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
    ax_wire.set_title("(a) 20-Peer Network Traffic: sender vs. rxdelta (5 Attacks)", pad=10, fontweight="bold")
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
        (bw_ma, bw_sa, fs.PALETTE["blue_main"], "o", "-", "Bandwidth Saved (%)"),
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
    ax_margin.set_title("(b) Receiver-Anchored Margin Sweep (Model Poisoning)", pad=10, fontweight="bold")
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
        "Panel (a): rxdelta + screening cuts attack traffic by 20.2-42.6% (0.0% Byzantine acceptance on sketch forgery) with +1.4 to +4.5 pp higher Final Acc than sender screened.",
        "Panel (b): widening margin m to 0.020 restores cumulative FPR to unscreened 9.1% while Final Acc stays 90.6-90.9%.",
    )
    fig.subplots_adjust(left=0.060, right=0.985, top=top - 0.08, bottom=bot + 0.90 / 6.8, wspace=0.20)
    fs.save(fig, out_dir, "fig9-phase2-octave-50k-screening")


def plot_phase2_quant_wire_savings(
    p2_data: dict[str, object],
    q_data: dict[str, object],
    out_dir: Path,
) -> None:
    """Plot Unscreened FP32 vs. C1 screening vs. C2 sketch+4-bit traffic per round (Figure 10).

    Args:
        p2_data: Full parsed phase2_v100_screening_2node.json dataset.
        q_data: Full parsed phase2_v100_quant_2node.json dataset.
        out_dir: Output directory for PNG and PDF figures.

    Returns:
        None.
    """
    p2_by_label = {str(r["label"]): r for r in p2_data["runs"]}
    q_by_label = {str(r["label"]): r for r in q_data["runs"]}
    gpu_name, iface, speed, mtu, nodes = _v100_hardware_meta(q_data)

    fig, (ax_4p, ax_2p) = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.6, 1.0]})
    fs.light_grid(ax_4p, "y")
    fs.light_grid(ax_2p, "y")

    specs_4p = [
        ("4p_none_rxdelta_sketch", "4p_none_rxdelta_sketch_q4_ef", "No Attack\n(rxdelta)"),
        ("4p_none_sender_sketch", "4p_none_sender_sketch_q4_ef", "No Attack\n(sender)"),
        ("4p_label_flip_sender_sketch", "4p_label_flip_sender_sketch_q4_ef", "Label Flip\n(sender)"),
        ("4p_model_poison_sender_sketch", "4p_model_poison_sender_sketch_q4_ef", "Model Poison\n(sender)"),
        ("4p_random_noise_sender_sketch", "4p_random_noise_sender_sketch_q4_ef", "Random Noise\n(sender)"),
        ("4p_sketch_spoof_rxdelta_sketch", "4p_sketch_spoof_rxdelta_sketch_q4_ef", "Sketch Forgery\n(rxdelta)"),
    ]
    logger.info("Fig. 10(a) Real 4-Peer V100 Received Traffic: Unscreened FP32 vs. C1 Screening vs. C2 Sketch+4-bit EF (MB/peer/round)")
    u4_l, c1_4_l, c2_4_l, sv4_l = [], [], [], []
    for c1_lbl, c2_lbl, _ in specs_4p:
        cm2 = q_by_label[c2_lbl]["system_metrics"]["compression_metrics"]
        sc1 = p2_by_label[c1_lbl]["system_metrics"]["screening_metrics"]
        un_mb = float(cm2["wire_mb_per_peer_round_fp32_unscreened"])
        c1_mb = float(sc1["wire_mb_per_peer_round_screened"])
        c2_mb = float(cm2["wire_mb_per_peer_round_actual"])
        sav_pct = float(cm2["total_bandwidth_saved_pct"])
        u4_l.append(un_mb)
        c1_4_l.append(c1_mb)
        c2_4_l.append(c2_mb)
        sv4_l.append(sav_pct)
        logger.info(
            "  {:38s}: unscr={:6.2f} MB | C1={:6.2f} MB | C2={:5.2f} MB | total_saved={:5.2f}%",
            c2_lbl,
            un_mb,
            c1_mb,
            c2_mb,
            sav_pct,
        )

    u4, c1_4, c2_4 = np.array(u4_l), np.array(c1_4_l), np.array(c2_4_l)
    x4 = np.arange(len(specs_4p), dtype=float)
    bw = 0.24
    off = 0.27
    ax_4p.bar(x4 - off, u4, width=bw, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.5, label="Baseline (FP32)", zorder=3)
    ax_4p.bar(x4, c1_4, width=bw, color=fs.PALETTE["blue_secondary"], edgecolor="black", linewidth=1.5, label="C1: Screening (FP32)", zorder=3)
    ax_4p.bar(x4 + off, c2_4, width=bw, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.5, label="C1 + C2: Screen + 4-bit EF", zorder=3)
    for xi, c2v, sv in zip(x4, c2_4, sv4_l):
        ax_4p.text(
            xi + off + 0.04,
            c2v + 4.5,
            f"-{sv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=fs.PALETTE["blue_main"],
        )
    ax_4p.set_xticks(x4)
    ax_4p.set_xticklabels([lbl for _, _, lbl in specs_4p], fontsize=10.5)
    ax_4p.set_ylabel("Received traffic / round (MB)")
    ax_4p.set_title("(a) 4 Peers Across 2 V100 Nodes (Degree 3)", pad=10, fontweight="bold")
    ax_4p.set_xlim(-0.52, len(specs_4p) - 0.35)
    ax_4p.set_ylim(0, max(u4) * 1.28)
    ax_4p.legend(loc="upper right", ncol=1, fontsize=10.0)

    specs_2p: list[tuple[str | None, str, str]] = [
        (None, "2p_none_rxdelta_q4_ef", "No Attack\n(rxdelta, C2 only)"),
        ("2p_none_sender_sketch", "2p_none_sender_sketch_q4_ef", "No Attack\n(sender)"),
        ("2p_model_poison_rxdelta_sketch", "2p_model_poison_rxdelta_sketch_q4_ef", "Model Poison\n(rxdelta)"),
        ("2p_sketch_spoof_rxdelta_sketch", "2p_sketch_spoof_rxdelta_sketch_q4_ef", "Sketch Forgery\n(rxdelta)"),
    ]
    logger.info("Fig. 10(b) Real 2-Peer V100 Received Traffic: Unscreened FP32 vs. C1 Screening vs. C2 4-bit EF (MB/peer/round)")
    x2 = np.arange(len(specs_2p), dtype=float)
    ymax2 = 0.0
    c2_2_l, sv2_l = [], []
    for idx, (c1_lbl, c2_lbl, _) in enumerate(specs_2p):
        cm2 = q_by_label[c2_lbl]["system_metrics"]["compression_metrics"]
        un_mb = float(cm2["wire_mb_per_peer_round_fp32_unscreened"])
        c2_mb = float(cm2["wire_mb_per_peer_round_actual"])
        sav_pct = float(cm2["total_bandwidth_saved_pct"])
        c2_2_l.append(c2_mb)
        sv2_l.append(sav_pct)
        ymax2 = max(ymax2, un_mb)
        lbl_u = "Baseline (FP32)" if idx == 1 else None
        lbl_c1 = "C1: Screening (FP32)" if idx == 1 else None
        lbl_c2 = "C1 + C2 (or C2 only)" if idx == 1 else None
        if c1_lbl is not None:
            sc1 = p2_by_label[c1_lbl]["system_metrics"]["screening_metrics"]
            c1_mb = float(sc1["wire_mb_per_peer_round_screened"])
            ax_2p.bar(idx - off, un_mb, width=bw, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.5, label=lbl_u, zorder=3)
            ax_2p.bar(idx, c1_mb, width=bw, color=fs.PALETTE["blue_secondary"], edgecolor="black", linewidth=1.5, label=lbl_c1, zorder=3)
            ax_2p.bar(idx + off, c2_mb, width=bw, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.5, label=lbl_c2, zorder=3)
            c2x = idx + off + 0.05
            logger.info(
                "  {:38s}: unscr={:6.2f} MB | C1={:6.2f} MB | C2={:5.2f} MB | total_saved={:5.2f}%",
                c2_lbl,
                un_mb,
                c1_mb,
                c2_mb,
                sav_pct,
            )
        else:
            ax_2p.bar(idx - 0.14, un_mb, width=bw, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.5, zorder=3)
            ax_2p.bar(idx + 0.14, c2_mb, width=bw, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.5, zorder=3)
            c2x = idx + 0.16
            logger.info(
                "  {:38s}: unscr={:6.2f} MB | C1=  n/a    | C2={:5.2f} MB | total_saved={:5.2f}%",
                c2_lbl,
                un_mb,
                c2_mb,
                sav_pct,
            )
        ax_2p.text(
            c2x,
            c2_mb + 1.5,
            f"-{sav_pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=fs.PALETTE["blue_main"],
        )

    ax_2p.set_xticks(x2)
    ax_2p.set_xticklabels([lbl for _, _, lbl in specs_2p], fontsize=10.5)
    ax_2p.set_ylabel("Received traffic / round (MB)")
    ax_2p.set_title("(b) Dedicated 1 Peer / V100 (Degree 1)", pad=10, fontweight="bold")
    ax_2p.set_xlim(-0.52, len(specs_2p) - 0.30)
    ax_2p.set_ylim(0, ymax2 * 1.32)
    ax_2p.legend(loc="upper right", ncol=1, fontsize=10.0)

    top = fs.header(
        fig,
        "4-Bit Block Compression + CountSketch Screening Bandwidth Savings on Multi-Node V100",
        f"2x {gpu_name} ({nodes}, {iface} {speed} Mb/s MTU {mtu}, ResNet-18, block_size=64, 25 rounds, seed 42)",
    )
    bot = fs.footnote(
        fig,
        (
            f"4-bit block EF + CountSketch cuts total receive traffic by {min(sv4_l):.1f}-{max(sv4_l):.1f}% "
            f"(4p, {float(np.min(c2_4)):.1f}-{float(np.max(c2_4)):.1f} MB/r) and "
            f"{min(sv2_l):.1f}-{max(sv2_l):.1f}% (2p, {min(c2_2_l):.2f}-{max(c2_2_l):.1f} MB/r) vs. unscreened FP32."
        ),
    )
    fig.subplots_adjust(left=0.065, right=0.985, top=top - 0.08, bottom=bot + 0.90 / 6.8, wspace=0.20)
    fs.save(fig, out_dir, "fig10-phase2-v100-quant-wire-savings")


def plot_phase2_quant_ethernet_speedup(
    p1_data: dict[str, object],
    p2_data: dict[str, object],
    q_data: dict[str, object],
    out_dir: Path,
) -> None:
    """Plot Unscreened vs. C1 screening vs. C2 sketch+4-bit EF V100 round time on 1 Gb/s Ethernet (Figure 11).

    Args:
        p1_data: Full parsed phase1_v100_distributed_2node.json dataset.
        p2_data: Full parsed phase2_v100_screening_2node.json dataset.
        q_data: Full parsed phase2_v100_quant_2node.json dataset.
        out_dir: Output directory for PNG and PDF figures.

    Returns:
        None.
    """
    p1_by_label = {str(r["label"]): r for r in p1_data["runs"]}
    p2_by_label = {str(r["label"]): r for r in p2_data["runs"]}
    q_by_label = {str(r["label"]): r for r in q_data["runs"]}
    gpu_name, iface, speed, mtu, nodes = _v100_hardware_meta(q_data)

    def _resolve(ref: str) -> dict[str, object]:
        """Resolve a prefixed dataset reference to its run summary dictionary.

        Args:
            ref: Prefixed run key formatted as 'p1:<label>', 'p2:<label>', or 'q:<label>'.

        Returns:
            Matching run summary dictionary.
        """
        src, lbl = ref.split(":", 1)
        if src == "p1":
            return p1_by_label[lbl]
        if src == "p2":
            return p2_by_label[lbl]
        return q_by_label[lbl]

    fig, ax_4p = plt.subplots(1, 1, figsize=(11.2, 6.2))
    fs.light_grid(ax_4p, "y")

    specs_4p = [
        ("p1:4p_none_sender", "p2:4p_none_sender_sketch", "q:4p_none_sender_sketch_q4_ef", "No Attack\n(sender)"),
        ("p1:4p_label_flip_sender", "p2:4p_label_flip_sender_sketch", "q:4p_label_flip_sender_sketch_q4_ef", "Label Flip\n(sender)"),
        ("p1:4p_model_poison_sender", "p2:4p_model_poison_sender_sketch", "q:4p_model_poison_sender_sketch_q4_ef", "Model Poison\n(sender)"),
        ("p1:4p_random_noise_sender", "p2:4p_random_noise_sender_sketch", "q:4p_random_noise_sender_sketch_q4_ef", "Random Noise\n(sender)"),
        ("p1:4p_model_poison_rxdelta", "p2:4p_model_poison_rxdelta_sketch", "q:4p_model_poison_rxdelta_sketch_q4_ef", "Model Poison\n(rxdelta)"),
        ("p2:4p_sketch_spoof_rxdelta_unscreened", "p2:4p_sketch_spoof_rxdelta_sketch", "q:4p_sketch_spoof_rxdelta_sketch_q4_ef", "Sketch Forgery\n(rxdelta)"),
    ]

    rows_4p: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], str]] = []
    ov_vals: list[float] = []
    for un_ref, c1_ref, c2_ref, _ in specs_4p:
        u_run = _resolve(un_ref)
        c2_run = _resolve(c2_ref)
        u_t = _extract_three_part_timing(u_run)
        c1_t = _extract_three_part_timing(_resolve(c1_ref))
        c2_t = _extract_three_part_timing(c2_run)
        rows_4p.append((u_t, c1_t, c2_t, c2_ref.split(":", 1)[1]))
        ov_vals.extend([c1_t[1], c2_t[1]])

    ov_min = min(ov_vals)
    ov_max = max(ov_vals)

    logger.info("Fig. 11 Real 4-Peer V100 Round Time: Unscreened vs. C1 Screening vs. C2 Sketch+4-bit EF (seconds)")
    u4_c, u4_tx = np.array([r[0][0] for r in rows_4p]), np.array([r[0][2] for r in rows_4p])
    c1_c, c1_ov, c1_pl = np.array([r[1][0] for r in rows_4p]), np.array([r[1][1] for r in rows_4p]), np.array([r[1][2] for r in rows_4p])
    c2_c, c2_ov, c2_pl = np.array([r[2][0] for r in rows_4p]), np.array([r[2][1] for r in rows_4p]), np.array([r[2][2] for r in rows_4p])
    x4 = np.array([0.0, 1.0, 2.0, 3.0, 4.3, 5.3], dtype=float)
    bw = 0.24
    off = 0.27

    ax_4p.bar(x4 - off, u4_c, width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, label="GPU Compute", zorder=3)
    ax_4p.bar(x4 - off, u4_tx, bottom=u4_c, width=bw, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.5, label="Transfer: Baseline (FP32)", zorder=3)

    ax_4p.bar(x4, c1_c, width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
    ax_4p.bar(x4, c1_ov, bottom=c1_c, width=bw, color=fs.PALETTE["green_3"], edgecolor="black", linewidth=1.5, label="Screen + Quant Overhead", zorder=3)
    ax_4p.bar(x4, c1_pl, bottom=c1_c + c1_ov, width=bw, color=fs.PALETTE["blue_secondary"], edgecolor="black", linewidth=1.5, label="Transfer: C1 (Screening)", zorder=3)

    ax_4p.bar(x4 + off, c2_c, width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
    ax_4p.bar(x4 + off, c2_ov, bottom=c2_c, width=bw, color=fs.PALETTE["green_3"], edgecolor="black", linewidth=1.5, zorder=3)
    ax_4p.bar(x4 + off, c2_pl, bottom=c2_c + c2_ov, width=bw, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.5, label="Transfer: C1 + C2 (Screen + 4-bit)", zorder=3)

    u4_tot = u4_c + u4_tx
    c1_tot = c1_c + c1_ov + c1_pl
    c2_tot = c2_c + c2_ov + c2_pl
    for xi, ut, s1t, s2t, (_, _, c2_tuple, lbl) in zip(x4, u4_tot, c1_tot, c2_tot, rows_4p):
        diff = 100.0 * (s2t - ut) / max(ut, 1e-9)
        ax_4p.text(xi - off, ut + 0.08, f"{ut:.2f}s", ha="center", va="bottom", fontsize=9.0, color=fs.INK)
        ax_4p.text(xi + off + 0.05, s2t + 0.08, f"{s2t:.2f}s\n({diff:.1f}%)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=fs.PALETTE["blue_main"])
        logger.info(
            "  {:38s}: unscr={:.3f}s | C1={:.3f}s | C2={:.3f}s (comp={:.3f}, ov={:.3f}, pl_tx={:.3f}, delta={:+.1f}%)",
            lbl,
            ut,
            s1t,
            s2t,
            c2_tuple[0],
            c2_tuple[1],
            c2_tuple[2],
            diff,
        )

    ymax4 = max(max(u4_tot), max(c1_tot), max(c2_tot)) * 1.42
    ax_4p.axvline(3.65, ymin=0.0, ymax=0.80, color="#999999", linestyle="--", linewidth=1.2, zorder=2)
    ax_4p.text(1.5, ymax4 * 0.80, "Sender-anchored", ha="center", va="top", fontsize=10.5, fontweight="bold", color="#555555")
    ax_4p.text(4.8, ymax4 * 0.80, "Receiver-anchored", ha="center", va="top", fontsize=10.5, fontweight="bold", color="#555555")

    ax_4p.set_xticks(x4)
    ax_4p.set_xticklabels([lbl for _, _, _, lbl in specs_4p], fontsize=10.8)
    ax_4p.set_ylabel("Median Per-Peer Round Time (seconds)")
    ax_4p.set_title("4 Peers Across 2 V100 Nodes (Degree 3)", pad=10, fontweight="bold")
    ax_4p.set_xlim(-0.55, 5.88)
    ax_4p.set_ylim(0, ymax4)
    ax_4p.legend(loc="upper center", ncol=3, fontsize=9.5, columnspacing=1.1, handletextpad=0.5)

    tot_4p_reds = 100.0 * (u4_tot - c2_tot) / np.maximum(u4_tot, 1e-9)
    top = fs.header(
        fig,
        "1 Gb/s Ethernet Round Time (FP32 vs. C1 vs. C1 + C2 4-Bit)",
        f"2x {gpu_name} ({nodes}, {iface} {speed} Mb/s MTU {mtu}, ResNet-18, block_size=64, 25 rounds, seed 42)",
    )
    bot = fs.footnote(
        fig,
        (
            f"Transfer includes Stage 3 TCP + PCIe copies; Overhead ({ov_min:.2f}-{ov_max:.2f} s) includes GPU hashing/packing + sketch TCP.\n"
            f"C1 + C2 cuts 4-peer round time by {float(np.min(tot_4p_reds)):.1f}-{float(np.max(tot_4p_reds)):.1f}% across sender- and receiver-anchored runs."
        ),
    )
    fig.subplots_adjust(left=0.085, right=0.975, top=top - 0.08, bottom=bot + 0.92 / 6.2)
    fs.save(fig, out_dir, "fig11-phase2-v100-quant-ethernet-speedup")


def plot_phase2_octave_quant_50k(
    octave_screen_data: dict[str, object],
    octave_quant_data: dict[str, object],
    out_dir: Path,
) -> None:
    """Plot 20-peer 3-seed 50k wire traffic and accuracy across FP32, C1, 4-bit EF, and Sketch+4-bit EF (Figure 12).

    Args:
        octave_screen_data: Full parsed phase2_octave_50k_3seed.json dataset.
        octave_quant_data: Full parsed phase2_octave_quant_50k_3seed.json dataset.
        out_dir: Output directory for PNG and PDF figures.

    Returns:
        None.
    """
    hw = octave_quant_data.get("hardware", {})
    gpu_name = str(hw.get("gpu", "NVIDIA A100-PCIE-40GB"))
    gpus_per_job = int(hw.get("gpus_per_job", 8))
    node = str(octave_quant_data.get("node", "octave"))
    total_runs = int(octave_quant_data.get("total_runs", 30))

    scr_agg = {
        (str(r["attack"]), bool(r["sketch_enabled"])): r
        for r in octave_screen_data["suites"]["screening_50k"]["aggregated"]
    }
    q_agg = {
        (str(r["attack"]), bool(r["sketch_enabled"])): r
        for r in octave_quant_data["suites"]["quant_50k"]["aggregated"]
    }

    specs = [
        ("none", "No Attack"),
        ("label_flip_all", "Label Flip"),
        ("model_poison", "Model Poison"),
        ("random_noise", "Random Noise"),
        ("sketch_spoof", "Sketch Forgery"),
    ]

    w_u, w_c1, w_c2o, w_c2s, sav_c2s = [], [], [], [], []
    acc_u, std_u, acc_c1, std_c1, acc_c2o, std_c2o, acc_c2s, std_c2s = [], [], [], [], [], [], [], []
    logger.info("Fig. 12 20-Peer 50k rxdelta Comparison (FP32 Unscreened vs. C1 Screen vs. C2 4-bit EF vs. Sketch+4-bit EF, 3 seeds)")
    for atk, _ in specs:
        ru = scr_agg[(atk, False)]
        rc1 = scr_agg[(atk, True)]
        rc2o = q_agg[(atk, False)]
        rc2s = q_agg[(atk, True)]

        wu = float(ru["wire_unscreened_mb"])
        wc1 = float(rc1["wire_screened_mb"])
        wc2o = float(rc2o["wire_actual_mb"])
        wc2s = float(rc2s["wire_actual_mb"])
        sv = float(rc2s["total_bandwidth_saved_pct_mean"])
        w_u.append(wu)
        w_c1.append(wc1)
        w_c2o.append(wc2o)
        w_c2s.append(wc2s)
        sav_c2s.append(sv)

        acc_u.append(float(ru["acc_mean"]))
        std_u.append(float(ru["acc_std"]))
        acc_c1.append(float(rc1["acc_mean"]))
        std_c1.append(float(rc1["acc_std"]))
        acc_c2o.append(float(rc2o["acc_mean"]))
        std_c2o.append(float(rc2o["acc_std"]))
        acc_c2s.append(float(rc2s["acc_mean"]))
        std_c2s.append(float(rc2s["acc_std"]))

        logger.info(
            "  {:15s}: wire FP32={:.2f} C1={:.2f} q4={:.2f} sk+q4={:.2f} MB (-{:.1f}%) | "
            "acc FP32={:.2f} C1={:.2f} q4={:.2f} sk+q4={:.2f}% | byz_acc sk+q4={:.2f}%",
            atk,
            wu,
            wc1,
            wc2o,
            wc2s,
            sv,
            acc_u[-1],
            acc_c1[-1],
            acc_c2o[-1],
            acc_c2s[-1],
            float(rc2s["byz_accept_mean"]),
        )

    fig, (ax_wire, ax_acc) = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fs.light_grid(ax_wire, "y")
    fs.light_grid(ax_acc, "y")

    x = np.arange(len(specs), dtype=float)
    bw = 0.18
    wire_series = [
        (-0.30, np.array(w_u), fs.PALETTE["red_2"], "Baseline (FP32)"),
        (-0.10, np.array(w_c1), fs.PALETTE["blue_secondary"], "C1: Screening (FP32)"),
        (+0.10, np.array(w_c2o), fs.PALETTE["green_3"], "C2: 4-bit EF Only"),
        (+0.30, np.array(w_c2s), fs.PALETTE["blue_main"], "C1 + C2: Screen + 4-bit EF"),
    ]
    for offset, vals, col, lbl in wire_series:
        ax_wire.bar(x + offset, vals, width=bw, color=col, edgecolor="black", linewidth=1.5, label=lbl, zorder=3)

    for xi, c2v, c2o_v, sv in zip(x, w_c2s, w_c2o, sav_c2s):
        y_lbl = c2v + 6.5 if c2v >= c2o_v - 2.0 else c2o_v + 6.5
        ax_wire.text(
            xi + 0.31,
            y_lbl,
            f"-{sv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=fs.PALETTE["blue_main"],
        )

    ax_wire.set_xticks(x)
    ax_wire.set_xticklabels([lbl for _, lbl in specs], fontsize=11.0)
    ax_wire.set_ylabel("Received traffic / round (MB)")
    ax_wire.set_title("(a) 20-Peer Network Traffic (rxdelta, 5 Attacks)", pad=10, fontweight="bold")
    ax_wire.set_xlim(-0.50, len(specs) - 0.34)
    ax_wire.set_ylim(0, max(w_u) * 1.28)
    ax_wire.legend(loc="upper right", ncol=2, fontsize=9.4, columnspacing=1.0, handletextpad=0.5)

    y_bot = 85.0
    acc_series = [
        (-0.30, np.array(acc_u), np.array(std_u), fs.PALETTE["red_2"], "Baseline (FP32)"),
        (-0.10, np.array(acc_c1), np.array(std_c1), fs.PALETTE["blue_secondary"], "C1: Screening (FP32)"),
        (+0.10, np.array(acc_c2o), np.array(std_c2o), fs.PALETTE["green_3"], "C2: 4-bit EF Only"),
        (+0.30, np.array(acc_c2s), np.array(std_c2s), fs.PALETTE["blue_main"], "C1 + C2: Screen + 4-bit EF"),
    ]
    for offset, vals, errs, col, lbl in acc_series:
        ax_acc.bar(
            x + offset,
            vals - y_bot,
            bottom=y_bot,
            yerr=errs,
            width=bw,
            color=col,
            edgecolor="black",
            linewidth=1.5,
            error_kw={"ecolor": "black", "elinewidth": 1.2, "capsize": 2.5},
            label=lbl,
            zorder=3,
        )

    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels([lbl for _, lbl in specs], fontsize=11.0)
    ax_acc.set_ylabel("Final Benign Peer Accuracy (%)")
    ax_acc.set_title("(b) 20-Peer Per-Peer Accuracy (3 Seeds, Mean ± Std)", pad=10, fontweight="bold")
    ax_acc.set_xlim(-0.50, len(specs) - 0.36)
    ax_acc.set_ylim(y_bot, 94.8)
    ax_acc.legend(loc="upper right", ncol=2, fontsize=9.4, columnspacing=1.0, handletextpad=0.5)

    top = fs.header(
        fig,
        "Full 20-Peer 50k CountSketch + 4-Bit EF Bandwidth and Convergence",
        f"{gpus_per_job}x {gpu_name} ({node}, {total_runs} quant_50k runs, ResNet-18, 2,500 images/peer, 25 rounds, 3 seeds)",
    )
    bot = fs.footnote(
        fig,
        (
            f"Panel (a): Sketch + 4-bit EF cuts 20-peer rxdelta traffic by {min(sav_c2s):.1f}-{max(sav_c2s):.1f}% "
            f"({min(w_c2s):.1f}-{max(w_c2s):.1f} vs. {min(w_u):.1f}-{max(w_u):.1f} MB/r), holding 0.0% Byzantine acceptance on random noise and sketch forgery."
        ),
        (
            f"Panel (b): Final Acc reaches {min(acc_c2s):.2f}-{max(acc_c2s):.2f}% across all 5 attacks "
            f"(no attack: {acc_c2s[0]:.2f}% vs. {acc_c1[0]:.2f}% C1 FP32 at {w_c1[0] / w_c2s[0]:.1f}x smaller network traffic)."
        ),
    )
    fig.subplots_adjust(left=0.060, right=0.985, top=top - 0.08, bottom=bot + 0.90 / 6.8, wspace=0.18)
    fs.save(fig, out_dir, "fig12-phase2-octave-50k-quant")


def plot_phase2_v2_protocol_diagram(out_dir: Path) -> None:
    """Draw the 5-stage PeerSieve v2 protocol architecture diagram (Fig. 0).

    Args:
        out_dir: Output directory where PNG and header-free PDF are written.
    """
    fig, ax = plt.subplots(figsize=(16.5, 6.2))
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 42.0)
    ax.set_axis_off()

    stages = [
        (
            1.4,
            "Stage 0",
            "Commit-Reveal\n& Mute",
            "64 B SHA-256 commit\n+ 32 B nonce to seed\n1 B skip muted edges\n(-22% to -80% sketch)",
            fs.PALETTE["blue_main"],
            fs.tint(fs.PALETTE["blue_main"], 0.12),
        ),
        (
            21.7,
            "Stage 1",
            "Fast Avalanche\nCountSketch",
            "0.33 MB (5 x 16,384)\nint32 avalanche hash\n2.9x-4.1x faster GPU\nRow-IQR adapt margin",
            fs.PALETTE["blue_secondary"],
            fs.tint(fs.PALETTE["blue_secondary"], 0.12),
        ),
        (
            42.0,
            "Stage 2",
            "Reciprocal 2-Bit\nHandshake",
            "1 B (want | serve)\nReciprocal choking\nmutes quarantined\npeers both ways",
            fs.PALETTE["teal"],
            fs.tint(fs.PALETTE["teal"], 0.14),
        ),
        (
            62.3,
            "Stage 3",
            "Per-Layer 4-Bit\nEF Transfer",
            "6.32 MB (7.07x FP32)\n41 BN/bias exact FP32\n21 conv/fc 4-bit b=64\nCoW shared shadows",
            fs.PALETTE["green_3"],
            fs.tint(fs.PALETTE["green_3"], 0.28),
        ),
        (
            82.6,
            "Stage 4",
            "Verify, Probation\n& Aggregate",
            "SHA-256 commit check\nAnalytical bound ($2\\sigma$)\nShadow-delta probation\n$\\mathrm{mclip}\\ 2r_i$ TrustGraph",
            fs.PALETTE["blue_main"],
            fs.tint(fs.PALETTE["blue_main"], 0.12),
        ),
    ]

    box_w, box_h, box_y = 15.8, 21.8, 16.4
    for x0, tag, heading, body, edge_col, fill_col in stages:
        card = FancyBboxPatch(
            (x0, box_y),
            box_w,
            box_h,
            boxstyle="round,pad=0.30,rounding_size=1.1",
            facecolor=fill_col,
            edgecolor=edge_col,
            linewidth=2.2,
            zorder=3,
        )
        ax.add_patch(card)
        pill = FancyBboxPatch(
            (x0 + 1.0, box_y + box_h - 3.9),
            6.6,
            2.8,
            boxstyle="round,pad=0.15,rounding_size=0.7",
            facecolor=edge_col,
            edgecolor="none",
            zorder=4,
        )
        ax.add_patch(pill)
        ax.text(
            x0 + 4.3,
            box_y + box_h - 2.5,
            tag,
            ha="center",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color="white",
            zorder=5,
        )
        ax.text(
            x0 + box_w / 2.0,
            box_y + box_h - 7.3,
            heading,
            ha="center",
            va="center",
            fontsize=11.0,
            fontweight="bold",
            color=fs.INK,
            linespacing=1.18,
            zorder=5,
        )
        ax.text(
            x0 + box_w / 2.0,
            box_y + 6.3,
            body,
            ha="center",
            va="center",
            fontsize=9.2,
            color=fs.PALETTE["dark"],
            linespacing=1.36,
            zorder=5,
        )

    wire_labels = ["65 B", "0.33 MB", "1 B", "6.32 MB"]
    for idx in range(len(stages) - 1):
        x_start = stages[idx][0] + box_w + 0.45
        x_end = stages[idx + 1][0] - 0.45
        y_mid = box_y + box_h / 2.0
        arrow = FancyArrowPatch(
            (x_start, y_mid),
            (x_end, y_mid),
            arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=2.2,
            color=fs.INK,
            zorder=4,
        )
        ax.add_patch(arrow)
        ax.text(
            (x_start + x_end) / 2.0,
            y_mid + 2.0,
            wire_labels[idx],
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=fs.PALETTE["dark"],
            zorder=5,
        )

    # Bottom circuit-breaker quarantine loop linking Stage 1 screen misses & Stage 4 verify/probation fails back to Stage 0.
    q_x, q_y, q_w, q_h = 22.0, 1.8, 56.0, 8.0
    q_box = FancyBboxPatch(
        (q_x, q_y),
        q_w,
        q_h,
        boxstyle="round,pad=0.30,rounding_size=1.0",
        facecolor=fs.tint(fs.PALETTE["red_strong"], 0.10),
        edgecolor=fs.PALETTE["red_strong"],
        linewidth=2.2,
        linestyle="--",
        zorder=3,
    )
    ax.add_patch(q_box)
    ax.text(
        q_x + q_w / 2.0,
        q_y + q_h - 2.3,
        "Circuit-Breaker Quarantine State Machine (CLOSED -> OPEN -> HALF-OPEN)",
        ha="center",
        va="center",
        fontsize=10.6,
        fontweight="bold",
        color=fs.PALETTE["red_strong"],
        zorder=5,
    )
    ax.text(
        q_x + q_w / 2.0,
        q_y + 2.4,
        "1 verify/commit fail or 4 cosine misses -> 10 / 20 / 40-round backoff  |  Mutes Stage 1 sketch + Stage 3 payload",
        ha="center",
        va="center",
        fontsize=9.2,
        color=fs.INK,
        zorder=5,
    )

    # Stage 1 -> Quarantine arrow (cosine miss streak)
    ax.add_patch(
        FancyArrowPatch(
            (stages[1][0] + box_w * 0.55, box_y - 0.35),
            (q_x + 12.5, q_y + q_h + 0.35),
            connectionstyle="arc3,rad=0.14",
            arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=2.0,
            color=fs.PALETTE["red_strong"],
            zorder=4,
        )
    )
    ax.text(
        35.2,
        13.1,
        "4 cosine misses",
        ha="left",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=fs.PALETTE["red_strong"],
    )

    # Stage 4 -> Quarantine arrow (verify/commit/probation fail)
    ax.add_patch(
        FancyArrowPatch(
            (stages[4][0] + box_w * 0.45, box_y - 0.35),
            (q_x + q_w + 0.35, q_y + q_h * 0.55),
            connectionstyle="arc3,rad=-0.20",
            arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=2.0,
            color=fs.PALETTE["red_strong"],
            zorder=4,
        )
    )
    ax.text(
        90.0,
        8.6,
        "Commit, sketch, or\nshadow-probation fail",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=fs.PALETTE["red_strong"],
    )

    # Quarantine -> Stage 0 mute feedback arrow
    ax.add_patch(
        FancyArrowPatch(
            (q_x - 0.35, q_y + q_h * 0.55),
            (stages[0][0] + box_w * 0.45, box_y - 0.35),
            connectionstyle="arc3,rad=-0.20",
            arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=2.2,
            color=fs.PALETTE["red_strong"],
            zorder=4,
        )
    )
    ax.text(
        9.4,
        6.4,
        "OPEN cooldown:\nskip Stage 1 + 3",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=fs.PALETTE["red_strong"],
    )

    logger.info("Fig. 0 PeerSieve v2 5-stage protocol architecture diagram written.")
    top = fs.header(
        fig,
        "PeerSieve v2 Protocol: Five-Stage Pre-Transfer Screening and Per-Layer 4-Bit Compression",
        "Receiver-anchored rxdelta wire path per neighbor (ResNet-18, 11.18M params: 44.73 MB FP32 -> 6.32 MB + 0.33 MB sketch)",
    )
    bot = fs.footnote(
        fig,
        "Stage 0 binds each compressed payload before the round hash seed is revealed, defeating adaptive CountSketch nullspace collisions.",
        "Quarantined edges loop back to Stage 0 to skip both Stage 1 CountSketches and Stage 3 payloads in both directions during cooldown.",
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=top - 0.02, bottom=bot + 0.02)
    fs.save(fig, out_dir, "fig0-peersieve-v2-protocol")


def plot_phase2_v2_v100_accuracy_wire(
    p2_data: dict[str, object],
    q_data: dict[str, object],
    v2_data: dict[str, object],
    out_dir: Path,
) -> None:
    """Plot PeerSieve v2 vs. v1 flat 4-bit vs. C1 FP32 accuracy recovery and wire savings on V100 (Fig. 13).

    Args:
        p2_data: Parsed report/data/phase2_v100_screening_2node.json dictionary.
        q_data: Parsed report/data/phase2_v100_quant_2node.json dictionary.
        v2_data: Parsed report/data/phase2_v2_v100_2node.json dictionary.
        out_dir: Output directory where PNG and header-free PDF are written.
    """
    c1_map = {str(r["label"]): r for r in p2_data["runs"]}
    v1_map = {str(r["label"]): r for r in q_data["runs"]}
    v2_map = {str(r["label"]): r for r in v2_data["runs"]}
    gpu_name, iface, speed, mtu, nodes = _v100_hardware_meta(v2_data)

    specs_4p = [
        ("4p_none_rxdelta_sketch", "4p_none_rxdelta_sketch_q4_ef", "4p_none_rxdelta_v2_full", "No Attack\n(rx)"),
        ("4p_model_poison_rxdelta_sketch", "4p_model_poison_rxdelta_sketch_q4_ef", "4p_model_poison_rxdelta_v2_full", "Model\nPoison (rx)"),
        ("4p_sketch_spoof_rxdelta_sketch", "4p_sketch_spoof_rxdelta_sketch_q4_ef", "4p_sketch_spoof_rxdelta_v2_full", "Sketch\nForgery (rx)"),
        ("4p_none_sender_sketch", "4p_none_sender_sketch_q4_ef", "4p_none_sender_v2_full", "No Attack\n(sender)"),
        ("4p_model_poison_sender_sketch", "4p_model_poison_sender_sketch_q4_ef", "4p_model_poison_sender_v2_full", "Model Poison\n(sender)"),
        ("4p_random_noise_sender_sketch", "4p_random_noise_sender_sketch_q4_ef", "4p_random_noise_sender_v2_full", "Random Noise\n(sender)"),
    ]
    specs_wire = [
        *specs_4p,
        ("2p_model_poison_rxdelta_sketch", "2p_model_poison_rxdelta_sketch_q4_ef", "2p_model_poison_rxdelta_v2_full", "2p Model\nPoison (rx)"),
    ]

    acc_c1, acc_v1, acc_v2, gains = [], [], [], []
    logger.info("Fig. 13(a) PeerSieve v2 vs. v1 Flat 4-Bit vs. C1 FP32 Per-Peer Accuracy (V100, 25 rounds)")
    for k1, kv1, kv2, lbl in specs_4p:
        a1 = float(c1_map[k1]["final_benign_test_acc_mean"]) * 100.0
        av1 = float(v1_map[kv1]["final_benign_test_acc_mean"]) * 100.0
        av2 = float(v2_map[kv2]["final_benign_test_acc_mean"]) * 100.0
        acc_c1.append(a1)
        acc_v1.append(av1)
        acc_v2.append(av2)
        gains.append(av2 - av1)
        logger.info(
            "  {:18s}: C1_FP32={:.2f}% | v1_flat_q4={:.2f}% | v2_perlayer={:.2f}% (gain vs v1={:+.2f} pp, vs C1={:+.2f} pp)",
            lbl.replace("\n", " "),
            a1,
            av1,
            av2,
            av2 - av1,
            av2 - a1,
        )

    w_c1, w_v1, w_v2, sav_v2 = [], [], [], []
    logger.info("Fig. 13(b) PeerSieve v2 vs. v1 Flat 4-Bit vs. C1 FP32 Received Traffic (MB/peer/round)")
    for k1, kv1, kv2, lbl in specs_wire:
        wc1 = float(c1_map[k1]["system_metrics"]["screening_metrics"]["wire_mb_per_peer_round_screened"])
        wv1 = float(v1_map[kv1]["system_metrics"]["compression_metrics"]["wire_mb_per_peer_round_actual"])
        wv2 = float(v2_map[kv2]["system_metrics"]["compression_metrics"]["wire_mb_per_peer_round_actual"])
        sv2 = float(v2_map[kv2]["system_metrics"]["compression_metrics"]["total_bandwidth_saved_pct"])
        w_c1.append(wc1)
        w_v1.append(wv1)
        w_v2.append(wv2)
        sav_v2.append(sv2)
        logger.info(
            "  {:18s}: C1_FP32={:6.2f} MB | v1_q4={:5.2f} MB | v2={:5.2f} MB (saved={:.2f}% | byz v1={:.2f}% -> v2={:.2f}%)",
            lbl.replace("\n", " "),
            wc1,
            wv1,
            wv2,
            sv2,
            float(v1_map[kv1]["byz_accept_cumulative"]) * 100.0,
            float(v2_map[kv2]["byz_accept_cumulative"]) * 100.0,
        )

    fig, (ax_acc, ax_wire) = plt.subplots(1, 2, figsize=(17.2, 6.8), gridspec_kw={"width_ratios": [1.0, 1.14]})
    fs.light_grid(ax_acc, "y")
    fs.light_grid(ax_wire, "y")

    x4 = np.arange(len(specs_4p), dtype=float)
    bw = 0.24
    y_bot = 88.0
    ax_acc.bar(
        x4 - 0.26,
        np.array(acc_c1) - y_bot,
        bottom=y_bot,
        width=bw,
        color=fs.PALETTE["blue_secondary"],
        edgecolor="black",
        linewidth=1.5,
        label="C1: Screening (FP32)",
        zorder=3,
    )
    ax_acc.bar(
        x4,
        np.array(acc_v1) - y_bot,
        bottom=y_bot,
        width=bw,
        color=fs.PALETTE["green_3"],
        edgecolor="black",
        linewidth=1.5,
        label="C1 + C2: Flat 4-bit",
        zorder=3,
    )
    ax_acc.bar(
        x4 + 0.26,
        np.array(acc_v2) - y_bot,
        bottom=y_bot,
        width=bw,
        color=fs.PALETTE["blue_main"],
        edgecolor="black",
        linewidth=1.5,
        label="C1 + C2: Per-Layer 4-bit",
        zorder=3,
    )
    for xi, av2, dg in zip(x4, acc_v2, gains):
        ax_acc.text(
            xi + 0.26,
            av2 + 0.12,
            f"+{dg:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=fs.PALETTE["blue_main"],
        )

    ax_acc.set_xticks(x4)
    ax_acc.set_xticklabels([lbl for _, _, _, lbl in specs_4p], fontsize=9.8)
    ax_acc.set_ylabel("Final Benign Peer Accuracy (%)")
    ax_acc.set_title("(a) 4-Peer Accuracy Recovery (+pp vs. Flat 4-Bit)", pad=10, fontweight="bold")
    ax_acc.set_xlim(-0.52, len(specs_4p) - 0.45)
    ax_acc.set_ylim(y_bot, 93.2)
    ax_acc.legend(loc="upper right", ncol=1, fontsize=9.2)

    xw = np.arange(len(specs_wire), dtype=float)
    ax_wire.bar(
        xw - 0.26,
        w_c1,
        width=bw,
        color=fs.PALETTE["blue_secondary"],
        edgecolor="black",
        linewidth=1.5,
        label="C1: Screening (FP32)",
        zorder=3,
    )
    ax_wire.bar(
        xw,
        w_v1,
        width=bw,
        color=fs.PALETTE["green_3"],
        edgecolor="black",
        linewidth=1.5,
        label="C1 + C2: Flat 4-bit",
        zorder=3,
    )
    ax_wire.bar(
        xw + 0.26,
        w_v2,
        width=bw,
        color=fs.PALETTE["blue_main"],
        edgecolor="black",
        linewidth=1.5,
        label="C1 + C2: Per-Layer 4-bit",
        zorder=3,
    )
    for xi, wv1_val, wv2_val, sv in zip(xw, w_v1, w_v2, sav_v2):
        y_top = max(wv1_val, wv2_val) + 4.0
        ax_wire.text(
            xi + 0.26,
            y_top,
            f"-{sv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=fs.PALETTE["blue_main"],
        )
    # Callout on 2p Model Poison probation leak fix (44.0% -> 0.0% Byz accept, 3.10 -> 0.32 MB/r)
    ax_wire.annotate(
        "Ref-state probation:\n44.0% -> 0.0% accept\n(3.10 -> 0.32 MB/r)",
        xy=(6.26, w_v2[-1] + 15.0),
        xytext=(5.95, 118.0),
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=fs.PALETTE["red_strong"],
        bbox={"boxstyle": "round,pad=0.35", "facecolor": fs.tint(fs.PALETTE["red_strong"], 0.10), "edgecolor": fs.PALETTE["red_strong"], "linewidth": 1.4},
        arrowprops={"arrowstyle": "-|>", "color": fs.PALETTE["red_strong"], "linewidth": 1.6},
        zorder=5,
    )

    ax_wire.set_xticks(xw)
    ax_wire.set_xticklabels([lbl for _, _, _, lbl in specs_wire], fontsize=9.3)
    ax_wire.set_ylabel("Received traffic / round (MB)")
    ax_wire.set_title("(b) Network Traffic vs. C1 FP32 (% Saved vs. Unscreened FP32)", pad=10, fontweight="bold")
    ax_wire.set_xlim(-0.52, len(specs_wire) - 0.25)
    ax_wire.set_ylim(0, max(w_c1) * 1.28)
    ax_wire.legend(loc="upper left", ncol=1, fontsize=9.2)

    top = fs.header(
        fig,
        "Per-Layer 4-Bit Quantization Recovers FP32 Accuracy While Cutting Traffic 6.1x-7.2x vs. C1 FP32",
        f"2x {gpu_name} ({nodes}, {iface} {speed} Mb/s MTU {mtu}, ResNet-18, 25 rounds, seed 42, 41 small BN/bias FP32)",
    )
    bot = fs.footnote(
        fig,
        f"Panel (a): Per-layer 4-bit gains +{min(gains):.2f} to +{max(gains):.2f} pp over flat 4-bit (+33.1 KB payload), matching or exceeding C1 FP32 consensus accuracy on all 6 runs.",
        f"Panel (b): Full PeerSieve saves {min(sav_v2):.1f}-{max(sav_v2):.1f}% vs. unscreened FP32; reference-state probation + sketch skip closes the 2p round-14 leak (99.3% saved).",
    )
    fig.subplots_adjust(left=0.062, right=0.985, top=top - 0.08, bottom=bot + 0.98 / 6.8, wspace=0.18)
    fs.save(fig, out_dir, "fig13-phase2-v2-v100-accuracy-wire")


def plot_phase2_v2_v100_adaptive_speedup(
    p2_data: dict[str, object],
    q_data: dict[str, object],
    v2_data: dict[str, object],
    out_dir: Path,
) -> None:
    """Plot real V100 Ethernet adaptive nullspace spoof defense and screening speedup (Fig. 14).

    Args:
        p2_data: Parsed report/data/phase2_v100_screening_2node.json dictionary.
        q_data: Parsed report/data/phase2_v100_quant_2node.json dictionary.
        v2_data: Parsed report/data/phase2_v2_v100_2node.json dictionary.
        out_dir: Output directory where PNG and header-free PDF are written.
    """
    c1_map = {str(r["label"]): r for r in p2_data["runs"]}
    v1_map = {str(r["label"]): r for r in q_data["runs"]}
    v2_map = {str(r["label"]): r for r in v2_data["runs"]}
    gpu_name, iface, speed, mtu, nodes = _v100_hardware_meta(v2_data)

    adapt_specs = [
        (c1_map["4p_sketch_spoof_rxdelta_unscreened"], "Unscreened\nFP32"),
        (v2_map["4p_adaptive_spoof_rxdelta_v1_det_fp32"], "Det. Hash\nFP32"),
        (v2_map["4p_adaptive_spoof_rxdelta_v2_cr_fp32"], "Commit-Rev\nFP32"),
        (v2_map["4p_adaptive_spoof_rxdelta_v2_full"], "Full\n(CR + 4-bit)"),
    ]

    a_comp, a_ov, a_skn, a_pl, a_byz, a_vrej = [], [], [], [], [], []
    logger.info("Fig. 14(a) Real 1 Gb/s Ethernet Adaptive Nullspace Spoof Defense (V100, rxdelta, 25 rounds)")
    for run, lbl in adapt_specs:
        c, ov, skn, pl = _extract_timing_tuple(run)
        byz = float(run["byz_accept_cumulative"]) * 100.0
        scr = run["system_metrics"].get("screening_metrics", {})
        vrej = int(scr.get("verify_rejected_edges", 0))
        a_comp.append(c)
        a_ov.append(ov)
        a_skn.append(skn)
        a_pl.append(pl)
        a_byz.append(byz)
        a_vrej.append(vrej)
        logger.info(
            "  {:20s}: rt={:.3f}s (comp={:.3f}, ov={:.3f}, skn={:.3f}, pl+pcie={:.3f}) | byz={:.2f}% | vrej={}",
            lbl.replace("\n", " "),
            c + ov + skn + pl,
            c,
            ov,
            skn,
            pl,
            byz,
            vrej,
        )

    scr_specs = [
        ("4p_none_rxdelta_sketch_q4_ef", "4p_none_rxdelta_v2_full", "No Attack\n(rx)"),
        ("4p_model_poison_rxdelta_sketch_q4_ef", "4p_model_poison_rxdelta_v2_full", "Model\nPoison (rx)"),
        ("4p_sketch_spoof_rxdelta_sketch_q4_ef", "4p_sketch_spoof_rxdelta_v2_full", "Sketch\nForgery (rx)"),
        ("4p_none_sender_sketch_q4_ef", "4p_none_sender_v2_full", "No Attack\n(sender)"),
        ("4p_model_poison_sender_sketch_q4_ef", "4p_model_poison_sender_v2_full", "Model Poison\n(sender)"),
        ("4p_random_noise_sender_sketch_q4_ef", "4p_random_noise_sender_v2_full", "Random Noise\n(sender)"),
    ]
    s_v1_ms, s_v2_ms, speedups = [], [], []
    logger.info("Fig. 14(b) GPU CountSketch Screening Time: v1 Carter-Wegman vs. v2 Fast Hash (ms/peer/round)")
    for kv1, kv2, lbl in scr_specs:
        t1 = _median_val(v1_map[kv1]["system_metrics"]["screening_metrics"], "sketch_sec_per_peer") * 1000.0
        t2 = _median_val(v2_map[kv2]["system_metrics"]["screening_metrics"], "sketch_sec_per_peer") * 1000.0
        sp = t1 / max(t2, 1e-6)
        s_v1_ms.append(t1)
        s_v2_ms.append(t2)
        speedups.append(sp)
        logger.info("  {:18s}: v1={:5.1f} ms -> v2={:4.1f} ms ({:.2f}x)", lbl.replace("\n", " "), t1, t2, sp)

    fig, (ax_ad, ax_sc) = plt.subplots(1, 2, figsize=(16.8, 6.6), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fs.light_grid(ax_ad, "y")
    fs.light_grid(ax_sc, "y")

    xa = np.arange(len(adapt_specs), dtype=float)
    bwa = 0.50
    a_c = np.array(a_comp)
    a_o = np.array(a_ov)
    a_sn = np.array(a_skn)
    a_p = np.array(a_pl)
    ax_ad.bar(xa, a_c, width=bwa, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, label="GPU Compute (+ SHA-256)", zorder=3)
    ax_ad.bar(xa, a_o, bottom=a_c, width=bwa, color=fs.PALETTE["green_3"], edgecolor="black", linewidth=1.5, label="Screen + Quant GPU", zorder=3)
    ax_ad.bar(xa, a_sn, bottom=a_c + a_o, width=bwa, color=fs.PALETTE["teal"], edgecolor="black", linewidth=1.5, label="Commit + Sketch TCP", zorder=3)
    ax_ad.bar(xa, a_p, bottom=a_c + a_o + a_sn, width=bwa, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.5, label="Model Transfer", zorder=3)

    a_tot = a_c + a_o + a_sn + a_p
    for xi, tot, byz, vrej in zip(xa, a_tot, a_byz, a_vrej):
        if xi == 0:
            tag = f"{tot:.2f}s\n{byz:.1f}% accept"
            col = fs.INK
        elif vrej == 0:
            tag = f"{tot:.2f}s\n{byz:.1f}% accept\n(0 caught)"
            col = fs.PALETTE["red_strong"]
        else:
            tag = f"{tot:.2f}s\n{byz:.1f}% accept\n({vrej} caught)"
            col = fs.PALETTE["blue_main"]
        ax_ad.text(xi, tot + 0.08, tag, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col)

    ax_ad.set_xticks(xa)
    ax_ad.set_xticklabels([lbl for _, lbl in adapt_specs], fontsize=10.2)
    ax_ad.set_ylabel("Median Per-Peer Round Time (seconds)")
    ax_ad.set_title("(a) Adaptive Nullspace Forgery Over 1 Gb/s Ethernet", pad=10, fontweight="bold")
    ax_ad.set_xlim(-0.55, len(adapt_specs) - 0.45)
    ax_ad.set_ylim(0, max(a_tot) * 1.38)
    ax_ad.legend(loc="upper right", ncol=1, fontsize=8.8)

    xs = np.arange(len(scr_specs), dtype=float)
    bws = 0.34
    ax_sc.bar(
        xs - 0.19,
        s_v1_ms,
        width=bws,
        color=fs.PALETTE["red_2"],
        edgecolor="black",
        linewidth=1.5,
        label="64-bit Carter-Wegman",
        zorder=3,
    )
    ax_sc.bar(
        xs + 0.19,
        s_v2_ms,
        width=bws,
        color=fs.PALETTE["blue_main"],
        edgecolor="black",
        linewidth=1.5,
        label="Vectorized int32 Avalanche",
        zorder=3,
    )
    for xi, t1, t2, sp in zip(xs, s_v1_ms, s_v2_ms, speedups):
        ax_sc.text(xi + 0.19, t2 + 2.2, f"{sp:.1f}x", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=fs.PALETTE["blue_main"])

    ax_sc.set_xticks(xs)
    ax_sc.set_xticklabels([lbl for _, _, lbl in scr_specs], fontsize=9.8)
    ax_sc.set_ylabel("GPU Screening Time (ms / round)")
    ax_sc.set_title("(b) CountSketch GPU Compute Speedup (4-Peer V100)", pad=10, fontweight="bold")
    ax_sc.set_xlim(-0.55, len(scr_specs) - 0.45)
    ax_sc.set_ylim(0, max(s_v1_ms) * 1.32)
    ax_sc.legend(loc="upper right", ncol=1, fontsize=9.2)

    top = fs.header(
        fig,
        f"Commit-Reveal Prevents Adaptive Nullspace Forgery and Fast Hashing Cuts Screening {min(speedups):.1f}x-{max(speedups):.1f}x",
        f"2x {gpu_name} ({nodes}, {iface} {speed} Mb/s MTU {mtu}, ResNet-18, 25 rounds, seed 42)",
    )
    bot = fs.footnote(
        fig,
        "Panel (a): Deterministic FP32 misses every nullspace forgery (vrej=0, 25.3% Byzantine acceptance, 3.67 s/r); commit-reveal catches all 6 (0.0%, 3.13 s/r FP32; 2.32 s/r 4-bit).",
        f"Panel (b): Vectorized int32 avalanche hashing cuts 4-peer V100 screening time from {min(s_v1_ms):.0f}-{max(s_v1_ms):.0f} ms to {min(s_v2_ms):.0f}-{max(s_v2_ms):.0f} ms ({min(speedups):.1f}x-{max(speedups):.1f}x faster).",
    )
    fig.subplots_adjust(left=0.062, right=0.985, top=top - 0.09, bottom=bot + 0.98 / 6.6, wspace=0.18)
    fs.save(fig, out_dir, "fig14-phase2-v2-v100-adaptive-speedup")


def plot_phase2_v2_octave_50k(
    octave_data: dict[str, object],
    octave_quant_data: dict[str, object],
    octave_v2_data: dict[str, object],
    out_dir: Path,
) -> None:
    """Plot 20-peer 3-seed 50k octave PeerSieve v2 accuracy, compression baselines, and adaptive spoof (Fig. 15).

    Args:
        octave_data: Parsed report/data/phase2_octave_50k_3seed.json dictionary.
        octave_quant_data: Parsed report/data/phase2_octave_quant_50k_3seed.json dictionary.
        octave_v2_data: Parsed report/data/phase2_v2_octave_50k_3seed.json dictionary.
        out_dir: Output directory where PNG and header-free PDF are written.
    """
    hw = octave_v2_data.get("hardware", {})
    gpu_name = str(hw.get("gpu", "NVIDIA A100-PCIE-40GB"))
    gpus_per_job = int(hw.get("gpus_per_job", 8))
    node = str(octave_v2_data.get("node", "octave"))
    total_runs = int(octave_v2_data.get("total_runs", 84))

    suites = octave_v2_data["suites"]
    v2_50k_map = {str(r["run_name"]): r for r in suites["v2_50k"]["aggregated"]}
    base_map = {str(r["run_name"]): r for r in suites["v2_baselines_50k"]["aggregated"]}
    adapt_map = {str(r["run_name"]): r for r in suites["v2_adaptive_50k"]["aggregated"]}
    v1_q_map = {
        (str(r["attack"]), bool(r["sketch_enabled"])): r
        for r in octave_quant_data["suites"]["quant_50k"]["aggregated"]
    }
    scr_map = {
        (str(r["attack"]), bool(r["sketch_enabled"])): r
        for r in octave_data["suites"]["screening_50k"]["aggregated"]
    }

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(19.2, 6.4), gridspec_kw={"width_ratios": [1.22, 1.05, 0.92]})
    for ax in (ax_a, ax_b, ax_c):
        fs.light_grid(ax, "y")

    # Panel (a): v2_50k accuracy across all 6 attacks (v1 flat q4 vs v2_q4_ef vs v2_full)
    atk_specs = [
        ("none", "None"),
        ("label_flip_all", "Label\nFlip"),
        ("model_poison", "Model\nPoison"),
        ("random_noise", "Random\nNoise"),
        ("sketch_spoof", "Sketch\nForgery"),
        ("alie", "ALIE"),
    ]
    xa = np.arange(len(atk_specs), dtype=float)
    bwa = 0.25
    y_bot_a = 85.0
    logger.info("Fig. 15(a) 20-Peer 50k octave v2_50k Final Accuracy (3 seeds)")
    for idx, (atk, _) in enumerate(atk_specs):
        rv2q = v2_50k_map[f"v2_50k/{atk}__v2_q4_ef"]
        rv2f = v2_50k_map[f"v2_50k/{atk}__v2_full"]
        has_v1 = (atk, True) in v1_q_map
        if has_v1:
            rv1 = v1_q_map[(atk, True)]
            ax_a.bar(
                idx - 0.27,
                float(rv1["acc_mean"]) - y_bot_a,
                bottom=y_bot_a,
                yerr=float(rv1["acc_std"]),
                width=bwa,
                color=fs.PALETTE["green_3"],
                edgecolor="black",
                linewidth=1.4,
                error_kw={"ecolor": "black", "elinewidth": 1.1, "capsize": 2.2},
                label=("C1 + C2 (Flat 4-bit)" if idx == 0 else None),
                zorder=3,
            )
            off_q4, off_full = 0.0, 0.27
        else:
            off_q4, off_full = -0.135, 0.135
        ax_a.bar(
            idx + off_q4,
            float(rv2q["acc_mean"]) - y_bot_a,
            bottom=y_bot_a,
            yerr=float(rv2q["acc_std"]),
            width=bwa,
            color=fs.PALETTE["blue_secondary"],
            edgecolor="black",
            linewidth=1.4,
            error_kw={"ecolor": "black", "elinewidth": 1.1, "capsize": 2.2},
            label=("C2 Only (Per-Layer 4-bit)" if idx == 0 else None),
            zorder=3,
        )
        ax_a.bar(
            idx + off_full,
            float(rv2f["acc_mean"]) - y_bot_a,
            bottom=y_bot_a,
            yerr=float(rv2f["acc_std"]),
            width=bwa,
            color=fs.PALETTE["blue_main"],
            edgecolor="black",
            linewidth=1.4,
            error_kw={"ecolor": "black", "elinewidth": 1.1, "capsize": 2.2},
            label=("C1 + C2 (Per-Layer 4-bit)" if idx == 0 else None),
            zorder=3,
        )
        logger.info(
            "  {:15s}: v2_q4={:.2f}+/-{:.2f}% | v2_full={:.2f}+/-{:.2f}% | byz={:.2f}% | saved={:.2f}%",
            atk,
            float(rv2q["acc_mean"]),
            float(rv2q["acc_std"]),
            float(rv2f["acc_mean"]),
            float(rv2f["acc_std"]),
            float(rv2f["byz_accept_mean"]),
            float(rv2f["total_bandwidth_saved_pct_mean"]),
        )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl in atk_specs], fontsize=9.6)
    ax_a.set_ylabel("Final Benign Accuracy (%)")
    ax_a.set_title("(a) Six-Attack Accuracy (20 Peers, 3 Seeds)", pad=10, fontweight="bold")
    ax_a.set_xlim(-0.55, len(atk_specs) - 0.45)
    ax_a.set_ylim(y_bot_a, 94.8)
    ax_a.legend(loc="upper right", ncol=1, fontsize=8.4)

    # Panel (b): Baselines comparison on none, model_poison, alie (INT8 vs Top-k vs v2 Full wire traffic)
    base_atks = [("none", "None"), ("model_poison", "Model\nPoison"), ("alie", "ALIE")]
    xb = np.arange(len(base_atks), dtype=float)
    bwb = 0.23
    logger.info("Fig. 15(b) 20-Peer 50k octave Compression Baselines (INT8 vs Top-k vs v2 4-Bit)")
    for idx, (atk, _) in enumerate(base_atks):
        rq8 = base_map[f"v2_baselines_50k/{atk}__v2_sketch_q8_ef"]
        rtk = base_map[f"v2_baselines_50k/{atk}__v2_sketch_topk_ef"]
        rq4 = v2_50k_map[f"v2_50k/{atk}__v2_full"]
        w_fp32 = float(scr_map[(atk, True)]["wire_screened_mb"]) if (atk, True) in scr_map else float(rq4["wire_unscreened_mb"])
        bars = [
            (-0.26, float(rq8["wire_actual_mb"]), float(rq8["acc_mean"]), fs.PALETTE["gray"], "Screen + INT8"),
            (0.0, float(rtk["wire_actual_mb"]), float(rtk["acc_mean"]), fs.PALETTE["red_2"], "Screen + Top-k"),
            (+0.26, float(rq4["wire_actual_mb"]), float(rq4["acc_mean"]), fs.PALETTE["blue_main"], "PeerSieve (4-bit)"),
        ]
        for off, wv, av, col, lbl in bars:
            ax_b.bar(idx + off, wv, width=bwb, color=col, edgecolor="black", linewidth=1.4, label=(lbl if idx == 0 else None), zorder=3)
            ax_b.text(idx + off, wv + 1.5, f"{av:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=fs.INK)
        logger.info(
            "  {:15s}: C1_FP32={:.1f} MB | Q8={:.1f} MB ({:.2f}%) | Top-k={:.1f} MB ({:.2f}%) | v2_Q4={:.1f} MB ({:.2f}%)",
            atk,
            w_fp32,
            float(rq8["wire_actual_mb"]),
            float(rq8["acc_mean"]),
            float(rtk["wire_actual_mb"]),
            float(rtk["acc_mean"]),
            float(rq4["wire_actual_mb"]),
            float(rq4["acc_mean"]),
        )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in base_atks], fontsize=10.0)
    ax_b.set_ylabel("Received traffic / round (MB)")
    ax_b.set_title("(b) Compression Baselines: Traffic & Accuracy", pad=10, fontweight="bold")
    ax_b.set_xlim(-0.55, len(base_atks) - 0.45)
    ax_b.set_ylim(0, max(float(base_map[f"v2_baselines_50k/{a}__v2_sketch_q8_ef"]["wire_actual_mb"]) for a, _ in base_atks) * 1.38)
    ax_b.legend(loc="upper right", ncol=1, fontsize=8.4)

    # Panel (c): v2_adaptive_50k Byzantine acceptance & bandwidth saved
    ad_specs = [
        ("v2_adaptive_50k/adaptive_sketch_spoof__v1_det_fp32", "Det.\nFP32", fs.PALETTE["red_strong"]),
        ("v2_adaptive_50k/adaptive_sketch_spoof__v2_cr_fp32", "Commit\nFP32", fs.PALETTE["blue_secondary"]),
        ("v2_adaptive_50k/adaptive_sketch_spoof__v1_det_q4", "Det.\n4-bit", fs.PALETTE["green_3"]),
        ("v2_adaptive_50k/adaptive_sketch_spoof__v2_full_q4", "Full\n4-bit", fs.PALETTE["blue_main"]),
    ]
    xc = np.arange(len(ad_specs), dtype=float)
    byz_vals, byz_stds, sav_vals, cols_c = [], [], [], []
    logger.info("Fig. 15(c) 20-Peer 50k octave Adaptive Nullspace Spoof (v2_adaptive_50k)")
    for key, lbl, col in ad_specs:
        ra = adapt_map[key]
        byz_vals.append(float(ra["byz_accept_mean"]))
        byz_stds.append(float(ra["byz_accept_std"]))
        sav_vals.append(float(ra["total_bandwidth_saved_pct_mean"]))
        cols_c.append(col)
        logger.info(
            "  {:12s}: byz={:.2f}+/-{:.2f}% | vrej={:.1f} | qed={:.1f} | saved={:.2f}% | acc={:.2f}%",
            lbl.replace("\n", " "),
            float(ra["byz_accept_mean"]),
            float(ra["byz_accept_std"]),
            float(ra["verify_rejected_edges_mean"]),
            float(ra["quarantined_edges_mean"]),
            float(ra["total_bandwidth_saved_pct_mean"]),
            float(ra["acc_mean"]),
        )
    ax_c.bar(
        xc,
        byz_vals,
        yerr=byz_stds,
        width=0.52,
        color=cols_c,
        edgecolor="black",
        linewidth=1.5,
        error_kw={"ecolor": "black", "elinewidth": 1.2, "capsize": 2.5},
        zorder=3,
    )
    max_top_c = max(bv + bs for bv, bs in zip(byz_vals, byz_stds))
    for xi, bv, bs, sv, (key, _, _) in zip(xc, byz_vals, byz_stds, sav_vals, ad_specs):
        vrej = float(adapt_map[key]["verify_rejected_edges_mean"])
        col_txt = fs.PALETTE["red_strong"] if bv > 0.05 else fs.PALETTE["blue_main"]
        ax_c.text(
            xi,
            bv + bs + 1.4,
            f"{bv:.1f}%\n{vrej:.0f} caught\n-{sv:.0f}% BW",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=col_txt,
        )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl, _ in ad_specs], fontsize=9.4)
    ax_c.set_ylabel("Byzantine Acceptance (%)")
    ax_c.set_title("(c) Adaptive Sketch Forgery (3 Seeds)", pad=10, fontweight="bold")
    ax_c.set_xlim(-0.55, len(ad_specs) - 0.45)
    ax_c.set_ylim(0, max(max_top_c * 1.38, 42.0))

    q8_q4_ratios = [
        float(base_map[f"v2_baselines_50k/{a}__v2_sketch_q8_ef"]["wire_actual_mb"])
        / max(float(v2_50k_map[f"v2_50k/{a}__v2_full"]["wire_actual_mb"]), 1e-6)
        for a, _ in base_atks
    ]
    top = fs.header(
        fig,
        "Full 20-Peer 50k Evaluation: Six Attacks, Compression Baselines, and Adaptive Forgery",
        f"{gpus_per_job}x {gpu_name} ({total_runs} runs, ResNet-18, 2,500 images/peer, 25 rounds, 3 seeds, rxdelta)",
    )
    bot = fs.footnote(
        fig,
        f"Panels (a)-(b): Per-layer 4-bit + screening covers 6 attacks while using {min(q8_q4_ratios):.1f}x-{max(q8_q4_ratios):.1f}x less network traffic than INT8.",
        "Panel (c): Stage 0 commit-reveal eliminates adaptive nullspace forgery acceptance (vrej > 0) and increases bandwidth savings over deterministic FP32.",
    )
    fig.subplots_adjust(left=0.048, right=0.988, top=top - 0.08, bottom=bot + 0.92 / 6.4, wspace=0.22)
    fs.save(fig, out_dir, "fig15-phase2-v2-octave-50k")


def plot_phase2_ablation_v100_ethernet(
    ablation_v100_data: dict[str, object],
    out_dir: Path,
    ablation_octave_data: dict[str, object] | None = None,
) -> None:
    """Plot 2-panel component ablation: V100 Ethernet breakdown and 20-peer Byzantine acceptance (Fig. 16).

    Args:
        ablation_v100_data: Parsed report/data/phase2_ablation_v100_2node.json dictionary.
        out_dir: Output directory where PNG and header-free PDF are written.
        ablation_octave_data: Optional parsed report/data/phase2_ablation_octave_50k_3seed.json dictionary
            for Panel (b) Byzantine acceptance comparison (4-Bit Only vs. Full PeerSieve).
    """
    runs = ablation_v100_data["runs"]
    rx_map = {
        (str(r["attack"]), str(r["arm"])): r["metrics"]
        for r in runs
        if str(r["anchor"]) == "receiver"
    }

    atk_specs = [
        ("none", "No\nAttack"),
        ("label_flip_all", "Label\nFlip"),
        ("model_poison", "Model\nPoison"),
        ("random_noise", "Random\nNoise"),
        ("sketch_spoof", "Sketch\nForgery"),
        ("alie", "ALIE"),
    ]
    arm_specs = [
        ("basic", "Transfer: FP32 Baseline", fs.PALETTE["red_2"]),
        ("sketch_quarantine", "Transfer: Screening (FP32)", fs.PALETTE["teal"]),
        ("q4", "Transfer: 4-Bit Only", fs.PALETTE["blue_secondary"]),
        ("full", "Transfer: Full PeerSieve", fs.PALETTE["blue_main"]),
    ]

    if ablation_octave_data is not None:
        fig, (ax, ax_byz) = plt.subplots(1, 2, figsize=(17.6, 6.1), gridspec_kw={"width_ratios": [1.55, 0.95]})
        fs.light_grid(ax, "y")
        fs.light_grid(ax_byz, "y")
    else:
        fig, ax = plt.subplots(1, 1, figsize=(12.6, 6.0))
        ax_byz = None
        fs.light_grid(ax, "y")

    x = np.arange(len(atk_specs), dtype=float) * 1.15
    bw = 0.21
    offs = [-0.345, -0.115, +0.115, +0.345]

    totals_by_arm: dict[str, list[float]] = {arm: [] for arm, _, _ in arm_specs}
    logger.info("Fig. 16 Component Ablation: 4-Peer V100 Receiver-Anchored Round Time (seconds)")
    for arm_idx, (arm, tx_label, tx_col) in enumerate(arm_specs):
        gpu_tv, aggs, ovhs, txs = [], [], [], []
        for atk, _ in atk_specs:
            m = rx_map[(atk, arm)]
            rc = m["round_components_sec"]
            tv = float(rc["train"]) + float(rc["val"])
            ag = float(rc["agg"])
            o = float(rc["quant"]) + float(rc["screen"])
            t = float(rc["d2h"]) + float(rc["tcp"]) + float(rc["h2d"])
            gpu_tv.append(tv)
            aggs.append(ag)
            ovhs.append(o)
            txs.append(t)
            totals_by_arm[arm].append(float(m["round_latency_sec"]))
        tv_arr = np.array(gpu_tv)
        ag_arr = np.array(aggs)
        o_arr = np.array(ovhs)
        t_arr = np.array(txs)
        pos = x + offs[arm_idx]
        ax.bar(
            pos,
            tv_arr,
            width=bw,
            color=fs.PALETTE["gray"],
            edgecolor="black",
            linewidth=1.3,
            label=("GPU Train + Val" if arm_idx == 0 else None),
            zorder=3,
        )
        ax.bar(
            pos,
            ag_arr,
            bottom=tv_arr,
            width=bw,
            color=fs.PALETTE["highlight"],
            edgecolor="black",
            linewidth=1.1,
            label=("SHA-256 Verify + Agg" if arm_idx == 1 else None),
            zorder=3,
        )
        if arm != "basic":
            ax.bar(
                pos,
                o_arr,
                bottom=tv_arr + ag_arr,
                width=bw,
                color=fs.PALETTE["green_3"],
                edgecolor="black",
                linewidth=1.2,
                label=("Screen + Quant GPU" if arm_idx == 1 else None),
                zorder=3,
            )
        ax.bar(
            pos,
            t_arr,
            bottom=tv_arr + ag_arr + o_arr,
            width=bw,
            color=tx_col,
            edgecolor="black",
            linewidth=1.3,
            label=tx_label,
            zorder=3,
        )

    for idx, (atk, _) in enumerate(atk_specs):
        t_base = totals_by_arm["basic"][idx]
        t_scr = totals_by_arm["sketch_quarantine"][idx]
        t_q4 = totals_by_arm["q4"][idx]
        t_full = totals_by_arm["full"][idx]
        diff_pct = 100.0 * (t_full - t_base) / max(t_base, 1e-9)
        ax.text(x[idx] + offs[0], t_base + 0.08, f"{t_base:.2f}s", ha="center", va="bottom", fontsize=8.0, color=fs.INK)
        if atk == "label_flip_all":
            ax.text(x[idx] + offs[1], t_scr + 0.08, f"{t_scr:.2f}s", ha="center", va="bottom", fontsize=7.9, color=fs.PALETTE["teal"], fontweight="bold")
        ax.text(
            x[idx] + offs[3] + 0.04,
            t_full + 0.08,
            f"{t_full:.2f}s\n({diff_pct:+.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color=fs.PALETTE["blue_main"],
        )
        logger.info(
            "  {:15s}: basic={:.3f}s | scr={:.3f}s | q4={:.3f}s | full={:.3f}s ({:+.1f}%)",
            atk,
            t_base,
            t_scr,
            t_q4,
            t_full,
            diff_pct,
        )

    ax.annotate(
        "2-epoch straggler wait\n(wall: 102.7s vs. 101.3s)",
        xy=(x[1] + offs[3] + 0.04, totals_by_arm["full"][1] + 0.68),
        xytext=(x[2] + 0.55, 4.95),
        ha="center",
        va="center",
        fontsize=7.9,
        color=fs.INK,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8F9FA", "edgecolor": fs.PALETTE["blue_main"], "linewidth": 1.0},
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["blue_main"], "linewidth": 1.1, "connectionstyle": "arc3,rad=0.16"},
        zorder=5,
    )

    ymax = max(max(v) for v in totals_by_arm.values()) * 1.44
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in atk_specs], fontsize=9.8)
    ax.set_ylabel("Median Per-Peer Round Time (seconds)")
    ax.set_title("(a) 4-Peer 1 Gb/s Ethernet Round Time (4 Configurations)" if ax_byz is not None else "Component Ablation: 4-Peer 1 Gb/s Ethernet Round Time (6 Attacks)", pad=10, fontweight="bold")
    ax.set_xlim(x[0] - 0.62, x[-1] + 0.68)
    ax.set_ylim(0, ymax)
    ax.legend(loc="upper center", ncol=4 if ax_byz is not None else 3, fontsize=8.0, columnspacing=0.8, handletextpad=0.4)

    if ax_byz is not None and ablation_octave_data is not None:
        oct_runs = ablation_octave_data["runs"]
        byz_atks = [
            ("label_flip_all", "Label\nFlip"),
            ("model_poison", "Model\nPoison"),
            ("random_noise", "Random\nNoise"),
            ("sketch_spoof", "Sketch\nForgery"),
            ("alie", "ALIE"),
        ]
        xb = np.arange(len(byz_atks), dtype=float)
        bwb = 0.35
        offb = 0.19
        q4_byz, full_byz = [], []
        for atk, _ in byz_atks:
            q4_vals = [float(r["metrics"]["byz_accept_pct"]) for r in oct_runs if str(r["anchor"]) == "receiver" and str(r["attack"]) == atk and str(r["arm"]) == "q4"]
            f_vals = [float(r["metrics"]["byz_accept_pct"]) for r in oct_runs if str(r["anchor"]) == "receiver" and str(r["attack"]) == atk and str(r["arm"]) == "full"]
            q4_byz.append(float(np.mean(q4_vals)))
            full_byz.append(float(np.mean(f_vals)))
        ax_byz.bar(xb - offb, q4_byz, width=bwb, color=fs.PALETTE["blue_secondary"], edgecolor="black", linewidth=1.3, label="4-Bit Only", zorder=3)
        ax_byz.bar(xb + offb, full_byz, width=bwb, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.3, label="Full PeerSieve (+ Screening)", zorder=3)
        for idx, (atk, _) in enumerate(byz_atks):
            vq, vf = q4_byz[idx], full_byz[idx]
            ax_byz.text(xb[idx] - offb, vq + 1.8, f"{vq:.1f}%", ha="center", va="bottom", fontsize=7.8, color=fs.INK)
            if atk in ("model_poison", "sketch_spoof"):
                delta = vf - vq
                ax_byz.text(
                    xb[idx] + offb + 0.02,
                    vf + 1.8,
                    f"{vf:.1f}%\n({delta:.0f} pp)",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color=fs.PALETTE["blue_main"],
                )
            else:
                ax_byz.text(xb[idx] + offb, vf + 1.8, f"{vf:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=fs.PALETTE["blue_main"])
        ax_byz.set_xticks(xb)
        ax_byz.set_xticklabels([lbl for _, lbl in byz_atks], fontsize=9.8)
        ax_byz.set_ylabel("Byzantine Acceptance (%)")
        ax_byz.set_title("(b) Why Add Screening: 20-Peer Attacker Acceptance", pad=10, fontweight="bold")
        ax_byz.set_xlim(-0.55, len(byz_atks) - 0.45)
        ax_byz.set_ylim(0, 122.0)
        ax_byz.legend(loc="upper left", ncol=1, fontsize=8.4)

    top = fs.header(
        fig,
        "Component Ablation: 1 Gb/s Ethernet Latency Breakdown and Byzantine Defense",
        "4-peer V100 1 Gb/s Ethernet breakdown (panel a) and 20-peer 3-seed Byzantine acceptance (panel b), receiver-anchored",
    )
    bot = fs.footnote(
        fig,
        "Panel (a): Yellow SHA-256 band explains why FP32 screening alone slows down (+0.17-0.24 s); 4-bit cuts it >10x (0.01-0.02 s).",
        "Panel (b): 4-bit alone leaves 46.2% poisoning and forgery acceptance; adding screening cuts them to 23.5% and 0.0%.",
    )
    if ax_byz is not None:
        fig.subplots_adjust(left=0.048, right=0.988, top=top - 0.09, bottom=bot + 0.88 / 6.1, wspace=0.17)
    else:
        fig.subplots_adjust(left=0.068, right=0.985, top=top - 0.09, bottom=bot + 0.85 / 6.0)
    fs.save(fig, out_dir, "fig16-phase2-ablation-v100-ethernet")


def plot_phase2_ablation_20peer_50k(
    ablation_octave_data: dict[str, object],
    out_dir: Path,
) -> None:
    """Plot matched 20-peer 3-seed accuracy and receive traffic across all four 2x2 ablation arms (Fig. 17).

    Args:
        ablation_octave_data: Parsed report/data/phase2_ablation_octave_50k_3seed.json dictionary.
        out_dir: Output directory where PNG and header-free PDF are written.
    """
    runs = ablation_octave_data["runs"]
    atk_specs = [
        ("none", "None"),
        ("label_flip_all", "Label\nFlip"),
        ("model_poison", "Model\nPoison"),
        ("random_noise", "Random\nNoise"),
        ("sketch_spoof", "Sketch\nForgery"),
        ("alie", "ALIE"),
    ]
    arm_specs = [
        ("basic", "FP32 Baseline", fs.PALETTE["red_2"]),
        ("sketch_quarantine", "Pre-Transfer Screening", fs.PALETTE["teal"]),
        ("q4", "4-Bit Compression", fs.PALETTE["blue_secondary"]),
        ("full", "Full PeerSieve", fs.PALETTE["blue_main"]),
    ]

    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in runs:
        if str(r["anchor"]) != "receiver":
            continue
        grouped.setdefault((str(r["attack"]), str(r["arm"])), []).append(r["metrics"])

    fig, (ax_acc, ax_wire) = plt.subplots(1, 2, figsize=(15.4, 5.8), gridspec_kw={"width_ratios": [1.0, 1.0]})
    fs.light_grid(ax_acc, "y")
    fs.light_grid(ax_wire, "y")

    x = np.arange(len(atk_specs), dtype=float)
    bw = 0.19
    offs = [-0.30, -0.10, +0.10, +0.30]
    y_bot = 85.0

    logger.info("Fig. 17 Matched 20-Peer 3-Seed Receiver-Anchored Ablation Accuracy & Traffic")
    for arm_idx, (arm, lbl, col) in enumerate(arm_specs):
        acc_m, acc_s, wire_m = [], [], []
        for atk, _ in atk_specs:
            ms = grouped[(atk, arm)]
            accs = np.array([float(m["final_acc_pct"]) for m in ms], dtype=float)
            wires = np.array([float(m["wire_mb_per_peer_round"]) for m in ms], dtype=float)
            acc_m.append(float(np.mean(accs)))
            acc_s.append(float(np.std(accs)))
            wire_m.append(float(np.mean(wires)))
        pos = x + offs[arm_idx]
        ax_acc.bar(
            pos,
            np.array(acc_m) - y_bot,
            bottom=y_bot,
            yerr=acc_s,
            width=bw,
            color=col,
            edgecolor="black",
            linewidth=1.3,
            error_kw={"ecolor": "black", "elinewidth": 1.0, "capsize": 2.0},
            label=lbl,
            zorder=3,
        )
        ax_wire.bar(
            pos,
            wire_m,
            width=bw,
            color=col,
            edgecolor="black",
            linewidth=1.3,
            label=lbl,
            zorder=3,
        )
        if arm == "full":
            for idx, (atk, _) in enumerate(atk_specs):
                base_w = float(np.mean([float(m["wire_mb_per_peer_round"]) for m in grouped[(atk, "basic")]]))
                sav = 100.0 * (1.0 - wire_m[idx] / max(base_w, 1e-9))
                ax_wire.text(
                    pos[idx] + 0.04,
                    wire_m[idx] + 7.0,
                    f"-{sav:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold",
                    color=fs.PALETTE["blue_main"],
                )
                logger.info(
                    "  {:15s}: full acc={:.2f}+/-{:.2f}% | wire={:.2f} MB/r (-{:.1f}%)",
                    atk,
                    acc_m[idx],
                    acc_s[idx],
                    wire_m[idx],
                    sav,
                )

    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels([lbl for _, lbl in atk_specs], fontsize=10.2)
    ax_acc.set_ylabel("Final Benign Peer Accuracy (%)")
    ax_acc.set_title("(a) 20-Peer 3-Seed Accuracy (6 Attacks)", pad=10, fontweight="bold")
    ax_acc.set_xlim(-0.55, len(atk_specs) - 0.45)
    ax_acc.set_ylim(y_bot, 94.8)
    ax_acc.legend(loc="upper right", ncol=2, fontsize=8.4, columnspacing=0.9, handletextpad=0.4)

    ax_wire.set_xticks(x)
    ax_wire.set_xticklabels([lbl for _, lbl in atk_specs], fontsize=10.2)
    ax_wire.set_ylabel("Received Traffic / Peer / Round (MB)")
    ax_wire.set_title("(b) 20-Peer Receive Traffic & Savings", pad=10, fontweight="bold")
    ax_wire.set_xlim(-0.55, len(atk_specs) - 0.45)
    ax_wire.set_ylim(0, 385.0)
    ax_wire.legend(loc="upper right", ncol=2, fontsize=8.4, columnspacing=0.9, handletextpad=0.4)

    top = fs.header(
        fig,
        "Matched 20-Peer 50k CIFAR-10 Accuracy and Receive Traffic Across Ablation Arms",
        "8x NVIDIA A100-PCIE-40GB (20 peers, Erdos-Renyi p=0.3, 30% Byzantine on attacks, 25 rounds, 3 seeds, receiver-anchored)",
    )
    bot = fs.footnote(
        fig,
        "Panel (a): Full PeerSieve matches or exceeds FP32 accuracy on four of six attacks and stays within 0.06 pp on the other two.",
        "Panel (b): 4-bit compression supplies the main 85.9% reduction, and pre-transfer screening pushes poisoning/noise/forgery savings to 89.9-91.0%.",
    )
    fig.subplots_adjust(left=0.055, right=0.988, top=top - 0.09, bottom=bot + 0.90 / 5.8, wspace=0.18)
    fs.save(fig, out_dir, "fig17-phase2-ablation-20peer-50k")


def plot_phase2_baselines_and_controls(
    q_data: dict[str, object],
    v2_data: dict[str, object],
    octave_v2_data: dict[str, object],
    out_dir: Path,
) -> None:
    """Plot compression baselines, GPU hashing speedup, and historical adaptive forgery (Fig. 18).

    Args:
        q_data: Parsed report/data/phase2_v100_quant_2node.json dictionary (for 64-bit Carter-Wegman timing).
        v2_data: Parsed report/data/phase2_v2_v100_2node.json dictionary (for 32-bit avalanche timing).
        octave_v2_data: Parsed report/data/phase2_v2_octave_50k_3seed.json dictionary.
        out_dir: Output directory where PNG and header-free PDF are written.
    """
    suites = octave_v2_data["suites"]
    v2_50k_map = {str(r["run_name"]): r for r in suites["v2_50k"]["aggregated"]}
    base_map = {str(r["run_name"]): r for r in suites["v2_baselines_50k"]["aggregated"]}
    adapt_map = {str(r["run_name"]): r for r in suites["v2_adaptive_50k"]["aggregated"]}
    v1_map = {str(r["label"]): r for r in q_data["runs"]}
    v2_map = {str(r["label"]): r for r in v2_data["runs"]}

    fig, (ax_b, ax_sc, ax_c) = plt.subplots(1, 3, figsize=(19.0, 6.0), gridspec_kw={"width_ratios": [1.02, 1.32, 0.96]})
    for ax in (ax_b, ax_sc, ax_c):
        fs.light_grid(ax, "y")

    # Panel (a): Compression baselines (INT8 vs Top-k vs PeerSieve 4-bit)
    base_atks = [("none", "None"), ("model_poison", "Model\nPoison"), ("alie", "ALIE")]
    xb = np.arange(len(base_atks), dtype=float)
    bwb = 0.24
    for idx, (atk, _) in enumerate(base_atks):
        rq8 = base_map[f"v2_baselines_50k/{atk}__v2_sketch_q8_ef"]
        rtk = base_map[f"v2_baselines_50k/{atk}__v2_sketch_topk_ef"]
        rq4 = v2_50k_map[f"v2_50k/{atk}__v2_full"]
        bars = [
            (-0.27, float(rq8["wire_actual_mb"]), float(rq8["acc_mean"]), fs.PALETTE["gray"], "Screen + INT8"),
            (0.0, float(rtk["wire_actual_mb"]), float(rtk["acc_mean"]), fs.PALETTE["red_2"], "Screen + Top-k (7.03%)"),
            (+0.27, float(rq4["wire_actual_mb"]), float(rq4["acc_mean"]), fs.PALETTE["blue_main"], "PeerSieve (4-bit)"),
        ]
        for off, wv, av, col, lbl in bars:
            ax_b.bar(idx + off, wv, width=bwb, color=col, edgecolor="black", linewidth=1.4, label=(lbl if idx == 0 else None), zorder=3)
            ax_b.text(idx + off, wv + 1.5, f"{av:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=fs.INK)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in base_atks], fontsize=10.2)
    ax_b.set_ylabel("Received Traffic / Round (MB)")
    ax_b.set_title("(a) Compression Baselines (20 Peers)", pad=10, fontweight="bold")
    ax_b.set_xlim(-0.55, len(base_atks) - 0.45)
    ax_b.set_ylim(0, 102.0)
    ax_b.legend(loc="upper right", ncol=1, fontsize=8.4)

    # Panel (b): GPU CountSketch hashing speedup (64-bit Carter-Wegman vs Vectorized int32 Avalanche)
    scr_specs = [
        ("4p_none_rxdelta_sketch_q4_ef", "4p_none_rxdelta_v2_full", "No Atk\n(rx)"),
        ("4p_model_poison_rxdelta_sketch_q4_ef", "4p_model_poison_rxdelta_v2_full", "Poison\n(rx)"),
        ("4p_sketch_spoof_rxdelta_sketch_q4_ef", "4p_sketch_spoof_rxdelta_v2_full", "Forgery\n(rx)"),
        ("4p_none_sender_sketch_q4_ef", "4p_none_sender_v2_full", "No Atk\n(snd)"),
        ("4p_model_poison_sender_sketch_q4_ef", "4p_model_poison_sender_v2_full", "Poison\n(snd)"),
        ("4p_random_noise_sender_sketch_q4_ef", "4p_random_noise_sender_v2_full", "Noise\n(snd)"),
    ]
    s_v1_ms, s_v2_ms, speedups = [], [], []
    for kv1, kv2, _ in scr_specs:
        t1 = _median_val(v1_map[kv1]["system_metrics"]["screening_metrics"], "sketch_sec_per_peer") * 1000.0
        t2 = _median_val(v2_map[kv2]["system_metrics"]["screening_metrics"], "sketch_sec_per_peer") * 1000.0
        s_v1_ms.append(t1)
        s_v2_ms.append(t2)
        speedups.append(t1 / max(t2, 1e-6))
    xs = np.arange(len(scr_specs), dtype=float)
    bws = 0.34
    ax_sc.bar(xs - 0.19, s_v1_ms, width=bws, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.4, label="64-bit Carter-Wegman", zorder=3)
    ax_sc.bar(xs + 0.19, s_v2_ms, width=bws, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.4, label="Vectorized int32 Avalanche", zorder=3)
    for xi, t2, sp in zip(xs, s_v2_ms, speedups):
        ax_sc.text(xi + 0.19, t2 + 2.2, f"{sp:.1f}x", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=fs.PALETTE["blue_main"])
    ax_sc.set_xticks(xs)
    ax_sc.set_xticklabels([lbl for _, _, lbl in scr_specs], fontsize=9.6)
    ax_sc.set_ylabel("GPU Screening Time (ms / round)")
    ax_sc.set_title("(b) CountSketch GPU Hashing (4-Peer V100)", pad=10, fontweight="bold")
    ax_sc.set_xlim(-0.55, len(scr_specs) - 0.45)
    ax_sc.set_ylim(0, max(s_v1_ms) * 1.32)
    ax_sc.legend(loc="upper right", ncol=1, fontsize=8.4)

    # Panel (c): Historical adaptive sketch forgery (20 peers, 3 seeds)
    ad_specs = [
        ("v2_adaptive_50k/adaptive_sketch_spoof__v1_det_fp32", "Det.\nFP32", fs.PALETTE["red_strong"]),
        ("v2_adaptive_50k/adaptive_sketch_spoof__v2_cr_fp32", "Commit\nFP32", fs.PALETTE["blue_secondary"]),
        ("v2_adaptive_50k/adaptive_sketch_spoof__v1_det_q4", "Det.\n4-bit", fs.PALETTE["green_3"]),
        ("v2_adaptive_50k/adaptive_sketch_spoof__v2_full_q4", "Full\n4-bit", fs.PALETTE["blue_main"]),
    ]
    xc = np.arange(len(ad_specs), dtype=float)
    byz_vals = [float(adapt_map[k]["byz_accept_mean"]) for k, _, _ in ad_specs]
    byz_stds = [float(adapt_map[k]["byz_accept_std"]) for k, _, _ in ad_specs]
    sav_vals = [float(adapt_map[k]["total_bandwidth_saved_pct_mean"]) for k, _, _ in ad_specs]
    cols_c = [col for _, _, col in ad_specs]
    ax_c.bar(
        xc,
        byz_vals,
        yerr=byz_stds,
        width=0.52,
        color=cols_c,
        edgecolor="black",
        linewidth=1.4,
        error_kw={"ecolor": "black", "elinewidth": 1.1, "capsize": 2.4},
        zorder=3,
    )
    max_top_c = max(bv + bs for bv, bs in zip(byz_vals, byz_stds))
    for xi, bv, bs, sv, (key, _, _) in zip(xc, byz_vals, byz_stds, sav_vals, ad_specs):
        vrej = float(adapt_map[key]["verify_rejected_edges_mean"])
        col_txt = fs.PALETTE["red_strong"] if bv > 0.05 else fs.PALETTE["blue_main"]
        ax_c.text(
            xi,
            bv + bs + 1.4,
            f"{bv:.1f}%\n{vrej:.0f} caught\n-{sv:.0f}% BW",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=col_txt,
        )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl, _ in ad_specs], fontsize=9.6)
    ax_c.set_ylabel("Byzantine Acceptance (%)")
    ax_c.set_title("(c) Historical Adaptive Forgery (20 Peers)", pad=10, fontweight="bold")
    ax_c.set_xlim(-0.55, len(ad_specs) - 0.45)
    ax_c.set_ylim(0, max(max_top_c * 1.38, 44.0))

    top = fs.header(
        fig,
        "Compression Baselines, GPU Hashing Speedup, and Adaptive Forgery Control",
        "20-peer 3-seed A100 baselines and adaptive forgery (panels a, c); 4-peer V100 GPU screening time (panel b)",
    )
    bot = fs.footnote(
        fig,
        "Panel (a): Per-layer 4-bit matches INT8 at 1.83x-1.88x lower traffic and beats equal-budget 7.03% Top-k by 0.66-0.79 pp.",
        f"Panel (b): Vectorized int32 hashing speeds up V100 screening by {min(speedups):.1f}x-{max(speedups):.1f}x. Panel (c): Historical commit-reveal prototype (see text).",
    )
    fig.subplots_adjust(left=0.048, right=0.988, top=top - 0.09, bottom=bot + 0.92 / 6.0, wspace=0.22)
    fs.save(fig, out_dir, "fig18-phase2-baselines-and-controls")


def plot_phase2_e2e_summary(
    ablation_v100_data: dict[str, object],
    ablation_octave_data: dict[str, object],
    out_dir: Path,
) -> None:
    """Plot end-to-end comparison of TrustGraph-DFL (FP32) vs. PeerSieve on V100 Ethernet and 20-peer A100 (Fig. 19).

    Args:
        ablation_v100_data: Parsed report/data/phase2_ablation_v100_2node.json dictionary.
        ablation_octave_data: Parsed report/data/phase2_ablation_octave_50k_3seed.json dictionary.
        out_dir: Output directory where PNG and header-free PDF are written.
    """
    atk_specs = [
        ("none", "No\nAttack"),
        ("label_flip_all", "Label\nFlip"),
        ("model_poison", "Model\nPoison"),
        ("random_noise", "Random\nNoise"),
        ("sketch_spoof", "Sketch\nForgery"),
        ("alie", "ALIE"),
    ]
    rx_v100 = {
        (str(r["attack"]), str(r["arm"])): r["metrics"]
        for r in ablation_v100_data["runs"]
        if str(r["anchor"]) == "receiver"
    }
    rx_oct: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in ablation_octave_data["runs"]:
        if str(r["anchor"]) != "receiver":
            continue
        rx_oct.setdefault((str(r["attack"]), str(r["arm"])), []).append(r["metrics"])

    fig, (ax_lat, ax_net) = plt.subplots(1, 2, figsize=(15.4, 5.8), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fs.light_grid(ax_lat, "y")
    fs.light_grid(ax_net, "y")

    x = np.arange(len(atk_specs), dtype=float)
    bw = 0.34
    off = 0.19

    # Panel (a): 4-Peer 1 Gb/s Ethernet Round Time (TrustGraph-DFL FP32 vs PeerSieve)
    b_c, b_tx, f_c, f_ov, f_tx = [], [], [], [], []
    b_tot, f_tot = [], []
    for atk, _ in atk_specs:
        mb = rx_v100[(atk, "basic")]
        mf = rx_v100[(atk, "full")]
        rcb = mb["round_components_sec"]
        rcf = mf["round_components_sec"]
        b_c.append(float(rcb["train"]) + float(rcb["val"]) + float(rcb["agg"]))
        b_tx.append(float(rcb["d2h"]) + float(rcb["tcp"]) + float(rcb["h2d"]))
        f_c.append(float(rcf["train"]) + float(rcf["val"]) + float(rcf["agg"]))
        f_ov.append(float(rcf["quant"]) + float(rcf["screen"]))
        f_tx.append(float(rcf["d2h"]) + float(rcf["tcp"]) + float(rcf["h2d"]))
        b_tot.append(float(mb["round_latency_sec"]))
        f_tot.append(float(mf["round_latency_sec"]))

    b_c_a, b_tx_a = np.array(b_c), np.array(b_tx)
    f_c_a, f_ov_a, f_tx_a = np.array(f_c), np.array(f_ov), np.array(f_tx)
    ax_lat.bar(x - off, b_c_a, width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.4, label="GPU Compute", zorder=3)
    ax_lat.bar(x - off, b_tx_a, bottom=b_c_a, width=bw, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.4, label="Transfer: TrustGraph-DFL (FP32)", zorder=3)
    ax_lat.bar(x + off, f_c_a, width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.4, zorder=3)
    ax_lat.bar(x + off, f_ov_a, bottom=f_c_a, width=bw, color=fs.PALETTE["green_3"], edgecolor="black", linewidth=1.4, label="Screen + Quant Overhead", zorder=3)
    ax_lat.bar(x + off, f_tx_a, bottom=f_c_a + f_ov_a, width=bw, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.4, label="Transfer: PeerSieve", zorder=3)

    for idx, (tb, tf) in enumerate(zip(b_tot, f_tot)):
        diff = 100.0 * (tf - tb) / max(tb, 1e-9)
        ax_lat.text(x[idx] - off, tb + 0.08, f"{tb:.2f}s", ha="center", va="bottom", fontsize=8.5, color=fs.INK)
        ax_lat.text(x[idx] + off + 0.02, tf + 0.08, f"{tf:.2f}s\n({diff:+.0f}%)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=fs.PALETTE["blue_main"])

    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels([lbl for _, lbl in atk_specs], fontsize=10.2)
    ax_lat.set_ylabel("Median Per-Peer Round Time (seconds)")
    ax_lat.set_title("(a) 4-Peer 1 Gb/s Ethernet Round Time", pad=10, fontweight="bold")
    ax_lat.set_xlim(-0.55, len(atk_specs) - 0.45)
    ax_lat.set_ylim(0, 5.25)
    ax_lat.legend(loc="upper center", ncol=2, fontsize=8.5, columnspacing=1.0, handletextpad=0.4)

    # Panel (b): 20-Peer 3-Seed Receive Traffic & Accuracy (TrustGraph-DFL FP32 vs PeerSieve)
    bw_vals, fw_vals, ba_vals, fa_vals = [], [], [], []
    for atk, _ in atk_specs:
        ms_b = rx_oct[(atk, "basic")]
        ms_f = rx_oct[(atk, "full")]
        bw_vals.append(float(np.mean([float(m["wire_mb_per_peer_round"]) for m in ms_b])))
        fw_vals.append(float(np.mean([float(m["wire_mb_per_peer_round"]) for m in ms_f])))
        ba_vals.append(float(np.mean([float(m["final_acc_pct"]) for m in ms_b])))
        fa_vals.append(float(np.mean([float(m["final_acc_pct"]) for m in ms_f])))

    ax_net.bar(x - off, bw_vals, width=bw, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.4, label="TrustGraph-DFL (FP32)", zorder=3)
    ax_net.bar(x + off, fw_vals, width=bw, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.4, label="PeerSieve", zorder=3)
    for idx, (wb, wf, ab, af) in enumerate(zip(bw_vals, fw_vals, ba_vals, fa_vals)):
        sav = 100.0 * (1.0 - wf / max(wb, 1e-9))
        ax_net.text(x[idx] - off, wb + 5.5, f"{ab:.1f}% acc", ha="center", va="bottom", fontsize=7.5, color=fs.INK)
        ax_net.text(x[idx] + off + 0.08, wf + 6.0, f"{af:.1f}% acc\n(-{sav:.0f}% BW)", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=fs.PALETTE["blue_main"])

    ax_net.set_xticks(x)
    ax_net.set_xticklabels([lbl for _, lbl in atk_specs], fontsize=10.2)
    ax_net.set_ylabel("Received Traffic / Peer / Round (MB)")
    ax_net.set_title("(b) 20-Peer Traffic & Accuracy (3 Seeds)", pad=10, fontweight="bold")
    ax_net.set_xlim(-0.55, len(atk_specs) - 0.45)
    ax_net.set_ylim(0, 385.0)
    ax_net.legend(loc="upper right", ncol=2, fontsize=8.6, columnspacing=1.0, handletextpad=0.4)

    top = fs.header(
        fig,
        "End-to-End Performance: TrustGraph-DFL (FP32) vs. PeerSieve",
        "4-peer V100 1 Gb/s Ethernet (panel a) and 20-peer 3-seed 50k CIFAR-10 A100 (panel b), receiver-anchored",
    )
    bot = fs.footnote(
        fig,
        "Panel (a): PeerSieve cuts V100 round time by 31-36% on five workloads (2.34-2.50 s, 83-89% GPU compute) and cuts 25-round wall time by 23.1% on label flip.",
        "Panel (b): Numbers above bars show 3-seed per-peer accuracy; PeerSieve preserves FP32 accuracy while cutting traffic by 86.1-91.0%.",
    )
    fig.subplots_adjust(left=0.055, right=0.988, top=top - 0.09, bottom=bot + 0.90 / 5.8, wspace=0.18)
    fs.save(fig, out_dir, "fig19-phase2-e2e-summary")


def plot_phase2_v100_e2e_bandwidth(
    ablation_v100_data: dict[str, object],
    out_dir: Path,
) -> None:
    """Plot single-panel 4-peer V100 1 Gb/s Ethernet received traffic across all six attacks (Figure 20).

    Args:
        ablation_v100_data: Parsed report/data/phase2_ablation_v100_2node.json dictionary.
        out_dir: Output directory where PNG and header-free PDF are written.
    """
    atk_specs = [
        ("none", "No\nAttack"),
        ("label_flip_all", "Label\nFlip"),
        ("model_poison", "Model\nPoison"),
        ("random_noise", "Random\nNoise"),
        ("sketch_spoof", "Sketch\nForgery"),
        ("alie", "ALIE"),
    ]
    rx_v100 = {
        (str(r["attack"]), str(r["arm"])): r["metrics"]
        for r in ablation_v100_data["runs"]
        if str(r["anchor"]) == "receiver"
    }

    fig, ax = plt.subplots(1, 1, figsize=(11.0, 5.4))
    fs.light_grid(ax, "y")

    x = np.arange(len(atk_specs), dtype=float)
    bw = 0.25
    off = 0.27

    fp32_vals = [float(rx_v100[(atk, "basic")]["wire_mb_per_peer_round"]) for atk, _ in atk_specs]
    scr_vals = [float(rx_v100[(atk, "sketch_quarantine")]["wire_mb_per_peer_round"]) for atk, _ in atk_specs]
    full_vals = [float(rx_v100[(atk, "full")]["wire_mb_per_peer_round"]) for atk, _ in atk_specs]

    ax.bar(x - off, fp32_vals, width=bw, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.4, label="TrustGraph-DFL (FP32)", zorder=3)
    ax.bar(x, scr_vals, width=bw, color=fs.PALETTE["teal"], edgecolor="black", linewidth=1.4, label="Screening + Quarantine (FP32)", zorder=3)
    ax.bar(x + off, full_vals, width=bw, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.4, label="PeerSieve (Full)", zorder=3)

    for xi, fb, sv, fv in zip(x, fp32_vals, scr_vals, full_vals):
        scr_sav = 100.0 * (1.0 - sv / max(fb, 1e-9))
        full_sav = 100.0 * (1.0 - fv / max(fb, 1e-9))
        ax.text(xi - off, fb + 2.4, f"{fb:.1f}", ha="center", va="bottom", fontsize=8.4, color=fs.INK)
        ax.text(xi, sv + 2.4, f"{sv:.1f}\n(-{scr_sav:.0f}%)", ha="center", va="bottom", fontsize=7.8, color=fs.PALETTE["teal"], fontweight="bold")
        ax.text(xi + off + 0.03, fv + 2.4, f"{fv:.1f} MB\n(-{full_sav:.1f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=fs.PALETTE["blue_main"])

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in atk_specs], fontsize=10.6)
    ax.set_ylabel("Received Traffic / Peer / Round (MB)")
    ax.set_title("4 Peers Across 2 V100 Nodes (Degree 3, Receiver-Anchored)", pad=10, fontweight="bold")
    ax.set_xlim(-0.55, len(atk_specs) - 0.42)
    ax.set_ylim(0, 178.0)
    ax.legend(loc="upper center", ncol=3, fontsize=9.4, columnspacing=1.2, handletextpad=0.5)

    top = fs.header(
        fig,
        "4-Peer 1 Gb/s Ethernet Received Traffic on Multi-Node V100",
        "2x Tesla V100-PCIE-16GB (ja3+ja4, 1 Gb/s Ethernet MTU 1500, ResNet-18, 25 rounds, seed 42)",
    )
    bot = fs.footnote(
        fig,
        "Screening removes 21-35% of attack FP32 traffic; adding 4-bit cuts total traffic by 85.9-90.9% (134.2 to 12.3-18.9 MB/r).",
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=top - 0.09, bottom=bot + 0.90 / 5.4)
    fs.save(fig, out_dir, "fig20-phase2-v100-bandwidth")


@app.command()
def plot_cli(
    data_phase1: Annotated[Path, typer.Option(help="Committed Phase 1 multi-node V100 Ethernet JSON dataset.")] = Path("report/data/phase1_v100_distributed_2node.json"),
    data_phase2: Annotated[Path, typer.Option(help="Committed Phase 2 multi-node V100 screening JSON dataset.")] = Path("report/data/phase2_v100_screening_2node.json"),
    data_octave: Annotated[Path, typer.Option(help="Committed Phase 2 20-peer 50k 3-seed octave screening JSON dataset.")] = Path("report/data/phase2_octave_50k_3seed.json"),
    data_quant: Annotated[Path, typer.Option(help="Committed Phase 2 multi-node V100 4-bit quantization JSON dataset.")] = Path("report/data/phase2_v100_quant_2node.json"),
    data_octave_quant: Annotated[Path, typer.Option(help="Committed Phase 2 20-peer 50k 3-seed octave 4-bit quantization JSON dataset.")] = Path("report/data/phase2_octave_quant_50k_3seed.json"),
    data_v2_v100: Annotated[Path, typer.Option(help="Committed PeerSieve v2 multi-node V100 Ethernet JSON dataset.")] = Path("report/data/phase2_v2_v100_2node.json"),
    data_octave_v2: Annotated[Path, typer.Option(help="Optional PeerSieve v2 20-peer 50k 3-seed octave JSON dataset (plotted when present).")] = Path("report/data/phase2_v2_octave_50k_3seed.json"),
    data_ablation_v100: Annotated[Path, typer.Option(help="Committed matched 2x2 V100 Ethernet ablation JSON dataset.")] = Path("report/data/phase2_ablation_v100_2node.json"),
    data_ablation_octave: Annotated[Path, typer.Option(help="Committed matched 2x2 20-peer 50k 3-seed ablation JSON dataset.")] = Path("report/data/phase2_ablation_octave_50k_3seed.json"),
    out_dir: Annotated[Path, typer.Option(help="Output directory for PNG and header-free PDF figures.")] = Path("report/figures"),
    log_level: Annotated[Literal["DEBUG", "INFO", "WARNING", "ERROR"], typer.Option(help="Minimum loguru log level.")] = "INFO",
) -> None:
    """Load committed V100 and octave datasets and generate Phase 2 screening, quantization, v2, and ablation figures."""
    configure_logging(level=log_level)
    p1_data = json.loads(data_phase1.read_text(encoding="utf-8"))
    p2_data = json.loads(data_phase2.read_text(encoding="utf-8"))
    octave_data = json.loads(data_octave.read_text(encoding="utf-8"))
    q_data = json.loads(data_quant.read_text(encoding="utf-8"))
    octave_quant_data = json.loads(data_octave_quant.read_text(encoding="utf-8"))

    fs.apply("compact")
    plot_phase2_wire_savings(p2_data, out_dir)
    plot_phase2_ethernet_speedup(p1_data, p2_data, out_dir)
    plot_phase2_octave_50k(octave_data, out_dir)
    plot_phase2_quant_wire_savings(p2_data, q_data, out_dir)
    plot_phase2_quant_ethernet_speedup(p1_data, p2_data, q_data, out_dir)
    plot_phase2_octave_quant_50k(octave_data, octave_quant_data, out_dir)
    plot_phase2_v2_protocol_diagram(out_dir)

    v2_data: dict[str, object] | None = None
    if data_v2_v100.exists():
        v2_data = json.loads(data_v2_v100.read_text(encoding="utf-8"))
        plot_phase2_v2_v100_accuracy_wire(p2_data, q_data, v2_data, out_dir)
        plot_phase2_v2_v100_adaptive_speedup(p2_data, q_data, v2_data, out_dir)
    else:
        logger.info("Skipping fig13-fig14: {} not found.", data_v2_v100)

    octave_v2_data: dict[str, object] | None = None
    if data_octave_v2.exists():
        octave_v2_data = json.loads(data_octave_v2.read_text(encoding="utf-8"))
        plot_phase2_v2_octave_50k(octave_data, octave_quant_data, octave_v2_data, out_dir)
    else:
        logger.info("Skipping fig15: {} not found.", data_octave_v2)

    ablation_octave_data: dict[str, object] | None = None
    if data_ablation_octave.exists():
        ablation_octave_data = json.loads(data_ablation_octave.read_text(encoding="utf-8"))
        plot_phase2_ablation_20peer_50k(ablation_octave_data, out_dir)
    else:
        logger.info("Skipping fig17: {} not found.", data_ablation_octave)

    ablation_v100_data: dict[str, object] | None = None
    if data_ablation_v100.exists():
        ablation_v100_data = json.loads(data_ablation_v100.read_text(encoding="utf-8"))
        plot_phase2_ablation_v100_ethernet(ablation_v100_data, out_dir, ablation_octave_data)
    else:
        logger.info("Skipping fig16: {} not found.", data_ablation_v100)

    if ablation_v100_data is not None:
        plot_phase2_v100_e2e_bandwidth(ablation_v100_data, out_dir)
    if ablation_v100_data is not None and ablation_octave_data is not None:
        plot_phase2_e2e_summary(ablation_v100_data, ablation_octave_data, out_dir)
    else:
        logger.info("Skipping fig19: ablation datasets not both present.")

    if v2_data is not None and octave_v2_data is not None:
        plot_phase2_baselines_and_controls(q_data, v2_data, octave_v2_data, out_dir)
    else:
        logger.info("Skipping fig18: v2 datasets not both present.")


def main() -> None:
    """Run the Typer CLI for Phase 2 figure generation.

    Returns:
        None.
    """
    app()


if __name__ == "__main__":
    main()
