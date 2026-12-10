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
    "plot_phase2_octave_quant_50k",
    "plot_phase2_quant_ethernet_speedup",
    "plot_phase2_quant_wire_savings",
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
    atk_sv4 = sv4[1:]
    atk_sv2 = sv2[1:]
    bot = fs.footnote(
        fig,
        (
            f"CountSketch screening + circuit-breaker quarantine cuts plotted 4p attack bandwidth by "
            f"{min(atk_sv4):.1f}-{max(atk_sv4):.1f}% and 2p bandwidth by {min(atk_sv2):.1f}-{max(atk_sv2):.1f}% "
            "(0.0% Byz accept on sketch_spoof)."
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
        ("p2:4p_sketch_spoof_rxdelta_unscreened", "4p_sketch_spoof_rxdelta_sketch", "Sketch Spoof\n(rxdelta)"),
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
        (None, "2p_sketch_spoof_rxdelta_sketch", "Sketch Spoof\n(rxdelta, scr.)"),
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
        ("4p_sketch_spoof_rxdelta_sketch", "4p_sketch_spoof_rxdelta_sketch_q4_ef", "Sketch Spoof\n(rxdelta)"),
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
    ax_4p.bar(x4 - off, u4, width=bw, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.5, label="Unscreened FP32", zorder=3)
    ax_4p.bar(x4, c1_4, width=bw, color=fs.PALETTE["blue_secondary"], edgecolor="black", linewidth=1.5, label="C1: CountSketch Screen", zorder=3)
    ax_4p.bar(x4 + off, c2_4, width=bw, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.5, label="C2: Sketch + 4-bit EF", zorder=3)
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
        (None, "2p_none_rxdelta_q4_ef", "No Attack\n(rxdelta, q4)"),
        ("2p_none_sender_sketch", "2p_none_sender_sketch_q4_ef", "No Attack\n(sender)"),
        ("2p_model_poison_rxdelta_sketch", "2p_model_poison_rxdelta_sketch_q4_ef", "Model Poison\n(rxdelta)"),
        ("2p_sketch_spoof_rxdelta_sketch", "2p_sketch_spoof_rxdelta_sketch_q4_ef", "Sketch Spoof\n(rxdelta)"),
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
        lbl_u = "Unscreened FP32" if idx == 1 else None
        lbl_c1 = "C1: CountSketch Screen" if idx == 1 else None
        lbl_c2 = "C2: 4-bit EF (+ Sketch)" if idx == 1 else None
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

    fig, (ax_4p, ax_2p) = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.6, 1.0]})
    fs.light_grid(ax_4p, "y")
    fs.light_grid(ax_2p, "y")

    specs_4p = [
        ("p1:4p_none_sender", "p2:4p_none_sender_sketch", "q:4p_none_sender_sketch_q4_ef", "No Attack\n(sender)"),
        ("p1:4p_label_flip_sender", "p2:4p_label_flip_sender_sketch", "q:4p_label_flip_sender_sketch_q4_ef", "Label Flip\n(sender)"),
        ("p1:4p_model_poison_sender", "p2:4p_model_poison_sender_sketch", "q:4p_model_poison_sender_sketch_q4_ef", "Model Poison\n(sender)"),
        ("p1:4p_random_noise_sender", "p2:4p_random_noise_sender_sketch", "q:4p_random_noise_sender_sketch_q4_ef", "Random Noise\n(sender)"),
        ("p1:4p_model_poison_rxdelta", "p2:4p_model_poison_rxdelta_sketch", "q:4p_model_poison_rxdelta_sketch_q4_ef", "Model Poison\n(rxdelta)"),
        ("p2:4p_sketch_spoof_rxdelta_unscreened", "p2:4p_sketch_spoof_rxdelta_sketch", "q:4p_sketch_spoof_rxdelta_sketch_q4_ef", "Sketch Spoof\n(rxdelta)"),
    ]
    specs_2p: list[tuple[str | None, str | None, str, str]] = [
        ("p1:2p_none_sender", "p2:2p_none_sender_sketch", "q:2p_none_sender_sketch_q4_ef", "No Attack\n(sender)"),
        ("p1:2p_model_poison_rxdelta", "p2:2p_model_poison_rxdelta_sketch", "q:2p_model_poison_rxdelta_sketch_q4_ef", "Model Poison\n(rxdelta)"),
        (None, "p2:2p_sketch_spoof_rxdelta_sketch", "q:2p_sketch_spoof_rxdelta_sketch_q4_ef", "Sketch Spoof\n(rxdelta)"),
        (None, None, "q:2p_none_rxdelta_q4_ef", "No Attack\n(rxdelta, q4)"),
    ]

    rows_4p: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], str]] = []
    ov_vals: list[float] = []
    tcp_4p_vals: list[float] = []
    tcp_4p_reds: list[float] = []
    for un_ref, c1_ref, c2_ref, _ in specs_4p:
        u_run = _resolve(un_ref)
        c2_run = _resolve(c2_ref)
        u_t = _extract_three_part_timing(u_run)
        c1_t = _extract_three_part_timing(_resolve(c1_ref))
        c2_t = _extract_three_part_timing(c2_run)
        rows_4p.append((u_t, c1_t, c2_t, c2_ref.split(":", 1)[1]))
        ov_vals.extend([c1_t[1], c2_t[1]])
        u_net = _median_val(u_run["system_metrics"]["measured_transport_sec"], "net_sec_per_peer")
        c2_net = _median_val(c2_run["system_metrics"]["measured_transport_sec"], "net_sec_per_peer")
        tcp_4p_vals.append(c2_net)
        tcp_4p_reds.append(100.0 * (u_net - c2_net) / max(u_net, 1e-9))

    rows_2p: list[tuple[tuple[float, float, float] | None, tuple[float, float, float] | None, tuple[float, float, float], str]] = []
    for un_ref, c1_ref, c2_ref, _ in specs_2p:
        u_t = _extract_three_part_timing(_resolve(un_ref)) if un_ref is not None else None
        c1_t = _extract_three_part_timing(_resolve(c1_ref)) if c1_ref is not None else None
        c2_t = _extract_three_part_timing(_resolve(c2_ref))
        rows_2p.append((u_t, c1_t, c2_t, c2_ref.split(":", 1)[1]))
        if c1_t is not None and c1_t[1] > 0.0:
            ov_vals.append(c1_t[1])
        if c2_t[1] > 0.0:
            ov_vals.append(c2_t[1])

    ov_min = min(ov_vals)
    ov_max = max(ov_vals)

    logger.info("Fig. 11(a) Real 4-Peer V100 Round Time: Unscreened vs. C1 Screening vs. C2 Sketch+4-bit EF (seconds)")
    u4_c, u4_tx = np.array([r[0][0] for r in rows_4p]), np.array([r[0][2] for r in rows_4p])
    c1_c, c1_ov, c1_pl = np.array([r[1][0] for r in rows_4p]), np.array([r[1][1] for r in rows_4p]), np.array([r[1][2] for r in rows_4p])
    c2_c, c2_ov, c2_pl = np.array([r[2][0] for r in rows_4p]), np.array([r[2][1] for r in rows_4p]), np.array([r[2][2] for r in rows_4p])
    x4 = np.arange(len(specs_4p), dtype=float)
    bw = 0.23
    off = 0.27

    ax_4p.bar(x4 - off, u4_c, width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, label="V100 Compute", zorder=3)
    ax_4p.bar(x4 - off, u4_tx, bottom=u4_c, width=bw, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.5, label="Unscreened TCP + PCIe", zorder=3)

    ax_4p.bar(x4, c1_c, width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
    ax_4p.bar(x4, c1_ov, bottom=c1_c, width=bw, color=fs.PALETTE["green_3"], edgecolor="black", linewidth=1.5, label=f"Screen + Quant Overhead ({ov_min:.3f}-{ov_max:.2f} s)", zorder=3)
    ax_4p.bar(x4, c1_pl, bottom=c1_c + c1_ov, width=bw, color=fs.PALETTE["blue_secondary"], edgecolor="black", linewidth=1.5, label="C1 Payload TCP + PCIe", zorder=3)

    ax_4p.bar(x4 + off, c2_c, width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
    ax_4p.bar(x4 + off, c2_ov, bottom=c2_c, width=bw, color=fs.PALETTE["green_3"], edgecolor="black", linewidth=1.5, zorder=3)
    ax_4p.bar(x4 + off, c2_pl, bottom=c2_c + c2_ov, width=bw, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.5, label="C2 Payload TCP + PCIe", zorder=3)

    u4_tot = u4_c + u4_tx
    c1_tot = c1_c + c1_ov + c1_pl
    c2_tot = c2_c + c2_ov + c2_pl
    for xi, ut, s1t, s2t, (_, _, c2_tuple, lbl) in zip(x4, u4_tot, c1_tot, c2_tot, rows_4p):
        diff = 100.0 * (s2t - ut) / max(ut, 1e-9)
        ax_4p.text(xi - off, ut + 0.08, f"{ut:.2f}s", ha="center", va="bottom", fontsize=8.5, color=fs.INK)
        ax_4p.text(xi + off + 0.07, s2t + 0.08, f"{s2t:.2f}s\n({diff:.1f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=fs.PALETTE["blue_main"])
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

    ax_4p.set_xticks(x4)
    ax_4p.set_xticklabels([lbl for _, _, _, lbl in specs_4p], fontsize=10.5)
    ax_4p.set_ylabel("Median Per-Peer Round Time (seconds)")
    ax_4p.set_title("(a) 4 Peers Across 2 V100 Nodes (Degree 3)", pad=10, fontweight="bold")
    ax_4p.set_xlim(-0.52, len(specs_4p) - 0.30)
    ax_4p.set_ylim(0, max(max(u4_tot), max(c1_tot), max(c2_tot)) * 1.40)
    ax_4p.legend(loc="upper right", ncol=2, fontsize=9.2, columnspacing=1.0, handletextpad=0.5)

    logger.info("Fig. 11(b) Real 2-Peer V100 Round Time: Unscreened vs. C1 Screening vs. C2 4-bit EF (seconds)")
    x2 = np.arange(len(specs_2p), dtype=float)
    ymax2 = 0.0
    for idx, (u_t, c1_t, c2_t, lbl) in enumerate(rows_2p):
        s2t = sum(c2_t)
        ymax2 = max(ymax2, s2t)
        c2_txt_x_off = 0.0
        if u_t is not None and c1_t is not None:
            ut = sum(u_t)
            s1t = sum(c1_t)
            ymax2 = max(ymax2, ut, s1t)
            ux, c1x, c2x = idx - off, float(idx), idx + off
            c2_txt_x_off = 0.06
            ax_2p.bar(ux, u_t[0], width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
            ax_2p.bar(ux, u_t[2], bottom=u_t[0], width=bw, color=fs.PALETTE["red_2"], edgecolor="black", linewidth=1.5, zorder=3)
            ax_2p.text(ux, ut + 0.04, f"{ut:.2f}s", ha="center", va="bottom", fontsize=8.5, color=fs.INK)

            ax_2p.bar(c1x, c1_t[0], width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
            ax_2p.bar(c1x, c1_t[1], bottom=c1_t[0], width=bw, color=fs.PALETTE["green_3"], edgecolor="black", linewidth=1.5, zorder=3)
            if c1_t[2] > 1e-9:
                ax_2p.bar(c1x, c1_t[2], bottom=c1_t[0] + c1_t[1], width=bw, color=fs.PALETTE["blue_secondary"], edgecolor="black", linewidth=1.5, zorder=3)
            diff2 = 100.0 * (s2t - ut) / max(ut, 1e-9)
            logger.info(
                "  {:38s}: unscr={:.3f}s | C1={:.3f}s | C2={:.3f}s (comp={:.3f}, ov={:.3f}, pl_tx={:.3f}, delta={:+.1f}%)",
                lbl,
                ut,
                s1t,
                s2t,
                c2_t[0],
                c2_t[1],
                c2_t[2],
                diff2,
            )
            c2_lbl_txt = f"{s2t:.2f}s\n({diff2:.1f}%)"
            c2_col = fs.PALETTE["blue_main"]
        elif c1_t is not None:
            s1t = sum(c1_t)
            ymax2 = max(ymax2, s1t)
            c1x, c2x = idx - 0.14, idx + 0.14
            ax_2p.bar(c1x, c1_t[0], width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
            ax_2p.bar(c1x, c1_t[1], bottom=c1_t[0], width=bw, color=fs.PALETTE["green_3"], edgecolor="black", linewidth=1.5, zorder=3)
            if c1_t[2] > 1e-9:
                ax_2p.bar(c1x, c1_t[2], bottom=c1_t[0] + c1_t[1], width=bw, color=fs.PALETTE["blue_secondary"], edgecolor="black", linewidth=1.5, zorder=3)
            ax_2p.text(c1x, s1t + 0.04, f"{s1t:.2f}s", ha="center", va="bottom", fontsize=8.2, color=fs.INK)
            logger.info(
                "  {:38s}: C1={:.3f}s | C2={:.3f}s (comp={:.3f}, ov={:.3f}, pl_tx={:.3f})",
                lbl,
                s1t,
                s2t,
                c2_t[0],
                c2_t[1],
                c2_t[2],
            )
            c2_lbl_txt = f"{s2t:.2f}s"
            c2_col = fs.INK
        else:
            c2x = float(idx)
            logger.info(
                "  {:38s}: C2={:.3f}s (comp={:.3f}, ov={:.3f}, pl_tx={:.3f})",
                lbl,
                s2t,
                c2_t[0],
                c2_t[1],
                c2_t[2],
            )
            c2_lbl_txt = f"{s2t:.2f}s"
            c2_col = fs.PALETTE["blue_main"]

        ax_2p.bar(c2x, c2_t[0], width=bw, color=fs.PALETTE["gray"], edgecolor="black", linewidth=1.5, zorder=3)
        ax_2p.bar(c2x, c2_t[1], bottom=c2_t[0], width=bw, color=fs.PALETTE["green_3"], edgecolor="black", linewidth=1.5, zorder=3)
        if c2_t[2] > 1e-9:
            ax_2p.bar(c2x, c2_t[2], bottom=c2_t[0] + c2_t[1], width=bw, color=fs.PALETTE["blue_main"], edgecolor="black", linewidth=1.5, zorder=3)
        ax_2p.text(c2x + c2_txt_x_off, s2t + 0.04, c2_lbl_txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=c2_col)

    ax_2p.set_xticks(x2)
    ax_2p.set_xticklabels([lbl for _, _, _, lbl in specs_2p], fontsize=10.5)
    ax_2p.set_ylabel("Median Per-Peer Round Time (seconds)")
    ax_2p.set_title("(b) Dedicated 1 Peer / V100 (Degree 1)", pad=10, fontweight="bold")
    ax_2p.set_xlim(-0.52, len(specs_2p) - 0.30)
    ax_2p.set_ylim(0, ymax2 * 1.32)

    tot_4p_reds = 100.0 * (u4_tot - c2_tot) / np.maximum(u4_tot, 1e-9)
    top = fs.header(
        fig,
        "Per-Peer Round Time Breakdown Over 1 Gb/s Ethernet (FP32 vs. C1 vs. C2 4-Bit EF)",
        f"2x {gpu_name} ({nodes}, {iface} {speed} Mb/s MTU {mtu}, ResNet-18, block_size=64, 25 rounds, seed 42)",
    )
    bot = fs.footnote(
        fig,
        (
            f"4-bit block EF + CountSketch cuts 4p Ethernet TCP time by {min(tcp_4p_reds):.1f}-{max(tcp_4p_reds):.1f}% "
            f"({min(tcp_4p_vals):.2f}-{max(tcp_4p_vals):.2f} s) and reduces total 4p round time by "
            f"{float(np.min(tot_4p_reds)):.1f}-{float(np.max(tot_4p_reds)):.1f}% "
            f"({float(np.min(c2_tot)):.2f}-{float(np.max(c2_tot)):.2f} s)."
        ),
    )
    fig.subplots_adjust(left=0.060, right=0.985, top=top - 0.08, bottom=bot + 0.90 / 6.8, wspace=0.20)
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
        ("sketch_spoof", "Sketch Spoof"),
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
        (-0.30, np.array(w_u), fs.PALETTE["red_2"], "FP32 Unscreened"),
        (-0.10, np.array(w_c1), fs.PALETTE["blue_secondary"], "C1: CountSketch Screen"),
        (+0.10, np.array(w_c2o), fs.PALETTE["green_3"], "C2: 4-bit EF Only"),
        (+0.30, np.array(w_c2s), fs.PALETTE["blue_main"], "C2: Sketch + 4-bit EF"),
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
    ax_wire.set_title("(a) 20-Peer Wire Traffic (rxdelta, 5 Attacks)", pad=10, fontweight="bold")
    ax_wire.set_xlim(-0.50, len(specs) - 0.34)
    ax_wire.set_ylim(0, max(w_u) * 1.28)
    ax_wire.legend(loc="upper right", ncol=2, fontsize=9.4, columnspacing=1.0, handletextpad=0.5)

    y_bot = 85.0
    acc_series = [
        (-0.30, np.array(acc_u), np.array(std_u), fs.PALETTE["red_2"], "FP32 Unscreened"),
        (-0.10, np.array(acc_c1), np.array(std_c1), fs.PALETTE["blue_secondary"], "C1: CountSketch Screen"),
        (+0.10, np.array(acc_c2o), np.array(std_c2o), fs.PALETTE["green_3"], "C2: 4-bit EF Only"),
        (+0.30, np.array(acc_c2s), np.array(std_c2s), fs.PALETTE["blue_main"], "C2: Sketch + 4-bit EF"),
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
            f"({min(w_c2s):.1f}-{max(w_c2s):.1f} vs. {min(w_u):.1f}-{max(w_u):.1f} MB/r), holding 0.0% Byz accept on random_noise and sketch_spoof."
        ),
        (
            f"Panel (b): Final Acc reaches {min(acc_c2s):.2f}-{max(acc_c2s):.2f}% across all 5 attacks "
            f"(no attack: {acc_c2s[0]:.2f}% vs. {acc_c1[0]:.2f}% C1 FP32 at {w_c1[0] / w_c2s[0]:.1f}x smaller wire traffic)."
        ),
    )
    fig.subplots_adjust(left=0.060, right=0.985, top=top - 0.08, bottom=bot + 0.90 / 6.8, wspace=0.18)
    fs.save(fig, out_dir, "fig12-phase2-octave-50k-quant")


@app.command()
def plot_cli(
    data_phase1: Annotated[Path, typer.Option(help="Committed Phase 1 multi-node V100 Ethernet JSON dataset.")] = Path("report/data/phase1_v100_distributed_2node.json"),
    data_phase2: Annotated[Path, typer.Option(help="Committed Phase 2 multi-node V100 screening JSON dataset.")] = Path("report/data/phase2_v100_screening_2node.json"),
    data_octave: Annotated[Path, typer.Option(help="Committed Phase 2 20-peer 50k 3-seed octave screening JSON dataset.")] = Path("report/data/phase2_octave_50k_3seed.json"),
    data_quant: Annotated[Path, typer.Option(help="Committed Phase 2 multi-node V100 4-bit quantization JSON dataset.")] = Path("report/data/phase2_v100_quant_2node.json"),
    data_octave_quant: Annotated[Path, typer.Option(help="Committed Phase 2 20-peer 50k 3-seed octave 4-bit quantization JSON dataset.")] = Path("report/data/phase2_octave_quant_50k_3seed.json"),
    out_dir: Annotated[Path, typer.Option(help="Output directory for PNG and header-free PDF figures.")] = Path("report/figures"),
    log_level: Annotated[Literal["DEBUG", "INFO", "WARNING", "ERROR"], typer.Option(help="Minimum loguru log level.")] = "INFO",
) -> None:
    """Load committed V100 and octave datasets and generate Phase 2 screening and quantization figures."""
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


def main() -> None:
    """Run the Typer CLI for Phase 2 figure generation.

    Returns:
        None.
    """
    app()


if __name__ == "__main__":
    main()
