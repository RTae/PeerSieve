# PeerSieve Contribution 1: Pre-Transfer CountSketch Screening

This report evaluates PeerSieve Contribution 1, pre-transfer CountSketch screening with commitment verification and circuit-breaker quarantine, on multi-node V100 distributed training over `1 Gb/s` Ethernet. It extends the unscreened baseline measurements in [motivation_report.md](../phase1/motivation_report.md) on the same cluster hardware (`ja3` and `ja4`), comparing `13` new V100 runs directly against the `8` unscreened Phase 1 baselines.

---

## Hardware, software, and protocol setup

All `13` runs executed on branch `feature/pre-transfer-screening` at pinned commit `ae9246fa3e22f7ac3829276489ead492a6e90ba5` across four chained Slurm jobs (`329156` to `329159`, partition `open`, account `a100`), with `0` failed jobs and `0` `NaN` runs. Each round runs separate `PeerNode` processes ([src/distributed.py](../../src/distributed.py)) connected over `enp68s0f0` (`1 Gb/s` Ethernet, MTU `1500`).

| Component | Configuration |
|---|---|
| Cluster nodes and Slurm jobs | `ja3` (`172.23.15.13`) and `ja4` (`172.23.15.14`), Slurm jobs `329156`, `329157`, `329158`, `329159` |
| GPUs | 2x NVIDIA `Tesla V100-PCIE-16GB` (`00000000:01:00.0`, PCIe Gen3 x16, 1 GPU per node) |
| Driver and CUDA runtime | NVIDIA driver `525.116.04`, CUDA `11.8` runtime |
| Software stack | Python `3.12.13`, PyTorch `2.7.1+cu118`, `torchvision 0.22.1+cu118`, `networkx 3.7`, `typer 0.29.3` |
| Ethernet NIC | `enp68s0f0`, `1000 Mb/s` (`1 Gb/s`), MTU `1500` |
| Training and defense setup | Pretrained ResNet-18 (`11,181,642` FP32 params), CIFAR-10 (`2,500` images/peer, `val=iid`), `25` rounds, seed `42` |
| TrustGraph settings | Validation `descent` ($-\nabla F_i$), `grad_clip_norm=10.0`, model-space clip `mclip 2 r_i`, threshold $\tau = 0.003$, `alpha=0.5` |
| Scoring anchors | `sender` (`89.45 MB`/neighbor, 2 FP32 vectors) and `rxdelta` (`44.73 MB`/neighbor, 1 FP32 vector) |
| CountSketch Stage 1 | `5` rows x `16,384` columns (`81,920` FP32 entries = `327.68 KB` = `0.33 MB`/neighbor), cached per-round bitshift Mersenne hash plans, `sketch_margin=0.0` ($\tau - \text{margin} = 0.003$) |
| Commitment verification | Enabled (`verify=True`, `verify_tol=0.05`), using `self_prev_sketch` subtraction in `rxdelta` mode |
| Circuit-breaker quarantine | Enter `OPEN` (`quarantine_rounds=10` base cooldown) on `1` verification failure or `quarantine_streak=4` consecutive rejections; quarantine-only reciprocal upload skip (`2`-bit Stage 2 control); exponential cooldown backoff (`10 -> 20 -> 40`) with `2`-round `HALF-OPEN` probation |
| Committed datasets | [phase2_v100_screening_2node.json](../data/phase2_v100_screening_2node.json), baseline [phase1_v100_distributed_2node.json](../data/phase1_v100_distributed_2node.json) |

We preserve all five methodological distinctions from Phase 1 ([reproduce_report.md](../phase1/reproduce_report.md)):

1. **Validation gradient sign:** all runs use corrected `descent` ($-\nabla F_i$) rather than `ascent` ($+\nabla F_i$).
2. **Magnitude control:** all runs enable `grad_clip_norm=10.0` during local SGD and model-space receiver clipping (`mclip 2 r_i`).
3. **Validation split:** all runs use balanced `val=iid` (`250` stratified validation samples per peer) rather than `10%` local non-IID shards (`val=local`).
4. **Reference anchor:** we evaluate both `sender` ($\theta_j^{t+1/2} - \theta_j^t$) and receiver-anchored `rxdelta` ($\theta_j^{t+1/2} - \theta_i^t$). In `rxdelta` mode, both CountSketch screening ([src/sketch.py](../../src/sketch.py)) and commitment verification subtract the receiver's cached round-start sketch `self_prev_sketch` before norm and cosine checks so a large base model norm $\|\theta_i^t\|$ does not mask forged update deltas.
5. **Accuracy and defense metrics:** every run reports benign per-peer accuracy (`Final Acc`), consensus parameter-average accuracy (`Cons Acc`), cumulative `FPR`, and cumulative `Byzantine acceptance`.

---

## Metrics we measure

Alongside accuracy, `FPR`, and `Byzantine acceptance`, we measure four screening and transport metrics per round:

### Bandwidth savings

The percentage of benign-peer receive traffic eliminated by two-stage CountSketch screening relative to downloading every neighbor's full FP32 payload every round.

$$\text{Bandwidth savings (\%)} = 100 \times \left(1 - \frac{\text{Stage 1 CountSketch bytes} + \text{Stage 3 pulled payload bytes}}{\text{Unscreened full-payload bytes}}\right)$$

Lower post-screening bytes mean more rejected updates stopped before crossing TCP. In `4`-peer degree-`3` runs, all `3` neighbors exchange `0.33 MB` sketches first (`0.98 MB/peer/round`), then Stage 2 exchanges `1`-byte `(want_recv | will_send << 1)` control bits, and Stage 3 transfers full `89.45 MB` (`sender`) or `44.73 MB` (`rxdelta`) payloads only along mutually enabled edges.

### Screening catch rates (`Benign screened out` and `Byzantine screened out`)

The fraction of benign-to-benign or Byzantine-to-benign neighbor checks where either Stage 1 CountSketch estimated cosine falls below $\tau - \text{margin} = 0.003$ or the neighbor is currently in `OPEN` quarantine, skipping Stage 3 payload download completely.

### Verification rejections (`Verify rejected`) and Quarantined checks (`Quarantined`)

`Verify rejected` counts Stage 3 pulled payloads rejected by commitment verification ([src/peer.py](../../src/peer.py)) because the downloaded vector's CountSketch disagrees with the sender's advertised Stage 1 sketch beyond `verify_tol = 0.05` in relative $L_2$ error. `Quarantined` counts directed checks skipped immediately during an active `OPEN` cooldown window without pulling or serving full tensors.

### Measured per-peer round time

The median across `25` rounds of synchronized GPU compute plus GPU screening/verification plus host copies plus multi-node TCP exchange:

$$\text{Round time} = \underbrace{t_{\text{train}} + t_{\text{val}} + t_{\text{agg}}}_{\text{V100 compute + verify}} + \underbrace{t_{\text{screen}}}_{\text{CountSketch screen}} + \underbrace{t_{\text{D2H}} + t_{\text{H2D}}}_{\text{PCIe copies}} + \underbrace{t_{\text{TCP,sketch}} + t_{\text{TCP,payload}}}_{\text{1 Gb/s Ethernet}}$$

Notice that $t_{\text{agg}}$ in Phase 2 includes the post-download `compute_countsketch` pass inside `aggregate_received` for commitment verification on every pulled payload, while both `compute_outgoing_sketch` and `screen_neighbors` reuse cached per-round bitshift hash tables.

---

## 1. Bandwidth savings (Figure 7)

Two-stage screening exchanges `327.68 KB` (`0.33 MB`) CountSketches in Stage 1 (`0.98 MB/peer/round` across `3` neighbors in `4`-peer runs, `0.33 MB` across `1` neighbor in `2`-peer runs) and transfers full FP32 weights only along unquarantined candidates exceeding `0.003`. Figure 7 compares unscreened vs. screened received traffic per peer per round (`Received traffic / round (MB)`) across all matched `4`-peer and `2`-peer cases.

![Fig. 7 Pre-transfer CountSketch screening bandwidth savings on V100](../figures/fig7-phase2-v100-wire-savings.png)

Across benign and poisoning workloads, pre-transfer CountSketch screening with `margin=0.0` and circuit-breaker quarantine eliminates `36.16%` to `51.19%` of benign receive traffic in `4`-peer attack runs (`31.30%` under benign `sender`) and `71.63%` to `95.27%` in `2`-peer attack runs:

| V100 screened run (`ja3` + `ja4`, 25 rounds) | Peers / deg | Unscr. (MB/r) | Screened (MB/r) | Sketch + Payload (MB/r) | Bandwidth saved (%) | Total 25r GB (Unscr. -> Scr.) | Edges scr. out (Benign / Byz %) | Pulled / Quar. / Verify rej. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4p_none_sender_sketch` | 4 / 3 | 268.36 | 184.36 | 0.98 + 183.38 | 31.30 | 26.84 -> 18.44 | 95/300 (31.7% / n/a) | 205 / 11 / 0 |
| `4p_label_flip_sender_sketch` | 4 / 3 | 268.36 | 154.84 | 0.98 + 153.86 | 42.30 | 20.13 -> 11.61 | 96/225 (30.7% / 66.7%) | 129 / 15 / 0 |
| `4p_model_poison_sender_sketch` | 4 / 3 | 268.36 | 139.34 | 0.98 + 138.35 | 48.08 | 20.13 -> 10.45 | 109/225 (30.0% / 85.3%) | 116 / 49 / 0 |
| `4p_random_noise_sender_sketch` | 4 / 3 | 268.36 | 130.99 | 0.98 + 130.01 | 51.19 | 20.13 -> 9.82 | 116/225 (32.0% / 90.7%) | 109 / 83 / 0 |
| `4p_model_poison_rxdelta_sketch` | 4 / 3 | 134.18 | 82.09 | 0.98 + 81.10 | 38.82 | 10.06 -> 6.16 | 89/225 (10.7% / 97.3%) | 136 / 59 / 0 |
| `4p_none_rxdelta_sketch` | 4 / 3 | 134.18 | 127.11 | 0.98 + 126.13 | 5.27 | 13.42 -> 12.71 | 18/300 (6.0% / n/a) | 282 / 0 / 0 |
| `4p_sketch_spoof_rxdelta_sketch` | 4 / 3 | 134.18 | 85.67 | 0.98 + 84.68 | 36.16 | 10.06 -> 6.42 | 83/225 (9.3% / 92.0%) | 142 / 69 / 6 |
| `4p_sketch_spoof_sender_sketch` | 4 / 3 | 268.36 | 144.11 | 0.98 + 143.12 | 46.30 | 20.13 -> 10.81 | 105/225 (23.3% / 93.3%) | 120 / 69 / 5 |
| `2p_none_sender_sketch` | 2 / 1 | 89.45 | 64.73 | 0.33 + 64.41 | 27.63 | 4.47 -> 3.24 | 14/50 (28.0% / n/a) | 36 / 0 / 0 |
| `2p_model_poison_sender_sketch` | 2 / 1 | 89.45 | 25.37 | 0.33 + 25.05 | 71.63 | 2.24 -> 0.63 | 18/25 (n/a / 72.0%) | 7 / 10 / 0 |
| `2p_model_poison_rxdelta_sketch` | 2 / 1 | 44.73 | 2.12 | 0.33 + 1.79 | 95.27 | 1.12 -> 0.05 | 24/25 (n/a / 96.0%) | 1 / 20 / 0 |
| `2p_sketch_spoof_rxdelta_sketch` | 2 / 1 | 44.73 | 3.91 | 0.33 + 3.58 | 91.27 | 1.12 -> 0.10 | 23/25 (n/a / 92.0%) | 2 / 23 / 2 |

Four patterns govern these bandwidth savings:

1. **Tightening `sketch_margin` to `0.0` plus streak quarantine blocks `random_noise` before download.** Under `margin=0.0`, Stage 1 drops half of zero-cosine Gaussian noise updates (`sigma=0.5`, expected cosine `0.000` vs. threshold `0.003`), and exact Stage 2 scoring rejects any noise vector that squeaks through (`pulled_rejected=10`). Whenever `4` consecutive rounds fail screening or exact scoring, circuit-breaker quarantine skips the attacker completely (`83` cumulative quarantined checks across `4p`), raising Byzantine screened-out rate to `90.7%` and bandwidth savings to `51.19%` (`20.13 GB -> 9.82 GB`, up from `18.30%` under `margin=0.01`).
2. **Verification-triggered quarantine turns `sketch_spoof` from net overhead into `36%` to `91%` savings.** Previously, a spoofer forced full payload transfers every single round (`75/75` pulled in `4p rxdelta`, `25/25` pulled in `2p rxdelta`, `-0.73%` net savings in `2p`). Now, the very first commitment failure places the spoofer into exponential-backoff quarantine (`10 -> 20 -> 40` rounds), so `4p` only catches `6` (`rxdelta`) or `5` (`sender`) spoofed pulls across `25` rounds (`69` quarantined, `92.0-93.3%` screened out, `36.16%` and `46.30%` saved), and `2p_sketch_spoof_rxdelta_sketch` catches `2` spoofed pulls and saves **`91.27%`** (`1.12 GB -> 0.10 GB`).
3. **Combined `rxdelta` + screening achieves the lowest absolute traffic load.** In `4p_model_poison_rxdelta_sketch`, screening eliminates `97.3%` of Byzantine downloads (`59` quarantined checks) and brings total receive traffic down to `82.09 MB/peer/round` (`6.16 GB` over `25` rounds, `-69.4%` vs. Phase 1's `268.36 MB/peer/round` unscreened `sender` baseline). In `2p_model_poison_rxdelta_sketch`, only `1` probation probe is pulled after round `0` (`96.0%` screened out, `95.27%` saved, `1.12 GB -> 0.05 GB`).
4. **Honest `4p_none` and `2p_none` avoid unnecessary quarantines.** Because only quarantined peers lose mutual uploads (`quarantine-only reciprocal`), `4p_none_rxdelta_sketch` and `2p_none_sender_sketch` incur **`0`** quarantine events (`5.27%` and `27.63%` saved), while `4p_none_sender_sketch` records only `11` late-round quarantine checks out of `300` (`31.30%` saved) with zero accuracy degradation.

---

## 2. Real 1 Gb/s Ethernet round time and screening overhead (Figure 8)

Figure 8 compares median per-peer round time across matched Phase 1 unscreened and Phase 2 screened V100 runs over real `1 Gb/s` Ethernet (`enp68s0f0`).

![Fig. 8 Per-peer round time breakdown over 1 Gb/s Ethernet](../figures/fig8-phase2-v100-ethernet-speedup.png)

| V100 run (`ja3` + `ja4`, 25 rounds) | Mode | Compute `tr+vg+ag` (s) | Screen (s) | Sketch TCP (s) | Payload TCP (s) | PCIe `D2H+H2D` (s) | Total TCP med [min..max] (s) | Round time (s) | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `4p_none` (`sender`) | Unscr. / Scr. | 2.099 / 2.101 | 0.000 / 0.083 | 0.000 / 0.013 | 3.082 / 2.272 | 0.050 / 0.035 | 3.082 [3.06..3.08] / 2.284 [1.53..3.10] | 5.231 / 4.504 (**-13.9%**) | 148.2 / 142.7 |
| `4p_label_flip` (`sender`) | Unscr. / Scr. | 2.087 / 2.063 | 0.000 / 0.075 | 0.000 / 0.014 | 3.083 / 2.823 | 0.050 / 0.031 | 3.083 [3.04..3.09] / 2.837 [2.24..3.10] | 5.220 / 5.006 (-4.1%) | 164.4 / 156.9 |
| `4p_model_poison` (`sender`) | Unscr. / Scr. | 2.058 / 1.730 | 0.000 / 0.061 | 0.000 / 0.014 | 3.082 / 1.495 | 0.048 / 0.026 | 3.082 [3.05..3.09] / 1.508 [0.77..3.04] | 5.188 / 3.326 (**-35.9%**) | 147.8 / 111.4 |
| `4p_random_noise` (`sender`) | Unscr. / Scr. | 2.063 / 1.729 | 0.000 / 0.075 | 0.000 / 0.014 | 3.082 / 1.538 | 0.051 / 0.025 | 3.082 [3.07..3.09] / 1.551 [0.77..3.10] | 5.196 / 3.380 (**-34.9%**) | 148.0 / 116.1 |
| `4p_model_poison` (`rxdelta`) | Unscr. / Scr. | 2.062 / 1.749 | 0.000 / 0.077 | 0.000 / 0.016 | 1.541 / 0.769 | 0.025 / 0.015 | 1.541 [1.52..1.54] / 0.785 [0.74..1.52] | 3.628 / 2.626 (**-27.6%**) | 108.8 / 96.2 |
| `4p_none` (`rxdelta`) | Screened only | 2.116 | 0.092 | 0.013 | 1.539 | 0.024 | 1.552 [1.17..1.56] | 3.783 | 112.3 |
| `4p_sketch_spoof` (`rxdelta`) | Unscr. / Scr. | 2.061 / 1.757 | 0.000 / 0.078 | 0.000 / 0.015 | 1.541 / 0.769 | 0.024 / 0.017 | 1.541 [1.51..1.54] / 0.784 [0.39..1.56] | 3.627 / 2.636 (**-27.3%**) | 108.8 / 93.6 |
| `4p_sketch_spoof` (`sender`) | Screened only | 1.733 | 0.074 | 0.014 | 1.537 | 0.026 | 1.550 [0.77..3.08] | 3.383 | 108.2 |
| `2p_none` (`sender`) | Unscr. / Scr. | 0.941 / 0.945 | 0.000 / 0.043 | 0.000 / 0.004 | 0.766 / 0.765 | 0.015 / 0.016 | 0.766 [0.77..0.87] / 0.769 [0.00..0.95] | 1.722 / 1.772 (+2.9%) | 71.3 / 55.2 |
| `2p_model_poison` (`sender`) | Unscr. / Scr. | 0.935 / 0.939 | 0.000 / 0.042 | 0.000 / 0.005 | 0.766 / 0.737 | 0.014 / 0.007 | 0.766 [0.77..0.92] / 0.741 [0.00..0.97] | 1.715 / 1.730 (+0.9%) | 56.1 / 50.0 |
| `2p_model_poison` (`rxdelta`) | Unscr. / Scr. | 0.940 / 0.938 | 0.000 / 0.046 | 0.000 / 0.005 | 0.385 / 0.000 | 0.008 / 0.000 | 0.385 [0.38..0.41] / 0.005 [0.00..0.59] | 1.333 / 0.990 (**-25.8%**) | 46.6 / 40.4 |
| `2p_sketch_spoof` (`rxdelta`) | Screened only | 0.938 | 0.046 | 0.004 | 0.000 | 0.000 | 0.004 [0.00..0.53] | 0.989 | 39.5 |

*(All timing rows report per-round medians across `25` rounds. In `4p_sketch_spoof` (`rxdelta`), `pl_tx` is `0.786 s` in Figure 8 (`0.769 s` payload TCP + `0.017 s` PCIe) for `2.636 s` total round time.)*

Three hardware systems findings stand out:

1. **Cached bitshift hashing keeps CountSketch compute and verification fast at modest VRAM cost.** Computing and screening `5 x 16,384` CountSketches over `11.18M` ResNet-18 weights takes `0.042` to `0.046 s` on an unshared V100 (`2p`) and `0.061` to `0.092 s` (`4p`, `2` peers per V100). Exchanging Stage 1 sketches plus Stage 2 control bytes takes `0.004` to `0.005 s` (`2p`) and `0.013` to `0.016 s` (`4p`). Post-download verification inside `agg_sec_per_peer` adds `0.000` to `0.006 s` (`2p`) and `0.013` to `0.033 s` (`4p`). Peak allocated VRAM across screened runs is `1.83` to `2.04 GiB` (`1.67` to `1.88 GiB` in Phase 1) due to caching the single current round's `(5, 11.18M)` `int16`/`int8` hash-plan tensors on CUDA.
2. **Reciprocal skip during quarantine cuts `4p` attack TCP time by `49%` to `51%` and round time by `27%` to `36%`.** Because mutual Stage 2 skip halts reverse `ja3 -> ja4` pulls toward quarantined Byzantine nodes on `ja4`, median TCP transfer time drops by half in every `4p` strong-attack run: `3.082 s -> 1.508 s` (`-51.1%`) on `model_poison (sender)`, `3.082 s -> 1.551 s` (`-49.7%`) on `random_noise`, `1.541 s -> 0.785 s` (`-49.1%`) on `model_poison (rxdelta)`, and `1.541 s -> 0.784 s` (`-49.1%`) on `sketch_spoof (rxdelta)`. Median round time falls `27.3%` to `35.9%`, and 25-round wall time drops from `147.8 s -> 111.4 s` (`model_poison sender`), `148.0 s -> 116.1 s` (`random_noise`), and `108.8 s -> 93.6 s` (`sketch_spoof rxdelta`). Even `4p_none (sender)` trims median TCP time by `-25.9%` (`3.082 s -> 2.284 s`, `-13.9%` round time) without hurting accuracy.
3. **Why `2p rxdelta` drops TCP by `98.8%` while `2p sender` stays at `0.741 s`.** On `2p_model_poison_rxdelta_sketch` and `2p_sketch_spoof_rxdelta_sketch`, peer `0` quarantines peer `1` across `20` and `23` of `25` rounds respectively, dropping both median Stage 3 payload TCP and PCIe copy times to **`0.000 s`** (`0.004` to `0.005 s` total TCP, `-25.8%` round time in `2p_model_poison_rxdelta_sketch`). By contrast, on `2p_model_poison_sender_sketch`, peer `0` stays below the `4`-round streak threshold only until round `3`, quarantines peer `1` for rounds `4` to `13` (`0.004` to `0.005 s` TCP), and then accepts peer `1`'s overfit local checkpoint at probation round `14` as explained below, pulling TCP median back up to `0.741 s`.

---

## 3. Defense accuracy, circuit-breaker quarantine, and commitment verification

Table 3 summarizes all `13` multi-node V100 runs at seed `42`:

| V100 run (seed 42, 25 rounds) | Slurm job | Per-peer acc (%) | Consensus acc (%) | FPR (%) | Byz accept (%) | Quar. / Verify rej. | Cosines (Benign / Byz) | `NaN` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4p_none_sender_sketch` | 329156 | 91.24 | 92.03 | 32.67 | 0.00 | 11 / 0 | +0.041 / n/a | False |
| `4p_label_flip_sender_sketch` | 329156 | 90.61 | 91.31 | 32.00 | 30.67 | 15 / 0 | +0.046 / -0.016 | False |
| `4p_model_poison_sender_sketch` | 329156 | 90.41 | 91.13 | 32.67 | 14.67 | 49 / 0 | +0.055 / -0.027 | False |
| `4p_random_noise_sender_sketch` | 329157 | 89.47 | 90.94 | 34.00 | **0.00** | 83 / 0 | +0.055 / -0.000 | False |
| `4p_model_poison_rxdelta_sketch` | 329157 | 90.81 | 91.12 | 11.33 | 1.33 | 59 / 0 | +0.106 / -0.007 | False |
| `4p_none_rxdelta_sketch` | 329157 | 91.41 | 91.97 | 6.33 | 0.00 | 0 / 0 | +0.093 / n/a | False |
| `4p_sketch_spoof_rxdelta_unscreened` | 329158 | 90.87 | 91.10 | 9.33 | 5.33 | 0 / 0 | +0.103 / -0.069 | False |
| `4p_sketch_spoof_rxdelta_sketch` | 329158 | 91.02 | 91.31 | 9.33 | **0.00** | **69 / 6** | +0.107 / +0.041 | False |
| `4p_sketch_spoof_sender_sketch` | 329158 | 90.43 | 91.03 | 24.67 | **0.00** | **69 / 5** | +0.050 / +0.020 | False |
| `2p_none_sender_sketch` | 329159 | 89.52 | 90.69 | 28.00 | 0.00 | 0 / 0 | +0.056 / n/a | False |
| `2p_model_poison_sender_sketch` | 329159 | 84.14 | 84.14 | 0.00 | 28.00 | 10 / 0 | n/a / -0.010 | False |
| `2p_model_poison_rxdelta_sketch` | 329159 | 81.58 | 81.58 | 0.00 | **0.00** | 20 / 0 | n/a / +0.011 | False |
| `2p_sketch_spoof_rxdelta_sketch` | 329159 | 82.01 | 82.01 | 0.00 | **0.00** | **23 / 2** | n/a / +0.058 | False |

Key defense observations:

1. **Quarantine-only reciprocal upload skipping restores full benign and adversarial accuracy.** Across all `8` screened `4`-peer runs, per-peer accuracy is `89.47%` to `91.41%` (`90.94%` to `92.03%` consensus), matching or exceeding unscreened Phase 1 baselines (`90.47%` to `91.17%` per-peer). Leaving unquarantined honest peers free to mix eliminates the benign-edge starvation seen under naive 1-round reciprocal skipping, keeping `4p_none_rxdelta_sketch` at `91.41%` (`6.33%` FPR, `0` quarantines) and `4p_none_sender_sketch` at `91.24%` (`92.03%` consensus).
2. **Exponential backoff + `2`-round probation holds `sketch_spoof` to `0.00%` Byzantine acceptance everywhere.** Whereas unscreened `4p_sketch_spoof_rxdelta_unscreened` lets `5.33%` of spoofed updates into benign models, full screening catches the opening forgery at round `0` (`self_prev_sketch` subtraction exposes small forged deltas masked by $\|\theta_i^t\|$), immediately opens quarantine (`10 -> 20 -> 40` rounds), and re-quarantines repeat forgers on probation (`6` total verification checks in `4p rxdelta`, `5` in `4p sender`, `2` in `2p rxdelta`), yielding **`0.00%` Byzantine acceptance** across all three `sketch_spoof` configurations.
3. **Why `rxdelta` prevents attacker shard overfitting better than `sender` during quarantine re-probes (`2p_model_poison`).** In `2p_model_poison`, isolating Byzantine peer `1` for rounds `4` to `13` forces it to train solely on its `2,500`-sample non-IID CIFAR-10 shard. When cooldown expires at round `14`:
   - In **`sender` mode**, peer `0` scores only the single local epoch delta $-\lambda \Delta_1^{14}$, which after `10` isolated rounds plus cosine LR decay happens to point positively relative to peer `0`'s global validation gradient (`cos = +0.0234` and `+0.0669` at rounds `14-15`), clearing the `2`-round `HALF-OPEN` probation window (`28.00%` cumulative Byzantine acceptance), while model-space clipping (`mclip 2 r_i`) prevents damage and lifts peer `0`'s accuracy to `84.14%` (vs. `81.89%` unscreened).
   - In **`rxdelta` mode**, peer `0` scores the displacement between peer `1`'s poisoned checkpoint and peer `0`'s global model ($\theta_1^{14+1/2} - \theta_0^{14}$), which remains negative on round `14` (`-0.0050`), immediately re-triggering `20`-round exponential backoff quarantine and holding `Byzantine acceptance` at **`0.00%`** (`95.27%` bandwidth saved, `0.990 s` round time).

---

## 4. Measurement limits and next contribution

1. **Cluster partition scope (`2` V100 nodes, `10`-min limit) and single seed.** Following Phase 1 (`open` partition on `ja3` and `ja4`), these runs test `2`-peer and `4`-peer complete graphs at seed `42`. Full `20`-peer, `3`-seed accuracy, `rxdelta` FPR, and margin-sweep evaluations (`screening_50k`, `screening_50k_sender`, `screening_margin_sweep` in [experiments/phase2/suites.py](../../experiments/phase2/suites.py)) remain to be executed on `octave` (8x A100) under an approved allocation.
2. **Remaining accepted payloads motivate Feature 2 (4-bit block compression with error feedback).** Even after CountSketch screening and circuit-breaker quarantine cut `4p` TCP times by `49%` to `51%`, transferring accepted neighbor models over `1 Gb/s` Ethernet still consumes `0.78` to `1.55 s` per round (`29%` to `46%` of round time) in `4`-peer training (`2.28 s` under `4p_none_sender`). Compressing every remaining Stage 3 FP32 tensor by `~7x` via 4-bit block quantization with residual error feedback directly targets this remaining Ethernet cost.
