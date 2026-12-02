# PeerSieve Contribution 1: Pre-Transfer CountSketch Screening

This report evaluates PeerSieve Contribution 1, pre-transfer CountSketch screening with commitment verification, on multi-node V100 distributed training over `1 Gb/s` Ethernet. It extends the unscreened baseline measurements in [motivation_report.md](../phase1/motivation_report.md) on the same cluster hardware (`ja3` and `ja4`), comparing `13` new V100 runs directly against the `8` unscreened Phase 1 baselines.

---

## Hardware, software, and protocol setup

All `13` runs executed on branch `feature/pre-transfer-screening` at pinned commit `f9ed5b23297cbf4b4e63b111fd1de2276956fd56` across four chained Slurm jobs (`329133` to `329136`, partition `open`, account `a100`), with `0` failed jobs and `0` `NaN` runs. Each round runs separate `PeerNode` processes ([src/distributed.py](../../src/distributed.py)) connected over `enp68s0f0` (`1 Gb/s` Ethernet, MTU `1500`).

| Component | Configuration |
|---|---|
| Cluster nodes and Slurm jobs | `ja3` (`172.23.15.13`) and `ja4` (`172.23.15.14`), Slurm jobs `329133`, `329134`, `329135`, `329136` |
| GPUs | 2x NVIDIA `Tesla V100-PCIE-16GB` (`00000000:01:00.0`, PCIe Gen3 x16, 1 GPU per node) |
| Driver and CUDA runtime | NVIDIA driver `525.116.04`, CUDA `11.8` runtime |
| Software stack | Python `3.12.13`, PyTorch `2.7.1+cu118`, `torchvision 0.22.1+cu118`, `networkx 3.7`, `typer 0.29.3` |
| Ethernet NIC | `enp68s0f0`, `1000 Mb/s` (`1 Gb/s`), MTU `1500` |
| Training and defense setup | Pretrained ResNet-18 (`11,181,642` FP32 params), CIFAR-10 (`2,500` images/peer, `val=iid`), `25` rounds, seed `42` |
| TrustGraph settings | Validation `descent` ($-\nabla F_i$), `grad_clip_norm=10.0`, model-space clip `mclip 2 r_i`, threshold $\tau = 0.003$, `alpha=0.5` |
| Scoring anchors | `sender` (`89.45 MB`/neighbor, 2 FP32 vectors) and `rxdelta` (`44.73 MB`/neighbor, 1 FP32 vector) |
| CountSketch Stage 1 | `5` rows x `16,384` columns (`81,920` FP32 entries = `327.68 KB` = `0.33 MB`/neighbor), `sketch_margin=0.01` ($\tau - \text{margin} = -0.007$) |
| Commitment verification | Enabled (`verify=True`, `verify_tol=0.05`), using `self_prev_sketch` subtraction in `rxdelta` mode |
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

### Benign wire savings

The percentage of benign-peer receive traffic eliminated by two-stage CountSketch screening relative to downloading every neighbor's full FP32 payload every round.

$$\text{Wire savings (\%)} = 100 \times \left(1 - \frac{\text{Stage 1 CountSketch bytes} + \text{Stage 2 pulled payload bytes}}{\text{Unscreened full-payload bytes}}\right)$$

Lower post-screening bytes mean more rejected updates stopped before crossing TCP. In `4`-peer degree-`3` runs, all `3` neighbors always exchange `0.33 MB` sketches first (`0.98 MB/peer/round`), then Stage 2 transfers full `89.45 MB` (`sender`) or `44.73 MB` (`rxdelta`) payloads only for unscreened neighbors passing Stage 1.

### Screening catch rates (`Benign screened out` and `Byzantine screened out`)

The fraction of benign-to-benign or Byzantine-to-benign neighbor checks where Stage 1 CountSketch estimated cosine falls below $\tau - \text{margin} = -0.007$, skipping Stage 2 payload download completely.

### Verification rejections (`Verify rejected`)

The count of Stage 2 pulled payloads rejected by commitment verification ([src/peer.py](../../src/peer.py)) because the downloaded vector's CountSketch disagrees with the sender's advertised Stage 1 sketch beyond `verify_tol = 0.05` in relative $L_2$ error.

### Measured per-peer round time

The median across `25` rounds of synchronized GPU compute plus GPU screening/verification plus host copies plus multi-node TCP exchange:

$$\text{Round time} = \underbrace{t_{\text{train}} + t_{\text{val}} + t_{\text{agg}}}_{\text{V100 compute + verify}} + \underbrace{t_{\text{screen}}}_{\text{CountSketch screen}} + \underbrace{t_{\text{D2H}} + t_{\text{H2D}}}_{\text{PCIe copies}} + \underbrace{t_{\text{TCP,sketch}} + t_{\text{TCP,payload}}}_{\text{1 Gb/s Ethernet}}$$

Notice that $t_{\text{agg}}$ in Phase 2 includes the post-download `compute_countsketch` pass inside `aggregate_received` for commitment verification on every pulled payload.

---

## 1. Benign wire bandwidth savings (Figure 7)

Two-stage screening exchanges `327.68 KB` (`0.33 MB`) CountSketches in Stage 1 (`0.98 MB/peer/round` across `3` neighbors in `4`-peer runs, `0.33 MB` across `1` neighbor in `2`-peer runs) and transfers full FP32 weights only for candidates exceeding `-0.007`. Figure 7 compares unscreened vs. screened benign receive traffic per peer per round across all matched `4`-peer and `2`-peer cases.

![Fig. 7 Pre-transfer CountSketch screening wire savings on V100](../figures/fig7-phase2-v100-wire-savings.png)

Across benign and poisoning workloads, pre-transfer CountSketch screening eliminates up to `50.74%` of benign receive bytes in `4`-peer training and `99.63%` in `2`-peer training:

| V100 screened run (`ja3` + `ja4`, 25 rounds) | Peers / deg | Unscr. (MB/r) | Screened (MB/r) | Sketch + Payload (MB/r) | Wire saved (%) | Total 25r GB (Unscr. -> Scr.) | Edges scr. out (Benign / Byz %) | Pulled / Verify rej. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4p_none_sender_sketch` | 4 / 3 | 268.36 | 204.04 | 0.98 + 203.06 | 23.97 | 26.84 -> 20.40 | 73/300 (24.3% / n/a) | 227 / 0 |
| `4p_label_flip_sender_sketch` | 4 / 3 | 268.36 | 185.85 | 0.98 + 184.87 | 30.74 | 20.13 -> 13.94 | 70/225 (16.0% / 61.3%) | 155 / 0 |
| `4p_model_poison_sender_sketch` | 4 / 3 | 268.36 | 132.18 | 0.98 + 131.20 | 50.74 | 20.13 -> 9.91 | 115/225 (30.7% / 92.0%) | 110 / 0 |
| `4p_random_noise_sender_sketch` | 4 / 3 | 268.36 | 219.25 | 0.98 + 218.27 | 18.30 | 20.13 -> 16.44 | 42/225 (25.3% / 5.3%) | 183 / 0 |
| `4p_model_poison_rxdelta_sketch` | 4 / 3 | 134.18 | 86.26 | 0.98 + 85.28 | 35.71 | 10.06 -> 6.47 | 82/225 (9.3% / 90.7%) | 143 / 0 |
| `4p_none_rxdelta_sketch` | 4 / 3 | 134.18 | 127.56 | 0.98 + 126.58 | 4.93 | 13.42 -> 12.76 | 17/300 (5.7% / n/a) | 283 / 0 |
| `4p_sketch_spoof_rxdelta_sketch` | 4 / 3 | 134.18 | 126.81 | 0.98 + 125.83 | 5.49 | 10.06 -> 9.51 | 14/225 (9.3% / 0.0%) | 211 / 75 |
| `4p_sketch_spoof_sender_sketch` | 4 / 3 | 268.36 | 222.83 | 0.98 + 221.84 | 16.97 | 20.13 -> 16.71 | 39/225 (24.7% / 2.7%) | 186 / 73 |
| `2p_none_sender_sketch` | 2 / 1 | 89.45 | 80.84 | 0.33 + 80.51 | 9.63 | 4.47 -> 4.04 | 5/50 (10.0% / n/a) | 45 / 0 |
| `2p_model_poison_sender_sketch` | 2 / 1 | 89.45 | 0.33 | 0.33 + 0.00 | 99.63 | 2.24 -> 0.01 | 25/25 (n/a / 100.0%) | 0 / 0 |
| `2p_model_poison_rxdelta_sketch` | 2 / 1 | 44.73 | 0.33 | 0.33 + 0.00 | 99.27 | 1.12 -> 0.01 | 25/25 (n/a / 100.0%) | 0 / 0 |
| `2p_sketch_spoof_rxdelta_sketch` | 2 / 1 | 44.73 | 45.05 | 0.33 + 44.73 | -0.73 | 1.12 -> 1.13 | 0/25 (n/a / 0.0%) | 25 / 25 |

Four patterns govern how much bandwidth Stage 1 screening removes:

1. **Strong directional poisoning (`model_poison` and `label_flip`) saves `30.7%` to `99.6%`.** Because adversarial gradients point in the negative cosine direction ($\text{cos} = -0.070$ in `4p sender`, $-0.069$ in `4p rxdelta`, $-0.152$ in `2p sender`), CountSketch drops `92.0%` (`sender`) and `90.7%` (`rxdelta`) of attacker transfers in `4`-peer runs and `100.0%` (`25/25` rounds) in `2`-peer runs, plus benign false-positive transfers below $\tau - 0.01$. On `4p_model_poison_sender`, total `25`-round benign receive traffic drops from `20.13 GB` to `9.91 GB` (`-50.74%`).
2. **Untargeted zero-cosine noise (`random_noise`) relies on Stage 2 exact scoring.** Random Gaussian noise ($\sigma = 0.5$) has expected cosine `0.000`, right inside the `[-0.007, +0.003]` margin band, so CountSketch estimation noise leaves `94.7%` (`5.3%` screened out) above `-0.007`. Exact scoring after download rejects the rest (`0.00%` Byzantine acceptance, `76` post-download rejections), while screening still saves `18.30%` overall by catching drifted `sender`-mode edges.
3. **Combined `rxdelta` + screening achieves the lowest absolute benign wire load.** Pairing `rxdelta` (`44.73 MB`/nbr) with CountSketch lowers `4p` model poisoning downloads to `86.26 MB/peer/round` (`6.47 GB` over `25` rounds, down `67.9%` from Phase 1's `268.36 MB/peer/round` unscreened `sender` baseline). Under `no attack`, `rxdelta` already aligns benign peers well (`7.33%` FPR), so Stage 1 skips `5.7%` (`4.93%` saved).
4. **Honest `sketch_spoof` bandwidth trade-off.** When an attacker forges a positive Stage 1 CountSketch (`+0.117` in `4p rxdelta`, `+0.192` in `2p rxdelta`), Stage 1 pulls its payload (`+0.73%` Stage 1 sketch overhead in `2p`) and Stage 2 commitment verification catches the spoof after arrival (`75/75`, `73/73`, and `25/25` pulled attacker payloads rejected). Blocking repeat spoofers before Stage 2 is left for stateful blacklisting.

---

## 2. Real 1 Gb/s Ethernet round time and screening overhead (Figure 8)

Figure 8 compares median per-peer round time across matched Phase 1 unscreened and Phase 2 screened V100 runs over real `1 Gb/s` Ethernet (`enp68s0f0`).

![Fig. 8 Per-peer round time breakdown over 1 Gb/s Ethernet](../figures/fig8-phase2-v100-ethernet-speedup.png)

| V100 run (`ja3` + `ja4`, 25 rounds) | Mode | Compute `tr+vg+ag` (s) | Screen (s) | Sketch TCP (s) | Payload TCP (s) | PCIe `D2H+H2D` (s) | Total TCP med [min..max] (s) | Round time (s) | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `4p_none` (`sender`) | Unscr. / Scr. | 2.099 / 2.143 | 0.000 / 0.064 | 0.000 / 0.013 | 3.082 / 3.017 | 0.050 / 0.041 | 3.082 [3.06..3.09] / 3.029 [1.31..3.10] | 5.231 / 5.278 | 148.2 / 169.1 |
| `4p_label_flip` (`sender`) | Unscr. / Scr. | 2.087 / 2.093 | 0.000 / 0.056 | 0.000 / 0.019 | 3.083 / 3.008 | 0.050 / 0.032 | 3.083 [3.04..3.09] / 3.027 [2.25..3.10] | 5.220 / 5.208 | 164.4 / 164.2 |
| `4p_model_poison` (`sender`) | Unscr. / Scr. | 2.058 / 2.058 | 0.000 / 0.050 | 0.000 / 0.019 | 3.082 / 2.312 | 0.048 / 0.027 | 3.082 [3.05..3.09] / 2.330 [1.54..3.05] | 5.188 / 4.465 | 147.8 / 138.0 |
| `4p_random_noise` (`sender`) | Unscr. / Scr. | 2.063 / 2.137 | 0.000 / 0.057 | 0.000 / 0.019 | 3.082 / 3.018 | 0.051 / 0.043 | 3.082 [3.07..3.09] / 3.037 [2.27..3.10] | 5.196 / 5.275 | 148.0 / 144.4 |
| `4p_model_poison` (`rxdelta`) | Unscr. / Scr. | 2.062 / 2.036 | 0.000 / 0.078 | 0.000 / 0.025 | 1.541 / 1.483 | 0.025 / 0.016 | 1.541 [1.52..1.54] / 1.508 [1.13..1.55] | 3.628 / 3.637 | 108.8 / 109.6 |
| `4p_none` (`rxdelta`) | Screened only | 2.195 | 0.099 | 0.013 | 1.540 | 0.024 | 1.553 [1.17..1.56] | 3.871 | 113.6 |
| `4p_sketch_spoof` (`rxdelta`) | Unscr. / Scr. | 2.066 / 2.132 | 0.000 / 0.084 | 0.000 / 0.025 | 1.541 / 1.541 | 0.024 / 0.024 | 1.541 [1.51..1.55] / 1.566 [1.18..1.57] | 3.631 / 3.806 | 108.9 / 112.8 |
| `4p_sketch_spoof` (`sender`) | Screened only | 2.127 | 0.051 | 0.019 | 3.073 | 0.046 | 3.092 [2.26..3.11] | 5.316 | 145.3 |
| `2p_none` (`sender`) | Unscr. / Scr. | 0.941 / 0.957 | 0.000 / 0.031 | 0.000 / 0.004 | 0.766 / 0.765 | 0.015 / 0.016 | 0.766 [0.77..0.87] / 0.769 [0.75..0.79] | 1.722 / 1.773 | 71.3 / 58.0 |
| `2p_model_poison` (`sender`) | Unscr. / Scr. | 0.935 / 0.941 | 0.000 / 0.031 | 0.000 / 0.005 | 0.766 / 0.740 | 0.014 / 0.008 | 0.766 [0.77..0.92] / 0.745 [0.73..0.75] | 1.715 / 1.725 | 56.1 / 57.5 |
| `2p_model_poison` (`rxdelta`) | Unscr. / Scr. | 0.940 / 0.939 | 0.000 / 0.046 | 0.000 / 0.005 | 0.385 / 0.365 | 0.008 / 0.004 | 0.385 [0.38..0.41] / 0.369 [0.36..0.37] | 1.333 / 1.358 | 46.6 / 47.6 |
| `2p_sketch_spoof` (`rxdelta`) | Screened only | 0.955 | 0.046 | 0.004 | 0.383 | 0.009 | 0.387 [0.39..0.40] | 1.398 | 48.3 |

*(All timing rows report per-round medians across `25` rounds. In `2p_none_sender`, Phase 2 runs in `58.0 s` wall time vs. Phase 1 `71.3 s` because of job startup/eval-cache variance while per-round median is `1.773 s` vs. `1.722 s`.)*

Three hardware systems observations stand out from these real V100 measurements:

1. **CountSketch GPU and Stage 1 TCP overhead are small.** GPU screening takes `0.031` to `0.046 s` on a dedicated V100 (`2` peers) and `0.050` to `0.099 s` when `2` peers share a V100 (`4` peers). Exchanging `327.68 KB` sketches across `1 Gb/s` TCP takes `0.004` to `0.005 s` (`2p`) and `0.013` to `0.025 s` (`4p`). Post-download verification inside `agg_sec_per_peer` adds `0.000 s` when `0` payloads are pulled (`2p_model_poison`) up to `0.016` (`2p`) or `0.04` to `0.11 s` (`4p`). Peak GPU allocation matches or stays below Phase 1 (`1.63` to `1.88 GiB` vs. `1.67` to `1.88 GiB`).
2. **`4p_model_poison_sender` cuts TCP barrier time by `24.4%` (`-13.9%` round time), while `min` TCP drops across all `4p` runs.** Dropping `50.74%` of benign traffic reduces median TCP time in `4p_model_poison_sender` from `3.082 s` to `2.330 s` and round time from `5.188 s` to `4.465 s` (`-13.9%`, wall time `147.8 s` to `138.0 s`). Across late rounds where non-IID drift increases rejections, minimum TCP time falls from `3.04` to `3.07 s` unscreened down to `1.31` to `2.27 s` in `sender` mode and `1.13` to `1.18 s` in `rxdelta` mode.
3. **Why round-time speedups lag benign wire savings over full-duplex Ethernet.** In our `2`-peer setup (`peer 0` benign on `ja3`, `peer 1` Byzantine on `ja4`), `peer 0` skips downloading `peer 1`'s poisoned update in `25/25` rounds (`99.63%` wire saved), yet TCP barrier time only moves from `0.766 s` to `0.745 s`. Why? Over full-duplex `1 Gb/s` Ethernet, each round synchronizes until both links finish, and the **Byzantine peer still pulls `peer 0`'s benign weights** (`ja3 -> ja4`, `89.45 MB` or `44.73 MB`) every round to craft adaptive attacks. Likewise, in `4`-peer runs (`0, 1` benign on `ja3`; `2` benign + `3` Byzantine on `ja4`), Byzantine peer `3` continues pulling both `0 -> 3` and `1 -> 3` across `enp68s0f0`, so `ja3 -> ja4` carries `2` to `4` streams whenever peer `2` accepts benign neighbors. Screening cuts **benign inbound bytes**, while **accepted + reverse-direction** streams still serialize at `1 Gb/s` TCP barrier speed.

---

## 3. Defense accuracy and commitment verification against `sketch_spoof`

Commitment verification closes the bait-and-switch vulnerability where a Byzantine peer advertises a clean or positively aligned CountSketch (`+0.117` in `4p rxdelta`, `+0.074` in `4p sender`, `+0.192` in `2p rxdelta`) to pass Stage 1, then substitutes a poisoned model (`-lambda * update`) during Stage 2 transfer.

| V100 run (seed 42, 25 rounds) | Slurm job | Per-peer acc (%) | Consensus acc (%) | FPR (%) | Byz accept (%) | Verify rej. | Cosines (Benign / Byz) | `NaN` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4p_none_sender_sketch` | 329133 | 91.14 | 91.87 | 29.67 | 0.00 | 0 | +0.041 / n/a | False |
| `4p_label_flip_sender_sketch` | 329133 | 90.53 | 91.28 | 20.00 | 20.00 | 0 | +0.067 / -0.018 | False |
| `4p_model_poison_sender_sketch` | 329133 | 88.98 | 91.09 | 34.67 | 4.00 | 0 | +0.038 / -0.070 | False |
| `4p_random_noise_sender_sketch` | 329134 | 90.54 | 91.09 | 28.67 | 0.00 | 0 | +0.046 / -0.000 | False |
| `4p_model_poison_rxdelta_sketch` | 329134 | 91.02 | 91.35 | 10.00 | 1.33 | 0 | +0.111 / -0.069 | False |
| `4p_none_rxdelta_sketch` | 329134 | 91.51 | 92.05 | 7.33 | 0.00 | 0 | +0.094 / n/a | False |
| `4p_sketch_spoof_rxdelta_unscreened` | 329135 | 91.16 | 91.41 | 8.00 | 5.33 | 0 | +0.107 / -0.072 | False |
| `4p_sketch_spoof_rxdelta_sketch` | 329135 | 90.51 | 91.00 | 11.33 | **0.00** | **75 / 75** | +0.104 / +0.117 | False |
| `4p_sketch_spoof_sender_sketch` | 329135 | 90.51 | 91.22 | 28.67 | **0.00** | **73 / 73** | +0.053 / +0.074 | False |
| `2p_none_sender_sketch` | 329136 | 90.57 | 90.63 | 14.00 | 0.00 | 0 | +0.072 / n/a | False |
| `2p_model_poison_sender_sketch` | 329136 | 81.52 | 81.52 | 0.00 | 0.00 | 0 | n/a / -0.152 | False |
| `2p_model_poison_rxdelta_sketch` | 329136 | 81.56 | 81.56 | 0.00 | 0.00 | 0 | n/a / -0.147 | False |
| `2p_sketch_spoof_rxdelta_sketch` | 329136 | 81.70 | 81.70 | 0.00 | **0.00** | **25 / 25** | n/a / +0.192 | False |

Key defense observations:

1. **Pre-transfer screening preserves accuracy and lowers `FPR`.** Across `4`-peer runs, screened ResNet-18 reaches `88.98%` to `91.51%` per-peer accuracy (`91.00%` to `92.05%` consensus), matching Phase 1 (`90.47%` to `91.17%` per-peer, `90.87%` to `92.13%` consensus). On `label_flip_all`, Stage 1 drops `61.3%` of attacker updates early and cumulative `Byzantine acceptance` drops from `37.33%` (Phase 1) to `20.00%`. On `4p_model_poison_rxdelta_sketch`, screening reaches `91.02%` per-peer accuracy, `10.00%` `FPR`, and `1.33%` `Byzantine acceptance` (vs. `90.52%`, `11.33%`, `4.00%` unscreened).
2. **Receiver-anchored verification catches `100%` of spoofed deliveries.** Without commitment verification (`4p_sketch_spoof_rxdelta_unscreened`), `5.33%` of spoofed Byzantine payloads slip past exact TrustGraph scoring into benign averages. With commitment verification enabled (`--sketch`), every single pulled spoofer payload fails verification: **`75/75`** in `4p_sketch_spoof_rxdelta_sketch`, **`73/73`** (plus `2` dropped at Stage 1) in `4p_sketch_spoof_sender_sketch`, and **`25/25`** in `2p_sketch_spoof_rxdelta_sketch`, driving `Byzantine acceptance` to **`0.00%`** in all three spoofed regimes.
3. **Why `self_prev_sketch` anchoring in `verify_sketch_match` is essential for `rxdelta`.** In `rxdelta`, `received_vec` is the full post-update weight tensor $\theta_j^{t+1/2} = \theta_i^t + \Delta_j^t$, where $\|\Delta\| \ll \|\theta\|$. Comparing raw `post_model` sketches leaves relative L2 error below `verify_tol = 0.05`; subtracting the cached `self_prev_sketch` isolates $\Delta_j^t$ inside `verify_sketch_match`, exposing every `sketch_spoof` forgery without sending extra vectors.

---

## 4. Measurement limits and next contribution

1. **Cluster partition scope (`2` V100 nodes, `10`-min limit) and single seed.** Following Phase 1 (`open` partition on `ja3` and `ja4`), these runs test `2`-peer and `4`-peer complete graphs at seed `42`. Full `20`-peer, `3`-seed accuracy, `rxdelta` FPR, and margin-sweep curves (`screening_50k`, `screening_50k_sender`, `screening_margin_sweep` in [suites.py](../../experiments/phase2/suites.py)) remain to be run on `octave` (8x A100) under an approved allocation.
2. **Accepted payloads and reverse pulls motivate Feature 2 (4-bit block compression).** Even after screening removes `35.7%` to `50.7%` of `4p` benign receive traffic, remaining `1 Gb/s` payload transfers still consume `1.48` to `3.07 s` per round (`41%` to `58%` of total round time) in `4`-peer runs and `0.37` to `0.74 s` on asymmetric reverse links in `2`-peer runs. Shrinking every pulled FP32 tensor by `~7x` via 4-bit block quantization with error feedback targets this remaining Ethernet transfer cost directly.
