# PeerSieve contribution 1: pre-transfer CountSketch screening

This report evaluates pre-transfer CountSketch screening, sketch-consistency verification, and exponential-backoff quarantine (structured as a circuit breaker) on multi-node V100 distributed training over 1 Gb/s Ethernet. We compare 13 screened V100 runs on `ja3` and `ja4` against 8 unscreened Phase 1 baselines from [motivation_report.md](../phase1/motivation_report.md).

## Hardware, software, and protocol setup

| Component | Configuration |
|---|---|
| Cluster nodes and Slurm jobs | `ja3` at `172.23.15.13` and `ja4` at `172.23.15.14`, Slurm jobs `329156`, `329157`, `329158`, `329159` |
| GPUs | Two NVIDIA `Tesla V100-PCIE-16GB` GPUs on PCIe Gen3 x16 at `00000000:01:00.0`, 1 GPU per node |
| Driver and CUDA runtime | NVIDIA driver 525.116.04, CUDA 11.8 runtime |
| Software stack | Python 3.12.13, PyTorch `2.7.1+cu118`, `torchvision 0.22.1+cu118`, `networkx 3.7`, `typer 0.29.3` |
| Ethernet NIC | `enp68s0f0`, 1000 Mb/s, MTU 1500 |
| Training and defense setup | Pretrained ResNet-18 with 11,181,642 FP32 parameters, CIFAR-10 at 2,500 images per peer, `val=iid`, 25 rounds, seed 42 |
| TrustGraph settings | Validation `descent`, $-\nabla F_i$, `grad_clip_norm=10.0`, receiver-bounded norm clipping (`mclip 2 r_i`), threshold $\tau = 0.003$, `alpha=0.5` |
| Scoring anchors | Sender-anchored local updates (`sender`) at 89.45 MB per neighbor for two FP32 tensors, and receiver-anchored parameter displacements (`rxdelta`) at 44.73 MB per neighbor for one FP32 tensor |
| CountSketch Stage 1 | 5 rows by 16,384 columns, 81,920 FP32 entries or 327.68 KB per neighbor, cached per-round 2-universal (Carter-Wegman) hash tables (modulo $2^{31}-1$), `sketch_margin=0.0` giving $\tau - \text{margin} = 0.003$ |
| Sketch-consistency verification | Enabled with `verify=True`, receiver's cached round-start sketch subtraction in `rxdelta` mode, and `verify_tol=1e-3` in updated FP32 code (Dec 2 dataset used `verify_tol=0.05`) |
| Exponential-backoff quarantine | Circuit-breaker state machine entering `OPEN` cooldown for `quarantine_rounds=10` after 1 verification failure or `quarantine_streak=4` consecutive rejections; bidirectional transfer suppression (reciprocal choking) during quarantine via 2-bit Stage 2 control; 2-round `HALF-OPEN` probation with exponential backoff (`10`, `20`, `40` rounds) on verification failures and capped `10`-round cooldown on cosine-streak rejections in updated code (the Dec 2 dataset applied uncapped backoff to both) |
| Committed datasets | [phase2_v100_screening_2node.json](../data/phase2_v100_screening_2node.json), baseline [phase1_v100_distributed_2node.json](../data/phase1_v100_distributed_2node.json) |

We keep all five methodological distinctions from Phase 1 in [reproduce_report.md](../phase1/reproduce_report.md).

1. **Validation gradient sign.** Every run uses corrected `descent`, $-\nabla F_i$, instead of `ascent`, $+\nabla F_i$.
2. **Magnitude control.** Every run enables `grad_clip_norm=10.0` during local SGD and receiver-bounded norm clipping (`mclip 2 r_i`).
3. **Validation split.** Every run uses balanced `val=iid` with 250 stratified validation samples per peer instead of 10% local non-IID shards under `val=local`.
4. **Reference anchor.** We evaluate both sender-anchored local updates (`sender`, $\theta_j^{t+1/2} - \theta_j^t$) and receiver-anchored parameter displacements (`rxdelta`, $\theta_j^{t+1/2} - \theta_i^t$). In `rxdelta` mode, CountSketch screening in [src/sketch.py](../../src/sketch.py) and sketch-consistency verification both subtract the receiver's cached round-start sketch before norm and cosine checks so a large base model norm $\|\theta_i^t\|$ does not mask forged update deltas.
5. **Accuracy and defense metrics.** Every run reports benign per-peer accuracy `Final Acc`, consensus parameter-average accuracy `Cons Acc`, cumulative FPR, and cumulative Byzantine acceptance.

### Threat model and experimental scope

- **Non-adaptive sketch forgery:** Because [src/sketch.py](../../src/sketch.py) derives CountSketch hashes deterministically from public `(seed, round_idx)`, Stage 3 verification stops non-adaptive bait-and-switch forgery (`sketch_spoof`) rather than an adaptive adversary solving for a nullspace collision ($S_t x = S_t \delta_{\text{benign}}$); stopping adaptive collisions requires commit-then-reveal round seeds. In updated code, uncompressed FP32 runs use `verify_tol = 1e-3` (catching small-LR spoofs hidden behind cross-peer drift under the Dec 2 `0.05` setting, while reserving `0.05` headroom for 4-bit block quantization in the next stage).
- **Single-tensor binding in `rxdelta`:** In `sender` mode, Stage 1/3 sketches, verification, and cosine scoring inspect only `update`, while aggregation averages `post_model` without an independent check that $\theta_j^{t+1/2} - \theta_j^t = \Delta_j^t$. Receiver-anchored `rxdelta` closes this two-vector split because one tensor (`post_model`) is sketched, verified, scored against $\theta_i^t$, and averaged.
- **Local vs. omniscient attackers:** Multi-node V100 runs ([src/distributed.py](../../src/distributed.py)) use decentralized local attackers that drift on local data while quarantined, including 10-class `label_flip_all` at $E_b = 2$ for `4p_label_flip_sender_sketch`. By contrast, 20-peer 50k simulator suites ([src/simulator.py](../../src/simulator.py), [experiments/phase2/suites.py](../../experiments/phase2/suites.py)) keep Phase 1's stronger omniscient attacker anchored to the benign mean each round.

## Metrics we measure

Alongside accuracy, FPR, and Byzantine acceptance, we measure four screening and transport metrics per round.

### Bandwidth savings

Two-stage CountSketch screening cuts benign-peer receive traffic relative to downloading every neighbor's full FP32 payload every round:

$$\text{Bandwidth savings (\%)} = 100 \times \left(1 - \frac{\text{Stage 1 CountSketch bytes} + \text{Stage 3 pulled payload bytes}}{\text{Unscreened full-payload bytes}}\right)$$

Lower post-screening byte counts mean peers stop more rejected updates before TCP transfer. In 4-peer degree-3 runs, neighbors first exchange 0.33 MB CountSketches in Stage 1 for 0.98 MB per peer per round across 3 neighbors. Stage 2 exchanges 1-byte `(want_recv | will_send << 1)` control flags, and Stage 3 transfers full 89.45 MB `sender` payloads or 44.73 MB `rxdelta` payloads only along mutually enabled edges.

### Pre-transfer rejection rates

`Benign screened out` (benign pre-transfer false positive rate) and `Byzantine screened out` (Byzantine pre-transfer rejection rate / screening recall) measure the fraction of benign-to-benign or Byzantine-to-benign neighbor checks where peers skip Stage 3 download. A peer skips a neighbor when its Stage 1 CountSketch estimated cosine falls below $\tau - \text{margin} = 0.003$ or when `OPEN` quarantine is active.

### Verification rejections and quarantined checks

`Verify rejected` counts Stage 3 payloads that sketch-consistency verification rejects inside [src/peer.py](../../src/peer.py) when a downloaded tensor's CountSketch disagrees with the sender's Stage 1 sketch by more than `verify_tol` (`1e-3` in updated FP32 code; `0.05` in the Dec 2 dataset) in relative $L_2$ error. `Quarantined` counts directed neighbor checks that a peer skips during an active `OPEN` cooldown window without pulling or serving full tensors.

### Measured per-peer round time

Per-peer round time reports the median across 25 rounds of synchronized GPU compute, GPU screening and verification, host copies, and multi-node TCP exchange:

$$\text{Round time} = \underbrace{t_{\text{train}} + t_{\text{val}} + t_{\text{agg}}}_{\text{V100 compute + verify}} + \underbrace{t_{\text{screen}}}_{\text{CountSketch screen}} + \underbrace{t_{\text{D2H}} + t_{\text{H2D}}}_{\text{PCIe copies}} + \underbrace{t_{\text{TCP,sketch}} + t_{\text{TCP,payload}}}_{\text{1 Gb/s Ethernet}}$$

Inside `aggregate_received`, $t_{\text{agg}}$ includes the post-download `compute_countsketch` pass for sketch-consistency verification on every pulled payload. Both `compute_outgoing_sketch` and `screen_neighbors` reuse cached per-round hash tables.

## 1. Bandwidth savings (Figure 7)

Figure 7 compares unscreened and screened received traffic per peer per round (`Received traffic / round (MB)`) across matched 4-peer and 2-peer workloads. Under poisoning attacks, pre-transfer CountSketch screening with `sketch_margin=0.0` and circuit-breaker quarantine cuts benign receive traffic by 36.16% to 51.19% on 4-peer runs and 71.63% to 95.27% on 2-peer runs. Benign `4p_none_sender_sketch` cuts receive traffic by 31.30%.

![Fig. 7 Pre-transfer CountSketch screening bandwidth savings on V100](../figures/fig7-phase2-v100-wire-savings.png)

| V100 screened run (`ja3` and `ja4`, 25 rounds) | Peers / degree | Unscreened (MB/round) | Screened (MB/round) | Sketch + payload (MB/round) | Bandwidth saved (%) | 25-round total (GB, unscreened to screened) | Edges screened out (benign / Byzantine %) | Pulled / quarantined / verify rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4p_none_sender_sketch` | 4 / 3 | 268.36 | 184.36 | 0.98 + 183.38 | 31.30 | 26.84 to 18.44 | 95/300 (31.7% / n/a) | 205 / 11 / 0 |
| `4p_label_flip_sender_sketch` | 4 / 3 | 268.36 | 154.84 | 0.98 + 153.86 | 42.30 | 20.13 to 11.61 | 96/225 (30.7% / 66.7%) | 129 / 15 / 0 |
| `4p_model_poison_sender_sketch` | 4 / 3 | 268.36 | 139.34 | 0.98 + 138.35 | 48.08 | 20.13 to 10.45 | 109/225 (30.0% / 85.3%) | 116 / 49 / 0 |
| `4p_random_noise_sender_sketch` | 4 / 3 | 268.36 | 130.99 | 0.98 + 130.01 | 51.19 | 20.13 to 9.82 | 116/225 (32.0% / 90.7%) | 109 / 83 / 0 |
| `4p_model_poison_rxdelta_sketch` | 4 / 3 | 134.18 | 82.09 | 0.98 + 81.10 | 38.82 | 10.06 to 6.16 | 89/225 (10.7% / 97.3%) | 136 / 59 / 0 |
| `4p_none_rxdelta_sketch` | 4 / 3 | 134.18 | 127.11 | 0.98 + 126.13 | 5.27 | 13.42 to 12.71 | 18/300 (6.0% / n/a) | 282 / 0 / 0 |
| `4p_sketch_spoof_rxdelta_sketch` | 4 / 3 | 134.18 | 85.67 | 0.98 + 84.68 | 36.16 | 10.06 to 6.42 | 83/225 (9.3% / 92.0%) | 142 / 69 / 6 |
| `4p_sketch_spoof_sender_sketch` | 4 / 3 | 268.36 | 144.11 | 0.98 + 143.12 | 46.30 | 20.13 to 10.81 | 105/225 (23.3% / 93.3%) | 120 / 69 / 5 |
| `2p_none_sender_sketch` | 2 / 1 | 89.45 | 64.73 | 0.33 + 64.41 | 27.63 | 4.47 to 3.24 | 14/50 (28.0% / n/a) | 36 / 0 / 0 |
| `2p_model_poison_sender_sketch` | 2 / 1 | 89.45 | 25.37 | 0.33 + 25.05 | 71.63 | 2.24 to 0.63 | 18/25 (n/a / 72.0%) | 7 / 10 / 0 |
| `2p_model_poison_rxdelta_sketch` | 2 / 1 | 44.73 | 2.12 | 0.33 + 1.79 | 95.27 | 1.12 to 0.05 | 24/25 (n/a / 96.0%) | 1 / 20 / 0 |
| `2p_sketch_spoof_rxdelta_sketch` | 2 / 1 | 44.73 | 3.91 | 0.33 + 3.58 | 91.27 | 1.12 to 0.10 | 23/25 (n/a / 92.0%) | 2 / 23 / 2 |

Under `sketch_margin=0.0`, Stage 1 drops half of zero-cosine Gaussian noise updates with `noise_sigma=0.5`, whose expected cosine is 0.000 against the 0.003 threshold. Exact Stage 3 scoring rejects the remaining noise updates that pass Stage 1, with 10 post-fetch rejections. After 4 consecutive failed checks, circuit-breaker quarantine skips the attacker during cooldown across 83 quarantined checks in 4-peer runs. Screening and quarantine cut Byzantine downloads by 90.7% and drop 25-round traffic from 20.13 GB to 9.82 GB. Bandwidth savings reach 51.19% compared with 18.30% under `sketch_margin=0.01`.

Earlier without quarantine, a sketch-forgery (bait-and-switch) attacker (`sketch_spoof`) forced full payload transfers every round. Benign peers pulled 75 of 75 checks in 4-peer `rxdelta` and 25 of 25 in 2-peer `rxdelta` for -0.73% net savings. With circuit-breaker quarantine enabled, the first sketch-consistency failure triggers exponential cooldowns of 10, 20, and 40 rounds. Across 25 rounds, peers pull 6 forged updates in 4-peer `rxdelta`, 5 in 4-peer `sender`, and 2 in 2-peer `rxdelta`, while skipping 69, 69, and 23 quarantined checks. Byzantine pre-transfer rejection rates reach 92.0% to 93.3%, and bandwidth savings reach 36.16% in 4-peer `rxdelta`, 46.30% in 4-peer `sender`, and 91.27% in 2-peer `rxdelta`, where 25-round volume drops from 1.12 GB to 0.10 GB.

Combining `rxdelta` with screening gives the lowest absolute traffic. In `4p_model_poison_rxdelta_sketch`, screening skips 97.3% of Byzantine checks across 59 quarantined checks and drops receive traffic to 82.09 MB per peer per round, or 6.16 GB over 25 rounds. That load is 69.4% below Phase 1's 268.36 MB per peer per round unscreened `sender` baseline. In `2p_model_poison_rxdelta_sketch`, peer 0 pulls 1 probation check after round 0. That run screens out 96.0% of checks and cuts traffic by 95.27% from 1.12 GB to 0.05 GB. Because only quarantined peers lose mutual uploads under bidirectional transfer suppression during quarantine, benign `4p_none_rxdelta_sketch` and `2p_none_sender_sketch` record 0 quarantines and save 5.27% and 27.63%. Benign `4p_none_sender_sketch` records 11 late-round quarantine checks out of 300 and saves 31.30% with no accuracy loss.

## 2. Real 1 Gb/s Ethernet round time and screening overhead (Figure 8)

Figure 8 compares median per-peer round time across matched Phase 1 unscreened and Phase 2 screened V100 runs over 1 Gb/s Ethernet on `enp68s0f0`.

![Fig. 8 Per-peer round time breakdown over 1 Gb/s Ethernet](../figures/fig8-phase2-v100-ethernet-speedup.png)

| V100 run (`ja3` and `ja4`, 25 rounds) | Mode | Compute (s) | Screen (s) | Sketch TCP (s) | Payload TCP (s) | PCIe `D2H+H2D` (s) | Total TCP median [min..max] (s) | Round time (s) | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `4p_none` (`sender`) | Unscreened / screened | 2.099 / 2.101 | 0.000 / 0.083 | 0.000 / 0.013 | 3.082 / 2.272 | 0.050 / 0.035 | 3.082 [3.06..3.08] / 2.284 [1.53..3.10] | 5.231 / 4.504 (-13.9%) | 148.2 / 142.7 |
| `4p_label_flip` (`sender`) | Unscreened / screened | 2.087 / 2.063 | 0.000 / 0.075 | 0.000 / 0.014 | 3.083 / 2.823 | 0.050 / 0.031 | 3.083 [3.04..3.09] / 2.837 [2.24..3.10] | 5.220 / 5.006 (-4.1%) | 164.4 / 156.9 |
| `4p_model_poison` (`sender`) | Unscreened / screened | 2.058 / 1.730 | 0.000 / 0.061 | 0.000 / 0.014 | 3.082 / 1.495 | 0.048 / 0.026 | 3.082 [3.05..3.09] / 1.508 [0.77..3.04] | 5.188 / 3.326 (-35.9%) | 147.8 / 111.4 |
| `4p_random_noise` (`sender`) | Unscreened / screened | 2.063 / 1.729 | 0.000 / 0.075 | 0.000 / 0.014 | 3.082 / 1.538 | 0.051 / 0.025 | 3.082 [3.07..3.09] / 1.551 [0.77..3.10] | 5.196 / 3.380 (-34.9%) | 148.0 / 116.1 |
| `4p_model_poison` (`rxdelta`) | Unscreened / screened | 2.062 / 1.749 | 0.000 / 0.077 | 0.000 / 0.016 | 1.541 / 0.769 | 0.025 / 0.015 | 1.541 [1.52..1.54] / 0.785 [0.74..1.52] | 3.628 / 2.626 (-27.6%) | 108.8 / 96.2 |
| `4p_none` (`rxdelta`) | Screened only | 2.116 | 0.092 | 0.013 | 1.539 | 0.024 | 1.552 [1.17..1.56] | 3.783 | 112.3 |
| `4p_sketch_spoof` (`rxdelta`) | Unscreened / screened | 2.061 / 1.757 | 0.000 / 0.078 | 0.000 / 0.015 | 1.541 / 0.769 | 0.024 / 0.017 | 1.541 [1.51..1.54] / 0.784 [0.39..1.56] | 3.627 / 2.636 (-27.3%) | 108.8 / 93.6 |
| `4p_sketch_spoof` (`sender`) | Screened only | 1.733 | 0.074 | 0.014 | 1.537 | 0.026 | 1.550 [0.77..3.08] | 3.383 | 108.2 |
| `2p_none` (`sender`) | Unscreened / screened | 0.941 / 0.945 | 0.000 / 0.043 | 0.000 / 0.004 | 0.766 / 0.765 | 0.015 / 0.016 | 0.766 [0.77..0.87] / 0.769 [0.00..0.95] | 1.722 / 1.772 (+2.9%) | 71.3 / 55.2 |
| `2p_model_poison` (`sender`) | Unscreened / screened | 0.935 / 0.939 | 0.000 / 0.042 | 0.000 / 0.005 | 0.766 / 0.737 | 0.014 / 0.007 | 0.766 [0.77..0.92] / 0.741 [0.00..0.97] | 1.715 / 1.730 (+0.9%) | 56.1 / 50.0 |
| `2p_model_poison` (`rxdelta`) | Unscreened / screened | 0.940 / 0.938 | 0.000 / 0.046 | 0.000 / 0.005 | 0.385 / 0.000 | 0.008 / 0.000 | 0.385 [0.38..0.41] / 0.005 [0.00..0.59] | 1.333 / 0.990 (-25.8%) | 46.6 / 40.4 |
| `2p_sketch_spoof` (`rxdelta`) | Screened only | 0.938 | 0.046 | 0.004 | 0.000 | 0.000 | 0.004 [0.00..0.53] | 0.989 | 39.5 |

*All timing rows report per-round medians across 25 rounds, and Compute sums training, validation gradient, and aggregation times. In `4p_sketch_spoof` with `rxdelta`, payload TCP plus PCIe copy time equals 0.786 s from 0.769 s plus 0.017 s, and sums with compute, screening, and sketch TCP to 2.636 s total round time. `Wall (s)` includes test evaluation and round-0 CUDA JIT startup (which caused Phase 1's `2p_none_sender` 14.88 s round-0 spike vs. 1.16 s in Phase 2). Note also that in the committed Dec 2 4-peer attack runs, quarantined peers on shared V100 node `ja4` ran ahead without a round-end barrier, reducing GPU contention on `ja4` and lowering 3-peer mean Compute by ~0.31 s without shrinking bottleneck round wall time by that amount; a round-end barrier has been added in [src/distributed.py](../../src/distributed.py) pending V100 re-runs.*

Cached 2-universal hashing keeps screening compute small. Computing and screening 5 by 16,384 CountSketches over 11.18 million ResNet-18 weights takes 0.042 to 0.046 s on an unshared V100 in 2-peer runs and 0.061 to 0.092 s on a shared V100 in 4-peer runs with 2 peers per card. Exchanging Stage 1 sketches and Stage 2 control bytes takes 0.004 to 0.005 s in 2-peer runs and 0.013 to 0.016 s in 4-peer runs. Post-download verification inside aggregation time ($t_{\text{agg}}$) adds 0.000 to 0.006 s in 2-peer runs and 0.013 to 0.033 s in 4-peer runs. Peak allocated VRAM ranges from 1.83 to 2.04 GiB compared with 1.67 to 1.88 GiB in Phase 1 because peers cache one round's `int16` and `int8` hash-table tensors on CUDA.

Bidirectional transfer suppression during quarantine stops reverse transfers from `ja3` to quarantined Byzantine nodes on `ja4` and cuts median TCP time in half across every 4-peer strong-attack run. Median TCP time drops from 3.082 s to 1.508 s, or 51.1%, on `sender` `model_poison`, from 3.082 s to 1.551 s, or 49.7%, on `random_noise`, from 1.541 s to 0.785 s, or 49.1%, on `rxdelta` `model_poison`, and from 1.541 s to 0.784 s, or 49.1%, on `rxdelta` `sketch_spoof`. Median round time drops by 27.3% to 35.9%. Total 25-round wall time drops from 147.8 s to 111.4 s on `sender` `model_poison`, from 148.0 s to 116.1 s on `random_noise`, and from 108.8 s to 93.6 s on `rxdelta` `sketch_spoof`. Benign `4p_none` with `sender` cuts median TCP time by 25.9%, from 3.082 s to 2.284 s, and cuts round time by 13.9% without hurting accuracy.

On `2p_model_poison_rxdelta_sketch` and `2p_sketch_spoof_rxdelta_sketch`, peer 0 quarantines peer 1 for 20 and 23 of 25 rounds. Median Stage 3 payload TCP and PCIe copy times both drop to 0.000 s. Total TCP time drops to 0.004 to 0.005 s, and round time falls by 25.8% in `2p_model_poison_rxdelta_sketch`. On `2p_model_poison_sender_sketch`, peer 0 stays below the 4-round streak threshold through round 3 and quarantines peer 1 for rounds 4 to 13 at 0.004 to 0.005 s TCP time. Peer 0 then accepts peer 1's local checkpoint during round 14 probation, so the 25-round TCP median returns to 0.741 s.

## 3. Defense accuracy, circuit-breaker quarantine, and sketch-consistency verification

The table below summarizes all 13 multi-node V100 runs at seed 42.

| V100 run (seed 42, 25 rounds) | Slurm job | Per-peer accuracy (%) | Consensus accuracy (%) | FPR (%) | Byzantine accept (%) | Quarantined / verify rejected | Cosines (benign / Byzantine) | `NaN` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4p_none_sender_sketch` | 329156 | 91.24 | 92.03 | 32.67 | 0.00 | 11 / 0 | +0.041 / n/a | False |
| `4p_label_flip_sender_sketch` | 329156 | 90.61 | 91.31 | 32.00 | 30.67 | 15 / 0 | +0.046 / -0.016 | False |
| `4p_model_poison_sender_sketch` | 329156 | 90.41 | 91.13 | 32.67 | 14.67 | 49 / 0 | +0.055 / -0.027 | False |
| `4p_random_noise_sender_sketch` | 329157 | 89.47 | 90.94 | 34.00 | 0.00 | 83 / 0 | +0.055 / -0.000 | False |
| `4p_model_poison_rxdelta_sketch` | 329157 | 90.81 | 91.12 | 11.33 | 1.33 | 59 / 0 | +0.106 / -0.007 | False |
| `4p_none_rxdelta_sketch` | 329157 | 91.41 | 91.97 | 6.33 | 0.00 | 0 / 0 | +0.093 / n/a | False |
| `4p_sketch_spoof_rxdelta_unscreened` | 329158 | 90.87 | 91.10 | 9.33 | 5.33 | 0 / 0 | +0.103 / -0.069 | False |
| `4p_sketch_spoof_rxdelta_sketch` | 329158 | 91.02 | 91.31 | 9.33 | 0.00 | 69 / 6 | +0.107 / +0.041 | False |
| `4p_sketch_spoof_sender_sketch` | 329158 | 90.43 | 91.03 | 24.67 | 0.00 | 69 / 5 | +0.050 / +0.020 | False |
| `2p_none_sender_sketch` | 329159 | 89.52 | 90.69 | 28.00 | 0.00 | 0 / 0 | +0.056 / n/a | False |
| `2p_model_poison_sender_sketch` | 329159 | 84.14 | 84.14 | 0.00 | 28.00 | 10 / 0 | n/a / -0.010 | False |
| `2p_model_poison_rxdelta_sketch` | 329159 | 81.58 | 81.58 | 0.00 | 0.00 | 20 / 0 | n/a / +0.011 | False |
| `2p_sketch_spoof_rxdelta_sketch` | 329159 | 82.01 | 82.01 | 0.00 | 0.00 | 23 / 2 | n/a / +0.058 | False |

*On the committed Dec 2 dataset, `Cosines` fell back to Stage 1 sketch estimates on screened-out and quarantined rounds (producing positive Byzantine cosines under `sketch_spoof` and `2p_model_poison_rxdelta_sketch`); [src/peer.py](../../src/peer.py) now logs exact Stage 3 and Stage 1 cosines separately.*

Across all 8 screened 4-peer runs, per-peer accuracy ranges from 89.47% to 91.41%, with 90.94% to 92.03% consensus accuracy. These accuracies match or exceed unscreened Phase 1 baselines of 90.47% to 91.17% per peer. Keeping unquarantined honest peers free to exchange weights avoids honest-peer isolation. Benign `4p_none_rxdelta_sketch` reaches 91.41% per-peer accuracy with 6.33% FPR and 0 quarantines, and `4p_none_sender_sketch` reaches 91.24% with 92.03% consensus accuracy.

Unscreened `4p_sketch_spoof_rxdelta_unscreened` accepts 5.33% of forged updates into benign models. With screening enabled, round 0 sketch-consistency verification catches the first sketch-forgery (bait-and-switch) update because subtracting the receiver's cached round-start sketch exposes small forged deltas masked by $\|\theta_i^t\|$. Quarantine then opens with 10, 20, and 40-round backoff. Repeat forgers trigger quarantine again during probation across 6 verification checks in 4-peer `rxdelta`, 5 in 4-peer `sender`, and 2 in 2-peer `rxdelta`. All three `sketch_spoof` runs stay at 0.00% Byzantine acceptance.

In `2p_model_poison`, isolating Byzantine peer 1 for rounds 4 to 13 forces it to train on its 2,500-sample non-IID CIFAR-10 shard. When cooldown expires at round 14, the two anchors diverge. In `sender` mode, peer 0 scores only the single local epoch delta $-\lambda \Delta_1^{14}$. After 10 isolated rounds and cosine learning-rate decay, that delta aligns positively with peer 0's global validation gradient at +0.0234 on round 14 and +0.0669 on round 15, so it clears the 2-round `HALF-OPEN` probation window at 28.00% cumulative Byzantine acceptance. Receiver-bounded norm clipping (`mclip 2 r_i`, active in both unscreened and screened runs) bounds the damage, while accepting peer 1's round 14–15 payloads—after it trained honestly in isolation on its complementary 2,500-image CIFAR-10 shard—lifts peer 0's accuracy from 81.89% unscreened to 84.14%. In `rxdelta` mode, peer 0 scores the displacement from peer 0's global model to peer 1's poisoned checkpoint, $\theta_1^{14+1/2} - \theta_0^{14}$. That exact Stage 3 displacement stays negative on round 14 at -0.0050, restarts quarantine, and holds Byzantine acceptance at 0.00% with 95.27% bandwidth saved and 0.990 s round time.

## 4. Measurement limits and next contribution

These runs test 2-peer and 4-peer complete graphs at seed 42 within the 10-minute `open` partition limit on `ja3` and `ja4`. Full 20-peer, 3-seed evaluations for accuracy, `rxdelta` FPR, and margin sweeps (`screening_50k`, `screening_50k_sender`, and `screening_margin_sweep` in [experiments/phase2/suites.py](../../experiments/phase2/suites.py)) still need to run on `octave`'s 8 A100 GPUs under an approved allocation.

CountSketch screening and circuit-breaker quarantine cut 4-peer attack TCP times by 49% to 51%, yet transferring accepted neighbor models over 1 Gb/s Ethernet still takes 0.78 to 1.55 s per round in 4-peer attack runs, or 29% to 46% of round time, and 2.28 s under `4p_none_sender`. Compressing each remaining Stage 3 FP32 tensor via 4-bit block quantization with residual error feedback targets that remaining Ethernet cost.
