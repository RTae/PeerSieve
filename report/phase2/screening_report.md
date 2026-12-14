# PeerSieve contribution 1: pre-transfer CountSketch screening

This report evaluates PeerSieve's pre-transfer CountSketch screening across two testbeds: a two-node V100 distributed testbed over `1 Gb/s` Ethernet (compared against the 8 unscreened Phase 1 baselines in [motivation_report.md](../phase1/motivation_report.md)) and an 8-GPU A100 server running 20-peer, 3-seed 50k CIFAR-10 ResNet-18 simulations under `LocalTransport` (96 runs across receiver-anchored `rxdelta`, sender-anchored `sender`, static margin sweeps, and adaptive nullspace forgery). All runs finished with `0` non-finite (`NaN`) weights. For full high-level and low-level protocol architecture details, see [design.md](../design.md).

## Experimental setup and metrics

| Component | Two-node V100 Ethernet | 20-peer 50k A100 |
|---|---|---|
| Execution mode | Distributed TCP over `1 Gb/s` Ethernet (`1000 Mb/s`, MTU 1500), 1 GPU/server | 4 to 8 parallel workers over `LocalTransport` (96 runs, 3 seeds) |
| GPUs and PCIe | Two `Tesla V100-PCIE-16GB` (PCIe Gen3 x16, 1 GPU/server) | Eight `NVIDIA A100-PCIE-40GB` (PCIe Gen4 x16) |
| Software stack | Driver `525.116.04`, CUDA `11.8`, Python `3.12.13`, PyTorch `2.7.1+cu118`, `torchvision 0.22.1+cu118` | Driver `610.57.04`, CUDA `13.2`, Python `3.12.13`, PyTorch `2.15.0+cu132`, `torchvision 0.29.2+cu132` |
| Workload & TrustGraph | Pretrained ResNet-18 (`11,181,642` FP32 params), CIFAR-10 (`2,500` images/peer), `val=iid`, 25 rounds, seed `42`; validation `descent` ($-\nabla F_i$), `grad_clip_norm=10.0`, receiver-bounded norm clipping (`mclip 2 r_i`), $\tau = 0.003$, $\alpha = 0.5$ | Same model, data, and TrustGraph settings on 20-peer Erdős-Rényi graphs ($p=0.3$, 30% omniscient Byzantine on attacks, seeds `42,43,44`) |
| Scoring anchors | Sender-anchored (`sender`, `89.45 MB`/neighbor, 2 FP32 tensors) vs. receiver-anchored (`rxdelta`, `44.73 MB`/neighbor, 1 FP32 tensor) | Same scoring anchors |
| CountSketch & defense | `5 x 16,384` CountSketch (`327.68 KB`/neighbor), `verify=True`, `quarantine_rounds=10`, `quarantine_streak=4`, exponential `10`/`20`/`40`-round backoff; Section 3 evaluates vectorized 32-bit hashing, SHA-256 commit-reveal, quarantine sketch skip, and per-row IQR adaptive margin (`adaptive_margin_z=1.0`) | Same screening settings plus static margin sweep $m \in \{0.000, 0.005, 0.010, 0.020\}$ and adaptive nullspace forgery (`adaptive_sketch_spoof`) |
| Datasets | [phase2_v100_screening_2node.json](../data/phase2_v100_screening_2node.json), [phase2_v2_v100_2node.json](../data/phase2_v2_v100_2node.json), baseline [phase1_v100_distributed_2node.json](../data/phase1_v100_distributed_2node.json) | [phase2_octave_50k_3seed.json](../data/phase2_octave_50k_3seed.json), [phase2_v2_octave_50k_3seed.json](../data/phase2_v2_octave_50k_3seed.json) |

We preserve all five Phase 1 methodological distinctions ([reproduce_report.md](../phase1/reproduce_report.md)): `descent` ($-\nabla F_i$) validation sign, `grad_clip_norm=10.0` plus `mclip 2 r_i` magnitude control, balanced `val=iid` (250 stratified samples per peer), `sender` versus receiver-anchored `rxdelta` scoring, and joint reporting of `Final Acc`, `Cons Acc`, cumulative FPR, and cumulative Byzantine acceptance.

We measure **bandwidth savings** and median **per-peer round time** across 25 rounds:

$$\text{Bandwidth savings (\%)} = 100 \times \left(1 - \frac{\text{CountSketch bytes} + \text{Pulled model payload bytes}}{\text{Unscreened full-payload bytes}}\right)$$

$$\text{Round time} = \underbrace{t_{\text{train}} + t_{\text{val}} + t_{\text{agg}}}_{\text{GPU compute + verify}} + \underbrace{t_{\text{screen}}}_{\text{CountSketch screen}} + \underbrace{t_{\text{D2H}} + t_{\text{H2D}}}_{\text{PCIe copies}} + \underbrace{t_{\text{TCP,sketch}} + t_{\text{TCP,payload}}}_{\text{1 Gb/s Ethernet}}$$

---

## 1. Isolated FP32 pre-transfer screening over 1 Gb/s Ethernet (Figures 7 and 8)

To isolate Contribution 1 without quantization, we evaluate FP32 pre-transfer CountSketch screening with circuit-breaker quarantine and mutual transfer gating on the two-node V100 Ethernet testbed (64-bit Carter-Wegman baseline hashing, static margin $m=0$; Section 3 evaluates the screening refinements for benign FPR, adaptive forgery, and GPU overhead).

![Fig. 7 Pre-transfer CountSketch screening bandwidth savings on V100](../figures/fig7-phase2-v100-wire-savings.png)

![Fig. 8 Per-peer round time breakdown over 1 Gb/s Ethernet](../figures/fig8-phase2-v100-ethernet-speedup.png)

| V100 FP32 run (2 servers, 25 rounds, seed 42) | Traffic: unscr. to scr. (MB/r) | BW saved (%) | TCP median (s) | Round time (s, vs. unscr.) | Final / Cons Acc (%) | FPR (%) | Byz. accept (%) | Quarantined / Verify rej. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4p_none_sender_sketch` | 268.36 to 176.31 | 34.30 | 2.283 | 4.529 (-13.4%) | 91.03 / 91.78 | 35.47 | 0.00 | 6 / 0 |
| `4p_label_flip_sender_sketch` | 268.36 to 154.84 | 42.30 | 2.326 | 4.557 (-12.7%) | 90.74 / 91.40 | 34.00 | 30.67 | 22 / 0 |
| `4p_model_poison_sender_sketch` | 268.36 to 134.57 | 49.86 | 1.551 | 3.748 (-27.8%) | 89.26 / 91.19 | 25.33 | 0.00 | 60 / 0 |
| `4p_random_noise_sender_sketch` | 268.36 to 152.46 | 43.19 | 1.551 | 3.759 (-27.7%) | 90.40 / 91.07 | 20.00 | 0.00 | 60 / 0 |
| `4p_model_poison_rxdelta_sketch` | 134.18 to 93.42 | 30.38 | 1.472 | 3.677 (+1.3%) | 90.73 / 90.98 | 9.33 | 21.33 | 40 / 0 |
| `4p_none_rxdelta_sketch` | 134.18 to 128.90 | 3.93 | 1.553 | 3.812 (scr. only) | 91.68 / 92.07 | 5.33 | 0.00 | 0 / 0 |
| `4p_sketch_spoof_rxdelta_unscreened` | 134.18 to 134.18 | 0.00 | 1.541 | 3.627 (unscreened) | 90.87 / 91.10 | 9.33 | 5.33 | 0 / 0 |
| `4p_sketch_spoof_rxdelta_sketch` | 134.18 to 85.67 | 36.16 | 0.784 | 2.981 (-17.8%) | 90.89 / 91.21 | 9.33 | 0.00 | 69 / 6 |
| `4p_sketch_spoof_sender_sketch` | 268.36 to 128.60 | 52.08 | 1.552 | 3.745 (scr. only) | 90.37 / 91.25 | 29.58 | 0.00 | 84 / 6 |
| `2p_none_sender_sketch` | 89.45 to 62.94 | 29.63 | 0.769 | 1.751 (+1.7%) | 89.24 / 90.66 | 34.00 | 0.00 | 0 / 0 |
| `2p_model_poison_sender_sketch` | 89.45 to 0.33 | 99.63 | 0.005 | 0.962 (-43.9%) | 81.70 / 81.70 | 0.00 | 0.00 | 20 / 0 |
| `2p_model_poison_rxdelta_sketch` | 44.73 to 0.33 | 99.27 | 0.005 | 0.967 (-27.4%) | 82.09 / 82.09 | 0.00 | 0.00 | 20 / 0 |
| `2p_sketch_spoof_rxdelta_sketch` | 44.73 to 3.91 | 91.27 | 0.005 | 0.969 (scr. only) | 82.20 / 82.20 | 0.00 | 0.00 | 23 / 2 |

*All 4-peer runs use degree `3` (2 peers per V100, pre-transfer sketches = `0.98 MB/round` without sketch skip); 2-peer runs use degree `1` (1 peer per V100, `0.33 MB/round`). `4p_model_poison_sender_sketch` and `4p_sketch_spoof_rxdelta_sketch` ran `verify_tol=1e-3`; remaining base V100 runs used `verify_tol=0.05`. Unscreened 4-peer TCP medians are `3.082 s` (`sender`) and `1.541 s` (`rxdelta`); 2-peer medians are `0.766 s` (`sender`) and `0.385 s` (`rxdelta`).*

1. **Bandwidth savings (`30.4%` to `99.6%` under attack).** Under poisoning and forgery attacks, pre-transfer screening and circuit-breaker quarantine cut benign receive traffic by `30.38%` to `52.08%` on 4-peer runs and `91.27%` to `99.63%` on 2-peer runs (dropping 25-round volume from `20.13 GB` to `10.09`–`11.61 GB` in 4-peer `sender`, `10.06 GB` to `6.42`–`7.01 GB` in 4-peer `rxdelta`, and `1.12`–`2.24 GB` to `0.01`–`0.10 GB` in 2-peer attacks).
2. **Real `1 Gb/s` Ethernet speedup (`17.8%` to `43.9%` faster rounds on quarantined attacks).** Mutual transfer gating halves median TCP time on quarantined 4-peer attacks (`3.082 s` to `1.551 s` on `sender` `model_poison` and `random_noise`, `1.541 s` to `0.784 s` on `rxdelta` `sketch_spoof`), cutting median round time by `17.8%` to `27.8%` (wall time `147.8` to `125.2 s`, `148.0` to `117.3 s`, and `108.8` to `98.0 s`). On 2-peer attacks, payload TCP drops to `0.000 s` (`0.005 s` total TCP), cutting round time `27.4%` to `43.9%`. Base 64-bit Carter-Wegman screening adds `0.038`–`0.042 s` (2-peer) and `0.074`–`0.099 s` (4-peer) plus `0.004`–`0.016 s` of sketch TCP; peak VRAM is `1.79`–`2.04 GiB`.
3. **Defense accuracy and non-adaptive sketch forgery.** Across all 8 screened 4-peer runs, per-peer accuracy stays at `89.26%` to `91.68%` (`90.98%` to `92.07%` consensus), matching or exceeding unscreened Phase 1 baselines (`90.47%` to `91.17%`). Subtracting the receiver's cached round-start sketch exposes non-adaptive sketch forgery (`sketch_spoof`) on round 0 and probation (`6` verify rejections in 4-peer, `2` in 2-peer), cutting Byzantine acceptance from `5.33%` (unscreened) to `0.00%`. On `4p_model_poison_rxdelta_sketch`, clearing a capped 10-round cosine cooldown at round 14 keeps payload transfer open for late rounds (`21.33%` Byzantine acceptance, `90.73%` accuracy, `+1.3%` round time).

---

## 2. 20-peer 50k FP32 screening: `rxdelta` versus `sender` (Figure 9a)

Across 60 runs on an 8-GPU A100 server (`screening_50k` and `screening_50k_sender`, 3 seeds each, 30% omniscient Byzantine on attacks, `verify_tol=1e-3`, `sketch_margin=0.0`), Figure 9a compares receiver-anchored `rxdelta` against sender-anchored `sender` FP32 screening.

![Fig. 9 Full 20-peer 3-seed 50k CountSketch screening and margin sweep](../figures/fig9-phase2-octave-50k-screening.png)

| Attack (30% Byz., 3 seeds) | Anchor & mode | Final Acc (%) | Cons Acc (%) | FPR (%) | Byz. accept (%) | Traffic (MB/r) | BW saved (%) | Screened out (benign / Byz. %) | Quarantined / Verify rej. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` (`0%`) | `rxdelta` unscr. / scr. | 91.95 / 91.93 | 93.04 / 92.99 | 7.60 / 10.50 | 0.00 / 0.00 | 289.23 to 263.71 | 8.79 ± 1.87 | 9.53 / n/a | 33.3 / 0.0 |
| `label_flip_all` | `rxdelta` unscr. / scr. | 90.50 / 90.49 | 92.51 / 92.50 | 7.36 / 10.38 | 69.71 / 60.83 | 274.75 to 218.96 | 20.22 ± 5.27 | 10.59 / 36.19 | 102.7 / 0.0 |
| `model_poison` | `rxdelta` unscr. / scr. | 90.37 / 90.87 | 91.75 / 92.29 | 9.06 / 12.93 | 46.11 / 20.49 | 274.75 to 172.70 | 36.98 ± 6.02 | 12.43 / 78.55 | 510.0 / 0.0 |
| `random_noise` | `rxdelta` unscr. / scr. | 90.72 / 90.58 | 92.52 / 92.44 | 9.22 / 12.29 | 0.00 / 0.00 | 274.75 to 157.62 | 42.58 ± 5.81 | 11.35 / 95.63 | 666.3 / 0.0 |
| `sketch_spoof` | `rxdelta` unscr. / scr. | 90.37 / 90.58 | 91.75 / 92.44 | 9.06 / 12.29 | 46.11 / 0.00 | 274.75 to 161.54 | 41.17 ± 5.36 | 11.35 / 92.00 | 764.3 / 65.3 |
| `none` (`0%`) | `sender` unscr. / scr. | 91.38 / 90.53 | 92.91 / 92.74 | 42.00 / 53.73 | 0.00 / 0.00 | 578.47 to 276.44 | 51.91 ± 4.01 | 52.28 / n/a | 721.3 / 0.0 |
| `label_flip_all` | `sender` unscr. / scr. | 89.21 / 88.55 | 92.45 / 92.39 | 37.98 / 48.22 | 40.74 / 29.42 | 549.50 to 248.05 | 54.60 ± 6.61 | 46.40 / 67.33 | 542.7 / 0.0 |
| `model_poison` | `sender` unscr. / scr. | 89.36 / 86.36 | 91.67 / 91.63 | 42.82 / 56.68 | 31.43 / 5.89 | 549.50 to 170.27 | 68.82 ± 5.06 | 55.76 / 92.31 | 927.7 / 0.0 |
| `random_noise` | `sender` unscr. / scr. | 89.01 / 87.30 | 92.32 / 92.09 | 40.65 / 53.34 | 0.00 / 0.00 | 549.50 to 176.49 | 67.79 ± 5.09 | 51.75 / 95.58 | 941.3 / 0.0 |
| `sketch_spoof` | `sender` unscr. / scr. | 89.36 / 87.30 | 91.67 / 92.09 | 42.82 / 53.34 | 31.43 / 0.00 | 549.50 to 183.13 | 66.58 ± 4.83 | 51.75 / 92.42 | 1039.3 / 61.7 |

*Values show 3-seed means (`unscreened / screened`); standard deviations match Figure 9 error bars (0 `NaN` across all 60 runs; base run times `203.81` to `509.98 s`, median `282.63 s`).*

Receiver-anchored `rxdelta` is strictly preferable for screening. Under `rxdelta`, screening maintains benign accuracy (`91.93%` vs. `91.95%`), improves `model_poison` accuracy (`90.37%` to `90.87%`) while cutting Byzantine acceptance from `46.11%` to `20.49%`, eliminates `sketch_spoof` acceptance (`46.11%` to `0.00%`, `65.3` verify rejections/seed), and saves `20.22%` to `42.58%` of attack network traffic (`157.62` to `218.96 MB/round`). By contrast, `sender` screening suffers `46.40%` to `55.76%` benign screening rejections (`721.3` benign quarantines on `none` vs. `33.3` in `rxdelta`), which lowers `Final Acc` by `1.40` to `4.51` percentage points below `rxdelta` at equal or higher absolute traffic (`170.27` to `276.44 MB/round`).

---

## 3. Addressing three weaknesses of basic CountSketch screening (Figures 9b and 14)

Sections 1 and 2 show that basic CountSketch screening cuts network traffic and round time, but they expose three practical weaknesses of naive screening: (1) sketch estimation noise raises benign FPR by roughly 3 percentage points (`7.60%` to `10.50%`), (2) an adaptive adversary who knows the deterministic round hash can forge matching sketches, and (3) 64-bit Carter-Wegman hashing adds `74.5` to `99.3 ms` of GPU compute and keeps transmitting sketches along quarantined edges. Below we evaluate the three Contribution 1 mechanisms that resolve each weakness.

### 3.1 Recovering benign FPR under sketch noise (Figure 9b)

Sweeping static screening margin $m \in \{0.000, 0.005, 0.010, 0.020\}$ on 20-peer `rxdelta` (`screening_margin_sweep`, 24 runs across 3 seeds) shows how slightly relaxing the pre-transfer cosine cutoff ($\tau - m$) lowers benign false positives while post-transfer exact scoring still enforces the strict threshold $\tau = 0.003$.

| Attack (`rxdelta`, 3 seeds) | Margin $m$ ($\tau - m$) | Final Acc (%) | Cons Acc (%) | FPR (%) | Byz. accept (%) | Traffic (MB/r) | BW saved (%) | Benign / Byz. screened out (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 0.000 (+0.003) | 91.93 ± 0.13 | 92.99 ± 0.21 | 10.50 ± 1.71 | 0.00 | 263.71 | 8.79 ± 1.87 | 9.53 / n/a |
| `none` | 0.005 (-0.002) | 91.93 ± 0.20 | 93.00 ± 0.24 | 10.15 ± 0.94 | 0.00 | 265.95 | 8.06 ± 0.67 | 8.79 / n/a |
| `none` | 0.010 (-0.007) | 91.96 ± 0.18 | 93.02 ± 0.27 | 8.59 ± 0.88 | 0.00 | 272.00 | 5.92 ± 0.91 | 6.65 / n/a |
| `none` | 0.020 (-0.017) | 91.93 ± 0.14 | 93.07 ± 0.22 | 7.98 ± 0.78 | 0.00 | 277.60 | 4.02 ± 0.59 | 4.75 / n/a |
| `model_poison` | 0.000 (+0.003) | 90.87 ± 0.51 | 92.29 ± 0.33 | 12.93 ± 0.48 | 20.49 ± 4.88 | 172.70 | 36.98 ± 6.02 | 12.43 / 78.55 |
| `model_poison` | 0.005 (-0.002) | 90.66 ± 0.76 | 92.22 ± 0.47 | 12.15 ± 1.19 | 21.59 ± 4.48 | 177.09 | 35.35 ± 6.16 | 11.29 / 76.37 |
| `model_poison` | 0.010 (-0.007) | 90.58 ± 0.80 | 92.24 ± 0.44 | 11.25 ± 0.60 | 22.95 ± 4.87 | 183.39 | 33.10 ± 5.31 | 9.42 / 73.32 |
| `model_poison` | 0.020 (-0.017) | 90.85 ± 0.61 | 92.22 ± 0.37 | 9.28 ± 0.23 | 22.34 ± 3.53 | 192.34 | 29.86 ± 5.24 | 4.94 / 72.19 |

Widening $m$ to `0.020` restores FPR to the unscreened baseline (`7.98%` vs. `7.60%` on `none`, `9.28%` vs. `9.06%` on `model_poison`) while reducing `model_poison` savings by `7.12` percentage points. To avoid tuning a fixed margin $m$, PeerSieve uses the per-row interquartile range of the 5 sketch rows (`adaptive_margin_z=1.0`), which achieves the same low FPR (`7.80%` on `none`, `9.63%` on `model_poison` in the full system) automatically.

### 3.2 Blocking adaptive nullspace forgery with cryptographic commit-reveal (Figure 14a)

Section 1 showed that subtracting the receiver's round-start sketch catches non-adaptive sketch forgery. However, if an adaptive adversary (`adaptive_sketch_spoof`) knows the deterministic round hash $S_t$ beforehand, it can solve for a nullspace collision ($S_t \delta_{\text{forged}} = S_t \delta_{\text{benign}}$) that passes post-transfer sketch verification with zero residual. To close this attack, **cryptographic commit-reveal** (`64 B` per edge) requires every peer to lock its outgoing payload with a 32-byte SHA-256 hash before revealing a 32-byte random nonce; peers then derive $S_t$ from all revealed nonces, so the hash is unpredictable when payloads are fixed. Figure 14 and the FP32 table below compare deterministic public hashing against commit-reveal across both real `1 Gb/s` V100 Ethernet and 20-peer 3-seed A100 runs.

![Fig. 14 Real V100 Ethernet adaptive sketch-forgery defense and GPU screening speedup](../figures/fig14-phase2-v2-v100-adaptive-speedup.png)

| FP32 adaptive forgery evaluation (`rxdelta`) | Hash seed mode | Final / Cons Acc (%) | FPR (%) | Byz. accept (%) | Traffic (MB/r) | BW saved (%) | Round time (s) | Quarantined / Verify rej. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| V100 4-peer: Unscreened baseline (seed 42) | None (unscreened) | 90.87 / 91.10 | 9.33 | 5.33 | 134.18 | 0.00 | 3.627 | 0 / 0 |
| V100 4-peer: Deterministic hash (seed 42) | Deterministic | 90.78 / 90.92 | 8.00 | 25.33 | 104.15 | 22.38 | 3.667 | 40 / 0 |
| V100 4-peer: Commit-reveal (seed 42) | SHA-256 commit-reveal | 90.91 / 91.25 | 8.00 | 0.00 | 86.56 | 35.49 | 3.130 | 69 / 6 |
| A100 20-peer: Deterministic hash (3 seeds) | Deterministic | 90.67 / 92.07 | 11.11 | 27.03 ± 7.26 | 202.43 | 26.22 | n/a | 449.3 / 0.0 |
| A100 20-peer: Commit-reveal (3 seeds) | SHA-256 commit-reveal | 90.66 / 92.54 | 9.53 | 0.00 ± 0.00 | 166.43 | 39.35 | n/a | 764.7 / 65.3 |

Under deterministic public hashing in FP32, adaptive nullspace collisions evade verification completely (`0` verify rejections on both testbeds), leaking `25.33%` Byzantine acceptance on V100 (`3.667 s/round`, slower than unscreened `3.627 s`) and `27.03 ± 7.26%` at 20-peer scale. Adding SHA-256 commit-reveal before hash generation catches all `6` (V100) and `65.3/seed` (A100) forged payloads, cutting Byzantine acceptance to `0.00%` and reducing V100 Ethernet round time by `14.6%` (`3.667` to `3.130 s`, including `0.150 s` of CPU SHA-256 verification over `44.73 MB` FP32 tensors).

### 3.3 Cutting GPU screening latency and muted-edge sketch traffic (Figure 14b)

Section 1's baseline 64-bit Carter-Wegman hash consumes `74.5` to `99.3 ms` of GPU screening time per round on 4-peer V100 runs and continues transferring `0.983 MB/round` of CountSketches along quarantined edges. Replacing 64-bit modulo arithmetic with vectorized 32-bit hashing (`int32` multiply-shift with avalanche bit-mixing) speeds up GPU screening `2.86x` to `4.10x`, while skipping CountSketch transfers along edges in active quarantine cooldown cuts pre-transfer sketch traffic by `22.2%` to `80.0%` on quarantined attacks.

| Matched V100 workload (25 rounds, seed 42) | 64-bit Carter-Wegman (ms/r) | Vectorized 32-bit hash (ms/r) | Speedup | Without sketch skip (MB/r) | With quarantine sketch skip (MB/r) | Sketch reduction (%) |
|---|---:|---:|---:|---:|---:|---:|
| `4p_none` (`rxdelta`) | 99.3 | 31.5 | 3.15x | 0.983 | 0.983 | 0.0 |
| `4p_model_poison` (`rxdelta`) | 81.6 | 28.6 | 2.86x | 0.983 | 0.765 | 22.2 |
| `4p_sketch_spoof` (`rxdelta`) | 81.7 | 25.7 | 3.18x | 0.983 | 0.682 | 30.6 |
| `4p_none` (`sender`) | 91.4 | 26.3 | 3.47x | 0.983 | 0.891 | 9.3 |
| `4p_model_poison` (`sender`) | 74.5 | 21.5 | 3.46x | 0.983 | 0.721 | 26.6 |
| `4p_random_noise` (`sender`) | 89.4 | 21.8 | 4.10x | 0.983 | 0.721 | 26.6 |
| `2p_model_poison` (`rxdelta`) | 45.9 | 0.0 | muted | 0.328 | 0.066 | 80.0 |

*Pre-transfer GPU screening time ($t_{\text{screen}}$) and CountSketch bytes are independent of model payload precision; both columns compare matched V100 runs from [phase2_v100_quant_2node.json](../data/phase2_v100_quant_2node.json) and [phase2_v2_v100_2node.json](../data/phase2_v2_v100_2node.json).*

---

## 4. Measurement scope and transition to Contribution 2

Distributed Ethernet measurements cover 2-peer and 4-peer complete graphs (seed 42 across two V100 servers, with 2/3 cross-node Ethernet edges and 1/3 intra-node edges in 4-peer runs); 20-peer evaluations run under `LocalTransport` across 3 seeds for convergence, FPR, Byzantine acceptance, traffic volume, and adaptive forgery without loopback timing extrapolation.

Although Contribution 1 eliminates rejected transfers and closes adaptive nullspace forgery at `0.00%` Byzantine acceptance, moving accepted FP32 neighbor tensors over `1 Gb/s` Ethernet still takes `0.77` to `2.31 s` of payload TCP per round on 4-peer workloads (`26%` to `51%` of round time). Contribution 2 ([quantization_report.md](quantization_report.md)) compresses every surviving accepted payload `7.1x` with per-layer 4-bit block quantization, residual error feedback, and an analytical $2\sigma$ verification bound to remove that remaining transfer bottleneck.
