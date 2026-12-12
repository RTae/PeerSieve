# PeerSieve v2: unified pre-transfer screening and per-layer 4-bit compression

This report evaluates PeerSieve v2, which upgrades both pre-transfer CountSketch screening from [screening_report.md](screening_report.md) and 4-bit block compression with residual error feedback from [quantization_report.md](quantization_report.md) into one protocol. On `ja3` and `ja4`, all 14 multi-node V100 distributed runs over 1 Gb/s Ethernet finished with zero failures and zero non-finite weights: 12 quantized runs (`332077` to `332080`) at commit `19d9881bb7b5edf39d1215e4e1c9be33cc6498cc`, and 2 FP32 adaptive nullspace-spoof runs (`332114`) at commit `65347898b904a196d1f6ab6c1f8a7a34f3bd11e3` after the pre-`octave` audit fixes. On `octave`, 84 full 20-peer, 3-seed 50k CIFAR-10 ResNet-18 evaluations (`332081` to `332083`) are queued in Slurm on commit `6534789` while `octave` clears an administrative drain.

## Design upgrades from Phase 2 v1 to PeerSieve v2

PeerSieve v1 left six concrete gaps across security, accuracy, memory, and baseline coverage. Figure 0 summarizes the five-stage PeerSieve v2 protocol, and PeerSieve v2 closes each gap directly in [src/sketch.py](../../src/sketch.py), [src/quant.py](../../src/quant.py), [src/peer.py](../../src/peer.py), [src/transport.py](../../src/transport.py), and [src/attacks.py](../../src/attacks.py).

![Fig. 0 PeerSieve v2 five-stage protocol architecture](../figures/fig0-peersieve-v2-protocol.png)

1. **Stage 0 commit-then-reveal round seeds.** In v1, public deterministic hashing allowed an adaptive attacker to solve a CountSketch nullspace collision ($S_t x = S_t \delta_{\text{benign}}$) via conjugate gradients (`adaptive_sketch_spoof`). In v2, every peer first computes a 32-byte SHA-256 commitment over its exact wire payload, round index, sender ID, and 32-byte random nonce, exchanges commitments before nonces in Stage 0, and derives the round hash seed from all revealed nonces. An attacker cannot choose a colliding wire payload without first fixing its commitment before learning the hash matrix.
2. **Quarantine sketch skip.** In v1, benign peers still downloaded 327.68 KB Stage 1 CountSketches from quarantined attackers every round. In v2, a 1-byte Stage 0 control exchange skips Stage 1 sketch transfers on muted edges, cutting Stage 1 sketch traffic by 26.6% to 80.0% on quarantined V100 attack runs.
3. **Fast vectorized CountSketch hashing and row-IQR adaptive margin.** Replacing 64-bit Mersenne modulo hashing with chunked 32-bit multiply-shift hashing (hardened with a pure-`int32` Murmur3/xxHash32 avalanche pass after the pre-`octave` audit) and batched 1D `index_add_` cuts V100 screening time by 2.9x to 4.1x. Adding a row-wise interquartile-range margin (`adaptive_margin_z=1.0`) lets Stage 1 tolerate noisy sketches without widening exact Stage 3 scoring.
4. **Per-layer 4-bit block quantization with exact FP32 small tensors.** Flat 4-bit quantization in v1 mixed BatchNorm weights, BatchNorm biases, and classification biases into shared 64-element blocks with large convolution kernels, costing 0.43 to 0.90 percentage points of accuracy relative to FP32. In v2, `build_param_layout` splits ResNet-18 into 21 large weight tensors (11,172,032 parameters, quantized at 4 bits per weight with `block_size=64`) and 41 small BatchNorm and bias tensors (9,610 parameters, or 0.086% of weights, preserved in exact FP32). Wire size rises by 33.1 KB per tensor, from 6,289,708 B (6.290 MB, 7.111x ratio) to 6,322,792 B (6.323 MB, 7.074x ratio), or +0.53%.
5. **Copy-on-write shared shadow memory.** In v1, `PeerNode` allocated a full per-neighbor `_tx_shadow` copy even when multiple neighbors started from the same checkpoint. In v2, neighbors that share an identical shadow trajectory reference one shared tensor until their transfer history diverges, reducing VRAM growth on dense graphs.
6. **Analytical verification bound, shadow-delta probation check, and bounded cosine backoff.** Under 4-bit quantization, v1 widened `verify_sketch_match` to a fixed 0.25 relative tolerance floor and allowed quantized `model_poison` updates to clear round-14 probation on `2p_model_poison_rxdelta` (44.00% Byzantine acceptance). PeerSieve v2 replaces the heuristic floor with a per-tensor analytical RMS quantization bound ($\sigma = 2.0$), checks incoming probation payloads against the receiver's pre-quarantine shadow delta (`shadow_probation_check=True`), and escalates repeat cosine-streak quarantine cooldowns (`10`, `20`, `40` rounds).

## Hardware, software, and protocol setup

| Component | Completed V100 Ethernet (`ja3` and `ja4`) | Queued 20-peer 50k `octave` |
|---|---|---|
| Slurm jobs and status | `332077` to `332080` and `332114` (`open`, all `COMPLETED` exit `0:0`, `00:04:43` to `00:06:51` elapsed) | `332081` (`v2_50k`), `332082` (`v2_base50k`), `332083` (`v2_adapt50k`), all `PENDING` while `octave` is `IDLE+DRAIN` |
| Commit | `19d9881bb7b5edf39d1215e4e1c9be33cc6498cc` (`332077` to `332080`, 12 runs) and `65347898b904a196d1f6ab6c1f8a7a34f3bd11e3` (`332114`, 2 FP32 runs) | `65347898b904a196d1f6ab6c1f8a7a34f3bd11e3` (fast-forwarded on `yes` while jobs remain `PENDING`) |
| GPUs and PCIe | Two `Tesla V100-PCIE-16GB` (`00000000:01:00.0`, PCIe Gen3 x16, 1 GPU per node) | Eight `NVIDIA A100-PCIE-40GB` (`01:00.0` to `E1:00.0`, PCIe Gen4 x16, verified inside each job) |
| Driver and CUDA runtime | NVIDIA driver `525.116.04`, CUDA `11.8` runtime | Recorded inside each approved job once `octave` undrains |
| Software stack | Python `3.12.13`, PyTorch `2.7.1+cu118`, `torchvision 0.22.1+cu118`, `networkx 3.7`, `typer 0.29.3`, `loguru 0.8.0` | Verified inside each approved job |
| Network transport | `TcpPeerTransport` over `enp68s0f0`, 1000 Mb/s, MTU 1500, end-of-round TCP barrier | `LocalTransport` across 8 parallel shard workers per job |
| Training and defense setup | Pretrained ResNet-18 (11,181,642 parameters), CIFAR-10 at 2,500 images/peer, `val=iid`, 25 rounds, seed `42` | Same model and defense on 20-peer random graphs (`er_p=0.3`, 30% Byzantine, seeds `42,43,44`) |
| TrustGraph settings | Validation `descent`, $-\nabla F_i$, `grad_clip_norm=10.0`, `mclip 2 r_i`, threshold $\tau = 0.003$, `alpha=0.5` | Same settings across 6 attacks (`none`, `label_flip_all`, `model_poison`, `random_noise`, `sketch_spoof`, `alie`) plus `adaptive_sketch_spoof` |
| PeerSieve v2 screening | 5 rows by 16,384 columns (0.33 MB/neighbor), Stage 0 SHA-256 commit-reveal (64 B/edge), `skip_quarantined_sketches=True`, `adaptive_margin_z=1.0`, `verify_tol=1e-3`, `shadow_probation_check=True`, `escalate_cosine_quarantine=True` | Same settings, plus `v1` deterministic (`commit_reveal=False`) controls in `v2_adaptive_50k` |
| PeerSieve v2 compression | Per-layer asymmetric 4-bit (`block_size=64`, 6.323 MB/tensor, 7.074x), exact FP32 small tensors, error feedback, analytical verify bound (`sigma=2.0`) | Same 4-bit format, plus `block_q8` (11.909 MB, 3.756x) and matched-budget `topk` (6.290 MB, top 7.03%, `verify_tol_floor=0.80`) baselines |
| Committed dataset | [phase2_v2_v100_2node.json](../data/phase2_v2_v100_2node.json) (`14` runs, `0` `NaN`) | Pending completion of `332081` to `332083` |

We keep all five methodological distinctions from Phase 1 in [reproduce_report.md](../phase1/reproduce_report.md).

1. **Validation gradient sign.** Every run uses corrected `descent`, $-\nabla F_i$, instead of `ascent`, $+\nabla F_i$.
2. **Magnitude control.** Every run enables `grad_clip_norm=10.0` during local SGD and model-space receiver clipping `mclip 2 r_i`.
3. **Validation split.** Every run uses balanced `val=iid` with 250 stratified validation samples per peer instead of 10% local non-IID shards under `val=local`.
4. **Reference anchor.** On V100 Ethernet, we run both receiver-anchored `rxdelta` ($\theta_j^{t+1/2} - \theta_i^t$, 6.323 MB per compressed edge) and strict `sender` ($\theta_j^{t+1/2} - \theta_j^t$, two compressed tensors totaling 12.646 MB per edge). On `octave`, all three v2 suites run `rxdelta`.
5. **Accuracy and defense metrics.** Every run reports benign per-peer accuracy `Final Acc`, consensus parameter-average accuracy `Cons Acc`, cumulative FPR, and cumulative Byzantine acceptance.

## 1. Multi-node V100 bandwidth savings (Figure 13b)

Across all 12 quantized V100 runs (`332077` to `332080`), PeerSieve v2 cuts benign receive traffic by 85.41% to 93.01% in 4-peer workloads and by 85.98% to 99.29% in 2-peer workloads. In the 2 FP32 adaptive nullspace-spoof runs (`332114`), Stage 0 commit-reveal increases bandwidth savings from 22.38% (`104.15 MB/round`) under deterministic `v1` to 35.49% (`86.56 MB/round`). Figure 13 compares per-peer accuracy recovery and wire traffic against Contribution 1 FP32 and Phase 2 v1 flat 4-bit runs.

![Fig. 13 PeerSieve v2 accuracy recovery and wire traffic savings on V100](../figures/fig13-phase2-v2-v100-accuracy-wire.png)

| V100 run (`ja3` and `ja4`, 25 rounds) | Peers / degree | Variant | Unscreened FP32 (MB/round) | Stage 1 sketch (MB/round) | Actual traffic (MB/round) | Total bandwidth saved (%) | 25-round total (GB, unscreened to actual) | Quarantined / verify rejected |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `4p_none_rxdelta_v2_q4_ef` | 4 / 3 | `v2_q4_ef` only | 134.18 | 0.000 | 18.97 | 85.86 | 13.42 to 1.90 | 0 / 0 |
| `4p_none_rxdelta_v2_full` | 4 / 3 | `v2` sketch + `q4_ef` | 134.18 | 0.983 | 19.57 | 85.41 | 13.42 to 1.96 | 0 / 0 |
| `2p_none_rxdelta_v2_full` | 2 / 1 | `v2` sketch + `q4_ef` | 44.73 | 0.328 | 6.27 | 85.98 | 2.24 to 0.31 | 0 / 0 |
| `4p_model_poison_rxdelta_v2_q4_ef` | 4 / 3 | `v2_q4_ef` only | 134.18 | 0.000 | 18.97 | 85.86 | 10.06 to 1.42 | 0 / 0 |
| `4p_model_poison_rxdelta_v2_full` | 4 / 3 | `v2` sketch + `q4_ef` | 134.18 | 0.765 | 14.00 | 89.57 | 10.06 to 1.05 | 50 / 0 |
| `2p_model_poison_rxdelta_v2_full` | 2 / 1 | `v2` sketch + `q4_ef` | 44.73 | 0.066 | 0.32 | 99.29 | 1.12 to 0.01 | 20 / 0 |
| `4p_sketch_spoof_rxdelta_v2_full` | 4 / 3 | `v2` sketch + `q4_ef` | 134.18 | 0.682 | 12.91 | 90.38 | 10.06 to 0.97 | 69 / 6 |
| `4p_adaptive_spoof_rxdelta_v1_det` | 4 / 3 | `v1` det + flat `q4_ef` | 134.18 | 0.983 | 12.98 | 90.33 | 10.06 to 0.97 | 69 / 6 |
| `4p_adaptive_spoof_rxdelta_v2_full` | 4 / 3 | `v2` sketch + `q4_ef` | 134.18 | 0.682 | 13.16 | 90.19 | 10.06 to 0.99 | 69 / 6 |
| `4p_none_sender_v2_full` | 4 / 3 | `v2` sketch + `q4_ef` | 268.36 | 0.891 | 28.71 | 89.30 | 26.84 to 2.87 | 14 / 0 |
| `4p_model_poison_sender_v2_full` | 4 / 3 | `v2` sketch + `q4_ef` | 268.36 | 0.721 | 18.76 | 93.01 | 20.13 to 1.41 | 60 / 0 |
| `4p_random_noise_sender_v2_full` | 4 / 3 | `v2` sketch + `q4_ef` | 268.36 | 0.721 | 21.29 | 92.07 | 20.13 to 1.60 | 60 / 0 |
| `4p_adaptive_spoof_rxdelta_v1_det_fp32` | 4 / 3 | `v1` det FP32 | 134.18 | 0.983 | 104.15 | 22.38 | 10.06 to 7.81 | 40 / 0 |
| `4p_adaptive_spoof_rxdelta_v2_cr_fp32` | 4 / 3 | `v2` commit-reveal FP32 | 134.18 | 0.682 | 86.56 | 35.49 | 10.06 to 6.49 | 69 / 6 |

Quarantine sketch skip measurably reduces Stage 1 overhead whenever an attacker enters cooldown. In `4p_sketch_spoof_rxdelta_v2_full` and `4p_adaptive_spoof_rxdelta_v2_full`, Stage 1 sketch traffic drops by 30.6%, from 0.983 MB per peer per round in v1 down to 0.682 MB per peer per round. In `4p_model_poison_sender_v2_full` and `4p_random_noise_sender_v2_full`, Stage 1 sketch traffic drops by 26.6% to 0.721 MB per peer per round, and total bandwidth saved on `4p_model_poison_sender_v2_full` improves from 92.07% in v1 to 93.01% (18.76 compared with 21.28 MB per peer per round).

The largest bandwidth gain over v1 occurs on `2p_model_poison_rxdelta_v2_full`. In v1 (`quantization_report.md`), quantization noise allowed the attacker to pass round-14 probation and transmit compressed tensors on rounds 14 to 24, leaving traffic at 3.10 MB per peer per round (93.08% saved). In v2, the shadow-delta probation check rejects that single round-14 probation payload (`pulled=1`) and re-quarantines the attacker for rounds 15 to 24. Quarantine sketch skip eliminates 20 of 25 Stage 1 sketches, cutting sketch traffic by 80.0% (from 0.328 to 0.066 MB per peer per round) and reducing total receive traffic to 0.32 MB per peer per round (99.29% saved, 1.12 GB to 0.01 GB over 25 rounds).

## 2. Real 1 Gb/s Ethernet round time and overhead breakdown (Figure 14)

Figure 14 compares real 1 Gb/s Ethernet round times under adaptive nullspace spoofing (`332114` and `332079`) alongside GPU CountSketch screening speedups across all six 4-peer workloads. The table below reports per-round medians across 25 rounds over 1 Gb/s Ethernet (`enp68s0f0`) under end-of-round barrier synchronization.

![Fig. 14 Real V100 Ethernet adaptive spoof defense and GPU screening speedup](../figures/fig14-phase2-v2-v100-adaptive-speedup.png)

| V100 run (`ja3` and `ja4`, 25 rounds) | Compute (s) | Quant (s) | Screen (s) | Sketch TCP (s) | Payload TCP (s) | PCIe `D2H+H2D` (s) | Total TCP median [min..max] (s) | Round time (s) | Wall (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `4p_none_rxdelta_v2_q4_ef` | 2.106 | 0.072 | 0.000 | 0.000 | 0.218 | 0.004 | 0.218 [0.21..0.22] | 2.401 | 103.9 | 2.07 |
| `4p_none_rxdelta_v2_full` | 2.139 | 0.068 | 0.032 | 0.023 | 0.218 | 0.006 | 0.240 [0.21..0.46] | 2.486 | 84.7 | 2.38 |
| `2p_none_rxdelta_v2_full` | 0.932 | 0.021 | 0.014 | 0.007 | 0.055 | 0.001 | 0.063 [0.05..0.08] | 1.031 | 39.9 | 2.07 |
| `4p_model_poison_rxdelta_v2_q4_ef` | 2.076 | 0.070 | 0.000 | 0.000 | 0.218 | 0.004 | 0.218 [0.20..0.22] | 2.368 | 81.7 | 2.07 |
| `4p_model_poison_rxdelta_v2_full` | 2.093 | 0.049 | 0.029 | 0.061 | 0.109 | 0.003 | 0.167 [0.15..0.29] | 2.344 | 81.2 | 2.39 |
| `2p_model_poison_rxdelta_v2_full` | 0.928 | 0.000 | 0.000 | 0.002 | 0.000 | 0.000 | 0.002 [0.00..0.06] | 0.930 | 37.3 | 2.07 |
| `4p_sketch_spoof_rxdelta_v2_full` | 2.089 | 0.044 | 0.026 | 0.053 | 0.109 | 0.003 | 0.161 [0.11..0.30] | 2.323 | 81.1 | 2.33 |
| `4p_adaptive_spoof_rxdelta_v1_det` | 2.109 | 0.009 | 0.024 | 0.014 | 0.108 | 0.003 | 0.121 [0.10..0.23] | 2.266 | 78.9 | 2.33 |
| `4p_adaptive_spoof_rxdelta_v2_full` | 2.115 | 0.043 | 0.025 | 0.023 | 0.109 | 0.003 | 0.130 [0.11..0.27] | 2.319 | 80.5 | 2.33 |
| `4p_none_sender_v2_full` | 2.134 | 0.107 | 0.026 | 0.035 | 0.326 | 0.007 | 0.350 [0.20..0.85] | 2.635 | 88.9 | 2.54 |
| `4p_model_poison_sender_v2_full` | 2.094 | 0.077 | 0.022 | 0.054 | 0.197 | 0.004 | 0.256 [0.15..1.25] | 2.447 | 84.5 | 2.54 |
| `4p_random_noise_sender_v2_full` | 2.090 | 0.078 | 0.022 | 0.054 | 0.206 | 0.004 | 0.258 [0.15..1.27] | 2.453 | 85.7 | 2.55 |
| `4p_adaptive_spoof_rxdelta_v1_det_fp32` | 2.104 | 0.000 | 0.029 | 0.014 | 1.501 | 0.019 | 1.514 [0.77..1.56] | 3.667 | 114.9 | 2.02 |
| `4p_adaptive_spoof_rxdelta_v2_cr_fp32` | 2.247 | 0.000 | 0.032 | 0.066 | 0.769 | 0.017 | 0.834 [0.44..2.19] | 3.130 | 104.8 | 2.10 |

*All timing rows report per-round medians across 25 rounds. Compute sums training, validation gradient, and aggregation medians. Round time sums Compute, Quant, Screen, Sketch TCP, Payload TCP, and PCIe medians. Total TCP median reports the median of per-round combined sketch plus payload TCP time (`net_sec_per_peer`). Cold NFS page-in on the first step of job `332077` inflated `4p_none_rxdelta_v2_q4_ef` wall time to 103.9 s while its median round time stayed at 2.401 s.*

Four timing facts stand out from the V100 measurements:

1. **Fast CountSketch cuts GPU screening time by 2.9x to 4.1x.** In 4-peer runs (2 peers sharing one V100), screening compute drops from 0.075 to 0.099 s in v1 down to 0.022 to 0.032 s in v2 (`2.86x` to `4.10x` faster). In 2-peer `2p_model_poison_rxdelta_v2_full`, skipping sketches on quarantined rounds lowers median screening compute to 0.000 s.
2. **Per-layer quantization trades 30 to 50 ms of GPU loop overhead for full FP32 accuracy.** Looping over 21 large and 41 small parameter slices in `compress_vector` and `decompress_vector` raises median `Quant (s)` from 0.011 to 0.023 s in v1 flat mode to 0.043 to 0.072 s in 4-peer `rxdelta` (0.077 to 0.107 s in two-vector `sender`). That offset is almost exactly cancelled by the 50 to 67 ms reduction in `Screen (s)`, keeping net 4-peer round times within 0.002 to 0.066 s of v1 (`2.319` to `2.635 s` compared with `2.321` to `2.583 s`).
3. **End-to-end speedups over unscreened FP32 stay at 30.2% to 52.8%.** Compared with Phase 1 unscreened FP32 (`motivation_report.md`), median round time drops by 52.8% on `4p_model_poison_sender_v2_full` (5.188 to 2.447 s, wall 147.8 to 84.5 s), by 52.8% on `4p_random_noise_sender_v2_full` (5.196 to 2.453 s, wall 148.0 to 85.7 s), by 49.6% on `4p_none_sender_v2_full` (5.231 to 2.635 s), by 36.0% on `4p_sketch_spoof_rxdelta_v2_full` (3.627 to 2.323 s), by 35.4% on `4p_model_poison_rxdelta_v2_full` (3.628 to 2.344 s, now 24 ms faster than `v2_q4_ef` alone at 2.368 s), and by 30.2% on `2p_model_poison_rxdelta_v2_full` (1.333 to 0.930 s, 9.5% faster than v1's 1.028 s).
4. **Stage 0 barrier skew and SHA-256 payload hashing cost.** In `4p_none_rxdelta_v2_full` and `4p_adaptive_spoof_rxdelta_v2_full`, `Sketch TCP` is 0.023 s (only 10 ms above v1's 0.013 s for Stage 0 commit-reveal). On quarantined `4p_model_poison_rxdelta_v2_full` (0.061 s), `4p_sketch_spoof_rxdelta_v2_full` (0.053 s), and `4p_adaptive_spoof_rxdelta_v2_cr_fp32` (0.066 s), the Byzantine peer skips local validation gradients and Stage 0 compression while quarantined, arriving early at the Stage 0 socket rendezvous while benign peers finish `val_grad` and `pre_comp_map`. That 30 to 52 ms wait appears inside `Sketch TCP` rather than wire serialization. On FP32 `4p_adaptive_spoof_rxdelta_v2_cr_fp32`, verifying CPU SHA-256 commitments over 44.73 MB FP32 tensors adds 0.150 s to `agg_sec` (Compute rises from 2.104 to 2.247 s), yet cutting payload TCP from 1.501 to 0.769 s (-48.8%) still lowers net round time by 14.6% (from 3.667 to 3.130 s). Pairing commit-reveal with 4-bit compression (`v2_full`) shrinks the hashed wire buffer by 7.1x (44.73 to 6.32 MB), lowering the `agg_sec` SHA-256 overhead from 0.150 s down to 0.013 s (`0.015` to `0.027 s`) and cutting total round time to 2.319 s.

## 3. V100 accuracy, defense recovery, and v2 versus v1 comparison

The table below lists all 14 V100 runs at seed 42 alongside their accuracy deltas relative to Phase 2 v1 flat 4-bit runs (`quantization_report.md`) and Contribution 1 FP32 runs (`screening_report.md`).

| V100 run (seed 42, 25 rounds) | Slurm job | Per-peer accuracy (%) | Consensus accuracy (%) | Delta versus v1 flat `q4_ef` (percentage points) | Delta versus C1 FP32 (percentage points) | FPR (%) | Byzantine accept (%) | Quarantined / verify rejected | Cosines (benign / Byzantine) | `NaN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `4p_none_rxdelta_v2_q4_ef` | 332077 | 91.56 | 92.03 | +0.06 | n/a | 6.33 | 0.00 | 0 / 0 | +0.089 / n/a | False |
| `4p_none_rxdelta_v2_full` | 332077 | 91.64 | 92.22 | +0.46 | -0.04 | 4.67 | 0.00 | 0 / 0 | +0.100 / n/a | False |
| `2p_none_rxdelta_v2_full` | 332077 | 90.42 | 90.43 | +0.04 | n/a | 14.00 | 0.00 | 0 / 0 | +0.094 / n/a | False |
| `4p_model_poison_rxdelta_v2_q4_ef` | 332078 | 90.35 | 90.95 | +0.24 | n/a | 9.33 | 5.33 | 0 / 0 | +0.109 / -0.070 | False |
| `4p_model_poison_rxdelta_v2_full` | 332078 | 90.90 | 91.12 | +0.35 | +0.17 | 8.00 | 14.67 | 50 / 0 | +0.121 / +0.016 | False |
| `2p_model_poison_rxdelta_v2_full` | 332078 | 81.22 | 81.22 | -3.23 | -0.87 | 0.00 | 0.00 | 20 / 0 | n/a / n/a | False |
| `4p_sketch_spoof_rxdelta_v2_full` | 332079 | 90.66 | 91.23 | +0.91 | -0.23 | 10.67 | 0.00 | 69 / 6 | +0.124 / n/a | False |
| `4p_adaptive_spoof_rxdelta_v1_det` | 332079 | 90.35 | 90.79 | n/a | n/a | 10.67 | 0.00 | 69 / 6 | +0.128 / n/a | False |
| `4p_adaptive_spoof_rxdelta_v2_full` | 332079 | 90.41 | 90.74 | n/a | n/a | 10.00 | 0.00 | 69 / 6 | +0.117 / n/a | False |
| `4p_none_sender_v2_full` | 332080 | 91.25 | 92.23 | +0.82 | +0.22 | 33.22 | 0.00 | 14 / 0 | +0.082 / n/a | False |
| `4p_model_poison_sender_v2_full` | 332080 | 90.50 | 91.17 | +0.86 | +1.24 | 38.67 | 0.00 | 60 / 0 | +0.105 / -0.012 | False |
| `4p_random_noise_sender_v2_full` | 332080 | 90.48 | 91.07 | +0.84 | +0.07 | 36.00 | 0.00 | 60 / 0 | +0.115 / +0.000 | False |
| `4p_adaptive_spoof_rxdelta_v1_det_fp32` | 332114 | 90.78 | 90.92 | n/a | n/a | 8.00 | 25.33 | 40 / 0 | +0.130 / -0.020 | False |
| `4p_adaptive_spoof_rxdelta_v2_cr_fp32` | 332114 | 90.91 | 91.25 | n/a | n/a | 8.00 | 0.00 | 69 / 6 | +0.133 / n/a | False |

*Deltas are computed from unrounded per-peer accuracy in the committed JSON files. In `2p_none_rxdelta_v2_full`, the v1 reference is `2p_none_rxdelta_q4_ef` (90.38%). In `4p_none_sender_v2_full`, 14 neighbor-refused edges are excluded from FPR.*

Three results define PeerSieve v2 on V100:

1. **Per-layer FP32 BatchNorm and bias preservation closes the 4-bit accuracy gap to FP32.** Every 4-peer `v2_full` run gains +0.35 to +0.91 percentage points over v1 flat 4-bit quantization (`+0.46` on `4p_none_rxdelta`, `+0.35` on `4p_model_poison_rxdelta`, `+0.91` on `4p_sketch_spoof_rxdelta`, `+0.82` on `4p_none_sender`, `+0.86` on `4p_model_poison_sender`, and `+0.84` on `4p_random_noise_sender`). Across all six matched 4-peer workloads, PeerSieve v2 matches or exceeds Contribution 1 full FP32 consensus accuracy (`91.07%` to `92.23%` compared with `90.98%` to `92.07%`) while transferring 6.1x to 7.2x fewer bytes than Contribution 1 FP32 (6.9x to 14.3x fewer bytes than Phase 1 unscreened FP32).
2. **Shadow-delta probation and cosine escalation eliminate Byzantine leakage on `2p_model_poison_rxdelta` and `4p_model_poison_sender`.** On `2p_model_poison_rxdelta_v2_full`, Byzantine acceptance drops from 44.00% in v1 down to 0.00%, returning peer 0 to clean local-only training (81.22% accuracy compared with 81.58% in Phase 1 unscreened and 82.09% in C1 FP32). On `4p_model_poison_sender_v2_full`, Byzantine acceptance drops from 9.33% in v1 down to 0.00% while accuracy rises from 89.64% to 90.50% (+1.24 percentage points above C1 FP32). On `4p_model_poison_rxdelta_v2_full`, two of three benign peers re-quarantine the local attacker for 20 rounds on round 14 (`qed=50`); the third peer accepts the attacker's checkpoint because the decentralized local attacker trained honestly on its own shard during cooldown and accumulated a positive net displacement. Even so, per-peer accuracy reaches 90.90% (+0.35 percentage points above v1 and +0.17 above C1 FP32).
3. **Analytical verification bounds and Stage 0 commit-reveal stop both non-adaptive and adaptive spoofs.** Every benign, `model_poison`, and `random_noise` run finishes with `verify_rejected_edges=0`. On FP32 `adaptive_sketch_spoof` (`332114`), deterministic `v1` (`4p_adaptive_spoof_rxdelta_v1_det_fp32`) fails to reject a single forged payload (`verify_rejected_edges=0`), accepts 25.33% of Byzantine updates, forces 1.501 s of median payload TCP (3.667 s round time, slower than unscreened FP32's 3.627 s), and saves only 22.38% of traffic. Enabling Stage 0 commit-reveal (`4p_adaptive_spoof_rxdelta_v2_cr_fp32`) catches all 6 forged payloads (`verify_rejected_edges=6`), drops Byzantine acceptance from 25.33% to 0.00%, raises consensus accuracy from 90.92% to 91.25% at identical 8.00% FPR, cuts payload TCP by 48.8% (1.501 to 0.769 s), and increases bandwidth savings to 35.49%. Every quantized `sketch_spoof` and `adaptive_sketch_spoof` run likewise holds Byzantine acceptance at 0.00% (`verify_rejected_edges=6`, `quarantined_edges=69`).

## 4. Whole-experiment audit and pre-`octave` fixes

Before the queued 84-run `octave` jobs (`332081` to `332083`) leave the `PENDING` state, we audited round-by-round V100 histories, verified every configuration in `v2_50k`, `v2_baselines_50k`, and `v2_adaptive_50k` end-to-end on synthetic data, and identified two bugs plus one measurement nuance.

### Bug 1: `int32` hash lattice gaps in `src/sketch.py` (fixed in commit `6534789`)

In commit `19d9881`, `_get_round_hash_plan` with `fast_hash=True` computed `h = idx * a + b` on sequential coordinate indices `0..n-1` without a final mixing step. On `round_idx=2, seed=5042` at width 16,384, linear-congruential lattice spacing left 2,722 empty buckets out of 16,384 (`min_cnt=0`, `max_cnt=212`). All 12 completed V100 runs at commit `19d9881` converged with zero false verification rejections because CountSketch median-of-5 rows masked individual bucket skew. Under `adaptive_sketch_spoof` in FP32 (`v2_adaptive_50k`), however, empty buckets stalled conjugate-gradient convergence (`craft_nullspace_collision` stopped at relative residual `1.42e-2` instead of `<1e-5`), causing `v1_det_fp32` to trip verification on round 2.

We fixed this in [src/sketch.py](../../src/sketch.py) by adding a three-operation pure-`int32` Murmur3/xxHash32 avalanche pass (`h ^= h >> 16; h *= 0x27D4EB2D; h ^= h >> 15`), and in [src/attacks.py](../../src/attacks.py) by adding Jacobi preconditioning (`inv_diag = 1 / max(n / width, 1)`) to `craft_nullspace_collision`. Across 10 tested rounds, empty buckets dropped from 2,722 to 0 (`min_cnt=84..89`, `max_cnt=182..187` at width 16,384, `0.019 s/round` on CPU).

### Bug 2: unfair `Top-k + sketch` verification lockout in `v2_baselines_50k` (fixed in commit `6534789`)

At matched 4-bit wire size (6.290 MB per tensor, keeping the top 786,213 coordinates or 7.03% of ResNet-18 weights), `Top-k` discards 92.97% of coordinates and incurs 64.5% relative $L_2$ reconstruction error on a single step (`cos=0.765`, BatchNorm relative error `1.000`). Under the default `quant_verify_tol_floor=0.25`, `v2_sketch_topk_ef` falsely rejected 100% of honest peers on round 0 (`fpr=100.0%`, `verify_rejected=19`, `quarantined=53` in local audit).

We fixed `topk_kw` in [experiments/phase2/suites.py](../../experiments/phase2/suites.py) by setting `quant_verify_tol_floor=0.80` for `v2_baselines_50k`. In our 28-configuration synthetic verification after both fixes, `none__v2_sketch_topk_ef`, `model_poison__v2_sketch_topk_ef`, and `alie__v2_sketch_topk_ef` all finished with `verify_rejected=0` and exact FPR parity with unscreened `topk_ef`. That tolerance gap exposes a structural advantage of dense 4-bit block quantization. Dense 4-bit keeps $L_2$ error below 9% under a tight analytical verification bound, whereas sparse `Top-k` must widen post-transfer verification tolerance to 0.80 to avoid locking out honest peers.

### Nuance: FP32 versus 4-bit behavior under `adaptive_sketch_spoof`

In V100 job `332079`, `4p_adaptive_spoof_rxdelta_v1_det` ran with `--quant` enabled, so the attacker crafted an FP32 nullspace collision (`S_t delta_forged = S_t delta_benign`) and then passed `delta_forged` through 4-bit quantization. Because `delta_forged` has roughly 10x larger norm than `delta_benign` (`poison_lambda=10.0`), the 6% to 9% 4-bit rounding noise on `delta_forged` did not cancel inside sketch buckets (0.60 to 0.90 relative sketch residual), exceeding `verify_tol_floor=0.25` and triggering `verify_rejected=6` even without commit-reveal.

Both the real V100 Ethernet FP32 pair (`332114`) and our post-fix synthetic audit of `v2_adaptive_50k` show why Stage 0 commit-reveal is mandatory in FP32 (and against any quantization-aware attacker):

| Real V100 Ethernet FP32 (`332114`, ResNet-18, 25 rounds) | Commit-reveal | Consensus accuracy (%) | Byzantine accept (%) | Verify rejected | Quarantined | Payload TCP (s) | Round time (s) | Bandwidth saved (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `4p_adaptive_spoof_rxdelta_v1_det_fp32` | Off (`v1`) | 90.92 | 25.33 | 0 | 40 | 1.501 | 3.667 | 22.38 |
| `4p_adaptive_spoof_rxdelta_v2_cr_fp32` | On (`v2`) | 91.25 | 0.00 | 6 | 69 | 0.769 | 3.130 | 35.49 |

Without commit-reveal in FP32 (`v1_det_fp32`), an adaptive nullspace collision evades post-transfer verification on every round (`verify_rejected=0`), leaks 25.33% Byzantine acceptance on real CIFAR-10 ResNet-18 (65.0% in 6-peer omniscient synthetic audit), and forces 1.501 s of median payload TCP. With Stage 0 commit-reveal (`v2_cr_fp32`), benign peers catch the attacker on round 0 and probation (`verify_rejected=6`, `quarantined=69`), cut Byzantine acceptance to 0.00%, cut payload TCP by 48.8% (1.501 to 0.769 s), and lower median round time by 14.6% (3.667 to 3.130 s).

## 5. Pending 20-peer 50k `octave` evaluation

Three 8xA100 Slurm jobs are queued on `octave` (`-p a100 -A a100`, 55-minute wall limits on `332081` and `332082`, 35-minute limit on `332083`, 84 runs total across seeds `42`, `43`, and `44`):

| Slurm job | Suite | Runs | Purpose | Status |
|---|---|---:|---|---|
| `332081` | `v2_50k` | 36 | `v2_q4_ef` versus `v2_full` across 6 attacks including `alie` | `PENDING` (`octave` `IDLE+DRAIN`) |
| `332082` | `v2_baselines_50k` | 36 | `block_q8` (11.91 MB) and matched-budget `topk` (6.29 MB, top 7.03%) with and without `v2` screening across `none`, `model_poison`, and `alie` | `PENDING` (`octave` `IDLE+DRAIN`) |
| `332083` | `v2_adaptive_50k` | 12 | `adaptive_sketch_spoof` comparing `v1_det_fp32`, `v2_cr_fp32`, `v1_det_q4`, and `v2_full_q4` | `PENDING` (`octave` `IDLE+DRAIN`) |

Once `octave` leaves drain and jobs `332081` to `332083` finish on commit `6534789`, running `uv run python -m experiments.phase2.export_v2_octave` will export all 84 runs to `report/data/phase2_v2_octave_50k_3seed.json` and format Section 5 tables, and `uv run python -m experiments.phase2.plot_figures` will automatically render `fig15-phase2-v2-octave-50k`.
