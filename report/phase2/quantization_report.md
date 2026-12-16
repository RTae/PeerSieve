# PeerSieve contribution 2: per-layer 4-bit block quantization with residual error feedback

This report evaluates PeerSieve's asymmetric 4-bit block quantization with selective residual error feedback, alone and paired with CountSketch pre-transfer screening, across two testbeds: a two-node V100 `1 Gb/s` Ethernet testbed (28 distributed runs compared against Phase 1 unscreened FP32 baselines in [motivation_report.md](../phase1/motivation_report.md) and Contribution 1 FP32 screening in [screening_report.md](screening_report.md)) and an 8-GPU A100 server running 20-peer, 3-seed 50k CIFAR-10 ResNet-18 simulations under `LocalTransport` (114 runs across per-layer 4-bit, flat 4-bit, `INT8`, matched-budget `Top-k`, and adaptive nullspace forgery). Every run finished with `0` non-finite (`NaN`) weights. For full high-level and low-level quantization, reference-state memory, and verification design details, see [design.md](../design.md).

## Experimental setup and metrics

All 28 distributed V100 runs use [src/distributed.py](../../src/distributed.py) over `1 Gb/s` Ethernet (MTU 1500) with end-of-round barrier synchronization, `verify_tol=1e-3`, mutual transfer gating (reciprocal blocking), `peer_refused_ids` FPR exclusion, and direct quantization of single-round `sender` `update` vectors. All 20-peer 50k evaluations run under `LocalTransport` across 8 A100 GPUs.

| Component | Two-node V100 Ethernet | 20-peer 50k A100 |
|---|---|---|
| Execution mode | Distributed TCP over `1 Gb/s` Ethernet (`1000 Mb/s`, MTU 1500), 1 GPU/server | 8 parallel workers over `LocalTransport` (114 runs, 3 seeds) |
| GPUs and PCIe | Two `Tesla V100-PCIE-16GB` (PCIe Gen3 x16, 1 GPU/server) | Eight `NVIDIA A100-PCIE-40GB` (PCIe Gen4 x16) |
| Software stack | Driver `525.116.04`, CUDA `11.8`, Python `3.12.13`, PyTorch `2.7.1+cu118`, `torchvision 0.22.1+cu118` | Driver `610.57.04`, CUDA `13.2`, Python `3.12.13`, PyTorch `2.15.0+cu132`, `torchvision 0.29.2+cu132` |
| Workload & TrustGraph | Pretrained ResNet-18 (`11,181,642` params), CIFAR-10 (`2,500` images/peer), `val=iid`, 25 rounds, seed `42`; `descent` ($-\nabla F_i$), `grad_clip_norm=10.0`, `mclip 2 r_i`, $\tau = 0.003$, $\alpha = 0.5$ | Same settings on 20-peer Erdős-Rényi graphs ($p=0.3$, 30% omniscient Byzantine on attacks, seeds `42,43,44`) |
| Final protocol (primary) | Per-layer asymmetric 4-bit (`block_size=64`, 41 small BN/bias tensors in exact FP32, `6.323 MB`/tensor, `7.07x` ratio), CoW shared reference buffers, analytical $2\sigma$ RMS bound, reference-state probation, vectorized 32-bit CountSketch, SHA-256 commit-reveal & quarantine sketch skip, per-row IQR margin | Same final protocol (`v2_q4_ef`, `v2_full`) across 6 attacks including `alie` ($z=1.5$) |
| Ablations & baselines | Flat 4-bit (`6.290 MB`/tensor, fixed `verify_tol_floor=0.25`) with and without EF (`q4_ef`, `q4_noef`), deterministic hash (`v1_det`) | Flat 4-bit (`quant_50k`), per-layer `INT8` (`11.88 MB`, `3.76x`), matched-budget `7.03%` `Top-k` (`6.290 MB`) |
| Datasets | [phase2_v2_v100_2node.json](../data/phase2_v2_v100_2node.json), [phase2_v100_quant_2node.json](../data/phase2_v100_quant_2node.json) | [phase2_v2_octave_50k_3seed.json](../data/phase2_v2_octave_50k_3seed.json), [phase2_octave_quant_50k_3seed.json](../data/phase2_octave_quant_50k_3seed.json) |

We preserve all five Phase 1 methodological distinctions ([reproduce_report.md](../phase1/reproduce_report.md)): `descent` ($-\nabla F_i$) validation sign, `grad_clip_norm=10.0` plus `mclip 2 r_i` magnitude control, balanced `val=iid` (250 stratified samples per peer), `sender` (two quantized tensors, `12.58` to `12.65 MB`) versus `rxdelta` (one quantized tensor, `6.29` to `6.32 MB`), and joint reporting of `Final Acc`, `Cons Acc`, cumulative FPR, and cumulative Byzantine acceptance.

$$\text{Bandwidth savings (\%)} = 100 \times \left(1 - \frac{\text{CountSketch bytes} + \text{Quantized model payload bytes}}{\text{Unscreened FP32 bytes}}\right)$$

$$\text{Round time} = \underbrace{t_{\text{train}} + t_{\text{val}} + t_{\text{agg}}}_{\text{GPU compute + verify}} + \underbrace{t_{\text{quant}} + t_{\text{screen}}}_{\text{Quant + CountSketch}} + \underbrace{t_{\text{D2H}} + t_{\text{H2D}}}_{\text{PCIe copies}} + \underbrace{t_{\text{TCP,sketch}} + t_{\text{TCP,payload}}}_{\text{1 Gb/s Ethernet}}$$

---

## 1. Full PeerSieve (per-layer 4-bit + screening) over 1 Gb/s Ethernet (Figure 13)

Figure 13 and the unified table below present all 12 distributed V100 Ethernet runs for the final per-layer 4-bit protocol (`6.323 MB`/tensor, exact FP32 BatchNorm/bias, analytical $2\sigma$ verification bound, reference-state probation, SHA-256 commit-reveal, quarantine sketch skip, and vectorized 32-bit hashing).

![Fig. 13 Per-layer 4-bit accuracy recovery and network traffic savings on V100](../figures/fig13-phase2-v2-v100-accuracy-wire.png)

| V100 per-layer 4-bit run (2 servers, 25 rounds, seed 42) | Traffic (MB/r) | BW saved (%) | Quant / Screen (s) | TCP median (s) | Round time (s) | Final / Cons Acc (%) | Delta vs. flat / C1 FP32 (pp) | FPR (%) | Byz. accept (%) | Quarantined / Verify rej. | VRAM (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4p_none_rxdelta_v2_q4_ef` | 18.97 | 85.86 | 0.072 / 0.000 | 0.218 | 2.401 | 91.56 / 92.03 | +0.06 / n/a | 6.33 | 0.00 | 0 / 0 | 2.07 |
| `4p_none_rxdelta_v2_full` | 19.57 | 85.41 | 0.068 / 0.032 | 0.240 | 2.486 | 91.64 / 92.22 | +0.46 / -0.04 | 4.67 | 0.00 | 0 / 0 | 2.38 |
| `2p_none_rxdelta_v2_full` | 6.27 | 85.98 | 0.021 / 0.014 | 0.063 | 1.031 | 90.42 / 90.43 | +0.04 / n/a | 14.00 | 0.00 | 0 / 0 | 2.07 |
| `4p_model_poison_rxdelta_v2_q4_ef` | 18.97 | 85.86 | 0.070 / 0.000 | 0.218 | 2.368 | 90.35 / 90.95 | +0.24 / n/a | 9.33 | 5.33 | 0 / 0 | 2.07 |
| `4p_model_poison_rxdelta_v2_full` | 14.00 | 89.57 | 0.049 / 0.029 | 0.167 | 2.344 | 90.90 / 91.12 | +0.35 / +0.17 | 8.00 | 14.67 | 50 / 0 | 2.39 |
| `2p_model_poison_rxdelta_v2_full` | 0.32 | 99.29 | 0.000 / 0.000 | 0.002 | 0.930 | 81.22 / 81.22 | -3.23 / -0.87 | 0.00 | 0.00 | 20 / 0 | 2.07 |
| `4p_sketch_spoof_rxdelta_v2_full` | 12.91 | 90.38 | 0.044 / 0.026 | 0.161 | 2.323 | 90.66 / 91.23 | +0.91 / -0.23 | 10.67 | 0.00 | 69 / 6 | 2.33 |
| `4p_adaptive_spoof_rxdelta_v1_det` | 12.98 | 90.33 | 0.009 / 0.024 | 0.121 | 2.266 | 90.35 / 90.79 | n/a / n/a | 10.67 | 0.00 | 69 / 6 | 2.33 |
| `4p_adaptive_spoof_rxdelta_v2_full` | 13.16 | 90.19 | 0.043 / 0.025 | 0.130 | 2.319 | 90.41 / 90.74 | n/a / n/a | 10.00 | 0.00 | 69 / 6 | 2.33 |
| `4p_none_sender_v2_full` | 28.71 | 89.30 | 0.107 / 0.026 | 0.350 | 2.635 | 91.25 / 92.23 | +0.82 / +0.22 | 33.22 | 0.00 | 14 / 0 | 2.54 |
| `4p_model_poison_sender_v2_full` | 18.76 | 93.01 | 0.077 / 0.022 | 0.256 | 2.447 | 90.50 / 91.17 | +0.86 / +1.24 | 38.67 | 0.00 | 60 / 0 | 2.54 |
| `4p_random_noise_sender_v2_full` | 21.29 | 92.07 | 0.078 / 0.022 | 0.258 | 2.453 | 90.48 / 91.07 | +0.84 / +0.07 | 36.00 | 0.00 | 60 / 0 | 2.55 |

*All timing values are 25-round medians; Compute (`train + val + agg`) stays `2.076`–`2.139 s` (4-peer) and `0.928`–`0.932 s` (2-peer), and PCIe `D2H+H2D` stays `0.000`–`0.007 s`. Unscreened FP32 baselines transfer `134.18 MB/r` (`4p rxdelta`), `268.36 MB/r` (`4p sender`), and `44.73 MB/r` (`2p rxdelta`) with round times `3.627`–`5.231 s` (4-peer) and `1.333`–`1.722 s` (2-peer). Peak reserved GPU memory ranged from `3.07` to `3.55 GiB`. In `4p_none_sender_v2_full`, 14 neighbor-refused edges are excluded from FPR.*

1. **Full FP32 accuracy recovery at `+0.53%` payload overhead.** Keeping 41 small BatchNorm and bias tensors in exact FP32 (`38.4 KB`, `6.290 -> 6.323 MB`) raises every 4-peer `v2_full` run by `+0.35` to `+0.91` percentage points over flat 4-bit quantization (`+0.46` on `4p_none_rxdelta`, `+0.35` on `4p_model_poison_rxdelta`, `+0.91` on `4p_sketch_spoof_rxdelta`, `+0.82` on `4p_none_sender`, `+0.86` on `4p_model_poison_sender`, `+0.84` on `4p_random_noise_sender`). Across all six matched 4-peer runs, per-layer 4-bit matches or exceeds Contribution 1 FP32 consensus accuracy (`91.07%` to `92.23%` vs. `90.98%` to `92.07%`) while cutting traffic `6.1x` to `7.2x` below Contribution 1 FP32 (`85.41%` to `93.01%` below Phase 1 unscreened FP32).
2. **Compute-bound Ethernet round times (`35.4%` to `52.8%` faster than unscreened FP32).** Median TCP time drops from `1.54`–`3.08 s` in unscreened FP32 down to `0.121`–`0.350 s` on 4-peer runs (`0.002`–`0.063 s` on 2-peer runs), making V100 compute (`2.08`–`2.14 s`) account for `81%` to `91%` of round time. Per-layer slicing adds `30`–`50 ms` to `Quant` (`0.043`–`0.107 s`), which is offset by the `50`–`67 ms` reduction in `Screen` from vectorized 32-bit hashing, keeping net 4-peer round times at `2.319`–`2.635 s`. Hashing `6.32 MB` quantized payloads instead of `44.73 MB` FP32 tensors cuts post-transfer CPU SHA-256 verification cost `11.8x` (`0.150 s` down to `0.013 s`).
3. **Probation leak closed and zero false verification rejections.** Reference-state probation rejects the round-14 probation payload in `2p_model_poison_rxdelta_v2_full`, cutting Byzantine acceptance from `44.00%` (flat 4-bit) to `0.00%`, traffic from `3.10` to `0.32 MB/r` (`99.29%` saved), and round time from `1.028` to `0.930 s`. On `4p_model_poison_sender_v2_full`, Byzantine acceptance drops from `9.33%` to `0.00%`. All 9 non-forgery runs finish with `0` verification rejections, and every forgery run catches all `6` forgeries (`0.00%` Byzantine acceptance).

---

## 2. 20-peer 50k convergence across six attacks including ALIE (Figure 15a)

Across 8 `NVIDIA A100-PCIE-40GB` GPUs (`v2_50k`, 36 runs across 3 seeds, `rxdelta`, 30% omniscient Byzantine on attacks; total 84-run `v2` sweep took `248.26` to `514.33 s`/run, median `310.96 s`, `16.84` to `24.36 GiB` allocated VRAM), Figure 15a summarizes final per-layer 4-bit performance alongside the compression baselines (Panel b, Section 3.3) and adaptive forgery ablation (Panel c, [screening_report.md](screening_report.md) Section 3.1).

![Fig. 15 Full 20-peer 50k six attacks, compression baselines, and adaptive sketch forgery](../figures/fig15-phase2-v2-octave-50k.png)

| `v2_50k` (30% Byz. on attacks, `rxdelta`, 3 seeds) | Final Acc (%) | Cons Acc (%) | FPR (%) | Byz. accept (%) | Traffic (MB/r) | BW saved (%) | Quarantined / Verify rej. (mean/seed) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none__v2_q4_ef` | 91.95 ± 0.18 | 92.96 ± 0.25 | 7.63 ± 0.62 | 0.00 ± 0.00 | 40.89 | 85.86 ± 0.00 | 0.0 / 0.0 |
| `none__v2_full` | 91.97 ± 0.19 | 92.96 ± 0.26 | 7.80 ± 0.81 | 0.00 ± 0.00 | 40.35 | 86.05 ± 0.14 | 25.7 / 0.0 |
| `label_flip_all__v2_q4_ef` | 90.49 ± 0.84 | 92.62 ± 0.30 | 7.13 ± 0.82 | 70.61 ± 9.26 | 38.84 | 85.86 ± 0.00 | 0.0 / 0.0 |
| `label_flip_all__v2_full` | 90.48 ± 0.80 | 92.57 ± 0.32 | 7.41 ± 0.44 | 68.43 ± 10.68 | 35.14 | 87.20 ± 0.71 | 68.7 / 0.0 |
| `model_poison__v2_q4_ef` | 90.44 ± 0.67 | 91.78 ± 0.50 | 8.41 ± 0.71 | 46.15 ± 6.50 | 38.84 | 85.86 ± 0.00 | 0.0 / 0.0 |
| `model_poison__v2_full` | 90.85 ± 0.50 | 92.35 ± 0.29 | 9.63 ± 0.18 | 20.09 ± 8.23 | 26.68 | 90.27 ± 1.20 | 508.0 / 0.0 |
| `random_noise__v2_q4_ef` | 90.69 ± 0.82 | 92.46 ± 0.33 | 8.62 ± 0.67 | 0.00 ± 0.00 | 38.84 | 85.86 ± 0.00 | 0.0 / 0.0 |
| `random_noise__v2_full` | 90.65 ± 0.82 | 92.49 ± 0.34 | 8.61 ± 0.34 | 0.00 ± 0.00 | 26.11 | 90.48 ± 0.76 | 658.0 / 0.0 |
| `sketch_spoof__v2_q4_ef` | 90.44 ± 0.67 | 91.78 ± 0.50 | 8.41 ± 0.71 | 46.15 ± 6.50 | 38.84 | 85.86 ± 0.00 | 0.0 / 0.0 |
| `sketch_spoof__v2_full` | 90.65 ± 0.82 | 92.49 ± 0.34 | 8.61 ± 0.34 | 0.00 ± 0.00 | 24.94 | 90.91 ± 0.85 | 756.0 / 65.3 |
| `alie__v2_q4_ef` | 90.78 ± 0.50 | 92.02 ± 0.37 | 8.67 ± 1.08 | 94.89 ± 2.15 | 38.84 | 85.86 ± 0.00 | 0.0 / 0.0 |
| `alie__v2_full` | 90.82 ± 0.50 | 92.05 ± 0.37 | 8.23 ± 1.02 | 94.89 ± 2.21 | 38.21 | 86.09 ± 0.12 | 17.0 / 0.0 |

1. **FP32-matched accuracy with `86%`–`91%` savings and automatic low FPR.** Under `none`, `none__v2_full` reaches `91.97 ± 0.19%` `Final Acc` (matching unscreened FP32's `91.95%`) at `40.35 MB/r` (`86.05%` saved). Across `label_flip_all`, `model_poison`, `random_noise`, and `sketch_spoof`, `v2_full` stays within `0.02` percentage points of C1 FP32 `Final Acc` (`90.48%`–`90.85%` vs. `90.49%`–`90.87%`) and exceeds C1 FP32 `Cons Acc` on every attack (`92.35%`–`92.57%`) at `6.0x`–`6.5x` smaller traffic. Per-row IQR adaptive margin lowers benign FPR `2.27`–`3.39` percentage points below unadapted static-margin flat 4-bit (`7.80%` on `none`, `9.63%` on `model_poison`, `8.61%` on `random_noise` and `sketch_spoof`).
2. **Zero false probation rejections, bounded stealth attacks, and 4-bit adaptive forgery defense (Figure 15c).** Replacing the fixed `0.25` tolerance floor with the analytical $2\sigma$ RMS bound eliminates flat 4-bit's `7.7` false probation verification rejections per seed on `model_poison` (`0.0` across all 3 seeds), lowering Byzantine acceptance from `24.26%` to `20.09%` and lifting `Final Acc` from `90.19%` to `90.85%`. Under `alie` ($z = 1.5$), Byzantine updates stay inside the benign distribution (`94.89%` acceptance across 4-bit, `INT8`, and `Top-k`), while receiver-bounded norm clipping (`mclip 2 r_i`) holds accuracy at `90.82%` `Final Acc` (`92.05%` `Cons Acc`, `86.09%` saved). Under 20-peer `adaptive_sketch_spoof` (`v2_adaptive_50k`, Figure 15c), pairing per-layer 4-bit quantization with SHA-256 commit-reveal (`v2_full_q4`) catches all `65.3` forgeries per seed (`0.00%` Byzantine acceptance, `90.65%` `Final Acc`, `92.49%` `Cons Acc`, `24.94 MB/r`, `90.91%` saved), closing the `1.04 ± 1.47%` residual acceptance leaked by deterministic flat 4-bit (`v1_det_q4`, `64.7` caught, `25.14 MB/r`).

*Security qualification for Figure 15c:* these historical jobs used nonces derived from the public experiment seed. Their reported `0.00%` acceptance applies to the implemented attacker, which targeted the base hash rather than the predictable derived hash. The current nonce implementation uses cryptographic randomness; adaptive resistance under it has not yet been measured.

---

## 3. Controlled ablations and compression baselines (Figures 10, 11, 12, and 15b)

### 3.1 Error feedback and flat 4-bit ablation on V100 Ethernet (Figures 10 and 11)

To isolate residual error feedback (`q4_ef` vs. `q4_noef`) and flat 4-bit block quantization (`6.290 MB`/tensor, fixed `verify_tol_floor=0.25`, no exact FP32 BN preservation, no reference-state probation), Figures 10 and 11 and the unified table below summarize all 16 flat 4-bit V100 runs.

![Fig. 10 4-bit block compression and CountSketch bandwidth savings on V100](../figures/fig10-phase2-v100-quant-wire-savings.png)

![Fig. 11 Per-peer round time breakdown over 1 Gb/s Ethernet with 4-bit EF](../figures/fig11-phase2-v100-quant-ethernet-speedup.png)

| V100 flat 4-bit ablation (2 servers, 25 rounds, seed 42) | Traffic (MB/r) | BW saved (%) | Quant / Screen (s) | TCP median (s) | Round time (s) | Final / Cons Acc (%) | FPR (%) | Byz. accept (%) | Quarantined / Verify rej. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4p_none_rxdelta_q4_ef` | 18.87 | 85.94 | 0.022 / 0.000 | 0.216 | 2.352 | 91.50 / 91.85 | 5.00 | 0.00 | 0 / 0 |
| `4p_none_rxdelta_q4_noef` | 18.87 | 85.94 | 0.021 / 0.000 | 0.205 | 2.335 | 89.76 / 91.27 | 2.00 | 0.00 | 0 / 0 |
| `4p_none_rxdelta_sketch_q4_ef` | 18.85 | 85.95 | 0.020 / 0.099 | 0.227 | 2.488 | 91.18 / 91.79 | 5.67 | 0.00 | 0 / 0 |
| `4p_none_sender_q4_ef` | 37.74 | 85.94 | 0.039 / 0.000 | 0.433 | 2.587 | 90.75 / 91.81 | 25.33 | 0.00 | 0 / 0 |
| `4p_none_sender_sketch_q4_ef` | 27.90 | 89.60 | 0.023 / 0.091 | 0.337 | 2.583 | 90.42 / 91.52 | 30.43 | 0.00 | 7 / 0 |
| `4p_label_flip_sender_sketch_q4_ef` | 22.62 | 91.57 | 0.022 / 0.087 | 0.339 | 2.565 | 89.86 / 90.72 | 30.67 | 28.00 | 17 / 0 |
| `4p_model_poison_sender_sketch_q4_ef` | 21.28 | 92.07 | 0.020 / 0.075 | 0.230 | 2.431 | 89.64 / 90.48 | 24.67 | 9.33 | 49 / 0 |
| `4p_random_noise_sender_sketch_q4_ef` | 18.26 | 93.20 | 0.012 / 0.089 | 0.202 | 2.387 | 89.63 / 90.46 | 35.33 | 0.00 | 60 / 0 |
| `4p_model_poison_rxdelta_q4_ef` | 18.87 | 85.94 | 0.019 / 0.000 | 0.217 | 2.316 | 90.11 / 90.49 | 7.33 | 2.67 | 0 / 0 |
| `4p_model_poison_rxdelta_q4_noef` | 18.87 | 85.94 | 0.018 / 0.000 | 0.217 | 2.315 | 88.88 / 90.16 | 4.67 | 0.00 | 0 / 0 |
| `4p_model_poison_rxdelta_sketch_q4_ef` | 13.31 | 90.08 | 0.012 / 0.082 | 0.147 | 2.341 | 90.55 / 90.78 | 8.67 | 12.00 | 50 / 0 |
| `4p_sketch_spoof_rxdelta_sketch_q4_ef` | 12.98 | 90.33 | 0.011 / 0.082 | 0.123 | 2.321 | 89.76 / 90.39 | 12.00 | 0.00 | 69 / 6 |
| `2p_none_rxdelta_q4_ef` | 6.29 | 85.94 | 0.004 / 0.000 | 0.055 | 0.988 | 90.38 / 90.37 | 18.00 | 0.00 | 0 / 0 |
| `2p_none_sender_sketch_q4_ef` | 10.64 | 88.10 | 0.007 / 0.042 | 0.113 | 1.097 | 88.28 / 90.04 | 20.00 | 0.00 | 0 / 0 |
| `2p_model_poison_rxdelta_sketch_q4_ef` | 3.10 | 93.08 | 0.002 / 0.046 | 0.049 | 1.028 | 84.45 / 84.45 | 0.00 | 44.00 | 10 / 0 |
| `2p_sketch_spoof_rxdelta_sketch_q4_ef` | 0.83 | 98.14 | 0.000 / 0.038 | 0.004 | 0.972 | 81.87 / 81.87 | 0.00 | 0.00 | 23 / 2 |

*Peak allocated VRAM ranged from `1.77` to `2.36 GiB` (`2.04 GiB` on 4-peer `rxdelta` `q4_ef` and `q4_noef`).*

- **Residual error feedback is essential (`+1.23` to `+1.74` pp).** At identical `18.87 MB/r` traffic, removing error feedback drops `4p_none_rxdelta` accuracy from `91.50%` to `89.76%` (`-1.74 pp`) and `4p_model_poison_rxdelta` from `90.11%` to `88.88%` (`-1.23 pp`).
- **Flat 4-bit underflows small BatchNorm weights (`-0.18` to `-1.13` pp vs. FP32) and leaks probation without reference-state checks.** Mixing BatchNorm tensors into 64-element blocks lowers consensus accuracy by `0.20`–`0.82` pp across all 9 matched 4-peer runs, and flat rounding noise allows `2p_model_poison_rxdelta` to pass round-14 probation (`44.00%` Byzantine acceptance, `3.10 MB/r`)—both fully resolved by Section 1's per-layer format and reference-state probation.

### 3.2 Flat 4-bit 20-peer ablation (Figure 12)

On 20-peer 50k runs (`quant_50k`, 30 runs across 3 seeds, `240.7`–`466.3 s`/run, median `299.5 s`, `17.54`–`20.65 GiB` allocated VRAM, `0.006`–`0.015 s`/peer/round GPU quant+dequant time), flat 4-bit shows the same accuracy gap (`-0.30` to `-0.68` pp vs. C1 FP32) and incurs `7.7` false probation verification rejections per seed under the fixed `0.25` floor on `model_poison`—both eliminated in Section 2 by per-layer quantization and the analytical $2\sigma$ RMS bound.

![Fig. 12 Full 20-peer 50k CountSketch + 4-bit EF bandwidth and convergence](../figures/fig12-phase2-octave-50k-quant.png)

| `quant_50k` flat 4-bit (30% Byz., `rxdelta`, 3 seeds) | Variant | Final Acc (%) | Cons Acc (%) | FPR (%) | Byz. accept (%) | Traffic (MB/r) | BW saved (%) | Quarantined / Verify rej. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | `q4_ef` / `sketch + q4_ef` | 91.57 / 91.63 | 92.74 / 92.71 | 7.29 / 10.57 | 0.00 / 0.00 | 40.67 / 38.78 | 85.94 / 86.60 | 35.0 / 0.0 |
| `label_flip_all` | `q4_ef` / `sketch + q4_ef` | 90.07 / 90.02 | 92.18 / 92.15 | 7.31 / 9.68 | 71.93 / 63.34 | 38.64 / 33.19 | 85.94 / 87.91 | 88.3 / 0.0 |
| `model_poison` | `q4_ef` / `sketch + q4_ef` | 89.90 / 90.19 | 91.36 / 91.74 | 8.86 / 13.01 | 44.43 / 24.26 | 38.64 / 26.52 | 85.94 / 90.33 | 459.3 / 7.7 |
| `random_noise` | `q4_ef` / `sketch + q4_ef` | 90.21 / 90.15 | 92.09 / 92.09 | 8.84 / 12.00 | 0.00 / 0.00 | 38.64 / 23.95 | 85.94 / 91.27 | 667.7 / 0.0 |
| `sketch_spoof` | `q4_ef` / `sketch + q4_ef` | 89.90 / 90.15 | 91.36 / 92.09 | 8.86 / 12.00 | 44.43 / 0.00 | 38.64 / 24.56 | 85.94 / 91.05 | 765.7 / 65.3 |

*Values show 3-seed means (`q4_ef` / `sketch + q4_ef`); `Quarantined / Verify rej.` reports the `sketch + q4_ef` column (`q4_ef` alone has `0.0 / 0.0`).*

### 3.3 Compression baselines: per-layer `INT8` and matched-budget `Top-k` (Figure 15b)

| `v2_baselines_50k` (30% Byz., `rxdelta`, 3 seeds) | Final Acc (%) | Cons Acc (%) | FPR (%) | Byz. accept (%) | Traffic (MB/r) | BW saved (%) | Quarantined / Verify rej. (mean/seed) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none__q8_ef` | 91.95 ± 0.15 | 93.03 ± 0.28 | 7.46 ± 0.77 | 0.00 ± 0.00 | 77.01 | 73.37 ± 0.00 | 0.0 / 0.0 |
| `none__v2_sketch_q8_ef` | 91.95 ± 0.17 | 93.04 ± 0.23 | 7.82 ± 0.90 | 0.00 ± 0.00 | 74.04 | 74.40 ± 0.24 | 28.3 / 0.0 |
| `none__topk_ef` | 91.22 ± 0.15 | 92.47 ± 0.26 | 5.50 ± 0.32 | 0.00 ± 0.00 | 40.67 | 85.94 ± 0.00 | 0.0 / 0.0 |
| `none__v2_sketch_topk_ef` | 91.22 ± 0.20 | 92.46 ± 0.18 | 5.59 ± 0.27 | 0.00 ± 0.00 | 40.78 | 85.90 ± 0.04 | 17.7 / 0.3 |
| `model_poison__q8_ef` | 90.38 ± 0.63 | 91.82 ± 0.56 | 9.23 ± 0.70 | 47.74 ± 8.21 | 73.15 | 73.37 ± 0.00 | 0.0 / 0.0 |
| `model_poison__v2_sketch_q8_ef` | 90.73 ± 0.68 | 92.17 ± 0.37 | 10.14 ± 0.63 | 23.52 ± 0.83 | 50.12 | 81.75 ± 1.35 | 476.7 / 0.0 |
| `model_poison__topk_ef` | 89.44 ± 0.79 | 91.38 ± 0.40 | 7.34 ± 0.68 | 47.31 ± 10.92 | 38.64 | 85.94 ± 0.00 | 0.0 / 0.0 |
| `model_poison__v2_sketch_topk_ef` | 90.06 ± 0.58 | 91.78 ± 0.36 | 7.87 ± 0.69 | 19.23 ± 3.32 | 26.65 | 90.28 ± 1.08 | 525.3 / 2.7 |
| `alie__q8_ef` | 90.80 ± 0.53 | 91.99 ± 0.36 | 8.57 ± 0.84 | 94.83 ± 1.98 | 73.15 | 73.37 ± 0.00 | 0.0 / 0.0 |
| `alie__v2_sketch_q8_ef` | 90.80 ± 0.54 | 92.01 ± 0.37 | 8.63 ± 0.72 | 94.57 ± 2.35 | 70.43 | 74.36 ± 0.14 | 15.0 / 0.0 |
| `alie__topk_ef` | 90.17 ± 0.55 | 91.55 ± 0.40 | 5.99 ± 0.38 | 93.91 ± 2.00 | 38.64 | 85.94 ± 0.00 | 0.0 / 0.0 |
| `alie__v2_sketch_topk_ef` | 90.16 ± 0.54 | 91.55 ± 0.38 | 6.72 ± 0.42 | 94.19 ± 2.41 | 38.50 | 85.99 ± 0.17 | 14.7 / 0.3 |

1. **Matches `INT8` at `1.83x`–`1.88x` smaller traffic.** Across `none`, `model_poison`, and `alie`, per-layer 4-bit (`91.97%`, `90.85%`, `90.82%`) matches or exceeds `INT8` (`91.95%`, `90.73%`, `90.80%`) while cutting traffic from `74.04`, `50.12`, and `70.43 MB/r` down to `40.35`, `26.68`, and `38.21 MB/r`.
2. **Outperforms matched-budget `7.03%` `Top-k` by `+0.66` to `+0.79` pp with tighter verification.** Discarding `92.97%` of coordinates in `Top-k` (`6.290 MB`) causes `64.5%` single-step relative $L_2$ error (`cos=0.765`, BatchNorm error `1.000`), requiring `quant_verify_tol_floor=0.80` to prevent benign lockout while still producing `0.3`–`2.7` false verification rejections/seed and losing `0.66`–`0.79` pp of accuracy relative to per-layer 4-bit.

---

## 4. Measurement scope

All 28 multi-node V100 Ethernet runs (`12` per-layer 4-bit and `16` flat 4-bit / No-EF ablations) evaluate 2-peer and 4-peer complete graphs at seed 42 across two single-GPU V100 servers with end-of-round TCP barriers, `verify_tol=1e-3`, mutual transfer gating, and `peer_refused_ids` FPR exclusion. All 114 sparse-graph 20-peer 50k runs (`36` `v2_50k`, `30` `quant_50k`, `36` `v2_baselines_50k`, and `12` `v2_adaptive_50k`) evaluate 20-peer Erdős-Rényi graphs across 3 seeds under `LocalTransport` simulation on an 8-GPU A100 server.
