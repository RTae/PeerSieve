# PeerSieve contribution 2: 4-bit block compression with residual error feedback

This report evaluates asymmetric 4-bit block compression and residual error feedback on multi-node V100 distributed training over `1 Gb/s` Ethernet, both alone and paired with CountSketch pre-transfer screening. We compare `16` quantized V100 runs on `ja3` and `ja4` against the `8` unscreened Phase 1 baselines from [motivation_report.md](../phase1/motivation_report.md) and the `13` Contribution 1 screening runs from [screening_report.md](screening_report.md).

---

## Hardware, software, and protocol setup

All `16` runs executed on branch `feature/block-quantization-ef` at pinned commit `28091bcb48c19233932fdf1cf8ba747348361f38` across five chained Slurm jobs (`329173` to `329177`, partition `open`, account `a100`), with `0` failed jobs and `0` `NaN` runs. Each round runs separate `PeerNode` processes ([src/distributed.py](../../src/distributed.py)) connected over `enp68s0f0` (`1 Gb/s` Ethernet, MTU `1500`).

| Component | Configuration |
|---|---|
| Cluster nodes and Slurm jobs | `ja3` (`172.23.15.13`) and `ja4` (`172.23.15.14`), Slurm jobs `329173`, `329174`, `329175`, `329176`, `329177` |
| GPUs | 2x NVIDIA `Tesla V100-PCIE-16GB` (`00000000:01:00.0`, PCIe Gen3 x16, 1 GPU per node) |
| Driver and CUDA runtime | NVIDIA driver `525.116.04`, CUDA `11.8` runtime |
| Software stack | Python `3.12.13`, PyTorch `2.7.1+cu118`, `torchvision 0.22.1+cu118`, `networkx 3.7`, `typer 0.29.3` |
| Ethernet NIC | `enp68s0f0`, `1000 Mb/s` (`1 Gb/s`), MTU `1500` |
| Training and defense setup | Pretrained ResNet-18 (`11,181,642` FP32 parameters), CIFAR-10 (`2,500` images/peer, `val=iid`), `25` rounds, seed `42` |
| TrustGraph settings | Validation `descent` ($-\nabla F_i$), `grad_clip_norm=10.0`, model-space clip `mclip 2 r_i`, threshold $\tau = 0.003$, `alpha=0.5` |
| CountSketch Stage 1 | `5` rows by `16,384` columns (`0.33 MB` per neighbor), `sketch_margin=0.0`, `verify=True`, `verify_tol=0.05`, `quarantine_rounds=10`, `quarantine_streak=4` |
| 4-bit block quantization | Asymmetric `[0..15]` packing (`block_size=64`), global FP32 max scale, FP16 block `(vmin, scale)`, `6,289,708` B (`6.29 MB`) per tensor, `verify_tol_floor=0.25` |
| Error feedback | Neighbor-selective shadow state (`q4_ef` enabled vs. `q4_noef` disabled) |
| Committed datasets | [phase2_v100_quant_2node.json](../data/phase2_v100_quant_2node.json), [phase2_v100_screening_2node.json](../data/phase2_v100_screening_2node.json), [phase1_v100_distributed_2node.json](../data/phase1_v100_distributed_2node.json) |

We keep all five methodological distinctions from Phase 1 ([reproduce_report.md](../phase1/reproduce_report.md)).

1. **Validation gradient sign.** Every run uses corrected `descent` ($-\nabla F_i$) instead of `ascent` ($+\nabla F_i$).
2. **Magnitude control.** Every run enables `grad_clip_norm=10.0` during local SGD and model-space receiver clipping (`mclip 2 r_i`).
3. **Validation split.** Every run uses balanced `val=iid` (`250` stratified validation samples per peer) instead of `10%` local non-IID shards (`val=local`).
4. **Reference anchor.** We evaluate both `sender` ($\theta_j^{t+1/2} - \theta_j^t$, two compressed tensors per neighbor totaling `12.58 MB`) and receiver-anchored `rxdelta` ($\theta_j^{t+1/2} - \theta_i^t$, one compressed tensor per neighbor totaling `6.29 MB`).
5. **Accuracy and defense metrics.** Every run reports benign per-peer accuracy (`Final Acc`), consensus parameter-average accuracy (`Cons Acc`), cumulative `FPR`, and cumulative `Byzantine acceptance`.

---

## Compression format and selective error feedback

### Asymmetric 4-bit block layout

In [src/quant.py](../../src/quant.py), `quantize_pack_4bit` compresses each `11,181,642`-parameter FP32 tensor in three stages. First, it divides the flattened tensor by a single global FP32 max-abs scale $g$ so small late-round residual deltas preserve FP16 range. Second, it partitions the normalized tensor into `174,714` contiguous blocks of `64` weights, stores per-block FP16 `(vmin, scale)` metadata, and quantizes each weight to an unsigned `4`-bit integer in `[0..15]`. Third, it packs two nibbles per `uint8` byte, cutting each `44.73 MB` FP32 tensor to `6,289,708` B (`6.29 MB`, a `7.111x` compression ratio). Both sender and receiver reconstruct identical FP32 values via `dequantize_unpack_4bit`.

### Selective neighbor shadow tracking and commitment tolerance

In [src/peer.py](../../src/peer.py), each sender maintains a lazy per-neighbor shadow state `_tx_shadow[j]`, and each receiver maintains a matching `_rx_shadow[j]`. With residual error feedback enabled (`q4_ef`), sender `i` quantizes the increment relative to `_tx_shadow[j]`, adds the exact reconstructed increment into `_tx_shadow[j]`, and leaves the unquantized error inside the next round's difference `payload.post_model - _tx_shadow[j]`. When screening or quarantine skips an edge for a round, neither peer updates its shadow tensor on that edge, so sender and receiver states stay synchronized across multi-round quarantines. In `aggregate_received`, commitment verification raises the tolerance floor to `max(verify_tol, 0.25)` so normal `4`-bit quantization error (around `5%` relative $L_2$) passes without false verification rejections while forged sketches still fail above `0.25`.

### Bandwidth savings and round time definitions

Total `Bandwidth savings` compares actual received bytes (Stage 1 CountSketch bytes plus compressed Stage 3 payload bytes) against downloading unscreened FP32 payloads from every neighbor:

$$\text{Bandwidth savings (\%)} = 100 \times \left(1 - \frac{\text{Stage 1 CountSketch bytes} + \text{Compressed Stage 3 payload bytes}}{\text{Unscreened FP32 bytes}}\right)$$

Per-peer round time reports the median across `25` rounds of synchronized GPU compute, CountSketch screening, `quantize_pack_4bit` plus `dequantize_unpack_4bit` time ($t_{\text{quant}}$), PCIe transfers, and multi-node TCP exchange over `1 Gb/s` Ethernet:

$$\text{Round time} = \underbrace{t_{\text{train}} + t_{\text{val}} + t_{\text{agg}}}_{\text{V100 compute + verify}} + \underbrace{t_{\text{quant}} + t_{\text{screen}}}_{\text{Quant + CountSketch}} + \underbrace{t_{\text{D2H}} + t_{\text{H2D}}}_{\text{PCIe copies}} + \underbrace{t_{\text{TCP,sketch}} + t_{\text{TCP,payload}}}_{\text{1 Gb/s Ethernet}}$$

---

## 1. Bandwidth savings (Figure 9)

Figure 9 compares `Received traffic / round (MB)` across three regimes: unscreened FP32 (`Phase 1`), CountSketch screening with circuit-breaker quarantine (`Contribution 1`), and combined CountSketch screening plus 4-bit block compression with error feedback (`Contribution 2`).

![Fig. 9 4-Bit block compression and CountSketch bandwidth savings on V100](../figures/fig9-phase2-v100-quant-wire-savings.png)

Across all `16` V100 runs, 4-bit block compression cuts receive traffic by `85.94%` to `92.95%` in `4`-peer workloads and by `85.94%` to `98.14%` in `2`-peer workloads.

| V100 run (`ja3` and `ja4`, 25 rounds) | Peers / degree | Compression / screening | Unscreened FP32 (MB/round) | Actual traffic (MB/round) | Total bandwidth saved (%) | 25-round total (GB, unscreened to actual) | Quarantined / verify rejected |
|---|---|---|---:|---:|---:|---:|---:|
| `4p_none_rxdelta_q4_ef` | 4 / 3 | `q4_ef` only | 134.18 | 18.87 | 85.94 | 13.42 to 1.89 | 0 / 0 |
| `4p_none_rxdelta_q4_noef` | 4 / 3 | `q4_noef` only | 134.18 | 18.87 | 85.94 | 13.42 to 1.89 | 0 / 0 |
| `4p_none_rxdelta_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 134.18 | 18.78 | 86.00 | 13.42 to 1.88 | 0 / 0 |
| `4p_none_sender_q4_ef` | 4 / 3 | `q4_ef` only | 268.36 | 37.74 | 85.94 | 26.84 to 3.77 | 0 / 0 |
| `4p_none_sender_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 268.36 | 23.25 | 91.34 | 26.84 to 2.32 | 45 / 0 |
| `4p_label_flip_sender_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 268.36 | 22.96 | 91.45 | 20.13 to 1.72 | 17 / 0 |
| `4p_model_poison_sender_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 268.36 | 18.93 | 92.95 | 20.13 to 1.42 | 60 / 0 |
| `4p_random_noise_sender_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 268.36 | 20.77 | 92.26 | 20.13 to 1.56 | 60 / 0 |
| `4p_model_poison_rxdelta_q4_ef` | 4 / 3 | `q4_ef` only | 134.18 | 18.87 | 85.94 | 10.06 to 1.42 | 0 / 0 |
| `4p_model_poison_rxdelta_q4_noef` | 4 / 3 | `q4_noef` only | 134.18 | 18.87 | 85.94 | 10.06 to 1.42 | 0 / 0 |
| `4p_model_poison_rxdelta_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 134.18 | 15.16 | 88.70 | 10.06 to 1.14 | 30 / 0 |
| `4p_sketch_spoof_rxdelta_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 134.18 | 12.72 | 90.52 | 10.06 to 0.95 | 69 / 6 |
| `2p_none_rxdelta_q4_ef` | 2 / 1 | `q4_ef` only | 44.73 | 6.29 | 85.94 | 2.24 to 0.31 | 0 / 0 |
| `2p_none_sender_sketch_q4_ef` | 2 / 1 | `sketch` + `q4_ef` | 89.45 | 10.39 | 88.38 | 4.47 to 0.52 | 0 / 0 |
| `2p_model_poison_rxdelta_sketch_q4_ef` | 2 / 1 | `sketch` + `q4_ef` | 44.73 | 3.10 | 93.08 | 1.12 to 0.08 | 10 / 0 |
| `2p_sketch_spoof_rxdelta_sketch_q4_ef` | 2 / 1 | `sketch` + `q4_ef` | 44.73 | 0.83 | 98.14 | 1.12 to 0.02 | 23 / 2 |

Three patterns govern these bandwidth reductions.

1. **Standalone 4-bit compression saves `85.94%` on every topology.** Without CountSketch screening, compressing each accepted tensor from `44.73 MB` to `6.29 MB` reduces benign `4`-peer `rxdelta` traffic from `134.18 MB` to `18.87 MB` per round (`13.42 GB` down to `1.89 GB` over `25` rounds). Benign `sender` traffic drops from `268.36 MB` to `37.74 MB` per round (`26.84 GB` down to `3.77 GB`).
2. **Screening and 4-bit compression multiply on strong attacks.** In `4`-peer `sender` runs, Contribution 1 cut `model_poison` and `random_noise` wire traffic by `48.08%` and `51.19%` (`139.34` and `130.99 MB/round`). Adding 4-bit compression cuts each remaining edge by `7.11x`, bringing total `Received traffic / round` down to `18.93 MB/round` (`92.95%` saved) and `20.77 MB/round` (`92.26%` saved).
3. **Combined `rxdelta` compression holds spoofers below `13 MB/round` (`4p`) and `1 MB/round` (`2p`).** On `sketch_spoof`, commitment verification quarantines the attacker (`69` quarantined checks on `4p`, `23` on `2p`), and 4-bit quantization compresses honest edges. Traffic drops from `134.18 MB` to `12.72 MB/round` (`90.52%` saved) on `4`-peer training and from `44.73 MB` to `0.83 MB/round` (`98.14%` saved) on `2`-peer training. Note that in `2p_model_poison_rxdelta_sketch_q4_ef`, `3.10 MB/round` exceeds Contribution 1's `2.12 MB/round` because the attacker passes round-14 probation under `q4_ef` noise and transfers compressed `6.29 MB` tensors for rounds `14` to `24` (`1.12 GB` down to `0.08 GB` total).

---

## 2. Real 1 Gb/s Ethernet round time and quantization overhead (Figure 10)

Figure 10 compares median per-peer round time across Phase 1 unscreened FP32, Contribution 1 screening, and Contribution 2 4-bit compression on `1 Gb/s` Ethernet (`enp68s0f0`).

![Fig. 10 Per-peer round time breakdown over 1 Gb/s Ethernet with 4-bit EF](../figures/fig10-phase2-v100-quant-ethernet-speedup.png)

| V100 run (`ja3` and `ja4`, 25 rounds) | Compute (s) | Quant (s) | Screen (s) | Sketch TCP (s) | Payload TCP (s) | PCIe `D2H+H2D` (s) | Total TCP median [min..max] (s) | Round time (s) | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `4p_none_rxdelta_q4_ef` | 2.116 | 0.021 | 0.000 | 0.000 | 0.217 | 0.005 | 0.217 [0.21..0.22] | 2.359 | 82.7 |
| `4p_none_rxdelta_q4_noef` | 2.111 | 0.022 | 0.000 | 0.000 | 0.216 | 0.005 | 0.216 [0.21..0.22] | 2.354 | 76.9 |
| `4p_none_rxdelta_sketch_q4_ef` | 2.108 | 0.019 | 0.092 | 0.013 | 0.213 | 0.005 | 0.226 [0.18..0.23] | 2.450 | 83.0 |
| `4p_none_sender_q4_ef` | 2.103 | 0.041 | 0.000 | 0.000 | 0.434 | 0.009 | 0.434 [0.43..0.44] | 2.587 | 84.0 |
| `4p_none_sender_sketch_q4_ef` | 2.095 | 0.019 | 0.082 | 0.013 | 0.305 | 0.005 | 0.317 [0.21..0.45] | 2.518 | 82.3 |
| `4p_label_flip_sender_sketch_q4_ef` | 2.087 | 0.023 | 0.076 | 0.014 | 0.327 | 0.005 | 0.340 [0.31..0.45] | 2.532 | 99.6 |
| `4p_model_poison_sender_sketch_q4_ef` | 2.010 | 0.015 | 0.068 | 0.014 | 0.206 | 0.004 | 0.220 [0.12..0.43] | 2.316 | 77.8 |
| `4p_random_noise_sender_sketch_q4_ef` | 2.011 | 0.018 | 0.068 | 0.013 | 0.206 | 0.004 | 0.218 [0.12..0.44] | 2.319 | 78.3 |
| `4p_model_poison_rxdelta_q4_ef` | 2.073 | 0.019 | 0.000 | 0.000 | 0.217 | 0.005 | 0.217 [0.20..0.22] | 2.313 | 75.8 |
| `4p_model_poison_rxdelta_q4_noef` | 2.075 | 0.019 | 0.000 | 0.000 | 0.217 | 0.005 | 0.217 [0.21..0.22] | 2.316 | 76.0 |
| `4p_model_poison_rxdelta_sketch_q4_ef` | 2.043 | 0.015 | 0.075 | 0.015 | 0.180 | 0.004 | 0.195 [0.12..0.23] | 2.332 | 77.7 |
| `4p_sketch_spoof_rxdelta_sketch_q4_ef` | 2.027 | 0.011 | 0.075 | 0.015 | 0.107 | 0.003 | 0.122 [0.06..0.23] | 2.237 | 75.9 |
| `2p_none_rxdelta_q4_ef` | 0.940 | 0.004 | 0.000 | 0.000 | 0.055 | 0.001 | 0.055 [0.05..0.07] | 1.000 | 38.6 |
| `2p_none_sender_sketch_q4_ef` | 0.944 | 0.007 | 0.042 | 0.004 | 0.108 | 0.003 | 0.112 [0.00..0.11] | 1.108 | 41.4 |
| `2p_model_poison_rxdelta_sketch_q4_ef` | 0.939 | 0.002 | 0.046 | 0.004 | 0.037 | 0.001 | 0.041 [0.00..0.08] | 1.029 | 39.4 |
| `2p_sketch_spoof_rxdelta_sketch_q4_ef` | 0.939 | 0.000 | 0.046 | 0.004 | 0.000 | 0.000 | 0.004 [0.00..0.08] | 0.990 | 38.3 |

*(All timing rows report per-round medians across `25` rounds, and `Compute` sums training, validation gradient, and aggregation times. Each `Round time` column sums `Compute`, `Quant`, `Screen`, `Sketch TCP`, `Payload TCP`, and `PCIe` medians.)*

Hardware timing and memory results:

1. **4-bit GPU packing and unpacking adds milliseconds.** Across `16` runs, `quantize_pack_4bit` plus `dequantize_unpack_4bit` takes `0.000` to `0.007 s` per peer per round on an unshared V100 (`2p`) and `0.011` to `0.041 s` on a shared V100 (`4p`, `2` peers per GPU). Peak allocated VRAM across quantized runs ranges from `1.77` to `2.48 GiB` vs. `1.83` to `2.04 GiB` in Contribution 1 because peers cache one `(11.18M,)` shadow tensor per active neighbor on CUDA.
2. **Ethernet TCP plus PCIe transfer drops from seconds to `0.12` to `0.43 s`.** In `4`-peer `sender` training without attacks, screening and `q4_ef` cut median TCP time by `89.7%` (from `3.082 s` to `0.317 s`) and lower median round time from `5.231 s` to `2.518 s` (`-51.9%`). Under `model_poison` and `random_noise`, combined TCP time drops by `92.9%` (`3.082 s` down to `0.218` to `0.220 s`), and round time falls by `55.3%` to `55.4%` (`5.19` to `5.20 s` down to `2.32 s`, wall time down from `148 s` to `78 s`). Under `rxdelta` `sketch_spoof`, TCP time reaches `0.122 s` (`2.237 s` round time, `-38.3%` vs. `3.627 s` unscreened).
3. **Training compute dominates the remaining round time.** After cutting `4`-peer Ethernet plus PCIe copy time down to `0.125` to `0.443 s`, V100 local SGD and validation gradient compute (`2.01` to `2.12 s`) accounts for `81%` to `91%` of total round time (`85%` to `95%` on `2`-peer runs). Even in `4`-peer benign `sender` (`4p_none_sender_q4_ef`) where every neighbor payload crosses the wire without screening, 4-bit compression cuts round time by half (`2.587 s` vs. `5.231 s` unscreened FP32).

---

## 3. Defense accuracy, error feedback ablation, and commitment verification

The table below summarizes accuracy, false positive rates, and Byzantine acceptance across all `16` multi-node V100 runs at seed `42`.

| V100 run (seed 42, 25 rounds) | Slurm job | Per-peer accuracy (%) | Consensus accuracy (%) | FPR (%) | Byzantine accept (%) | Quarantined / verify rejected | Cosines (benign / Byzantine) | `NaN` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `4p_none_rxdelta_q4_ef` | 329173 | 90.89 | 91.63 | 4.67 | 0.00 | 0 / 0 | +0.096 / n/a | False |
| `4p_none_rxdelta_q4_noef` | 329173 | 89.90 | 91.50 | 3.00 | 0.00 | 0 / 0 | +0.081 / n/a | False |
| `4p_none_rxdelta_sketch_q4_ef` | 329173 | 90.92 | 91.40 | 5.67 | 0.00 | 0 / 0 | +0.096 / n/a | False |
| `4p_none_sender_q4_ef` | 329174 | 90.48 | 91.44 | 25.67 | 0.00 | 0 / 0 | +0.043 / n/a | False |
| `4p_none_sender_sketch_q4_ef` | 329174 | 90.22 | 91.44 | 43.00 | 0.00 | 45 / 0 | +0.042 / n/a | False |
| `4p_label_flip_sender_sketch_q4_ef` | 329176 | 89.97 | 90.91 | 33.33 | 32.00 | 17 / 0 | +0.045 / -0.014 | False |
| `4p_model_poison_sender_sketch_q4_ef` | 329174 | 89.64 | 90.53 | 30.00 | 0.00 | 60 / 0 | +0.051 / -0.025 | False |
| `4p_random_noise_sender_sketch_q4_ef` | 329176 | 89.76 | 90.56 | 26.67 | 0.00 | 60 / 0 | +0.055 / -0.000 | False |
| `4p_model_poison_rxdelta_q4_ef` | 329175 | 89.63 | 90.25 | 7.33 | 1.33 | 0 / 0 | +0.108 / -0.077 | False |
| `4p_model_poison_rxdelta_q4_noef` | 329175 | 88.77 | 90.32 | 4.67 | 1.33 | 0 / 0 | +0.091 / -0.060 | False |
| `4p_model_poison_rxdelta_sketch_q4_ef` | 329175 | 90.45 | 90.88 | 5.33 | 32.00 | 30 / 0 | +0.107 / -0.007 | False |
| `4p_sketch_spoof_rxdelta_sketch_q4_ef` | 329176 | 90.19 | 90.81 | 10.67 | 0.00 | 69 / 6 | +0.109 / +0.035 | False |
| `2p_none_rxdelta_q4_ef` | 329177 | 89.25 | 90.27 | 16.00 | 0.00 | 0 / 0 | +0.075 / n/a | False |
| `2p_none_sender_sketch_q4_ef` | 329177 | 88.31 | 90.33 | 26.00 | 0.00 | 0 / 0 | +0.062 / n/a | False |
| `2p_model_poison_rxdelta_sketch_q4_ef` | 329177 | 84.98 | 84.98 | 0.00 | 44.00 | 10 / 0 | n/a / +0.012 | False |
| `2p_sketch_spoof_rxdelta_sketch_q4_ef` | 329177 | 81.83 | 81.83 | 0.00 | 0.00 | 23 / 2 | n/a / +0.051 | False |

Key defense and accuracy results:

1. **Residual error feedback improves benign accuracy by `+0.86` to `+0.99` percentage points.** Under benign `4p_none_rxdelta`, `q4_ef` reaches `90.89%` per-peer accuracy (`+0.096` benign cosine) vs. `89.90%` without error feedback (`+0.081` benign cosine), a `+0.99` percentage-point gain at the same `18.87 MB/round` wire budget. Under `model_poison`, `q4_ef` reaches `89.63%` vs. `88.77%` without error feedback (`+0.86` percentage points). Adding screening (`4p_none_rxdelta_sketch_q4_ef`) reaches `90.92%` (`91.40%` consensus, `5.67%` FPR, `0` quarantines), which stays within `0.49` percentage points of FP32 (`91.41%`).
2. **Raised `verify_tol_floor=0.25` prevents false rejections and keeps `sketch_spoof` at `0.00%` acceptance.** All `14` non-spoof runs finish with `0` verification rejections. Under `sketch_spoof`, Stage 1 commitment verification still rejects forgeries on round `0` and on probation re-probes (`6` checks on `4p`, `2` on `2p`), and Byzantine acceptance stays at `0.00%` on both `4`-peer (`90.19%` accuracy) and `2`-peer runs.
3. **`4p` `sender` strong attacks stay at `0.00%` acceptance while `rxdelta` probation passes with `mclip` protection.** Under `4p_model_poison_sender_sketch_q4_ef` and `4p_random_noise_sender_sketch_q4_ef`, peers quarantine the attacker for `60` checks and keep Byzantine acceptance at `0.00%` (`89.64%` and `89.76%` accuracy). Under `rxdelta + sketch + q4_ef` `model_poison`, quarantine holds Byzantine acceptance at `0.00%` for rounds `0` to `13`. When cooldown expires at round `14`, the attacker's isolated non-IID checkpoint scores slightly above threshold (`+0.0187` on `4p`, `+0.0273` on `2p`) and clears probation. Cumulative acceptance reaches `32.00%` (`4p`) and `44.00%` (`2p`), while model-space clipping (`mclip 2 r_i`) still bounds each accepted update and yields higher benign accuracy (`90.45%` on `4p`, `84.98%` vs. `81.58%` FP32 on `2p`).

---

## 4. Measurement limits and next steps

1. **Multi-node `ja` partition scope and single seed.** All `16` Ethernet measurements used `2`-peer and `4`-peer complete graphs on `ja3` and `ja4` (`open` `10`-minute partition) at seed `42`.
2. **Large-graph `20`-peer accuracy evaluation on `octave`.** Full `20`-peer, `3`-seed non-IID ResNet-18 accuracy runs (`quant_50k` and `screening_50k` in [experiments/phase2/suites.py](../../experiments/phase2/suites.py)) need to run on `octave` (`8` A100 GPUs) under an approved Slurm allocation to measure multi-seed `q4_ef` vs. `sketch + q4_ef` convergence on sparse random topologies.
