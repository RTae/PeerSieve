# PeerSieve contribution 2: 4-bit block compression with residual error feedback

This report evaluates asymmetric 4-bit block compression and residual error feedback on multi-node V100 distributed training over 1 Gb/s Ethernet, alone and paired with CountSketch pre-transfer screening. We compare 16 quantized V100 runs on `ja3` and `ja4` against 8 unscreened Phase 1 baselines from [motivation_report.md](../phase1/motivation_report.md) and 13 Contribution 1 screening runs from [screening_report.md](screening_report.md).

## Hardware, software, and protocol setup

All 16 runs ran on branch `feature/block-quantization-ef` at commit `28091bcb48c19233932fdf1cf8ba747348361f38` across five chained Slurm jobs, `329173` to `329177`, in partition `open` and account `a100`. Zero jobs failed and zero runs produced non-finite weights. Each round launches separate `PeerNode` processes from [src/distributed.py](../../src/distributed.py) over interface `enp68s0f0`, a 1 Gb/s Ethernet link with an MTU of 1500. Because jobs `329173`–`329177` ran before the post-merge fixes in `bafe5cc` (`transport.barrier()` end-of-round synchronization, `verify_tol=1e-3` option, and `peer_refused_ids` FPR exclusion), those 16 quantized JSON logs retain pre-barrier timings and pre-exclusion FPR alongside the refreshed Contribution 1 V100 reference (`1afe021` / `7e63532`), while the merged codebase applies all of those updates to Contribution 2 as well.

| Component | Configuration |
|---|---|
| Cluster nodes and Slurm jobs | `ja3` at `172.23.15.13` and `ja4` at `172.23.15.14`, Slurm jobs `329173`, `329174`, `329175`, `329176`, `329177` |
| GPUs | Two NVIDIA `Tesla V100-PCIE-16GB` GPUs on PCIe Gen3 x16 at `00000000:01:00.0`, 1 GPU per node |
| Driver and CUDA runtime | NVIDIA driver 525.116.04, CUDA 11.8 runtime |
| Software stack | Python 3.12.13, PyTorch `2.7.1+cu118`, `torchvision 0.22.1+cu118`, `networkx 3.7`, `typer 0.29.3` |
| Ethernet NIC | `enp68s0f0`, 1000 Mb/s, MTU 1500 |
| Training and defense setup | Pretrained ResNet-18 with 11,181,642 FP32 parameters, CIFAR-10 at 2,500 images per peer, `val=iid`, 25 rounds, seed 42 |
| TrustGraph settings | Validation `descent`, $-\nabla F_i$, `grad_clip_norm=10.0`, model-space clip `mclip 2 r_i`, threshold $\tau = 0.003$, `alpha=0.5` |
| CountSketch Stage 1 | 5 rows by 16,384 columns or 0.33 MB per neighbor, `sketch_margin=0.0`, `verify=True`, `verify_tol=0.05`, `quarantine_rounds=10`, `quarantine_streak=4` |
| 4-bit block quantization | Asymmetric `[0..15]` packing with `block_size=64`, global FP32 max scale, FP16 block `(vmin, scale)`, 6,289,708 B or 6.29 MB per tensor, `verify_tol_floor=0.25` |
| Error feedback | Neighbor-selective shadow state (`q4_ef` enabled or `q4_noef` disabled) |
| Committed datasets | [phase2_v100_quant_2node.json](../data/phase2_v100_quant_2node.json), [phase2_v100_screening_2node.json](../data/phase2_v100_screening_2node.json), [phase1_v100_distributed_2node.json](../data/phase1_v100_distributed_2node.json) |

We keep all five methodological distinctions from Phase 1 in [reproduce_report.md](../phase1/reproduce_report.md).

1. **Validation gradient sign.** Every run uses corrected `descent`, $-\nabla F_i$, instead of `ascent`, $+\nabla F_i$.
2. **Magnitude control.** Every run enables `grad_clip_norm=10.0` during local SGD and model-space receiver clipping `mclip 2 r_i`.
3. **Validation split.** Every run uses balanced `val=iid` with 250 stratified validation samples per peer instead of 10% local non-IID shards under `val=local`.
4. **Reference anchor.** We evaluate both `sender`, $\theta_j^{t+1/2} - \theta_j^t$, with two compressed tensors per neighbor totaling 12.58 MB, and receiver-anchored `rxdelta`, $\theta_j^{t+1/2} - \theta_i^t$, with one compressed tensor per neighbor totaling 6.29 MB.
5. **Accuracy and defense metrics.** Every run reports benign per-peer accuracy `Final Acc`, consensus parameter-average accuracy `Cons Acc`, cumulative FPR, and cumulative Byzantine acceptance.

## Compression format and selective error feedback

### Asymmetric 4-bit block layout

In [src/quant.py](../../src/quant.py), `quantize_pack_4bit` compresses each 11,181,642-parameter FP32 tensor in three stages. First, it divides the flattened tensor by a single global FP32 max-abs scale $g$ so small late-round residual deltas keep full FP16 range. Second, it splits the normalized tensor into 174,714 contiguous blocks of 64 weights, stores per-block FP16 `(vmin, scale)` metadata, and quantizes each weight to an unsigned 4-bit integer in `[0..15]`. Third, it packs two nibbles per `uint8` byte. That layout reduces each 44.73 MB FP32 tensor to 6,289,708 B, or 6.29 MB, for a 7.111x compression ratio. Sender and receiver reconstruct bit-identical FP32 values via `dequantize_unpack_4bit`.

### Selective neighbor shadow tracking and commitment tolerance

In [src/peer.py](../../src/peer.py), each sender keeps a per-neighbor shadow state `_tx_shadow[j]`, and each receiver keeps a matching `_rx_shadow[j]`. With residual error feedback enabled under `q4_ef`, sender `i` quantizes the increment relative to `_tx_shadow[j]`, adds the exact reconstructed increment into `_tx_shadow[j]`, and leaves unquantized error in the next round's difference `payload.post_model - _tx_shadow[j]`. When screening or quarantine skips an edge for a round, neither peer updates its shadow tensor on that edge, so sender and receiver states stay synchronized across multi-round quarantines. In `aggregate_received`, commitment verification raises the tolerance floor to `max(verify_tol, 0.25)` so normal 4-bit quantization error around 5% relative $L_2$ passes without false verification rejections while forged sketches still fail above 0.25.

### Bandwidth savings and round time definitions

Total `Bandwidth savings` compares actual received bytes from Stage 1 CountSketches plus compressed Stage 3 payloads against downloading unscreened FP32 payloads from every neighbor:

$$\text{Bandwidth savings (\%)} = 100 \times \left(1 - \frac{\text{Stage 1 CountSketch bytes} + \text{Compressed Stage 3 payload bytes}}{\text{Unscreened FP32 bytes}}\right)$$

Per-peer round time reports the median across 25 rounds of synchronized GPU compute, CountSketch screening, `quantize_pack_4bit` plus `dequantize_unpack_4bit` time $t_{\text{quant}}$, PCIe transfers, and multi-node TCP exchange over 1 Gb/s Ethernet:

$$\text{Round time} = \underbrace{t_{\text{train}} + t_{\text{val}} + t_{\text{agg}}}_{\text{V100 compute + verify}} + \underbrace{t_{\text{quant}} + t_{\text{screen}}}_{\text{Quant + CountSketch}} + \underbrace{t_{\text{D2H}} + t_{\text{H2D}}}_{\text{PCIe copies}} + \underbrace{t_{\text{TCP,sketch}} + t_{\text{TCP,payload}}}_{\text{1 Gb/s Ethernet}}$$

## 1. Bandwidth savings (Figure 10)

Figure 10 compares `Received traffic / round (MB)` across three configurations: unscreened FP32 from Phase 1, CountSketch screening with circuit-breaker quarantine from Contribution 1, and combined CountSketch screening plus 4-bit block compression with error feedback from Contribution 2. Across all 16 V100 runs, 4-bit block compression cuts receive traffic by 85.94% to 92.95% in 4-peer workloads and by 85.94% to 98.14% in 2-peer workloads.

![Fig. 10 4-Bit block compression and CountSketch bandwidth savings on V100](../figures/fig10-phase2-v100-quant-wire-savings.png)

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

Without CountSketch screening, compressing each accepted tensor from 44.73 MB to 6.29 MB reduces benign 4-peer `rxdelta` traffic from 134.18 MB to 18.87 MB per peer per round. That saves 85.94% and drops 25-round volume from 13.42 GB to 1.89 GB. Benign `sender` traffic drops from 268.36 MB to 37.74 MB per peer per round, from 26.84 GB to 3.77 GB over 25 rounds.

Screening and 4-bit compression combine on strong attacks. In 4-peer `sender` runs, Contribution 1 cut `model_poison` wire traffic to 134.57 MB per peer per round and `random_noise` wire traffic to 152.46 MB per peer per round. Adding 4-bit compression shrinks each remaining edge by 7.111x. Total `Received traffic / round` drops to 18.93 MB per peer per round, or 92.95% saved, on `model_poison`, and 20.77 MB per peer per round, or 92.26% saved, on `random_noise`.

On `sketch_spoof`, commitment verification quarantines the attacker across 69 checks in 4-peer training and 23 checks in 2-peer training, while 4-bit quantization compresses honest edges. Traffic drops from 134.18 MB to 12.72 MB per peer per round, or 90.52% saved, on 4-peer runs, and from 44.73 MB to 0.83 MB per peer per round, or 98.14% saved, on 2-peer runs. In `2p_model_poison_rxdelta_sketch_q4_ef`, 3.10 MB per peer per round exceeds Contribution 1's 0.33 MB per peer per round (where Stage 1 skips all 25 payloads at 0.00% Byzantine acceptance) because the attacker passes round-14 probation under `q4_ef` quantization error and sends compressed 6.29 MB tensors for rounds 14 to 24, still dropping 25-round volume from 1.12 GB to 0.08 GB.

## 2. Real 1 Gb/s Ethernet round time and quantization overhead (Figure 11)

Figure 11 compares median per-peer round time across Phase 1 unscreened FP32, Contribution 1 screening, and Contribution 2 4-bit compression on 1 Gb/s Ethernet on `enp68s0f0`.

![Fig. 11 Per-peer round time breakdown over 1 Gb/s Ethernet with 4-bit EF](../figures/fig11-phase2-v100-quant-ethernet-speedup.png)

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

*All timing rows report per-round medians across 25 rounds, and Compute sums training, validation gradient, and aggregation times. Each Round time column sums Compute, Quant, Screen, Sketch TCP, Payload TCP, and PCIe medians.*

Across 16 runs, GPU packing in `quantize_pack_4bit` plus unpacking in `dequantize_unpack_4bit` takes 0.000 to 0.007 s per peer per round on an unshared V100 in 2-peer runs and 0.011 to 0.041 s on a shared V100 in 4-peer runs with 2 peers per GPU. Peak allocated VRAM ranges from 1.77 to 2.48 GiB compared with 1.79 to 2.04 GiB in screened Contribution 1 runs because peers store one 11.18 million-parameter shadow tensor per active neighbor on CUDA.

Ethernet TCP plus PCIe copy time drops from 1.56 to 3.13 s in unscreened FP32 runs down to 0.125 to 0.443 s across all 4-peer quantized runs. In benign 4-peer `sender` training, screening and `q4_ef` cut median TCP time by 89.7%, from 3.082 s to 0.317 s, and cut median round time from 5.231 s to 2.518 s, or 51.9%. Under `model_poison` and `random_noise`, combined TCP time drops by 92.9%, from 3.082 s to 0.218 and 0.220 s. Median round time drops by 55.3% and 55.4%, from 5.188 and 5.196 s to 2.316 and 2.319 s, and 25-round wall time drops from 147.8 and 148.0 s to 77.8 and 78.3 s. Under `rxdelta` `sketch_spoof`, median TCP time drops to 0.122 s, so round time falls to 2.237 s, which is 38.3% faster than unscreened 3.627 s.

After Ethernet TCP plus PCIe time drops to 0.125 to 0.443 s, V100 local training and validation gradient compute takes 2.010 to 2.116 s, which equals 81% to 91% of 4-peer round time and 85% to 95% of 2-peer round time. In unscreened 4-peer benign `sender` (`4p_none_sender_q4_ef`), where peers exchange two compressed tensors per edge every round without screening, 4-bit compression still cuts round time by half from 5.231 s to 2.587 s.

## 3. Defense accuracy, error feedback ablation, and commitment verification

The table below summarizes accuracy, false positive rates, and Byzantine acceptance across all 16 multi-node V100 runs at seed 42.

| V100 run (seed 42, 25 rounds) | Slurm job | Per-peer accuracy (%) | Consensus accuracy (%) | FPR (%) | Byzantine accept (%) | Quarantined / verify rejected | Cosines (benign / Byzantine) | `NaN` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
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

Residual error feedback improves accuracy by +0.86 to +0.99 percentage points at identical byte counts. Under benign `4p_none_rxdelta`, `q4_ef` reaches 90.89% per-peer accuracy with +0.096 mean benign cosine, compared with 89.90% and +0.081 without error feedback at the same 18.87 MB per peer per round traffic. Under `model_poison`, `q4_ef` reaches 89.63% compared with 88.77% without error feedback. Adding screening in `4p_none_rxdelta_sketch_q4_ef` reaches 90.92% per-peer accuracy and 91.40% consensus accuracy with 5.67% FPR and 0 quarantines, within 0.76 percentage points of Contribution 1 FP32's 91.68%.

Raising the verification tolerance floor with `verify_tol_floor=0.25` prevents false rejections across all 14 non-spoof runs, which finish with 0 verification rejections. Under `sketch_spoof`, Stage 1 commitment verification still rejects forgeries on round 0 and on probation checks across 6 rejections in 4-peer runs and 2 in 2-peer runs. Byzantine acceptance stays at 0.00% on both 4-peer training at 90.19% accuracy and 2-peer training at 81.83% accuracy.

Under `4p_model_poison_sender_sketch_q4_ef` and `4p_random_noise_sender_sketch_q4_ef`, peers quarantine the attacker across 60 checks and hold Byzantine acceptance at 0.00%. Those runs reach 89.64% and 89.76% per-peer accuracy. Under `rxdelta` plus `sketch` and `q4_ef` on `model_poison`, quarantine holds Byzantine acceptance at 0.00% for rounds 0 to 13. When cooldown expires at round 14, the attacker's isolated non-IID checkpoint scores +0.0187 on 4-peer training and +0.0273 on 2-peer training against the 0.003 threshold and clears probation. Cumulative Byzantine acceptance reaches 32.00% in 4-peer training and 44.00% in 2-peer training, while model-space clipping `mclip 2 r_i` bounds each accepted update and raises benign accuracy to 90.45% on 4-peer runs and 84.98% on 2-peer runs, compared with 81.58% in 2-peer FP32.

## 4. Measurement limits and next steps

All 16 Ethernet runs test 2-peer and 4-peer complete graphs at seed 42 within the 10-minute `open` partition limit on `ja3` and `ja4`. With all 84 20-peer, 3-seed screening runs (`screening_50k`, `screening_50k_sender`, and `screening_margin_sweep`) now completed on `octave` in [screening_report.md](screening_report.md), only the 20-peer, 3-seed non-IID ResNet-18 `quant_50k` suite in [experiments/phase2/suites.py](../../experiments/phase2/suites.py) remains to run on `octave`'s 8 A100 GPUs under an approved Slurm allocation to compare `q4_ef` and `sketch` plus `q4_ef` convergence on sparse random graphs.
