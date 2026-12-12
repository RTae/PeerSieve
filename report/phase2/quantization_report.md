# PeerSieve contribution 2: 4-bit block compression with residual error feedback

This report evaluates asymmetric 4-bit block compression with residual error feedback, alone and paired with CountSketch pre-transfer screening, across both flat v1 and per-layer PeerSieve v2 formats on two testbeds. On a two-node V100 testbed connected by 1 Gb/s Ethernet, we run 16 Contribution 2 v1 distributed runs plus 12 PeerSieve v2 per-layer 4-bit runs, and compare them against the 8 unscreened Phase 1 baselines in [motivation_report.md](../phase1/motivation_report.md) and the Contribution 1 screening runs in [screening_report.md](screening_report.md). On an 8-GPU A100 server, we run all 30 full 20-peer, 3-seed 50k CIFAR-10 ResNet-18 `quant_50k` evaluations plus all 84 PeerSieve v2 runs across `v2_50k` (36 runs), `v2_baselines_50k` (36 runs), and `v2_adaptive_50k` (12 runs) under `LocalTransport`. All runs finished with zero non-finite weights.

## Hardware, software, and protocol setup

All 16 v1 and 12 v2 V100 distributed runs use [src/distributed.py](../../src/distributed.py) over 1 Gb/s Ethernet (MTU 1500) with end-of-round barrier synchronization, `verify_tol=1e-3`, reciprocal choking, `peer_refused_ids` FPR exclusion, and direct quantization of single-round `sender` `update` vectors. All 20-peer 50k evaluations run under `LocalTransport` across 8 A100 GPUs.

| Component | Two-node V100 Ethernet | 20-peer 50k A100 |
|---|---|---|
| Execution mode | Distributed TCP over 1 Gb/s Ethernet (`1000 Mb/s`, MTU 1500), 1 GPU/server | 8 parallel workers over `LocalTransport` |
| GPUs and PCIe | Two `Tesla V100-PCIE-16GB` (PCIe Gen3 x16, 1 GPU/server) | Eight `NVIDIA A100-PCIE-40GB` (PCIe Gen4 x16) |
| Driver and CUDA runtime | NVIDIA driver `525.116.04`, CUDA `11.8` | NVIDIA driver `610.57.04`, CUDA `13.2` |
| Software stack | Python 3.12.13, PyTorch `2.7.1+cu118`, `torchvision 0.22.1+cu118`, `networkx 3.7`, `typer 0.29.3` | Python 3.12.13, PyTorch `2.15.0+cu132`, `torchvision 0.29.2+cu132`, `networkx 3.7`, `typer 0.29.3` |
| Training and defense setup | Pretrained ResNet-18 (11,181,642 parameters), CIFAR-10 at 2,500 images/peer, `val=iid`, 25 rounds, seed `42` | Pretrained ResNet-18 (11,181,642 parameters), CIFAR-10 at 2,500 images/peer, `val=iid`, 25 rounds, seeds `42,43,44` |
| TrustGraph settings | Validation `descent`, $-\nabla F_i$, `grad_clip_norm=10.0`, `mclip 2 r_i`, threshold $\tau = 0.003$, `alpha=0.5` | Same settings on 20-peer random graphs ($p=0.3$, 30% Byzantine) |
| CountSketch Stage 1 | 5 rows by 16,384 columns (0.33 MB/neighbor), `sketch_margin=0.0`, `verify=True`, `verify_tol=1e-3`, `quarantine_rounds=10`, `quarantine_streak=4` | Same settings |
| 4-bit block quantization | Asymmetric `[0..15]`, `block_size=64`, global FP32 max scale, FP16 block `(vmin, scale)`, 6.29 MB/tensor (v1) or 6.32 MB/tensor (v2), `q4_ef` and `q4_noef` | Same format with `q4_ef`, `sketch` + `q4_ef`, `INT8`, and matched-budget `Top-k` |
| Datasets | [phase2_v100_quant_2node.json](../data/phase2_v100_quant_2node.json), [phase2_v2_v100_2node.json](../data/phase2_v2_v100_2node.json) | [phase2_octave_quant_50k_3seed.json](../data/phase2_octave_quant_50k_3seed.json) (v1), [phase2_v2_octave_50k_3seed.json](../data/phase2_v2_octave_50k_3seed.json) (v2, 84 runs) |

We keep all five methodological distinctions from Phase 1 in [reproduce_report.md](../phase1/reproduce_report.md).

1. **Validation gradient sign.** Every run uses corrected `descent`, $-\nabla F_i$, instead of `ascent`, $+\nabla F_i$.
2. **Magnitude control.** Every run enables `grad_clip_norm=10.0` during local SGD and model-space receiver clipping `mclip 2 r_i`.
3. **Validation split.** Every run uses balanced `val=iid` with 250 stratified validation samples per peer instead of 10% local non-IID shards under `val=local`.
4. **Reference anchor.** On V100 Ethernet, we test both `sender`, $\theta_j^{t+1/2} - \theta_j^t$, with two compressed tensors per neighbor totaling 12.58 MB, and receiver-anchored `rxdelta`, $\theta_j^{t+1/2} - \theta_i^t$, with one compressed tensor per neighbor totaling 6.29 MB. On the 20-peer 50k A100 evaluations (`quant_50k` and PeerSieve v2 suites), all runs use `rxdelta`.
5. **Accuracy and defense metrics.** Every run reports benign per-peer accuracy `Final Acc`, consensus parameter-average accuracy `Cons Acc`, cumulative FPR, and cumulative Byzantine acceptance.

## Compression format and selective error feedback

### Asymmetric 4-bit block layout

In [src/quant.py](../../src/quant.py), `quantize_pack_4bit` compresses each 11,181,642-parameter FP32 tensor in three stages. First, it divides the flattened tensor by a single global FP32 max-abs scale $g$ so late-round residual deltas keep full FP16 range. Second, it splits the normalized tensor into 174,714 contiguous blocks of 64 weights, stores per-block FP16 `(vmin, scale)` metadata, and quantizes each weight to an unsigned 4-bit integer in `[0..15]`. Third, it packs two nibbles per `uint8` byte. That layout reduces each 44.73 MB FP32 tensor to 6,289,708 B, or 6.29 MB, for a 7.111x compression ratio. Sender and receiver reconstruct bit-identical FP32 values via `dequantize_unpack_4bit`.

### Selective neighbor shadow tracking and commitment tolerance

In [src/peer.py](../../src/peer.py), each sender tracks one per-neighbor state tensor for `post_model` compression. It stores `_tx_shadow[j]` under `q4_ef` or `_tx_exact_last[j]` under `q4_noef`, so `noef` does not allocate duplicate `_tx_shadow` tensors. Each receiver maintains a matching `_rx_shadow[j]`. With residual error feedback (`q4_ef`), sender `i` quantizes `payload.post_model - _tx_shadow[j]`, adds the exact reconstructed increment into `_tx_shadow[j]`, and carries the quantization residual into the next round. When screening or quarantine skips an edge for a round, neither peer updates its shadow tensor on that edge, so sender and receiver states stay synchronized across multi-round quarantines. In `sender` mode, `compress_for_neighbors` quantizes the single-round `payload.update` vector directly without error feedback across skipped rounds, so stale update residuals do not trip commitment verification after cosine LR decay. In `aggregate_received`, commitment verification uses `max(verify_tol, 0.25)`, which lets normal 4-bit quantization noise pass while rejecting forged sketches above 0.25.

### Bandwidth savings and round time definitions

Total `Bandwidth savings` compares actual received bytes from Stage 1 CountSketches plus compressed Stage 3 payloads against downloading unscreened FP32 payloads from every neighbor:

$$\text{Bandwidth savings (\%)} = 100 \times \left(1 - \frac{\text{Stage 1 CountSketch bytes} + \text{Compressed Stage 3 payload bytes}}{\text{Unscreened FP32 bytes}}\right)$$

Per-peer round time reports the median across 25 rounds of synchronized GPU compute, CountSketch screening, `quantize_pack_4bit` plus `dequantize_unpack_4bit` time $t_{\text{quant}}$, PCIe transfers, and multi-node TCP exchange over 1 Gb/s Ethernet:

$$\text{Round time} = \underbrace{t_{\text{train}} + t_{\text{val}} + t_{\text{agg}}}_{\text{GPU compute + verify}} + \underbrace{t_{\text{quant}} + t_{\text{screen}}}_{\text{Quant + CountSketch}} + \underbrace{t_{\text{D2H}} + t_{\text{H2D}}}_{\text{PCIe copies}} + \underbrace{t_{\text{TCP,sketch}} + t_{\text{TCP,payload}}}_{\text{1 Gb/s Ethernet}}$$

## 1. Multi-node V100 bandwidth savings (Figure 10)

Figure 10 compares `Received traffic / round (MB)` across three configurations: unscreened FP32 from Phase 1, CountSketch screening with circuit-breaker quarantine from Contribution 1, and combined CountSketch screening plus 4-bit block compression with error feedback from Contribution 2. Across all 16 V100 runs, 4-bit block compression cuts receive traffic by 85.94% to 93.20% in 4-peer workloads and by 85.94% to 98.14% in 2-peer workloads.

![Fig. 10 4-bit block compression and CountSketch bandwidth savings on V100](../figures/fig10-phase2-v100-quant-wire-savings.png)

| V100 run (2 servers, 25 rounds) | Peers / degree | Compression / screening | Unscreened FP32 (MB/round) | Actual traffic (MB/round) | Total bandwidth saved (%) | 25-round total (GB, unscreened to actual) | Quarantined / verify rejected |
|---|---|---|---:|---:|---:|---:|---:|
| `4p_none_rxdelta_q4_ef` | 4 / 3 | `q4_ef` only | 134.18 | 18.87 | 85.94 | 13.42 to 1.89 | 0 / 0 |
| `4p_none_rxdelta_q4_noef` | 4 / 3 | `q4_noef` only | 134.18 | 18.87 | 85.94 | 13.42 to 1.89 | 0 / 0 |
| `4p_none_rxdelta_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 134.18 | 18.85 | 85.95 | 13.42 to 1.88 | 0 / 0 |
| `4p_none_sender_q4_ef` | 4 / 3 | `q4_ef` only | 268.36 | 37.74 | 85.94 | 26.84 to 3.77 | 0 / 0 |
| `4p_none_sender_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 268.36 | 27.90 | 89.60 | 26.84 to 2.79 | 7 / 0 |
| `4p_label_flip_sender_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 268.36 | 22.62 | 91.57 | 20.13 to 1.70 | 17 / 0 |
| `4p_model_poison_sender_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 268.36 | 21.28 | 92.07 | 20.13 to 1.60 | 49 / 0 |
| `4p_random_noise_sender_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 268.36 | 18.26 | 93.20 | 20.13 to 1.37 | 60 / 0 |
| `4p_model_poison_rxdelta_q4_ef` | 4 / 3 | `q4_ef` only | 134.18 | 18.87 | 85.94 | 10.06 to 1.42 | 0 / 0 |
| `4p_model_poison_rxdelta_q4_noef` | 4 / 3 | `q4_noef` only | 134.18 | 18.87 | 85.94 | 10.06 to 1.42 | 0 / 0 |
| `4p_model_poison_rxdelta_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 134.18 | 13.31 | 90.08 | 10.06 to 1.00 | 50 / 0 |
| `4p_sketch_spoof_rxdelta_sketch_q4_ef` | 4 / 3 | `sketch` + `q4_ef` | 134.18 | 12.98 | 90.33 | 10.06 to 0.97 | 69 / 6 |
| `2p_none_rxdelta_q4_ef` | 2 / 1 | `q4_ef` only | 44.73 | 6.29 | 85.94 | 2.24 to 0.31 | 0 / 0 |
| `2p_none_sender_sketch_q4_ef` | 2 / 1 | `sketch` + `q4_ef` | 89.45 | 10.64 | 88.10 | 4.47 to 0.53 | 0 / 0 |
| `2p_model_poison_rxdelta_sketch_q4_ef` | 2 / 1 | `sketch` + `q4_ef` | 44.73 | 3.10 | 93.08 | 1.12 to 0.08 | 10 / 0 |
| `2p_sketch_spoof_rxdelta_sketch_q4_ef` | 2 / 1 | `sketch` + `q4_ef` | 44.73 | 0.83 | 98.14 | 1.12 to 0.02 | 23 / 2 |

Without CountSketch screening, compressing each accepted tensor from 44.73 MB to 6.29 MB reduces benign 4-peer `rxdelta` traffic from 134.18 MB to 18.87 MB per peer per round. That saves 85.94% and drops 25-round volume from 13.42 GB to 1.89 GB. Benign `sender` traffic drops from 268.36 MB to 37.74 MB per peer per round, from 26.84 GB to 3.77 GB over 25 rounds.

Screening and 4-bit compression combine on strong attacks. In 4-peer `sender` runs, Contribution 1 cut `model_poison` wire traffic to 134.57 MB per peer per round and `random_noise` wire traffic to 152.46 MB per peer per round. Adding 4-bit compression shrinks each remaining edge by 7.111x. Total `Received traffic / round` drops to 21.28 MB per peer per round, or 92.07% saved, on `model_poison`, and 18.26 MB per peer per round, or 93.20% saved, on `random_noise`.

On `sketch_spoof`, commitment verification quarantines the attacker across 69 checks in 4-peer training and 23 checks in 2-peer training, while 4-bit quantization compresses honest edges. Traffic drops from 134.18 MB to 12.98 MB per peer per round (90.33% saved) on 4-peer runs, and from 44.73 MB to 0.83 MB per peer per round (98.14% saved) on 2-peer runs. In `2p_model_poison_rxdelta_sketch_q4_ef`, receive traffic is 3.10 MB per peer per round compared with Contribution 1's 0.33 MB, where Stage 1 skipped all 25 payloads at 0.00% Byzantine acceptance. Under `q4_ef`, quantization error lets the attacker pass round-14 probation and send compressed 6.29 MB tensors on rounds 14 to 24, though 25-round volume still drops from 1.12 GB to 0.08 GB.

## 2. Real 1 Gb/s Ethernet round time and quantization overhead (Figure 11)

Figure 11 compares median per-peer round time across Phase 1 unscreened FP32, Contribution 1 screening, and Contribution 2 4-bit compression over 1 Gb/s Ethernet.

![Fig. 11 Per-peer round time breakdown over 1 Gb/s Ethernet with 4-bit EF](../figures/fig11-phase2-v100-quant-ethernet-speedup.png)

| V100 run (2 servers, 25 rounds) | Compute (s) | Quant (s) | Screen (s) | Sketch TCP (s) | Payload TCP (s) | PCIe `D2H+H2D` (s) | Total TCP median [min..max] (s) | Round time (s) | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `4p_none_rxdelta_q4_ef` | 2.110 | 0.022 | 0.000 | 0.000 | 0.216 | 0.004 | 0.216 [0.20..0.22] | 2.352 | 102.8 |
| `4p_none_rxdelta_q4_noef` | 2.106 | 0.021 | 0.000 | 0.000 | 0.205 | 0.004 | 0.205 [0.20..0.22] | 2.335 | 81.7 |
| `4p_none_rxdelta_sketch_q4_ef` | 2.137 | 0.020 | 0.099 | 0.013 | 0.214 | 0.005 | 0.227 [0.17..0.23] | 2.488 | 85.2 |
| `4p_none_sender_q4_ef` | 2.108 | 0.039 | 0.000 | 0.000 | 0.433 | 0.008 | 0.433 [0.42..0.43] | 2.587 | 88.0 |
| `4p_none_sender_sketch_q4_ef` | 2.125 | 0.023 | 0.091 | 0.013 | 0.325 | 0.007 | 0.337 [0.18..0.45] | 2.583 | 88.9 |
| `4p_label_flip_sender_sketch_q4_ef` | 2.111 | 0.022 | 0.087 | 0.014 | 0.326 | 0.006 | 0.339 [0.29..0.45] | 2.565 | 106.6 |
| `4p_model_poison_sender_sketch_q4_ef` | 2.100 | 0.020 | 0.075 | 0.014 | 0.216 | 0.006 | 0.230 [0.11..0.42] | 2.431 | 83.9 |
| `4p_random_noise_sender_sketch_q4_ef` | 2.081 | 0.012 | 0.089 | 0.014 | 0.188 | 0.003 | 0.202 [0.11..0.44] | 2.387 | 84.2 |
| `4p_model_poison_rxdelta_q4_ef` | 2.076 | 0.019 | 0.000 | 0.000 | 0.217 | 0.004 | 0.217 [0.21..0.22] | 2.316 | 81.4 |
| `4p_model_poison_rxdelta_q4_noef` | 2.075 | 0.018 | 0.000 | 0.000 | 0.217 | 0.004 | 0.217 [0.20..0.22] | 2.315 | 81.1 |
| `4p_model_poison_rxdelta_sketch_q4_ef` | 2.098 | 0.012 | 0.082 | 0.015 | 0.131 | 0.003 | 0.147 [0.11..0.21] | 2.341 | 82.4 |
| `4p_sketch_spoof_rxdelta_sketch_q4_ef` | 2.101 | 0.011 | 0.082 | 0.015 | 0.108 | 0.003 | 0.123 [0.06..0.23] | 2.321 | 81.0 |
| `2p_none_rxdelta_q4_ef` | 0.928 | 0.004 | 0.000 | 0.000 | 0.055 | 0.001 | 0.055 [0.05..0.07] | 0.988 | 38.5 |
| `2p_none_sender_sketch_q4_ef` | 0.932 | 0.007 | 0.042 | 0.005 | 0.108 | 0.002 | 0.113 [0.00..0.12] | 1.097 | 41.3 |
| `2p_model_poison_rxdelta_sketch_q4_ef` | 0.931 | 0.002 | 0.046 | 0.004 | 0.044 | 0.001 | 0.049 [0.00..0.07] | 1.028 | 39.3 |
| `2p_sketch_spoof_rxdelta_sketch_q4_ef` | 0.929 | 0.000 | 0.038 | 0.004 | 0.000 | 0.000 | 0.004 [0.00..0.07] | 0.972 | 38.4 |

*All timing rows report per-round medians across 25 rounds, and Compute sums training, validation gradient, and aggregation times. Each Round time column sums Compute, Quant, Screen, Sketch TCP, Payload TCP, and PCIe medians.*

Across 16 runs, GPU packing in `quantize_pack_4bit` plus unpacking in `dequantize_unpack_4bit` takes 0.000 to 0.007 s per peer per round on an unshared V100 in 2-peer runs. On a shared V100 with 2 peers per GPU in 4-peer runs, it takes 0.011 to 0.039 s. Peak allocated VRAM ranges from 1.77 to 2.36 GiB (1808 to 2414 MiB). Because `q4_noef` skips allocating `_tx_shadow`, both `q4_ef` and `q4_noef` hold `_rx_shadow` plus one 11.18M-parameter sender state per active neighbor at 2.04 GiB (2089 MiB) in 4-peer `rxdelta` runs. Adding CountSketch hash tables or two-vector `sender` compression raises peak VRAM to 2.20 to 2.36 GiB.

Ethernet TCP plus PCIe copy time drops from 1.56 to 3.13 s in unscreened FP32 runs down to 0.126 to 0.441 s across all 4-peer quantized runs. In benign 4-peer `sender` training, screening and `q4_ef` cut median TCP time by 89.1% (from 3.082 s to 0.337 s) and cut median round time by 50.6% (from 5.231 s to 2.583 s). In `4p_none_rxdelta_q4_ef`, first-round startup overhead inflated total wall time to 102.8 s even though its per-round median stayed at 2.352 s. Under `model_poison` and `random_noise` in `sender` mode, combined TCP time drops by 92.5% and 93.5%, from 3.082 s to 0.230 s and 0.202 s. Median round time drops by 53.1% and 54.1% (from 5.188 s and 5.196 s to 2.431 s and 2.387 s), and 25-round wall time drops from 147.8 s and 148.0 s to 83.9 s and 84.2 s. Under `rxdelta` `sketch_spoof`, median TCP time drops by 92.0% to 0.123 s, so round time falls to 2.321 s, which is 36.0% faster than unscreened 3.627 s.

Once Ethernet TCP plus PCIe time drops to 0.126 to 0.441 s, V100 local training and validation gradient compute takes 2.075 to 2.137 s. That is 81.5% to 90.6% of 4-peer round time and 85.0% to 95.6% of 2-peer round time. In unscreened 4-peer benign `sender` (`4p_none_sender_q4_ef`), where peers exchange two compressed tensors per edge every round without screening, 4-bit compression cuts round time in half from 5.231 s to 2.587 s.

## 3. V100 defense accuracy, error feedback ablation, and commitment verification

The table below summarizes accuracy, false positive rates, and Byzantine acceptance across all 16 multi-node V100 runs at seed 42.

| V100 run (seed 42, 25 rounds) | Per-peer accuracy (%) | Consensus accuracy (%) | FPR (%) | Byzantine accept (%) | Quarantined / verify rejected | Cosines (benign / Byzantine) | `NaN` |
|---|---:|---:|---:|---:|---:|---:|---|
| `4p_none_rxdelta_q4_ef` | 91.50 | 91.85 | 5.00 | 0.00 | 0 / 0 | +0.093 / n/a | False |
| `4p_none_rxdelta_q4_noef` | 89.76 | 91.27 | 2.00 | 0.00 | 0 / 0 | +0.083 / n/a | False |
| `4p_none_rxdelta_sketch_q4_ef` | 91.18 | 91.79 | 5.67 | 0.00 | 0 / 0 | +0.100 / n/a | False |
| `4p_none_sender_q4_ef` | 90.75 | 91.81 | 25.33 | 0.00 | 0 / 0 | +0.041 / n/a | False |
| `4p_none_sender_sketch_q4_ef` | 90.42 | 91.52 | 30.43 | 0.00 | 7 / 0 | +0.092 / n/a | False |
| `4p_label_flip_sender_sketch_q4_ef` | 89.86 | 90.72 | 30.67 | 28.00 | 17 / 0 | +0.130 / +0.028 | False |
| `4p_model_poison_sender_sketch_q4_ef` | 89.64 | 90.48 | 24.67 | 9.33 | 49 / 0 | +0.145 / +0.044 | False |
| `4p_random_noise_sender_sketch_q4_ef` | 89.63 | 90.46 | 35.33 | 0.00 | 60 / 0 | +0.127 / -0.000 | False |
| `4p_model_poison_rxdelta_q4_ef` | 90.11 | 90.49 | 7.33 | 2.67 | 0 / 0 | +0.111 / -0.078 | False |
| `4p_model_poison_rxdelta_q4_noef` | 88.88 | 90.16 | 4.67 | 0.00 | 0 / 0 | +0.095 / -0.055 | False |
| `4p_model_poison_rxdelta_sketch_q4_ef` | 90.55 | 90.78 | 8.67 | 12.00 | 50 / 0 | +0.130 / +0.020 | False |
| `4p_sketch_spoof_rxdelta_sketch_q4_ef` | 89.76 | 90.39 | 12.00 | 0.00 | 69 / 6 | +0.127 / n/a | False |
| `2p_none_rxdelta_q4_ef` | 90.38 | 90.37 | 18.00 | 0.00 | 0 / 0 | +0.093 / n/a | False |
| `2p_none_sender_sketch_q4_ef` | 88.28 | 90.04 | 20.00 | 0.00 | 0 / 0 | +0.077 / n/a | False |
| `2p_model_poison_rxdelta_sketch_q4_ef` | 84.45 | 84.45 | 0.00 | 44.00 | 10 / 0 | n/a / +0.048 | False |
| `2p_sketch_spoof_rxdelta_sketch_q4_ef` | 81.87 | 81.87 | 0.00 | 0.00 | 23 / 2 | n/a / n/a | False |

*Exact Stage 3 cosines exclude neighbors skipped in Stage 1, rejected by verification, or quarantined (`n/a` when no Byzantine payload reached exact Stage 3 scoring), so screened runs report higher conditional means than unscreened runs.*

Residual error feedback improves accuracy by +1.23 to +1.74 percentage points at identical byte counts. Under benign `4p_none_rxdelta`, `q4_ef` reaches 91.50% per-peer accuracy with +0.093 mean benign cosine, compared with 89.76% and +0.083 without error feedback at the same 18.87 MB per peer per round traffic. Under `model_poison`, `q4_ef` reaches 90.11% compared with 88.88% without error feedback. Adding screening in `4p_none_rxdelta_sketch_q4_ef` reaches 91.18% per-peer accuracy and 91.79% consensus accuracy with 5.67% FPR and 0 quarantines, within 0.50 percentage points of Contribution 1 FP32's 91.68%. Direct quantization of single-round `sender` `update` vectors plus reciprocal choking holds `4p_none_sender_sketch_q4_ef` at 30.43% FPR (7 quarantines, 1 peer-refused edge excluded from FPR) and 90.42% `Final Acc`.

Raising the verification tolerance floor with `verify_tol_floor=0.25` prevents false rejections across all 14 non-spoof V100 runs, which finish with 0 verification rejections. Under `sketch_spoof`, Stage 1 commitment verification still rejects forgeries on round 0 and on probation checks across 6 rejections in 4-peer training and 2 in 2-peer training. Byzantine acceptance stays at 0.00% on both 4-peer training at 89.76% accuracy and 2-peer training at 81.87% accuracy.

Under `4p_random_noise_sender_sketch_q4_ef`, peers quarantine the attacker across 60 checks, hold Byzantine acceptance at 0.00%, and reach 89.63% accuracy. Under `4p_model_poison_sender_sketch_q4_ef`, `model_poison` reaches 89.64% accuracy with 9.33% Byzantine acceptance. Under `rxdelta` plus `sketch` and `q4_ef` on `model_poison`, quarantine holds Byzantine acceptance at 0.00% for rounds 0 to 13. When cooldown expires at round 14, the attacker's isolated non-IID checkpoint scores +0.0060 on 4-peer training and +0.0128 on 2-peer training against the 0.003 threshold and clears probation. Cumulative Byzantine acceptance reaches 12.00% in 4-peer training, with 90.55% accuracy compared with Contribution 1 FP32's 90.73%. In 2-peer training, Byzantine acceptance reaches 44.00%, with 84.45% accuracy compared with 82.09% in Contribution 1 FP32 and 81.58% in Phase 1 unscreened FP32.

## 4. Full 20-peer 50k evaluation (Figure 12)

We ran all 30 configurations of the `quant_50k` suite in `rxdelta` mode across 8 A100 GPUs to test sparse 20-peer Erdős-Rényi convergence (`p=0.3`, 30% Byzantine peers, seeds `42`, `43`, and `44`). All 30 runs finished with zero `NaN` weights. Individual runs took 240.7 to 466.3 s (median 299.5 s) and used 17.54 to 20.65 GiB of peak allocated VRAM when packing 20 peers on one A100. Figure 12 compares 20-peer wire traffic and final benign accuracy across all four variants (`FP32 Unscreened`, `C1: CountSketch Screen`, `C2: 4-bit EF Only`, and `C2: Sketch + 4-bit EF`).

![Fig. 12 Full 20-peer 50k CountSketch + 4-bit EF bandwidth and convergence](../figures/fig12-phase2-octave-50k-quant.png)

| Attack (30% Byzantine, `rxdelta`, 3 seeds) | Variant | Final Acc (%) | Cons Acc (%) | FPR (%) | Byzantine accept (%) | Wire / round (MB) | Bandwidth saved (%) | Quarantined / verify rejected (mean/seed) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | `q4_ef` | 91.57 ± 0.13 | 92.74 ± 0.37 | 7.29 ± 0.57 | 0.00 ± 0.00 | 40.67 | 85.94 ± 0.00 | 0.0 / 0.0 |
| `none` | `sketch` + `q4_ef` | 91.63 ± 0.20 | 92.71 ± 0.30 | 10.57 ± 0.60 | 0.00 ± 0.00 | 38.78 | 86.60 ± 0.06 | 35.0 / 0.0 |
| `label_flip_all` | `q4_ef` | 90.07 ± 0.93 | 92.18 ± 0.28 | 7.31 ± 1.09 | 71.93 ± 9.88 | 38.64 | 85.94 ± 0.00 | 0.0 / 0.0 |
| `label_flip_all` | `sketch` + `q4_ef` | 90.02 ± 0.98 | 92.15 ± 0.40 | 9.68 ± 1.46 | 63.34 ± 13.71 | 33.19 | 87.91 ± 0.83 | 88.3 / 0.0 |
| `model_poison` | `q4_ef` | 89.90 ± 0.71 | 91.36 ± 0.49 | 8.86 ± 1.21 | 44.43 ± 9.15 | 38.64 | 85.94 ± 0.00 | 0.0 / 0.0 |
| `model_poison` | `sketch` + `q4_ef` | 90.19 ± 0.69 | 91.74 ± 0.34 | 13.01 ± 1.64 | 24.26 ± 7.01 | 26.52 | 90.33 ± 1.05 | 459.3 / 7.7 |
| `random_noise` | `q4_ef` | 90.21 ± 1.00 | 92.09 ± 0.40 | 8.84 ± 0.77 | 0.00 ± 0.00 | 38.64 | 85.94 ± 0.00 | 0.0 / 0.0 |
| `random_noise` | `sketch` + `q4_ef` | 90.15 ± 0.90 | 92.09 ± 0.46 | 12.00 ± 1.02 | 0.00 ± 0.00 | 23.95 | 91.27 ± 0.96 | 667.7 / 0.0 |
| `sketch_spoof` | `q4_ef` | 89.90 ± 0.71 | 91.36 ± 0.49 | 8.86 ± 1.21 | 44.43 ± 9.15 | 38.64 | 85.94 ± 0.00 | 0.0 / 0.0 |
| `sketch_spoof` | `sketch` + `q4_ef` | 90.15 ± 0.90 | 92.09 ± 0.46 | 12.00 ± 1.02 | 0.00 ± 0.00 | 24.56 | 91.05 ± 0.88 | 765.7 / 65.3 |

The 30 sparse-graph runs show four results:

1. **Accuracy within 0.68 percentage points at 6.5x to 6.8x smaller wire traffic than Contribution 1 FP32.** Under benign training, `sketch` + `q4_ef` reaches 91.63 ± 0.20% `Final Acc` and 92.71% `Cons Acc` at 38.78 MB/round. That is within 0.30 percentage points of Contribution 1 FP32's 91.93 ± 0.13% at 263.71 MB/round and 0.32 percentage points of unscreened FP32's 91.95% at 289.23 MB/round. Across all four attacks, `sketch` + `q4_ef` stays within 0.43 to 0.68 percentage points of Contribution 1 FP32 accuracy (90.02% to 90.19% compared with 90.49% to 90.87%) and cuts total traffic by 87.91% to 91.27% (23.95 to 33.19 MB/round).
2. **Spoof resistance with 4-bit compression.** Without screening (`q4_ef` only), `sketch_spoof` behaves like `model_poison` and leaks 44.43 ± 9.15% Byzantine acceptance at 89.90% accuracy. Adding CountSketch screening (`sketch` + `q4_ef`) rejects 65.3 forged payloads per seed on average (196 across 3 seeds) and quarantines attackers across 765.7 checks per seed. Byzantine acceptance drops to 0.00 ± 0.00%, `Cons Acc` rises from 91.36% to 92.09%, and wire traffic drops by 91.05% (24.56 compared with 274.75 MB/round).
3. **Combined screening and compression under `model_poison`.** Adding CountSketch screening to `q4_ef` lowers `model_poison` Byzantine acceptance by 20.17 percentage points (from 44.43% to 24.26%). It also raises `Final Acc` from 89.90% to 90.19% and cuts wire traffic from 38.64 to 26.52 MB/round (90.33% saved). An average of 7.7 edges per seed (23 across 3 seeds) fail commitment verification during post-cooldown probation on rounds 14 to 22 without raising benign round FPR (which stays at 8.89% across rounds 14 to 17 on seed 42). Benign `none`, `label_flip_all`, and `random_noise` finish with 0 verification rejections across all 3 seeds.
4. **Compute overhead on sparse random graphs.** Across 20 peers, GPU quantization plus dequantization takes a 0.006 to 0.015 s median per peer per round (3-seed means of 0.007 to 0.014 s). That totals 0.13 to 0.30 s across all 20 peers out of 9.6 to 18.7 s per round on one A100 worker, or under 2% of round runtime. Under `LocalTransport`, the simulator skips encoding benign-to-attacker edges on omniscient attacks, which explains why `model_poison`, `random_noise`, and `sketch_spoof` measured 0.007 to 0.010 s compared with 0.012 to 0.014 s on `none` and `label_flip_all`.

## 5. PeerSieve v2 per-layer 4-bit compression, analytical verification, and probation checks (Figures 13 and 15)

Flat 4-bit quantization in Sections 1 to 4 left three concrete gaps: mixing BatchNorm scales and biases into 64-element blocks alongside convolution weights cost 0.18 to 1.13 percentage points of per-peer accuracy across 8 of 9 matched 4-peer V100 runs (0.20 to 0.82 percentage points of consensus accuracy across all 9) and 0.30 to 0.68 percentage points on 20-peer 50k runs, verification relied on a fixed heuristic `verify_tol_floor=0.25`, and 4-bit rounding noise let `2p_model_poison_rxdelta` clear round-14 probation (44.00% Byzantine acceptance). PeerSieve v2 closes all three gaps in [src/quant.py](../../src/quant.py) and [src/peer.py](../../src/peer.py):

1. **Per-layer 4-bit block quantization with exact FP32 small tensors.** `build_param_layout` splits ResNet-18 into 21 large convolution and linear weight tensors (11,172,032 parameters, quantized at asymmetric 4-bit with `block_size=64`) and 41 small BatchNorm and bias tensors (9,610 parameters, or 0.086% of weights, transmitted in exact FP32). Wire size rises by 33.1 KB per tensor, from 6,289,708 B (6.290 MB, 7.111x ratio) to 6,322,792 B (6.323 MB, 7.074x ratio), or +0.53%.
2. **Copy-on-write shared shadow memory.** Neighbors that share an identical transfer trajectory reference one shared `_tx_shadow` tensor until their transfer histories diverge, cutting peak allocated VRAM by 1.29 to 1.30 GiB on unscreened `model_poison`, `random_noise`, and `sketch_spoof` 20-peer 50k runs (19.30 down to 18.01 GiB).
3. **Analytical RMS verification bound and shadow-delta probation check.** PeerSieve v2 replaces the fixed 0.25 verification tolerance floor with an analytical per-tensor RMS quantization bound derived from the unpacked block scales ($\sigma = 2.0$), and scores incoming `HALF-OPEN` probation updates against the receiver's pre-quarantine `_rx_shadow[j]` delta (`shadow_probation_check=True`). Paired with the Stage 0 commit-reveal, quarantine sketch skip, and fast avalanche CountSketch upgrades in [screening_report.md](screening_report.md), these form the unified PeerSieve v2 protocol (`v2_full`).

![Fig. 13 PeerSieve v2 accuracy recovery and wire traffic savings on V100](../figures/fig13-phase2-v2-v100-accuracy-wire.png)

### 5.1 Multi-node V100 bandwidth savings and Ethernet round times

Across all 12 quantized PeerSieve v2 V100 runs (dataset [phase2_v2_v100_2node.json](../data/phase2_v2_v100_2node.json), `0` `NaN` runs), PeerSieve v2 cuts benign receive traffic by 85.41% to 93.01% in 4-peer runs and by 85.98% to 99.29% in 2-peer runs.

| V100 v2 run (2 servers, 25 rounds) | Peers / degree | Variant | Unscreened FP32 (MB/round) | Stage 1 sketch (MB/round) | Actual traffic (MB/round) | Total bandwidth saved (%) | 25-round total (GB, unscreened to actual) | Quarantined / verify rejected |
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

| V100 v2 run (2 servers, 25 rounds) | Compute (s) | Quant (s) | Screen (s) | Sketch TCP (s) | Payload TCP (s) | PCIe `D2H+H2D` (s) | Total TCP median [min..max] (s) | Round time (s) | Wall (s) | Peak VRAM (GiB) |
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

*All timing rows report per-round medians across 25 rounds. First-round startup overhead inflated `4p_none_rxdelta_v2_q4_ef` wall time to 103.9 s while its median round time stayed at 2.401 s. In `4p_adaptive_spoof_rxdelta_v1_det`, `sketch_fast_hash` stayed enabled (`Screen = 0.024 s`) while commit-reveal, small-tensor preservation, and analytical verification were off. Peak reserved GPU memory across all 12 runs ranged from 3.07 to 3.55 GiB.*

Looping over 21 large and 41 small parameter slices raises `Quant (s)` from 0.011 to 0.023 s in v1 flat mode to 0.043 to 0.072 s in 4-peer `rxdelta` (0.077 to 0.107 s in two-vector `sender`). That 30 to 50 ms cost is offset by the 50 to 67 ms reduction in `Screen (s)` from fast hashing, keeping net 4-peer round times at 2.319 to 2.635 s (35.4% to 52.8% faster than Phase 1 unscreened FP32's 3.627 to 5.231 s across all six matched `v2_full` workloads). Compressing the committed buffer from 44.73 MB to 6.32 MB also lowers Stage 4 SHA-256 commitment verification overhead inside `agg_sec` by 11.8 times, from 0.150 s in FP32 down to 0.013 s (`0.015` to `0.027 s`). On quarantined attacks (`4p_model_poison_rxdelta_v2_full` and `4p_sketch_spoof_rxdelta_v2_full`), the Byzantine peer skips `val_grad` and Stage 0 compression while muted and waits 30 to 38 ms at the Stage 0 socket rendezvous, which appears inside `Sketch TCP` (0.053 to 0.061 s compared with 0.023 s on `4p_none_rxdelta_v2_full`).

### 5.2 V100 accuracy recovery and probation leak fix

| V100 v2 run (seed 42, 25 rounds) | Per-peer accuracy (%) | Consensus accuracy (%) | Delta versus v1 flat `q4_ef` (percentage points) | Delta versus C1 FP32 (percentage points) | FPR (%) | Byzantine accept (%) | Quarantined / verify rejected | Cosines (benign / Byzantine) | `NaN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `4p_none_rxdelta_v2_q4_ef` | 91.56 | 92.03 | +0.06 | n/a | 6.33 | 0.00 | 0 / 0 | +0.089 / n/a | False |
| `4p_none_rxdelta_v2_full` | 91.64 | 92.22 | +0.46 | -0.04 | 4.67 | 0.00 | 0 / 0 | +0.100 / n/a | False |
| `2p_none_rxdelta_v2_full` | 90.42 | 90.43 | +0.04 | n/a | 14.00 | 0.00 | 0 / 0 | +0.094 / n/a | False |
| `4p_model_poison_rxdelta_v2_q4_ef` | 90.35 | 90.95 | +0.24 | n/a | 9.33 | 5.33 | 0 / 0 | +0.109 / -0.070 | False |
| `4p_model_poison_rxdelta_v2_full` | 90.90 | 91.12 | +0.35 | +0.17 | 8.00 | 14.67 | 50 / 0 | +0.121 / +0.016 | False |
| `2p_model_poison_rxdelta_v2_full` | 81.22 | 81.22 | -3.23 | -0.87 | 0.00 | 0.00 | 20 / 0 | n/a / n/a | False |
| `4p_sketch_spoof_rxdelta_v2_full` | 90.66 | 91.23 | +0.91 | -0.23 | 10.67 | 0.00 | 69 / 6 | +0.124 / n/a | False |
| `4p_adaptive_spoof_rxdelta_v1_det` | 90.35 | 90.79 | n/a | n/a | 10.67 | 0.00 | 69 / 6 | +0.128 / n/a | False |
| `4p_adaptive_spoof_rxdelta_v2_full` | 90.41 | 90.74 | n/a | n/a | 10.00 | 0.00 | 69 / 6 | +0.117 / n/a | False |
| `4p_none_sender_v2_full` | 91.25 | 92.23 | +0.82 | +0.22 | 33.22 | 0.00 | 14 / 0 | +0.082 / n/a | False |
| `4p_model_poison_sender_v2_full` | 90.50 | 91.17 | +0.86 | +1.24 | 38.67 | 0.00 | 60 / 0 | +0.105 / -0.012 | False |
| `4p_random_noise_sender_v2_full` | 90.48 | 91.07 | +0.84 | +0.07 | 36.00 | 0.00 | 60 / 0 | +0.115 / +0.000 | False |

*Deltas are computed from unrounded per-peer accuracy in the dataset JSON files. In `2p_none_rxdelta_v2_full`, the v1 reference is `2p_none_rxdelta_q4_ef` (90.38%). In `4p_none_sender_v2_full`, 14 neighbor-refused edges are excluded from FPR.*

1. **Full FP32 accuracy recovery at +0.53% wire size.** Every 4-peer `v2_full` run gains +0.35 to +0.91 percentage points over v1 flat 4-bit quantization (`+0.46` on `4p_none_rxdelta`, `+0.35` on `4p_model_poison_rxdelta`, `+0.91` on `4p_sketch_spoof_rxdelta`, `+0.82` on `4p_none_sender`, `+0.86` on `4p_model_poison_sender`, and `+0.84` on `4p_random_noise_sender`). Across all six matched 4-peer workloads, PeerSieve v2 matches or exceeds Contribution 1 full FP32 consensus accuracy (`91.07%` to `92.23%` compared with `90.98%` to `92.07%`) while transferring 6.1x to 7.2x fewer bytes than Contribution 1 FP32 (6.9x to 14.3x fewer than Phase 1 unscreened FP32).
2. **Probation leak eliminated on `2p_model_poison_rxdelta` and `4p_model_poison_sender`.** Shadow-delta probation rejects the single round-14 probation payload in `2p_model_poison_rxdelta_v2_full`, dropping Byzantine acceptance from 44.00% in v1 to 0.00%, cutting traffic from 3.10 to 0.32 MB per peer per round (99.29% saved), and cutting round time from 1.028 to 0.930 s. On `4p_model_poison_sender_v2_full`, Byzantine acceptance drops from 9.33% to 0.00% while accuracy rises from 89.64% to 90.50%. On `4p_model_poison_rxdelta_v2_full`, two of three benign peers re-quarantine the local attacker for 20 rounds on round 14 (`qed=50`); the third peer accepts because the local attacker continued honest SGD on its own shard during cooldown, yet accuracy reaches 90.90% (+0.35 above v1 and +0.17 above C1 FP32).
3. **Analytical verification and 4-bit perturbation of FP32 nullspace collisions.** All 9 non-spoof v2 runs finish with `verify_rejected_edges=0`. Every `sketch_spoof` and `adaptive_sketch_spoof` run catches all 6 forgeries (`0.00%` Byzantine acceptance). In `4p_adaptive_spoof_rxdelta_v1_det`, 4-bit rounding noise (6% to 9%) on the `-10x` forged weights broke the FP32 nullspace cancellation (`0.60` to `0.90` relative sketch residual above `0.25`), triggering `verify_rejected=6` even without commit-reveal; [screening_report.md](screening_report.md) Section 5.1 proves via FP32 Ethernet runs why Stage 0 commit-reveal remains mandatory whenever quantization noise does not break the collision.

### 5.3 Full 20-peer 3-seed PeerSieve v2 and compression baselines (Figure 15)

Across 8 `NVIDIA A100-PCIE-40GB` GPUs (driver `610.57.04`, CUDA `13.2`, PyTorch `2.15.0+cu132`, dataset [phase2_v2_octave_50k_3seed.json](../data/phase2_v2_octave_50k_3seed.json)), all 84 PeerSieve v2 runs across `v2_50k` (36 runs), `v2_baselines_50k` (36 runs), and `v2_adaptive_50k` (12 runs) completed with `0` `NaN` runs. Individual runs took 248.26 to 514.33 s (median 310.96 s), using 16.84 to 24.36 GiB allocated (20.54 to 27.39 GiB reserved) across the 72 quantized runs in `v2_50k` and `v2_baselines_50k` (and 7.49 to 9.99 GiB allocated for FP32 versus up to 19.68 GiB for 4-bit in `v2_adaptive_50k`). Figure 15 summarizes all three 20-peer PeerSieve v2 suites; the full `v2_adaptive_50k` table (Figure 15c) appears in [screening_report.md](screening_report.md) Section 5.3.

![Fig. 15 Full 20-peer 50k PeerSieve v2 six attacks, compression baselines, and adaptive spoof](../figures/fig15-phase2-v2-octave-50k.png)

| `v2_50k` (30% Byzantine on attacks, `rxdelta`, 3 seeds) | Final Acc (%) | Cons Acc (%) | FPR (%) | Byzantine accept (%) | Wire / round (MB) | Bandwidth saved (%) | Quarantined / verify rejected (mean/seed) | `NaN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none__v2_q4_ef` | 91.95 ± 0.18 | 92.96 ± 0.25 | 7.63 ± 0.62 | 0.00 ± 0.00 | 40.89 | 85.86 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `none__v2_full` | 91.97 ± 0.19 | 92.96 ± 0.26 | 7.80 ± 0.81 | 0.00 ± 0.00 | 40.35 | 86.05 ± 0.14 | 25.7 / 0.0 | 0/3 |
| `label_flip_all__v2_q4_ef` | 90.49 ± 0.84 | 92.62 ± 0.30 | 7.13 ± 0.82 | 70.61 ± 9.26 | 38.84 | 85.86 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `label_flip_all__v2_full` | 90.48 ± 0.80 | 92.57 ± 0.32 | 7.41 ± 0.44 | 68.43 ± 10.68 | 35.14 | 87.20 ± 0.71 | 68.7 / 0.0 | 0/3 |
| `model_poison__v2_q4_ef` | 90.44 ± 0.67 | 91.78 ± 0.50 | 8.41 ± 0.71 | 46.15 ± 6.50 | 38.84 | 85.86 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `model_poison__v2_full` | 90.85 ± 0.50 | 92.35 ± 0.29 | 9.63 ± 0.18 | 20.09 ± 8.23 | 26.68 | 90.27 ± 1.20 | 508.0 / 0.0 | 0/3 |
| `random_noise__v2_q4_ef` | 90.69 ± 0.82 | 92.46 ± 0.33 | 8.62 ± 0.67 | 0.00 ± 0.00 | 38.84 | 85.86 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `random_noise__v2_full` | 90.65 ± 0.82 | 92.49 ± 0.34 | 8.61 ± 0.34 | 0.00 ± 0.00 | 26.11 | 90.48 ± 0.76 | 658.0 / 0.0 | 0/3 |
| `sketch_spoof__v2_q4_ef` | 90.44 ± 0.67 | 91.78 ± 0.50 | 8.41 ± 0.71 | 46.15 ± 6.50 | 38.84 | 85.86 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `sketch_spoof__v2_full` | 90.65 ± 0.82 | 92.49 ± 0.34 | 8.61 ± 0.34 | 0.00 ± 0.00 | 24.94 | 90.91 ± 0.85 | 756.0 / 65.3 | 0/3 |
| `alie__v2_q4_ef` | 90.78 ± 0.50 | 92.02 ± 0.37 | 8.67 ± 1.08 | 94.89 ± 2.15 | 38.84 | 85.86 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `alie__v2_full` | 90.82 ± 0.50 | 92.05 ± 0.37 | 8.23 ± 1.02 | 94.89 ± 2.21 | 38.21 | 86.09 ± 0.12 | 17.0 / 0.0 | 0/3 |

| `v2_baselines_50k` (30% Byzantine on attacks, `rxdelta`, 3 seeds) | Final Acc (%) | Cons Acc (%) | FPR (%) | Byzantine accept (%) | Wire / round (MB) | Bandwidth saved (%) | Quarantined / verify rejected (mean/seed) | `NaN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none__q8_ef` | 91.95 ± 0.15 | 93.03 ± 0.28 | 7.46 ± 0.77 | 0.00 ± 0.00 | 77.01 | 73.37 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `none__v2_sketch_q8_ef` | 91.95 ± 0.17 | 93.04 ± 0.23 | 7.82 ± 0.90 | 0.00 ± 0.00 | 74.04 | 74.40 ± 0.24 | 28.3 / 0.0 | 0/3 |
| `none__topk_ef` | 91.22 ± 0.15 | 92.47 ± 0.26 | 5.50 ± 0.32 | 0.00 ± 0.00 | 40.67 | 85.94 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `none__v2_sketch_topk_ef` | 91.22 ± 0.20 | 92.46 ± 0.18 | 5.59 ± 0.27 | 0.00 ± 0.00 | 40.78 | 85.90 ± 0.04 | 17.7 / 0.3 | 0/3 |
| `model_poison__q8_ef` | 90.38 ± 0.63 | 91.82 ± 0.56 | 9.23 ± 0.70 | 47.74 ± 8.21 | 73.15 | 73.37 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `model_poison__v2_sketch_q8_ef` | 90.73 ± 0.68 | 92.17 ± 0.37 | 10.14 ± 0.63 | 23.52 ± 0.83 | 50.12 | 81.75 ± 1.35 | 476.7 / 0.0 | 0/3 |
| `model_poison__topk_ef` | 89.44 ± 0.79 | 91.38 ± 0.40 | 7.34 ± 0.68 | 47.31 ± 10.92 | 38.64 | 85.94 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `model_poison__v2_sketch_topk_ef` | 90.06 ± 0.58 | 91.78 ± 0.36 | 7.87 ± 0.69 | 19.23 ± 3.32 | 26.65 | 90.28 ± 1.08 | 525.3 / 2.7 | 0/3 |
| `alie__q8_ef` | 90.80 ± 0.53 | 91.99 ± 0.36 | 8.57 ± 0.84 | 94.83 ± 1.98 | 73.15 | 73.37 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `alie__v2_sketch_q8_ef` | 90.80 ± 0.54 | 92.01 ± 0.37 | 8.63 ± 0.72 | 94.57 ± 2.35 | 70.43 | 74.36 ± 0.14 | 15.0 / 0.0 | 0/3 |
| `alie__topk_ef` | 90.17 ± 0.55 | 91.55 ± 0.40 | 5.99 ± 0.38 | 93.91 ± 2.00 | 38.64 | 85.94 ± 0.00 | 0.0 / 0.0 | 0/3 |
| `alie__v2_sketch_topk_ef` | 90.16 ± 0.54 | 91.55 ± 0.38 | 6.72 ± 0.42 | 94.19 ± 2.41 | 38.50 | 85.99 ± 0.17 | 14.7 / 0.3 | 0/3 |

The 72 completed `v2_50k` and `v2_baselines_50k` runs confirm four 20-peer scaling results:

1. **Per-layer 4-bit matches full FP32 across benign training and all four original attacks while cutting v1's FPR overhead.** Under `none`, `none__v2_full` reaches 91.97 ± 0.19% `Final Acc` (exceeding unscreened FP32's 91.95% and v1 flat 4-bit's 91.63%) at 40.35 MB per round (86.05% saved). Across `label_flip_all`, `model_poison`, `random_noise`, and `sketch_spoof`, `v2_full` gains +0.46 to +0.67 percentage points over v1 flat 4-bit (`90.48%` to `90.85%` compared with `90.02%` to `90.19%`), staying within 0.02 percentage points of C1 FP32 `Final Acc` (`90.49%` to `90.87%`) while exceeding C1 FP32 `Cons Acc` on every attack (`92.35%` to `92.57%` compared with `92.29%` to `92.50%`) at 6.0x to 6.5x smaller wire traffic. Row-IQR adaptive margin cuts benign FPR by 2.27 to 3.39 percentage points relative to v1 (`7.80%` compared with `10.57%` on `none`, `9.63%` compared with `13.01%` on `model_poison`, and `8.61%` compared with `12.00%` on `random_noise` and `sketch_spoof`).
2. **Analytical verification eliminates all false probation rejections.** On `model_poison__v2_full`, replacing the fixed `0.25` floor with the analytical RMS bound eliminates v1's 7.7 false probation verification rejections per seed (`0.0` across all 3 seeds), cuts Byzantine acceptance from 24.26% to 20.09%, and raises `Final Acc` from 90.19% to 90.85% (`Cons Acc` from 91.74% to 92.35%). Under `alie` ($z = 1.5$), attackers stay inside the benign distribution (`93.91%` to `94.89%` Byzantine acceptance across 4-bit, INT8, and Top-k), while receiver-bounded clipping (`mclip 2 r_i`) holds `alie__v2_full` at 90.82% `Final Acc` and 92.05% `Cons Acc` (86.09% bandwidth saved).
3. **PeerSieve v2 4-bit matches INT8 at 1.83x to 1.88x smaller wire traffic.** Across `none`, `model_poison`, and `alie`, `v2_full` (`91.97%`, `90.85%`, `90.82%`) matches or exceeds `v2_sketch_q8_ef` (`91.95%`, `90.73%`, `90.80%`) while cutting traffic from `74.04`, `50.12`, and `70.43` MB per round down to `40.35`, `26.68`, and `38.21` MB per round.
4. **PeerSieve v2 4-bit outperforms matched-budget 7.03% `Top-k` by +0.66 to +0.79 percentage points with tighter verification.** Because 7.03% `Top-k` (6.290 MB) discards 92.97% of weights and incurs 64.5% relative $L_2$ error on a single step (`cos=0.765`, BatchNorm error `1.000`), calibration testing required raising `quant_verify_tol_floor` from `0.25` to `0.80` on `topk_kw` in [experiments/phase2/suites.py](../../experiments/phase2/suites.py) to prevent 100% honest lockout on round 0. Even at `0.80` tolerance, `v2_sketch_topk_ef` still records 0.3 to 2.7 false verification rejections per seed and loses 0.66 to 0.79 percentage points of accuracy relative to `v2_full` at identical wire volume (`91.22%`, `90.06%`, and `90.16%` compared with `91.97%`, `90.85%`, and `90.82%`).

## 6. Measurement scope

All 16 v1 and 12 v2 multi-node V100 Ethernet runs evaluate 2-peer and 4-peer complete graphs at seed 42 across two single-GPU V100 servers with end-of-round TCP barriers, `verify_tol=1e-3`, reciprocal choking, and `peer_refused_ids` FPR exclusion. All 30 v1 `quant_50k` runs and 84 PeerSieve v2 runs evaluate 20-peer sparse Erdős-Rényi graphs across 3 seeds under `LocalTransport` simulation on an 8-GPU A100 server.
