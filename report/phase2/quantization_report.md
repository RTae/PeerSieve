# PeerSieve contribution 2: 4-bit block compression with residual error feedback

This report evaluates asymmetric 4-bit block compression with residual error feedback, alone and paired with CountSketch pre-transfer screening, on two testbeds at commit `8f77347d4339348d18597cd665efe94b63f9e570`. On `ja3` and `ja4`, we run 16 multi-node V100 distributed training jobs over 1 Gb/s Ethernet (`331911` to `331916`) and compare them against the 8 unscreened Phase 1 baselines in [motivation_report.md](../phase1/motivation_report.md) and the 13 Contribution 1 screening runs in [screening_report.md](screening_report.md). On `octave`, we run all 30 full 20-peer, 3-seed 50k CIFAR-10 ResNet-18 `quant_50k` evaluations (`331910`) under `LocalTransport` and compare them against the FP32 `screening_50k` baselines in [screening_report.md](screening_report.md). Zero jobs failed on the evaluation code, and zero runs produced non-finite weights.

## Hardware, software, and protocol setup

All 46 Contribution 2 runs ran on branch `feature/block-quantization-ef` at commit `8f77347d4339348d18597cd665efe94b63f9e570`. On the V100 Ethernet testbed, job `331911` hit the 10-minute `open` partition limit during initial cold NFS page-in after finishing `4p_none_rxdelta_q4_ef`. Recovery job `331916` completed the remaining two runs (`4p_none_rxdelta_q4_noef` and `4p_none_rxdelta_sketch_q4_ef`). All 16 V100 runs use [src/distributed.py](../../src/distributed.py) over `enp68s0f0` at 1 Gb/s and MTU 1500 with end-of-round barrier synchronization. They run `verify_tol=1e-3`, reciprocal choking, `peer_refused_ids` FPR exclusion, and direct quantization of single-round `sender` `update` vectors.

| Component | V100 Ethernet (`ja3` and `ja4`) | 20-peer 50k `octave` |
|---|---|---|
| Slurm jobs and mode | `331911` to `331916` (`open`, `distributed` TCP over `enp68s0f0`, 1000 Mb/s, MTU 1500) | `331910` (`a100`, 8 parallel shard workers over `LocalTransport`) |
| GPUs and PCIe | Two `Tesla V100-PCIE-16GB` (`00000000:01:00.0`, PCIe Gen3 x16, 1 GPU/node) | Eight `NVIDIA A100-PCIE-40GB` (`01:00.0` to `E1:00.0`, PCIe Gen4 x16) |
| Driver and CUDA runtime | NVIDIA driver `525.116.04`, CUDA `11.8` | NVIDIA driver `610.57.04`, CUDA `13.2` |
| Software stack | Python 3.12.13, PyTorch `2.7.1+cu118`, `torchvision 0.22.1+cu118`, `networkx 3.7`, `typer 0.29.3` | Python 3.12.13, PyTorch `2.15.0+cu132`, `torchvision 0.29.2+cu132`, `networkx 3.7`, `typer 0.29.3` |
| Training and defense setup | Pretrained ResNet-18 (11,181,642 parameters), CIFAR-10 at 2,500 images/peer, `val=iid`, 25 rounds, seed `42` | Pretrained ResNet-18 (11,181,642 parameters), CIFAR-10 at 2,500 images/peer, `val=iid`, 25 rounds, seeds `42,43,44` |
| TrustGraph settings | Validation `descent`, $-\nabla F_i$, `grad_clip_norm=10.0`, `mclip 2 r_i`, threshold $\tau = 0.003$, `alpha=0.5` | Same settings on 20-peer random graphs ($p=0.3$, 30% Byzantine) |
| CountSketch Stage 1 | 5 rows by 16,384 columns (0.33 MB/neighbor), `sketch_margin=0.0`, `verify=True`, `verify_tol=1e-3`, `quarantine_rounds=10`, `quarantine_streak=4` | Same settings |
| 4-bit block quantization | Asymmetric `[0..15]`, `block_size=64`, global FP32 max scale, FP16 block `(vmin, scale)`, 6.29 MB/tensor, `verify_tol_floor=0.25`, `q4_ef` and `q4_noef` | Same format with `q4_ef` and `sketch` + `q4_ef` |
| Committed datasets | [phase2_v100_quant_2node.json](../data/phase2_v100_quant_2node.json) | [phase2_octave_quant_50k_3seed.json](../data/phase2_octave_quant_50k_3seed.json) |

We keep all five methodological distinctions from Phase 1 in [reproduce_report.md](../phase1/reproduce_report.md).

1. **Validation gradient sign.** Every run uses corrected `descent`, $-\nabla F_i$, instead of `ascent`, $+\nabla F_i$.
2. **Magnitude control.** Every run enables `grad_clip_norm=10.0` during local SGD and model-space receiver clipping `mclip 2 r_i`.
3. **Validation split.** Every run uses balanced `val=iid` with 250 stratified validation samples per peer instead of 10% local non-IID shards under `val=local`.
4. **Reference anchor.** On V100 Ethernet, we test both `sender`, $\theta_j^{t+1/2} - \theta_j^t$, with two compressed tensors per neighbor totaling 12.58 MB, and receiver-anchored `rxdelta`, $\theta_j^{t+1/2} - \theta_i^t$, with one compressed tensor per neighbor totaling 6.29 MB. On 20-peer 50k `octave` (`quant_50k`), all 30 runs use `rxdelta`.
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

| V100 run (`ja3` and `ja4`, 25 rounds) | Peers / degree | Compression / screening | Unscreened FP32 (MB/round) | Actual traffic (MB/round) | Total bandwidth saved (%) | 25-round total (GB, unscreened to actual) | Quarantined / verify rejected |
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

Figure 11 compares median per-peer round time across Phase 1 unscreened FP32, Contribution 1 screening, and Contribution 2 4-bit compression on 1 Gb/s Ethernet on `enp68s0f0`.

![Fig. 11 Per-peer round time breakdown over 1 Gb/s Ethernet with 4-bit EF](../figures/fig11-phase2-v100-quant-ethernet-speedup.png)

| V100 run (`ja3` and `ja4`, 25 rounds) | Compute (s) | Quant (s) | Screen (s) | Sketch TCP (s) | Payload TCP (s) | PCIe `D2H+H2D` (s) | Total TCP median [min..max] (s) | Round time (s) | Wall (s) |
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

Ethernet TCP plus PCIe copy time drops from 1.56 to 3.13 s in unscreened FP32 runs down to 0.126 to 0.441 s across all 4-peer quantized runs. In benign 4-peer `sender` training, screening and `q4_ef` cut median TCP time by 89.1% (from 3.082 s to 0.337 s) and cut median round time by 50.6% (from 5.231 s to 2.583 s). In `4p_none_rxdelta_q4_ef`, cold NFS library loading inflated total wall time to 102.8 s even though its per-round median stayed at 2.352 s. Under `model_poison` and `random_noise` in `sender` mode, combined TCP time drops by 92.5% and 93.5%, from 3.082 s to 0.230 s and 0.202 s. Median round time drops by 53.1% and 54.1% (from 5.188 s and 5.196 s to 2.431 s and 2.387 s), and 25-round wall time drops from 147.8 s and 148.0 s to 83.9 s and 84.2 s. Under `rxdelta` `sketch_spoof`, median TCP time drops by 92.0% to 0.123 s, so round time falls to 2.321 s, which is 36.0% faster than unscreened 3.627 s.

Once Ethernet TCP plus PCIe time drops to 0.126 to 0.441 s, V100 local training and validation gradient compute takes 2.075 to 2.137 s. That is 81.5% to 90.6% of 4-peer round time and 85.0% to 95.6% of 2-peer round time. In unscreened 4-peer benign `sender` (`4p_none_sender_q4_ef`), where peers exchange two compressed tensors per edge every round without screening, 4-bit compression cuts round time in half from 5.231 s to 2.587 s.

## 3. V100 defense accuracy, error feedback ablation, and commitment verification

The table below summarizes accuracy, false positive rates, and Byzantine acceptance across all 16 multi-node V100 runs at seed 42.

| V100 run (seed 42, 25 rounds) | Slurm job | Per-peer accuracy (%) | Consensus accuracy (%) | FPR (%) | Byzantine accept (%) | Quarantined / verify rejected | Cosines (benign / Byzantine) | `NaN` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4p_none_rxdelta_q4_ef` | 331911 | 91.50 | 91.85 | 5.00 | 0.00 | 0 / 0 | +0.093 / n/a | False |
| `4p_none_rxdelta_q4_noef` | 331916 | 89.76 | 91.27 | 2.00 | 0.00 | 0 / 0 | +0.083 / n/a | False |
| `4p_none_rxdelta_sketch_q4_ef` | 331916 | 91.18 | 91.79 | 5.67 | 0.00 | 0 / 0 | +0.100 / n/a | False |
| `4p_none_sender_q4_ef` | 331912 | 90.75 | 91.81 | 25.33 | 0.00 | 0 / 0 | +0.041 / n/a | False |
| `4p_none_sender_sketch_q4_ef` | 331912 | 90.42 | 91.52 | 30.43 | 0.00 | 7 / 0 | +0.092 / n/a | False |
| `4p_label_flip_sender_sketch_q4_ef` | 331914 | 89.86 | 90.72 | 30.67 | 28.00 | 17 / 0 | +0.130 / +0.028 | False |
| `4p_model_poison_sender_sketch_q4_ef` | 331912 | 89.64 | 90.48 | 24.67 | 9.33 | 49 / 0 | +0.145 / +0.044 | False |
| `4p_random_noise_sender_sketch_q4_ef` | 331914 | 89.63 | 90.46 | 35.33 | 0.00 | 60 / 0 | +0.127 / -0.000 | False |
| `4p_model_poison_rxdelta_q4_ef` | 331913 | 90.11 | 90.49 | 7.33 | 2.67 | 0 / 0 | +0.111 / -0.078 | False |
| `4p_model_poison_rxdelta_q4_noef` | 331913 | 88.88 | 90.16 | 4.67 | 0.00 | 0 / 0 | +0.095 / -0.055 | False |
| `4p_model_poison_rxdelta_sketch_q4_ef` | 331913 | 90.55 | 90.78 | 8.67 | 12.00 | 50 / 0 | +0.130 / +0.020 | False |
| `4p_sketch_spoof_rxdelta_sketch_q4_ef` | 331914 | 89.76 | 90.39 | 12.00 | 0.00 | 69 / 6 | +0.127 / n/a | False |
| `2p_none_rxdelta_q4_ef` | 331915 | 90.38 | 90.37 | 18.00 | 0.00 | 0 / 0 | +0.093 / n/a | False |
| `2p_none_sender_sketch_q4_ef` | 331915 | 88.28 | 90.04 | 20.00 | 0.00 | 0 / 0 | +0.077 / n/a | False |
| `2p_model_poison_rxdelta_sketch_q4_ef` | 331915 | 84.45 | 84.45 | 0.00 | 44.00 | 10 / 0 | n/a / +0.048 | False |
| `2p_sketch_spoof_rxdelta_sketch_q4_ef` | 331915 | 81.87 | 81.87 | 0.00 | 0.00 | 23 / 2 | n/a / n/a | False |

*Exact Stage 3 cosines exclude neighbors skipped in Stage 1, rejected by verification, or quarantined (`n/a` when no Byzantine payload reached exact Stage 3 scoring), so screened runs report higher conditional means than unscreened runs.*

Residual error feedback improves accuracy by +1.23 to +1.74 percentage points at identical byte counts. Under benign `4p_none_rxdelta`, `q4_ef` reaches 91.50% per-peer accuracy with +0.093 mean benign cosine, compared with 89.76% and +0.083 without error feedback at the same 18.87 MB per peer per round traffic. Under `model_poison`, `q4_ef` reaches 90.11% compared with 88.88% without error feedback. Adding screening in `4p_none_rxdelta_sketch_q4_ef` reaches 91.18% per-peer accuracy and 91.79% consensus accuracy with 5.67% FPR and 0 quarantines, within 0.50 percentage points of Contribution 1 FP32's 91.68%. Direct quantization of single-round `sender` `update` vectors plus reciprocal choking holds `4p_none_sender_sketch_q4_ef` at 30.43% FPR (7 quarantines, 1 peer-refused edge excluded from FPR) and 90.42% `Final Acc`.

Raising the verification tolerance floor with `verify_tol_floor=0.25` prevents false rejections across all 14 non-spoof V100 runs, which finish with 0 verification rejections. Under `sketch_spoof`, Stage 1 commitment verification still rejects forgeries on round 0 and on probation checks across 6 rejections in 4-peer training and 2 in 2-peer training. Byzantine acceptance stays at 0.00% on both 4-peer training at 89.76% accuracy and 2-peer training at 81.87% accuracy.

Under `4p_random_noise_sender_sketch_q4_ef`, peers quarantine the attacker across 60 checks, hold Byzantine acceptance at 0.00%, and reach 89.63% accuracy. Under `4p_model_poison_sender_sketch_q4_ef`, `model_poison` reaches 89.64% accuracy with 9.33% Byzantine acceptance. Under `rxdelta` plus `sketch` and `q4_ef` on `model_poison`, quarantine holds Byzantine acceptance at 0.00% for rounds 0 to 13. When cooldown expires at round 14, the attacker's isolated non-IID checkpoint scores +0.0060 on 4-peer training and +0.0128 on 2-peer training against the 0.003 threshold and clears probation. Cumulative Byzantine acceptance reaches 12.00% in 4-peer training, with 90.55% accuracy compared with Contribution 1 FP32's 90.73%. In 2-peer training, Byzantine acceptance reaches 44.00%, with 84.45% accuracy compared with 82.09% in Contribution 1 FP32 and 81.58% in Phase 1 unscreened FP32.

## 4. Full 20-peer 50k evaluation on `octave` (Figure 12)

Slurm job `331910` ran all 30 runs of the `quant_50k` suite in `rxdelta` mode on `octave`'s 8 A100 GPUs to test sparse 20-peer Erdős-Rényi convergence (`p=0.3`, 30% Byzantine peers, seeds `42`, `43`, and `44`). The job finished in 33 minutes 29 seconds with zero `NaN` weights. Individual runs took 240.7 to 466.3 s (median 299.5 s) and used 17.54 to 20.65 GiB of peak allocated VRAM when packing 20 peers on one A100. Figure 12 compares 20-peer wire traffic and final benign accuracy across all four variants (`FP32 Unscreened`, `C1: CountSketch Screen`, `C2: 4-bit EF Only`, and `C2: Sketch + 4-bit EF`).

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
4. **Compute overhead on sparse random graphs.** Across 20 peers, GPU quantization plus dequantization takes a 0.006 to 0.015 s median per peer per round (3-seed means of 0.007 to 0.014 s). That totals 0.13 to 0.30 s across all 20 peers out of 9.6 to 18.7 s per round on one A100 worker, or under 2% of round runtime. On commit `8f77347`, `LocalTransport` skipped encoding benign-to-attacker edges on omniscient attacks, which explains why `model_poison`, `random_noise`, and `sketch_spoof` measured 0.007 to 0.010 s compared with 0.012 to 0.014 s on `none` and `label_flip_all`.

## 5. Measurement scope

All 16 multi-node V100 Ethernet runs (`ja3` and `ja4`, seed 42) and all 30 sparse-graph 20-peer 50k runs (`octave`, 3 seeds) use commit `8f77347d4339348d18597cd665efe94b63f9e570` with end-of-round TCP barriers, `verify_tol=1e-3`, reciprocal choking, and `peer_refused_ids` FPR exclusion. The V100 runs cover 2-peer and 4-peer complete graphs at seed 42 within the 10-minute `open` partition limit on the 2-node V100 cluster. Full 20-peer multi-seed convergence uses `octave`'s `LocalTransport` simulation. For the unified PeerSieve v2 upgrades (per-layer exact FP32 BatchNorm and bias preservation, analytical verification bounds, shadow-delta probation, Stage 0 commit-reveal, and `block_q8`/`topk` baselines), see [v2_report.md](v2_report.md).
