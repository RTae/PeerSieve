# PeerSieve contribution 1: pre-transfer CountSketch screening

This report evaluates PeerSieve's pre-transfer CountSketch screening protocol across two testbeds: a two-node V100 distributed testbed over `1 Gb/s` Ethernet (27 runs compared against 8 unscreened Phase 1 baselines in [motivation_report.md](../phase1/motivation_report.md)) and an 8-GPU A100 server running 20-peer, 3-seed 50k CIFAR-10 ResNet-18 simulations under `LocalTransport` (96 runs across `rxdelta`, strict `sender`, four screening margins, and adaptive nullspace spoofing). Across all experiments, we evaluate both the base deterministic CountSketch filter with exponential-backoff quarantine and the hardened five-stage protocol with Stage 0 SHA-256 commit-then-reveal, quarantine sketch skip, vectorized `int32` avalanche hashing, and row-IQR adaptive margins.

## Protocol design and experimental setup

PeerSieve screens neighbor updates before transferring full model tensors across five stages, coupled to a per-edge circuit-breaker quarantine state machine (Figure 0, implemented in [src/sketch.py](../../src/sketch.py), [src/peer.py](../../src/peer.py), [src/transport.py](../../src/transport.py), and [src/attacks.py](../../src/attacks.py)).

![Fig. 0 PeerSieve v2 five-stage protocol architecture](../figures/fig0-peersieve-v2-protocol.png)

1. **Stage 0 SHA-256 commit-then-reveal and quarantine sketch skip.** Each peer hashes its outgoing wire payload together with the round index, sender ID, and a 32-byte random nonce into a 32-byte SHA-256 commitment, exchanges commitments before revealing nonces (64 B per edge), and derives the round CountSketch seed from all revealed nonces. An adaptive attacker cannot solve a nullspace collision ($S_t \delta_{\text{forged}} = S_t \delta_{\text{benign}}$) without first locking its payload commitment before learning $S_t$. A 1-byte Stage 0 control flag (`skip_quarantined_sketches=True`) suppresses Stage 1 CountSketch transfers in both directions while an edge is in `OPEN` quarantine.
2. **Stage 1 CountSketch screening.** Neighbors exchange `5 x 16,384` CountSketches (81,920 FP32 entries, `327.68 KB` per neighbor) and estimate cosine similarity against the receiver's validation direction before pulling any model weights. We compare 64-bit Mersenne Carter-Wegman hashing (modulo $2^{31}-1$) against chunked 32-bit multiply-shift hashing with a three-operation pure-`int32` Murmur3/xxHash32 avalanche pass (`h ^= h >> 16; h *= 0x27D4EB2D; h ^= h >> 15`) and batched 1D `index_add_`. Optional row-wise interquartile-range margins (`adaptive_margin_z=1.0`) let Stage 1 tolerate noisy sketches without loosening exact Stage 4 filtering.
3. **Stage 2 reciprocal handshake and Stage 3 selective transfer.** Peers exchange 1-byte `(want_recv | will_send << 1)` control flags and transfer full payloads only along mutually enabled edges.
4. **Stage 4 exact scoring, consistency verification, and circuit-breaker quarantine.** After downloading an accepted payload, the receiver recomputes its CountSketch (and verifies its SHA-256 commitment when commit-reveal is active) before exact TrustGraph scoring. A verification failure or `quarantine_streak=4` consecutive rejections opens a `10`-round `OPEN` cooldown that suppresses transfers in both directions, followed by 2-round `HALF-OPEN` probation with exponential backoff (`10`, `20`, `40` rounds) on verification failures and optionally on repeat cosine-streak failures (`escalate_cosine_quarantine=True`).

| Component | Configuration |
|---|---|
| Distributed Ethernet testbed | Two GPU servers connected over 1 Gb/s Ethernet (MTU 1500), 1 GPU per server |
| GPUs | Two NVIDIA `Tesla V100-PCIE-16GB` GPUs on PCIe Gen3 x16, 1 GPU per server |
| Driver and CUDA runtime | NVIDIA driver 525.116.04, CUDA 11.8 runtime |
| Software stack | Python 3.12.13, PyTorch `2.7.1+cu118`, `torchvision 0.22.1+cu118`, `networkx 3.7`, `typer 0.29.3` |
| Network link | 1 Gb/s Ethernet (`1000 Mb/s` line rate, MTU 1500) |
| Training and defense setup | Pretrained ResNet-18 with 11,181,642 FP32 parameters, CIFAR-10 at 2,500 images per peer, `val=iid`, 25 rounds, seed 42 |
| TrustGraph settings | Validation `descent`, $-\nabla F_i$, `grad_clip_norm=10.0`, receiver-bounded norm clipping (`mclip 2 r_i`), threshold $\tau = 0.003$, `alpha=0.5` |
| Scoring anchors | Sender-anchored local updates (`sender`) at 89.45 MB per neighbor for two FP32 tensors, and receiver-anchored parameter displacements (`rxdelta`) at 44.73 MB per neighbor for one FP32 tensor |
| CountSketch Stage 1 | 5 rows by 16,384 columns, 81,920 FP32 entries or 327.68 KB per neighbor; 64-bit Carter-Wegman (base) or vectorized `int32` avalanche hashing (full); `sketch_margin=0.0` giving $\tau - \text{margin} = 0.003$ (plus margin sweep up to `0.020` and row-IQR `adaptive_margin_z=1.0`) |
| Sketch-consistency verification | `verify=True`, receiver cached round-start sketch subtraction in `rxdelta` mode, and `verify_tol=1e-3` on `4p_model_poison_sender_sketch`, `4p_sketch_spoof_rxdelta_sketch`, all 20-peer evaluations, and all commit-reveal runs (`0.05` on the remaining base V100 runs) |
| Exponential-backoff quarantine | Enters `OPEN` cooldown for `quarantine_rounds=10` after 1 verification failure or `quarantine_streak=4` consecutive rejections; suppresses uploads in both directions via 2-bit Stage 2 control (and Stage 1 sketches when `skip_quarantined_sketches=True`); 2-round `HALF-OPEN` probation with `10`, `20`, `40`-round backoff |
| Datasets | [phase2_v100_screening_2node.json](../data/phase2_v100_screening_2node.json), [phase2_v2_v100_2node.json](../data/phase2_v2_v100_2node.json), [phase2_octave_50k_3seed.json](../data/phase2_octave_50k_3seed.json), [phase2_v2_octave_50k_3seed.json](../data/phase2_v2_octave_50k_3seed.json), baseline [phase1_v100_distributed_2node.json](../data/phase1_v100_distributed_2node.json) |

We keep all five methodological distinctions from Phase 1 in [reproduce_report.md](../phase1/reproduce_report.md).

1. **Validation gradient sign.** Every run uses corrected `descent`, $-\nabla F_i$, instead of `ascent`, $+\nabla F_i$.
2. **Magnitude control.** Every run enables `grad_clip_norm=10.0` during local SGD and receiver-bounded norm clipping (`mclip 2 r_i`).
3. **Validation split.** Every run uses balanced `val=iid` with 250 stratified validation samples per peer instead of 10% local non-IID shards under `val=local`.
4. **Reference anchor.** We evaluate both sender-anchored local updates (`sender`, $\theta_j^{t+1/2} - \theta_j^t$) and receiver-anchored parameter displacements (`rxdelta`, $\theta_j^{t+1/2} - \theta_i^t$). In `rxdelta` mode, CountSketch screening in [src/sketch.py](../../src/sketch.py) and sketch-consistency verification both subtract the receiver's cached round-start sketch before norm and cosine checks so a large base model norm $\|\theta_i^t\|$ does not mask forged update deltas.
5. **Accuracy and defense metrics.** Every run reports benign per-peer accuracy `Final Acc`, consensus parameter-average accuracy `Cons Acc`, cumulative FPR, and cumulative Byzantine acceptance.

### Threat model and hashing requirements

- **Non-adaptive and adaptive sketch forgery.** Under deterministic public hashing derived from `(seed, round_idx)`, post-transfer verification stops non-adaptive bait-and-switch forgery (`sketch_spoof`), but an adaptive attacker (`adaptive_sketch_spoof`) can solve for a nullspace collision ($S_t x = S_t \delta_{\text{benign}}$) that passes CountSketch verification while delivering poisoned weights. Stage 0 SHA-256 commit-then-reveal closes this attack by binding the outgoing payload before the round hash seed is revealed (tested in Sections 3.1 and 4.4). Tightening the verification tolerance to `verify_tol=1e-3` also catches small-LR spoofs hidden behind cross-peer drift that `0.05` missed, where an earlier `rxdelta` spoof run leaked 4.00% at round 22. In [quantization_report.md](quantization_report.md), 4-bit block quantization pairs verification with either a fixed `0.25` tolerance floor or an analytical per-tensor RMS bound.
- **Hash bucket uniformity.** Fast 32-bit multiply-shift indexing requires an avalanche mixing step. Without avalanche mixing, linear-congruential lattice gaps left 2,722 empty buckets out of 16,384 on round 2 (which did not cause false rejections on the 12 quantized V100 runs because median-of-5 rows masked bucket skew, but stalled conjugate-gradient convergence in `craft_nullspace_collision`). Adding the pure-`int32` avalanche mixer in [src/sketch.py](../../src/sketch.py) and Jacobi preconditioning in [src/attacks.py](../../src/attacks.py) reduced empty buckets from 2,722 to 0 (84 to 187 items per bucket at width 16,384) across all adaptive-spoof and 20-peer evaluations.
- **Single-tensor binding in `rxdelta`.** In `sender` mode, Stage 1 and Stage 4 sketches, verification, and cosine scoring inspect only `update`, while aggregation averages `post_model` without checking that $\theta_j^{t+1/2} - \theta_j^t = \Delta_j^t$. Receiver-anchored `rxdelta` closes this two-vector split because peers sketch, verify, score against $\theta_i^t$, and average a single tensor (`post_model`).
- **Local and omniscient attackers.** Multi-node V100 runs ([src/distributed.py](../../src/distributed.py)) use decentralized local attackers that drift on local data while quarantined, including 10-class `label_flip_all` at $E_b = 2$ for `4p_label_flip_sender_sketch`. The 20-peer 50k simulator suites ([src/simulator.py](../../src/simulator.py), [experiments/phase2/suites.py](../../experiments/phase2/suites.py)) keep Phase 1's stronger omniscient attacker anchored to the benign mean each round.

## Metrics we measure

Alongside accuracy, FPR, and Byzantine acceptance, we measure four screening and transport metrics per round.

### Bandwidth savings

Pre-transfer CountSketch screening cuts benign-peer receive traffic relative to downloading every neighbor's full FP32 payload every round:

$$\text{Bandwidth savings (\%)} = 100 \times \left(1 - \frac{\text{Stage 1 CountSketch bytes} + \text{Stage 3 pulled payload bytes}}{\text{Unscreened full-payload bytes}}\right)$$

Lower post-screening byte counts mean peers stop more rejected updates before TCP transfer. In 4-peer degree-3 runs, neighbors first exchange 0.33 MB CountSketches in Stage 1 for 0.98 MB per peer per round across 3 neighbors (or less when Stage 0 quarantine sketch skip is active). Stage 2 exchanges 1-byte `(want_recv | will_send << 1)` control flags, and Stage 3 transfers full 89.45 MB `sender` payloads or 44.73 MB `rxdelta` payloads only along mutually enabled edges.

### Pre-transfer rejection rates

`Benign screened out` (benign pre-transfer false positive rate) and `Byzantine screened out` (Byzantine pre-transfer rejection rate or screening recall) measure the fraction of benign-to-benign or Byzantine-to-benign neighbor checks where peers skip Stage 3 download. A peer skips a neighbor when its Stage 1 CountSketch estimated cosine falls below $\tau - \text{margin} = 0.003$ or when `OPEN` quarantine is active.

### Verification rejections and quarantined checks

`Verify rejected` counts Stage 3 payloads that sketch-consistency verification (or Stage 0 commitment verification) rejects inside [src/peer.py](../../src/peer.py) when a downloaded tensor's CountSketch disagrees with the sender's Stage 1 sketch by more than `verify_tol` (`1e-3`, or `0.05` in early base V100 runs) in relative $L_2$ error. `Quarantined` counts directed neighbor checks that a peer skips during an active `OPEN` cooldown window without pulling or serving full tensors.

### Measured per-peer round time

Per-peer round time reports the median across 25 rounds of synchronized GPU compute, GPU screening and verification, host copies, and multi-node TCP exchange:

$$\text{Round time} = \underbrace{t_{\text{train}} + t_{\text{val}} + t_{\text{agg}}}_{\text{V100 compute + verify}} + \underbrace{t_{\text{screen}}}_{\text{CountSketch screen}} + \underbrace{t_{\text{D2H}} + t_{\text{H2D}}}_{\text{PCIe copies}} + \underbrace{t_{\text{TCP,sketch}} + t_{\text{TCP,payload}}}_{\text{1 Gb/s Ethernet}}$$

Inside `aggregate_received`, $t_{\text{agg}}$ includes the post-download `compute_countsketch` pass (and SHA-256 verification when commit-reveal is active) on every pulled payload. Both `compute_outgoing_sketch` and `screen_neighbors` reuse cached per-round hash tables.

## 1. Multi-node V100 bandwidth savings (Figure 7)

Figure 7 compares unscreened and screened received traffic per peer per round (`Received traffic / round (MB)`) across matched 4-peer and 2-peer workloads. Under poisoning attacks, pre-transfer CountSketch screening with `sketch_margin=0.0` and circuit-breaker quarantine cuts benign receive traffic by 30.38% to 52.08% on 4-peer runs and 91.27% to 99.63% on 2-peer runs. Benign `4p_none_sender_sketch` cuts receive traffic by 34.30%.

![Fig. 7 Pre-transfer CountSketch screening bandwidth savings on V100](../figures/fig7-phase2-v100-wire-savings.png)

| V100 screened run (2 servers, 25 rounds) | Peers / degree | Unscreened (MB/round) | Screened (MB/round) | Sketch + payload (MB/round) | Bandwidth saved (%) | 25-round total (GB, unscreened to screened) | Edges screened out (benign / Byzantine %) | Pulled / quarantined / verify rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4p_none_sender_sketch` | 4 / 3 | 268.36 | 176.31 | 0.98 + 175.33 | 34.30 | 26.84 to 17.63 | 104/300 (34.7% / n/a) | 196 / 6 / 0 |
| `4p_label_flip_sender_sketch` | 4 / 3 | 268.36 | 154.84 | 0.98 + 153.86 | 42.30 | 20.13 to 11.61 | 96/225 (31.3% / 65.3%) | 129 / 22 / 0 |
| `4p_model_poison_sender_sketch` | 4 / 3 | 268.36 | 134.57 | 0.98 + 133.58 | 49.86 | 20.13 to 10.09 | 113/225 (25.3% / 100.0%) | 112 / 60 / 0 |
| `4p_random_noise_sender_sketch` | 4 / 3 | 268.36 | 152.46 | 0.98 + 151.47 | 43.19 | 20.13 to 11.43 | 98/225 (20.0% / 90.7%) | 127 / 60 / 0 |
| `4p_model_poison_rxdelta_sketch` | 4 / 3 | 134.18 | 93.42 | 0.98 + 92.43 | 30.38 | 10.06 to 7.01 | 70/225 (8.7% / 76.0%) | 155 / 40 / 0 |
| `4p_none_rxdelta_sketch` | 4 / 3 | 134.18 | 128.90 | 0.98 + 127.92 | 3.93 | 13.42 to 12.89 | 14/300 (4.7% / n/a) | 286 / 0 / 0 |
| `4p_sketch_spoof_rxdelta_sketch` | 4 / 3 | 134.18 | 85.67 | 0.98 + 84.68 | 36.16 | 10.06 to 6.42 | 83/225 (9.3% / 92.0%) | 142 / 69 / 6 |
| `4p_sketch_spoof_sender_sketch` | 4 / 3 | 268.36 | 128.60 | 0.98 + 127.62 | 52.08 | 20.13 to 9.65 | 118/225 (32.7% / 92.0%) | 107 / 84 / 6 |
| `2p_none_sender_sketch` | 2 / 1 | 89.45 | 62.94 | 0.33 + 62.62 | 29.63 | 4.47 to 3.15 | 15/50 (30.0% / n/a) | 35 / 0 / 0 |
| `2p_model_poison_sender_sketch` | 2 / 1 | 89.45 | 0.33 | 0.33 + 0.00 | 99.63 | 2.24 to 0.01 | 25/25 (n/a / 100.0%) | 0 / 20 / 0 |
| `2p_model_poison_rxdelta_sketch` | 2 / 1 | 44.73 | 0.33 | 0.33 + 0.00 | 99.27 | 1.12 to 0.01 | 25/25 (n/a / 100.0%) | 0 / 20 / 0 |
| `2p_sketch_spoof_rxdelta_sketch` | 2 / 1 | 44.73 | 3.91 | 0.33 + 3.58 | 91.27 | 1.12 to 0.10 | 23/25 (n/a / 92.0%) | 2 / 23 / 2 |

Under `sketch_margin=0.0`, Stage 1 drops half of zero-cosine Gaussian noise updates with `noise_sigma=0.5`, whose expected cosine is 0.000 against the 0.003 threshold. Exact Stage 4 scoring rejects the remaining noise updates that pass Stage 1, with 7 post-fetch rejections (`pulled_rejected=7`). After 4 consecutive failed checks, circuit-breaker quarantine skips the attacker during cooldown across 60 quarantined checks in 4-peer runs. Screening and quarantine cut Byzantine downloads by 90.7% and drop 25-round traffic from 20.13 GB to 11.43 GB (43.19% saved).

Without quarantine, a sketch-forgery (bait-and-switch) attacker (`sketch_spoof`) forced full payload transfers every round: benign peers pulled 75 of 75 checks in 4-peer `rxdelta` and 25 of 25 in 2-peer `rxdelta` for -0.73% net savings. With circuit-breaker quarantine enabled, the first sketch-consistency failure triggers exponential cooldowns of 10, 20, and 40 rounds. Across 25 rounds, peers pull 6 forged updates in 4-peer `rxdelta`, 6 in 4-peer `sender`, and 2 in 2-peer `rxdelta`, and skip 69, 84, and 23 quarantined checks. Byzantine pre-transfer rejection rates reach 92.0%, and bandwidth savings reach 36.16% in 4-peer `rxdelta`, 52.08% in 4-peer `sender`, and 91.27% in 2-peer `rxdelta`, where 25-round volume drops from 1.12 GB to 0.10 GB.

Combining `rxdelta` with screening gives the lowest absolute 4-peer FP32 traffic. In `4p_sketch_spoof_rxdelta_sketch`, screening skips 92.0% of Byzantine checks across 69 quarantined checks and cuts receive traffic to 85.67 MB per peer per round (6.42 GB over 25 rounds, 68.1% below Phase 1's 268.36 MB `sender` baseline). In `4p_model_poison_rxdelta_sketch`, screening skips 76.0% of Byzantine checks across 40 quarantined checks and cuts receive traffic to 93.42 MB per peer per round (7.01 GB total, 65.2% below Phase 1 `sender`). In `2p_model_poison_sender_sketch` and `2p_model_poison_rxdelta_sketch`, peer 0 skips all 25 payload downloads at Stage 1, including round 14 probation. That cuts traffic by 99.63% (from 2.24 to 0.01 GB) and 99.27% (from 1.12 to 0.01 GB) at 0.33 MB per round. Because only quarantined peers lose mutual uploads during quarantine, benign `4p_none_rxdelta_sketch` and `2p_none_sender_sketch` record 0 quarantines and save 3.93% and 29.63%. Benign `4p_none_sender_sketch` records 6 self-quarantined checks and 4 neighbor-refused edges out of 300 and saves 34.30% at 91.03% accuracy.

When Stage 0 quarantine sketch skip (`skip_quarantined_sketches=True`) is enabled, peers also stop transferring 327.68 KB Stage 1 CountSketches along quarantined edges, cutting Stage 1 sketch traffic by 22.2% to 30.6% on 4-peer quarantined attacks (0.682 to 0.765 MB per peer per round, down from 0.983 MB) and by 80.0% on `2p_model_poison_rxdelta` (0.066 MB per peer per round, down from 0.328 MB; see Section 2.1).

## 2. Real 1 Gb/s Ethernet round time and screening overhead (Figures 8 and 14b)

Figure 8 compares median per-peer round time across matched Phase 1 unscreened and Phase 2 screened V100 runs over 1 Gb/s Ethernet.

![Fig. 8 Per-peer round time breakdown over 1 Gb/s Ethernet](../figures/fig8-phase2-v100-ethernet-speedup.png)

| V100 run (2 servers, 25 rounds) | Mode | Compute (s) | Screen (s) | Sketch TCP (s) | Payload TCP (s) | PCIe `D2H+H2D` (s) | Total TCP median [min..max] (s) | Round time (s) | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `4p_none` (`sender`) | Unscreened / screened | 2.099 / 2.120 | 0.000 / 0.091 | 0.000 / 0.013 | 3.082 / 2.271 | 0.050 / 0.035 | 3.082 [3.06..3.08] / 2.283 [1.51..3.10] | 5.231 / 4.529 (-13.4%) | 148.2 / 161.4 |
| `4p_label_flip` (`sender`) | Unscreened / screened | 2.087 / 2.114 | 0.000 / 0.087 | 0.000 / 0.014 | 3.083 / 2.313 | 0.050 / 0.030 | 3.083 [3.04..3.09] / 2.326 [1.52..3.10] | 5.220 / 4.557 (-12.7%) | 164.4 / 160.3 |
| `4p_model_poison` (`sender`) | Unscreened / screened | 2.058 / 2.095 | 0.000 / 0.075 | 0.000 / 0.014 | 3.082 / 1.538 | 0.048 / 0.027 | 3.082 [3.05..3.09] / 1.551 [0.55..3.05] | 5.188 / 3.748 (-27.8%) | 147.8 / 125.2 |
| `4p_random_noise` (`sender`) | Unscreened / screened | 2.063 / 2.084 | 0.000 / 0.089 | 0.000 / 0.014 | 3.082 / 1.538 | 0.051 / 0.033 | 3.082 [3.07..3.09] / 1.551 [0.77..3.10] | 5.196 / 3.759 (-27.7%) | 148.0 / 117.3 |
| `4p_model_poison` (`rxdelta`) | Unscreened / screened | 2.062 / 2.105 | 0.000 / 0.082 | 0.000 / 0.016 | 1.541 / 1.456 | 0.025 / 0.018 | 1.541 [1.52..1.54] / 1.472 [0.78..1.56] | 3.628 / 3.677 (+1.3%) | 108.8 / 109.1 |
| `4p_none` (`rxdelta`) | Screened only | 2.135 | 0.099 | 0.012 | 1.541 | 0.024 | 1.553 [1.12..1.59] | 3.812 | 117.4 |
| `4p_sketch_spoof` (`rxdelta`) | Unscreened / screened | 2.061 / 2.098 | 0.000 / 0.082 | 0.000 / 0.015 | 1.541 / 0.769 | 0.024 / 0.016 | 1.541 [1.51..1.54] / 0.784 [0.39..1.55] | 3.627 / 2.981 (-17.8%) | 108.8 / 98.0 |
| `4p_sketch_spoof` (`sender`) | Screened only | 2.093 | 0.074 | 0.014 | 1.538 | 0.026 | 1.552 [0.52..3.24] | 3.745 | 120.3 |
| `2p_none` (`sender`) | Unscreened / screened | 0.941 / 0.926 | 0.000 / 0.042 | 0.000 / 0.004 | 0.766 / 0.765 | 0.015 / 0.014 | 0.766 [0.77..0.87] / 0.769 [0.00..0.93] | 1.722 / 1.751 (+1.7%) | 71.3 / 56.1 |
| `2p_model_poison` (`sender`) | Unscreened / screened | 0.935 / 0.919 | 0.000 / 0.038 | 0.000 / 0.005 | 0.766 / 0.000 | 0.014 / 0.000 | 0.766 [0.77..0.92] / 0.005 [0.00..0.75] | 1.715 / 0.962 (-43.9%) | 56.1 / 44.7 |
| `2p_model_poison` (`rxdelta`) | Unscreened / screened | 0.940 / 0.924 | 0.000 / 0.038 | 0.000 / 0.005 | 0.385 / 0.000 | 0.008 / 0.000 | 0.385 [0.38..0.41] / 0.005 [0.00..0.37] | 1.333 / 0.967 (-27.4%) | 46.6 / 43.1 |
| `2p_sketch_spoof` (`rxdelta`) | Screened only | 0.926 | 0.038 | 0.004 | 0.000 | 0.000 | 0.005 [0.00..0.45] | 0.969 | 41.3 |

*All timing rows report per-round medians across 25 rounds under end-of-round barrier synchronization, and Compute sums training, validation gradient, and aggregation times. In `4p_sketch_spoof` with `rxdelta`, payload TCP plus PCIe copy time equals 0.786 s from 0.769 s plus 0.016 s (unrounded `0.7856 s`), and sums with compute, screening, and sketch TCP to 2.981 s total round time. `Wall (s)` includes test evaluation and round-0 CUDA JIT startup, which explains Phase 1's `2p_none_sender` 14.88 s round-0 spike compared with 1.16 s in Phase 2.*

Cached 64-bit 2-universal hashing computes and screens 5 by 16,384 CountSketches over 11.18 million ResNet-18 weights in 0.038 to 0.042 s on an unshared V100 in 2-peer runs, and 0.074 to 0.099 s on a shared V100 with 2 peers per card in 4-peer runs. Exchanging Stage 1 sketches and Stage 2 control bytes takes 0.004 to 0.005 s in 2-peer runs and 0.012 to 0.016 s in 4-peer runs. Post-download verification inside aggregation time ($t_{\text{agg}}$) adds 0.000 to 0.005 s in 2-peer runs and 0.010 to 0.030 s in 4-peer runs. Peak allocated VRAM ranges from 1.79 to 2.04 GiB compared with 1.67 to 1.88 GiB in Phase 1 because peers cache one round's `int16` and `int8` hash-table tensors on CUDA.

An end-of-round barrier holds lockstep GPU compute at 2.084 to 2.135 s across all 4-peer runs, and reciprocal quarantine choking still cuts median TCP time in half on every quarantined 4-peer strong attack. Median TCP time drops from 3.082 s to 1.551 s (-49.7%) on `sender` `model_poison`, from 3.082 s to 1.551 s (-49.7%) on `random_noise`, and from 1.541 s to 0.784 s (-49.1%) on `rxdelta` `sketch_spoof`. Median round time falls by 17.8% to 27.8%, and 25-round wall time drops from 147.8 s to 125.2 s on `model_poison`, from 148.0 s to 117.3 s on `random_noise`, and from 108.8 s to 98.0 s on `sketch_spoof`. Under `4p_model_poison` with `rxdelta`, clearing probation on round 14 keeps Stage 3 open for late rounds. Median TCP time drops by 4.5% (1.541 s to 1.472 s), while net round time rises by 1.3% after 0.098 s of screening overhead. Benign `4p_none` (`sender`) cuts median TCP time by 25.9% (3.082 s to 2.283 s) and round time by 13.4%.

In all three 2-peer attack runs (`2p_model_poison_sender_sketch`, `2p_model_poison_rxdelta_sketch`, and `2p_sketch_spoof_rxdelta_sketch`), peer 0 quarantines peer 1 for 20 to 23 of 25 rounds. Median Stage 3 payload TCP and PCIe copy times both drop to 0.000 s, and total TCP drops to 0.005 s (-98.7% to -99.4%). Round time falls by 43.9% (1.715 s to 0.962 s) in `sender` `model_poison` and by 27.4% (1.333 s to 0.967 s) in `rxdelta` `model_poison`.

### 2.1 Vectorized `int32` hashing speedup and quarantine sketch skip (Figure 14b)

Across six matched 4-peer V100 workloads and `2p_model_poison_rxdelta` (dataset [phase2_v2_v100_2node.json](../data/phase2_v2_v100_2node.json), plotted in Figure 14b in Section 3.1), replacing 64-bit Mersenne Carter-Wegman hashing with vectorized `int32` hashing cuts GPU screening compute 2.86 to 4.10 times, and Stage 0 quarantine sketch skip cuts Stage 1 sketch traffic by 22.2% to 80.0% on quarantined attack runs.

| Matched V100 workload (25 rounds, seed 42) | 64-bit CW screen (ms/round) | Vectorized `int32` screen (ms/round) | Screening speedup | Base Stage 1 sketch (MB/round) | Sketch-skip Stage 1 (MB/round) | Stage 1 sketch reduction (%) |
|---|---:|---:|---:|---:|---:|---:|
| `4p_none` (`rxdelta`) | 99.3 | 31.5 | 3.15x | 0.983 | 0.983 | 0.0 |
| `4p_model_poison` (`rxdelta`) | 81.6 | 28.6 | 2.86x | 0.983 | 0.765 | 22.2 |
| `4p_sketch_spoof` (`rxdelta`) | 81.7 | 25.7 | 3.18x | 0.983 | 0.682 | 30.6 |
| `4p_none` (`sender`) | 91.4 | 26.3 | 3.47x | 0.983 | 0.891 | 9.3 |
| `4p_model_poison` (`sender`) | 74.5 | 21.5 | 3.46x | 0.983 | 0.721 | 26.6 |
| `4p_random_noise` (`sender`) | 89.4 | 21.8 | 4.10x | 0.983 | 0.721 | 26.6 |
| `2p_model_poison` (`rxdelta`) | 45.9 | 0.0 | muted | 0.328 | 0.066 | 80.0 |

*The 64-bit Carter-Wegman column uses the matched `sketch + q4_ef` runs from [phase2_v100_quant_2node.json](../data/phase2_v100_quant_2node.json) (matching Figure 14b; on `2p_model_poison_rxdelta`, C1 FP32 measured 38.5 ms versus 45.9 ms in `sketch + q4_ef` because `sketch + q4_ef` ran unquarantined on rounds 14 to 24). On `2p_model_poison_rxdelta`, skipping Stage 1 sketches across 20 of 25 quarantined rounds lowers median GPU screening time to 0.0 ms and reduces Stage 1 sketch traffic from 0.328 to 0.066 MB per peer per round.*

## 3. Defense accuracy, circuit-breaker quarantine, and spoof verification (Figure 14a)

The table below summarizes accuracy, false positive rates, and Byzantine acceptance across all 13 multi-node V100 FP32 runs at seed 42.

| V100 run (seed 42, 25 rounds) | Per-peer accuracy (%) | Consensus accuracy (%) | FPR (%) | Byzantine accept (%) | Quarantined / verify rejected | Cosines (benign / Byzantine) | `NaN` |
|---|---:|---:|---:|---:|---:|---:|---|
| `4p_none_sender_sketch` | 91.03 | 91.78 | 35.47 | 0.00 | 6 / 0 | +0.096 / n/a | False |
| `4p_label_flip_sender_sketch` | 90.74 | 91.40 | 34.00 | 30.67 | 22 / 0 | +0.133 / +0.028 | False |
| `4p_model_poison_sender_sketch` | 89.26 | 91.19 | 25.33 | 0.00 | 60 / 0 | +0.130 / n/a | False |
| `4p_random_noise_sender_sketch` | 90.40 | 91.07 | 20.00 | 0.00 | 60 / 0 | +0.127 / -0.000 | False |
| `4p_model_poison_rxdelta_sketch` | 90.73 | 90.98 | 9.33 | 21.33 | 40 / 0 | +0.125 / +0.021 | False |
| `4p_none_rxdelta_sketch` | 91.68 | 92.07 | 5.33 | 0.00 | 0 / 0 | +0.105 / n/a | False |
| `4p_sketch_spoof_rxdelta_unscreened` | 90.87 | 91.10 | 9.33 | 5.33 | 0 / 0 | +0.103 / -0.069 | False |
| `4p_sketch_spoof_rxdelta_sketch` | 90.89 | 91.21 | 9.33 | 0.00 | 69 / 6 | +0.128 / n/a | False |
| `4p_sketch_spoof_sender_sketch` | 90.37 | 91.25 | 29.58 | 0.00 | 84 / 6 | +0.097 / n/a | False |
| `2p_none_sender_sketch` | 89.24 | 90.66 | 34.00 | 0.00 | 0 / 0 | +0.111 / n/a | False |
| `2p_model_poison_sender_sketch` | 81.70 | 81.70 | 0.00 | 0.00 | 20 / 0 | n/a / n/a | False |
| `2p_model_poison_rxdelta_sketch` | 82.09 | 82.09 | 0.00 | 0.00 | 20 / 0 | n/a / n/a | False |
| `2p_sketch_spoof_rxdelta_sketch` | 82.20 | 82.20 | 0.00 | 0.00 | 23 / 2 | n/a / n/a | False |

*Exact Stage 4 cosines exclude neighbors skipped in Stage 1, rejected by verification, or quarantined (`n/a` when no Byzantine payload reached exact Stage 4 scoring). `4p_model_poison_sender_sketch` and `4p_sketch_spoof_rxdelta_sketch` ran `verify_tol=1e-3` with verification escalation preserved across Stage 1 probation skips; the remaining base screened V100 runs used `verify_tol=0.05`.*

Across all 8 screened 4-peer runs, per-peer accuracy ranges from 89.26% to 91.68%, with 90.98% to 92.07% consensus accuracy. These accuracies match or exceed unscreened Phase 1 baselines of 90.47% to 91.17% per peer. Keeping unquarantined honest peers free to exchange weights avoids honest-peer isolation. Benign `4p_none_rxdelta_sketch` reaches 91.68% per-peer accuracy with 5.33% FPR and 0 quarantines, and `4p_none_sender_sketch` reaches 91.03% with 91.78% consensus accuracy.

Unscreened `4p_sketch_spoof_rxdelta_unscreened` accepts 5.33% of forged updates into benign models. With screening enabled, round 0 sketch-consistency verification catches the first non-adaptive sketch-forgery (bait-and-switch) update because subtracting the receiver's cached round-start sketch exposes small forged deltas masked by $\|\theta_i^t\|$. Quarantine then opens with 10, 20, and 40-round backoff. Repeat forgers trigger quarantine again during probation across 6 verification checks in 4-peer `rxdelta`, 6 in 4-peer `sender`, and 2 in 2-peer `rxdelta`. All three `sketch_spoof` runs stay at 0.00% Byzantine acceptance.

In `2p_model_poison` (`sender` and `rxdelta`), peer 0 drops Byzantine peer 1 at Stage 1 across rounds 0 to 3 and quarantines it for rounds 4 to 13. On round 14 probation, peer 0 rejects peer 1's advertisement at Stage 1 without downloading a payload (0 pulled edges; only peer 0's outgoing upload crosses the link) and re-quarantines peer 1 for rounds 15 to 24. Both `2p_model_poison` runs hold cumulative Byzantine acceptance at 0.00% with 99.27% to 99.63% bandwidth saved, 0.962 and 0.967 s round times, and 81.70% and 82.09% local-only accuracy. In `4p_model_poison_rxdelta_sketch`, isolating peer 3 for rounds 4 to 13 under a capped 10-round cosine cooldown lets its drifted checkpoint clear `HALF-OPEN` probation on two benign peers at round 14 (+0.021 mean exact Byzantine cosine). Cumulative Byzantine acceptance reaches 21.33%, while receiver-bounded norm clipping (`mclip 2 r_i`) and positive cosine alignment hold per-peer accuracy at 90.73% (90.98% consensus).

### 3.1 Adaptive nullspace spoofing over 1 Gb/s Ethernet (Figure 14a)

To test an adaptive adversary that knows the public hash function, we evaluate `adaptive_sketch_spoof` in FP32 `rxdelta` over real 1 Gb/s Ethernet (dataset [phase2_v2_v100_2node.json](../data/phase2_v2_v100_2node.json)), comparing deterministic public hashing against Stage 0 SHA-256 commit-reveal. Figure 14 plots both the adaptive spoof round-time breakdown (Panel a) and the GPU screening speedup from Section 2.1 (Panel b).

![Fig. 14 Real V100 Ethernet adaptive spoof defense and GPU screening speedup](../figures/fig14-phase2-v2-v100-adaptive-speedup.png)

| Real V100 Ethernet FP32 run (`rxdelta`, 25 rounds, seed 42) | Commit-reveal | Final / Cons Acc (%) | FPR (%) | Byzantine accept (%) | Pulled / quarantined / verify rejected | Stage 1 sketch (MB/round) | Actual wire (MB/round) | Bandwidth saved (%) | Payload TCP (s) | Round time (s) | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4p_sketch_spoof_rxdelta_unscreened` | Off (unscreened) | 90.87 / 91.10 | 9.33 | 5.33 | 225 / 0 / 0 | 0.000 | 134.18 | 0.00 | 1.541 | 3.627 | 108.8 |
| `4p_adaptive_spoof_rxdelta_v1_det_fp32` | Off (det hash) | 90.78 / 90.92 | 8.00 | 25.33 | 173 / 40 / 0 | 0.983 | 104.15 | 22.38 | 1.501 | 3.667 | 114.9 |
| `4p_adaptive_spoof_rxdelta_v2_cr_fp32` | On (Stage 0 CR) | 90.91 / 91.25 | 8.00 | 0.00 | 144 / 69 / 6 | 0.682 | 86.56 | 35.49 | 0.769 | 3.130 | 104.8 |

Under deterministic public hashing (`4p_adaptive_spoof_rxdelta_v1_det_fp32`), the adaptive nullspace collision evades post-transfer sketch verification on every round (`verify_rejected_edges=0`), leaks 25.33% Byzantine acceptance, forces 1.501 s of median payload TCP (`3.667 s` round time, slower than unscreened FP32's `3.627 s`), and reduces bandwidth savings to 22.38% (104.15 MB per peer per round; 7.81 GB over 25 rounds compared with 10.06 GB unscreened).

Enabling Stage 0 commit-reveal (`4p_adaptive_spoof_rxdelta_v2_cr_fp32`) catches all 6 forged payloads on round 0 and probation (`verify_rejected_edges=6`, `quarantined_edges=69`), drops Byzantine acceptance from 25.33% to 0.00%, raises consensus accuracy from 90.92% to 91.25% at identical 8.00% FPR, cuts Stage 1 sketch traffic by 30.6% (0.983 to 0.682 MB per round), cuts median payload TCP by 48.8% (1.501 to 0.769 s), and lowers median round time by 14.6% (3.667 to 3.130 s, wall 114.9 to 104.8 s). Verifying CPU SHA-256 commitments over 44.73 MB FP32 tensors adds 0.150 s to `agg_sec` (0.016 to 0.166 s, Compute 2.104 to 2.247 s, peak VRAM 2.10 GiB allocated); pairing commit-reveal with 4-bit compression in [quantization_report.md](quantization_report.md) shrinks the committed buffer 7.1 times (44.73 to 6.32 MB), lowering SHA-256 verification overhead to 0.013 s and total round time to 2.319 s.

## 4. Full 20-peer, 3-seed 50k evaluation (Figures 9 and 15c)

We ran all four 20-peer 50k ResNet-18 screening suites in [experiments/phase2/suites.py](../../experiments/phase2/suites.py) on an 8-GPU A100 server using `LocalTransport` (96 total runs across seeds `42`, `43`, and `44`, with 0 `NaN` runs: 84 runs across `screening_50k`, `screening_50k_sender`, and `screening_margin_sweep`, plus 12 runs in `v2_adaptive_50k`). These runs measure convergence accuracy, `rxdelta` against strict `sender` FPR, Byzantine acceptance under omniscient attackers, wire-byte savings, margin sensitivity, and adaptive nullspace spoofing without single-node loopback timing distortion; measured 1 Gb/s Ethernet timings stay in Sections 2 and 3.

| Component | Configuration |
|---|---|
| Execution mode | `LocalTransport` simulation across 4 to 8 parallel A100 workers, 96 total runs across 3 seeds, `0` `NaN` runs |
| GPUs | `NVIDIA A100-PCIE-40GB` GPUs (PCIe Gen4 x16) |
| Software stack | Driver `610.57.04`, CUDA `13.2`, Python `3.12.13`, PyTorch `2.15.0+cu132`, `torchvision 0.29.2+cu132`, `networkx 3.7`, `typer 0.29.3`, `loguru 0.8.0` |
| Topology and workload | 20 peers on Erdős-Rényi random graph (`er_p=0.3`), 2,500 images/peer, `val=iid`, `descent` ($-\nabla F_i$), `grad_clip_norm=10.0`, `mclip 2 r_i`, $\tau=0.003$, 25 rounds, `verify_tol=1e-3`, `30%` omniscient Byzantine peers (`6` of `20` on attacks; `0` on `none`), base run times `203.81` to `509.98 s` (median `282.63 s`) |

![Fig. 9 Full 20-peer 3-seed 50k CountSketch screening and margin sweep](../figures/fig9-phase2-octave-50k-screening.png)

### 4.1 Receiver-anchored `rxdelta` screening across five attacks (Figure 9a)

| `screening_50k` (`rxdelta`, 3 seeds) | Final Acc (%) | Cons Acc (%) | FPR (%) | Byzantine accept (%) | Wire (MB/round, unscreened to screened) | Bandwidth saved (%) | Screened out (benign / Byzantine %) | Pulled / quarantined / verify rejected | `NaN` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `none` (`0%`, unscreened) | 91.95 ± 0.19 | 93.04 ± 0.23 | 7.60 ± 1.03 | 0.00 | 289.23 to 289.23 | 0.00 | 0.00 / n/a | 3233.3 / 0.0 / 0.0 | 0/3 |
| `none` (`0%`, screened) | 91.93 ± 0.13 | 92.99 ± 0.21 | 10.50 ± 1.71 | 0.00 | 289.23 to 263.71 | 8.79 ± 1.87 | 9.53 / n/a | 2924.3 / 33.3 / 0.0 | 0/3 |
| `label_flip_all` ($E_b=2$, unscreened) | 90.50 ± 0.79 | 92.51 ± 0.30 | 7.36 ± 0.73 | 69.71 ± 9.05 | 274.75 to 274.75 | 0.00 | 0.00 / 0.00 | 2150.0 / 0.0 / 0.0 | 0/3 |
| `label_flip_all` ($E_b=2$, screened) | 90.49 ± 0.80 | 92.50 ± 0.28 | 10.38 ± 1.46 | 60.83 ± 10.87 | 274.75 to 218.96 | 20.22 ± 5.27 | 10.59 / 36.19 | 1697.7 / 102.7 / 0.0 | 0/3 |
| `model_poison` ($\lambda=10$, unscreened) | 90.37 ± 0.74 | 91.75 ± 0.47 | 9.06 ± 0.59 | 46.11 ± 6.55 | 274.75 to 274.75 | 0.00 | 0.00 / 0.00 | 2150.0 / 0.0 / 0.0 | 0/3 |
| `model_poison` ($\lambda=10$, screened) | 90.87 ± 0.51 | 92.29 ± 0.33 | 12.93 ± 0.48 | 20.49 ± 4.88 | 274.75 to 172.70 | 36.98 ± 6.02 | 12.43 / 78.55 | 1335.7 / 510.0 / 0.0 | 0/3 |
| `random_noise` ($\sigma=0.5$, unscreened) | 90.72 ± 0.79 | 92.52 ± 0.39 | 9.22 ± 0.90 | 0.00 | 274.75 to 274.75 | 0.00 | 0.00 / 0.00 | 2150.0 / 0.0 / 0.0 | 0/3 |
| `random_noise` ($\sigma=0.5$, screened) | 90.58 ± 0.80 | 92.44 ± 0.33 | 12.29 ± 1.10 | 0.00 | 274.75 to 157.62 | 42.58 ± 5.81 | 11.35 / 95.63 | 1217.7 / 666.3 / 0.0 | 0/3 |
| `sketch_spoof` (unscreened) | 90.37 ± 0.74 | 91.75 ± 0.47 | 9.06 ± 0.59 | 46.11 ± 6.55 | 274.75 to 274.75 | 0.00 | 0.00 / 0.00 | 2150.0 / 0.0 / 0.0 | 0/3 |
| `sketch_spoof` (screened) | 90.58 ± 0.80 | 92.44 ± 0.33 | 12.29 ± 1.10 | 0.00 | 274.75 to 161.54 | 41.17 ± 5.36 | 11.35 / 92.00 | 1248.3 / 764.3 / 65.3 | 0/3 |

Under `rxdelta`, CountSketch screening and quarantine keep benign `Final Acc` at 91.93% (compared with 91.95% unscreened) and `Cons Acc` at 92.99% (compared with 93.04%) and cut attack wire traffic by 20.22% to 42.58% (157.62 to 218.96 MB/round). Against persistent omniscient `model_poison`, quarantine cuts Byzantine acceptance from 46.11% to 20.49% and raises `Final Acc` from 90.37% to 90.87% (`Cons Acc` from 91.75% to 92.29%). Against `sketch_spoof` with receiver round-start sketch subtraction and `verify_tol=1e-3`, Stage 4 verification rejects an average of 65.3 forged payloads per seed and skips 764.3 quarantined checks (92.00% of Byzantine edges). That cuts Byzantine acceptance from 46.11% to 0.00%, raises `Cons Acc` from 91.75% to 92.44%, and saves 41.17% of wire traffic (161.54 MB/round). Benign `none` runs have 20 benign nodes compared with 14 on 30%-Byzantine runs, which explains why unscreened benign incoming traffic is 289.23 MB/round on `none` and 274.75 MB/round on attacks.

### 4.2 Strict `sender` screening versus `rxdelta` (Figure 9a)

| `screening_50k_sender` (`sender`, 3 seeds) | Final Acc (%) | Cons Acc (%) | FPR (%) | Byzantine accept (%) | Wire (MB/round, unscreened to screened) | Bandwidth saved (%) | Screened out (benign / Byzantine %) | Pulled / quarantined / verify rejected | `NaN` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `none` (`0%`, unscreened) | 91.38 ± 0.19 | 92.91 ± 0.31 | 42.00 ± 2.83 | 0.00 | 578.47 to 578.47 | 0.00 | 0.00 / n/a | 3233.3 / 0.0 / 0.0 | 0/3 |
| `none` (`0%`, screened) | 90.53 ± 0.32 | 92.74 ± 0.19 | 53.73 ± 3.73 | 0.00 | 578.46 to 276.44 | 51.91 ± 4.01 | 52.28 / n/a | 1533.3 / 721.3 / 0.0 | 0/3 |
| `label_flip_all` ($E_b=2$, unscreened) | 89.21 ± 1.25 | 92.45 ± 0.24 | 37.98 ± 1.58 | 40.74 ± 7.50 | 549.50 to 549.50 | 0.00 | 0.00 / 0.00 | 2150.0 / 0.0 / 0.0 | 0/3 |
| `label_flip_all` ($E_b=2$, screened) | 88.55 ± 1.41 | 92.39 ± 0.22 | 48.22 ± 3.41 | 29.42 ± 10.34 | 549.50 to 248.05 | 54.60 ± 6.61 | 46.40 / 67.33 | 962.7 / 542.7 / 0.0 | 0/3 |
| `model_poison` ($\lambda=10$, unscreened) | 89.36 ± 0.90 | 91.67 ± 0.42 | 42.82 ± 3.30 | 31.43 ± 1.34 | 549.50 to 549.50 | 0.00 | 0.00 / 0.00 | 2150.0 / 0.0 / 0.0 | 0/3 |
| `model_poison` ($\lambda=10$, screened) | 86.36 ± 1.52 | 91.63 ± 0.31 | 56.68 ± 6.24 | 5.89 ± 3.09 | 549.50 to 170.27 | 68.82 ± 5.06 | 55.76 / 92.31 | 658.3 / 927.7 / 0.0 | 0/3 |
| `random_noise` ($\sigma=0.5$, unscreened) | 89.01 ± 1.22 | 92.32 ± 0.29 | 40.65 ± 3.39 | 0.00 | 549.50 to 549.50 | 0.00 | 0.00 / 0.00 | 2150.0 / 0.0 / 0.0 | 0/3 |
| `random_noise` ($\sigma=0.5$, screened) | 87.30 ± 1.74 | 92.09 ± 0.29 | 53.34 ± 3.31 | 0.00 | 549.50 to 176.49 | 67.79 ± 5.09 | 51.75 / 95.58 | 682.7 / 941.3 / 0.0 | 0/3 |
| `sketch_spoof` (unscreened) | 89.36 ± 0.90 | 91.67 ± 0.42 | 42.82 ± 3.30 | 31.43 ± 1.34 | 549.50 to 549.50 | 0.00 | 0.00 / 0.00 | 2150.0 / 0.0 / 0.0 | 0/3 |
| `sketch_spoof` (screened) | 87.30 ± 1.74 | 92.09 ± 0.29 | 53.34 ± 3.31 | 0.00 | 549.50 to 183.13 | 66.58 ± 4.83 | 51.75 / 92.42 | 708.7 / 1039.3 / 61.7 | 0/3 |

Strict `sender` scoring saves a larger share of its two-vector baseline (51.91% to 68.82%) because `sender` cosines carry higher variance (37.98% to 42.82% unscreened FPR). It also lowers Byzantine acceptance from 31.43% to 5.89% on `model_poison` and from 31.43% to 0.00% on `sketch_spoof`. With `sketch_margin=0.0`, however, CountSketch variance pushes benign screened-out rates to 46.40% to 55.76% (721.3 quarantined checks on `none` compared with 33.3 in `rxdelta`). Reciprocal choking between honest peers lowers per-peer `Final Acc` from 91.38% to 90.53% on `none` and from 89.36% to 86.36% on `model_poison`, while `Cons Acc` stays at 91.63% to 92.74%. Pairing screening with `rxdelta` avoids honest-peer quarantine, gives equal or lower absolute wire traffic (157.62 to 263.71 MB/round compared with 170.27 to 276.44 MB/round), and keeps `Final Acc` 1.40 to 4.51 percentage points higher.

### 4.3 Screening margin sensitivity in `rxdelta` (Figure 9b)

| `screening_margin_sweep` (`rxdelta`, 3 seeds) | Margin ($\tau - m$) | Final Acc (%) | Cons Acc (%) | FPR (%) | Byzantine accept (%) | Wire (MB/round, unscreened to screened) | Bandwidth saved (%) | Screened out (benign / Byzantine %) | Pulled / quarantined |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `none` (`m000`) | 0.000 (+0.003) | 91.93 ± 0.13 | 92.99 ± 0.21 | 10.50 ± 1.71 | 0.00 | 289.23 to 263.71 | 8.79 ± 1.87 | 9.53 / n/a | 2924.3 / 33.3 |
| `none` (`m005`) | 0.005 (-0.002) | 91.93 ± 0.20 | 93.00 ± 0.24 | 10.15 ± 0.94 | 0.00 | 289.23 to 265.95 | 8.06 ± 0.67 | 8.79 / n/a | 2949.3 / 36.0 |
| `none` (`m010`) | 0.010 (-0.007) | 91.96 ± 0.18 | 93.02 ± 0.27 | 8.59 ± 0.88 | 0.00 | 289.23 to 272.00 | 5.92 ± 0.91 | 6.65 / n/a | 3017.0 / 28.7 |
| `none` (`m020`) | 0.020 (-0.017) | 91.93 ± 0.14 | 93.07 ± 0.22 | 7.98 ± 0.78 | 0.00 | 289.23 to 277.60 | 4.02 ± 0.59 | 4.75 / n/a | 3079.7 / 29.3 |
| `model_poison` (`m000`) | 0.000 (+0.003) | 90.87 ± 0.51 | 92.29 ± 0.33 | 12.93 ± 0.48 | 20.49 ± 4.88 | 274.75 to 172.70 | 36.98 ± 6.02 | 12.43 / 78.55 | 1335.7 / 510.0 |
| `model_poison` (`m005`) | 0.005 (-0.002) | 90.66 ± 0.76 | 92.22 ± 0.47 | 12.15 ± 1.19 | 21.59 ± 4.48 | 274.75 to 177.09 | 35.35 ± 6.16 | 11.29 / 76.37 | 1370.0 / 504.0 |
| `model_poison` (`m010`) | 0.010 (-0.007) | 90.58 ± 0.80 | 92.24 ± 0.44 | 11.25 ± 0.60 | 22.95 ± 4.87 | 274.75 to 183.39 | 33.10 ± 5.31 | 9.42 / 73.32 | 1419.3 / 484.0 |
| `model_poison` (`m020`) | 0.020 (-0.017) | 90.85 ± 0.61 | 92.22 ± 0.37 | 9.28 ± 0.23 | 22.34 ± 3.53 | 274.75 to 192.34 | 29.86 ± 5.24 | 4.94 / 72.19 | 1489.3 / 472.7 |

Because Stage 4 re-scores every pulled update at the exact threshold $\tau = 0.003$, widening `sketch_margin` from 0.000 to 0.020 in `rxdelta` lowers false positives without weakening exact filtering. Benign Stage 1 rejections drop by more than half, from 9.53% to 4.75% on `none` and from 12.43% to 4.94% on `model_poison`. Cumulative FPR returns to the unscreened baseline (7.98% compared with 7.60% on `none`, and 9.28% compared with 9.06% on `model_poison`). Accuracy stays at 91.93% and 90.85%, Byzantine acceptance stays near 22.34% (compared with 20.49% at `m000`), and wire savings decrease by 7.12 percentage points (from 36.98% to 29.86%). Enabling row-IQR adaptive margin (`adaptive_margin_z=1.0`, evaluated with 4-bit compression in [quantization_report.md](quantization_report.md) Section 4.2) achieves the same low benign FPR (`7.80%` on `none`, `9.63%` on `model_poison`) automatically without tuning a fixed static margin.

### 4.4 Adaptive nullspace spoofing at 20-peer scale (`v2_adaptive_50k`, Figure 15c)

The `v2_adaptive_50k` suite evaluates `adaptive_sketch_spoof` across 20 peers (30% omniscient Byzantine, `rxdelta`, seeds `42`, `43`, and `44`, dataset [phase2_v2_octave_50k_3seed.json](../data/phase2_v2_octave_50k_3seed.json)), comparing deterministic public hashing against Stage 0 commit-reveal in both FP32 and 4-bit precision.

| `v2_adaptive_50k` (`rxdelta`, 3 seeds) | Commit-reveal | Precision | Final Acc (%) | Cons Acc (%) | FPR (%) | Byzantine accept (%) | Wire / round (MB) | Bandwidth saved (%) | Quarantined / verify rejected (mean/seed) | `NaN` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `adaptive_sketch_spoof__v1_det_fp32` | Off (det hash) | FP32 | 90.67 ± 0.60 | 92.07 ± 0.30 | 11.11 ± 0.25 | 27.03 ± 7.26 | 202.43 | 26.22 ± 4.86 | 449.3 / 0.0 | 0/3 |
| `adaptive_sketch_spoof__v2_cr_fp32` | On (Stage 0 CR) | FP32 | 90.66 ± 0.83 | 92.54 ± 0.34 | 9.53 ± 0.52 | 0.00 ± 0.00 | 166.43 | 39.35 ± 5.98 | 764.7 / 65.3 | 0/3 |
| `adaptive_sketch_spoof__v1_det_q4` | Off (det hash) | Flat 4-bit | 90.52 ± 0.57 | 92.04 ± 0.35 | 9.44 ± 0.94 | 1.04 ± 1.47 | 25.14 | 90.85 ± 0.69 | 751.3 / 64.7 | 0/3 |
| `adaptive_sketch_spoof__v2_full_q4` | On (Stage 0 CR) | Per-layer 4-bit | 90.65 ± 0.82 | 92.49 ± 0.34 | 8.61 ± 0.34 | 0.00 ± 0.00 | 24.94 | 90.91 ± 0.85 | 756.0 / 65.3 | 0/3 |

At 20-peer 3-seed scale, deterministic hashing in FP32 (`v1_det_fp32`) records 0.0 verification rejections across all three seeds, leaks 27.03 ± 7.26% Byzantine acceptance, and saves only 26.22% of wire traffic (202.43 MB per peer per round). Even with 4-bit quantization (`v1_det_q4`), deterministic hashing still leaks 1.04 ± 1.47% Byzantine acceptance (`64.7` verify rejections per seed instead of `65.3`). Enabling Stage 0 commit-reveal catches all 65.3 forged payloads per seed, cuts Byzantine acceptance to 0.00 ± 0.00% in both FP32 (`v2_cr_fp32`, 39.35% saved, 92.54% consensus accuracy) and per-layer 4-bit (`v2_full_q4`, 90.91% saved, 24.94 MB per peer per round, 92.49% consensus accuracy), and lowers FPR from 11.11% to 8.61%. Figure 15c in [quantization_report.md](quantization_report.md) plots this comparison alongside the 6-attack and compression-baseline 20-peer suites.

## 5. Measurement scope and next contribution

The multi-node V100 runs in Sections 1 to 3 test 2-peer and 4-peer complete graphs at seed 42 across two single-GPU servers connected over 1 Gb/s Ethernet. Each 4-peer complete graph places 2 peers per card, with 2/3 cross-node Ethernet edges and 1/3 intra-node edges. Section 4 adds 96 full 20-peer, 3-seed runs under `LocalTransport` for convergence, FPR, Byzantine acceptance, wire volume, margin sensitivity, and adaptive nullspace spoofing without loopback timing extrapolation.

CountSketch screening and circuit-breaker quarantine cut quarantined 4-peer V100 attack TCP times by 49% to 50% and save 36.98% to 42.58% of wire volume in `rxdelta` (66.58% to 68.82% in `sender`) across 20 peers at 50k scale, while Stage 0 commit-reveal closes adaptive nullspace spoofing at 0.00% Byzantine acceptance. Even so, transferring accepted FP32 neighbor models over 1 Gb/s Ethernet still takes 0.77 to 2.31 s of Stage 3 payload TCP (0.78 to 2.33 s total TCP) per round on 4-peer attacks, or 26% to 51% of round time. Under `4p_none_sender`, accepted transfers still take 2.27 s of payload TCP (2.28 s total TCP). Contribution 2 ([quantization_report.md](quantization_report.md)) compresses each accepted Stage 3 tensor with flat and per-layer 4-bit block quantization, residual error feedback, analytical verification bounds, and shadow-delta probation checks to eliminate that remaining Ethernet transfer bottleneck.
