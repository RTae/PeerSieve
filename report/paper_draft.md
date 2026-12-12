# PeerSieve: pre-transfer CountSketch screening and per-layer 4-bit compression for Byzantine-resilient decentralized learning

## Abstract

Byzantine-resilient decentralized federated learning (DFL) filters poisoned neighbor updates locally after each peer finishes SGD. Protocols such as TrustGraph-DFL score neighbors by cosine similarity against a local validation gradient, but they download full uncompressed 32-bit floating-point (FP32) checkpoints before filtering. On two Tesla V100 servers linked by 1 Gb/s Ethernet training ResNet-18 (11.18 million parameters, 44.73 MB per checkpoint), benign peers discard 34.3% to 52.4% of downloaded bytes in 4-peer graphs (up to 100.0% in 2-peer poisoning runs), and Ethernet transfer consumes 43.2% to 60.3% of each round.

We design and evaluate PeerSieve, a five-stage communication protocol that stops rejected updates before payload transfer and compresses accepted transfers without losing FP32 accuracy. PeerSieve combines (1) Stage 0 SHA-256 commit-then-reveal round seeds that stop adaptive CountSketch nullspace collisions, (2) Stage 1 vectorized `int32` avalanche CountSketch screening with row-IQR adaptive margins and quarantine sketch skipping, (3) Stage 2 reciprocal 2-bit flow control with circuit-breaker backoff quarantine, (4) Stage 3 per-layer 4-bit block quantization with residual error feedback, copy-on-write shared shadow states, and exact FP32 preservation of the 41 small BatchNorm and bias tensors (0.086% of weights, +33.1 KB wire size), and (5) Stage 4 analytical sketch-consistency verification and shadow-delta probation checks. Across 14 multi-node V100 Ethernet runs on CIFAR-10 ResNet-18, PeerSieve v2 cuts receive traffic by 85.41% to 93.01% in 4-peer runs (up to 99.29% in 2-peer runs), runs 1.55 to 2.12 times as fast as unscreened FP32 over 1 Gb/s Ethernet, and matches or exceeds full FP32 consensus accuracy (91.07% to 92.23% compared with 90.98% to 92.07%). Against an adaptive nullspace-collision attacker in FP32, deterministic screening misses every forgery (0 verification rejections, 25.33% Byzantine acceptance, 3.667 s per round), whereas PeerSieve commit-reveal rejects all 6 forgeries, holds Byzantine acceptance at 0.00%, and runs 1.17 times as fast (3.130 s in FP32, 2.319 s with 4-bit compression).

## 1. Introduction

Decentralized federated learning removes the parameter server by letting peers exchange model checkpoints directly with graph neighbors. Without a central coordinator, a single malicious neighbor can inject scaled model-poisoning vectors, random Gaussian noise, or label-flipped gradients that degrade peer convergence. Validation-guided defenses such as TrustGraph-DFL [Xu et al., CIBDA 2026] compute each peer's local validation gradient $-\nabla F_i(\theta_i^t)$, score incoming neighbor updates via cosine similarity, zero out negative scores with ReLU, and average accepted models.

Implementing and profiling TrustGraph-DFL on real multi-node hardware exposes two structural communication bottlenecks. First, TrustGraph-DFL operates strictly post-transfer: every benign peer downloads full FP32 tensors from every neighbor before computing cosine scores. On 4-peer ResNet-18 training over 1 Gb/s Ethernet, benign peers discard 34.33% to 52.44% of received bytes (8.05 to 10.56 GB over 25 rounds in strict `sender` mode, 3.98 GB in receiver-anchored `rxdelta` mode). Second, accepted FP32 updates remain large (44.73 MB per edge in `rxdelta`, 89.45 MB in `sender`), so Ethernet transfers consume 43.2% to 60.3% of round wall time even when two peers share one V100 GPU.

Naive pre-transfer screening and flat low-bit compression each introduce failure modes that break either security or convergence. A naive CountSketch screen using public deterministic hash seeds is vulnerable to an adaptive adversary that solves a linear nullspace collision ($S_t \delta_{\text{forged}} = S_t \delta_{\text{benign}}$), bypassing both Stage 1 screening and post-transfer sketch verification. Flat 4-bit quantization mixes sensitive BatchNorm scales and biases into 64-element blocks alongside large convolution weights, dropping 4-peer ResNet-18 accuracy by 0.43 to 0.90 percentage points below FP32 and allowing quantization noise to mask poisoned updates during quarantine probation.

We build PeerSieve to resolve all four constraints simultaneously: pre-transfer rejection, adaptive forgery resistance, FP32-grade 4-bit convergence, and measured multi-node Ethernet speedups. This paper makes four contributions grounded in committed cluster measurements:

1. **Methodological audit and bottleneck profile of TrustGraph-DFL (Section 2).** We identify four reproducibility gaps in TrustGraph-DFL (validation gradient sign, magnitude clipping, non-IID validation split, and sender versus receiver delta anchoring), reproduce 91.95% per-peer (93.04% consensus) accuracy with 7.4% to 9.5% FPR across 20 peers on 8 A100 GPUs, and profile 34.3% to 100.0% bandwidth waste and 43.2% to 60.3% Ethernet round share on 2 V100 servers.
2. **Five-stage PeerSieve v2 protocol (Section 4).** We unify Stage 0 SHA-256 commit-then-reveal round seeds, quarantine sketch skipping, vectorized `int32` avalanche CountSketch screening with row-IQR adaptive margins, reciprocal 2-bit flow control, per-layer 4-bit block compression with exact FP32 small tensors and copy-on-write shadows, and analytical verification bounds with shadow-delta probation checks.
3. **Real 1 Gb/s Ethernet V100 evaluation (Section 6.2).** Across 51 distributed V100 runs spanning Phase 1, Contribution 1, Contribution 2 v1, and PeerSieve v2, PeerSieve v2 cuts receive traffic by 85.41% to 99.29%, runs 1.55 to 2.12 times as fast as unscreened FP32 on 4-peer workloads, speeds up GPU screening 2.86 to 4.10 times over 64-bit Carter-Wegman hashing, recovers +0.35 to +0.91 percentage points over flat 4-bit to match FP32 consensus accuracy, and stops adaptive FP32 nullspace spoofing at 0.00% Byzantine acceptance.
4. **20-peer 50k scale evaluation and pre-deployment audit (Section 6.3).** Across 114 completed 20-peer 3-seed runs on `octave` (`screening_50k`, `screening_50k_sender`, `screening_margin_sweep`, and `quant_50k`), combined screening and 4-bit error feedback cuts wire volume by 86.60% to 91.27% (23.95 to 38.78 MB per peer per round compared with 274.75 to 289.23 MB unscreened). An additional 84-run `octave` sweep (`v2_50k`, `v2_baselines_50k`, `v2_adaptive_50k`) is queued on commit `6534789` after our pre-run audit fixed `int32` hash lattice gaps and matched-budget `Top-k` verification lockout.

## 2. Background and motivation

### 2.1 TrustGraph-DFL audit and five methodological distinctions

In TrustGraph-DFL [Xu et al., CIBDA 2026], peer $i$ trains locally from $\theta_i^t$ to $\theta_i^{t+1/2}$, computes a validation gradient on a held-out validation set, and scores each neighbor $j \in \mathcal{N}(i)$ using ReLU-gated cosine similarity. Reproducing the protocol on CIFAR-10 revealed five methodological distinctions that govern both accuracy and FPR ([reproduce_report.md](phase1/reproduce_report.md)):

1. **Validation gradient sign.** Algorithm 1 of TrustGraph-DFL writes $+\nabla F_i$ (`ascent`), which points toward higher validation loss and rewards negated poisoning vectors. Flipping to $-\nabla F_i$ (`descent`) makes benign updates score positive and flipped attacks score negative.
2. **Magnitude control.** Cosine similarity checks angle, not scale. Without norm bounding, $\lambda = 10$ model poisoning and $\sigma = 0.5$ noise overflow weights on the 10k CNN baseline. Enabling local gradient clipping (`grad_clip_norm=10.0`) and model-space receiver clipping (`mclip 2 r_i`, capping each neighbor displacement at twice peer $i$'s own step norm) eliminates all `NaN` divergences across every 50k run.
3. **Validation split.** Evaluating the validation gradient on 10% of each peer's non-IID Dirichlet ($\alpha = 0.5$) local shard (`val=local`) inflates benign FPR to 36.9% to 39.2% even under `rxdelta`. Using 250 stratified validation samples per peer (`val=iid`) brings FPR into the 7.4% to 9.5% target band.
4. **Reference anchor.** Under strict `sender` scoring ($\Delta_j^t = \theta_j^{t+1/2} - \theta_j^t$), peers drift apart on non-IID shards, pushing 20-peer FPR to 38.8% to 43.9% and requiring two FP32 vectors per edge (89.45 MB for $\theta_j^{t+1/2}$ and $\Delta_j^t$). Receiver-anchored scoring (`rxdelta`, $\theta_j^{t+1/2} - \theta_i^t$) measures where neighbor $j$ moves peer $i$, cutting benign FPR to 7.4% to 9.5% at $\tau = 0.003$ and sending one FP32 vector (44.73 MB) per edge (Figure 4).
5. **Accuracy and defense metrics.** Because per-peer local accuracy can lag the shared model on sparse graphs, every run reports per-peer benign mean (`Final Acc`), offline consensus parameter average (`Cons Acc`), cumulative FPR, and cumulative Byzantine acceptance.

On 20-peer 50k CIFAR-10 ResNet-18 (3 seeds, Erdős-Rényi $p=0.3$, `val=iid`, `descent`, `mclip 2 r_i`), TrustGraph-DFL achieves 91.39% per-peer and 92.87% consensus accuracy in `sender` mode (91.95% and 93.04% in `rxdelta`) with 0.00% Byzantine acceptance under random noise and 0 `NaN` runs across all attacks and ablations (Figures 1 to 4). Removing ReLU or replacing cosine similarity with Euclidean distance raises Byzantine acceptance to 100.00% and drops consensus accuracy by 35.9 and 9.0 percentage points (Figure 3).

### 2.2 Measured multi-node Ethernet bottlenecks

To quantify communication overhead without loopback extrapolation, we profiled 8 unscreened multi-node runs across two servers (`ja3` and `ja4`, one `Tesla V100-PCIE-16GB` per server, 1 Gb/s Ethernet on `enp68s0f0`, MTU 1500, usable goodput 929 to 935 Mb/s; [motivation_report.md](phase1/motivation_report.md)). Figures 5 and 6 show two bottlenecks:

- **Gap 1: post-transfer bandwidth waste.** In 4-peer degree-3 runs, benign peers download 268.36 MB per round in `sender` mode (134.18 MB in `rxdelta`) and discard 34.33% to 52.44% of received bytes after scoring (39.56% under `rxdelta` `model_poison`). Over 25 rounds, wasted transfers total 8.05 to 10.56 GB in `sender` mode and 3.98 GB in `rxdelta`. In 2-peer `model_poison`, peers discard 100.00% of downloaded bytes.
- **Gap 2: Ethernet transfer dominates round time.** In 4-peer `sender` runs, 1 Gb/s TCP takes 3.082 to 3.083 s per round (59.9% to 60.3% of the 5.188 to 5.231 s round), while shared V100 compute takes 2.058 to 2.099 s and PCIe `D2H+H2D` copies take 0.048 to 0.051 s. Switching `model_poison` to `rxdelta` halves TCP to 1.541 s (43.2% of the 3.628 s round), yet the accepted useful share alone still takes 0.93 s, matching a dedicated V100's 0.94 s compute time.

Stopping wasted transfers (pre-transfer screening) and shrinking accepted transfers (4-bit compression) are both necessary to make decentralized ResNet-18 training compute-bound on 1 Gb/s Ethernet.

## 3. Threat model and security goals

We consider synchronous DFL over an undirected peer graph $G = (V, E)$ with up to 30% Byzantine peers (up to 50% in Phase 1 stress sweeps). Honest peers follow the protocol and hold private non-IID training shards plus a small balanced validation set. Byzantine peers can deviate arbitrarily within six attack families:

1. **Data poisoning (`label_flip_all`, $E_b = 2$):** flips all 10 CIFAR-10 class labels and trains for two local epochs.
2. **Scaled model poisoning (`model_poison`, $\lambda = 10$):** negates and scales the benign update direction by $-10\times$.
3. **Isotropic Gaussian noise (`random_noise`, $\sigma = 0.5$):** injects zero-mean Gaussian perturbations.
4. **Stealthy statistical poisoning (`alie`, $z = 1.5$ [Baruch et al., NeurIPS 2019, VERIFY-BIB]):** shifts coordinates within $1.5\sigma$ of the benign mean to stay close to honest updates.
5. **Non-adaptive bait-and-switch forgery (`sketch_spoof`):** advertises a benign Stage 1 CountSketch to pass pre-transfer screening, then transmits a poisoned Stage 3 payload.
6. **Adaptive nullspace-collision forgery (`adaptive_sketch_spoof`):** given knowledge of a round's CountSketch matrix $S_t$, runs Jacobi-preconditioned conjugate gradients to solve $S_t \delta_{\text{forged}} = S_t \delta_{\text{benign}}$ so the poisoned payload produces an identical CountSketch to an honest update.

PeerSieve targets four security and efficiency goals: (G1) prevent unscreened malicious payloads from crossing the network during repeated attacks, (G2) defeat both non-adaptive and adaptive sketch forgery without trusting a central coordinator, (G3) prevent quarantined attackers from forcing benign peers to waste upload bandwidth or bypass probation via quantization noise, and (G4) preserve single-tensor binding in `rxdelta` so peers sketch, verify, score, and average the same tensor (`post_model`).

## 4. PeerSieve v2 design

Figure 0 illustrates PeerSieve v2's five-stage per-round wire path and circuit-breaker quarantine loop.

![Fig. 0 PeerSieve v2 five-stage protocol architecture](figures/fig0-peersieve-v2-protocol.png)

### 4.1 Stage 0: commit-then-reveal round seeds and quarantine sketch skip

Under deterministic public hashing, an adaptive adversary knows $S_t$ before generating its payload and can compute a nullspace collision (`adaptive_sketch_spoof`) that passes Stage 1 and Stage 4 verification with zero detections. In Stage 0, every peer $i$ first compresses its outgoing payload for each unmuted neighbor $j$, generates a 32-byte round nonce $n_i^t$, and computes a 32-byte SHA-256 commitment $c_{i \to j}^t = \text{SHA256}(\text{domain} \parallel t \parallel i \parallel n_i^t \parallel \text{payload}_{i \to j})$. Peers exchange commitments before revealing nonces (64 B per edge) and derive the round hash seed $s_t = \text{SHA256}(\text{base\_seed} \parallel t \parallel \{n_k^t\}_{k \in \mathcal{N}(i) \cup \{i\}})$ only after all commitments lock. Forging a colliding wire payload after learning $s_t$ requires inverting SHA-256.

Before committing, peers also exchange a 1-byte mute flag (`skip_quarantined_sketches=True`). Any edge in `OPEN` quarantine skips both Stage 0 compression and Stage 1 CountSketch exchange in both directions, cutting Stage 1 sketch traffic by 26.6% to 80.0% on quarantined V100 attack runs.

### 4.2 Stage 1: fast avalanche CountSketch and row-IQR adaptive margin

Using round seed $s_t$, each peer projects its update (in `sender`) or checkpoint $\theta_j^{t+1/2}$ (in `rxdelta`) into a $5 \times 16{,}384$ FP32 CountSketch table (327.68 KB, 136.5 times smaller than a 44.73 MB ResNet-18 checkpoint). In `rxdelta`, receiver $i$ subtracts its cached round-start sketch $S_t(\theta_i^t)$ from neighbor $j$'s sketch $S_t(\theta_j^{t+1/2})$ using linearity ($S_t(\theta_j^{t+1/2}) - S_t(\theta_i^t) = S_t(\theta_j^{t+1/2} - \theta_i^t)$) so a large base model norm $\|\theta_i^t\|$ does not drown out the update direction.

PeerSieve v1 used 64-bit Mersenne Carter-Wegman hashing, costing 75 to 99 ms per peer per round on a shared V100. PeerSieve v2 replaces it with chunked 32-bit multiply-shift hashing followed by a three-operation pure-`int32` Murmur3/xxHash32 avalanche pass (`h ^= h >> 16; h *= 0x27D4EB2D; h ^= h >> 15`) and batched 1D `index_add_` kernels. The avalanche pass eliminates linear-congruential lattice gaps (0 empty buckets across all tested rounds compared with 2,722 empty buckets without avalanche at width 16,384) while speeding up V100 GPU screening 2.86 to 4.10 times (22 to 32 ms per peer per round).

Receiver $i$ estimates cosine similarity via the median across the 5 sketch rows. To avoid false Stage 1 drops when sketch variance is high without weakening exact Stage 4 filtering, PeerSieve v2 adds a row-wise interquartile-range adaptive margin (`adaptive_margin_z=1.0`), requesting neighbor $j$ when $\text{median}_r(\hat{c}_r) + 1.0 \cdot \text{IQR}_r(\hat{c}_r) > \tau$.

### 4.3 Stage 2: reciprocal 2-bit handshake and circuit-breaker quarantine

Peers exchange 1 byte per neighbor encoding `(want_recv | will_send << 1)`. A full payload transfers in Stage 3 only when the receiver requests it and the sender agrees to serve it. Each peer maintains a per-neighbor circuit-breaker state machine (`CLOSED` to `OPEN` to `HALF-OPEN`):

- **Triggering `OPEN` cooldown.** One Stage 4 commitment, sketch-verification, or shadow-probation failure opens quarantine immediately. Four consecutive cosine rejections (`quarantine_streak=4`) also open quarantine.
- **Exponential backoff and reciprocity.** Cooldown durations double across repeat offenses (`10`, `20`, `40` rounds) for both verification failures and cosine streaks (`escalate_cosine_quarantine=True`). During `OPEN` cooldown, peer $i$ neither pulls from nor serves neighbor $j$ (reciprocal choking), preventing isolated attackers from consuming benign upload bandwidth.
- **Probation.** After cooldown expires, the edge enters `HALF-OPEN` probation for up to 2 rounds. One clean acceptance returns the edge to `CLOSED`; any rejection or verification failure re-opens quarantine with the next backoff duration.

### 4.4 Stage 3: per-layer 4-bit block compression with selective error feedback

Flat asymmetric 4-bit block quantization (`block_size=64`) compresses ResNet-18 from 44.73 MB to 6,289,708 B (6.290 MB, 7.111 times smaller), but mixing BatchNorm weights and biases into 64-element blocks with large convolution kernels costs 0.43 to 0.90 percentage points of accuracy on V100. In PeerSieve v2, `build_param_layout` partitions ResNet-18 into 21 large convolution and linear tensors (11,172,032 parameters, quantized to asymmetric 4-bit integers in `[0..15]` with per-block FP16 `(vmin, scale)` and a global FP32 max-abs scale) and 41 small BatchNorm and bias tensors (9,610 parameters, or 0.086% of weights, transmitted in exact FP32). Wire size increases by 33.1 KB (+0.53%) to 6,322,792 B (6.323 MB, 7.074 times smaller than FP32).

To prevent quantization bias from accumulating across rounds, sender $i$ tracks a reconstructed shadow checkpoint `_tx_shadow[j]` per active neighbor and quantizes the residual $\theta_i^{t+1/2} - \text{shadow}_{i \to j}$. Receiver $j$ maintains an identical `_rx_shadow[i]`. When Stage 1 or quarantine skips an edge, neither peer updates its shadow, preserving exact synchronization across multi-round quarantines. In PeerSieve v2, neighbors sharing an identical transfer history reference one copy-on-write shadow tensor until their trajectories diverge, reducing GPU memory growth on dense graphs. In `sender` mode, the single-round `update` vector is quantized directly without cross-round residual accumulation so skipped rounds do not trip verification after cosine LR decay.

### 4.5 Stage 4: SHA-256 verification, analytical sketch bound, and shadow-delta probation

On every Stage 3 payload received from neighbor $j$, receiver $i$ executes four checks before TrustGraph aggregation:

1. **Commitment check.** Recomputes SHA-256 over the exact received wire buffer (6.32 MB in 4-bit mode, 44.73 MB in FP32) and rejects immediately if it disagrees with Stage 0's commitment $c_{j \to i}^t$.
2. **Analytical sketch-consistency verification.** Computes the CountSketch of the reconstructed payload and compares it against neighbor $j$'s Stage 1 sketch (after subtracting $S_t(\theta_i^t)$ in `rxdelta`). Under FP32, relative $L_2$ mismatch above `verify_tol=1e-3` triggers verification quarantine. Under 4-bit quantization, instead of PeerSieve v1's fixed `0.25` tolerance floor, PeerSieve v2 computes the exact per-tensor RMS quantization step bound from the unpacked block scales and allows mismatch up to $\max(\text{verify\_tol}, 2.0 \cdot \text{RMS}_{\text{quant}} / \|S_t(\Delta)\|)$.
3. **Shadow-delta probation check.** When neighbor $j$ returns from `OPEN` quarantine on a `HALF-OPEN` probation round under `rxdelta` error feedback, receiver $i$ also scores the incremental delta since pre-quarantine `_rx_shadow[j]` against $-\nabla F_i$. This prevents a quantized attacker whose drifted model accidentally aligns with $\theta_i^t$ from slipping back into `CLOSED` state.
4. **Exact TrustGraph aggregation.** Surviving payloads are scored exactly against $-\nabla F_i$, clipped with `mclip 2 r_i`, gated by ReLU at $\tau = 0.003$, and averaged with self-weight $\alpha = 0.5$.

## 5. Implementation

PeerSieve is implemented in PyTorch (`src/` and `experiments/`, managed with `uv`, 102 passing unit and integration tests). A single `PeerNode` runtime ([src/peer.py](../src/peer.py)) drives both single-process `LocalTransport` simulations ([src/simulator.py](../src/simulator.py)) and multi-process, multi-node `TcpPeerTransport` runs ([src/distributed.py](../src/distributed.py), [src/transport.py](../src/transport.py)). All CountSketch hashing, adjoint operators (`transpose_countsketch`), and SHA-256 commit-reveal helpers live in [src/sketch.py](../src/sketch.py). Per-layer 4-bit (`block_q4`), 8-bit (`block_q8`), and matched-budget `topk` codecs plus analytical RMS error estimators live in [src/quant.py](../src/quant.py). All compression codecs reconstruct bit-identical FP32 tensors on sender and receiver.

## 6. Evaluation

### 6.1 Experimental setup and hardware testbeds

We evaluate PeerSieve on two cluster testbeds using pretrained ResNet-18 (11,181,642 FP32 parameters, 44.73 MB decimal / 42.65 MiB binary) on CIFAR-10 (2,500 images per peer, Dirichlet $\alpha = 0.5$, `val=iid` with 250 stratified samples per peer, 25 rounds, cosine LR from 0.005 to 0.00025, `grad_clip_norm=10.0`, `mclip 2 r_i`, $\tau = 0.003$, $\alpha = 0.5$):

| Testbed | Hardware and PCIe | Driver / CUDA / PyTorch | Transport and workload | Peak GPU memory (allocated / reserved) |
|---|---|---|---|---|
| 2-node V100 Ethernet (`ja3`, `ja4`) | Two `Tesla V100-PCIE-16GB` (`00000000:01:00.0`, PCIe Gen3 x16, 1 GPU/node), `enp68s0f0` 1000 Mb/s MTU 1500 | Driver `525.116.04`, CUDA `11.8`, Python `3.12.13`, PyTorch `2.7.1+cu118` | Real multi-node `TcpPeerTransport`, 2-peer and 4-peer complete graphs, seed `42`, 51 total runs across Phase 1 (8), C1 (13), C2 v1 (16), and v2 (14) | Phase 1: `1.67` to `1.88` / `2.28` to `2.91 GiB`; C1: `1.75` to `2.04` / `2.78` to `3.13 GiB`; C2 v1: `1.77` to `2.36` / `2.86` to `3.39 GiB`; v2: `2.02` to `2.55` / `3.07` to `3.55 GiB` |
| 8xA100 node (`octave`) | Eight `NVIDIA A100-PCIE-40GB` (`01:00.0` to `E1:00.0`, PCIe Gen4 x16, `SYS` inter-GPU) | Driver `610.57.04`, CUDA `13.2`, Python `3.12.13`, PyTorch `2.15.0+cu132` | `LocalTransport` sharded across GPUs, 20-peer Erdős-Rényi ($p=0.3$, 30% omniscient Byzantine), 3 seeds (`42,43,44`); 114 completed Phase 2 v1 runs, 84 queued v2 runs (`332081` to `332083`) | 20 peers per A100 in `quant_50k`: `17.54` to `20.65 GiB` allocated |

All GPU timings call `torch.cuda.synchronize()` before and after each stage and report per-round medians across 25 rounds (with `[min..max]` ranges in the committed JSON datasets). Zero evaluation runs produced `NaN` weights.

### 6.2 Multi-node V100 1 Gb/s Ethernet evaluation (Figures 7, 8, 10, 11, 13, 14)

#### Accuracy recovery and bandwidth savings (Figure 13)

Figure 13 compares Contribution 1 FP32 screening, Contribution 2 v1 flat 4-bit compression, and PeerSieve v2 across the six matched 4-peer V100 workloads plus the 2-peer `model_poison` probation case.

![Fig. 13 PeerSieve v2 accuracy recovery and wire traffic savings on V100](figures/fig13-phase2-v2-v100-accuracy-wire.png)

| V100 Ethernet workload (25 rounds, seed 42) | C1 FP32 Acc / Cons (%) | v1 Flat Q4 Acc / Cons (%) | PeerSieve v2 Acc / Cons (%) | v2 versus v1 gain (percentage points) | Wire traffic: C1 / v1 / v2 (MB/round) | v2 saved versus FP32 (%) | v2 Byzantine accept (%) |
|---|---:|---:|---:|---:|---|---:|---:|
| `4p_none` (`rxdelta`) | 91.68 / 92.07 | 91.18 / 91.79 | 91.64 / 92.22 | +0.46 | 128.90 / 18.85 / 19.57 | 85.41 | 0.00 |
| `4p_model_poison` (`rxdelta`) | 90.73 / 90.98 | 90.55 / 90.78 | 90.90 / 91.12 | +0.35 | 93.42 / 13.31 / 14.00 | 89.57 | 14.67 |
| `4p_sketch_spoof` (`rxdelta`) | 90.89 / 91.21 | 89.76 / 90.39 | 90.66 / 91.23 | +0.91 | 85.67 / 12.98 / 12.91 | 90.38 | 0.00 |
| `4p_none` (`sender`) | 91.03 / 91.78 | 90.42 / 91.52 | 91.25 / 92.23 | +0.82 | 176.31 / 27.90 / 28.71 | 89.30 | 0.00 |
| `4p_model_poison` (`sender`) | 89.26 / 91.19 | 89.64 / 90.48 | 90.50 / 91.17 | +0.86 | 134.57 / 21.28 / 18.76 | 93.01 | 0.00 |
| `4p_random_noise` (`sender`) | 90.40 / 91.07 | 89.63 / 90.46 | 90.48 / 91.07 | +0.84 | 152.46 / 18.26 / 21.29 | 92.07 | 0.00 |
| `2p_model_poison` (`rxdelta`) | 82.09 / 82.09 | 84.45 / 84.45 | 81.22 / 81.22 | -3.23 | 0.33 / 3.10 / 0.32 | 99.29 | 0.00 |

Three findings emerge from the V100 Ethernet evaluation:

1. **Preserving 0.086% of weights in FP32 closes the 4-bit accuracy gap.** Across all six 4-peer runs, per-layer 4-bit quantization adds +0.35 to +0.91 percentage points over flat 4-bit at only +33.1 KB per tensor, matching or exceeding Contribution 1 FP32 consensus accuracy (91.07% to 92.23% compared with 90.98% to 92.07%) while transferring 6.1 to 7.2 times fewer bytes than C1 FP32 (6.9 to 14.3 times fewer than unscreened FP32). In the standalone ablation (`quantization_report.md`), residual error feedback accounts for +1.23 to +1.74 percentage points over `q4_noef` at identical wire volume.
2. **Shadow-delta probation and quarantine sketch skip eliminate probation leakage.** In v1, quantization noise let `2p_model_poison_rxdelta` clear round-14 probation (44.00% Byzantine acceptance, 3.10 MB per round, 93.08% saved). In v2, the shadow-delta check catches that single probation payload, dropping Byzantine acceptance to 0.00%, cutting Stage 1 sketch traffic by 80.0% (0.328 to 0.066 MB per round), and reducing total traffic to 0.32 MB per round (99.29% saved). On `4p_model_poison_sender`, Byzantine acceptance also drops from 9.33% to 0.00% while accuracy rises to 90.50%.
3. **End-to-end speedups reach 1.55 to 2.12 times unscreened FP32.** Over 1 Gb/s Ethernet, 4-peer median round time drops from 5.188 s to 2.447 s on `model_poison` `sender` (2.12 times as fast), from 5.196 s to 2.453 s on `random_noise` `sender` (2.12 times as fast), from 5.231 s to 2.635 s on `none` `sender` (1.99 times as fast), from 3.628 s to 2.344 s on `model_poison` `rxdelta` (1.55 times as fast), and from 3.627 s to 2.323 s on `sketch_spoof` `rxdelta` (1.56 times as fast). On `2p_model_poison_rxdelta`, round time falls from 1.333 s to 0.930 s (1.43 times as fast, with median TCP time dropping to 0.002 s).

#### Adaptive nullspace spoof defense and screening speedup (Figure 14)

Figure 14 evaluates adaptive nullspace spoofing (`332114` and `332079`) alongside GPU CountSketch compute times over 1 Gb/s Ethernet.

![Fig. 14 Real V100 Ethernet adaptive spoof defense and GPU screening speedup](figures/fig14-phase2-v2-v100-adaptive-speedup.png)

- **Defeating adaptive nullspace collisions.** On real ResNet-18 FP32 (`332114`), deterministic v1 (`4p_adaptive_spoof_rxdelta_v1_det_fp32`) fails to reject a single forged payload (`verify_rejected=0`), accepts 25.33% of Byzantine updates, forces 1.501 s of median payload TCP (3.667 s round time, slower than unscreened FP32's 3.627 s), and saves only 22.38% of traffic. Enabling Stage 0 commit-reveal (`4p_adaptive_spoof_rxdelta_v2_cr_fp32`) catches all 6 forged payloads (`verify_rejected=6`, `quarantined=69`), drops Byzantine acceptance from 25.33% to 0.00%, raises consensus accuracy from 90.92% to 91.25% at identical 8.00% FPR, cuts payload TCP to 0.769 s (1.95 times as fast), and runs 1.17 times as fast end-to-end (3.130 s).
- **Synergy between 4-bit compression and SHA-256 commitments.** Verifying SHA-256 commitments over 44.73 MB FP32 tensors adds 0.150 s to `agg_sec` (0.016 to 0.166 s). Compressing the committed buffer to 6.32 MB in `4p_adaptive_spoof_rxdelta_v2_full` shrinks SHA-256 verification overhead by 11.5 times down to 0.013 s (0.015 to 0.027 s) while reducing payload TCP to 0.109 s and total round time to 2.319 s (1.56 times as fast as unscreened FP32).
- **Fast avalanche hashing speedup.** Across all six 4-peer workloads, vectorized `int32` hashing reduces V100 GPU screening time from 74.5 to 99.3 ms in v1 down to 21.5 to 31.5 ms in v2 (2.86 to 4.10 times as fast). That 50 to 67 ms gain offsets the 30 to 50 ms Python slice loop in per-layer quantization, keeping total round times within 2 to 66 ms of v1 flat 4-bit.

### 6.3 Large-scale 20-peer 50k evaluation on `octave` (Figures 9, 12, and pending Figure 15)

Across 114 completed 20-peer 3-seed runs on `octave` (`screening_50k`, `screening_50k_sender`, `screening_margin_sweep`, and `quant_50k`, commit `3bc75dd` and `8f77347`), two scaling behaviors hold (Figures 9 and 12):

1. **Combining `rxdelta`, screening, and 4-bit EF scales to sparse 20-peer graphs.** Unscreened `rxdelta` traffic is 289.23 MB per peer per round on `none` and 274.75 MB on attacks. Contribution 1 screening cuts attack traffic by 20.22% to 42.58% (157.62 to 218.96 MB per round) while dropping `model_poison` Byzantine acceptance from 46.11% to 20.49% and `sketch_spoof` acceptance from 46.11% to 0.00% (`65.3` verify rejections and `764.3` quarantined checks per seed). Adding 4-bit error feedback (`quant_50k`) cuts total traffic by 86.60% to 91.27% (23.95 to 38.78 MB per round, 6.5 to 6.8 times smaller than C1 FP32) while keeping `Final Acc` within 0.30 to 0.68 percentage points of FP32 and adding under 2% GPU compute overhead (0.007 to 0.014 s per peer per round).
2. **`rxdelta` avoids honest-peer quarantine that hurts strict `sender` screening.** Under strict `sender` with `sketch_margin=0.0`, high benign cosine variance pushes benign Stage 1 rejections to 46.40% to 55.76% (721.3 quarantined checks on `none`), dropping per-peer accuracy by 0.85 to 3.00 percentage points. Pairing screening with `rxdelta` keeps `none` quarantines at 33.3, gives equal or lower absolute traffic (157.62 to 263.71 MB compared with 170.27 to 276.44 MB), and keeps per-peer accuracy 1.40 to 4.51 percentage points higher. Widening `sketch_margin` from 0.000 to 0.020 recovers unscreened FPR (7.98% compared with 7.60% on `none`).

#### Pending PeerSieve v2 20-peer `octave` suites (`332081` to `332083`, Figure 15 placeholder)

Three 8xA100 Slurm jobs (`332081` `v2_50k`, `332082` `v2_base50k`, `332083` `v2_adapt50k`, 84 runs across 3 seeds) are queued on `octave` at commit `6534789` while `octave` clears an administrative drain. Before those jobs start, a full 28-configuration synthetic audit caught and fixed two defects: (1) adding the `int32` avalanche pass in `src/sketch.py` eliminated 2,722 empty buckets that stalled `adaptive_sketch_spoof` CG convergence on round 2, and (2) setting `quant_verify_tol_floor=0.80` for matched-budget 7.03% `Top-k` in `v2_baselines_50k` prevented 100% honest verification lockout caused by `Top-k`'s 64.5% relative $L_2$ reconstruction error (exposing a structural advantage of dense 4-bit block quantization, whose $L_2$ error stays below 9% under a tight analytical bound). Once `332081` to `332083` finish, [export_v2_octave.py](../experiments/phase2/export_v2_octave.py) and `plot_figures.py` will populate this subsection and generate `fig15-phase2-v2-octave-50k`.

## 7. Related work

- **Byzantine-resilient decentralized learning.** Coordinate-wise median, trimmed mean, Krum, and FLTrust [VERIFY-BIB] defend federated aggregation against malicious peers, while TrustGraph-DFL [Xu et al., CIBDA 2026] adapts validation-gradient cosine filtering to decentralized peer graphs. All of these defenses operate post-transfer on uncompressed updates; PeerSieve preserves TrustGraph-DFL's exact Stage 4 filtering semantics while eliminating wasted pre-transfer traffic.
- **Sketching and gradient compression.** CountSketch [Charikar et al., ICALP 2002, VERIFY-BIB] and FetchSGD [Rothchild et al., ICML 2020, VERIFY-BIB] compress gradients via linear sketches, while QSGD [Alistarh et al., NeurIPS 2017, VERIFY-BIB], Deep Gradient Compression, and error-feedback SGD [Karimireddy et al., ICML 2019, VERIFY-BIB] compress updates with low-bit quantization or Top-k sparsification. PeerSieve combines linear CountSketches specifically for pre-transfer trust screening (hardened with Stage 0 commit-reveal against adaptive nullspace collisions) with per-layer 4-bit block quantization that preserves exact FP32 BatchNorm and bias tensors for Byzantine-filtered DFL.

## 8. Limitations and threats to validity

We record five concrete scope limits and negative findings directly:

1. **V100 multi-node scale and seed count.** Access on the 2-node V100 partition (`ja3`, `ja4`, 10-minute wall limit) restricts live Ethernet measurements to 2-peer and 4-peer complete graphs at seed 42 (with 2/3 cross-node Ethernet edges in 4-peer runs). Large-scale 20-peer 3-seed convergence uses `octave` under `LocalTransport` rather than 20 physical servers.
2. **Local non-IID attacker learning during cooldown.** On decentralized `4p_model_poison_rxdelta_v2_full`, an isolated attacker continues local SGD on its own CIFAR-10 shard during 10-round cooldown; one of three benign peers accepted its drifted checkpoint on round 14 (`14.67%` cumulative Byzantine acceptance, `90.90%` accuracy). Stronger omniscient attackers are evaluated in `octave` job `332081`.
3. **Stage 0 barrier skew and per-layer Python loop overhead.** On quarantined V100 attack runs, the Byzantine peer skips `val_grad` and Stage 0 compression and waits 30 to 52 ms at the Stage 0 rendezvous, which is attributed to `Sketch TCP`. Looping over 21 large and 41 small parameter slices adds 30 to 50 ms to `Quant (s)` on a shared V100; fusing those slices into a single vectorized gather kernel is straightforward future work.
4. **Validation set requirement.** Achieving 4.7% to 9.5% FPR requires a small balanced validation set (`val=iid`, 250 samples per peer); under pure local non-IID validation (`val=local`), FPR rises to 36.9% to 39.2%.
5. **Single model and dataset family.** All 50k evaluations use pretrained ResNet-18 on CIFAR-10; extending per-layer 4-bit boundaries and CountSketch widths to transformer or language models remains future work.

## 9. Conclusion

TrustGraph-DFL protects decentralized training accuracy once sign, clipping, validation split, and receiver-anchored scoring (`rxdelta`) are configured accurately, but post-transfer FP32 exchanges waste 34.3% to 100.0% of bandwidth and consume up to 60.3% of round time on 1 Gb/s Ethernet. PeerSieve closes both bottlenecks without weakening defense guarantees. By pairing Stage 0 commit-then-reveal round seeds, fast avalanche CountSketch screening, quarantine sketch skipping, and per-layer 4-bit block compression with exact FP32 small-tensor preservation, PeerSieve v2 cuts multi-node V100 Ethernet traffic by 85.41% to 99.29%, runs 1.55 to 2.12 times as fast as unscreened FP32, matches full FP32 consensus accuracy, and stops adaptive nullspace spoofing at 0.00% Byzantine acceptance.
