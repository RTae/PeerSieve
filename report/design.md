# PeerSieve architecture and protocol design

This document specifies the system architecture of PeerSieve for decentralized federated learning (DFL) over bandwidth-limited networks. It separates the design into two levels: a **high-level architectural concept** showing how pre-transfer screening and 4-bit block quantization eliminate both bottlenecks of [TrustGraph-DFL](../TrustGraph-DFL.pdf), and a **low-level mechanism specification** detailing the exact data structures, packet formats, cryptographic commitments, and analytical bounds for Contribution 1 and Contribution 2. Experimental evaluations live in [reproduce_report.md](phase1/reproduce_report.md), [motivation_report.md](phase1/motivation_report.md), [screening_report.md](phase2/screening_report.md), and [quantization_report.md](phase2/quantization_report.md).

---

## 1. High-level concept

![PeerSieve high-level concept: baseline TrustGraph-DFL versus PeerSieve two-pillar architecture](figures/fig-design-high-level.png)

*(Tight frame crop for paper layout: [fig-design-high-level-frame.png](figures/fig-design-high-level-frame.png).)*

Decentralized TrustGraph-DFL suffers from two coupled network bottlenecks over `1 Gb/s` Ethernet (measured in [motivation_report.md](phase1/motivation_report.md)):

1. **Post-transfer waste.** Every peer downloads full uncompressed FP32 models (`44.73 MB` per neighbor in `rxdelta`, `89.45 MB` in `sender`) before computing cosine trust scores, discarding 34.3% to 52.4% of received bytes in 4-peer training and up to 100% under 2-peer poisoning.
2. **Uncompressed accepted transfers.** Even after removing every rejected transfer, moving accepted 32-bit ResNet-18 weights (`11,181,642` parameters) across shared Ethernet links saturates the NIC and dominates round time.

PeerSieve resolves both bottlenecks with two orthogonal mechanisms operating on every directed neighbor edge `(j -> i)` in each round:

- **Pillar 1: Pre-transfer screening and edge muting (Contribution 1).** Instead of pulling full tensors blindly, peers first commit to their outgoing payload, exchange compact `0.33 MB` CountSketch projections (`136x` smaller than a single FP32 model), and estimate cosine alignment against the receiver's local validation gradient before any payload is transmitted. Rejected neighbors send `0 B` of model weights; repeat offenders or sketch-forgery senders enter circuit-breaker quarantine, muting both sketches and payloads in both directions.
- **Pillar 2: Per-layer 4-bit block quantization with residual error feedback (Contribution 2).** Every accepted edge carries a `6.32 MB` per-layer 4-bit block-quantized parameter increment (`7.07x` smaller than FP32) instead of a `44.73 MB` FP32 tensor. High-sensitivity BatchNorm and bias tensors travel in exact FP32 (`+0.53%` payload size), while per-neighbor reconstructed reference states carry quantization residuals forward across rounds so quantization introduces no net accuracy loss.

### Receiver-anchored single-tensor displacement (`rxdelta`)

Under sender-anchored scoring (`sender`), the receiver does not know neighbor $j$'s round-start checkpoint $\theta_j^t$, so sender $j$ must transmit two tensors (post-training weights $\theta_j^{t+1/2}$ and local update $\Delta_j^t = \theta_j^{t+1/2} - \theta_j^t$, totaling `89.45 MB` in FP32), creating a two-vector split where cosine checks inspect $\Delta_j^t$ while aggregation averages $\theta_j^{t+1/2}$. PeerSieve operates primarily with receiver-anchored displacement (`rxdelta`), where each peer sends one tensor ($\theta_j^{t+1/2}$) and receiver $i$ scores $\delta_{j \to i}^t = \theta_j^{t+1/2} - \theta_i^t$ against its own checkpoint $\theta_i^t$. Single-tensor transfer halves network traffic, lowers benign FPR from ~40% to 7% to 10%, and binds sketches, commitments, cosine scoring, and aggregation to the same tensor.

---

## 2. Low-level design: Contribution 1 (pre-transfer CountSketch screening)

![Contribution 1 low-level mechanism: CountSketch projection, SHA-256 commit-reveal, and circuit-breaker quarantine](figures/fig-design-c1-low-level.png)

*(Tight frame crop for paper layout: [fig-design-c1-low-level-frame.png](figures/fig-design-c1-low-level-frame.png).)*

Contribution 1 is implemented across [src/sketch.py](../src/sketch.py), [src/peer.py](../src/peer.py), [src/transport.py](../src/transport.py), and [src/attacks.py](../src/attacks.py).

### 2.1 CountSketch projection and vectorized `int32` avalanche hashing

Each peer projects an `11,181,642`-parameter FP32 vector $v \in \mathbb{R}^d$ into a `5 x 16,384` FP32 CountSketch table $S_t(v) \in \mathbb{R}^{R \times W}$ (`81,920` floats, `327.68 KB`) in `compute_countsketch` / `compute_countsketch_batch`:

$$S_t(v)[r, h_r(k)] = \sum_{k : h_r(k) = b} \sigma_r(k) \cdot v_k, \qquad r \in \{0,\dots,R-1\},\; b \in \{0,\dots,W-1\}$$

where $h_r : [d] \to [W]$ is a bucket hash and $\sigma_r : [d] \to \{-1, +1\}$ is a Rademacher sign hash refreshed every round.

- **Base 64-bit Carter-Wegman hashing.** Evaluates $(a_r k + b_r) \bmod (2^{31}-1) \bmod W$ in 64-bit integer arithmetic (`74.5` to `99.3 ms` per round on a shared V100).
- **Vectorized `int32` avalanche hashing.** Replaces 64-bit Mersenne modulo with chunked 32-bit multiply-shift indexing followed by a three-operation pure-`int32` MurmurHash3/xxHash32 avalanche pass:
  ```text
  h = h ^ (h >> 16)
  h = h * 0x27D4EB2D
  h = h ^ (h >> 15)
  ```
  followed by batched 1D `index_add_`. Without the avalanche pass, linear-congruential lattice gaps leave `2,722` empty buckets out of `16,384` on round 2; adding the avalanche mixer eliminates all empty buckets (`0` empty, `84` to `187` coordinates per bucket) while speeding up V100 GPU screening `2.86x` to `4.10x` (`21.5` to `31.5 ms`).

### 2.2 Linearity, receiver round-start subtraction, and per-row IQR adaptive margin

Because CountSketch is a linear operator, $S_t(\theta_j^{t+1/2} - \theta_i^t) = S_t(\theta_j^{t+1/2}) - S_t(\theta_i^t)$. Under receiver-anchored scoring (`rxdelta`), receiver $i$ caches its round-start sketch $S_t(\theta_i^t)$ once per round and subtracts it from every incoming neighbor sketch $S_t(\theta_j^{t+1/2})$ before both cosine estimation and post-download verification. Subtracting $S_t(\theta_i^t)$ removes the large shared base model norm $\|\theta_i^t\|$, which would otherwise dominate the relative $L_2$ norm and mask small forged parameter updates.

In `estimate_cosine_and_spread`, receiver $i$ computes one cosine estimate $c_r$ per sketch row between the neighbor displacement sketch and the receiver's validation direction sketch $S_t(-\nabla F_i)$, sorts the $R=5$ row cosines $c_{(0)} \le c_{(1)} \le c_{(2)} \le c_{(3)} \le c_{(4)}$, and extracts the median and interquartile range:

$$\hat{c} = c_{(2)}, \qquad \mathrm{IQR} = c_{(3)} - c_{(1)}$$

Pre-transfer screening accepts neighbor $j$ for model payload transfer when:

$$\hat{c} > \tau - m - z \cdot \mathrm{IQR}$$

with $\tau = 0.003$, static margin $m \ge 0$, and adaptive spread multiplier $z = 1.0$ (`adaptive_margin_z=1.0`). When a benign sketch has higher variance across rows, $\mathrm{IQR}$ widens automatically so benign updates are not prematurely dropped, while post-transfer exact scoring still enforces the strict threshold $\tau = 0.003$ on every downloaded payload.

### 2.3 Cryptographic commit-reveal and quarantine sketch skip

Under deterministic round seeds derived from public `(seed, round_idx)`, an adaptive adversary (`adaptive_sketch_spoof`, solved via Jacobi-preconditioned conjugate gradient in `craft_nullspace_collision`) knows $S_t$ before transmitting and crafts a forged update $\delta_{\text{adv}}$ satisfying $S_t \delta_{\text{adv}} = S_t \delta_{\text{benign}}$, i.e., $\delta_{\text{adv}} - \delta_{\text{benign}} \in \ker(S_t)$. Such a nullspace collision passes both pre-transfer screening and post-download sketch verification with zero residual.

PeerSieve aims to prevent adaptive nullspace forgery with a lightweight pre-sketch commit-reveal handshake (`65 B` per active edge):

The current implementation draws each nonce from the operating system's cryptographic random source. Earlier Figure 14 and Figure 15c runs used deterministic nonces derived from a public seed, so their `0%` observed acceptance does not establish adaptive security. The corrected protocol needs a new adaptive evaluation; the matched component ablation excludes that attack.

1. **Commit (`32 B`).** Before learning $S_t$, each peer prepares its exact serialized outgoing payload buffer (FP32 or quantized bytes), generates a 32-byte random nonce $n_j^t$, and sends `SHA-256(payload_bytes || round_idx || sender_id || nonce)` (`compute_payload_commitment`).
2. **Reveal (`32 B`).** Only after receiving commitments from all unmuted neighbors do peers reveal their nonces $n_j^t$. Every peer deterministically derives the round CountSketch seed from all revealed nonces (`derive_revealed_round_seed`). Because the payload is cryptographically bound before $S_t$ exists, an adversary cannot solve for a nullspace collision against $S_t$.
3. **Quarantine sketch skip (`1 B`).** Along with the commit-reveal handshake, a 1-byte mute flag (`skip_quarantined_sketches=True`) suppresses CountSketch transfers in both directions while an edge is quarantined.

### 2.4 Mutual transfer gating and circuit-breaker quarantine state machine

After pre-transfer screening, peers exchange a 1-byte `(want_recv | will_send << 1)` gating flag and pull model payloads only along mutually enabled edges. Mutual transfer gating (reciprocal blocking) prevents a quarantined Byzantine peer from pulling benign models while sending malicious updates.

Each directed edge `(j -> i)` tracks a three-state circuit breaker:

- **`CLOSED` (normal operation).** Transitions to `OPEN` immediately upon 1 commitment/sketch verification failure or after `quarantine_streak=4` consecutive screening/scoring rejections.
- **`OPEN` (muted cooldown).** Skips CountSketches (when `skip_quarantined_sketches=True`) and model payloads in both directions for `10` rounds initially, doubling exponentially (`10`, `20`, `40` rounds) on repeat verification failures and optionally on repeat cosine-streak rejections (`escalate_cosine_quarantine=True`).
- **`HALF-OPEN` (2-round probation).** After cooldown expires, permits up to 2 probation rounds. A single verification failure or rejected probation update immediately re-opens quarantine at the escalated duration; passing probation returns the edge to `CLOSED`.

---

## 3. Low-level design: Contribution 2 (per-layer 4-bit block quantization and error feedback)

![Contribution 2 low-level mechanism: per-layer 4-bit block quantization, CoW error feedback, and analytical 2-sigma verification bound](figures/fig-design-c2-low-level.png)

*(Tight frame crop for paper layout: [fig-design-c2-low-level-frame.png](figures/fig-design-c2-low-level-frame.png).)*

Contribution 2 is implemented across [src/quant.py](../src/quant.py) and [src/peer.py](../src/peer.py).

### 3.1 Asymmetric 4-bit block format: flat versus per-layer

Given a flattened parameter increment vector $x \in \mathbb{R}^n$, `_quantize_pack_slice` applies three steps:

1. **Global FP32 normalization.** Computes $g = \max_k |x_k|$ (stored as 4-byte FP32) and normalizes $u = x / g \in [-1, 1]^n$ so late-round cosine-decayed updates preserve full FP16 exponent range.
2. **Per-block asymmetric quantization (`block_size=64`).** Partitions $u$ into $B = \lceil n / 64 \rceil$ blocks. Each block $b$ stores FP16 `(vmin_b, scale_b)` where $\text{scale}_b = (\max_b u - \min_b u) / 15$, and rounds each weight to $q \in \{0, \dots, 15\}$.
3. **Nibble packing.** Packs two 4-bit integers per `uint8` byte (`lo | (hi << 4)`). Both sender and receiver run identical `dequantize_unpack_4bit` so reconstructed tensors are bit-identical.

We contrast two parameter layouts for ResNet-18 (`11,181,642` FP32 parameters, `44,726,568 B` or `44.73 MB`):

- **Flat 4-bit layout.** Flattens all tensors into `174,714` contiguous 64-element blocks (`6,289,708 B`, `6.290 MB`, `7.111x` compression ratio). Because BatchNorm scales and biases sit adjacent to larger convolution weights inside shared 64-element blocks, small BatchNorm updates underflow toward zero and suffer high relative quantization error.
- **Per-layer 4-bit layout with exact FP32 small tensors (`preserve_small_tensors=True`).** `build_param_layout(model, preserve_max_numel=4096)` separates ResNet-18 into **41 small BatchNorm and bias tensors** (`9,610` parameters, `0.086%` of weights, transmitted verbatim in `38,440 B` of exact FP32) and **21 large convolution and linear weight tensors** (`11,172,032` parameters, quantized per-tensor in 4-bit blocks of 64). Total payload size rises by `33,084 B` (`+0.53%`) to `6,322,792 B` (`6.323 MB`, `7.074x` ratio) while recovering full FP32 accuracy.

### 3.2 Selective per-neighbor error feedback and copy-on-write reference memory

To eliminate quantization bias across rounds without breaking synchronization across skipped or quarantined edges, each sender maintains a per-neighbor reconstructed reference state $\hat{\theta}_{i \to j}^t$ paired with receiver $j$'s identical reference copy $\hat{\theta}_{j \to i}^t$:

1. Sender $i$ forms the error-compensated increment $\delta_{i \to j}^t = \theta_i^{t+1/2} - \hat{\theta}_{i \to j}^t$ and quantizes $\delta_{i \to j}^t$ into serialized payload bytes plus reconstructed increment $\hat{\delta}_{i \to j}^t$.
2. Only if mutual gating enables transfer along edge `(i -> j)` do both sides apply the identical reconstructed increment:
   $$\hat{\theta}_{i \to j}^{t+1} \leftarrow \hat{\theta}_{i \to j}^t + \hat{\delta}_{i \to j}^t, \qquad \hat{\theta}_{j \to i}^{t+1} \leftarrow \hat{\theta}_{j \to i}^t + \hat{\delta}_{i \to j}^t$$
   The quantization residual $e_{i \to j}^t = \delta_{i \to j}^t - \hat{\delta}_{i \to j}^t$ remains embedded inside $\theta_i^{t+1/2} - \hat{\theta}_{i \to j}^{t+1}$ and automatically carries into the next transferred round.
3. If screening or quarantine skips edge `(i -> j)`, neither reference state updates, keeping sender and receiver bit-synchronized across arbitrary multi-round cooldowns.
4. **Copy-on-write (CoW) shared reference memory.** Neighbors sharing an identical transfer history reference a single shared FP32 buffer in GPU VRAM and allocate a separate copy only when an edge skips or diverges, cutting peak VRAM by `1.29` to `1.30 GiB` on unscreened 20-peer attack runs.
5. **Direct single-round `sender` update quantization.** In sender-anchored mode (`sender`), the single-round update vector $\Delta_j^t$ is quantized directly without cross-round error feedback so stale residuals do not trip verification after cosine learning-rate decay.

### 3.3 Analytical $2\sigma$ RMS verification bound and reference-state probation

Because sender $j$ computes its pre-transfer CountSketch over exact $\theta_j^{t+1/2}$ while payload transfer delivers quantized $\hat{\theta}_j^{t+1/2} = \hat{\theta}_{j \to i}^t + \hat{\delta}$, post-transfer sketch-consistency verification must distinguish benign 4-bit rounding error from forged sketches:

- **Fixed heuristic floor (`0.25`).** Flat 4-bit uses `max(verify_tol, 0.25)`, which passes most benign updates but still triggers false rejections during late-round probation when cosine LR decay shrinks true parameter increments relative to block rounding noise.
- **Analytical per-tensor $2\sigma$ RMS bound (`analytical_verify_bound=True`).** During `decompress_vector`, the receiver computes the exact uniform-rounding $L_2$ RMS error from the unpacked block scales $s_k$ and global scale $g$ across all $B$ quantized blocks ($b=64$):
  $$\mathrm{RMS}_{\text{quant}} = \min\!\left(\sqrt{\sum_{k=1}^{B} \frac{b \cdot (s_k g)^2}{12}},\; 0.20 \|\hat{\delta}\|_2\right)$$
  and sets the verification tolerance to $\max\!\left(\text{verify\_tol},\; \sigma \cdot \mathrm{RMS}_{\text{quant}} / \|\hat{\delta}\|_2\right)$ with $\sigma = 2.0$. Capping $\mathrm{RMS}_{\text{quant}}$ at $0.20 \|\hat{\delta}\|_2$ prevents an adversary from forging inflated block scales to widen its own verification tolerance.
- **Reference-state probation check (`shadow_probation_check=True`).** During `HALF-OPEN` probation after quarantine, receiver $i$ also scores the sender's accumulated parameter change against its pre-quarantine reference state $\hat{\theta}_{j \to i}^t$ so a Byzantine peer cannot exploit 4-bit rounding variance to pass probation.
- **SHA-256 commit-reveal synergy.** Hashing the quantized `6.32 MB` payload buffer instead of a `44.73 MB` FP32 tensor reduces post-transfer CPU SHA-256 verification overhead by `11.8x` (`0.150 s` down to `0.013 s` per peer per round).

### 3.4 Compression baselines (`INT8` and matched-budget `Top-k`)

To isolate the benefit of per-layer 4-bit block quantization, [src/quant.py](../src/quant.py) implements two controlled baselines under the same error-feedback and screening harness:

- **Per-layer `INT8` (`block_q8`).** Uses 8-bit asymmetric blocks (`block_size=64`) plus exact FP32 small tensors (`11.88 MB` per tensor, `3.76x` compression, roughly `1.88x` larger than 4-bit).
- **Matched-budget `Top-k` (`7.03%`).** Retains the top `7.03%` coordinates by magnitude (`int32` index + `FP32` value = `8 B` per retained coordinate, matching flat 4-bit's `6.290 MB` payload budget). Because discarding `92.97%` of coordinates introduces `64.5%` single-step relative $L_2$ error (`cos=0.765`, BatchNorm error `1.000`), `Top-k` requires loosening `quant_verify_tol_floor` to `0.80` to avoid benign lockout while still losing `0.66` to `0.79` percentage points of accuracy relative to per-layer 4-bit.

---

## 4. Implementation and evaluation map

| Component | Source module | Experimental evaluation |
|---|---|---|
| TrustGraph-DFL baseline & receiver-anchored FPR | [src/aggregators.py](../src/aggregators.py), [src/models.py](../src/models.py) | [reproduce_report.md](phase1/reproduce_report.md), [motivation_report.md](phase1/motivation_report.md) |
| CountSketch projection, avalanche hashing, SHA-256 commit-reveal | [src/sketch.py](../src/sketch.py), [src/attacks.py](../src/attacks.py) | [screening_report.md](phase2/screening_report.md) |
| Mutual transfer gating, circuit-breaker quarantine, reference-state probation | [src/peer.py](../src/peer.py), [src/transport.py](../src/transport.py) | [screening_report.md](phase2/screening_report.md), [quantization_report.md](phase2/quantization_report.md) |
| Flat & per-layer 4-bit, `INT8`, `Top-k`, CoW reference memory, analytical $2\sigma$ RMS bound | [src/quant.py](../src/quant.py), [src/peer.py](../src/peer.py) | [quantization_report.md](phase2/quantization_report.md) |
