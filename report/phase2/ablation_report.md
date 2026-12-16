# PeerSieve matched component ablation

## Status

The experiment matrix, exporter, and local checks are implemented. **Results are pending approved cluster runs.** No accuracy, latency, or bandwidth result is inferred from earlier commits in this file. Once all runs complete, `python -m experiments.phase2.ablation export` will replace this scaffold with tables generated from the two new run datasets.

## Matched design

Each of `sender` and receiver-anchored `rxdelta` is evaluated against `none`, `label_flip_all`, `model_poison`, `random_noise`, `sketch_spoof`, and `alie`. Within each anchor and attack, the six arms are FP32 basic, FP32 sketch without quarantine, FP32 sketch with quarantine, per-layer 4-bit with error feedback alone, 4-bit plus sketch without quarantine, and the full 4-bit plus sketch plus quarantine protocol. Quarantine is disabled using `sketch_quarantine_rounds=0` and `sketch_quarantine_streak=0`; all other sketch settings match the corrected v2 protocol.

The 20-peer CIFAR-10 ResNet-18 study uses `LocalTransport`, three seeds (`42`, `43`, `44`), 25 rounds, ER graph `p=0.3`, 30% Byzantine peers in attack runs, balanced `val=iid`, validation descent, local gradient clipping at 10, receiver-model clipping at `2 r_i`, and exact TrustGraph threshold `0.003`. Its 216 runs measure test accuracy, FPR, Byzantine acceptance, and logical received bytes. The four-peer study uses two V100 nodes on real 1 Gb/s Ethernet, 25 rounds, seed `42`, a complete graph, and 25% Byzantine peers in attack runs. Its 72 runs add measured round latency, transport breakdown, and total wall time. Testbeds are reported separately.

## Planned report columns

- Final benign per-peer test accuracy (`Final Acc`) and consensus parameter-average accuracy (`Cons Acc`), with three-seed mean and standard deviation for the 20-peer study.
- Cumulative FPR, Byzantine acceptance, non-finite run count, and five-round evaluation progression.
- Actual receive MB per benign peer per round, sketch/control versus payload bytes, all-benign total GB, and savings against the same-anchor, same-attack FP32 basic arm.
- Screened, quarantined, verification-rejected, and peer-refused neighbor checks.
- Four-peer V100 median per-peer round latency, component times, range and 25-round repeat count, and total 25-round wall time.
- Paired per-seed differences for sketch, quarantine, and quantization, calculated only within the same anchor and attack.

Existing [screening](screening_report.md) and [quantization](quantization_report.md) results provide historical context. Their prior commits and protocol settings are not pooled into the matched effect estimates.
