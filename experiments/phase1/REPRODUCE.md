# Experiment reproduction guide

This guide gives the commands to reproduce the Phase 1 TrustGraph-DFL CIFAR-10 experiments, the Phase 2 PeerSieve pre-transfer CountSketch screening and 4-bit block compression experiments, the multi-node `1 Gb/s` Ethernet measurements, the summary tables, and all twelve figures. It uses the Typer CLI and layered configuration documented in [README.md](../../README.md).

| Target report | Data source | Figures |
|---|---|---|
| [reproduce_report.md](../../report/phase1/reproduce_report.md) | [phase1_paper_match_50k_3seed.json](../../report/data/phase1_paper_match_50k_3seed.json), [phase1_fpr_rxdelta.json](../../report/data/phase1_fpr_rxdelta.json) | `fig1` to `fig4` |
| [motivation_report.md](../../report/phase1/motivation_report.md) | [phase1_v100_distributed_2node.json](../../report/data/phase1_v100_distributed_2node.json) | `fig5`, `fig6` |
| [screening_report.md](../../report/phase2/screening_report.md) | [phase2_v100_screening_2node.json](../../report/data/phase2_v100_screening_2node.json), [phase2_octave_50k_3seed.json](../../report/data/phase2_octave_50k_3seed.json) | `fig7` to `fig9` |
| [quantization_report.md](../../report/phase2/quantization_report.md) | [phase2_v100_quant_2node.json](../../report/data/phase2_v100_quant_2node.json), [phase2_octave_quant_50k_3seed.json](../../report/data/phase2_octave_quant_50k_3seed.json) | `fig10` to `fig12` |
| [ablation_report.md](../../report/phase2/ablation_report.md) | New matched datasets after approved runs | Tables; see [ABLATION.md](../phase2/ABLATION.md) |

## Step 1. Set up the environment and offline caches

Install dependencies with `uv` and run the test suite to verify the local installation:

```bash
uv sync
uv run --no-sync pytest -v
```

If you run on offline Slurm compute nodes with `--no-download`, fetch CIFAR-10 and the ImageNet-pretrained ResNet-18 checkpoint once on a node with internet access:

```bash
# Save CIFAR-10 into data/cifar-10-batches-py/
uv run python -c "from src.data import load_cifar10_tensors; load_cifar10_tensors('data', download=True)"

# Cache ImageNet-pretrained ResNet-18 weights in ~/.cache/torch/hub/checkpoints/
uv run python -c "from torchvision.models import ResNet18_Weights, resnet18; resnet18(weights=ResNet18_Weights.DEFAULT)"
```

*(Small CNN models `cnn2x2`, `cnn2x2_gn`, and `resnet18_scratch` do not need pretrained weights.)*

## Step 2. Run a quick local sanity check

Inspect the registered suites and run the 4-config CPU smoke suite before launching long GPU sweeps:

```bash
uv run python -m experiments.phase1.run list-suites

uv run python -m experiments.phase1.run suite \
  --suite smoke --dataset cifar10 --rounds 5 --eval-every 0 \
  --device cpu --seeds 42 --output-root outputs/phase1_smoke
```

Every completed run writes four files inside its seed folder (`config.json`, `history.jsonl`, `summary.json`, and `run.log`). You can pass any saved `config.json` back into `single --config` or `distributed --config` to replay or tweak that exact run.

## Step 3. Reproduce the TrustGraph-DFL accuracy and FPR results

[suites.py](suites.py) defines named benchmark grids covering every table and figure in [reproduce_report.md](../../report/phase1/reproduce_report.md):

| Suite | Runs / seed | Seeds | Target figure or table |
|---|---:|---:|---|
| `paper_resnet18_50k` | 14 | 3 (`42,43,44`) | Full 50k ResNet-18 reproduction (`fig1`, `fig2`, `fig3`) |
| `fig3a_attacks` | 4 | 3 (`42,43,44`) | Attack regime subset (`fig1`) |
| `table1_topologies` | 3 | 3 (`42,43,44`) | Topology comparison subset (`fig2a`) |
| `fig3b_byz_sweep` | 5 | 3 (`42,43,44`) | 10% to 50% Byzantine sweep subset (`fig2b`) |
| `sec5_5_ablations` | 5 | 3 (`42,43,44`) | Component ablations subset (`fig3a`) |
| `fig3b_fpr_rxdelta` | 8 | 1 (`42`) | Receiver-anchored scoring (`rxdelta`, $\tau=0.003$, `fig4`) |
| `fig3b_fpr_rxdelta_tau` | 8 | 1 (`42`) | Receiver-anchored threshold sweep ($\tau \in \{0.020, 0.035\}$, `fig4`) |
| `paper_cnn_10k` | 31 | 3 (`42,43,44`) | Literal 10k CIFAR-10 / 2-conv CNN reproduction (`ascent` vs. `descent`) |

### Local or single-GPU execution

```bash
# Full 50k ResNet-18 suite (14 configs x 3 seeds = 42 runs)
uv run python -m experiments.phase1.run suite \
  --suite paper_resnet18_50k --dataset cifar10 --eval-every 5 \
  --seeds 42,43,44 --skip-existing --output-root outputs/phase1_50k

# Receiver-anchored (rxdelta) FPR suites (8 runs each)
uv run python -m experiments.phase1.run suite \
  --suite fig3b_fpr_rxdelta --dataset cifar10 --eval-every 5 \
  --seeds 42 --skip-existing --output-root outputs/fig3b_fpr_rxdelta

uv run python -m experiments.phase1.run suite \
  --suite fig3b_fpr_rxdelta_tau --dataset cifar10 --eval-every 5 \
  --seeds 42 --skip-existing --output-root outputs/fig3b_fpr_rxdelta_tau

# Literal 10k / 2-conv CNN suite (31 configs x 3 seeds, 200 rounds)
uv run python -m experiments.phase1.run suite \
  --suite paper_cnn_10k --dataset cifar10 --rounds 200 --eval-every 10 \
  --seeds 42,43,44 --skip-existing --output-root outputs/phase1_10k
```

### Multi-GPU Slurm execution (sharded across 8x A100 on `octave`)

[slurm_run.sh](slurm_run.sh) records `scontrol show job -d`, `nvidia-smi topo -m`, and per-GPU CSV metadata in the Slurm log, then splits `suite` jobs across every allocated GPU with `--shard-index` and `--num-shards`:

```bash
mkdir -p logs
sbatch -p a100 -A a100 --nodes=1 --nodelist=octave --gres=gpu:a100:8 \
  --cpus-per-task=32 --mem=128G --time=00:45:00 \
  --open-mode=append --output=logs/%x-%j.out \
  experiments/phase1/slurm_run.sh suite \
  --suite paper_resnet18_50k --dataset cifar10 --eval-every 5 \
  --seeds 42,43,44 --skip-existing --output-root outputs/phase1_50k
```

## Step 4. Reproduce the multi-node Ethernet measurements

The runs in [motivation_report.md](../../report/phase1/motivation_report.md) launch one OS process per peer over TCP (`TcpPeerTransport`) with `experiments.phase1.run distributed`. They use the `resnet18_50k` preset (`2,500` images per peer, `25` rounds, `val=iid`, `descent`).

- **Single-node loopback check.** Omit `--dist-iface` to test multi-GPU distributed training over `127.0.0.1` with `torchrun` or `slurm_run.sh distributed`.
- **Inter-node `1 Gb/s` Ethernet.** Pass `--dist-iface enp68s0f0` so peers exchange FP32 payloads across separate V100 servers (`ja3` and `ja4`, partition `open`, driver `525.116.04`, CUDA `11.8` environment `~/venvs/peersieve-v100`).
- **Two measured setups.** We test `2` peers (`1` dedicated V100 and NIC per peer, degree `1`) and `4` peers (`2` peers per V100 across two nodes on a complete graph with `--set er_p=1.0`, degree `3`). Both setups compare `--delta-mode sender` (`89.45 MB` per neighbor, 2 vectors) against `--delta-mode receiver` (`44.73 MB` per neighbor, 1 vector).

### Single-node 8-GPU distributed check (`octave`)

```bash
mkdir -p logs
sbatch -p a100 -A a100 --nodes=1 --nodelist=octave --gres=gpu:a100:8 \
  --cpus-per-task=32 --mem=128G --time=00:15:00 \
  --open-mode=append --output=logs/%x-%j.out \
  experiments/phase1/slurm_run.sh distributed \
  --preset resnet18_50k --n-nodes 8 --topology random \
  --attack model_poison --byzantine-frac 0.25 --rounds 5 --seed 42 \
  --output-root outputs/phase1_dist_smoke
```

### Multi-node 2-V100 inter-node Ethernet runs (`ja3` + `ja4`)

```bash
# 2 peers (1 dedicated V100 + 1 Gb/s NIC per peer, degree 1, sender mode)
srun -p open --nodes=2 --ntasks=2 --ntasks-per-node=1 --gres=gpu:v100:1 --time=00:10:00 \
  ~/venvs/peersieve-v100/bin/python -m experiments.phase1.run distributed \
  --preset resnet18_50k --device cuda --no-download --n-nodes 2 \
  --topology random --set er_p=1.0 --attack model_poison --byzantine-frac 0.5 \
  --delta-mode sender --dist-iface enp68s0f0 --seed 42 \
  --output-root outputs/phase1_v100_2node/2p_mp_sender

# 4 peers (2 peers per V100 across 2 nodes, degree 3, sender vs. receiver mode)
srun -p open --nodes=2 --ntasks=4 --ntasks-per-node=2 --gres=gpu:v100:1 --time=00:10:00 \
  ~/venvs/peersieve-v100/bin/python -m experiments.phase1.run distributed \
  --preset resnet18_50k --device cuda --no-download --n-nodes 4 \
  --topology random --set er_p=1.0 --attack model_poison --byzantine-frac 0.25 \
  --delta-mode sender --dist-iface enp68s0f0 --seed 42 \
  --output-root outputs/phase1_v100_2node/4p_mp_sender
```

To reproduce all 8 runs in [phase1_v100_distributed_2node.json](../../report/data/phase1_v100_distributed_2node.json), change `--delta-mode sender` to `--delta-mode receiver` and vary `--attack` across `none`, `label_flip_all --set byz_local_epochs=2`, and `random_noise`. To measure raw inter-node TCP goodput without GPU training, run `experiments.phase1.run transfer-bench` across two nodes with `--role auto`.

## Step 5. Reproduce Phase 2 screening and 4-bit compression results

[experiments/phase2/suites.py](../phase2/suites.py) and [experiments/phase2/run.py](../phase2/run.py) define the Phase 2 suites evaluated in [screening_report.md](../../report/phase2/screening_report.md) and [quantization_report.md](../../report/phase2/quantization_report.md). Run `uv run python -m experiments.phase2.run list-suites` to inspect registered suites, or pass `RUN_MODULE=experiments.phase2.run` to [slurm_run.sh](slurm_run.sh) (after explicit Slurm approval) for sharded 50k sweeps on `octave`:

```bash
# Inspect Phase 2 suites and run a local CPU smoke check
uv run python -m experiments.phase2.run list-suites
uv run python -m experiments.phase2.run suite \
  --suite screening_smoke --dataset synthetic --rounds 3 --eval-every 0 \
  --device cpu --seeds 42 --output-root outputs/phase2_smoke

# Sharded 20-peer 50k CountSketch screening and margin sweeps on octave (scripts add --no-download)
mkdir -p logs
RUN_MODULE=experiments.phase2.run sbatch -p a100 -A a100 --nodes=1 --nodelist=octave --gres=gpu:a100:4 \
  --cpus-per-task=16 --mem=128G --time=00:45:00 \
  --open-mode=append --output=logs/%x-%j.out \
  experiments/phase1/slurm_run.sh suite \
  --suite screening_50k --dataset cifar10 --eval-every 5 \
  --seeds 42,43,44 --skip-existing --output-root outputs/phase2_octave_50k
```

Switch `--suite` to `screening_50k_sender`, `screening_margin_sweep`, or `quant_50k` for the remaining 20-peer 50k grids. For multi-node `ja3` + `ja4` Ethernet timing, run `experiments.phase2.run distributed` with `--sketch` (Contribution 1) or `--sketch --quant --quant-ef` (Contribution 2):

```bash
# Multi-node 4-peer V100 run with CountSketch screening + 4-bit residual error feedback
srun -p open --nodes=2 --ntasks=4 --ntasks-per-node=2 --gres=gpu:v100:1 --time=00:10:00 \
  ~/venvs/peersieve-v100/bin/python -m experiments.phase2.run distributed \
  --preset resnet18_50k --device cuda --no-download --n-nodes 4 \
  --topology random --set er_p=1.0 --attack model_poison --byzantine-frac 0.25 \
  --delta-mode receiver --sketch --quant --quant-ef \
  --dist-iface enp68s0f0 --seed 42 --output-root outputs/phase2_v100_quant/4p_mp_rxdelta_sketch_q4_ef
```

## Step 6. Summarize results, rebuild figures, and verify PDFs

Aggregate any completed run tree into Markdown tables (and optional JSON) with `summarize`:

```bash
uv run python -m experiments.phase1.summarize outputs/phase1_50k \
  --title "TrustGraph-DFL 50k Summary" \
  --out outputs/phase1_50k/summary_table.md
```

Regenerate all 300 dpi PNG and header-free PDF figures (`fig1` to `fig6` in Phase 1; `fig7` to `fig12` in Phase 2) from the committed JSON datasets in [report/data/](../../report/data/), then confirm no header or footnote text appears in the exported PDFs:

```bash
uv run python -m experiments.phase1.plot_figures
uv run python -m experiments.phase2.plot_figures

# Verify exported PDFs are header-free and footnote-free
for pdf in report/figures/*.pdf; do
  echo "=== $pdf ==="
  pdftotext "$pdf" - | head -n 5
done
```
