# Matched component ablation run guide

The study is specified in [ablation_report.md](../../report/phase2/ablation_report.md). Run-of-record jobs require a clean checkout at one approved commit, the 50k CIFAR-10 data in approved cluster storage, and separate approval for each Slurm allocation. Do not submit from this guide until current partitions, account, device map, storage, and start window have been checked.

## Local preparation

Run `uv run pytest -v` and the short synthetic suite below before preparing the clean experiment checkout. The full matrix has 36 configurations per anchor per seed on `octave`. The same variant builder creates a 72-entry four-peer V100 manifest. Generate that manifest after the run-of-record commit exists:

```bash
uv run python -m experiments.phase2.run suite \
  --suite ablation_smoke --dataset synthetic --device cpu --seeds 42 \
  --output-root outputs/phase2_ablation_smoke
```

```bash
uv run python -m experiments.phase2.ablation make-v100-manifest \
  --commit "$(git rev-parse HEAD)" \
  --data-dir /approved/cifar10 \
  --output-root /approved/outputs/phase2_ablation_v100 \
  --out /approved/outputs/phase2_ablation_v100/manifest.json
```

For cluster submission, use [`ablation_submit.sh`](./ablation_submit.sh) from the clean run-of-record checkout. Set its required data, output, partition, account, and V100 interpreter environment variables to values verified on the cluster. Run the `manifest` mode once, then invoke one `a100` or `v100` allocation at a time during the approved windows. The helper refuses dirty checkouts and Slurm submissions unless `CLUSTER_CHECKED=1` is set after live access, limits, and storage have been verified.

```bash
# Replace these example paths and partition/account values with verified values.
export CIFAR10_DIR=/approved/cifar10
export A100_OUTPUT_ROOT=/approved/outputs/phase2_ablation_octave
export V100_OUTPUT_ROOT=/approved/outputs/phase2_ablation_v100
export V100_PYTHON_BIN=/approved/venvs/peersieve-v100/bin/python
export A100_PARTITION=a100
export A100_ACCOUNT=a100
export V100_PARTITION=open
export V100_ACCOUNT=a100

# Only after live access, limits, and storage checks succeed:
export CLUSTER_CHECKED=1

bash experiments/phase2/ablation_submit.sh manifest
bash experiments/phase2/ablation_submit.sh a100 rxdelta 42
bash experiments/phase2/ablation_submit.sh a100 sender 42
# Repeat A100 submissions for seeds 43 and 44, waiting for each allocation to finish.
bash experiments/phase2/ablation_submit.sh v100 0
# Continue batches 1 through 35 only after the previous allocation has finished.
```

## A100 accuracy and byte volume

Use six allocations: one for each `(seed, anchor)` pair, eight A100s on `octave`, 36 sharded configurations per allocation, and `--time=01:00:00`. Change `SUITE_NAME` between `ablation_50k_rxdelta` and `ablation_50k_sender`, and `RUN_SEED` among `42`, `43`, `44`. Current partition and account must be confirmed before submission. Each job has an eight GPU-hour maximum; the six-job ceiling is 48 A100 GPU-hours.

```bash
mkdir -p logs
RUN_MODULE=experiments.phase2.run sbatch -p a100 -A a100 \
  --nodes=1 --nodelist=octave --gres=gpu:a100:8 --cpus-per-task=16 \
  --mem=128G --time=01:00:00 --open-mode=append --output=logs/%x-%j.out \
  experiments/phase1/slurm_run.sh suite \
  --suite "$SUITE_NAME" --dataset cifar10 --data-dir /approved/cifar10 \
  --rounds 25 --eval-every 5 --seeds "$RUN_SEED" --skip-existing \
  --output-root /approved/outputs/phase2_ablation_octave
```

## Real Ethernet timing

Use 36 separate approved ten-minute allocations on `ja3` and `ja4`, one V100 per server, four peer processes (two per card), and two sequential configurations per allocation. The ceiling is 12 V100 GPU-hours. Keep our other jobs off these nodes while timing. For each `BATCH_INDEX` from 0 through 35, use the confirmed V100 partition and account and a fixed log destination:

```bash
mkdir -p logs
V100_PYTHON_BIN=/approved/venvs/peersieve-v100/bin/python sbatch -p open -A a100 \
  --nodes=2 --nodelist=ja3,ja4 --ntasks=4 --ntasks-per-node=2 --gres=gpu:v100:1 \
  --cpus-per-task=8 --mem=64G --time=00:10:00 \
  --open-mode=append --output=logs/%x-%j.out \
  --export=ALL,V100_PYTHON_BIN=/approved/venvs/peersieve-v100/bin/python \
  experiments/phase2/slurm_ablation_v100.sh \
  /approved/outputs/phase2_ablation_v100/manifest.json "$BATCH_INDEX"
```

Keep at most ten of our jobs pending or running. Record actual PCI buses, driver, CUDA runtime, peer placement, job IDs, and failures in the job logs. Re-run a failed configuration from the same pinned checkout; do not silently drop it.

## Export

Export only after the 216 A100 and 72 V100 summaries and their 25-round histories are present. The exporter rejects missing runs, wrong commits, wrong arm settings, and non-finite results. It writes the two datasets and replaces the summary scaffold with generated matched tables:

```bash
uv run python -m experiments.phase2.ablation export \
  --octave-root /approved/outputs/phase2_ablation_octave \
  --v100-manifest /approved/outputs/phase2_ablation_v100/manifest.json \
  --out-octave report/data/phase2_ablation_octave_50k_3seed.json \
  --out-v100 report/data/phase2_ablation_v100_2node.json \
  --out-report report/phase2/ablation_report.md
```

Review the generated numbers and prose against run logs. Keep raw `outputs/`, data, and logs outside Git. Committing or pushing datasets and reports requires the owner's explicit approval.
