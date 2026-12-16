#!/usr/bin/env bash
# Run one approved two-configuration ablation batch on the ja3/ja4 V100 pair.
set -euo pipefail

MANIFEST_PATH="${1:?manifest JSON path required}"
BATCH_INDEX="${2:?batch index required}"
: "${V100_PYTHON_BIN:?Set V100_PYTHON_BIN to the approved CUDA Python binary}"

echo "=== PeerSieve V100 ablation batch ${BATCH_INDEX} ==="
date -Is
echo "Slurm job: ${SLURM_JOB_ID:-unset}"
echo "Git commit: $(git rev-parse HEAD)"
git status --short
scontrol show job -d "$SLURM_JOB_ID"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 bash -c '
  hostname
  nvidia-smi topo -m
  nvidia-smi --query-gpu=index,name,uuid,memory.total,pci.bus_id,pcie.link.gen.max,pcie.link.width.max,driver_version --format=csv
  "$V100_PYTHON_BIN" -c "import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda)"
'

"$V100_PYTHON_BIN" -m experiments.phase2.ablation run-v100-batch \
  --manifest "$MANIFEST_PATH" --batch "$BATCH_INDEX"
