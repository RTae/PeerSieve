#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash experiments/phase2/ablation_submit.sh manifest
  bash experiments/phase2/ablation_submit.sh a100 <rxdelta|sender> <42|43|44>
  bash experiments/phase2/ablation_submit.sh v100 <batch-index-0-to-35>

Set CIFAR10_DIR, A100_OUTPUT_ROOT, V100_OUTPUT_ROOT, A100_PARTITION,
A100_ACCOUNT, V100_PARTITION, V100_ACCOUNT, and V100_PYTHON_BIN to verified
cluster paths and settings. Set CLUSTER_CHECKED=1 only after checking current
access, partitions, account, queue, storage, and GPU limits.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

mode="$1"
shift
repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: run this helper from a clean checkout pinned to the approved commit." >&2
  exit 1
fi

python_command() {
  export PATH="$HOME/.local/bin:$PATH"
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY_CMD=("$PYTHON_BIN")
  elif command -v uv >/dev/null 2>&1 && [[ -d .venv ]]; then
    PY_CMD=(uv run --no-sync python)
  elif [[ -x .venv/bin/python ]]; then
    PY_CMD=(.venv/bin/python)
  else
    echo "ERROR: set PYTHON_BIN or prepare uv/.venv before generating the manifest." >&2
    exit 1
  fi
}

require_cluster_check() {
  if [[ "${CLUSTER_CHECKED:-}" != "1" ]]; then
    echo "ERROR: verify live cluster access, limits, and storage, then set CLUSTER_CHECKED=1." >&2
    exit 1
  fi
  mkdir -p logs
}

case "$mode" in
  manifest)
    if [[ $# -ne 0 ]]; then
      usage >&2
      exit 2
    fi
    : "${CIFAR10_DIR:?Set CIFAR10_DIR to the approved shared CIFAR-10 directory.}"
    : "${V100_OUTPUT_ROOT:?Set V100_OUTPUT_ROOT to an approved shared output directory.}"
    python_command
    "${PY_CMD[@]}" -m experiments.phase2.ablation make-v100-manifest \
      --commit "$(git rev-parse HEAD)" \
      --data-dir "$CIFAR10_DIR" \
      --output-root "$V100_OUTPUT_ROOT" \
      --out "$V100_OUTPUT_ROOT/manifest.json"
    ;;
  a100)
    if [[ $# -ne 2 ]]; then
      usage >&2
      exit 2
    fi
    require_cluster_check
    anchor="$1"
    seed="$2"
    case "$anchor" in
      rxdelta) suite="ablation_50k_rxdelta" ;;
      sender) suite="ablation_50k_sender" ;;
      *)
        echo "ERROR: anchor must be rxdelta or sender." >&2
        exit 2
        ;;
    esac
    case "$seed" in
      42|43|44) ;;
      *)
        echo "ERROR: seed must be 42, 43, or 44." >&2
        exit 2
        ;;
    esac
    : "${CIFAR10_DIR:?Set CIFAR10_DIR to the approved shared CIFAR-10 directory.}"
    : "${A100_OUTPUT_ROOT:?Set A100_OUTPUT_ROOT to an approved shared output directory.}"
    : "${A100_PARTITION:?Set A100_PARTITION to the currently verified A100 partition.}"
    : "${A100_ACCOUNT:?Set A100_ACCOUNT to the currently verified Slurm account.}"
    sbatch --job-name="psabl-a100-${anchor}-${seed}" \
      -p "$A100_PARTITION" -A "$A100_ACCOUNT" \
      --nodes=1 --nodelist=octave --gres=gpu:a100:8 --cpus-per-task=16 \
      --mem=128G --time=01:00:00 --open-mode=append --output=logs/%x-%j.out \
      experiments/phase1/slurm_run.sh suite \
      --suite "$suite" --dataset cifar10 --data-dir "$CIFAR10_DIR" \
      --rounds 25 --eval-every 5 --seeds "$seed" --skip-existing \
      --output-root "$A100_OUTPUT_ROOT"
    ;;
  v100)
    if [[ $# -ne 1 ]]; then
      usage >&2
      exit 2
    fi
    require_cluster_check
    batch="$1"
    if [[ ! "$batch" =~ ^([0-9]|[12][0-9]|3[0-5])$ ]]; then
      echo "ERROR: batch index must be between 0 and 35." >&2
      exit 2
    fi
    : "${V100_OUTPUT_ROOT:?Set V100_OUTPUT_ROOT to an approved shared output directory.}"
    : "${V100_PARTITION:?Set V100_PARTITION to the currently verified V100 partition.}"
    : "${V100_ACCOUNT:?Set V100_ACCOUNT to the currently verified Slurm account.}"
    : "${V100_PYTHON_BIN:?Set V100_PYTHON_BIN to the approved V100 CUDA Python binary.}"
    manifest="$V100_OUTPUT_ROOT/manifest.json"
    if [[ ! -f "$manifest" ]]; then
      echo "ERROR: generate the V100 manifest first: $manifest" >&2
      exit 1
    fi
    sbatch --job-name="psabl-v100-${batch}" \
      -p "$V100_PARTITION" -A "$V100_ACCOUNT" \
      --nodes=2 --nodelist=ja3,ja4 --ntasks=4 --ntasks-per-node=2 \
      --gres=gpu:v100:1 --cpus-per-task=8 --mem=64G --time=00:10:00 \
      --open-mode=append --output=logs/%x-%j.out \
      --export="ALL,V100_PYTHON_BIN=$V100_PYTHON_BIN" \
      experiments/phase2/slurm_ablation_v100.sh "$manifest" "$batch"
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
