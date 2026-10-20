#!/usr/bin/env bash
#SBATCH --job-name=thesis-case
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err

set -euo pipefail
: "${THESIS_REPO_ROOT:?Set THESIS_REPO_ROOT to the repository root}"
: "${SLURM_ARRAY_TASK_ID:?This script requires an array task ID}"
experiment="${1:-${THESIS_EXPERIMENT_DIR:-}}"
if [[ -z "$experiment" || $# -gt 1 ]]; then
    echo "Usage: slurm_array.sh <prepared-experiment-directory>" >&2
    exit 2
fi
if [[ ! "$SLURM_ARRAY_TASK_ID" =~ ^[1-9][0-9]*$ ]]; then
    echo "Array task ID must be a positive integer run ID." >&2
    exit 2
fi
retry="${THESIS_RETRY_FAILED:-0}"
if [[ "$retry" != 0 && "$retry" != 1 ]]; then
    echo "THESIS_RETRY_FAILED must be 0 or 1." >&2
    exit 2
fi
cd -- "$THESIS_REPO_ROOT"
export MPLBACKEND=Agg
export PYVISTA_OFF_SCREEN=true
export QT_QPA_PLATFORM=offscreen
export PYTHONUNBUFFERED=1
command=("${THESIS_PYTHON:-python}" -m thesis_AHS.execution.run_single_case
    --experiment "$experiment" --run-id "$SLURM_ARRAY_TASK_ID" --resume)
if [[ "$retry" == 1 ]]; then
    command+=(--retry-failed)
fi
printf 'Executing:'
printf ' %q' "${command[@]}"
printf '\n'
exec "${command[@]}"
