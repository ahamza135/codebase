#!/usr/bin/env bash
# This optional wrapper is the only code that invokes sbatch.
set -euo pipefail
: "${THESIS_REPO_ROOT:?Set THESIS_REPO_ROOT to the repository root}"
if [[ $# -ne 1 ]]; then
    echo "Usage: submit_slurm.sh <prepared-experiment-directory>" >&2
    exit 2
fi
cd -- "$THESIS_REPO_ROOT"
experiment="$1"
python="${THESIS_PYTHON:-python}"
retry="${THESIS_RETRY_FAILED:-0}"
if [[ "$retry" != 0 && "$retry" != 1 ]]; then
    echo "THESIS_RETRY_FAILED must be 0 or 1." >&2
    exit 2
fi
export THESIS_REPO_ROOT THESIS_RETRY_FAILED="$retry" THESIS_PYTHON="$python"
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true QT_QPA_PLATFORM=offscreen
"$python" -m thesis_AHS.execution.preflight --experiment "$experiment"
selection=missing
if [[ "$retry" == 1 ]]; then
    selection=pending
fi
ids="$("$python" -m thesis_AHS.execution.inspect_results --experiment "$experiment" --ids "$selection")"
if [[ -z "$ids" ]]; then
    echo "No unlocked $selection run IDs to submit."
    exit 0
fi
mkdir -p -- "$experiment/logs"
options=(--array="${ids}%${THESIS_MAX_CONCURRENT:-4}"
    --cpus-per-task="${THESIS_CPUS:-1}" --mem="${THESIS_MEMORY:-4G}"
    --time="${THESIS_WALLTIME:-00:20:00}"
    --output="$experiment/logs/%A_%a.out" --error="$experiment/logs/%A_%a.err"
    --export=ALL)
if [[ -n "${THESIS_PARTITION:-}" ]]; then options+=(--partition="$THESIS_PARTITION"); fi
if [[ -n "${THESIS_ACCOUNT:-}" ]]; then options+=(--account="$THESIS_ACCOUNT"); fi
sbatch "${options[@]}" "$THESIS_REPO_ROOT/hpc/slurm_array.sh" "$experiment"
