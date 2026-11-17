#!/usr/bin/env bash
# Resources and task mapping are supplied by the bounded submission controller.
set -euo pipefail
[[ $# == 4 ]] || { echo 'Expected campaign, state, chunk mapping, chunk SHA256' >&2; exit 2; }
module purge
module load GCCcore/13.3.0
module load Python/3.11.5
source "$HOME/thesis_hpc/.venv/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true QT_QPA_PLATFORM=offscreen
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$HOME/thesis_hpc/codebase"
[[ "${SLURM_CPUS_PER_TASK:-}" == 1 ]] || { echo 'Exactly one CPU per model case is required' >&2; exit 2; }
: "${SLURM_ARRAY_TASK_ID:?An array task ID is required}"
python -B -m hpc.claix_campaign task --campaign "$1" --state "$2" \
  --chunk "$3" --chunk-sha256 "$4" --task-id "$SLURM_ARRAY_TASK_ID"
