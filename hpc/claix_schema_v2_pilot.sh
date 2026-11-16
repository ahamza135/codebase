#!/usr/bin/env bash
#SBATCH --job-name=thesis-v2-pilot
#SBATCH --partition=devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=900M
#SBATCH --time=00:10:00
#SBATCH --output=logs/claix-v2-pilot-%A_%a.out
#SBATCH --error=logs/claix-v2-pilot-%A_%a.err

set -euo pipefail
[[ $# == 2 ]] || { echo 'Usage: slurm-script prepare|run /absolute/new/pilot/directory' >&2; exit 2; }
action="$1"
experiment="$2"
[[ "$experiment" == /* ]] || { echo 'Experiment directory must be absolute' >&2; exit 2; }
[[ "$action" == prepare || "$action" == run ]] || { echo 'Unknown action' >&2; exit 2; }
module purge
module load GCCcore/13.3.0
module load Python/3.11.5
source "$HOME/thesis_hpc/.venv/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true QT_QPA_PLATFORM=offscreen
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$HOME/thesis_hpc/codebase"
expected=82af1b7f898b2409eb8ee53eebdaf80e8f404804
[[ "$(git rev-parse HEAD)" == "$expected" ]] || { echo 'Unexpected scientific revision' >&2; exit 1; }
[[ "${SLURM_CPUS_PER_TASK:-}" == 1 ]] || { echo 'Pilot requires exactly one CPU per task' >&2; exit 2; }
printf 'Action=%s JobID=%s ArrayJob=%s TaskID=%s CPUs=%s MemPerCPU=%s\n' \
  "$action" "${SLURM_JOB_ID:-}" "${SLURM_ARRAY_JOB_ID:-}" "${SLURM_ARRAY_TASK_ID:-}" \
  "${SLURM_CPUS_PER_TASK:-}" "${SLURM_MEM_PER_CPU:-}"
if [[ "$action" == prepare ]]; then
  # Native preparation records Linux source bytes and the compute-node environment.
  python -B -m validation.claix_schema_v2_pilot prepare --experiment "$experiment"
else
  task_id="${SLURM_ARRAY_TASK_ID:?Submit an array task for case execution}"
  [[ "$task_id" =~ ^([1-9]|1[0-5])$ ]] || { echo 'Pilot task ID must be 1..15' >&2; exit 2; }
  retry=()
  case "${THESIS_PILOT_RETRY_FAILED:-0}" in
    0) ;;
    1) retry=(--retry-failed) ;;
    *) echo 'THESIS_PILOT_RETRY_FAILED must be 0 or 1' >&2; exit 2 ;;
  esac
  python -B -m validation.claix_schema_v2_pilot run \
    --experiment "$experiment" --run-id "$task_id" --resume "${retry[@]}"
fi
