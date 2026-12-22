#!/bin/bash
# Manual CLI wrapper. Preparation does not submit or authorize native fits.
# Use the existing certified interpreter; never inherit Python/module overrides.
set -euo pipefail
: "${MORRIS_PYTHON:?Exact certified Python path is required}"
: "${MORRIS_SOURCE:?Exact reviewed successor source root is required}"
[[ $MORRIS_PYTHON == /* && $MORRIS_SOURCE == /* ]]
export PATH=/usr/local_host/bin:/opt/slurm/current/bin:/usr/bin:/bin
cd -- "$MORRIS_SOURCE"
exec /usr/bin/env -i PATH="$PATH" LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ=UTC \
  PYTHONPATH="$MORRIS_SOURCE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
  MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen PYVISTA_OFF_SCREEN=true \
  "$MORRIS_PYTHON" -B -m hpc.native_morris_array "$@"
