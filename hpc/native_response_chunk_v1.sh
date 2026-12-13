#!/usr/bin/env bash
# INSPECTION TEMPLATE ONLY. Scheduler submission remains disabled.
set -euo pipefail
: "${NATIVE_RESPONSE_PYTHON:?Task10 must verify a separate Python >=3.12.4 environment}"
: "${NATIVE_RESPONSE_CATALOG:?Explicit development catalog required}"
: "${NATIVE_RESPONSE_MANIFEST:?Exact native environment manifest required}"
: "${NATIVE_RESPONSE_SPECIFICATION:?Explicit specification required}"
: "${NATIVE_RESPONSE_OUTPUT:?Isolated native output root required}"
: "${NATIVE_RESPONSE_CHUNK:?Explicit bounded chunk path required}"
: "${NATIVE_RESPONSE_CHUNK_SHA256:?Exact chunk file hash required}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true QT_QPA_PLATFORM=offscreen
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
"$NATIVE_RESPONSE_PYTHON" -B -c 'import sys; assert sys.version_info >= (3,12,4)'
echo 'Task9 template: production dispatch and submission are unauthorized.' >&2
exit 2
# Later reviewed dispatch would bind --catalog/--manifest/--specification,
# --output-root, --chunk/--chunk-sha256 and --task-id to the exact native worker.
# No historical worker, module version or resource estimate is inherited here.
