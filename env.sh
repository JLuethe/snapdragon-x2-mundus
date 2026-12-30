#!/bin/bash
set -eu
base=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$base/iris:$base/upstream:$base/orb:$base/moge"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-10}
exec "$base/.venv/bin/python" -u "$@"
