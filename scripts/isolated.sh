#!/bin/sh
# Run modelverify with no network, no inherited secrets and no root, using Linux namespaces.
# Does NOT hide the filesystem: files readable by your user stay readable.
#   scripts/isolated.sh doctor --strict
set -eu
cd "$(dirname "$0")/.."
exec unshare --user --map-user=65534 --net env -i PATH="$PATH" LC_ALL=C.UTF-8 TZ=UTC \
  PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "${PYTHON:-.venv/bin/python}" -m modelverify.cli "$@"
