#!/bin/bash
# pi05 bootstrap - reproducible environment setup.
#
# The root filesystem has only ~20 GB free, so the uv cache, the uv-managed Python and the venv are
# placed on /dev/shm (RAM-backed tmpfs, 125 GB).  Nothing that already exists on this machine is
# modified.  Everything else (source, checkpoint on disk, logs, results) lives in the work dir.
# Re-run this script to rebuild the venv after a reboot (about 4 minutes, ~8 GB from the mirror).
set -euo pipefail
W="$HOME/experiments/pi05_bootstrap"
R="$W/repos/openpi"

export UV_CACHE_DIR=/dev/shm/pi05_uv_cache
export UV_PYTHON_INSTALL_DIR=/dev/shm/pi05_uv_python
export UV_PROJECT_ENVIRONMENT=/dev/shm/pi05_venv
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
export GIT_LFS_SKIP_SMUDGE=1
export HF_HOME=/dev/shm/pi05_hf
export OPENPI_DATA_HOME="$W/model_cache"

echo "=== uv $(uv --version)"
uv python install 3.11
cd "$R"
echo "=== uv sync   (official command from the openpi README)"
uv sync --python 3.11
echo "=== uv pip install -e .   (official command from the openpi README)"
uv pip install -e . --python /dev/shm/pi05_venv/bin/python
echo "=== versions"
/dev/shm/pi05_venv/bin/python - <<'PY'
import sys, jax, flax, numpy
print("python", sys.version.split()[0])
print("jax", jax.__version__, "backend", jax.default_backend(), "devices", jax.devices())
print("flax", flax.__version__, "numpy", numpy.__version__)
import openpi, openpi_client
print("openpi", openpi.__file__)
print("openpi_client", openpi_client.__file__)
import torch; print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
PY
echo "=== disk"
df -h / /dev/shm | tail -2
du -sh /dev/shm/pi05_venv /dev/shm/pi05_uv_cache
echo "=== SETUP DONE"
