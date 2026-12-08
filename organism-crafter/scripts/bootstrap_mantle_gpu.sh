#!/usr/bin/env bash
# Run only on the approved disposable Ubuntu 22.04 GPU lease, after its external
# destruction guard is armed. Inputs are source and synthetic environment data.
set -euo pipefail
source_dir=${1:?pass the staged organism-crafter source directory}
run_dir=${2:?pass a new run output directory}
profile=${3:-policy}
if (( $# >= 3 )); then shift 3; else shift "$#"; fi
case "$profile" in
  policy) requirements_name=requirements-mantle-gpu.txt; runner_args=() ;;
  full-cycle) requirements_name=requirements-mantle-full-gpu.txt; runner_args=(--full-cycle) ;;
  continuing-pilot) requirements_name=requirements-mantle-full-gpu.txt; runner_args=(--continuing-pilot) ;;
  training) requirements_name=requirements-mantle-full-gpu.txt; runner_args=(--training) ;;
  *) printf 'Unknown profile: %s. Use policy, full-cycle, continuing-pilot or training.\n' "$profile" >&2; exit 2 ;;
esac
test -f "$source_dir/$requirements_name"
test ! -e "$run_dir"
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
# Setup and execution have separate limits; the external creation deadline
# still covers readiness, source transfer, both phases, and output recovery.
timeout --signal=TERM --kill-after=30s 2700 bash -s -- "$source_dir" "$requirements_name" <<'SETUP'
set -euo pipefail
source_dir=${1:?}
requirements_name=${2:?}
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends python3.10-venv python3-pip git ca-certificates
python3.10 -m venv /workspace/mantle-venv
/workspace/mantle-venv/bin/python -m pip install --no-cache-dir -r "$source_dir/$requirements_name"
git clone --filter=blob:none https://github.com/snu-mllab/Identifiable-Token-Correspondence.git /workspace/itc
git -C /workspace/itc checkout --detach 4dfa22a770bfca8871ca77144c98adf8d372b79e
/workspace/mantle-venv/bin/python -m pip freeze > /workspace/mantle-environment.freeze.txt
/workspace/mantle-venv/bin/python - <<'PY'
import jax
import jax.numpy as jnp
devices = jax.devices()
assert any(d.platform == "gpu" for d in devices), devices
print("GPU known answer:", float(jax.block_until_ready(jnp.array(2.) + jnp.array(3.))))
assert float(jnp.array(2.) + jnp.array(3.)) == 5.
print("Devices:", devices)
PY
SETUP
cd "$source_dir"
/workspace/mantle-venv/bin/python scripts/run_mantle_smoke.py --source /workspace/itc --out "$run_dir" "${runner_args[@]}" "$@" --execute
