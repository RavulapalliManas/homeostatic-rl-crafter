#!/usr/bin/env bash
# Reproduction of one published 1M-step Craftax-Classic baseline.
#
# STATUS: PREPARED, NOT LAUNCHED. This script has never been executed. It needs an explicit yes to a Vast.ai quote.
#
# Target    Dedieu et al. 2025 (ICML 2025, arXiv 2502.01591), Table 1, row "Our best MFRL":
#           PPO, ImpalaCNN + GRU, Craftax-Classic pixels (63 x 63 x 3), 1M environment steps,
#           reward 55.49 +/- 1.33 %, score 16.77 +/- 1.11 %, mean and standard error over 10 seeds.
# Code      Dedieu et al. released no code. This script uses the official code of ITC (ICML 2026,
#           arXiv 2605.16457), which contains an implementation of the Dedieu agent:
#           https://github.com/snu-mllab/Identifiable-Token-Correspondence
#           commit 4dfa22a770bfca8871ca77144c98adf8d372b79e, folder crafter_and_craftax/.
#           The ITC authors report a 10-seed reproduction of the Dedieu MODEL-BASED agent with this code
#           (ITC Table 1). They report no model-free number. The model-free mode below is our configuration.
# Changes   apply_mfrl_patch.py adds a linear learning-rate schedule (Dedieu Table 3) and a JSONL metrics file.
#           mfrl_dedieu.yaml sets the Dedieu Table 3 values and turns the world model off.
# Seeds     10, numbers 0 to 9. The paper gives the count, not the seed values.
# Pass rule pass_rule.json, fixed on 2026-12-08. score.py applies it.
#
# Exact command for seed k (k = 0 ... 9), run from crafter_and_craftax/ in the patched clone:
#   XLA_FLAGS=--xla_gpu_deterministic_ops=true \
#   python train.py --config_path=$PKG/mfrl_dedieu.yaml --seed=k --metrics_jsonl=$OUT/seedk.jsonl
#
# Peak memory, estimated from the code and the configuration. None of these values is measured.
#   GPU, total estimate 10.3 GB. Required card: 24 GB.
#     replay buffer   48 envs x 2,666 steps x 11,907 floats x 2 B (float16)   = 3.05 GB
#                     (train.py build_buffer; the model-free mode still fills it and never samples it)
#     rollout         48 x 97 x 11,907 floats x 4 B, float32 plus a float16 copy = 0.33 GB
#     policy          55.6M parameters (Dedieu Table 1) x 4 B x 3 (weights, Adam m, Adam v) = 0.67 GB
#     world model     built but not trained: 3 layers, width 128; under 0.1 GB (assumption)
#     activations     minibatch of 6 envs x 96 steps = 576 images through the CNN:
#                     2 tensors of 63x63x64 (0.59 GB each) + about 7 of 32x32x64 (0.15 GB each)
#                     + deeper stacks 0.5 GB = 2.7 GB forward; x 2 for the backward pass = 5.5 GB;
#                     dense heads 576 x 2,048 floats, under 0.1 GB. Ceiling used: 6 GB.
#     Outside check: the ITC paper runs the full model-based job, a superset of this job, on one 24 GB RTX 3090.
#   Host RAM  bound 16 GB (JAX, CUDA libraries, Python). Required instance: 32 GB.
#   Disk      Python environment about 10 GB (assumption); repository under 0.1 GB; no checkpoints
#             (ckpt_path is unset); metrics 10 files x 217 lines x 0.6 kB = 1.3 MB. Required offer: 40 GB.
#   If the data is 10x larger: not applicable. Every array size is fixed by the configuration.
# One writer per output file: seeds run one after another, and each seed writes its own file.
# A seed file that already exists stops the script. It does not append to an old run.
#
# Time guard: the script measures seed 0. If seed 0 takes more than 90 minutes, it stops before seed 1.
# Re-quote the job in that case. The quote assumes 15 to 60 minutes for each seed.
#
# Usage on the rented instance (never on the laptop):
#   CONFIRM_LAUNCH=yes bash run_repro.sh /workspace/repro_out
set -euo pipefail

if [[ "${CONFIRM_LAUNCH:-no}" != "yes" ]]; then
  echo "Refusing to run. Set CONFIRM_LAUNCH=yes after the quote is approved." >&2; exit 2
fi
if [[ "$(uname -s)" == "Darwin" ]]; then
  echo "Refusing to run on the laptop. Run on the approved Vast.ai instance." >&2; exit 2
fi

OUT="${1:?usage: run_repro.sh <output dir>}"
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_URL="https://github.com/snu-mllab/Identifiable-Token-Correspondence.git"
COMMIT="4dfa22a770bfca8871ca77144c98adf8d372b79e"
SEEDS=(0 1 2 3 4 5 6 7 8 9)
MAX_SEED0_SECONDS=5400
WORK="$OUT/work"

mkdir -p "$OUT/metrics" "$WORK"
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$OUT/gpu.txt"

# 1. Code at the pinned commit.
if [[ ! -d "$WORK/itc/.git" ]]; then
  git clone "$REPO_URL" "$WORK/itc"
  git -C "$WORK/itc" checkout --detach "$COMMIT"
fi
[[ "$(git -C "$WORK/itc" rev-parse HEAD)" == "$COMMIT" ]] || { echo "wrong commit" >&2; exit 3; }

# 2. Environment. The repository README requires Python 3.10; the config dataclasses fail on 3.11 and later.
if [[ ! -d "$WORK/venv" ]]; then
  python3.10 -m venv "$WORK/venv"
  "$WORK/venv/bin/pip" install --upgrade pip
  "$WORK/venv/bin/pip" install -r "$WORK/itc/crafter_and_craftax/requirements.txt"
fi
"$WORK/venv/bin/pip" freeze > "$OUT/pip_freeze.txt"

# 3. Patch (fails on any mismatch with the pinned source). Applied once.
if [[ ! -f "$WORK/itc/.mfrl_patched" ]]; then
  "$WORK/venv/bin/python" "$PKG/apply_mfrl_patch.py" "$WORK/itc/crafter_and_craftax"
  touch "$WORK/itc/.mfrl_patched"
fi
git -C "$WORK/itc" diff > "$OUT/applied_patch.diff"

# 4. Scoring self-test before any GPU time is spent.
(cd "$PKG" && "$WORK/venv/bin/python" test_score.py)

# 5. Seeds, one after another.
cp "$PKG/mfrl_dedieu.yaml" "$PKG/pass_rule.json" "$OUT/"
cd "$WORK/itc/crafter_and_craftax"
for k in "${SEEDS[@]}"; do
  f="$OUT/metrics/seed${k}.jsonl"
  if [[ -e "$f" ]]; then echo "$f exists. Move it away before a rerun; record the reason." >&2; exit 4; fi
  t0=$(date +%s)
  XLA_FLAGS=--xla_gpu_deterministic_ops=true \
    "$WORK/venv/bin/python" train.py --config_path="$PKG/mfrl_dedieu.yaml" --seed="$k" --metrics_jsonl="$f" \
    2>&1 | tee "$OUT/seed${k}.log"
  t1=$(date +%s)
  echo "seed $k seconds $((t1 - t0))" | tee -a "$OUT/timing.txt"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee -a "$OUT/gpu_memory_after_seed.txt"
  if [[ "$k" == "0" && $((t1 - t0)) -gt $MAX_SEED0_SECONDS ]]; then
    echo "Seed 0 took $((t1 - t0)) s, above the $MAX_SEED0_SECONDS s guard. Stop and re-quote." >&2; exit 5
  fi
done

# 6. Score and apply the fixed pass rule.
"$WORK/venv/bin/python" "$PKG/score.py" --runs "$OUT/metrics" --pass-rule "$PKG/pass_rule.json" \
  --out "$OUT/result.json" | tee "$OUT/result.txt"
