#!/usr/bin/env bash
# Reproduction of one published 1M-step Craftax-Classic baseline.
#
# STATUS: EXECUTED for seeds 0 to 9 on 8 Dec 2026 UTC, on three rented instances with one RTX 3090 each, from
#         commit ba8b7f6. COMPUTE_LOG.md holds the leases, and STAGE_REPORT.md holds the values and the verdict.
#         A new run needs a new Vast.ai quote and an explicit yes.
#
# Target    Dedieu et al. 2025 (arXiv 2502.01591v3), Table 1, row "Our best MFRL":
#           PPO, ImpalaCNN + GRU, Craftax-Classic pixels (63 x 63 x 3), 1M environment steps,
#           reward 55.49 +/- 1.33 %, score 16.77 +/- 1.11 %, mean and standard error over 10 seeds.
# Code      We found no public code from Dedieu et al.; the Craftax scoreboard lists none (read 2026-12-08).
#           This script uses the official code of ITC (arXiv 2605.16457v3), which contains an
#           implementation of the Dedieu agent:
#           https://github.com/snu-mllab/Identifiable-Token-Correspondence
#           commit 4dfa22a770bfca8871ca77144c98adf8d372b79e, folder crafter_and_craftax/.
#           The ITC authors report a 10-seed reproduction of the Dedieu MODEL-BASED agent with this code
#           (ITC Table 1). They report no model-free number. The model-free mode below is our configuration.
# Differences between this code and the paper text (Dedieu Appendix A.1 and A.3.1), found on 2026-12-09.
#           The run keeps them.
#           1. CNN normalization. Code: nnx.GroupNorm with group_size=1, statistics for each sample and each
#              channel (nets/impala_cnn.py). Paper: batch normalization in each stack and each ResNet block.
#           2. Advantage. Code: the recursion is not cut at an episode end; only the terminal step is
#              corrected (utils/gae.py). Paper: A_t = delta_t + (1 - done_t) * gamma * lambda * A_{t+1}.
#           3. Hidden state at collection. Code: the state continues from the previous rollout (train.py).
#              Paper: Algorithm 4, which Appendix A.1.2 cites for collection, refreshes the state with a
#              burn-in over the last M observations. Table 5 gives M = 5 for the model-based agent.
#           4. Size. Code: 54,535,896 agent parameters, counted on 2026-12-09. Paper Table 1: 55.6 M.
#           A REPRODUCED verdict shows that this code reaches the published values. It does not show that
#           the two implementations are equal. A different verdict cannot name the difference that caused it.
# Changes   apply_mfrl_patch.py adds a linear learning-rate schedule (Dedieu Table 3) and a JSONL metrics file.
#           mfrl_dedieu.yaml sets the Dedieu Table 3 values and turns the world model off.
# Scorer    The verdict uses the counts of the upstream logger. The published ITC numbers use that logger.
#           The logger of Dedieu et al. is unknown, because we found no public code for it.
#           It drops an achievement that first occurs on the terminal transition (scripts/audit_itc_contract.py,
#           BUILD_v6.md section 12.5). The JSONL file also holds the native Craftax episode-end counts, and
#           score.py reports the score from both. The run therefore measures the size of that difference.
# Craftax   The ITC requirements pin craftax 1.4.5. That is the historical recipe and the default.
#           CRAFTAX_VERSION=1.7.0 runs the corrected-environment arm of BUILD_v6.md section 12.2. Give that arm
#           its own output directory. It is a comparison, not a reproduction of the published number.
# Seeds     10, numbers 0 to 9. The paper gives the count, not the seed values. SEEDS="0 1 2" runs a subset,
#           for a staged run or for several instances in parallel. The verdict is INVALID until all 10 seed
#           files are in one metrics directory.
# Pass rule pass_rule.json, fixed on 2026-12-08. score.py applies it.
# Repeats   The run does not set deterministic GPU operations, to match the upstream command. Two runs of one
#           seed can differ in the last digits.
#
# Exact command for seed k, run from crafter_and_craftax/ in the patched clone:
#   python train.py --config_path=$PKG/mfrl_dedieu.yaml --seed=k --metrics_jsonl=$OUT/metrics/seedk.jsonl
#
# Peak memory. Measured on 8 Dec 2026 UTC in the 10 seeds, on three machines:
#   GPU       The process held 16,744 to 16,753 MiB at most (nvidia-smi, one sample every 30 seconds).
#             That is 7.3 GB above the estimate below. The cause was not tested.
#   Host RAM  The maximum resident set size was 4.07 to 5.34 GiB. It did not rise after cycle 4.
#             The rise of the CPU smoke below did not occur. The cause was not tested.
# The estimate before the first run follows. It came from the code and the configuration.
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
#   Host RAM  Not measured on a GPU. CPU smoke of 8 Dec 2026 UTC (8 environments, 8 cycles): the maximum resident
#             set size rose from 7.46 GiB at cycle 2 to 8.89 GiB at cycle 8, a mean of 0.24 GiB for each
#             cycle. The live JAX arrays stayed at 0.97 GiB. The cause of the rise is not known. The real run
#             has 217 cycles, and the same rise gives 58.8 GiB (63 GB). Required instance: 60 GB of RAM or more;
#             90 GB or more is preferred. Read max_rss_kb after the first 10 cycles of the first seed, and stop
#             the seed if the trend passes the RAM of the instance.
#   Measured in the run: gpu_memory_trace.csv holds the GPU memory every 30 seconds. Each line of a metrics
#             file holds max_rss_kb, the maximum resident set size of the training process up to that line.
#             Each rollout line also holds live_array_bytes, the total size of the live JAX arrays.
#   Disk      Python environment about 10 GB (assumption); repository under 0.1 GB; no checkpoints
#             (ckpt_path is unset); metrics 10 files x 217 lines x 0.6 kB = 1.3 MB. Required offer: 40 GB.
#   If the data is 10x larger: not applicable. Every array size is fixed by the configuration.
# One writer per output file: seeds run one after another, and each seed writes its own file.
# A seed file that already exists stops the script. It does not append to an old run.
#
# Time      Measured on 8 Dec 2026 UTC: 2,338 to 2,993 s for each seed, on three machines with one
#           RTX 3090 each. The setup took 209, 361 and 1,144 s on the three machines.
#           Estimate before the first run, from published times: 0.4 to 1.6 hours for each seed on one RTX 3090.
#           Upper end, ITC Table 4 (arXiv 2605.16457v3): the model-based baseline with the ITC hyperparameters
#           takes 46.3 hours end to end on one RTX 3090. World-model training takes 8.08 minutes and imagination
#           takes 4.48 minutes. Two assumptions: each value is the time of one training cycle, and the row uses
#           config/baseline_our_hyperparams.yaml (warm-up 50k). There are 217 cycles, and 207 of them come after
#           the warm-up. 46.3 h - (217 x 8.08 + 207 x 4.48) min = 1.6 h remain for collection, real-data policy
#           updates, and overhead. The model-free mode runs only that remainder, with this same code.
#           With the 200k warm-up of configs.py (174 cycles), the same calculation gives 4.1 h.
#           Lower end, Dedieu Section 3.2: their own code trains this agent for 1M steps in 15 minutes on one
#           A100 GPU. The 0.4 hours assume that an RTX 3090 needs about 1.6 times as long; that factor is a guess.
# Time limit: each seed has a hard limit of MAX_SEED_SECONDS (default 5 hours). The timeout command stops the seed
#           at the limit, and the script exits with status 5. Re-quote the job in that case.
#           A seed that fails for another reason stops the script with status 6.
#
# Usage on the rented instance (Ubuntu 22.04 image; never on the laptop):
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
read -r -a SEEDS <<< "${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
MAX_SEED_SECONDS="${MAX_SEED_SECONDS:-18000}"
WORK="$OUT/work"
# GPU library and memory settings are the ones that scripts/bootstrap_mantle_gpu.sh used on the earlier leases.
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 WANDB_MODE=disabled

mkdir -p "$OUT/metrics" "$WORK"
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$OUT/gpu.txt"

# 0. System packages. The ITC README requires Python 3.10. An Ubuntu 22.04 image supplies it.
if ! command -v git >/dev/null || ! python3.10 -c "import ensurepip" 2>/dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get install -y --no-install-recommends python3.10-venv python3-pip git ca-certificates
fi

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
  "$WORK/venv/bin/pip" install --no-cache-dir -r "$WORK/itc/crafter_and_craftax/requirements.txt"
  if [[ -n "${CRAFTAX_VERSION:-}" ]]; then
    "$WORK/venv/bin/pip" install --no-cache-dir --no-deps "craftax==$CRAFTAX_VERSION"
  fi
fi
"$WORK/venv/bin/pip" freeze > "$OUT/pip_freeze.txt"
grep -i "^craftax==" "$OUT/pip_freeze.txt" | tee "$OUT/craftax_version.txt"
# JAX must use the GPU. A silent fall-back to the CPU would run for days.
"$WORK/venv/bin/python" -c "import jax; d = jax.devices(); print(d); assert any(x.platform == 'gpu' for x in d), d"

# 3. Patch (fails on any mismatch with the pinned source). Applied once.
if [[ ! -f "$WORK/itc/.mfrl_patched" ]]; then
  "$WORK/venv/bin/python" "$PKG/apply_mfrl_patch.py" "$WORK/itc/crafter_and_craftax"
  touch "$WORK/itc/.mfrl_patched"
fi
git -C "$WORK/itc" diff > "$OUT/applied_patch.diff"

# 4. Scoring self-test before any GPU time is spent.
(cd "$PKG" && "$WORK/venv/bin/python" test_score.py)

# 5. Seeds, one after another. A background sampler records the GPU memory every 30 seconds.
cp "$PKG/mfrl_dedieu.yaml" "$PKG/pass_rule.json" "$OUT/"
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 30 >> "$OUT/gpu_memory_trace.csv" &
SAMPLER=$!
trap 'kill "$SAMPLER" 2>/dev/null || true' EXIT
cd "$WORK/itc/crafter_and_craftax"
for k in "${SEEDS[@]}"; do
  f="$OUT/metrics/seed${k}.jsonl"
  if [[ -e "$f" ]]; then echo "$f exists. Move it away before a rerun; record the reason." >&2; exit 4; fi
  t0=$(date +%s); rc=0
  timeout -k 60 "$MAX_SEED_SECONDS" "$WORK/venv/bin/python" train.py --config_path="$PKG/mfrl_dedieu.yaml" \
    --seed="$k" --metrics_jsonl="$f" 2>&1 | tee "$OUT/seed${k}.log" || rc=$?
  t1=$(date +%s)
  echo "seed $k seconds $((t1 - t0)) exit $rc" | tee -a "$OUT/timing.txt"
  if [[ $rc -eq 124 || ( $rc -eq 137 && $((t1 - t0)) -ge $MAX_SEED_SECONDS ) ]]; then
    echo "Seed $k reached the $MAX_SEED_SECONDS s limit. Stop and re-quote." >&2; exit 5
  elif [[ $rc -ne 0 ]]; then
    echo "Seed $k failed with exit status $rc. See $OUT/seed${k}.log." >&2
    echo "Status 137 before the time limit can mean the OOM killer. Read max_rss_kb in $f." >&2; exit 6
  fi
done

# 6. Score and apply the fixed pass rule.
"$WORK/venv/bin/python" "$PKG/score.py" --runs "$OUT/metrics" --pass-rule "$PKG/pass_rule.json" \
  --out "$OUT/result.json" | tee "$OUT/result.txt"
