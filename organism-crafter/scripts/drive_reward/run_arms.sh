#!/usr/bin/env bash
# Drive-reward experiment on one rented instance with 2 GPUs.
#
# STATUS: approved by Manas on 9 Dec 2026 UTC (3 arms x 10 seeds and one replay run; quote 14 hours and 5.46 USD;
#         hard stop 18 hours and 7.02 USD). COMPUTE_LOG.md holds the lease. A new run needs a new quote and a yes.
#         That approval covers PLAN=screen only. PLAN=life_ends (BUILD_v6.md section 13.9: plain and drive,
#         seeds 20 to 24, with the life log, 5 runs for each GPU) had no approval when this line was written.
#
# Question  Does a drive-reduction reward on food, drink and energy change the Crafter score of the reproduced
#           model-free baseline at 1M environment steps? Protocol: protocol.json and BUILD_v6.md section 13.8.
# Code      The pinned ITC commit, the configuration and the first patch of ../baseline_repro/ (see run_repro.sh for
#           the source, the known differences from the paper text, and the scorer). apply_drive_patch.py adds the
#           reward term and the body log. drive_reward.py defines both.
# Arms      plain  drive_mode plain, drive_weight 0.0   seeds 10 to 19   the game reward, with the body log
#           drive  drive_mode own,   drive_weight 1.0   seeds 10 to 19   the game reward plus the own term
#           yoked  drive_mode yoked, drive_weight 1.0   seeds 10 to 19   the game reward plus the neighbor's term
#           replay drive_mode plain, drive_weight 0.0   seed 0           a second run of baseline seed 0; descriptive
# Queues    One queue for each GPU, one run at a time on each GPU. Seed s of plain and seed s of drive run at the same
#           time on the two GPUs. Each of plain, drive and yoked has 5 seeds on each GPU. Order: plain and drive
#           first, then yoked, then replay. A hard stop therefore cuts the runs that matter least.
#             GPU 0: plain 10, drive 11, plain 12, drive 13, ..., drive 19; yoked 10, 12, 14, 16, 18          (15 runs)
#             GPU 1: drive 10, plain 11, drive 12, plain 13, ..., plain 19; yoked 11, 13, 15, 17, 19; replay 0 (16 runs)
#           Each queue has its own copy of the patched code folder, its own timing file and its own log files.
# One GPU   Each run sees one GPU (CUDA_VISIBLE_DEVICES). With two visible GPUs the ITC code takes its multi-GPU
#           path (train.py, self.multi_gpu), which the baseline runs did not use. The "finished" line of a run
#           records the number of devices, and score_arms.py rejects a run that saw more than one.
# Files     One writer for each output file. A run writes metrics/<arm>/seed<k>.jsonl (the baseline log format),
#           body/<arm>/seed<k>.jsonl (one line for each rollout) and logs/<arm>_seed<k>.log.
# Failures  A run that fails or reaches MAX_SEED_SECONDS is recorded in timing_gpu<g>.txt and failures_gpu<g>.txt.
#           Its two files are renamed to seed<k>.jsonl.failed_exit<status>, and the queue continues. The script then
#           exits with status 6. No seed is dropped or replaced: protocol.json gives INVALID until the seed is rerun.
# Repeats   The run does not set deterministic GPU operations, to match the baseline runs of 8 Dec 2026.
#
# Exact command for one run, from the queue's copy of crafter_and_craftax/:
#   CUDA_VISIBLE_DEVICES=g python train.py --config_path=$BASE/mfrl_dedieu.yaml --seed=k \
#     --metrics_jsonl=$OUT/metrics/<arm>/seedk.jsonl --body_jsonl=$OUT/body/<arm>/seedk.jsonl \
#     --drive_mode=<mode> --drive_weight=<weight>
#
# Peak memory, from the 10 baseline runs of 8 Dec 2026 (run_repro.sh):
#   GPU       16,744 to 16,753 MiB for one run on a 24,576 MiB card. One run for each GPU. The body log adds 10 arrays
#             of 48 x 96 float32 for each rollout: 184 kB.
#   Host RAM  4.07 to 5.34 GiB maximum resident set size for one run. Two runs: 10.7 GiB. Required: 32 GB or more.
#   Disk      Python environment about 10 GB (assumption); three copies of the code under 0.3 GB; 62 log files of
#             217 lines of at most 1 kB: under 14 MB; no checkpoints. Required offer: 60 GB.
#   If the data is 10x larger: not applicable. Every array size is fixed by the configuration.
# Time      Measured on 8 Dec 2026: 2,338 to 2,993 s for one run alone on one RTX 3090. The longer queue has 16
#           runs: 10.4 to 13.3 hours. Not measured: the speed of two runs at the same time on one host.
#           Each run has a hard limit of MAX_SEED_SECONDS (default 7,200 s, 2.4 times the slowest measured run).
#
# Usage on the rented instance (Ubuntu 22.04 image; never on the laptop):
#   CONFIRM_LAUNCH=yes bash run_arms.sh /workspace/drive_out
set -euo pipefail

if [[ "${CONFIRM_LAUNCH:-no}" != "yes" ]]; then
  echo "Refusing to run. Set CONFIRM_LAUNCH=yes after the quote is approved." >&2; exit 2
fi
if [[ "$(uname -s)" == "Darwin" ]]; then
  echo "Refusing to run on the laptop. Run on the approved Vast.ai instance." >&2; exit 2
fi

OUT="${1:?usage: run_arms.sh <output dir>}"
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$PKG/../baseline_repro" && pwd)"
REPO_URL="https://github.com/snu-mllab/Identifiable-Token-Correspondence.git"
COMMIT="4dfa22a770bfca8871ca77144c98adf8d372b79e"
MAX_SEED_SECONDS="${MAX_SEED_SECONDS:-7200}"
WORK="$OUT/work"
PLAN="${PLAN:-screen}"
case "$PLAN" in
  screen)
    QUEUE0=(plain:10 drive:11 plain:12 drive:13 plain:14 drive:15 plain:16 drive:17 plain:18 drive:19
            yoked:10 yoked:12 yoked:14 yoked:16 yoked:18)
    QUEUE1=(drive:10 plain:11 drive:12 plain:13 drive:14 plain:15 drive:16 plain:17 drive:18 plain:19
            yoked:11 yoked:13 yoked:15 yoked:17 yoked:19 replay:0)
    EXTRA=() ;;
  life_ends)
    QUEUE0=(plain:20 drive:21 plain:22 drive:23 plain:24)
    QUEUE1=(drive:20 plain:21 drive:22 plain:23 drive:24)
    EXTRA=(--life_log=True) ;;
  *) echo "unknown PLAN $PLAN" >&2; exit 2 ;;
esac
# GPU library and memory settings are the ones of ../baseline_repro/run_repro.sh.
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 WANDB_MODE=disabled

for arm in plain drive yoked replay; do mkdir -p "$OUT/metrics/$arm" "$OUT/body/$arm"; done
mkdir -p "$OUT/logs" "$WORK"
nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee "$OUT/gpu.txt"
N_GPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if [[ "$N_GPU" -lt 2 ]]; then echo "This script needs 2 GPUs; found $N_GPU." >&2; exit 3; fi
free -g | tee "$OUT/host_memory.txt"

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

# 2. Environment, as in run_repro.sh. The baseline runs used craftax 1.4.5; another version stops the script.
if [[ ! -d "$WORK/venv" ]]; then
  python3.10 -m venv "$WORK/venv"
  "$WORK/venv/bin/pip" install --upgrade pip
  "$WORK/venv/bin/pip" install --no-cache-dir -r "$WORK/itc/crafter_and_craftax/requirements.txt"
fi
"$WORK/venv/bin/pip" freeze > "$OUT/pip_freeze.txt"
grep -i "^craftax==" "$OUT/pip_freeze.txt" | tee "$OUT/craftax_version.txt"
grep -qx "craftax==1.4.5" "$OUT/craftax_version.txt" || { echo "craftax is not 1.4.5" >&2; exit 3; }
# JAX must use the GPU. A silent fall-back to the CPU would run for days.
"$WORK/venv/bin/python" -c "import jax; d = jax.devices(); print(d); assert sum(x.platform == 'gpu' for x in d) >= 2, d"

# 3. Patches (each fails on any mismatch with its source). Applied once, in this order.
if [[ ! -f "$WORK/itc/.drive_patched" ]]; then
  "$WORK/venv/bin/python" "$BASE/apply_mfrl_patch.py" "$WORK/itc/crafter_and_craftax"
  "$WORK/venv/bin/python" "$PKG/apply_drive_patch.py" "$WORK/itc/crafter_and_craftax"
  touch "$WORK/itc/.drive_patched"
fi
git -C "$WORK/itc" diff > "$OUT/applied_patch.diff"
cp "$BASE/mfrl_dedieu.yaml" "$PKG/protocol.json" "$PKG/protocol_life_ends.json" "$OUT/"
(cd "$PKG" && sha256sum apply_drive_patch.py drive_reward.py protocol.json score_arms.py run_arms.sh \
  protocol_life_ends.json score_life_ends.py \
  ../baseline_repro/apply_mfrl_patch.py ../baseline_repro/mfrl_dedieu.yaml ../baseline_repro/score.py) > "$OUT/package_sha256.txt"

# 4. Self-tests before any GPU time is spent. The tests use the CPU backend of JAX.
(cd "$BASE" && "$WORK/venv/bin/python" test_score.py)
(cd "$PKG" && "$WORK/venv/bin/python" test_drive_reward.py --itc "$WORK/itc/crafter_and_craftax")
(cd "$PKG" && "$WORK/venv/bin/python" test_score_arms.py)
(cd "$PKG" && "$WORK/venv/bin/python" test_life_log.py --itc "$WORK/itc/crafter_and_craftax")
(cd "$PKG" && "$WORK/venv/bin/python" test_score_life_ends.py)

# 5. One copy of the patched code folder for each queue.
for g in 0 1; do
  [[ -d "$WORK/code_gpu$g" ]] || cp -r "$WORK/itc/crafter_and_craftax" "$WORK/code_gpu$g"
done

# 6. Two queues. A background sampler records the memory and the load of both GPUs every 30 seconds.
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 30 >> "$OUT/gpu_memory_trace.csv" &
SAMPLER=$!
trap 'kill "$SAMPLER" 2>/dev/null || true' EXIT

run_queue() {
  local g=$1; shift
  local job arm k mode w f b t0 t1 rc p
  cd "$WORK/code_gpu$g"
  for job in "$@"; do
    arm=${job%%:*}; k=${job##*:}
    case "$arm" in
      plain|replay) mode=plain; w=0.0 ;;
      drive) mode=own; w=1.0 ;;
      yoked) mode=yoked; w=1.0 ;;
      *) echo "unknown arm $arm" >&2; return 9 ;;
    esac
    f="$OUT/metrics/$arm/seed${k}.jsonl"; b="$OUT/body/$arm/seed${k}.jsonl"
    if [[ -e "$f" || -e "$b" ]]; then
      echo "$arm seed $k gpu $g: an output file exists, not started again" >> "$OUT/timing_gpu$g.txt"; continue
    fi
    echo "$(date -u +%FT%TZ) start $arm seed $k on gpu $g"
    t0=$(date +%s); rc=0
    CUDA_VISIBLE_DEVICES=$g timeout -k 60 "$MAX_SEED_SECONDS" "$WORK/venv/bin/python" train.py \
      --config_path="$BASE/mfrl_dedieu.yaml" --seed="$k" --metrics_jsonl="$f" --body_jsonl="$b" \
      --drive_mode="$mode" --drive_weight="$w" "${EXTRA[@]}" > "$OUT/logs/${arm}_seed${k}.log" 2>&1 || rc=$?
    t1=$(date +%s)
    echo "$arm seed $k gpu $g seconds $((t1 - t0)) exit $rc" >> "$OUT/timing_gpu$g.txt"
    echo "$(date -u +%FT%TZ) end $arm seed $k on gpu $g: seconds $((t1 - t0)) exit $rc"
    if [[ $rc -ne 0 ]]; then
      for p in "$f" "$b"; do
        if [[ -e "$p" ]]; then mv "$p" "$p.failed_exit$rc"; fi
      done
      echo "$arm seed $k gpu $g exit $rc" >> "$OUT/failures_gpu$g.txt"
    fi
  done
}

run_queue 0 "${QUEUE0[@]}" &
P0=$!
run_queue 1 "${QUEUE1[@]}" &
P1=$!
wait "$P0" || true
wait "$P1" || true

# 7. Score and apply protocol.json. The final scoring on Contabo adds the stored baseline files.
if [[ "$PLAN" == life_ends ]]; then
  "$WORK/venv/bin/python" "$PKG/score_life_ends.py" --runs "$OUT" --protocol "$PKG/protocol_life_ends.json" \
    --out "$OUT/result.json" | tee "$OUT/result.txt"
else
  "$WORK/venv/bin/python" "$PKG/score_arms.py" --runs "$OUT" --protocol "$PKG/protocol.json" \
    --out "$OUT/result.json" | tee "$OUT/result.txt"
fi
if compgen -G "$OUT/failures_gpu*.txt" > /dev/null; then
  echo "At least one run failed. See failures_gpu*.txt and the logs." >&2; exit 6
fi
