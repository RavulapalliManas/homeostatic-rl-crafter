#!/bin/bash
# BUILD_v6 Stage 1 (backbone parity): the bare organism network (plain PPO, no world model, no modules, no freeze) with
# backbone options. Usage: SEEDS=10 SEED0=100 run_build_s1.sh bare ln pool skip all
# One writer per output directory: results/v6/s1/<arm>_s<SEED0>. Uploads every file (logs, evals, params) to S3.
# Peak GPU memory: under 1 GB per seed (rollout 48 x 96 x ~1,600 floats + 17 x 63 int16 codes); XLA cap MEMF of the card.
cd ~/organism/src && . ../.venv/bin/activate
export XLA_FLAGS=--xla_gpu_deterministic_ops=true XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMF:-0.3}
R=../results/v6/s1; S3=s3://pythia-fork-experiments-<aws-account-id>/organism-crafter/results/v6/s1
mkdir -p $R
BARE="--use_memory false --use_pi false --use_priority false --use_emotion false --use_halting false --use_curiosity false --c_WM 0.0 --c_a 0.0 --c_lc 0.0 --c_eta 0.0 --t_freeze 1000000000"
for arm in "$@"; do
  case $arm in
    bare) f="";;
    ln) f="--final_ln true";;
    pool) f="--pool true";;
    skip) f="--flat_skip true";;
    all) f="--final_ln true --pool true --flat_skip true";;
    *) echo "unknown arm $arm"; continue;;
  esac
  out=$R/${arm}_s${SEED0:-100}
  if [ ! -f $out/summary.json ]; then
    echo "START $arm $(date -u +%H:%M)"
    python -m organism.train.organism_agent --seeds ${SEEDS:-10} --seed0 ${SEED0:-100} --size S --eval_conds "1,1" $BARE $f --out $out 2>&1 | grep -v -i warn | cut -c1-400
    echo "END $arm $(date -u +%H:%M)"
  fi
  aws s3 cp --recursive $out $S3/$(basename $out)/ --quiet || true
done
echo S1_DONE
