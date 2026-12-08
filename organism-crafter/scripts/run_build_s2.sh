#!/bin/bash
# BUILD_v6 Stage 2 (repaired organism): the Stage 1 backbone (final_ln, pool, flat_skip), world model in its own block,
# split clipping, no freeze; then the modules, then the four fixes, then planning. 20 seeds per arm, seed0 300, eval (1, 1).
# Usage: run_build_s2.sh ctrl B F0 F1 F2. Output results/v6/s2/<arm>. Needs Manas's approval and a stated cost before launch.
# Peak GPU memory: 20 seeds x (rollout 48 x 96 x (17 x 63 int16 + ~1,700 floats) + world-model negatives); cap MEMF.
cd ${ROOT:-$HOME/organism}/src && . $HOME/organism/.venv/bin/activate   # ROOT: code copy to run (results go to ROOT/results)
export XLA_FLAGS=--xla_gpu_deterministic_ops=true XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMF:-0.45}
R=../results/v6/s2; S3=s3://pythia-fork-experiments-<aws-account-id>/organism-crafter/results/v6/s2
mkdir -p $R
BACK="--final_ln true --pool true --flat_skip true --wm_sep true --grad_split true --t_freeze 1000000000 --temp_mode fixed"
NOMOD="--use_memory false --use_pi false --use_priority false --use_emotion false --use_halting false --use_curiosity false --c_a 0.0 --c_lc 0.0 --c_eta 0.0"
FIX="--curiosity disagree --n_wm_heads 3 --cur_share 0.3 --pri_value 1.0 --code_head true --wm_epochs 1 --n_vheads 3 --price_gate snr --price_bound true"
PLAN="--use_planning true --plan_decode true --plan_gate adv --a_floor 0.6"
WIRE="--curiosity ens --att_mode bias --flat_gain true --price_in actual --wm_to_policy true --snr_thr 2.5"   # wiring fixes (checks/wiring_audit_2026-10-04.md)
for arm in "$@"; do
  mod=organism.train.organism_agent; size="--size S"
  case $arm in
    ctrl) mod=organism.train.ppo_v5; size=""; f="--pricing off --lam_bar 27";;   # Line A, fixed temperature 0.407 (matched seeds)
    B) f="$BACK $NOMOD";;          # backbone + isolated world model, no modules
    F0) f="$BACK";;                # + all SPEC_v5 modules, unrepaired
    F1) f="$BACK $FIX";;           # + fixes 1, 2, 4 and the world-model passes (no planning)
    F2) f="$BACK $FIX $PLAN";;     # + planning with decoded imagination and the advantage gate
    W) f="$BACK $FIX $WIRE";;      # F1 + the wiring fixes (later flags override FIX's --curiosity disagree)
    *) echo "unknown arm $arm"; continue;;
  esac
  out=$R/${arm}${TAG}_s${SEED0:-300}   # TAG: suffix for re-runs, for example _lrfix
  if [ ! -f $out/summary.json ]; then
    echo "START $arm $(date -u +%H:%M)"
    python -m $mod --seeds ${SEEDS:-20} --seed0 ${SEED0:-300} $size --eval_conds "1,1" $f --out $out 2>&1 | grep -v -i warn | cut -c1-400
    echo "END $arm $(date -u +%H:%M)"
  fi
  aws s3 cp --recursive $out $S3/$(basename $out)/ --quiet || true
done
echo S2_DONE
