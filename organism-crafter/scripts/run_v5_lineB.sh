#!/bin/bash
# SPEC_v5 Line B: organism agent (size S), m_need 1, 5 seeds per arm, evaluated at (1, 1). Usage: run_v5_lineB.sh arm1 arm2 ...
# Waits for any Line A queue on this box to finish first. Uploads each finished arm to S3.
cd ~/organism/src
[ -z "$NOWAIT" ] && while tmux has-session -t =v5A 2>/dev/null; do sleep 60; done
. ../.venv/bin/activate
export XLA_FLAGS=--xla_gpu_deterministic_ops=true XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
R=../results/v5/lineB
S3=s3://pythia-fork-experiments-<aws-account-id>/organism-crafter/results/v5/lineB
for arm in "$@"; do
  case $arm in
    full) flags="";;
    no_memory) flags="--use_memory false";;
    no_pi) flags="--use_pi false";;
    no_priority) flags="--use_priority false";;
    no_emotion) flags="--use_emotion false";;
    no_wm) flags="--c_WM 0.0";;
    no_halting) flags="--use_halting false";;
    no_curiosity) flags="--use_curiosity false";;
    no_dmg_dc) flags="--use_dmg false --use_dc false";;
    plan_gated) flags="--use_planning true";;
    full_M) flags="--size M";;
    wm01) flags="--c_WM 0.1";;
    split) flags="--grad_split true";;
    nofreeze) flags="--t_freeze 1000000000";;
    bare) flags="--use_memory false --use_pi false --use_priority false --use_emotion false --use_halting false --use_curiosity false --c_WM 0.0 --c_a 0.0 --c_lc 0.0 --c_eta 0.0 --t_freeze 1000000000";;   # transformer backbone, plain PPO
    bare_wm) flags="--use_memory false --use_pi false --use_priority false --use_emotion false --use_halting false --use_curiosity false --c_a 0.0 --c_lc 0.0 --c_eta 0.0 --t_freeze 1000000000";;   # backbone + world-model loss
    nowm_nofreeze) flags="--c_WM 0.0 --t_freeze 1000000000";;   # all modules, no world-model loss
    wmsep_nofreeze) flags="--wm_sep true --grad_split true --t_freeze 1000000000";;   # world model in its own block, no gradient to the trunk
    bare_wmsep) flags="--use_memory false --use_pi false --use_priority false --use_emotion false --use_halting false --use_curiosity false --c_a 0.0 --c_lc 0.0 --c_eta 0.0 --t_freeze 1000000000 --wm_sep true --grad_split true";;   # bare + isolated world model (sanity check: should match bare)
    bare_pri) flags="--use_memory false --use_pi false --use_emotion false --use_halting false --use_curiosity false --c_WM 0.0 --c_lc 0.0 --c_eta 0.0 --t_freeze 1000000000";;   # bare + one module
    bare_halt) flags="--use_memory false --use_pi false --use_priority false --use_emotion false --use_curiosity false --c_WM 0.0 --c_a 0.0 --c_lc 0.0 --t_freeze 1000000000";;   # bare + one module
    bare_mem) flags="--use_pi false --use_priority false --use_emotion false --use_halting false --use_curiosity false --c_WM 0.0 --c_a 0.0 --c_lc 0.0 --c_eta 0.0 --t_freeze 1000000000";;   # bare + one module
    bare_emo) flags="--use_memory false --use_pi false --use_priority false --use_halting false --use_curiosity false --c_WM 0.0 --c_a 0.0 --c_lc 0.0 --c_eta 0.0 --t_freeze 1000000000";;   # bare + one module
    bare_pi) flags="--use_memory false --use_priority false --use_emotion false --use_halting false --use_curiosity false --c_WM 0.0 --c_a 0.0 --c_eta 0.0 --t_freeze 1000000000";;   # bare + one module
    nofreeze_M) flags="--size M --t_freeze 1000000000";;
    split_M) flags="--size M --grad_split true";;
    full_M_wm01) flags="--size M --c_WM 0.1";;
    plan_forced_M) flags="--size M --use_planning true --a_min 0.0";;
    plan_forced) flags="--use_planning true --a_min 0.0";;
  esac
  out=$R/$arm
  if [ ! -f $out/summary.json ]; then
    echo "START $arm $(date -u +%H:%M)"
    python -m organism.train.organism_agent --seeds 5 --size S --eval_conds "1,1" $flags --out $out 2>&1 | grep -v -i warn | cut -c1-400
    echo "END $arm $(date -u +%H:%M)"
  fi
  aws s3 cp --recursive $out $S3/$arm/ --quiet --exclude "*.npz" || true
done
echo V5_LINEB_DONE
