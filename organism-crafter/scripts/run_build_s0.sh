#!/bin/bash
# BUILD_v6 Stage 0 (Line A, model-free): step-size logging on the pressure arms, fixed-temperature controls, inventory
# input. 20 seeds per arm, seed0 200, evaluated at (1, 1). Usage: run_build_s0.sh arm1 arm2 ...
# Fixed temperature: --pricing off --lam_bar 27 gives tau = 1 / (1 + 27 / 18.5) = 0.407, the 1x median.
# Peak GPU memory: 20 seeds x (rollout 26 MB + params), under 2 GB; XLA cap 0.3 of the card so three arms can share it.
cd ~/organism/src && . ../.venv/bin/activate
export XLA_FLAGS=--xla_gpu_deterministic_ops=true XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
R=../results/v6/s0; S3=s3://pythia-fork-experiments-<aws-account-id>/organism-crafter/results/v6/s0
mkdir -p $R
run() { arm=$1; shift; out=$R/$arm
  [ -f $out/summary.json ] || { echo "START $arm $(date -u +%H:%M)"; python -m organism.train.ppo_v5 --seeds ${SEEDS:-20} --seed0 ${SEED0:-200} --eval_conds "1,1" "$@" --out $out 2>&1 | grep -v -i warn | cut -c1-300; echo "END $arm $(date -u +%H:%M)"; }
  aws s3 cp --recursive $out $S3/$arm/ --quiet || true; }
for arm in "$@"; do
  case $arm in
    a1_m1) run $arm --m_need 1;;
    a2_m6) run $arm --m_need 6;;
    a3_m24) run $arm --m_need 24;;
    a4_m1_fixtau) run $arm --m_need 1 --pricing off --lam_bar 27;;
    a5_m6_fixtau) run $arm --m_need 6 --pricing off --lam_bar 27;;
    a6_m24_fixtau) run $arm --m_need 24 --pricing off --lam_bar 27;;
    a7_m1_inv) run $arm --m_need 1 --use_inventory true;;
    *) echo "unknown arm $arm";;
  esac
done
echo S0_DONE
