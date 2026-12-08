#!/bin/bash
# Line A extras after the Line B arms on this box: H4 development (weaning on the global clock, infancy on the life
# clock) and the predation axis of the pressure surface (m_pred 0.5, 2 at m_need 1). 10 seeds each.
cd ~/organism/src
while tmux has-session -t =v5B 2>/dev/null; do sleep 60; done
# planning arms: decided after the size and world-model-loss diagnostics
. ../.venv/bin/activate
export XLA_FLAGS=--xla_gpu_deterministic_ops=true XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
R=../results/v5/lineA
S3=s3://pythia-fork-experiments-<aws-account-id>/organism-crafter/results/v5/lineA
run() { out=$1; shift; [ -f $out/summary.json ] || { echo "START $out $(date -u +%H:%M)"; python -m organism.train.ppo_v5 --seeds 10 "$@" --out $out 2>&1 | grep -v -i warn | cut -c1-300; echo "END $out $(date -u +%H:%M)"; }; aws s3 cp --recursive $out $S3/$(basename $out)/ --quiet --exclude "*.npz" || true; }
run $R/h4_dev_tw50k --development true --t_wean 50000 --eval_conds "1,1"
run $R/h4_dev_tw200k --development true --t_wean 200000 --eval_conds "1,1"
run $R/pred_m0.5 --m_pred 0.5 --eval_conds "1,0.5;1,1;1,2"
run $R/pred_m2 --m_pred 2 --eval_conds "1,0.5;1,1;1,2"
echo V5_EXTRAS_DONE
