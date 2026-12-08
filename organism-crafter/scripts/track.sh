#!/bin/bash
# Live tracker for the BUILD_v6 runs on box 1. Usage (Mac terminal): watch -n 60 bash scripts/track.sh
# Shows, per tmux queue: the arm running and its elapsed time, arms finished (with AUC), errors; GPU use; spend.
# Read-only: it only reads logs and summaries over SSH.
IP=${IP:-<instance-public-ip>}; START_UTC=${START_UTC:-2026-10-04T06:36:00Z}; RATE=1.861
ssh -i ~/.ssh/preblock_l40s_ed25519 -o ConnectTimeout=10 ubuntu@$IP 'bash -s' <<'REMOTE'
now=$(date -u +%s); echo "box time $(date -u +%H:%M) UTC"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader | awk -F, '{print "GPU" $1 " busy," $2 " of" $3}'
for l in ~/organism/logs/build_s2_*.log; do
  q=$(basename $l .log | sed 's/build_s2_//'); last=$(grep -E "^(START|END)" $l | tail -n1)
  err=$(grep -c -E "RESOURCE_EXHAUSTED|Traceback" $l)
  if ! tmux has-session -t "=$q" 2>/dev/null; then
    echo "[$q] queue closed; last line: $last$( [ $err -gt 0 ] && echo "  (errors: $err)")"
  elif [[ $last == START* ]]; then
    arm=$(echo $last | awk '{print $2}'); t=$(echo $last | awk '{print $3}')
    el=$(( (now - $(date -u -d "today $t" +%s)) / 60 )); echo "[$q] running $arm for ${el} min$( [ $err -gt 0 ] && echo "  (earlier errors: $err)")"
  else
    echo "[$q] between arms: $last"
  fi
done
echo "finished arms (AUC at 1x, mean over seeds):"
for d in ~/organism/results/v6/s2/*/; do
  [ -f $d/summary.json ] && python3 -c "import json,sys; s=json.load(open('$d/summary.json')); a=[x[0] for x in s['auc_per_seed_condition']]; print('  %-10s %.3f  (n %d, %.0f min)' % ('$(basename $d)', sum(a)/len(a), len(a), s['wall_s']/60))"
done
REMOTE
python3 -c "from datetime import datetime,timezone as z; h=(datetime.now(z.utc)-datetime.fromisoformat('$START_UTC'.replace('Z','+00:00'))).total_seconds()/3600; print('box up %.1f h, spend this lease about \$%.2f' % (h, h*$RATE))"
