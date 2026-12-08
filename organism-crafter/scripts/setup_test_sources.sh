#!/usr/bin/env bash
# Fetch the pinned public sources that the tests and the ITC entry points read. Run once on a new host.
# The earlier copies were on cpu-angad, which is gone. Download size: about 40 MB. No credentials are used.
#   ~/organism/upstream/itc      ITC at the audited pin: tests/test_itc_training.py and every --source argument
#   ~/organism/upstream/crafter  Crafter reference scoring code and published score files
#   ~/organism/ref               the three Crafter files that tests/test_stage0.py reads
set -euo pipefail
root=$HOME/organism
fetch() {  # url, directory, commit
  [[ -d "$2/.git" ]] || git clone --quiet "$1" "$2"
  git -C "$2" checkout --quiet --detach "$3"
  [[ "$(git -C "$2" rev-parse HEAD)" == "$3" ]] || { echo "wrong commit in $2" >&2; exit 3; }
}
mkdir -p "$root/upstream" "$root/ref"
fetch https://github.com/snu-mllab/Identifiable-Token-Correspondence.git "$root/upstream/itc" 4dfa22a770bfca8871ca77144c98adf8d372b79e
fetch https://github.com/danijar/crafter.git "$root/upstream/crafter" e04542a2159f1aad3d4c5ad52e8185717380ee3a
cp "$root/upstream/crafter/analysis/common.py" "$root/upstream/crafter/scores/crafter_reward-ppo.json" \
   "$root/upstream/crafter/scores/crafter_reward-human.json" "$root/ref/"
echo "sources ready under $root"
