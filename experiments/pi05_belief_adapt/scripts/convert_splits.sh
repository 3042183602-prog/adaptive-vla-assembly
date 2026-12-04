#!/bin/bash
# PI05-BELIEF-ADAPT-0 / T0 - materialise the frozen splits as three independent LeRobot datasets.
#
# Why three datasets and not one 79-episode dataset with a mask: the official OpenPI loader
# (create_torch_dataset) builds LeRobotDataset(repo_id) for the whole repo and has no episode-filter
# argument, so with a single dataset the validation and test frames would be reachable from the
# training loader.  Physically separating them makes "no test episode can enter training,
# normalisation or model selection" a property of the file system, not of our discipline.
#
# The episodes are converted by the UNCHANGED PI05-ZERITH-ADAPT-0 converter
# (experiments/pi05_zerith_adapter/scripts/convert_m3_11_to_lerobot.py), so the frames come from
# exactly the code path that passed the ADAPT-1 validation.
set -euo pipefail
W="$HOME/experiments/pi05_zerith_workspace"
AD="$HOME/experiments/pi05_zerith_adapter/scripts/convert_m3_11_to_lerobot.py"
PY=/dev/shm/pi05_venv/bin/python
SPLITS="$HOME/experiments/pi05_zerith_adapter/results/splits.json"

convert_one () {
  split="$1"; key="$2"; short="$3"
  eps=$($PY -c "import json;s=json.load(open('$SPLITS'))['$key'];print(' '.join(s))")
  n=$(echo "$eps" | wc -w)
  if [ -d "$W/datasets/zerith/$short" ]; then
    echo "=== $split already converted, skipping"
    return 0
  fi
  echo "=== converting $split ($n episodes) -> zerith/$short"
  $PY "$AD" --repo-id "zerith/$short" --root "$W/datasets/zerith" --episodes $eps --overwrite
  ln -sfn "$W/datasets/zerith/$short" "$HOME/.cache/huggingface/lerobot/zerith/$short"
}

convert_one train train         m3_11_0_train
convert_one val   val           m3_11_0_val
convert_one test  test_heldout  m3_11_0_test

echo "=== sizes"
du -sh "$W"/datasets/zerith/*
df -h / | tail -1
echo "=== SPLIT CONVERSION DONE"
