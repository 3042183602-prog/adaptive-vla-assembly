#!/bin/bash
# Stage 0 probe sweep: one process per physical environment, resumable.
set -u
cd "$(dirname "$0")"
PY=/home/student4/IsaacLab/env_isaaclab/bin/python
REG=/home/student4/results/stage0/registry/environments.json
EPISODES=${1:-10}
ENVS=$($PY - <<'PYEOF'
import json
r = json.load(open('/home/student4/results/stage0/registry/environments.json'))
print(' '.join(e['env_id'] for e in r['environments']))
PYEOF
)
for ENV in $ENVS; do
  IDX=/home/student4/results/stage0/probe/$ENV/index.json
  if [ -f "$IDX" ]; then
    N=$($PY -c "import json;print(len(json.load(open('$IDX'))['episodes']))" 2>/dev/null || echo 0)
    if [ "$N" -ge "$EPISODES" ]; then echo "SKIP $ENV ($N episodes)"; continue; fi
  fi
  echo "=== RUN $ENV ==="
  printf 'Yes\n' | env ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 \
    $PY stage0_probe.py --env "$ENV" --episodes "$EPISODES" >> /home/student4/results/stage0/logs/probe_all.log 2>&1
  echo "=== DONE $ENV rc=$? ==="
done
echo "ALL DONE"
