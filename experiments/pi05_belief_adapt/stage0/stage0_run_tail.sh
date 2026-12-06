#!/bin/bash
# Second acquisition stream: the TAIL environments, run in reverse order.
# The main driver walks the registry head to tail; this one walks the tail, so the two never
# contend for the same environment (each driver skips directories that are already complete, and
# by the time the main driver reaches the tail this stream has finished it).
set -u
cd "$(dirname "$0")"
PY=/home/student4/IsaacLab/env_isaaclab/bin/python
EPISODES=${1:-10}
ENVS=$($PY - <<'PYEOF'
import json
r = json.load(open('/home/student4/results/stage0/registry/environments.json'))
ids = [e['env_id'] for e in r['environments']]
print(' '.join(reversed(ids)))
PYEOF
)
for ENV in $ENVS; do
  IDX=/home/student4/results/stage0/probe/$ENV/index.json
  if [ -f "$IDX" ]; then
    N=$($PY -c "import json;print(len(json.load(open('$IDX'))['episodes']))" 2>/dev/null || echo 0)
    if [ "$N" -ge "$EPISODES" ]; then echo "SKIP $ENV ($N)"; continue; fi
  fi
  echo "=== RUN2 $ENV ==="
  printf 'Yes\n' | env ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 \
    $PY stage0_probe.py --env "$ENV" --episodes "$EPISODES" >> /home/student4/results/stage0/logs/probe_tail.log 2>&1
  echo "=== DONE2 $ENV ==="
done
echo "TAIL ALL DONE"
