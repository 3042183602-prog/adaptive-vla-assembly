"""Debug: why does the frozen part of the training state differ from the pi05_base checkpoint?"""
import sys
from pathlib import Path

import numpy as np

OUT = Path.home() / "experiments/pi05_belief_adapt"
sys.path.insert(0, str(OUT / "scripts"))
sys.path.insert(0, str(OUT / "configs"))

import etils.epath as epath
import jax
import openpi.models.model as _model
import openpi_train_util as U
import pi05_belief_zerith as CFG

mesh = U.make_mesh(1)
config = CFG.build_train_config(batch_size=32, num_workers=2, exp_name="debug")
state, _ = U.init_train_state(config, jax.random.key(0), mesh, resume=False)
jax.block_until_ready(state)
base = _model.restore_params(epath.Path(str(CFG.PI05_BASE / "params")), restore_type=np.ndarray)
bf = U.flat_pure(base)
tf = U.flat_pure(state.params)
print("n base keys", len(bf), "n state keys", len(tf))
print("base dtypes:", sorted({str(np.asarray(v).dtype) for v in bf.values()}))
print("state dtypes:", sorted({str(np.asarray(v).dtype) for v in tf.values()}))
rows = []
for k in bf:
    a = np.asarray(bf[k], dtype=np.float64).ravel()
    b = np.asarray(tf[k], dtype=np.float64).ravel()
    if a.shape != b.shape:
        rows.append((float("inf"), k, "shape %s vs %s" % (a.shape, b.shape)))
        continue
    d = float(np.abs(a - b).max())
    c = float(np.corrcoef(a, b)[0, 1]) if a.size > 2 else 1.0
    rows.append((d, k, "shape %s corr %.6f base[0:3]=%s state[0:3]=%s" %
                 (a.shape, c, np.round(a[:3], 5), np.round(b[:3], 5))))
rows.sort(key=lambda r: -r[0] if np.isfinite(r[0]) else -1e9)
for d, k, info in rows[:8]:
    print("%-70s maxdiff %11.5f  %s" % (k, d, info))
print("--- identical keys:", [k for d, k, _ in rows if d == 0.0])
