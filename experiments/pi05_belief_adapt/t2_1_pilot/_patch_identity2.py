import os, sys, re
p = "experiments/pi05_belief_adapt/t2_1_pilot/identity2.py"
s = open(p).read()
add = '''
# ROOT CAUSE: the task cfg (PegInsert) instantiates Hole8mm() at MODULE IMPORT time, and
# parse_env_cfg deep-copies that instance. Patching Hole8mm.__init__ afterwards cannot help.
# So patch the module-level INSTANCE held by the task cfg class.
_patched = []
for _n in dir(FTC):
    _o = getattr(FTC, _n, None)
    if _o is None or not isinstance(_o, type):
        continue
    _fac = getattr(_o, "fixed_asset_cfg", None)
    if _fac is not None and hasattr(_fac, "usd_path"):
        try:
            _fac.usd_path = USD
            _patched.append(_n)
        except Exception:
            pass
rep["task_cfg_classes_patched"] = _patched
'''
s = s.replace('task = "IsaacContrib-Factory-PegInsert-Direct"', add + '\ntask = "IsaacContrib-Factory-PegInsert-Direct"')
open(p, "w").write(s)
print("patched", "_patched" in open(p).read())
