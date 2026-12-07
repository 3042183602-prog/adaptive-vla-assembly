# M3.13 geometry audit — code and reproduction

This directory contains the independent USD triangle-mesh metrology used for
`docs/M3.13_GEOMETRY_AUDIT.md`.  It does **not** launch Isaac Sim, PhysX, or the
engine raycast API.  Visual and collision meshes are measured separately with a
private Moller-Trumbore ray caster.

## Authoritative scripts

| file | role |
|---|---|
| `audit_geometry.py` | measures peg, original/frozen/factory/Stage0 holes, visual vs collision, radial vs diametral clearance, through-bore continuity, registry consistency; writes JSON + CSVs |
| `audit_task_config.py` | reconstructs the 507 um stock run and the 700 um Stage0 reach run from the runner sources, registry and /tmp logs |
| `probe_usd.py` | diagnostic: prim / mesh / physics-API inventory |
| `quick_measure.py` | diagnostic: fast peg rings and radial profile |

## Remote command (m361-lab)

```bash
cd /home/student4/experiments/pi05_belief_adapt/m3_13/geometry
/home/student4/IsaacLab/env_isaaclab/bin/python audit_geometry.py \
  --out /home/student4/results/m3_13_vla_closed_loop/geometry_audit.json \
  --csv-dir /home/student4/results/m3_13_vla_closed_loop/geometry_csv

/home/student4/IsaacLab/env_isaaclab/bin/python audit_task_config.py \
  --out /home/student4/results/m3_13_vla_closed_loop/task_config_audit.json
```

The geometry run takes a few minutes on the loaded host.  It was run with
`nohup setsid ... &` and the log is polled; do not run it in the foreground for
more than four minutes.

## Local delivery

```bash
scp m361-lab:/home/student4/results/m3_13_vla_closed_loop/geometry_audit.json \
    results/m3_13_vla_closed_loop/
scp m361-lab:'/home/student4/results/m3_13_vla_closed_loop/geometry_csv/*' \
    results/m3_13_vla_closed_loop/geometry_csv/
scp m361-lab:/home/student4/results/m3_13_vla_closed_loop/task_config_audit.json \
    results/m3_13_vla_closed_loop/
```

## Method

* Points are interpreted as **metres**.  The Factory source declares
  `metersPerUnit=0.01` while authoring a 7.986 mm peg; the task cfg
  (`Peg8mm.diameter=0.007986`) and the 25 mm insertion prove the metre reading.
  The stale metadata is reported, never used to rescale.
* The peg is measured from its 1154 points / 1152 triangles (four z rings).
* Hole inner radius is the first hit of a radial ray from the axis at 96
  azimuths and 57 axial stations.
* Through-bore continuity is a separate downward ray bundle at up to 17 radii x
  96 azimuths; every hit and the deepest hit are written to
  `geometry_csv/geometry_continuity_rays.csv`.
* `clearance_radial = r_bore - r_peg`;
  `clearance_diametral = D_bore - D_peg = 2 * clearance_radial` for a concentric
  bore.  For the 128-gon collision meshes both the vertex (circumradius) and the
  flat-facet (inradius) values are reported.
* The 128-gon facet factor is `cos(pi/128) = 0.9996988`; at r=4.013 mm this is
  a 1.074 um difference, at r=4.693 mm a 1.256 um difference.
* Every collision prim is `visibility=inherited` and `purpose=default`, i.e.
  renderable.  The assets do **not** hide the collision mesh.  This audit
  therefore reports authored visual and collision geometry separately; what a
  camera actually sees is BLOCKED (no RGB on this host).

## Outputs

* `results/m3_13_vla_closed_loop/geometry_audit.json`
* `results/m3_13_vla_closed_loop/geometry_csv/geometry_audit_assets.csv`
* `results/m3_13_vla_closed_loop/geometry_csv/geometry_audit_profiles.csv`
* `results/m3_13_vla_closed_loop/geometry_csv/geometry_continuity_rays.csv`
* `results/m3_13_vla_closed_loop/geometry_csv/stage0_registry_vs_measured.csv`
* `results/m3_13_vla_closed_loop/task_config_audit.json`

## Limits

* No PhysX cooking or engine raycast was executed.  The authored collision
  triangle meshes are measured; whether a given collider is cooked as SDF or
  convexHull is inferred from its USD API attributes, not re-tested in PhysX.
* No RGB/depth image is produced.  The visual mesh measurement is geometry-only.
* Host load average was ~590 on 24 cores; the full run was backgrounded and
  logged.  No process matching / `nvidia-smi` was used.
