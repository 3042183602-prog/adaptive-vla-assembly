# M3.13 vision diagnosis harness

Self-contained probes for the Isaac Sim RTX camera failure on <code>m361-lab</code>.
Every case runs in its own process with a 300 s GNU timeout; logs and PNGs are written
under <code>/home/student4/results/m3_13_vla_closed_loop/vision</code>.

## Files

- <code>cases.py</code> — test matrix and per-case Kit settings/env.
- <code>vision_probe.py</code> — one-case probe. It builds a small real scene
  (ground + red cube + blue cube + DomeLight), captures RGB, saves PNG and prints
  <code>PROBE_*</code> JSON markers.
- <code>run_matrix.py</code> — runs selected cases sequentially, each as a fresh
  <code>timeout --kill-after=15 300</code> child, writes per-case logs and
  <code>logs/run_manifest.json</code>.
- <code>env_probe.py</code> — read-only host/driver/Vulkan facts.
- <code>warp_selftest.py</code> — independent torch matmul + Warp kernel JIT test.
- <code>collect_manifest.py</code> — consolidates the latest <code>TEST_END</code>
  result from all <code>matrix_*.log</code> batches.
- <code>summarize.py</code> — emits <code>vision_diagnosis.json</code> with pixel
  stats, color-region bboxes, key log lines and the (a)/(b)/(c)/(d) judgment.

## Run

    cd /home/student4/experiments/pi05_belief_adapt/m3_13/vision
    /home/student4/IsaacLab/env_isaaclab/bin/python run_matrix.py \
      --out-dir /home/student4/results/m3_13_vla_closed_loop/vision \
      --cases newton_warp_nortx,newton_warp_64

Recommended working case: <code>newton_warp_nortx</code> (NewtonWarpRenderer,
<code>AppLauncher(enable_cameras=False)</code>, <code>CameraCfg data_types=["rgb"]</code>).
It produces three real 224×224 frames and exits 0.

RTX reproduction: <code>--cases rtx_camera_baseline</code>. It exits 1 on this host
with NVML error 18, empty GPU table, <code>No device could be created</code>, and a
sticky <code>cudaErrorIllegalAddress</code> when reading <code>rgb</code>.

## Notes

- Do not use <code>nvidia-smi</code> interactively on this host; it hangs. The probe
  wraps it with an 8 s timeout.
- Do not kill by process-name pattern; <code>run_matrix.py</code> only kills its own
  process groups if a child exceeds the limit.
- GPU1 belongs to another user and is never selected. GPU0 tests use
  <code>device="cuda:0"</code>; the <code>rtx_cuda_visible_0</code> case additionally
  sets <code>CUDA_VISIBLE_DEVICES=0</code>.
- RTX case startup can hang after repeated RTX failures. <code>enable_cameras=False</code>
  is used for configuration-only RTX probes and is recorded in the report; do not
  interpret those as full-app RTX success.
