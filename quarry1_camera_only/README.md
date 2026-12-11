# Quarry1 camera-only realtime replay prototype (v2)

Causal replay of recorded Quarry1 RGB at 5 Hz. It does **not** need LiDAR,
IMU, FAST-LIO pose files or a point-cloud seed. LK/PnP estimates poses, RGB
correspondences seed eligible 3D points by triangulation, and an async CUDA
worker ingests points separately from optimizing Gaussian splats. SIFT
relocalization uses previously indexed frames and geometry checks. The
renderer/optimizer shares the repository's QP2/Bregman Stage 2 GPU code;
that sharing does not introduce a LiDAR input.

## Run

Install Python 3.11-compatible dependencies from this directory's
requirements.txt. Full mapping needs a CUDA-enabled PyTorch build, NVIDIA
driver and a compatible CUDA NVRTC library. VO-only replay does not load
PyTorch or require a GPU. The source video and calibration are not bundled.
Place these files in your dataset directory:

- QUARRY1_CAMERA_5FPS_UNDISTORT_B00.mp4 (undistorted 1440x1080, 5 FPS)
- undistort_video_meta.json (undistorted intrinsics under K_new)

From the repository root, e.g. on Windows PowerShell:

    $data = 'E:\FAST-LIO2-data\quarry1_video'
    python quarry1_camera_only/benchmark_realtime_v2.py --data-dir $data --out quarry1_camera_only/runs/full --pace
    python quarry1_camera_only/build_realtime_v2_viewer.py --run-dir quarry1_camera_only/runs/full --out quarry1_camera_only/runs/full/viewer.html

Default frames 404–920 reproduce the 517-frame test window. Use
--start / --end for a short smoke run or --vo-only to diagnose tracking
without mapping. --pace simulates arrival at the original 5 Hz; this is
recorded video replay, not code to read or control an airborne UAV.

Outputs are metrics.json and camera_only_poses.npz; GPU mapping also writes
camera_only_3dgs.ply, camera_only_gaussians.npz and any available holdout
renders. Held-out RGB is excluded from Gaussian training but may be used
for pose tracking. Rendering the final PLY in a browser is offline; viewer
FPS is not reconstruction throughput.

## Measured status, not a realtime guarantee

The existing full adaptive replay measured 281 valid poses out of 517,
two relocalizations (source frames 616 and 623), 11,893 Gaussian seeds and
28 refinement attempts, with none accepted in that run. Wall time 141.33 s,
effective throughput 3.66 FPS, on Ryzen 5 7640HS / RTX 3050 Laptop. It did
not map the whole route or keep up with a sustained 5 Hz stream. Monocular
coordinates have no independently observed absolute metric scale.
