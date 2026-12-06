# Experiment 3 — SDF + DCA + Dual Contouring (`v3.1` vs `Exp 2` vs `Exp 3`)

## 1. Geometry, Topology & Genus

| Metric | v3.1 Baseline | Exp 2 Planar | Exp 3 SDF+DCA+DC |
|---|---:|---:|---:|
| Vertices (`V`) | 81,380 | 41,337 | 117,108 |
| Faces (`F`) | 162,832 | 82,746 | 234,232 |
| Open / Non-Manifold Edges | 0 / 0 | 0 / 0 | 0 / 0 |
| Watertight (`0/0`) | Yes | Yes | Yes |
| Connected Components | 1 | 1 | 1 |
| Genus | 19 | 19 | 5 |
| Triangle Quality Mean / Median | 0.5793 / 0.6079 | 0.6460 / 0.6792 | 0.8687 / 0.8753 |
| Triangle Quality `q < 0.3` (%) | 19.384 | 10.405 | 0.464 |
| Triangle Quality `q < 0.1` (%) | 4.825 | 1.229 | 0.087 |

## 2. Dihedral, Planar Fragmentation & Surface Roughness

| Metric | v3.1 Baseline | Exp 2 Planar | Exp 3 SDF+DCA+DC |
|---|---:|---:|---:|
| Real Dihedral `< 5°` (%) | 29.276 | 27.068 | 78.555 |
| Real Dihedral `5°–30°` (%) | 47.654 | 38.682 | 19.643 |
| Real Dihedral `30°–90°` (%) | 19.496 | 28.905 | 1.583 |
| Real Dihedral `> 90°` (%) | 3.575 | 5.345 | 0.218 |
| Real Dihedral Mean / Median (deg) | 21.46 / 11.14 | 27.77 / 17.38 | 4.35 / 2.05 |
| Real Dihedral P95 / RMS (deg) | 79.45 / 34.45 | 92.18 / 41.94 | 14.07 / 10.08 |
| Planar 15° Total Patches | 43,139 | 31,200 | 4,862 |
| Planar 15° Patches for 90% Area | 6,980 | 6,684 | 4 |
| Planar 15° Largest Patch (%) | 8.68 | 2.95 | 68.95 |
| `smooth_rms_deg` | 23.025 | 19.911 | 8.112 |
| `sharp_rms_deg` | 79.622 | 68.551 | 73.129 |

## 3. Bidirectional 3DGS <-> Mesh & Multi-View Silhouette / Gap Recall

| Metric | v3.1 Baseline | Exp 2 Planar | Exp 3 SDF+DCA+DC |
|---|---:|---:|---:|
| Bidirectional `rev_dist_mean` (`Mesh->3DGS`) | 0.019283 | 0.019413 | 0.024739 |
| Bidirectional `rev_dist_p95` (`Mesh->3DGS`) | 0.037266 | 0.037130 | 0.043767 |
| Bidirectional `fwd_dist_mean` (`3DGS->Mesh`) | 0.019707 | 0.021236 | 0.020736 |
| Bidirectional `fwd_dist_p95` (`3DGS->Mesh`) | 0.047516 | 0.048433 | 0.049790 |
| Bidirectional `symmetric_mean` | 0.019495 | 0.020324 | 0.022737 |
| Train-18 Silhouette IoU | 0.9759 | 0.9740 | 0.9679 |
| Train-18 Canopy Gap Recall | 0.9926 | 0.9894 | 0.9887 |
| Train-18 Boundary Mean (px) | 0.642 | 0.721 | 0.914 |
| Holdout-2 Silhouette IoU | 0.9674 | 0.9659 | 0.9649 |
| Holdout-2 Canopy Gap Recall | 0.9635 | 0.9623 | 0.9679 |
| Holdout-2 Boundary Mean (px) | 1.716 | 1.811 | 1.859 |

## 4. Textured 2K GLB Photometric Comparison (`s3_04_texture_bake_summary.json`)

| Photometric Split | v3.1 Baseline (PSNR / SSIM) | Exp 2 Planar (PSNR / SSIM) | Exp 3 SDF+DCA+DC (PSNR / SSIM) |
|---|---:|---:|---:|
| Whole-12 | 30.321 dB / 0.97332 | 30.158 dB / 0.97262 | 29.045 dB / 0.96864 |
| Train Closeups-6 | 28.032 dB / 0.96149 | 27.295 dB / 0.95970 | 25.614 dB / 0.95275 |
| Holdout Closeups-2 | 25.067 dB / 0.93405 | 24.904 dB / 0.93335 | 24.200 dB / 0.92605 |
| All-20 Views | 29.109 dB / 0.96584 | 28.774 dB / 0.96482 | 27.531 dB / 0.95961 |

- **Exp 3 GLB Path:** `C:\doan\colmap_sift\stage1_ryzen5_output\simple_japanese_tree_stage12\stage3_come_mt_dca\exp3_sdf_dca_dc\export\simple_japanese_tree_stage3_textured.glb`
- **Exp 3 Final Poster:** `C:\doan\colmap_sift\stage1_ryzen5_output\simple_japanese_tree_stage12\stage3_come_mt_dca\exp3_sdf_dca_dc\export\s3_04_final_poster.png`
- **Sloyd Valid:** `True`
- **Decimation Skipped (exact DC topology):** `True`

## 5. Runtime, VRAM & Viewer Artifacts

| Item | Value |
|---|---:|
| Device | `cuda` |
| Grid Resolution | `256` |
| Exp 3 Core Elapsed (s) | 33.90 |
| Exp 3 Core Peak VRAM (MB) | 1671.76 |
| Benchmark Elapsed (s) | 12.18 |
| Export `s3_04` Elapsed (s) | 53.83 |
| Total Runner Elapsed (s) | 113.64 |

- **Offline WebGL 2.0 A/B/C Viewer:** `C:\doan\colmap_sift\stage1_ryzen5_output\simple_japanese_tree_stage12\stage3_come_mt_dca\exp3_sdf_dca_dc\exp3_ab_viewer.html` (15.392 MB)
- **Models Included:** `v31, exp2, exp3`
