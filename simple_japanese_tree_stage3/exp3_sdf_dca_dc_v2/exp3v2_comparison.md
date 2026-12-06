# Experiment 3 v2 — SDF + DCA + Dual Contouring (`v3.1` vs `Exp 3 v1` vs `Exp 3 v2`)

## 1. Geometry, Topology & Genus

| Metric | v3.1 Baseline | Exp 3 v1 | Exp 3 v2 |
|---|---:|---:|---:|
| Vertices (`V`) | 81,380 | 117,108 | 21,590 |
| Faces (`F`) | 162,832 | 234,232 | 43,256 |
| Open / Non-Manifold Edges | 0 / 0 | 0 / 0 | 0 / 0 |
| Watertight (`0/0`) | Yes | Yes | Yes |
| Connected Components | 1 | 1 | 1 |
| Genus | 19 | 5 | 20 |
| Triangle Quality Mean / Median | 0.5793 / 0.6079 | 0.8687 / 0.8753 | 0.6386 / 0.6847 |
| Triangle Quality `q < 0.3` (%) | 19.384 | 0.464 | 13.358 |
| Triangle Quality `q < 0.1` (%) | 4.825 | 0.087 | 2.074 |

## 2. Dihedral, Planar Fragmentation & Surface Roughness

| Metric | v3.1 Baseline | Exp 3 v1 | Exp 3 v2 |
|---|---:|---:|---:|
| Real Dihedral `< 5°` (%) | 29.276 | 78.555 | 18.068 |
| Real Dihedral `5°–30°` (%) | 47.654 | 19.643 | 54.249 |
| Real Dihedral `30°–90°` (%) | 19.496 | 1.583 | 23.200 |
| Real Dihedral `> 90°` (%) | 3.575 | 0.218 | 4.483 |
| Real Dihedral Mean / Median (deg) | 21.46 / 11.14 | 4.35 / 2.05 | 25.78 / 17.29 |
| Real Dihedral P95 / RMS (deg) | 79.45 / 34.45 | 14.07 / 10.08 | 87.09 / 37.95 |
| Planar 15° Total Patches | 43,139 | 4,862 | 14,283 |
| Planar 15° Patches for 90% Area | 6,980 | 4 | 1,332 |
| Planar 15° Largest Patch (%) | 8.68 | 68.95 | 4.99 |
| `smooth_rms_deg` | 23.025 | 8.112 | 25.167 |
| `sharp_rms_deg` | 79.622 | 73.129 | 80.198 |

## 3. Bidirectional 3DGS <-> Mesh & Multi-View Silhouette / Gap Recall

| Metric | v3.1 Baseline | Exp 3 v1 | Exp 3 v2 |
|---|---:|---:|---:|
| Bidirectional `rev_dist_mean` (`Mesh->3DGS`) | 0.019283 | 0.024739 | 0.023925 |
| Bidirectional `rev_dist_p95` (`Mesh->3DGS`) | 0.037266 | 0.043767 | 0.046923 |
| Bidirectional `fwd_dist_mean` (`3DGS->Mesh`) | 0.019707 | 0.020736 | 0.025418 |
| Bidirectional `fwd_dist_p95` (`3DGS->Mesh`) | 0.047516 | 0.049790 | 0.055208 |
| Bidirectional `symmetric_mean` | 0.019495 | 0.022737 | 0.024672 |
| Train-18 Silhouette IoU | 0.9759 | 0.9679 | 0.9697 |
| Train-18 Canopy Gap Recall | 0.9926 | 0.9887 | 0.9880 |
| Train-18 Boundary Mean (px) | 0.642 | 0.914 | 0.871 |
| Holdout-2 Silhouette IoU | 0.9674 | 0.9649 | 0.9637 |
| Holdout-2 Canopy Gap Recall | 0.9635 | 0.9679 | 0.9649 |
| Holdout-2 Boundary Mean (px) | 1.716 | 1.859 | 1.931 |

## 4. Textured 2K GLB Export & Photometric Comparison (`s3_04_texture_bake_summary.json`)

| Export / Photometric Metric | v3.1 Baseline | Exp 3 v1 | Exp 3 v2 |
|---|---:|---:|---:|
| `xatlas_charts` | 9,701 | 2,128 | 2,363 |
| `glb_open_edges` (`decimation_stats.open_edges`) | 0 | 3 | 0 |
| `glb_is_watertight` (`decimation_stats.is_watertight`) | Yes | No | Yes |
| Whole-12 (PSNR / SSIM) | 30.321 dB / 0.97332 | 29.045 dB / 0.96864 | 29.444 dB / 0.96974 |
| Train Closeups-6 (PSNR / SSIM) | 28.032 dB / 0.96149 | 25.614 dB / 0.95275 | 26.220 dB / 0.95437 |
| Holdout Closeups-2 (PSNR / SSIM) | 25.067 dB / 0.93405 | 24.200 dB / 0.92605 | 24.341 dB / 0.92653 |
| All-20 Views (PSNR / SSIM) | 29.109 dB / 0.96584 | 27.531 dB / 0.95961 | 27.966 dB / 0.96081 |

- **Exp 3 v2 GLB Path:** `c:\doan\colmap_sift\stage1_ryzen5_output\simple_japanese_tree_stage12\stage3_come_mt_dca\exp3_sdf_dca_dc_v2\export\simple_japanese_tree_stage3_textured.glb`
- **Exp 3 v2 Final Poster:** `c:\doan\colmap_sift\stage1_ryzen5_output\simple_japanese_tree_stage12\stage3_come_mt_dca\exp3_sdf_dca_dc_v2\export\s3_04_final_poster.png`
- **Sloyd Valid:** `True`
- **Decimation Skipped (exact Exp 3 v2 topology):** `True`

## 5. Runtime, VRAM & Viewer Artifacts

| Item | Value |
|---|---:|
| Device | `cuda` |
| Grid Resolution | `224` |
| Target Faces | `42000` |
| Exp 3 v2 Core Elapsed (s) | 30.58 |
| Exp 3 v2 Core Peak VRAM (MB) | 1135.67 |
| Benchmark Elapsed (s) | 11.12 |
| Export `s3_04` Elapsed (s) | 47.27 |
| Total Runner Elapsed (s) | 99.10 |

- **Offline WebGL 2.0 A/B/C Viewer:** `c:\doan\colmap_sift\stage1_ryzen5_output\simple_japanese_tree_stage12\stage3_come_mt_dca\exp3_sdf_dca_dc_v2\exp3v2_ab_viewer.html` (14.014 MB)
- **Models Included:** `v31, exp3v1, exp3v2`
