# Experiment 2 — RGB-Guided Planar Post-Processing (`v3.1` vs `Exp 2`)

## Geometry, Topology, Dihedral, Planar Fragmentation & Multi-View Metrics

| Metric | v3.1 Baseline | Exp 2 Planar Post |
|---|---:|---:|
| Vertices (`V`) | 81,380 | 41,337 |
| Faces (`F`) | 162,832 | 82,746 |
| Open / Non-Manifold Edges | 0 / 0 | 0 / 0 |
| Watertight (`0/0`) | Yes | Yes |
| Connected Components | 1 | 1 |
| Genus | 19 | 19 |
| Triangle Quality `q < 0.3` (%) | 19.384 | 10.405 |
| Triangle Quality `q < 0.1` (%) | 4.825 | 1.229 |
| Real Dihedral `< 5°` (%) | 29.276 | 27.068 |
| Real Dihedral `5°–30°` (%) | 47.654 | 38.682 |
| Real Dihedral `30°–90°` (%) | 19.496 | 28.905 |
| Real Dihedral `> 90°` (%) | 3.575 | 5.345 |
| Real Dihedral Mean / Median (deg) | 21.46 / 11.14 | 27.77 / 17.38 |
| Planar 15° Total Patches | 43,139 | 31,200 |
| Planar 15° Patches for 90% Area | 6,980 | 6,684 |
| `smooth_rms_deg` | 23.025 | 19.911 |
| `sharp_rms_deg` | 79.622 | 68.551 |
| Bidirectional `rev_dist_mean` (`Mesh->3DGS`) | 0.019283 | 0.019413 |
| Bidirectional `rev_dist_p95` (`Mesh->3DGS`) | 0.037266 | 0.037130 |
| Bidirectional `fwd_dist_mean` (`3DGS->Mesh`) | 0.019707 | 0.021236 |
| Bidirectional `fwd_dist_p95` (`3DGS->Mesh`) | 0.047516 | 0.048433 |
| Train-18 Silhouette IoU | 0.9759 | 0.9740 |
| Train-18 Canopy Gap Recall | 0.9926 | 0.9894 |
| Train-18 Boundary Mean (px) | 0.642 | 0.721 |
| Holdout-2 Silhouette IoU | 0.9674 | 0.9659 |
| Holdout-2 Canopy Gap Recall | 0.9635 | 0.9623 |
| Holdout-2 Boundary Mean (px) | 1.716 | 1.811 |

## Textured 2K GLB Photometric Comparison (`s3_04_texture_bake_summary.json`)

- **GLB Path:** `C:\doan\colmap_sift\stage1_ryzen5_output\simple_japanese_tree_stage12\stage3_come_mt_dca\exp2_rgb_planar_post\export\simple_japanese_tree_stage3_textured.glb`
- **Final Poster:** `C:\doan\colmap_sift\stage1_ryzen5_output\simple_japanese_tree_stage12\stage3_come_mt_dca\exp2_rgb_planar_post\export\s3_04_final_poster.png`
- **Sloyd Valid:** `True`
- **Decimation Skipped (exact Exp 2 topology):** `True`

| Photometric Split | v3.1 PSNR (dB) | v3.1 SSIM | Exp 2 PSNR (dB) | Exp 2 SSIM |
|---|---:|---:|---:|---:|
| Whole-12 | 30.321 | 0.97332 | 30.158 | 0.97262 |
| Train Closeups-6 | 28.032 | 0.96149 | 27.295 | 0.95970 |
| Holdout Closeups-2 | 25.067 | 0.93405 | 24.904 | 0.93335 |
| All-20 Views | 29.109 | 0.96584 | 28.774 | 0.96482 |

## Offline WebGL 2.0 A/B Viewer

- **HTML Path:** `C:\doan\colmap_sift\stage1_ryzen5_output\simple_japanese_tree_stage12\stage3_come_mt_dca\exp2_rgb_planar_post\exp2_ab_viewer.html` (8.022 MB)
- **Exp 2 Planar Facets:** `367` (47.04% of faces)
