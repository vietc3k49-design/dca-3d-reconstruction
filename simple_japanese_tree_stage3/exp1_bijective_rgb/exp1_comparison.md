# Experiment 1 — Bijective 3DGS <-> Mesh & RGB-Guided Depth Comparison

- **Selected Best Candidate (train-18 + geometry/bidirectional ONLY):** `exp1b`
- **Selection uses holdout:** `False`
- **Selection reason:** Higher train-18 + geometry/bidirectional composite score (124.8834)

## Geometry, Topology, Bidirectional & Multi-View Metrics

| Metric | v3.1 Baseline | Exp 1A (Bijective RGB DCA) | Exp 1B (RGB-Depth MT + DCA) |
|---|---:|---:|---:|
| Vertices (`V`) | 81,380 | 81,380 | 82,985 |
| Faces (`F`) | 162,832 | 162,832 | 166,042 |
| Open / Non-Manifold Edges | 0 / 0 | 0 / 0 | 0 / 0 |
| Watertight (`0/0`) | Yes | Yes | Yes |
| Connected Components | 1 | 1 | 1 |
| Genus | 19 | 19 | 19 |
| Bidirectional `Mesh->3DGS` mean | 0.019283 | 0.017267 | 0.017032 |
| Bidirectional `Mesh->3DGS` p95 | 0.037266 | 0.034332 | 0.034029 |
| Bidirectional `3DGS->Mesh` mean | 0.019707 | 0.015923 | 0.015809 |
| Bidirectional `3DGS->Mesh` p95 | 0.047516 | 0.042500 | 0.041982 |
| `smooth_rms_deg` | 23.025 | 29.138 | 29.480 |
| `sharp_rms_deg` | 79.622 | 88.519 | 87.020 |
| Train-18 Silhouette IoU | 0.9759 | 0.9769 | 0.9765 |
| Train-18 Canopy Gap Recall | 0.9926 | 0.9981 | 0.9978 |
| Holdout-2 Silhouette IoU | 0.9674 | 0.9708 | 0.9705 |
| Holdout-2 Canopy Gap Recall | 0.9635 | 0.9830 | 0.9811 |

## Best-Candidate Textured 2K GLB Export (`best_export/`)

- **Exported Candidate:** `exp1b`
- **GLB Path:** `C:\doan\colmap_sift\stage1_ryzen5_output\simple_japanese_tree_stage12\stage3_come_mt_dca\exp1_bijective_rgb\best_export\simple_japanese_tree_stage3_textured.glb`
- **Sloyd Valid:** `True`

| Photometric Split | v3.1 Textured PSNR (dB) | v3.1 Textured SSIM | Best Export PSNR (dB) | Best Export SSIM |
|---|---:|---:|---:|---:|
| Whole-12 | 30.321 | 0.97332 | 29.816 | 0.97154 |
| Train Closeups-6 | 28.032 | 0.96149 | 27.050 | 0.95852 |
| Holdout Closeups-2 | 25.067 | 0.93405 | 24.712 | 0.92990 |
| All-20 Views | 29.109 | 0.96584 | 28.476 | 0.96347 |
