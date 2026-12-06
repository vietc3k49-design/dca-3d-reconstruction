# Simple Japanese Tree Stage 3 v4

| Metric | mt_raw | v3.1_baseline | v4_01_cleaned | v4_02_planar | v4_03_export |
|---|---:|---:|---:|---:|---:|
| V | 81,380 | 81,380 | 72,017 | 43,426 | 43,426 |
| F | 162,832 | 162,832 | 144,106 | 86,924 | 86,924 |
| E | 244,248 | 244,248 | 216,159 | 130,386 | 130,386 |
| Open / Non-Manifold | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Components / Genus | 1 / 19 | 1 / 19 | 1 / 19 | 1 / 19 | 1 / 19 |
| Degenerate (<1e-12 / <1e-10) | 0 / 33 | 0 / 28 | 0 / 3 | 0 / 3 | 0 / 3 |
| Tri q<0.3 / q<0.1 (%) | 21.22% / 6.13% | 19.38% / 4.83% | 14.85% / 0.47% | 10.15% / 1.24% | 10.15% / 1.24% |
| Real Dihedral <5 / 5-30 / 30-90 / >90% | 21.2 / 50.7 / 24.4 / 3.8 | 29.3 / 47.7 / 19.5 / 3.6 | 21.1 / 51.8 / 24.3 / 2.8 | 27.9 / 39.0 / 27.8 / 5.4 | 27.9 / 39.0 / 27.8 / 5.4 |
| DCA Dihedral <5 / 5-30 / 30-90 / >90% | — | 86.5 / 4.4 / 6.0 / 3.1 | — | 60.6 / 25.3 / 13.0 / 1.1 | 60.6 / 25.3 / 13.0 / 1.1 |
| Planar <15° (patches / 90% / >=0.3%) | 55,626 / 20,731 / 15 | 43,139 / 6,980 / 28 | 48,344 / 19,203 / 20 | 31,607 / 6,332 / 64 | 31,607 / 6,332 / 64 |
| Planar <10° (patches / 90% / >=0.3%) | 79,523 / 35,357 / 2 | 62,547 / 16,388 / 40 | 69,725 / 33,211 / 3 | 41,406 / 11,400 / 64 | 41,406 / 11,400 / 64 |
| Crease RMS smooth / sharp (°) | — | 23.02 / 79.62 | — | 20.68 / 68.09 | 20.68 / 68.09 |
| Handles (micro / small / macro) | 7 / 17 / 0 (all_microscopic_pinches) | 7 / 16 / 0 (all_microscopic_pinches) | 8 / 15 / 0 (all_microscopic_pinches) | 11 / 13 / 0 (all_microscopic_pinches) | 11 / 13 / 0 (all_microscopic_pinches) |
| UV islands / med tris / <100tx% | — | 15,135 / 1.0 / 92.1% | — | — | 12,396 / 1.0 / 93.2% |
| UV area% / GLB MB | — | 35.7% / 11.25 | — | — | 32.5% / 7.91 |
| Train IoU mean / worst | 0.9711 / 0.9634 | 0.9759 / 0.9694 | 0.9711 / 0.9636 | 0.9745 / 0.9680 | 0.9745 / 0.9680 |
| Train GapRec mean / worst | 0.9874 / 0.9780 | 0.9926 / 0.9866 | 0.9874 / 0.9780 | 0.9903 / 0.9805 | 0.9903 / 0.9805 |
| Train Bnd px mean / worst | 0.788 / 1.799 | 0.642 / 1.476 | 0.786 / 1.795 | 0.704 / 1.688 | 0.704 / 1.688 |
| Holdout IoU mean / worst | 0.9638 / 0.9621 | 0.9674 / 0.9647 | 0.9638 / 0.9621 | 0.9659 / 0.9642 | 0.9659 / 0.9642 |
| Holdout GapRec mean / worst | 0.9549 / 0.9405 | 0.9635 / 0.9511 | 0.9550 / 0.9406 | 0.9622 / 0.9510 | 0.9622 / 0.9510 |
| Holdout Bnd px mean / worst | 1.925 / 1.986 | 1.716 / 1.718 | 1.925 / 1.986 | 1.796 / 1.868 | 1.796 / 1.868 |

GLB sizes in the table are in MiB. UV figures measure islands in the exported GLB.

| Textured render | v3.1 PSNR (dB) / SSIM / IoU | v4 PSNR (dB) / SSIM / IoU |
|---|---:|---:|
| Whole (12 views) | 30.321 / 0.97332 / 0.97371 | 30.122 / 0.97251 / 0.97282 |
| Train close-ups (6 views) | 28.032 / 0.96149 / 0.98028 | 27.299 / 0.95890 / 0.97775 |
| Holdout close-ups (2 views) | 25.067 / 0.93405 / 0.96735 | 24.870 / 0.93128 / 0.96593 |

The v4 GLB is watertight and the viewer passes Edge WebGL QA. The candidate fails the Stage 2 shape-preservation gates. The source GLB was unavailable for surface-distance and face-normal evaluation.
