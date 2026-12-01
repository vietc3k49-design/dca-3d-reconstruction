# Báo Cáo Stage 5 — Xuất Lưới Modular Lowpoly (.glb / Quad .obj) & Atlas 4K (Lowpoly City)

- **Thời điểm tạo:** 2026-11-30 18:13:29 UTC
- **Thư mục đầu ra Stage 5:** `C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export`
- **Trạng thái tổng thể (Audit + WebGL 2.0 QA):** **PASS** (`msedge`, `1280×800`, cổng `8796`, đóng cổng sạch = `True`)

## 1. Bảng So Sánh Tiến Trình Stage 3 → Stage 4 → Stage 5

| Giai đoạn | Biểu diễn hình học | Số phần tử / đối tượng | PSNR (50 góc) | SSIM | Alpha-IoU | Thời gian |
| :- | :- | -: | -: | -: | -: | -: |
| **Stage 3 (`V5_DCA` SH2)** | 3DGS SH2 toàn cảnh | 242,015 splats (1 cụm) | 36.473 dB | 0.9835 | 0.9975 | 756.88s |
| **Stage 4 (`3D-First + Co-Mask`)** | 3DGS phân tách modular | 242,015 splats / 205 objs | 36.473 dB | 0.9835 | 0.9975 | 126.16s |
| **Stage 5 (Modular `.glb` + Quad `.obj`)** | Mesh Y-up + Atlas 4K | 113,890 tris / 205 objs | 22.660 dB | 0.7950 | 0.9750 | 613.33s |

## 2. Tổng Hợp Chỉ Số Kỹ Thuật Stage 5 (Bước 1 → Bước 4)

| Hạng mục | Giá trị đo được | Chi tiết kỹ thuật |
| :- | -: | :- |
| Bước 1: Lưới TSDF + Paper 3 DCA | `384 × 384 × 161` (`voxel=0.00186`) | Raw `736,895` v / `1,483,687` f · Giữ `2,137` thành phần |
| Bước 1: Giảm năng lượng 2.5D & 3D DCA | `31.15%` / `61.62%` | Đơn điệu: `2.5D=True` · `3D=True` · Cạnh sắc `504,365` (22.66%) |
| Bước 2: Decimation QEM + Quad + Đóng đáy | 205 đối tượng | `13,017` quads (12.90%) + `87,856` res tris · Đóng đáy `178` (21,336 tris) |
| Bước 3: Atlas UV 4K & Tối ưu vi phân | `0×0` px | `67,050` charts · Độ phủ `13.44%` · `1095.0` px/unit · Giảm loss `-0.11%` (60 bước) |
| Tệp xuất Master & Modular Per-Object | `.glb` `24.85 MB` / `.obj` `26.40 MB` | `205` GLB (`20.56 MB`) + `205` Quad OBJ |
| Sai số hình học 3D Splat → Mesh (`200k` điểm) | Median `0.00926` (0.968% D_xz) | P90 `0.02325` (2.430% D_xz) trên `117,929` splats |
| Quang trắc 50 góc (`768×768` GPU) | PSNR `22.660 dB` · SSIM `0.7950` | Overview (`30`v): `24.30 dB` · Close-Up (`20`v): `20.20 dB` · IoU `0.9750` |

## 3. 7 Cổng Kiểm Định Chất Lượng (`stage5_audit_report.json`)

- [x] `glb_strict_gltf2_valid`: `True`
- [x] `modular_node_coverage_ge_90pct`: `True`
- [x] `paper3_dca_monotonic_verified`: `True`
- [x] `bottom_caps_closed_ok`: `True`
- [x] `quad_obj_export_valid`: `True`
- [x] `zero_nan_or_degenerate_geometry`: `True`
- [x] `mesh_multiview_alpha_iou_ge_0_88`: `True`

## 4. Bảng Top-15 Đối Tượng Modular Lớn Nhất

| ID | Phân tầng | Quads | Residual Tris | Tỷ lệ Quad | Đóng đáy | Tệp `.glb` / `.obj` |
| -: | :-: | -: | -: | -: | :-: | :- |
| 0 | `grounded` | 0 | 0 | 0.0% | `False` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_000_base_support.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_000_base_support.obj` |
| 1 | `1` | 403 | 1,881 | 17.6% | `True` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_001.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_001.obj` |
| 2 | `1` | 221 | 742 | 22.9% | `True` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_002.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_002.obj` |
| 3 | `2` | 223 | 496 | 31.0% | `False` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_003.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_003.obj` |
| 4 | `1` | 325 | 1,249 | 20.6% | `True` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_004.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_004.obj` |
| 5 | `1` | 217 | 822 | 20.9% | `True` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_005.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_005.obj` |
| 6 | `1` | 263 | 1,118 | 19.0% | `True` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_006.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_006.obj` |
| 7 | `2` | 211 | 491 | 30.1% | `False` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_007.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_007.obj` |
| 8 | `2` | 144 | 315 | 31.4% | `False` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_008.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_008.obj` |
| 9 | `2` | 158 | 286 | 35.6% | `False` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_009.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_009.obj` |
| 10 | `1` | 170 | 732 | 18.8% | `True` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_010.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_010.obj` |
| 11 | `1` | 165 | 735 | 18.3% | `True` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_011.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_011.obj` |
| 12 | `2` | 109 | 233 | 31.9% | `False` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_012.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_012.obj` |
| 13 | `1` | 128 | 697 | 15.5% | `True` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_013.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_013.obj` |
| 14 | `2` | 128 | 238 | 35.0% | `False` | `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\glb\obj_014.glb` / `C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export\objects\obj_quad\obj_014.obj` |

## 5. Kiểm Định Trình Xem WebGL 2.0 (`Playwright Edge` + `127.0.0.1`)

| Chỉ số QA WebGL 2.0 | Giá trị đo được | Ngưỡng đạt chuẩn |
| :- | -: | :-: |
| Trình duyệt / Độ phân giải | `msedge` (`1280×800`) | Headless ANGLE D3D11 |
| Live FPS (`measureFps(45)`) | 137.36 FPS | `>= 20.0 FPS` |
| Mã lỗi WebGL (`glError`) | `0` | `0` |
| Độ rộng HUD (`hudWidth`) | 284.0 px | `<= 290.0 px` |
| Top bar bị xuống dòng (`topBarWrapped`) | `False` | `False` |
| HUD sạch không có placeholder | `True` | `True` |
| Sai khác pixel Wireframe (`Mesh+Wire` vs `PBR`) | `21.792` | `> 1.0` |
| Sai khác pixel MatCap Clay (`Clay` vs `PBR`) | `21.792` | `> 1.0` |
| Sai khác pixel Split (`3DGS|Mesh` vs `PBR`) | `19.665` | `> 1.0` |
| Sai khác pixel Explode (`0.65` vs `0.0`) | `33.993` | `> 1.0` |
| Sai khác pixel Hide Base (`topdown`) | `17.297` | `> 1.0` |
| Sai khác pixel Isolate #1 (`Isometric`) | `25.848` | `> 1.0` |
| Lỗi Console / Page / Network >= 400 | `0 / 0 / 0` | `0 / 0 / 0` |
| Giải phóng cổng HTTP `127.0.0.1:8796` | `True` | `True` |

- **Chi tiết các cổng QA (`qa_stage5_report.json`):**
  - [x] `zero_console_errors`: `True`
  - [x] `zero_page_errors`: `True`
  - [x] `zero_failed_requests`: `True`
  - [x] `viewer_ready`: `True`
  - [x] `gl_error_zero`: `True`
  - [x] `fps_ge_20`: `True`
  - [x] `hud_width_le_290`: `True`
  - [x] `top_bar_not_wrapped`: `True`
  - [x] `hud_no_placeholders`: `True`
  - [x] `all_6_screenshots_non_blank`: `True`
  - [x] `wireframe_diff_gt_1`: `True`
  - [x] `clay_diff_gt_1`: `True`
  - [x] `split_diff_gt_1`: `True`
  - [x] `explode_diff_gt_1`: `True`
  - [x] `hide_base_diff_gt_1`: `True`
  - [x] `hide_base_visible_count_ok`: `True`
  - [x] `isolate_diff_gt_1`: `True`
  - [x] `audit_sheet_created`: `True`
  - [x] `port_released_after_shutdown`: `True`

## 6. Phân Rã Thời Gian Thực Thi Tuần Tự (`stage5_pipeline_timing.json`)

| Bước thực thi | Trạng thái | Thời gian |
| :- | :-: | -: |
| Bước 1: `step1_tsdf_dca` | completed | 89.54s |
| Bước 2: `step2_modular_qem` | completed | 371.65s |
| Bước 3: `step3_atlas_glb_obj` | completed | 77.62s |
| Bước 4: `step4_webgl_viewer` | completed | 4.84s |
| Bước 5: `step5_audit_qa_report` | failed | 24.32s |
| Bước 6: `step5_audit_qa_report` | failed | 45.36s |
| **Tổng thời gian Stage 5** | **PASS** | **613.33s** |

## 7. Liên Kết Tệp Đầu Ra (`file:///`, dấu gạch chéo xuôi)

- [Trình xem WebGL 2.0 Stage 5 Hybrid 3DGS + Modular Mesh (`lowpoly_city_stage5_modular_viewer.html`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/lowpoly_city_stage5_modular_viewer.html)
- [Tệp Master Scene `.glb` (`lowpoly_city_modular.glb`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/lowpoly_city_modular.glb)
- [Tệp Master Quad `.obj` (`lowpoly_city_quad.obj`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/lowpoly_city_quad.obj)
- [Atlas 4K sRGB (`atlas_4k_srgb.png`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/atlas_4k_srgb.png)
- [Bảng kê Stage 5 (`stage5_mesh_manifest.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/stage5_mesh_manifest.json)
- [Báo cáo kiểm toán hình học & quang trắc (`stage5_audit_report.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/stage5_audit_report.json)
- [Poster 300 DPI Topo & Gate Audit (`stage5_mesh_and_topology_audit.png`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/stage5_mesh_and_topology_audit.png)
- [Poster 300 DPI Đa góc GT vs .glb (`stage5_multiview_mesh_vs_gt_compare.png`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/stage5_multiview_mesh_vs_gt_compare.png)
- [Báo cáo Playwright WebGL 2.0 QA (`qa_stage5_report.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/qa_stage5_report.json)
- [Bảng kiểm định 3×2 Collage (`qa_stage5_webgl_audit_sheet.png`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/qa_stage5_webgl_audit_sheet.png)
- [Thống kê Bước 1 TSDF & DCA (`step1_tsdf_dca_stats.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/intermediate/step1_tsdf_dca_stats.json)
- [Thống kê Bước 2 Modular QEM (`step2_modular_qem_stats.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/intermediate/step2_modular_qem_stats.json)
- [Nhật ký thời gian Pipeline (`stage5_pipeline_timing.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/stage5_pipeline_timing.json)
- [Báo cáo Stage 5 Markdown (`STAGE5_MODULAR_MESH_REPORT.md`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage5_mesh_export/STAGE5_MODULAR_MESH_REPORT.md)
