# Báo Cáo Stage 4 — Phân Tách Đối Tượng 3D-First & Co-Mask (Lowpoly City)

- **Thời điểm tạo:** 2026-11-30 16:49:33 UTC
- **Thư mục đầu ra Stage 4:** `C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep`
- **Trạng thái tổng thể (Audit + WebGL 2.0 QA):** **PASS** (`msedge`, `1280×800`, cổng `8795`, đóng cổng sạch = `True`)

## 1. Bảng Tóm Tắt Chỉ Số Stage 4 (`3D-First` + `Co-Mask`)

| Hạng mục kiểm định | Giá trị đo được | Ghi chú kỹ thuật |
| :- | -: | :- |
| Tổng số Splats đầu vào (`total_splats`) | 242,015 | Tái sử dụng trực tiếp mô hình Stage 3 A1 V5_DCA SH2 |
| Tổng số đối tượng tách rời (`objects_separated`) | 205 | Tách hình học không phụ thuộc tên lớp cố định |
| Phân loại `base_support` | 1 | Mặt nền / cấu trúc đỡ chính đã nhận diện |
| Phân loại `grounded` | 181 | Đối tượng tựa trực tiếp lên mặt phẳng đỡ |
| Phân loại `elevated` | 23 | Đối tượng nổi / tách rời phía trên mặt phẳng đỡ |
| Độ nghiêng mặt phẳng nền (`plane_tilt_deg`) | 1.098° | Ước lượng RANSAC + PCA cục bộ theo trục `+Y` |
| Số lần tách bởi Co-Mask (`comask_splits`) | 5 | Tách cụm chạm nhau bằng đồng thuận mặt nạ đa góc |
| Độ tinh khiết chiếu 3D→2D (`purity_3d_to_2d`) | 56.41% | Tỷ lệ nhất quán nhãn 3D trên mặt nạ 2D đa góc |
| Bỏ phiếu Z-Buffer đa góc (`depth_voting`) | 50 góc | `242,015` splats, TB `28.23` phiếu/splat |
| Tổng thời gian chạy Stage 4 (`wall_s`) | 126.16s | Playwright QA `9.98s` |
| Cổng kiểm định tổng (`Audit & QA Gates`) | **PASS** | Audit=`True` · WebGL QA=`True` |

## 2. Phân Rã Thời Gian Thực Thi Tuần Tự (`stage4_pipeline_timing.json`)

| Bước thực thi | Trạng thái | Thời gian |
| :- | :-: | -: |
| Bước 1: `mod_s4_01_depth_and_voting.py` | completed | 88.88s |
| Bước 2: `mod_s4_02_3d_first_segmentation.py` | completed | 15.57s |
| Bước 3: `mod_s4_03_audit_and_posters.py` | completed | 8.08s |
| Bước 4: `mod_s4_04_build_s4_viewer.py` | completed | 2.68s |
| Bước 5: `mod_s4_05_playwright_qa.py` | completed | 10.94s |
| **Tổng thời gian Stage 4** | **PASS** | **126.16s** |

### Cổng Kiểm Định Hình Học (`stage4_audit_report.json`)

- [x] `splat_conservation_100pct`: `True`
- [x] `support_plane_aligned_lt_10deg`: `True`
- [x] `non_trivial_object_count`: `True`
- [x] `zero_giant_mask_leakage`: `True`
- [x] `all_splat_files_valid`: `True`
- [ ] `multiview_purity_gt_0_65`: `False`

## 3. Bảng Top-15 Đối Tượng Lớn Nhất Đã Phân Tách

| ID | Loại độ cao | Số đốm | Tỷ lệ % | Kích thước Y-up | Tệp `.splat` |
| -: | :-: | -: | -: | :- | :- |
| 0 | `base_support` | 123,159 | 50.89% | 0.711 × 0.181 × 0.707 m | `objects/splats/obj_000_base_support.splat` |
| 1 | `grounded` | 9,347 | 3.86% | 0.156 × 0.028 × 0.240 m | `objects/splats/obj_001.splat` |
| 2 | `grounded` | 6,098 | 2.52% | 0.075 × 0.046 × 0.066 m | `objects/splats/obj_002.splat` |
| 3 | `elevated` | 5,616 | 2.32% | 0.069 × 0.034 × 0.066 m | `objects/splats/obj_003.splat` |
| 4 | `grounded` | 5,238 | 2.16% | 0.105 × 0.077 × 0.094 m | `objects/splats/obj_004.splat` |
| 5 | `grounded` | 5,124 | 2.12% | 0.068 × 0.040 × 0.058 m | `objects/splats/obj_005.splat` |
| 6 | `grounded` | 4,638 | 1.92% | 0.091 × 0.060 × 0.065 m | `objects/splats/obj_006.splat` |
| 7 | `elevated` | 4,125 | 1.70% | 0.074 × 0.034 × 0.065 m | `objects/splats/obj_007.splat` |
| 8 | `elevated` | 4,044 | 1.67% | 0.046 × 0.023 × 0.050 m | `objects/splats/obj_008.splat` |
| 9 | `elevated` | 3,216 | 1.33% | 0.044 × 0.024 × 0.056 m | `objects/splats/obj_009.splat` |
| 10 | `grounded` | 3,147 | 1.30% | 0.064 × 0.028 × 0.074 m | `objects/splats/obj_010.splat` |
| 11 | `grounded` | 3,090 | 1.28% | 0.070 × 0.024 × 0.075 m | `objects/splats/obj_011.splat` |
| 12 | `elevated` | 2,887 | 1.19% | 0.042 × 0.018 × 0.035 m | `objects/splats/obj_012.splat` |
| 13 | `grounded` | 2,843 | 1.17% | 0.051 × 0.026 × 0.047 m | `objects/splats/obj_013.splat` |
| 14 | `elevated` | 2,807 | 1.16% | 0.031 × 0.026 × 0.051 m | `objects/splats/obj_014.splat` |

## 4. Kiểm Định Trình Xem WebGL 2.0 (`Playwright Edge` + `127.0.0.1`)

| Chỉ số QA WebGL 2.0 | Giá trị đo được | Ngưỡng đạt chuẩn |
| :- | -: | :-: |
| Trình duyệt / Độ phân giải | `msedge` (`1280×800`) | Headless ANGLE D3D11 |
| Live FPS (`requestAnimationFrame`) | 108.81 FPS | `> 0.0 FPS` |
| Mã lỗi WebGL (`glError`) | `0` | `0` |
| Độ rộng HUD bên (`hudWidth`) | 282.0 px | `<= 295.0 px` |
| Thanh công cụ trên bị xuống dòng (`topBarWrapped`) | `False` | `False` |
| HUD sạch không có placeholder | `True` | `True` |
| Sai khác pixel Explode (`0.65` vs `0.0`) | `19.797` | `> 1.0` |
| Sai khác pixel Hide Base (`topdown`) | `42.645` | `> 1.0` |
| Sai khác pixel Isolate Object #1 (`sh2` iso) | `15.571` | `> 1.0` |
| Lỗi Console / Page / Network >= 400 | `0 / 0 / 0` | `0 / 0 / 0` |
| Giải phóng cổng HTTP `127.0.0.1:8795` | `True` | `True` |

- **Chi tiết các cổng QA (`qa_stage4_report.json`):**
  - [x] `zero_console_errors`: `True`
  - [x] `zero_page_errors`: `True`
  - [x] `zero_failed_requests`: `True`
  - [x] `viewer_ready`: `True`
  - [x] `gl_error_zero`: `True`
  - [x] `fps_gt_zero`: `True`
  - [x] `hud_width_le_295`: `True`
  - [x] `top_bar_not_wrapped`: `True`
  - [x] `hud_no_placeholders`: `True`
  - [x] `all_6_screenshots_non_blank`: `True`
  - [x] `explode_diff_gt_1`: `True`
  - [x] `hide_base_diff_gt_1`: `True`
  - [x] `hide_base_visible_count_ok`: `True`
  - [x] `isolate_diff_gt_1`: `True`
  - [x] `audit_sheet_created`: `True`
  - [x] `port_released_after_shutdown`: `True`

## 5. Liên Kết Tệp Đầu Ra (`file:///`, dấu gạch chéo xuôi)

- [Trình xem WebGL 2.0 Phân tách Đối tượng Stage 4 (`lowpoly_city_stage4_objects_viewer.html`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/lowpoly_city_stage4_objects_viewer.html)
- [Bảng kiểm định Playwright 3×2 Collage (`qa_stage4_webgl_audit_sheet.png`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/qa_stage4_webgl_audit_sheet.png)
- [Bảng kê đối tượng (`objects_manifest.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/objects_manifest.json)
- [Báo cáo kiểm toán hình học (`stage4_audit_report.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/stage4_audit_report.json)
- [Nhật ký thời gian Pipeline (`stage4_pipeline_timing.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/stage4_pipeline_timing.json)
- [Báo cáo Playwright QA (`qa_stage4_report.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/qa_stage4_report.json)
- [Dữ liệu nhãn 3D `.npz` #1 (`city_segmented_splats.npz`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/city_segmented_splats.npz)
- [Dữ liệu nhãn 3D `.npz` #2 (`depth_summary.npz`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/depth_zbuf/depth_summary.npz)
- [Poster kiểm toán #1 (`segmentation_3d_audit.png`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/segmentation_3d_audit.png)
- [Poster kiểm toán #2 (`stage4_depth_and_comask_diagnostics.png`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/stage4_depth_and_comask_diagnostics.png)
- [Thống kê bỏ phiếu chiều sâu Z-Buffer (`depth_voting_stats.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/depth_zbuf/depth_voting_stats.json)
- [Ảnh QA `01_iso_sh2.png`](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/qa_screenshots/01_iso_sh2.png)
- [Ảnh QA `02_iso_obj_ids.png`](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/qa_screenshots/02_iso_obj_ids.png)
- [Ảnh QA `03_iso_exploded_ids.png`](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/qa_screenshots/03_iso_exploded_ids.png)
- [Ảnh QA `04_topdown_hide_base.png`](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/qa_screenshots/04_topdown_hide_base.png)
- [Ảnh QA `05_closeup_hybrid.png`](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/qa_screenshots/05_closeup_hybrid.png)
- [Ảnh QA `06_isolated_top_obj.png`](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/qa_screenshots/06_isolated_top_obj.png)
- [Báo cáo Stage 4 Markdown hiện tại (`STAGE4_3D_FIRST_REPORT.md`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage4_object_sep/STAGE4_3D_FIRST_REPORT.md)
