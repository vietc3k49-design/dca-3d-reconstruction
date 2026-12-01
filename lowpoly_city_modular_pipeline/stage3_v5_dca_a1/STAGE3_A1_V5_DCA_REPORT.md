# Báo Cáo Stage 3 A1 — Tối Ưu Hóa 3DGS Bằng Brush 800×800 + V5_DCA SH2 @1024px (Lowpoly City)

- **Thời điểm tạo:** 2026-11-30 16:12:15 UTC
- **Thư mục làm việc:** `C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1`
- **Trạng thái Playwright WebGL 2.0 QA:** **PASS** (`msedge`, `1280×800`, cổng `8794`, đóng cổng sạch = `True`)

## 1. Bảng Phân Tích Tốc Độ Thực Thi (So Sánh Với Old MVS 1,351.22s)

| Giai đoạn / Thành phần | Thời gian (s) | Ghi chú kỹ thuật | So với Old MVS (1,351.22s) |
| :- | -: | :- | -: |
| Stage 2 — COLMAP SfM + Stochastic DCA-BA | 37.00s | Đăng ký `50/56` góc, DCA-BA `0.554s` (`98` acc / `25` Q-rebuilds) | Bổ trợ thượng nguồn |
| Stage 3a — MVS + Visual Hull + FastSAM Init PC | 26.91s | `109,736` điểm thích ứng (`53,113` priority FastSAM, gain `1.25×`) | Khởi tạo thích ứng |
| Stage 3 A1a — Brush Init (`800×800`) | 158.44s | `3,500` bước Brush, `242,015` splats | Pha khởi đầu |
| Stage 3 A1b — `V5_DCA + ABPG-g + Bregman KL` (`SH2 @1024px`) | 598.44s | `6/30` nhóm chấp nhận, `Max KKT = 1.00e-08` | Pha tinh chỉnh chính |
| **Tổng Huấn Luyện Stage 3 A1 (Brush + V5_DCA)** | **756.88s** | Đỉnh VRAM `2767.8 MB`, dừng: `epsilon_converged` | **`1.79×` nhanh hơn (tiết kiệm `594.34s` / `44.0%`)** |
| **Tổng Toàn Pipeline (Stage 2 + Stage 3a + Stage 3 A1)** | **820.79s** | Đánh giá/Audit `37.73s` · Playwright QA `16.47s` | **`1.65×` nhanh hơn (tiết kiệm `530.43s` / `39.3%`)** |
| Mốc đối chứng — Old MVS Pipeline | 1351.22s | Mốc chuẩn trước khi áp dụng FastSAM + V5_DCA | `1.00×` (Baseline) |

## 2. Bảng So Sánh Chất Lượng A/B (`Brush 800×800` vs `+ V5_DCA SH2 @1024px`)

| Độ phân giải chấm | Tập góc đánh giá | Brush PSNR (dB) | V5_DCA PSNR (dB) | Δ PSNR | Brush SSIM | V5_DCA SSIM | Δ SSIM | Alpha-IoU / Tenengrad |
| :-: | :- | -: | -: | -: | -: | -: | -: | :-: |
| @1024px | All 50 (Toàn bộ 50 góc) | 35.914 | 36.473 | +0.559 dB | 0.9809 | 0.9835 | +0.0027 | 0.9971 -> 0.9975 |
| @1024px | Full 30 (30 góc toàn cảnh) | 37.557 | 37.596 | +0.039 dB | 0.9878 | 0.9887 | +0.0009 | 0.9966 -> 0.9968 |
| @1024px | Close-up 20 (20 góc cận đường phố) | 33.448 | 34.788 | +1.340 dB | 0.9705 | 0.9758 | +0.0053 | 0.9979 -> 0.9986 |
| @1024px | FastSAM Small-Obj (priority==255) | 30.061 | 30.700 | +0.639 dB | N/A | N/A | N/A | 86.3% -> 89.0% |
| @800px | All 50 (Toàn bộ 50 góc) | 35.726 | 35.623 | -0.103 dB | 0.9829 | 0.9840 | +0.0011 | 0.9969 -> 0.9966 |
| @800px | Full 30 (30 góc toàn cảnh) | N/A | N/A | N/A | N/A | N/A | N/A | N/A -> N/A |
| @800px | Close-up 20 (20 góc cận đường phố) | N/A | N/A | N/A | N/A | N/A | N/A | N/A -> N/A |
| @800px | FastSAM Small-Obj (priority==255) | N/A | N/A | N/A | N/A | N/A | N/A | N/A -> N/A |

## 3. Chỉ Số Tối Ưu KKT, Hình Học 3DGS & Kiểm Chứng Thượng Nguồn

### 3.1. Trạng thái hội tụ V5_DCA + ABPG-g + Bregman KL

| Chỉ số tối ưu | Giá trị đo được |
| :- | :- |
| `Max KKT residual` | `1.00e-08` |
| Nhóm cập nhật (`accepted / rejected / total`) | `6 / 4 / 30` |
| Khởi động lại thích ứng (`13D V5 RS / 24D ABPG-g SH`) | `0 / 0` |
| Điều kiện dừng | `epsilon_converged` |
| Đỉnh VRAM GPU | `2767.8 MB` |

### 3.2. Phân bố hình học Splats (`Brush 800×800` vs `+ V5_DCA SH2 @1024px`)

| Chỉ số hình học | Brush `800×800` | `+ V5_DCA SH2 @1024px` |
| :- | -: | -: |
| Số lượng Splats hoạt động (`n_splats`) | 242,015 | 242,015 |
| Trung vị độ mờ đục (`op_med`) | 0.0957 | 0.0962 |
| Khoảng tứ phân vị độ mờ (`op_p25` / `op_p75`) | 0.0475 / 0.2319 | 0.0477 / 0.2331 |
| Bán kính hình học trung vị (`rg_p50_mm`) | 0.709 mm | 0.710 mm |
| Trục lớn trung vị & P90 (`rmax_p50 / p90`) | 2.187 mm / 8.121 mm | 2.194 mm / 8.136 mm |
| Độ sắc nét biên Tenengrad (`vs GT`) | 83.5% | 88.9% |

### 3.3. Kiểm chứng đầu vào Stage 2 SfM & Stage 3a Init PC

- **Stage 2 SfM + DCA-BA:** Đăng ký `50/56` góc, sai số tiêu cự `0.1938%`, sai số góc quay trung bình `0.0742° -> 0.0479°`, sai số chiếu lại tập train `0.8784 px`, `4,580` điểm thưa, Sim(3) camera RMSE `0.751 mm`.
- **Stage 3a Adaptive Init PC:** Lọc Visual Hull `467,919 -> 450,069` điểm MVS + `4,580` điểm neo DCA → `109,736` điểm khởi tạo (`53,113` điểm vùng FastSAM ưu tiên cao, mật độ vượt `1.25×`, `alpha_leak = 0.3049%`, `fg_coverage = 91.00%`).

## 4. Tóm Tắt Kiểm Định Playwright WebGL 2.0 QA

| Trình xem | Live FPS | `glError` | HUD sạch | Canvas `std` | Kiểm tra tương tác / Camera |
| :- | -: | -: | :-: | :- | :- |
| `lowpoly_city_a1_before_vs_after_viewer.html` | 87.3 FPS (>= 30) | `0` | `True` | Iso `42.30` · Close-up `43.25` | `setSplit(0.25 vs 0.75)` diff = `1.52` (> 1.0) |
| `lowpoly_city_a1_v5_dca_50cams_viewer.html` | 107.2 FPS (>= 45) | `0` | `True` | 50 Cams Iso `42.91` · Top `46.13` | `setShowCams(true)` (`50` cameras) + Preset `top` |

- **Lỗi trình duyệt:** `console_errors = 0`, `page_errors = 0`, `failed_requests = 0`.
- **Cổng HTTP tạm (`127.0.0.1:8794`):** Đã giải phóng sạch sau khi kiểm định = `True`.
- **Danh sách kiểm tra QA:**
  - [x] `zero_console_errors`: `True`
  - [x] `zero_page_errors`: `True`
  - [x] `zero_failed_requests`: `True`
  - [x] `split_gl_error_zero`: `True`
  - [x] `single_gl_error_zero`: `True`
  - [x] `split_fps_ge_30`: `True`
  - [x] `single_fps_ge_45`: `True`
  - [x] `split_hud_no_dash`: `True`
  - [x] `single_hud_no_dash`: `True`
  - [x] `split_iso_non_blank_std_gt_8`: `True`
  - [x] `split_closeup_non_blank_std_gt_8`: `True`
  - [x] `split_interactive_diff_gt_1`: `True`
  - [x] `single_50cams_non_blank_std_gt_8`: `True`
  - [x] `single_top_non_blank_std_gt_8`: `True`
  - [x] `audit_sheet_created`: `True`
  - [x] `port_released_after_shutdown`: `True`

## 5. Liên Kết Tệp Đầu Ra (`file:///`)

- [Trình xem Split 50/50 (Brush 800px vs V5_DCA SH2 1024px)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1/lowpoly_city_a1_before_vs_after_viewer.html)
- [Trình xem Đơn V5_DCA SH2 + 50 Camera Frustums](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1/lowpoly_city_a1_v5_dca_50cams_viewer.html)
- [Bảng kiểm định Playwright 2×2 Collage](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1/qa_a1_webgl_audit_sheet.png)
- [Ảnh QA Split Iso](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1/qa_a1_split_iso.png)
- [Ảnh QA Split Street Close-up](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1/qa_a1_split_closeup.png)
- [Ảnh QA Single 50 Cams Iso](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1/qa_a1_single_50cams.png)
- [Ảnh QA Single 50 Cams Top-Down](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1/qa_a1_single_top.png)
- [Log huấn luyện V5_DCA (`v5_dca_train_log.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1/v5_dca_train_log.json)
- [Báo cáo định lượng A/B (`stage3_a1_audit_report.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1/stage3_a1_audit_report.json)
- [Báo cáo Playwright QA (`qa_a1_report.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1/qa_a1_report.json)
- [Tóm tắt Stage 2 SfM + DCA-BA (`stage2_summary.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage2_sfm/stage2_summary.json)
- [Báo cáo Stage 3a Init PC (`stage3a_audit_report.json`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3a_init_pc/stage3a_audit_report.json)
- [Báo cáo Markdown hiện tại (`STAGE3_A1_V5_DCA_REPORT.md`)](file:///C:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1/STAGE3_A1_V5_DCA_REPORT.md)
