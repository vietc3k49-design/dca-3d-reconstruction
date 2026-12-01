# Báo Cáo Kỹ Thuật Stage 2 (SfM + C++ DCA-BA) & Stage 3a (MVS + FastSAM Adaptive Init PC)

**Dự án:** `lowpoly_city_modular_pipeline`  
**Phạm vi kiểm định:** `stage2_sfm` & `stage3a_init_pc` (bao gồm kiểm thử trực quan và tự động WebGL 2.0 trên Microsoft Edge bằng Playwright).

---

## 1. Tóm tắt Stage 2: Blind COLMAP SfM + C++ Stochastic DCA-BA

- **Chế độ chạy:** Blind SfM hoàn toàn (`gt_anchors_used = 0`), thư mục cảnh sạch không chứa `transforms*.json` (`clean_scene_no_transforms_json = true`).
- **Tỷ lệ đăng ký camera:** **50 / 56** góc nhìn (`30` góc toàn cảnh + `20` góc cận cảnh); **6** góc không đăng ký được đều thuộc vòng rìa dưới `-12°` (`view_030` .. `view_035`, `tierD_rim_full_el-12`).
- **Độ chính xác nội tham số & tư thế camera (`stage2_summary.json` / `stage3a_audit_report.json`):**
  - Tiêu cự ước lượng: `fx_est = 1850.52 px`, `fy_est = 1850.22 px` so với `fx_gt = 1854.12 px` → **sai số tiêu cự = 0.1938%** (đạt ngưỡng `< 1.5%`).
  - Sai số góc quay trung bình: giảm từ **`0.0742°`** (trước DCA-BA) xuống **`0.0479°`** (sau C++ DCA-BA; `max = 0.1557°`, `median = 0.0447°`).
  - Sai số tâm camera (RMSE): giảm từ **`21.494`** (`0.1572%` bán kính quỹ đạo `13670.45`) xuống **`14.373`** (`0.1051%` bán kính quỹ đạo; quy đổi Sim3 = `0.751 mm`).
  - Sai số tái chiếu (reprojection mean): tập train giảm từ `0.9283 px` → **`0.8784 px`**; tập test là `0.9986 px` → `1.3507 px`; chi phí Cauchy train giảm từ `10843.64` → `10215.32`.
  - **Đám mây điểm thưa:** `4,580` điểm 3D (`23,639` quan sát); bộ giải C++ DCA-BA hội tụ trong **`0.515s`** (`98` bước chấp nhận, `0` từ chối, `25` lần tái dựng/phân rã `Q`).

---

## 2. Tóm tắt Stage 3a: MVS Fusion + FastSAM Adaptive Point Cloud (A/B)

- **Lọc MVS thô & Visual Hull:** `467,919` điểm MVS thô (`mvs_raw_fused.ply`) → sau lọc Visual Hull còn `450,069` điểm (loại `17,850` điểm nhiễu nền, tỷ lệ `3.815%`), phân bổ theo tầng thô: `T0 = 114,440`, `T1 = 57,185`, `T2 = 278,444`.
- **So sánh A/B cùng ngân sách điểm (`~109.7k` điểm, giữ nguyên `4,580` điểm neo DCA-BA):**

| Chỉ số (`stage3a_audit_report.json`) | FastSAM Adaptive Init PC | Uniform Baseline (Same N) | Ghi chú |
| :--- | :---: | :---: | :--- |
| Tổng số điểm (`total_points`) | **109,736** (`105,156` MVS + `4,580` DCA) | **109,495** (`104,915` MVS + `4,580` DCA) | Chênh lệch ngân sách `0.22%` |
| Phân bổ tầng ưu tiên | `T0=15,553` / `T1=12,817` / `T2=81,366` | Đồng nhất `v_unif=0.002737` | `v_fine=0.002403`, `v_mid=0.003484`, `v_coarse=0.004205` (`1.75×`) |
| Điểm vùng ưu tiên cao (`high_priority_pts`) | **53,113** | **42,491** | **Tăng `1.25×`** cho vật thể nhỏ |
| Điểm vùng nền (`base_region_pts`) | 39,607 | 51,181 | Giảm mật độ nền có chủ đích |
| Khoảng cách láng giềng `NN p50` (High-Pri vs Base) | **`0.001588`** vs `0.001923` (`1.2107×`) | `0.001779` vs `0.001885` | Tỷ lệ mật độ diện tích T2/T0 đo được **`2.964×`** (lý thuyết `3.062×`) |
| Rò rỉ nền (`alpha_leak_pct`) | **`0.3049%`** | `0.3466%` | Đều `< 1%`, sạch biên |
| Độ phủ tiền cảnh `FG Coverage` (All 56 / Full 36 / Close-up 20) | `91.001%` / `93.865%` / `88.996%` | **`92.546%`** / `94.146%` / `91.426%` | Adaptive thấp hơn `-1.545%` (cảnh báo dự kiến do nới nền) |
| Projected PSNR (`384×384`, `2px` splat) | `17.977 dB` (`MAE=15.998`) | `18.143 dB` (`MAE=15.535`) | Đánh đổi nhẹ ở bề mặt phẳng |
| Tài nguyên thực thi Stage 3a | `26.908s`, Peak VRAM **`280.43 MB`** | — | An toàn tuyệt đối trên RTX 3050 6GB |

---

## 3. Đánh giá trực quan (Visual Critique)

Dựa trên kiểm tra trực tiếp `audit_stage2_sfm_dca.png`, `audit_stage3a_init_pc_ab.png` và 4 ảnh chụp từ trình xem WebGL 2.0 (`qa_pc_viewer_rgb.png`, `qa_pc_viewer_priority.png`, `qa_pc_viewer_closeup.png`, `qa_pc_viewer_uniform_vs_sparse.png`):

1. **Xe cộ & chi tiết nhỏ (Cars & props):** Rất tốt. Trong bản đồ tầng ưu tiên (`qa_pc_viewer_priority.png` & cột `[4]` của `audit_stage3a_init_pc_ab.png`), các xe taxi vàng, xe con đỏ/xanh, cụm cây công viên và biển hiệu đều nằm trọn trong tầng `T2` (màu vàng kim), lên khối và màu sắc sắc nét ngay cả ở góc nhìn `Close-up Deck` (`qa_pc_viewer_closeup.png`).
2. **Tòa nhà (Buildings):** Hình học tổng thể các khối nhà, cửa sổ, mái cam/xanh/trắng và viền mái bảo toàn chính xác. Tuy nhiên, khi zoom gần (`view_037`, `view_055`, `qa_pc_viewer_closeup.png`), các mảng tường phẳng lớn ít chi tiết có hạt điểm hơi thưa/rỗ nhẹ do bị xếp vào vùng chuyển tiếp/nền.
3. **Đường phố & bãi cỏ (Streets & park lawn):** Mặt đường nhựa tối và thảm cỏ phẳng thuộc tầng `T0 Base Surface` (`v_coarse = 0.004205`), nhìn rõ độ thưa hơn bản Uniform ở góc `Close-up Deck` và `view_042`/`view_052`. Đây là lý do chính khiến `FG Coverage` tổng thể của Adaptive (`91.001%`) thấp hơn Uniform (`92.546%`) khoảng `1.545%`.
4. **Đám mây lơ lửng (Clouds):** Các đám mây trắng phía trên đảo (`view_052`, `qa_pc_viewer_rgb.png`) vẫn còn lỗ rỗ giữa các cụm điểm ở mặt dưới/sườn mây vì vật liệu trắng phẳng ít feature MVS và ít góc nhìn từ dưới lên.
5. **Viền đảo & mặt dưới (Rim & underside coverage):** Vòng cây xanh trên rìa đảo phủ dày, nhưng dải đất nâu thành đảo và phần đáy đảo (`view_000`, `view_008`, `qa_pc_viewer_rgb.png`) có nhiều khoảng trống thưa điểm.

---

## 4. Ghi chú minh bạch về 6 góc `-12°` Tier D chưa đăng ký

- **Hiện trạng:** Cả 6 góc không đăng ký được (`view_030` đến `view_035`: `tierD_rim_full_el-12_az030..az330`) đều là các góc nhìn từ độ cao âm `-12°` hướng lên phần đáy và rìa nâu tối của đảo.
- **Nguyên nhân:** Bề mặt phần đáy đảo low-poly khá đồng nhất màu nâu tối với rất ít điểm đặc trưng SIFT ổn định, đồng thời góc thị sai chênh lệch lớn so với 50 góc nhìn từ phía trên (`el >= 0°`), khiến bộ ghép SIFT của COLMAP không đủ liên kết hình học đáng tin cậy để đăng ký 6 góc này.
- **Hướng cải thiện tùy chọn trong tương lai:** Nếu yêu cầu tái tạo mặt đáy đảo kín hoàn toàn ở góc nhìn ngẩng, có thể bổ sung bước trích xuất/ghép đặc trưng học sâu **`ALIKED + LightGlue`** để kết nối 6 góc Tier D `-12°` vào đồ thị SfM trước khi chạy DCA-BA và MVS. Tuy nhiên, cho mục tiêu quan sát thành phố trên mặt đảo (`50/56` góc = `89.3%`, sai số quay `0.048°`), bộ pose hiện tại đã cực kỳ ổn định.

---

## 5. Kết quả kiểm thử Playwright Microsoft Edge WebGL 2.0 (`qa_viewer_report.json`)

- **Trình duyệt & cấu hình:** Microsoft Edge headless (`--use-gl=angle --use-angle=swiftshader --enable-webgl --ignore-gpu-blocklist`), viewport `1400×900`, phục vụ qua HTTP nội bộ `http://127.0.0.1:8792/lowpoly_city_init_pc_viewer.html`.
- **Lỗi trình duyệt / WebGL / mạng:** `0` console error, `0` pageerror, `0` requestfailed, `0` HTTP `>= 400`, và **`gl_error = 0` trên toàn bộ 11/11 bước kiểm tra** (chỉ có cảnh báo hiệu năng nội bộ `GPU stall due to ReadPixels` từ Chromium SwiftShader khi chụp ảnh màn hình).
- **Kiểm tra độ phủ render canvas (loại trừ HUD) & số điểm theo chế độ:**
  - `adaptive_rgb` (`iso`, bật 50 camera frustums): `109,736` điểm, độ phủ không phải nền **`17.71%`** (`qa_pc_viewer_rgb.png`).
  - `priority_tiers` (`iso`): `109,736` điểm, độ phủ **`19.47%`** (`qa_pc_viewer_priority.png`).
  - `adaptive_rgb` (`closeup` / `street` / `top`): `109,736` điểm, độ phủ lần lượt **`34.63%`** (`qa_pc_viewer_closeup.png`), **`26.45%`**, **`19.40%`**.
  - `uniform_rgb` vs `sparse_dca` (`iso`): `109,495` điểm (`18.87%`) vs `4,580` điểm (`2.84%`) (`qa_pc_viewer_uniform_vs_sparse.png`).
  - Các điều khiển tương tác (`camToggleChk`, `bgToggleBtn`, `setPointSize(4.5)`) đều hoạt động chuẩn xác với `gl_error = 0`.
- **Giải phóng tài nguyên:** Cổng `8792` đã đóng hoàn toàn sau khối `try ... finally` (`port_open_after_shutdown = false`), VRAM GPU trước và sau kiểm thử đều là **`0 MiB, 0 %`**.

---

## 6. Mức độ sẵn sàng cho Stage 3b (3DGS Refinement)

**KẾT LUẬN: SẴN SÀNG CHUYỂN SANG STAGE 3b.**
- Tập dữ liệu Stage 2 (`clean_colmap_scene` sạch, không `transforms*.json`) đạt độ chính xác pose rất cao (`rot_mean = 0.0479°`, `focal_error = 0.1938%`), vượt xa yêu cầu hội tụ cho 3D Gaussian Splatting.
- Point cloud khởi tạo `init_point_cloud.ply` (`109,736` điểm) có độ sạch biên cao (`alpha_leak = 0.3049%`) và đã dồn sẵn mật độ `1.25×` cho xe cộ, cây cối và chi tiết nhỏ — giúp quá trình densification/splitting của 3DGS ở Stage 3b nhanh chóng lấp kín các mảng phẳng (mặt đường, tường nhà, đám mây) trong khi vẫn bảo toàn độ sắc nét chi tiết nhỏ trên giới hạn 6 GB VRAM.
