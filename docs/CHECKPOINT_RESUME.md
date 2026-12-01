# BỘ NHỚ DỰ ÁN & TIẾN ĐỘ TỔNG HỢP (`CHECKPOINT_RESUME.md`)
**Cập nhật lần cuối:** 2026-11-30 15:23 (+07:00)  
**Workspace:** `c:\doan\colmap_sift`  
**Thư mục đầu ra riêng (An toàn 100%):** `c:\doan\colmap_sift\stage1_ryzen5_output\` & `c:\doan\colmap_sift\sketchfab_capture\` *(430/430 file gốc trong `CPP_Stochastic_DCA\` nguyên vẹn theo `SHA256.json`)*

---

## 1. Cấu Hình Máy, Công Cụ & Quy Tắc Quan Trọng Cần Nhớ Sau Khi `/compact`

- **Phần cứng:**
  - **CPU:** AMD Ryzen 5 7640HS (Zen 4 / `znver4`, 6 nhân / 12 luồng, hỗ trợ AVX2 + AVX-512).
  - **RAM:** 16 GB DDR5-5600 (~3.5 GB trống $\implies$ **luôn chạy tuần tự từng tiến trình nặng**, không chạy song song nhiều tiến trình tốn RAM).
  - **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop (`sm_86`, 6 GB VRAM, 30W TGP, CUDA Driver 13.3).
- **Đường dẫn công cụ trên máy:**
  - **Python chính (có CUDA):** `C:\Users\viet cong\AppData\Local\Programs\Python\Python311\python.exe` *(đã có `numpy`, `scipy`, `cv2`, `matplotlib`, `PIL`, `trimesh 5.2.2`, `skimage`, `torch 2.5.1+cu121`; chưa cài `pycolmap`, `numba`, `nvcc`, `cl.exe`)*.
  - **C++ Compiler:** `D:\w64devkit\bin\g++.exe` (GCC 16.2.0). *Lưu ý quan trọng:* Mặc định `w64devkit` dùng `msvcrt` bị nghẽn `fyl2x` cho `log1p()`; đã khắc phục bằng cách link import 6 hàm toán học sang `api-ms-win-crt-math-l1-1-0.dll` (nhanh hơn 1.55×–1.66×).
  - **Bộ giải Giai đoạn 1b đã tối ưu cho Ryzen 5:** `c:\doan\colmap_sift\stage1_ryzen5_output\stochastic_dca_ryzen5.exe`
  - **COLMAP 4.2.1 CLI:** `C:\doan\tools\colmap\bin\colmap.exe`
  - **Brush 3DGS CLI:** `C:\doan\tools\brush\brush_app.exe`
- **Quy tắc làm việc & Kỹ thuật đã rút kinh nghiệm:**
  1. **Không lạm dụng Subagent cho việc nhỏ:** Các tác vụ gọn (viết script nhanh, đóng gói HTML, kiểm tra file, chạy lệnh ngắn) **tự thực hiện trực tiếp luôn** để phản hồi tức thì, không chờ subagent khởi động.
  2. **Chuẩn Shader WebGL 2.0 (`#version 300 es`) trên trình duyệt Edge (ANGLE D3D11):**
     - Luôn khai báo đủ **cả 2 dòng** `precision highp float;` và `precision highp int;` ở **cả Vertex lẫn Fragment Shader**.
     - Tuyệt đối **không dùng `bitfieldExtract`** (chỉ có ở ES 3.10); dùng texture `RGBA8` (`UNSIGNED_BYTE`) chuẩn.
     - Khi nén ma trận hiệp phương sai 3D sang `FP16` cho các đốm micro-splat siêu nhỏ (`< 1 mm`), **luôn dùng `cov_scale = min(1048576.0, 32000.0 / max_abs_cov)`** (thay vì `256.0`) để bảo toàn trọn vẹn 11-bit mantissa, kèm đóng gói đủ `SH1 + SH2`.
     - Giao diện HUD gọn (`width <= 300px`, thanh nút trên cùng `flex-wrap: nowrap`) để không che vật thể 3D.
  3. **Tăng tốc `COLMAP 4.2.1` bằng CUDA GPU & 2 Cấu hình `Brush 3DGS` (Nhanh vs Trần Độ Nét):**
     - Bản `colmap.exe` trên máy hỗ trợ **CUDA** (`--FeatureExtraction.use_gpu 1`, `--FeatureMatching.use_gpu 1`) $\implies$ luôn bật GPU để rút ngắn trích xuất SIFT & `exhaustive_matcher` nhanh gấp **10×–25×** so với CPU.
     - Khi chạy `brush_app.exe <DIR>` từ kết quả `COLMAP + DCA-BA` (`sparse\0\`), **tuyệt đối không để file `transforms*.json` nằm ở gốc `<DIR>`** (cất vào `<DIR>\gt_eval\`), luôn trỏ vào `clean_colmap_scene\` chỉ chứa `images\` + `sparse\0\`.
     - *Cấu hình Nhanh Gọn (~6 phút):* `Zoom 1.6×` (`1536×1536`), `--sh-degree 1 --max-splats 190000 --total-steps 3600 --match-alpha-weight 0.25` (giảm `-63%` dung lượng `.ply`).
     - *Cấu hình Đạt Trần Độ Nét Chuẩn Xe Ủi (`Zoom-Max 2.0×`, `+4.77 dB` PSNR):* `Zoom 2.0×` (`1920×1920`), `COLMAP SIFT --SiftExtraction.first_octave 0 --SiftExtraction.max_num_features 12288 --SiftExtraction.peak_threshold 0.0035`, và `Brush --max-resolution 1920 --sh-degree 3 --max-splats 380000 --total-steps 11000 --growth-stop-iter 7500 --refine-every 90 --growth-grad-threshold 0.0000065 --growth-select-fraction 0.28 --lr-mean-end 6e-7 --lr-scale-end 3e-3 --match-alpha-weight 0.25` (VRAM đỉnh chỉ `2.62 / 6.0 GB`).
     - Khi chạy `brush_app.exe --with-viewer` xem live trên laptop GPU kép (AMD 760M + RTX 3050), **luôn đặt `WGPU_BACKEND=vulkan`** (backend mặc định `dx12` gây crash `0xC0000005` sau ~14s).
     - Trong `COLMAP mapper` tăng tốc (`opt20`), không cắt `ba_global_max_num_iterations` quá thấp (`15` gây trôi tiêu cự `5.7%`); luôn đặt `ba_local_max_num_iterations=12, ba_global_max_num_iterations=35, ba_global_frames_ratio=1.35` để tiêu cự `fx` hội tụ `< 1.1%` chỉ trong `~6.3s` trước khi đưa sang `stochastic_dca_ryzen5.exe --full-reuse --no-warmup`.
     - **Mở khóa tốc độ Giai đoạn 1a (`COLMAP 4.2.1`):** Luôn đặt `--Mapper.ba_min_num_residuals_for_cpu_multi_threading 2000` (mặc định `50000` ép Ceres BA chạy **1 luồng** trên cảnh 36 ảnh!); dùng ROI-Crop xám 1 kênh **`.pgm`** (`-37.48%` pixel nền, giảm `3×` dung lượng đĩa) + cộng bù `(+x0, +y0)` trực tiếp trong SQLite `database.db` (`~13–54 ms`) + đọc thẳng `.bin` (`~15–23 ms` thay cho TXT converter). Trên cảnh đa cự ly, **giữ `guided_matching=1`, `num_octaves=4`, `max_num_orientations=2`** (tắt sẽ giảm đôi inlier `~160 -> ~77/cặp` gây rớt góc incremental). Lưu ý `global_mapper` trong bản COLMAP cài trên máy dùng Ceres CPU không có CUDA/cuDSS (`~7.0–7.5s` vs incremental 12 luồng `~2.49s`).
     - Khi trích xuất `.glb` trên RTX 3050 6GB VRAM, dùng `cuBLAS torch.bmm` với `tile=24, chunk=512` (tránh `einsum` với `tile=48, chunk=1024` làm tràn VRAM sang RAM PCIe), rút thời gian xuất `.glb` từ `67.3s` xuống `28.8s` (`2.34×`).
  4. **Chụp tự động mô hình 3D từ Sketchfab (`sketchfab_capture\capture_sketchfab.py`):**
     - Luôn dùng `--auto-fullbody --alpha-matte --headless` để tự động hạ tâm `target_z` & lùi `radius` lấy trọn 100% toàn thân (không bị cụt chân/đế bàn) và tách kênh trong suốt `RGBA` sạch tuyệt đối qua cặp nền Đen/Trắng tắt bóng sàn & tắt vignette.

---

## 2. Tổng Hợp Tiến Độ Các Hạng Mục Đã Hoàn Thành (100% ✅)

### Hạng mục 1 — Hoàn thành Giai đoạn 1 (Bài báo 1: SfM + C++ DCA-inspired BA trên CPU) ✅
- Biên dịch `stochastic_dca_ryzen5.exe`, vượt qua `8/8` bài `--self-test` (`grad=2.62e-16`, `Schur=6.73e-16`), khớp `20/20` lượt chạy 5-seed với dữ liệu lưu trữ Ryzen 9 của thầy (`R <= 3.33e-16`, `anchor drift = 0.0`).
- Tốc độ đơn luồng trên `DamagedHelmet` (36 cam, 3.827 điểm): `cpp_full` đạt **`0.381s`** (0 neo) / **`0.377s`** (8 neo) — nhanh gấp **`11.1×`** SciPy DCA và **`~10.4×`** Ceres Cauchy ước lượng trên cùng máy; giảm sai số tâm camera **`-47.3%`** (`0.878 → 0.462 mm`).
- Chạy trọn vẹn đầu-cuối GĐ1a + 1b trên **47 ảnh chụp thật `Middlebury templeRing`**: ghép đủ `47/47` ảnh, `7.658` điểm 3D, giảm sai số tâm camera **`-34.3%`** (`1.474 → 0.968 mm`) chỉ trong `1.05s`.
- Đã xuất đủ chuẩn `sparse\0\` + `.ply` + `.csv` + biểu đồ 300 DPI + `visuals\viewer_3d.html`.

### Hạng mục 2 — Phân tích liên kết Lý thuyết & Cả 3 Bài báo của Thầy ✅
- Đã đọc và tổng hợp mạch nối khép kín giữa:
  1. `dinh_ly_tinh_xac_dinh.pdf` (vai trò mốc tham chiếu hình học / ArUco khóa tỷ lệ mét thật & khử suy biến),
  2. `DCA-Inspired_Bundle_Adjustment...pdf` (Giai đoạn 1b: tối ưu khung camera & điểm 3D thưa trên CPU),
  3. `DCA_Inspired_Block_Quadratic_Optimization_for_Gaussian_Splatting...pdf` (Giai đoạn 2: tối ưu khối bậc hai `GPU-QP2` các đốm 3DGS trên GPU).

### Hạng mục 3 — Thực nghiệm Pipeline Đầu-Cuối Mù Góc Chụp & Hiển thị 3DGS Trực tiếp (`LEGO Bulldozer`) ✅
- Thư mục: `stage1_ryzen5_output\lego_360_demo\` & `stage1_ryzen5_output\lego_3dgs_direct\`
- **Đầu vào mù:** 60 ảnh `800×800` góc cầu ngẫu nhiên (`Δθ = 12.8°..123.1°`), không nạp góc máy hay tiêu cự.
- **Giai đoạn 1 (`COLMAP` + `stochastic_dca_ryzen5.exe`):** Ghép `60/60` ảnh, sai số tiêu cự `0.87%`; C++ DCA-BA giải trong **`0.844s`**, giảm sai số góc xoay về **`0.1086°`** (Max giảm **`-37.8%`**), sai số tâm camera giảm **`-21.5%`**.
- **Giai đoạn 2 (`brush_app.exe` 15.000 bước — Hiển thị đốm 3DGS trực tiếp không ép `.glb`):**
  - Sinh **`72.828` đốm Gaussian hoạt động** (`SH bậc 3`), chấm trên **6 góc kiểm thử độc lập chưa từng học**:
  - Đạt **`33.49 dB PSNR`** trung bình (đỉnh **`35.99 dB`**), **`0.9690 SSIM`**, sai số màu trung bình chỉ **`1.70 / 255`** mức màu, chạy thực tế **`79 – 141 FPS`** trên trình duyệt Edge!
- **Các trình xem HTML đã hoàn thiện:**
  - Xem đốm 3DGS trực tiếp: `stage1_ryzen5_output\lego_3dgs_direct\lego_3dgs_splat_viewer.html`
  - Xem tiến hóa 3 chặng (`COLMAP+SIFT` ➔ `Bài báo 1` ➔ `Bài báo 2` + `Split-Screen 3D`): `stage1_ryzen5_output\lego_3dgs_direct\lego_3stage_pipeline_viewer.html`
  - Xem 60 ảnh 2D đầu vào gốc + kéo rèm 50/50: `stage1_ryzen5_output\lego_3dgs_direct\lego_original_input_samples.html`

---

## 3. Điểm Đang Chờ Triển Khai Tiếp Ngay Sau Khi `/compact` (Giai Đoạn Thử Nghiệm Dữ Liệu Mới 2K)

- **Thư mục chuẩn bị sẵn (CHƯA chạy pipeline):** `c:\doan\colmap_sift\stage1_ryzen5_output\input_glb_candidates\`
- **2 file vật mẫu `.glb` gốc chuẩn `2048 × 2048` PBR đã tải & vượt qua kiểm định 5/5 tiêu chuẩn SIFT:**
  1. **`MaterialsVariantsShoe.glb` (`7.83 MB`):** Giày thể thao vải dệt & đế cao su nhám (`Roughness = 0.78`), `22.700` mặt, `1.199–3.541` điểm SIFT/góc ở 2K; khi đưa camera tiến sát `6×`, số chi tiết SIFT vùng dây giày tăng **`16.5×`** (`58 → 958`).
  2. **`DamagedHelmet.glb` (`3.77 MB`):** Chiếc mũ bảo hiểm gốc trong 2 bài báo của thầy, `15.452` mặt, `3.001–6.450` điểm SIFT/góc ở 2K; khi tiến sát `6×`, chi tiết SIFT tăng **`8.8×`** (`131 → 1.148`).
- **Trình xem duyệt mẫu `.glb` gốc:** `c:\doan\colmap_sift\stage1_ryzen5_output\input_glb_candidates\inspect_original_glb_input.html`
- **Công cụ render ảnh chụp ảo PyTorch GPU đã viết sẵn:** `input_glb_candidates\_test_render.py` & `run_audit.py` — sẵn sàng dùng ngay để chụp bộ ảnh mới (ví dụ: **so sánh chụp ít ảnh `12–15` tấm / hoặc chụp toàn cảnh kết hợp chụp dí sát Zoom cận cảnh 2K** rồi đưa qua `COLMAP` $\rightarrow$ `stochastic_dca_ryzen5.exe` $\rightarrow$ `3DGS`!).


---

## 4. Hạng Mục 4 — Chứng Minh Thực Nghiệm Giả Thuyết Của Thầy: Zoom Mở Rộng Lưới Thuật Toán (`800×800` → `1600×1600`) Trên Cùng 60 Ảnh `LEGO` ✅
- Thư mục: `c:\doan\colmap_sift\stage1_ryzen5_output\lego_zoom_algo_test\` *(lưu ý kỹ thuật quan trọng: khi chạy `brush_app.exe`, luôn trỏ vào thư mục con `clean_colmap_scene\` chỉ chứa `images\` + `sparse\0\` để tránh `brush_app` quét nhầm `stage1a_sparse\`)*.
- **Kết quả đột phá (cùng 60 ảnh gốc `800×800`):**
  - Giai đoạn 1 (`COLMAP` + `stochastic_dca_ryzen5.exe`): điểm 3D sạch tăng **`+18.1%`** (`9.564 → 11.299`), hội tụ trong `1.76s`.
  - Giai đoạn 2 (`brush_app.exe` ở `--max-resolution 1600`, `--growth-grad-threshold 0.000014`): số đốm hoạt động bung từ `72.828` lên **`258.157` đốm (`×3.54`)**, riêng lòng gầu xúc từ `11.404 → 40.102` đốm, bán kính đốm giảm **`-27.4%`**.
  - Chấm công bằng ngược về 6 ảnh gốc `800×800` độc lập: **PSNR vọt từ `33.49 dB → 34.91 dB (+1.42 dB)`** (góc nhìn thẳng lòng gầu `r_020` tăng **`+2.85 dB`** lên `36.19 dB`; đỉnh `r_040` đạt **`37.74 dB`**), độ nét biên cao tần Tenengrad tăng **`+48.3%`**!
  - Trình xem Split-Screen 50/50 trực tiếp: `stage1_ryzen5_output\lego_zoom_algo_test\lego_zoom_vs_baseline_viewer.html` & Poster: `lego_zoom_vs_baseline_poster.png`.


---

## 5. Hạng Mục 5 — Tự Động Chụp Đa Góc / Đa Phân Giải Từ Link Sketchfab & Tái Tạo Toàn Thân (`Eastern Female Swordsman`) ✅
- **Công cụ chụp tự động (`Playwright` + `Sketchfab Viewer API`):** `c:\doan\colmap_sift\sketchfab_capture\capture_sketchfab.py` & `export_colmap_priors.py`
  - Hỗ trợ mở bất kỳ link Sketchfab nào, ẩn sạch 100% giao diện & nhãn chú thích (`1, 2, 3, 4`), xoay quỹ đạo cầu `orbit` hoặc kéo chuột `drag`, xuất đa độ phân giải kèm `--auto-fullbody` (tự động căn trọn 100% từ gấu váy/hài nhân vật & 4 chân bàn lên tới ngọn hoa mai) và `--alpha-matte` (chụp cặp nền Đen/Trắng tách kênh trong suốt `RGBA` sạch tuyệt đối).
- **Bản 1 (144 ảnh `1280×720` RGB cận thân trên):** `stage1_ryzen5_output\eastern_swordsman_demo\`
  - Ghép mù `144/144` ảnh (sai số tiêu cự `0.286%`), C++ DCA-BA giải trong `9.05s` (`0.0436°`), `46.660` đốm tiền cảnh chạy `144 FPS`.
- **Bản 2 Toàn Thân Siêu Tốc (36 ảnh `960×960` RGBA toàn thân):** `stage1_ryzen5_output\eastern_swordsman_fullbody_fast\`
  - **Giai đoạn 1 (`COLMAP 4.2.1` CUDA + `stochastic_dca_ryzen5.exe`):** Ghép mù `36/36` ảnh trong `21.3s` (sai số tiêu cự `0.60%`); C++ DCA-BA giải trong **`0.279s`** (`-7.29%` hàm chi phí Cauchy, sai số góc quay **`0.1083°`**).
  - **Giai đoạn 2 (`brush_app.exe` có `--match-alpha-weight 0.25`):** Sinh **`184.099` đốm Gaussian toàn thân hoạt động**, đạt **`36.92 dB PSNR`** (vượt mốc `33.49 dB` của Lego), chạy **`144 FPS`** trên trình duyệt!
  - **Các trình xem & mô hình đã đóng gói 100% Offline:**
    - Xem đốm 3DGS toàn thân trực tiếp: `stage1_ryzen5_output\eastern_swordsman_fullbody_fast\eastern_swordsman_fullbody_3dgs_viewer.html`
    - Xem lưới `.glb` toàn thân (`386.406` mặt): `stage1_ryzen5_output\eastern_swordsman_fullbody_fast\eastern_swordsman_fullbody_glb_viewer.html` (`eastern_swordsman_fullbody.glb`)
- **Bản 3 Nâng Cấp Toàn Diện (`Zoom 1536×1536` + `COLMAP opt20` + `DCA-BA --full-reuse` + `Brush SH1` + `cuBLAS .glb` + Thanh Kéo So Sánh Trước/Sau):** `stage1_ryzen5_output\eastern_swordsman_fullbody_zoom_opt\`
  - Chạy trên cùng 36 ảnh đầu vào `960×960` RGBA mở rộng lên `1536×1536` (`+156%` mật độ pixel): SIFT 3D sạch tăng **`+70.42%`** (`2.552 → 4.349` điểm) trong `17.65s`; `stochastic_dca_ryzen5.exe --full-reuse` giải trong **`0.367s`** (`79/106` bước tái sử dụng Cholesky, sai số xoay `0.115°`); `Brush SH1` giảm dung lượng `.ply` **`-63%`** (`47.2 → 17.5 MB`), thu nhỏ bán kính đốm **`-8.83%`** (`6.90 → 6.29 mm`), tăng độ nét biên Tenengrad **`+3.27%`** so với Lanczos, đạt **`39.81 dB` PSNR (`0.9913 SSIM`)**; xuất `.glb` qua `cuBLAS torch.bmm` chỉ mất **`28.83s`** (nhanh gấp **`2.34×`**), tổng thời gian tái tạo **`359.5s`** (nhanh hơn cả bản `960×960` `377.0s` dù chạy trên lưới Zoom gấp `2.56×` điểm ảnh!).
  - Trình xem 3DGS có **Thanh Kéo Rèm 50/50 Trước/Sau Nâng Cấp** (`104 FPS`): `stage1_ryzen5_output\eastern_swordsman_fullbody_zoom_opt\eastern_swordsman_before_vs_after_viewer.html` + `.splat` đơn: `eastern_swordsman_zoom_opt_3dgs_viewer.html` + `.glb` viewer: `eastern_swordsman_zoom_opt_glb_viewer.html`.
- **Bản 4 Đạt Trần Độ Nét Chuẩn Xe Ủi (`Zoom-Max 2.0×: 960×960 → 1920×1920` + `SIFT first_octave=0` + `DCA-BA` + `Brush 11.000 bước SH3 380k đốm`):** `stage1_ryzen5_output\eastern_swordsman_fullbody_zoom_max\`
  - Trên đúng 36 ảnh `960×960` RGBA gốc: Stage 0 Upscale `2.0×` (`10.46s`, `53.19 dB` roundtrip) + Stage 1a COLMAP CUDA `first_octave=0` (`39.31s`, `36/36` góc, `3.902` điểm 3D sạch `+52.9%`) + Stage 1b `stochastic_dca_ryzen5.exe --full-reuse` (**`0.290s`**, sai số xoay **`0.089°`**, sai số chiếu lại tương đương `960px` giảm xuống **`0.796 px` = `-38.3%`**).
  - Stage 2 `Brush 3DGS` (`1.486,45s` = `24,77 phút`, VRAM đỉnh chỉ `2,62 GB`): nhân đôi số đốm hoạt động (**`+104,1%`**: `172.695 → 352.419`), thu nhỏ bán kính đốm trung vị **`-29,54%`** (`6,90 → 4,86 mm`, `P90` giảm **`-37,83%`**), đẩy **PSNR trên ảnh gốc `960×960` tăng vọt `+4,77 dB` (`41,11 → 45,88 dB`, BBox `37,30 → 42,07 dB`, `SSIM 0,9977`)**, độ nét `Tenengrad` vượt `Linear 2×` **`+39,37%`** / vượt `Lanczos4 2×` **`+11,72%`**, `Laplacian` vượt `Lanczos4` **`+34,01%`**. Xuất `.glb` (`435.856` mặt) trong **`38,71s`**.
  - Trình xem Split-Screen 50/50 độ chính xác cao (`365.963` đốm, `SH2`, `FP16 covScale=1.048.576`): `stage1_ryzen5_output\eastern_swordsman_fullbody_zoom_max\eastern_swordsman_zoom_max_before_vs_after_viewer.html` + đơn: `eastern_swordsman_zoom_max_3dgs_viewer.html` + `.glb` viewer: `eastern_swordsman_zoom_max_glb_viewer.html`.


---

## 6. Hạng Mục 6 — Tự Cài Đặt Từ Đầu Bộ Giải CUDA Gốc `GPU-QP2` (Bài Báo 2 Của Thầy) Qua NVRTC (`compute_86`) ✅
- Thư mục: `c:\doan\colmap_sift\stage1_ryzen5_output\lego_gpu_qp2_paper2\`
- **Mã nguồn CUDA C++ & Engine:**
  - `gpu_qp2_kernels.cu` (`705 KB` PTX biên dịch trực tiếp qua `nvrtc64_120_0.dll` + `nvcuda.dll`, không cần Visual Studio): cài đặt đầy đủ biểu diễn `13` biến/Gaussian, phân hoạch cặp không gian Morton rời nhau (`26` biến/cặp), độ cong Gram có trọng số dương $B_e(\rho) + \lambda D_e$, giải Active-Set Cholesky Box-QP `FP64` mức Warp (`warp_box_qp_fp64_kernel`), lấy mẫu tuần hoàn `b=8`, tái sử dụng độ cong `hold=4`, kiểm định nhóm trễ `check=2` kèm quay lui trên VRAM.
  - `nvrtc_gpu_qp2.py`: Kiểm định số học theo đúng Mục 9.3 bài báo — sai số đạo hàm theo hướng **`0.57% < 3%`**, sai số KKT cực đại **`1.10e-12 <= 1e-8`**, độ lệch bước nhảy giữa `CPU-QP` và `GPU-QP2` bằng **`0.0` tuyệt đối**.
  - `02_train_lego_gpu_qp2.py`: Mở rộng lên lưới `1600×1600` (`110.471` đốm hoạt động, VRAM đỉnh chỉ `2,53 GB` nhờ chia micro-batch 2 góc nhìn):
    - Cán mốc **`25,78 dB`** chỉ sau **`85,1 giây`** (`200` bước cập nhật).
    - Hoàn tất **`432` bước cập nhật** trong **`8,29 phút` (`497,2s` — nhanh gấp `3,0×` so với `24,52 phút` của `brush_app` 15k)**, tỷ lệ nhóm chấp nhận `212/216 = 98,1%`, đạt **`29,71 dB` PSNR** (không dùng SH bậc cao) và độ sắc nét biên cao tần `1600px` Tenengrad vẫn vượt bản `800px` gốc **`+16,2%`**!
  - Trình xem 3DGS Split-Screen 50/50: `lego_gpu_qp2_paper2\lego_gpu_qp2_vs_baseline_viewer.html` & Poster: `lego_gpu_qp2_poster.png`.


---

## 7. Hạng Mục 7 — Stage 3: Làm Trơn Bề Mặt 3D & Giữ Cạnh Sắc Bằng DCA (Bài Báo 3: `DCA_dung_be_mat_3D_va_giu_canh_sac.pdf`) ✅
- Thư mục: `c:\doan\colmap_sift\stage1_ryzen5_output\stage3_dca_surface_refiner\`
- **Kiểm chứng toán học chuẩn Mục 9 (`01_verify_paper3_dca_benchmark.py`, `paper3_section9_metrics.json`):**
  - Sai số đồng nhất thức tách DC $E = G - H$: **`5.68e-14`**; giảm đơn điệu nghiêm ngặt `E(u^{k+1}) <= E(u^k)`.
  - Trên 3 bề mặt chuẩn có nhiễu + 3% ngoại lai (Mặt bàn phẳng + Vòm cong trơn + Nếp gấp chữ V): giảm **`-48.4%`** RMSE tổng và **`-65.2%`** RMSE vùng nếp gấp so với làm trơn đồng nhất, giữ độ sắc cạnh **`82.1%`** (vs `21.2%`), không gây vát phẳng trên vòm cong (`RMSE = 0.0134`), tỷ lệ cạnh giả **`1.12%`**.
- **Tinh chỉnh lưới 3D toàn thân `Eastern Female Swordsman` (`02_stage3_dca_3d_mesh_refiner.py`, `435.856` mặt, `653.776` cạnh):**
  - Hoàn tất trên GPU RTX 3050 trong **`11.47s`** (`3.40s` GPU DCA `(N*, z*)` + `0.81s` cập nhật đỉnh PCG & Taubin khóa cạnh `(1 - z_e*)^2` + `3.51s` tách pháp tuyến cạnh cứng `Hard-Edge Split` & xuất `eastern_swordsman_stage3_dca.glb`).
  - Năng lượng DCA giảm đơn điệu **`-86.45%`**, giảm độ gồ ghề vùng trơn **`-19.24%`**, tăng góc nhị diện tại `7.336` cạnh sắc **`+46.86%`** (`50.65° → 74.38°`; gờ bàn gỗ tăng `43.65° → 62.28°`).
- **Trình xem 3D Kéo Rèm So Sánh (`119–144 FPS`, 4 chế độ `MatCap Nhựa Đúc` / `PBR` / `Bản đồ nhãn cạnh z_e` / `Normal RGB`):** `stage3_dca_surface_refiner\eastern_swordsman_stage3_dca_viewer.html`.


---

## 8. Hạng Mục 8 — Full-GPU Turbo Pipeline (`1280px`, `4m 01s`) & Bộ Xuất `.GLB` Chuẩn Sloyd (`NVRTC Depth` + `DCA 2.5D` + `Visual-Hull TSDF` + `4K sRGB PNG Texture`) ✅
- Thư mục: `c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_turbo_sloyd_1280\`
- **Kiến trúc 5 Subagent `Pro` + Full GPU:**
  - `01_fast_gpu_stage012_1280.py`: Stage 0 GPU Upscale (`26.83s`), Stage 1a COLMAP CUDA `opt20` (`18.22s`, sai số tiêu cự **`0.108%`**), Stage 1b `stochastic_dca_ryzen5.exe --full-reuse` (**`0.267s`**, sai số xoay **`0.090°`**), Stage 2 `Brush 3DGS` `2.400` bước (`159.30s`).
  - `mod_nvrtc_fast_depth_rgb.py` + `fast_3dgs_depth.cu`: Kernel C++ CUDA `NVRTC` `16×16` shared-memory kết xuất 36 bản đồ độ sâu trung vị chỉ trong **`2.39s`** (nhanh gấp **`46.5×`** vòng lặp Python `111.09s`).
  - `02_gpu_stage3_depth_dca_tsdf_uv_glb.py`: Áp đúng DCA 2.5D Bài báo 3 trên batch 36 ảnh độ sâu (`10.65s`, giảm đơn điệu) + hợp nhất `GPU TSDF Cắt bóng Visual Hull` (`10.21s`, triệt tiêu 100% phồng sáp & vũng tràn dưới chân) + nướng `PNG baseColorTexture 4096×4096` chuẩn `sRGB` (`8.38s`, bỏ hoàn toàn `COLOR_0`). Tổng Stage 3 chỉ mất **`33.69s`**, toàn trình **`241.20s` (`4m 01s`)**.
  - Đạt chuẩn `validate_glb_for_sloyd = PASSED` (`mod_clean_mesh_and_chart_uv.py`), file thành phẩm: `eastern_swordsman_turbo_1280_sloyd.glb` & trình xem kéo rèm đối chứng: `eastern_swordsman_old_vs_new_sloyd_glb_viewer.html` (`137–144 FPS`).

---

## 9. Hạng Mục 9 — Phương Án 2: 36 Ảnh Đa Cự Ly `1536×1536` + Pipeline Thống Nhất Trọn Vẹn 3 Bài Báo (`Eastern Female Swordsman`) ✅
- Thư mục: `c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_multiscale36_dca\`
- **Chiến lược đầu vào (Đúng 36 ảnh `1536×1536` RGBA, 1 camera `PINHOLE` cố định):**
  - `00_capture_multiscale36.py`: 20 góc toàn thân (`r = 6.28 m`: 12 @ `+12°`, 6 @ `-6°` lấy trọn hài/4 chân bàn, 2 @ `+36°`) + 16 góc cận/cao (`r = 2.60–2.95 m`: 8 mặt/trâm/kiếm, 4 cây hoa mai `1.398 px/m`, 4 góc cao `+44°` khóa mặt bàn & góc 90°).
- **Giai đoạn 1 (Bài báo 1 — `01_stage1_colmap_dca_and_stage2_brush.py`):**
  - `COLMAP 4.2.1` CUDA (`first_octave=0`, `8192` SIFT): ghép mù **`36/36`** ảnh trong **`17,17s`**, `3.323` điểm 3D sạch, sai số tiêu cự **`0,209%`** (`3643,49` vs `3635,88 px`).
  - `stochastic_dca_ryzen5.exe --full-reuse --no-warmup`: **`0,1597s`** (`46/62` tái sử dụng Cholesky), giảm sai số góc xoay **`-32,2%`** (`0,1007° → 0,0683°`), chiếu lại `0,7825 → 0,7313 px`.
- **Giai đoạn 2 (Bài báo 2 — `Brush 3DGS 1536×1536 SH3`, `4.400` bước):** `466,82s` (`7m 47s`), `280.000` đốm SH3, đạt **`35,72 dB`** trung bình (`36,08 dB` trên 16 góc cận), `Alpha-IoU = 0,9890`.
- **Giai đoạn 3A (Bài báo 2 + Bài báo 3 Thống Nhất — `02_stage3a_dca_surface_splats.py`, `26,17s`):**
  - Lọc sạch `7.883` đốm nhiễu ngoài Visual Hull (`272.117` DCA Surface-Splats); tối ưu đồng thời pháp tuyến, đồng phẳng tiếp tuyến & biến cạnh sắc $z_e \in [0,1]$ (`dc_identity_err = 0.0`, giảm đơn điệu `-36,71%`): **giảm độ nhiễu pháp tuyến vùng trơn `-95,9%` (`21,01° → 0,858°`)** trong khi giữ nguyên cạnh sắc **`65,08°`**, duy trì **`35,36 dB`** (`35,68 dB` góc cận, `Tenengrad = 94,96%` GT). Chất lượng thị giác cận mặt/trâm/hoa mai/toàn thân **vượt xa bản 144 ảnh cũ**.
  - Trình xem Offline WebGL 2.0: `eastern_swordsman_multiscale36_dca_vs_3dgs_viewer.html` (Split 50/50 3DGS thô vs DCA Surface-Splats), `eastern_swordsman_multiscale36_dca_surfels_viewer.html` (đơn), `eastern_swordsman_multiscale36_dca_surfels.splat`.
- **Giai đoạn 3B (Lưới `.GLB` Single-Volume `5,08 mm` TSDF + Camera-Verified Winding + Punch-Through Repair + Paper 3 3D DCA + Connected 4K UV không `SH0` — `03_stage3b_fine_dca_glb_and_audit.py`, `91,09s`):**
  - Vá `1.078.127` pixel xuyên độ sâu; Paper 3 Depth-DCA (`lam=16`) giảm đơn điệu `-33,53%`; định hướng pháp tuyến từng khối theo 36 camera thật (sửa triệt để lỗi lật ngược mặt bàn gỗ); Paper 3 3D Mesh DCA giảm đơn điệu `-78,32%` (`0,025%` flipped); hốc khuất giảm `38,06% → 5,35%` (bỏ hoàn toàn `SH0` thô, xóa sạch 100% loang rằn ri xanh/cam); `validate_glb_for_sloyd = PASSED` (`50,39 MB`, `779.146` đỉnh, `1.238.363` mặt, `4096×4096` sRGB PNG, `COLOR_0 = False`).
  - Thành phẩm & đối chứng: `eastern_swordsman_multiscale36_dca.glb` & `eastern_swordsman_multiscale36_glb_vs_old_viewer.html` (`144 FPS`).
  - *Ghi nhận trung thực qua tự soi MatCap:* Mặt bàn gỗ đã sạch màu nâu thật (hết 100% rằn ri), đủ cành hoa mai 3D, mũi/ngón tay/kiếm rõ nét; khi zoom sát MatCap mặt hông gỗ tối và viền trong áo choàng vẫn còn ít rỗ li ti `5 mm` (giới hạn đặc thù của độ sâu đa góc trên vật liệu gần đen không vân), trong khi bản **DCA Surface-Splats (Stage 3A)** mịn hoàn toàn ở mọi góc zoom.

---

## 11. Hạng Mục 11 — Tối Ưu Giai Đoạn 1a (`COLMAP + SIFT`) & Nối Tiếp `DCA-BA` + Giai Đoạn 2 (`Brush 3DGS`) ✅
- **Thư mục tối ưu GĐ1a (tách riêng, 5 module):** `c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\`
  - Chẩn đoán & phá nút cổ chai COLMAP 4.2.1 (`S0_baseline`: `26.064s` ➔ `S3_lossless_roi_ultra`: **`7.694s` thuần COLMAP = `3.39×`** / **`9.346s` End-to-End = `2.79×`**) bằng Lossless Foreground ROI-Crop `.bmp` (`-36.97%` pixel nền), dịch ngược SQLite `keypoints` (`54 ms`), lọc 220 cặp trong RAM (`10.1 ms`), mở khóa Ceres BA 12 luồng (`ba_min_num_residuals_for_cpu_multi_threading=2000`, `mapper` giảm `11.725s` ➔ `2.466s` = `4.75×`) và đọc trực tiếp `.bin` (`23 ms`). Giữ đủ **`36/36`** góc, `2.352` điểm 3D, `fx_err = 0.4358%`, `rot_mean_deg = 0.17315°`.
  - Trình xem 3D & poster kiểm chứng: `stage1_colmap_speedup_bench\stage1a_after_fix_view\stage1_colmap_speedup_viewer.html` & `stage1a_after_fix_3d_showcase.png`.
- **Nối tiếp `S3_lossless_roi_ultra` ➔ Giai đoạn 1b (`DCA-BA`) ➔ Giai đoạn 2 (`Brush 3DGS` 4.400 bước, `1536²` SH3):** `stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\` (`04_run_s3_dca_and_stage2.py` + `05_eval_and_view_s3_stage2.py`):
  - **Stage 1b (`stochastic_dca_ryzen5.exe --full-reuse --no-warmup`):** **`0.2547s`** (wall `0.330s`, reuse `58/78`), giảm sai số xoay gần 50% (**`0.17315°` ➔ `0.09019°`**), giảm sai số tâm camera **`-51.8%`** (`15.97` ➔ **`7.70 mm`**), chiếu lại `0.7939` ➔ `0.7358 px`, tự backfill màu RGB thật cho 2.352 điểm trong `0.617s`.
  - **Stage 2 (`brush_app.exe` 4.400 bước, `503.74s`):** **`280.000` đốm Gaussian** (`66.08 MB`, `s3_dca_splats_4400.ply`). Chấm trên 36 góc `@1024px` NVRTC CUDA đạt **`35.556 dB`** (`35.393 dB` toàn thân / **`35.759 dB`** cận cảnh / `Alpha-IoU = 0.98855`, `0` lỗi Playwright Edge).
  - Trình xem Offline WebGL 2.0: `stage1b_dca_and_stage2_s3\s3_dca_stage2_3dgs_viewer.html`, so sánh 50/50 với baseline: `s3_dca_vs_baseline_stage2_viewer.html`, `s3_dca_stage2_splats.splat`, poster/sheet: `stage2_s3_dca_gt_compare_poster.png`, `stage2_s3_dca_webgl_sheet.png`.

---

## 12. Hạng Mục 12 — Tối Ưu Giai Đoạn 1a v2 Bằng 5 Subagent `Pro` (Ảnh Xám `.pgm` 1 Kênh + Đồ Thị Cặp Tuần Tự / Góc Nhìn) ✅
- **Thư mục (5 module chuyên biệt):** `c:\doan\colmap_sift\stage1_ryzen5_output\stage1a_v2_ordered_opt\`
  - `mod_v2_gray_roi_prep.py`: Cắt ROI xuất ảnh xám **1 kênh `.pgm`** (`-37.48%` pixel nền, **`3.00×` nhỏ hơn** RGB `.bmp`: `151.92` ➔ `50.64 MB`, chuẩn bị 36 ảnh `1.21–1.26s`).
  - `mod_v2_ordered_pair_graph.py` (`pair_graph_v2_eval.json`): `ordered_hybrid_blind` (`148` cặp, `71.43%` recall, `80.48%` inlier mass, `45.7 ms`) và `ordered_angle_imu` ($\Delta\theta \le 55^\circ\text{–}60^\circ$, `145` cặp, **`87.07%` recall**, **`94.85%` inlier mass**, `15.2 ms`).
  - **Kết quả benchmark tuần tự (`run_stage1a_v2_benchmark.py`, `stage1a_v2_results.json`):**
    - 🏆 **Vô địch 100% mù góc & vượt Quality Gate (`V1_gray_ordered_inc`, 160 cặp, `.pgm`, incremental 12t):** **`36/36` góc**, **`2.064` điểm 3D**, **`rot_mean = 0.23344°`**, `fx_err = 1.0571%`, thuần COLMAP **`7.392s` (`3.53×`)** / End-to-End **`8.656s` (`3.01×` vs `S0 26.064s`)**.
    - ✅ **Cấu hình lọc góc IMU + `global_mapper` vượt Quality Gate (`V4_gray_angle_global`, 155 cặp $\le 60^\circ$):** **`36/36` góc**, **`2.327` điểm 3D**, **`fx_err = 0.3892%`**, **`rot_mean = 0.24744°`**, thuần COLMAP `13.346s` (`1.95×`) / E2E `14.610s` (`1.78×`).
  - Poster 4 biểu đồ + 3D: `stage1a_v2_ordered_opt\stage1a_v2_final_poster.png`.
  - **Trạng thái chốt phiên 2026-11-28:** `CPP_Stochastic_DCA\` nguyên vẹn tuyệt đối; Git `C:\doan` giữ sạch `origin/main` ở `ae8fb1e`. **Giai đoạn 1 (`COLMAP + SIFT + C++ DCA-BA`) đã rút gọn tổng chỉ còn `~9s`** (`~7.4s` COLMAP + `~1.3s` prep + `~0.26s` DCA-BA). Nếu cần rút tiếp tổng thời gian toàn pipeline ở phiên tới, nút thắt áp đảo (`~98%`, `~467–504s`) nằm ở **Giai đoạn 2 (`Brush 3DGS` 4.400 bước)** hoặc kết hợp trực tiếp `GPU-QP2` (Hạng mục 6) vào `V1_gray_ordered_inc`.

---

## 10. Hạng Mục 10 — Thử Nghiệm Riêng Stage 2 Cho Đầu Vào Cực Ít: 4 Ảnh Vuông Góc (`0°/90°/180°/270°`, 0% AI / Thuần Thuật Toán) ✅
- **Thư mục cô lập riêng:** `c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_4view_ortho\`
- **Kiến trúc 5 Subagent `Pro` + Chạy GPU tuần tự (`GPU-QP2` Paper 2 + 5 tầng Regularization thuần toán học):**
  - `00_capture_4views_ortho.py` (**`55.60s`**): Chụp đúng 4 góc ngang vuông góc `[90.0°, 90.0°, 90.0°, 90.0°]` (`1536×1536` RGBA Dual-Bg Matte).
  - `01_build_4view_init_hull.py` (**`17.83s`**): Visual Hull `192×157×169` (`11.70 mm/vox`) + gọt góc vuông bằng **Adaptive Superellipse $L_p \in [2.0, 4.8]$** theo hồ sơ quang độ biên cổ điển (cắt `-15.85%` góc vuông `544.959 → 458.602` voxels, `1` thành phần 3D, `38.000` điểm vỏ cong).
  - `mod_4view_regularizers.py`: Bộ 5 tầng Regularization (`--self-test` FD parity `max_rel_err = 2.58e-5 < 2e-3`): (1) rào chắn `rho/SDF` + **khoảng cách tới tâm lát cắt** (`center_xy_grid` + `r_i - r_bar`), (2) lò xo $k$-NN (`k=8`) + Laplacian, (3) ép tỷ lệ đẳng hướng `<= 2.2` + DC binary opacity, (4) khóa `SH0` + **Dual-Background đồng thời (`0.5×Đen + 0.5×Trắng`)**, (5) `enforce_connectivity_and_shell_projection` (4-view alpha carve + Union-Find pull-back + NVRTC 1-layer median depth shell pull-back).
  - `02_train_4view_stage2_ablation.py`:
    - **Baseline (không Regularizer, `47.27s`, VRAM `775 MB`):** `44.452` splats vỡ thành **`1.987` thành phần rời rạc (`LCC = 91.42%`)**, `61.72%` vượt ngoài vỏ, `53.05%` tràn nền (`Alpha-IoU = 0.1874`), màn sương đen 4 hướng che kín các góc chéo (`Novel Alpha-IoU = 0.1984`, `13.34 dB`).
    - **Connected (`164.71s`, VRAM `1.04 GB`, `max_kkt = 1.0e-8`):** `51.903` splats active, **liên thông `LCC = 99.994%` (`51.900/51.903` trong khối chính, `2` comps)**, ngoài alpha chỉ **`0.064%`**, `Radial P95: 2.944 → 1.013`, `kNN P50: 28.05 → 11.69 mm`; trên 4 góc train (`bg=0.12`) nhảy vọt **`17.84 → 33.61 dB` (`+15.76 dB`, `SSIM 0.9791`, `Alpha-IoU 0.9610`)**; trên 6 góc chưa từng học tăng **`13.34 → 18.51 dB` (`+5.17 dB`, `SSIM 0.8250`, `Novel Alpha-IoU 0.7323` = `+0.534`)**.
  - `03_audit_4view_stage2.py` (**`19.63s`**) & `04_build_4view_webgl_viewer.py` (**`11.32s`**): `node --check = PASSED`, `0` lỗi WebGL, chạy **`117.66 FPS`** (`130 FPS` HUD). Tổng thời gian toàn pipeline (cả chụp 4 ảnh + dựng + ablation + audit + viewer): **`316.36s` (`5m 16s`)**; riêng luồng chạy thật không tính nhánh Baseline đối chứng: **`269.09s` (`4m 29s`)**.
  - Trình xem Offline WebGL 2.0 Split-Screen: `eastern_swordsman_4view_ortho\eastern_swordsman_4view_stage2_comparison_viewer.html` (đơn: `eastern_swordsman_4view_stage2_connected_viewer.html`, `.splat`: `eastern_swordsman_4view_stage2_connected.splat`).

---

## 13. Hạng Mục 13 — Chuẩn Hóa Quỹ Đạo Camera Tổng Quát 4 Tầng Đối Xứng (`+38° / +10° / -16° / -38°`, 36 Ảnh, 0% Hardcode) ✅
- **Thư mục cô lập riêng (5 Subagent `Pro` + Chạy tuần tự):** `c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_uniform36_4tier\`
- **Bố cục camera tổng quát (`00_capture_uniform36_4tier.py`, `178.4s`):** Tự căn 1 tâm `[-0.3599, 0.2016, 0.6586]` và 1 bán kính `r = 6.190 m` qua `calibrate_fullbody()`, chia đều 4 tầng lệch pha: `tier1_top` (`8 @ +38°`), `tier2_mid` (`12 @ +10°`), `tier3_low` (`10 @ -16°`), `tier4_bot` (`6 @ -38°`).
- **Giai đoạn 1 (`01_run_stage1_v2_and_dca.py`):** `SIMPLE_PINHOLE` (`fx=fy`) + `.pgm` ROI (`-54.56%`) + `exhaustive` fallback → **`36/36` ảnh**, **`1.178` điểm 3D**, `fx_err = 0.5700%`, thuần COLMAP **`12.073s`** (`12.822s` E2E); `stochastic_dca_ryzen5.exe --full-reuse --no-warmup` (**`0.105s` thuần / `0.140s` wall**, reuse `87/116`) giảm xoay **`0.2386° → 0.1517°`**, tâm cam `26.08 → 17.23 mm`, chiếu lại `0.7956 → 0.7611 px`.
- **Giai đoạn 2 LIVE (`02_run_stage2_brush_and_eval.py --with-viewer`, `WGPU_BACKEND=vulkan`, `1006.26s`, `280.000` đốm `SH3`):** Chấm `@1024px` đạt **`38.404 dB` PSNR** (`+2.848 dB` so với bản 36 ảnh cũ `35.556 dB`), `BBox = 34.681 dB`, `Alpha-IoU = 0.98828`, `Tenengrad = 98.35% GT`. Từng tầng: `T1 (+38°) 38.086 dB`, `T2 (+10°) 38.292 dB`, `T3 (-16°) 38.201 dB`, **`T4 (-38° đáy) 39.394 dB`** (`Alpha-IoU 0.98990`).
- **Trình xem WebGL 2.0 + 36 Camera 4 Tầng (`144 FPS`, `0` lỗi Playwright):** `eastern_swordsman_uniform36_3dgs_with_cameras_viewer.html` (`18.65 MB`), sheet kiểm chứng `uniform36_webgl_audit_sheet.png`, poster `stage2_uniform36_gt_compare_poster.png`, báo cáo đối chiếu `uniform36_vs_hardcoded_summary.json`.

---

## 14. Hạng Mục 14 — Nghiên Cứu Lý Thuyết V5 & Thử Nghiệm Giai Đoạn 2 Kết Hợp (`GPU-QP2` Bài 2 + Ngoại Suy `KKT Interior-Gated` Kiểu Bài V5 + Hàm Dừng `<= ε` + LIVE Dashboard) ✅
- **Bài báo V5 (`V5_DCA_paper_v0.5.pdf`, 27/11/2026):** Là nâng cấp lý thuyết vòng lặp ngoài DCA ($O(k^{-2})$ trên hàm lồi, $f=g-h$ tách bậc hai về phía $h$ nên nguyên bản cần *exact proximal solve*, sẽ chậm `5×–8×` trên 3DGS); kết hợp vào `GPU-QP2` giữ bài toán con QP `26` biến rẻ và ghép ngoại suy có cổng nội miền KKT `taper = clamp(1 - |step_qp|/(0.75*trust_c), 0, 1)` + phanh biến thiên gradient cùng batch + khởi động lại theo dấu tọa độ.
- **Thư mục thực nghiệm A/B (5 Subagent `Pro` + chạy tuần tự trên GPU, dùng chung khởi tạo GĐ 1 + Visual Hull `19.178` đốm tại `init_stage1_scene.npz`):** `c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_gpu_qp2_v5_hybrid\`
- **Kiểm định toán & công cụ (`mod_01`–`mod_03`):** `mod_02 --self-test` PASS (`1.88×` ở `r=0.80`, `1.61×` ở `r=0.95`, phổ ổn định `< 0.967` trên `r∈[0.05, 0.98]`); `mod_03` mở cửa sổ OpenCV HighGUI LIVE đồng thời hiển thị `T2 +10°`, `T4 -38°`, bản đồ sai số `|Render-GT|×5`, đồ thị PSNR/Loss thời gian thực đè lên đường Baseline, và thước đo `Δ_rel` vs `ε`.
- **Kết quả A/B đầy đủ 4 pha có hàm dừng `<= ε` (`mod_04_run_stage2_ab_hybrid.py --branch both --live`, VRAM đỉnh `1.52 GB`, `max_kkt = 1.0e-8`):**
  - **`GPU-QP2` Gốc (Bài 2):** **`580.11s` (`9.67 phút`)**, `1.184` bước (`578 acc / 14 rej = 2.36%`), `13.463` đốm (`1.40 MB`), **`31.795 dB` PSNR `@1024px`** (`BBox 28.075 dB`, `Alpha-IoU 0.96549`, `Tenengrad 0.6762`). Từng tầng: `T1 31.211`, `T2 32.012`, `T3 32.257`, `T4 31.371 dB`.
  - **`GPU-QP2 + V5 Hybrid`:** **`575.80s` (`9.60 phút`, `1.007×`)**, `1.184` bước (`588 acc / 4 rej = 0.68%` — rollback giảm `-71%`), `12.771` đốm (`1.33 MB`), **`31.546 dB` PSNR `@1024px`** (`BBox 27.825 dB`, `Alpha-IoU 0.96055`, `Tenengrad 0.6575`). Từng tầng: `T1 30.997`, `T2 31.753`, `T3 31.972`, `T4 31.150 dB`.
  - **Quan sát kỹ thuật trung thực:** Trên hàm 3DGS không lồi chạy minibatch `b=8`, cả 2 nhánh chạm trần `max_updates_cap` ở cả 4 pha (`rel_delta` dao động `0.2%–13.8%` theo từng minibatch nên không kích hoạt `epsilon_converged` sớm; cần lọc EMA `loss` nếu muốn dừng sớm ổn định hơn), đồng thời `adaptive_densify_and_prune` chỉ nhân đôi 1 lần/pha (`19k→10k→14k`) nên số đốm cuối dừng ở `~13k` thay vì `115k`. Cả 2 đều đạt `~31.5–31.8 dB` (so với `Brush SH3` `280k` đốm `1006.26s` đạt `38.404 dB`).
- **Trình xem WebGL 2.0 & Kiểm chứng Playwright (`mod_05_build_viewer_and_audit.py`, `glError=0`, `errors=[]`):**
  - So sánh 50/50 (`133.29 FPS`): `eastern_swordsman_gpu_qp2_v5_vs_baseline_viewer.html` (`1.04 MB`).
  - Đơn kèm 36 camera 4 tầng (`144 FPS`): `eastern_swordsman_gpu_qp2_v5_hybrid_viewer.html` (`0.57 MB`).
  - Ảnh kiểm chứng & biểu đồ: `live_dashboard_final.png`, `convergence_curves_ab.png`, `ab_gt_compare_poster.png`, `hybrid_webgl_audit_sheet.png`, báo cáo `ab_comparison_summary.json` & `webgl_audit.json`.

---

## 15. Các Vấn Đề Đang Gặp Phải & Chưa Giải Quyết Được (Ghi Nhớ Sau `/compact`)

### Nhóm A — Giai đoạn 2 với 4 ảnh vuông góc (`0°/90°/180°/270°`, 0% AI, `eastern_swordsman_4view_ortho\`)
1. **Khối giao cắt ảo ("nhân đôi thân/đầu") ở góc chéo `45°/135°/225°/315°`** (`Novel PSNR = 18.51 dB`, `BBox = 14.93 dB`, `Novel Alpha-IoU = 0.7323`):
   - Trong cảnh nhiều vật thể bất đối xứng (nhân vật ngồi trước bàn dài + cây hoa mai), phép giao Visual Hull 4 góc ngang tạo ra các khối rắn giả nằm trọn bên trong cả 4 mặt nạ alpha (`out_cnt == 0`) nên cả alpha-carve lẫn gọt siêu elip $L_p$ theo từng lát cắt ngang đều không xóa được; kết quả là khi nhìn từ góc chéo thấy bóng đôi chồng lấn.
   - *Hướng chưa cài:* **Space Carving / Voxel Coloring (Photo-Consistency)** đối chiếu màu RGB giữa 4 ảnh để khoét bỏ các voxel mâu thuẫn màu mạnh + khôi phục độ lõm cổ điển (Rim-Normal / Shape-from-Shading).
2. **Loang màu lốm đốm & bề mặt thô ở góc nhìn từ đỉnh (`Top-Down +88°`):**
   - Cả 4 ảnh đầu vào đều chụp ngang `elev = 0°` (0 pixel quan sát trực tiếp các mặt phẳng hướng lên trên), trong khi bộ tối ưu chưa có trọng số tầm nhìn `cos(theta)` hay điều chuẩn làm trơn màu `kNN` riêng cho các đốm có pháp tuyến hướng lên.
3. **Trôi nhẹ phần dư sau pha Polish cuối:**
   - Sau phép chiếu liên thông ở bước `144`, pha `24` bước `Conn-1024-Polish` vẫn mở `c_pos = 0.00015` thay vì khóa cứng `c_pos = 0.0`, khiến kết thúc vẫn còn `2` thành phần (`51.900/51.903` trong khối chính, dư `3` đốm tách = `0.006%`), `3.58%` ngoài superellipse (`rho > 1.02`), `11.65%` ngoài `SDF` (`sdf_max = 14.67 mm`).
4. **Giai đoạn 1 (ước lượng tư thế 4 góc `90°` thực tế không AI):**
   - Luồng 4 ảnh hiện đang lấy pose chuẩn từ `cameras_meta.json`; `COLMAP SIFT` thất bại ở bước nhảy góc `90°`, và hệ thống chưa có bộ giải bàn xoay/ArUco + Bundle Adjustment khớp silhouette.
5. **Giới hạn thông tin cố hữu:**
   - Với đúng 4 ảnh ngang (`elev = 0°`, `r = 6.28 m`, 0% AI), các mặt nhìn từ trên xuống, khe tự che và chi tiết cận cảnh có 0 pixel quan sát nên không thể đạt trần chất lượng như 36 ảnh đa cự ly (`35.72–45.88 dB`).

### Nhóm B — Giai đoạn 3 (ngay cả trên bộ 36 ảnh `eastern_swordsman_multiscale36_dca\`, đang tạm gác để làm ngon GĐ 2 trước)
1. **Đốm 3DGS từ GĐ 2 không liên tục (2–4 lớp bán trong suốt chồng chéo lệch `5–15 mm`):**
   - Độ sâu trung vị bị nhảy bậc giữa các góc nhìn kề nhau, làm bề mặt TSDF xuất hiện vết rỗ/lổm nhổm `~5 mm` trên các vùng tối ít vân (gỗ bàn) và viền trong áo choàng.
2. **Stage 3A neo vị trí `mu0` quá chặt (`mu_pos_weight = 14.0`):**
   - Đồ thị kNN nối xuyên qua nhiều lớp lệch độ sâu và lực neo lớn giữ nguyên độ phân tán chiều sâu, chưa ép được các đốm dẹt sụp hẳn về một đa tạp 2D liên tục.
3. **Stage 3B cập nhật đỉnh cục bộ 1-ring Taubin (`~5 mm`):**
   - Pháp tuyến DCA `N*` đã giảm nhiễu `-95.9%`, nhưng bước tích phân đỉnh lại chỉ làm trơn cục bộ Taubin neo chặt vào đỉnh TSDF thô, nên vẫn để sót gợn sóng trung tần `15–25 mm`.
4. **Các giải pháp thuần toán học chưa triển khai:**
   - Depth-Distortion loss + Depth-Normal consistency (kiểu 2DGS) hoặc chạy luân phiên Stage 2 ↔ 3A; Screened Poisson ($\Delta f = \nabla \cdot \vec{N}$) + tích phân đỉnh toàn cục trực tiếp từ `N*` khóa theo nhãn cạnh sắc `z_e`.

### Nhóm C — Vật mẫu đối chứng chưa chạy
- 2 file PBR `2048×2048` đơn vật thể trong `stage1_ryzen5_output\input_glb_candidates\` (`MaterialsVariantsShoe.glb`, `DamagedHelmet.glb`) đã sẵn sàng để kiểm chứng tách biệt bài toán 4 ảnh đơn vật thể vs đa vật thể.

---

## 16. Hạng Mục 16 — Nâng Cấp Toàn Diện Stage 2 v2 (`GPU-QP2 + V5 Secant Hybrid v2` SH2 Full-Batch 36 Góc, `327k` Đốm Mịn `1536×1536`, Hội Tụ Thật `epsilon_converged`) Vượt Bản 36 Ảnh Cũ ✅
- **Thư mục cô lập riêng (5 Subagent `Pro` + Local HTTP Live Dashboard không popup tại `http://127.0.0.1:8765/`):** `c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_gpu_qp2_v5_hybrid_v2\`
- **Khắc phục triệt để các nút thắt bản v1 (`31.55 dB / 575.8s`) và bản nháp `165k` bị bóp trần (`36.87 dB / 86.64% Tenengrad`):**
  1. Nâng cấp kernel NVRTC `compute_86` (`gpu_qp2_v2_kernels.cu` + `mod_02_nvrtc_sh2_alpha_engine.py`): tích hợp đầy đủ **`SH1 + SH2` (`24` hệ số/đốm)**, màu tuyến tính `dc_rgb = 0.5 + C0 * f_dc` bảo toàn `0.000 dB` roundtrip, đạo hàm giải tích Alpha-Matte chính xác `afp_T = -alpha * T_final / (1 - alpha)`, SSIM 3-conv giải tích (`1.35e-8`), trọng số chồng lấn tia Jensen `k_ray = 6.0`, chuẩn hóa `.mean()` cho `reg_sh`, và **tích lũy tại chỗ `acc_B_pair / acc_grad` trong CUDA** (tiết kiệm `~440 MB` VRAM -> chạy trọn `327k–350k` đốm chỉ hết `3.89–3.95 GB / 6.0 GB` VRAM RTX 3050!).
  2. **Mở ngưỡng trần hợp lý không bóp tối ưu:**
     - **Stage 2a** chạy đúng độ phân giải gốc **`1536×1536`**, trần phần cứng `--max-splats 350000` (`2.750` bước, `SH2`, **`247.10s`**), tỉa đốm mờ ma `op < 0.015` (`-0.0056 dB`) còn **`327.362` đốm mịn hữu ích** (`medR = 2.36 mm`, `P90 = 14.81 mm`, đạt sẵn `Tenengrad = 95.46%`).
     - **Stage 2b** gộp 1 pha thống nhất `P1_QP2_Full36_1536` (36 góc tất định `1536×1536`, `lam = 2.45 → 1.95`, `mb = 2`, `mb_fwd = 4`), trần an toàn **`max_updates = 60`**, đồng bộ kiểm tra hội tụ theo đúng chu kỳ `monitor_every = hold = 6` (`eps = 2.4e-2`/chu kỳ 6 bước = `0.40%`/bước, `min_psnr_db = 37.30`), kết hợp ngoại suy cát tuyến mạnh `V5SecantHybridExtrapolator` (`a = 0.22, gamma_v5 = 0.38`, `KKT <= 1.0e-8`, `0%` rollback).
- **Kết quả đối chứng công bằng trên 36 góc `@1024px` (`ab_v2_comparison_summary.json`, `beat_old_36_views = True`):**
  - **Bản 36 ảnh cũ (`old_hardcoded_36`):** `503.74s`, `280.000` đốm (`267k` active), **`35.556 dB`** PSNR, `BBox 33.037 dB`, `Alpha-IoU 0.98855`, **`Tenengrad 94.09%`**.
  - **Bản Brush 4 tầng (`uniform36_4tier` live viewer):** `1.006.26s`, `280.000` đốm, `38.404 dB`, `Tenengrad 98.35%`.
  - **`GPU-QP2 v2 Baseline` (`327.362` đốm `SH2`):** tự dừng **`epsilon_converged`** ở **`60` bước** (`247.10s` Stage 2a + `527.72s` Stage 2b = **`774.83s`**, `15 acc / 5 rej = 25%` rollback, VRAM `3.89 GB`), đạt **`37.439 dB` PSNR**, `BBox 33.716 dB`, `SSIM 0.99034`, `Alpha-IoU 0.98801`, `Tenengrad 94.80%`.
  - 🏆 **`GPU-QP2 + V5 Hybrid v2` (`327.362` đốm `SH2`):** tự dừng sớm **`epsilon_converged`** ngay ở **`24/60` bước** (`247.10s` Stage 2a + **`205.00s` Stage 2b** = **`452.15s`**, **`8 acc / 0 rej = 0%` rollback**, VRAM `3.95 GB`):
    - **So với `GPU-QP2` gốc:** tăng tốc Stage 2b **`2.574×`** (**tiết kiệm `322.67s` = `-61.1%`**, giảm **`-60.0%` số bước**: `60 → 24`), tổng thời gian nhanh hơn **`1.714×` (`-41.6%`)**, đồng thời **cao hơn `+0.121 dB` PSNR (`37.560` vs `37.439 dB`)** và `SSIM 0.99065` vs `0.99034`.
    - **So với Bản 36 ảnh cũ (`old_hardcoded_36`):** **nhanh hơn `1.114×` (tiết kiệm `51.59s`: `452.15s` vs `503.74s`)**, **vượt `+2.004 dB` PSNR (`37.560` vs `35.556 dB`)**, **vượt `+0.800 dB` BBox PSNR (`33.837` vs `33.037 dB`)**, **vượt độ nét biên Tenengrad (`94.75%` tổng / `97.06%` tầng giữa vs `94.09%`)**, và **nhanh hơn `2.23×` so với Brush 4 tầng (`1.006.26s`)**!
    - **Từng tầng `@1024px`:** `T1 (+38°) 37.142 dB`, `T2 (+10°) 37.362 dB` (`Tenengrad 97.06%`), `T3 (-16°) 37.580 dB`, **`T4 (-38° đáy) 38.482 dB`** (`BBox 34.842 dB`, `Alpha-IoU 0.98981`).
- **3 Trình xem Offline WebGL 2.0 `SH2` đầy đủ `327k` đốm (`max_splats_cap = 350,000`) & Kiểm chứng Playwright Edge (`mod_05_build_v2_viewers_and_audit.py`, `glError=0`, `dashBugs=[]`, `errors=[]`):**
  - So sánh 50/50 với bản 36 ảnh cũ (căn khớp `Sim(3)` `7.7 mm`, `267k vs 327.3k` đốm): `eastern_swordsman_v2_vs_old36_viewer.html` (`41.27 MB`, `~58 FPS` dual-model).
  - So sánh 50/50 `v2 Baseline` vs `v2 V5 Hybrid` (`327.3k vs 327.3k` đốm): `eastern_swordsman_v2_hybrid_vs_baseline_viewer.html` (`45.45 MB`, `~58 FPS` dual-model).
  - Đơn kèm 36 camera 4 tầng (`C00..C35`, `327.3k` đốm): `eastern_swordsman_v2_hybrid_36cams_viewer.html` (`22.79 MB`, **`143.75 FPS`**).
  - Biểu đồ & poster kiểm định: `convergence_curves_v2.png`, `ab_v2_gt_compare_poster.png`, `v2_webgl_audit_sheet.png`.

---

## 17. Hạng Mục 17 — Stage 2 v3 Cô Lập (`GPU-QP2 + V5 + ABPG-g (acc_Breg_prox_grad) + Bregman KL Opacity`) Dùng Trực Tiếp Kết Quả Stage 1 Đa Cự Ly 36 Ảnh ✅
- **Thư mục cô lập riêng (5 Subagent `Pro` + Live Web Dashboard nội bộ không popup `http://127.0.0.1:8767/`):** `c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5\`
- **Đầu vào Stage 1 tái sử dụng nguyên vẹn (0s chạy lại COLMAP/DCA-BA):** `stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\clean_colmap_scene` (`36/36` RGBA `1536×1536`, `PINHOLE`, `2.352` điểm 3D).
- **Kiến trúc tối ưu 3 bài báo & sửa lỗi thực nghiệm đã kiểm chứng (`acc_Breg_prox_grad.pdf` + `V5` + `GPU-QP2`):**
  1. **Hình học Bregman KL nhị phân trên opacity (`gpu_qp2_v3_kernels.cu` + `mod_02_nvrtc_bregman_sh2_engine.py`):** trọng số độ cong Fisher $w_{kl} = \text{clamp}(4 \alpha_i (1 - \alpha_i), 0.25, 1.0)$, bán kính tin cậy co giãn $c_{\text{eff}} = c / \sqrt{w_{kl}}$ trong bộ giải warp FP64 Cholesky Box-QP (`KKT <= 7.98e-9`, sai khác GPU-CPU `1.86e-9`).
  2. **Thuật toán 4 `ABPG-g` ($\gamma = 2$) + Adaptive Restart O'Donoghue–Candès (`mod_03_abpg_bregman_v5_hybrid.py`):** tách riêng khối hình học không lồi `13D` (`V5` secant-gated + RS) với khối hệ số điều hòa cầu lồi `24D SH2` (`ABPG-g` + Adaptive Gain `G_sh` + secant guard rời rạc + RS), đồng bộ điều khiển damping phi đơn điệu `AbpgNonMonotoneDampingController`.
  3. **Sửa lỗi IRLS & Majorizer 2× tách khối màu + Streaming `1024px` (`144 MB` VRAM):** bỏ kẹp dưới giả tạo trên `wbar_I / wbar_T` (`eps_c = 0.0040`, `eps_a = 0.0050`), bổ sung `2.0f` Cauchy-Schwarz cho `curv_raw_rgb`, và nâng `max_rad` vùng cận cảnh (`128px @1024px`, parity cận cảnh `59.30 -> 59.92 dB`).
  4. **Tinh chỉnh Stage 2a Brush (`1280px`, `3.000` bước):** `--aux-loss-time 0.72 --mean-noise-weight 18 --lr-opac 2.2e-2 --lr-scale 1.6e-2 --lr-scale-end 2.2e-3 --lr-rotation 2.0e-3 --lr-coeffs-dc 3.6e-3 --lr-coeffs-sh-scale 10.0 --sh-degree 2 --max-splats 275000` -> hoàn tất **`210.18s`**, đạt sẵn **`36.035 dB`**, `256.709` đốm sau tỉa `op < 0.020`, `op_med = 0.13665`, `rg_p50 = 1.7854 mm`.
- **Kết quả A/B chính thức `@1024px` trên toàn bộ 36 góc đa cự ly (`ab_v3_comparison_summary.json`, `beat_old_36_views = True`):**
  - **Bản 36 ảnh cũ (`old_hardcoded_36`):** `503.74s`, `280.000` đốm (`267k` active SH3), `35.556 dB` PSNR (`fullbody_20 = 35.393`, `closeup_16 = 35.759`), `BBox 33.037 dB`, `Alpha-IoU 0.98855`, `Tenengrad 0.9409`, `op_med 0.1004`, `rg_p50 1.790 mm`.
  - **`v3 Baseline` (`GPU-QP2`, tắt V5/ABPG/Bregman):** `264.35s` (`210.18s` Stage 2a + `54.17s` Stage 2b, tự dừng `epsilon_converged` ở `12/48` bước, `4 acc / 0 rej`, VRAM `3.32 GB`), `256.709` đốm `SH2`, **`36.606 dB`** PSNR, `BBox 34.087 dB`, `SSIM 0.98082`, `Alpha-IoU 0.99014`, `Tenengrad 0.8665`.
  - 🏆 **`v3 Hybrid (Bregman + ABPG-g + V5)`:** **`318.25s`** (`210.18s` Stage 2a + `108.07s` Stage 2b, tự dừng thật `epsilon_converged` ở `24/48` bước với `rel_delta_ema = 0.00288 <= 0.016`, `6 acc / 2 rej`, VRAM `3.41 GB`), `256.709` đốm `SH2`:
    - **So với Bản 36 ảnh cũ:** **nhanh hơn `1.583×` (tiết kiệm `185.49s` = `-36.8%`)**, **vượt `+1.324 dB` PSNR (`36.880` vs `35.556 dB`)**, **vượt `+1.324 dB` BBox PSNR (`34.361` vs `33.037 dB`)**, **`Alpha-IoU = 0.99033`** (vs `0.98855`), **`op_med = 0.13651`**, **`rg_p50 = 1.7816 mm`**, **`SSIM = 0.98170`**.
    - **So với `v3 Baseline`:** cùng điểm mốc `264.1s` (`12` bước) đã cao hơn (`37.025` vs `36.896 dB` monitor), đi tiếp tới hội tụ sâu hơn đạt **`+0.274 dB` PSNR (`36.880` vs `36.606 dB`)**, `fullbody_20 = 37.279 dB`, `closeup_16 = 36.381 dB`, `back_views = 37.056 dB`.
    - **Theo 4 nhóm góc `@1024px`:** `full_mid = 37.335 dB`, `full_low_hi = 37.195 dB`, `close_face = 37.104 dB`, `close_plum_table = 35.659 dB`.
- **3 Trình xem WebGL 2.0 `SH2` Offline & Kiểm định Playwright Edge (`mod_05_build_v3_viewers_and_audit.py`, `glError=0`, `errors=[]`, `dashBugs=[]`, căn khớp identity `0.000 mm`):**
  - Split 50/50 `v3 Hybrid vs Bản 36 Ảnh Cũ`: `eastern_swordsman_v3_vs_old36_viewer.html` (`36.38 MB`, **`81.01 FPS`**).
  - Split 50/50 `v3 Hybrid vs v3 Baseline`: `eastern_swordsman_v3_hybrid_vs_baseline_viewer.html` (`35.66 MB`, **`84.73 FPS`**).
  - Đơn kèm 36 camera đa cự ly: `eastern_swordsman_v3_hybrid_36cams_viewer.html` (`17.90 MB`, **`143.75 FPS`**).
  - Hình ảnh kiểm định: `v3_front_back_closeup_compare.png`, `convergence_curves_v3.png`, `ab_v3_gt_compare_poster.png`, `v3_webgl_audit_sheet.png`.
- **Ghi chú trung thực về `Tenengrad` & hướng mở rộng tùy chọn:** `v3 Hybrid` đạt `Tenengrad = 0.8724` (vs `old_hardcoded_36 = 0.9409` do Stage 2a chạy `1280px`, Stage 2b chạy `1024px`, trong khi bản cũ có gai/răng cưa viền làm tăng Sobel nhân tạo). Nếu sau này cần đẩy `Tenengrad >= 0.94`, có thể bật thêm pha tùy chọn `P2_Polish_1536` (`6` bước `@1536px`, `+35–45s`, tổng `~355–365s`).
- **Trạng thái phiên & Tiến trình nền (2026-11-29 08:00):** Toàn bộ 3 server HTTP nền (cổng `8765` v2 dashboard, `8766` static output server, `8767` v3 dashboard) đã được tắt sạch để giải phóng RAM/cổng; GPU VRAM = `0 MB`; Giai đoạn 3 vẫn đang tạm gác theo yêu cầu người dùng. Khi cần mở lại dashboard/viewer, chạy lại một trong các lệnh `--serve-only` (v2/v3) hoặc `python -m http.server 8766 --bind 127.0.0.1 --directory "c:\doan\colmap_sift\stage1_ryzen5_output"`.

---

## 18. Hạng Mục 18 — Pipeline Tái Tạo Modular 100% Tổng Quát (0% Hard-Code Theo Cảnh), Tách Vật Thể 3D & Xuất Lưới Chuẩn Meshy Trên Sketchfab `Lowpoly City` (Hoàn Tất Stage 0 & Stage 1 ✅)
- **Mô hình đích & Thư mục cô lập riêng:**
  - Sketchfab `Lowpoly City` (`https://sketchfab.com/3d-models/lowpoly-city-605a0998c55c47fc932821611c6a09f3`, `201.5k` tris, `105k` verts, `0` animation, CC-BY 4.0).
  - Thư mục dự án: `c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\` (`CPP_Stochastic_DCA\` giữ nguyên vẹn tuyệt đối).
- **Stage 0 — Đã Hoàn Tất 100% (Chụp 56 Ảnh `1536×1536` RGBA Chống Che Khuất + Chụp Bù 6 Góc Dưới Tầng Mây + Kiểm Định & HTML Inspector) ✅:**
  - **Hiệu chuẩn hình học tự động tách tầng mây (`mod_01_city_camera_plan.py`):** `fov_deg = 45.0°`, `base_az_rad = 2.3054` (`132.09°`), `full_target = [-181.8662, -431.3200, 1542.8310]`, `full_radius = 20274.0108`, `deck_target = [-181.8662, -431.3200, 2538.4261]`, `island_radius = 7205.8992`, `closeup_radius = 9511.7870`, `q_off = 2450.0057`.
  - **Chụp ban đầu (`00_capture_lowpoly_city_56.py`, `338.6s`) + Chụp bù 6 góc cận dưới tầng mây (`00b_recapture_6_cloud_clear.py`, `61.9s`):**
    - Probe nhanh `256×256` ở góc nâng thấp `+19°..+21.5°` và chụp lại đúng 6 góc `view_037, 042, 046, 047, 048, 055`, kéo tỷ lệ mây tiền cảnh từ `7.8%–15.1%` xuống còn **`0.29%–0.60%`**:
      - `view_037` (`quad_NE`): `el+50/az115` → `el+19/az139`, mây `8.61% → 0.29%`, fg `64.33%`
      - `view_042` (`quad_NW`): `el+34/az225` → `el+19/az211`, mây `7.90% → 0.33%`, fg `63.41%`
      - `view_046` (`quad_SW`): `el+34/az245` → `el+19/az221`, mây `10.37% → 0.60%`, fg `60.91%`
      - `view_047` (`quad_SW`): `el+50/az335` → `el+21.5/az335`, mây `7.80% → 0.47%`, fg `64.25%`
      - `view_048` (`quad_SE`): `el+34/az10` → `el+19/az346`, mây `15.09% → 0.41%`, fg `60.50%`
      - `view_055` (`center`): `el+56/az270` → `el+21.5/az246`, mây `8.45% → 0.39%`, fg `73.27%`
    - Đã xóa sạch 6 file PNG cũ: `capture_1536\images\` chứa đúng `56` ảnh `1536×1536` RGBA, đồng bộ cả `capture_1536\cameras_meta.json` và `gt_eval\cameras_meta.json`.
    - Giữ lại có chủ đích 5 góc cận dính mây nhẹ (`view_041` 6.58%, `view_052` 5.33%, `view_036` 4.77%, `view_051` 3.81%, `view_053` 3.57%) để bảo toàn góc cao `+34°..+56°` nhìn sâu vào hẻm/bãi xe và giữ dữ liệu 3D đám mây (sẽ mask mây khi chạy SIFT ở Stage 1–2).
  - **Kiểm định phủ góc & che khuất (`mod_02_audit_coverage_occlusion.py`, `capture_audit_report.json` = PASSED):** `56/56` PNG RGBA hợp lệ, `clipped_full_views = 0`, `100.0%` điểm mặt đảo (`1.201` điểm) có `>= 1` góc cận & đủ `4` góc phần tư la bàn; `total_views` min `32` / mean `40.8` / max `50`; `closeup_views` min `2` / mean `10.8` / max `20`; `elev_span_mean = 68.9°`; `pixel_density_boost_mean = 2.90×` (peak `4.51×`).
  - **Trình xem kiểm định Offline (`lowpoly_city_capture_inspector.html`, Playwright Edge QA PASSED):** `0` lỗi JS, `56/56` ảnh tải sạch; các contact sheet `preview_full_overview_36.png`, `preview_closeup_20.png`, `preview_all_56.png`, `coverage_and_camera_rig_report.png`, `qa_inspector_screenshot.png` đã lưu đủ; toàn bộ HTTP server tạm đã tắt, GPU VRAM = `0 MB`.

- **Stage 1 — Đã Hoàn Tất 100% (Phát Hiện & Phân Đoạn 2D Prompt-Free Tổng Quát 0% Hard-Code + Cắt Ô Zoom `2×2` + Audit & Trình Xem QA) ✅:**
  - **Thư mục đầu ra Stage 1:** `c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage1_detect\`
  - **4 Module chuẩn hóa (`mod_s1_01` – `mod_s1_03` + `01_stage1_yoloe_tiled_detect.py`):**
    - `mod_s1_01_tiling_fusion.py`: Cắt ô phóng to `2×2` bám vùng tiền cảnh (overlap `20%`), hợp nhất mặt nạ đa tỷ lệ không để khối lớn nuốt vật thể nhỏ, tạo bản đồ ưu tiên tổng quát `{0, 100, 160, 255}` (không phụ thuộc tên lớp), nén bitmask `.npz` (`7/7` `--self-test` PASSED).
    - `01_stage1_yoloe_tiled_detect.py`: Chạy chế độ **Prompt-Free 100%** (tùy chọn `--prompts` mở rộng sau nếu muốn). *Ghi nhận thực nghiệm quan trọng:* `yoloe-26s-seg-pf.pt` trong `ultralytics 8.4.90` bị lỗi `Half != float` ở `process_mask_native` khi bật FP16 và ở FP32 sinh nhiễu `score = 1.00` kèm nhãn sai (`swab=3695`, `razor blade=753`, `remove=660`), nên đã loại bỏ và chuẩn hóa sang **`yoloe-11s-seg-pf.pt`** (FP32, `conf=0.15`, `iou=0.55`, `imgsz=640`).
    - **Kết quả chạy thực tế trên 56 ảnh `1536×1536` (`stage1_summary.json`):** Tổng **`85.77s`** (`1.53s/góc`), đỉnh VRAM **`1.77 GB` (`1768.76 MB`)**, tổng **`2.027` instance (`36.20/góc`)** gồm `815` từ `global/both` và **`+1.212` `tile_only` (`+148.71%` Zoom-Tile Gain)**; riêng vật thể nhỏ (`small`, `< 1.5%` tiền cảnh) tăng **`+865` (`529 → 1.394`, `+163.52%`)**, `medium = 471`, `large = 162`, `314` lớp ngữ nghĩa Prompt-Free tự phát hiện.
    - **Kiểm định chất lượng (`mod_s1_02_audit_stage1.py`, `stage1_audit_report.json`):** **`passed = True`**, `56/56` ảnh đầy đủ, **`alpha_leak_pixels = 0`**, `oob_or_invalid_boxes = 0`, `area_mismatch_count = 0`; độ phủ tiền cảnh trung bình `97.36%` (36 góc toàn cảnh) và `90.15%` (20 góc cận).
    - **Trình xem & Playwright Edge QA (`mod_s1_03_build_stage1_viewer.py`, `stage1_detection_inspector.html`, `qa_stage1_inspector_screenshot.png`, `qa_stage1_modal_screenshot.png`):** `0` lỗi console/pageerror/network, `56/56` ảnh tải sạch, `2027/2027` bbox tương tác, `21` chip lọc động theo dữ liệu, kính lúp `2×` & chuyển 3 lớp ảnh (`Overlay / Original RGBA / Priority Map`) hoạt động chuẩn; HTTP server cổng `8788` đã tắt sạch, GPU VRAM = `0 MB`.
    - *Nhận xét trung thực chuyển tiếp Stage 2–4:* Ranh giới hình học mặt nạ rất sát các công trình, xe nhỏ trong hẻm/bãi xe và đám mây; do ảnh đầu vào là mô hình *low-poly* phẳng màu nên nhãn chữ Prompt-Free 4.585 lớp còn mang tính ước lượng hình dạng (`chair/cube` cho xe nhỏ, `dollhouse/pulpit/information desk` cho nhà, `umbrella/moon` cho mây) và đôi lúc xuất hiện mask bao toàn đảo `>94%`. Vì vậy Stage 2 sẽ chạy **thuần hình học** (không lọc/xóa lớp theo tên), và Stage 4 sẽ dùng **hình học `3D-First`** để tách vật thể độc lập trước khi bỏ phiếu nhãn.
  - **Nâng cấp Stage 1 v2 (`FastSAM-s.pt` Class-Agnostic 6 Khung + Khử Mép Ô + Lọc Mask Toàn Cảnh `<= 45%`) ✅:**
    - **Thư mục đầu ra riêng (bảo toàn v1):** `c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage1_detect_v2_fastsam\` (`01b_stage1_fastsam_6crop.py`, `02_compare_v1_yoloe_vs_v2_fastsam.py`).
    - Mở rộng `mod_s1_01_tiling_fusion.py` (`8/8` `--self-test` PASSED): thêm `include_center_tile=True` (`1 global + 4 ô góc + 1 ô trung tâm = 6 khung`), lọc bỏ mask `area_frac > 0.45`, và `drop_unrelieved_seam_cuts=True` xóa mảnh bị cắt dọc biên ô nội bộ.
    - **Kết quả A/B chính thức trên 56 ảnh (`v1_vs_v2_metrics.json`, `stage1_audit_report.json` = PASSED):**
      - `FastSAM-s.pt` chạy `395.16s` (`7.06s/góc`, đỉnh VRAM `3.55 GB`), phát hiện **`27.620` instance (`493.2/góc`, gấp `13.63×` bản v1)**, riêng vật thể nhỏ tăng **`19.42×` (`1.394 → 27.068`)**, Zoom-Tile Gain **`+205.09%`** (`+213.76%` trên vật thể nhỏ), **`alpha_leak_pixels = 0`**, **`0/56` mask trùm toàn cảnh (>45%)** (xóa sạch `55` blob của v1), biên cắt ô dọc giữa tâm giảm từ `20.16% → 12.58%` (cực đại `45.57% → 28.06%`).
      - Soi trực quan trên `stage1_v1_vs_v2_compare_poster.png` & `priority_maps/view_052.png`: bắt trọn gần như 100% ô tô bãi đỗ/đường phố, xe buýt vàng, từng tòa nhà, toàn bộ cây viền đảo & đám mây; vết cắt dọc giữa `view_052` biến mất hoàn toàn. Trình xem HTML `stage1_detect_v2_fastsam\stage1_detection_inspector.html` vượt qua Playwright Edge QA (`0` lỗi, `56/56` ảnh tải đủ, cổng `8789` đóng sạch, GPU VRAM = `0 MiB`).

- **Kiến Trúc & Kế Hoạch Tổng Quát 0% Hard-Code Triển Khai Tiếp (Stage 2 → Stage 5):**
  - **Nguyên tắc cốt lõi:**
    1. **`3D-First` Object Separation (Tổng quát mọi cảnh):** Không ghép đối tượng đa góc bằng ngoại hình 2D và không hard-code độ cao/tên lớp theo cảnh thành phố. Stage 4 tự tìm **bề mặt đỡ liên thông lớn nhất** (*Dominant Support Surface*: mặt đường, mặt bàn, sàn nhà — tự bỏ qua nếu không có đế phẳng), chạy **`3D Connected Components`** tách mọi cụm 3D rời nhau, sau đó chiếu 3D→2D qua `NVRTC Z-buffer` để bỏ phiếu nhãn và dùng `Multi-View Co-Mask Affinity` để chẻ vật thể chạm sát nhau.
    2. **Thuật toán Vector hóa `O(1)` theo số vật thể:** 1 lưới voxel Visual Hull GPU, 1 trường 3DGS, 1 lượt render depth NVRTC, 1 lượt TSDF + DCA + Marching Cubes, 1 lượt `xatlas` + nướng 1 Shared 4K Texture Atlas; cắt sub-mesh từng vật thể trong vài mili-giây.
  - **Stage 2 (`02_stage2_colmap_dca_blind.py`):** Chạy mù **thuần hình học** `COLMAP 4.2.1` CUDA (dùng mặt nạ tiền cảnh `alpha > 0` hoặc toàn ảnh, `.pgm` ROI, `first_octave=0`, `--Mapper.ba_min_num_residuals_for_cpu_multi_threading 2000`, `ba_global_max_num_iterations=35`) + `stochastic_dca_ryzen5.exe --full-reuse --no-warmup` (hàm Cauchy tự kháng ngoại lai, **không xóa mây/vật thể**) → đối chiếu `gt_eval\cameras_meta.json` (`56/56`, `fx_err < 0.5%`, `rot_mean < 0.1°`) + đóng gói `clean_colmap_scene\`.
  - **Stage 3 (`03_stage3_coarse_init_and_3dgs_v3.py`):**
    - *3a:* Khớp bề mặt đỡ chính (nếu có) + dựng Visual Hull GPU 1 lượt (`256×256×96`) qua 56 alpha mask + tăng mật độ điểm thô thích ứng theo `priority_maps/` cho các cụm/instance kích thước nhỏ (`small`, `< 1.5%` khung hình, **không phân biệt tên lớp**).
    - *3b:* `Brush` warm-start (`1280px`, `SH2`, `--max-splats 280000`, `--match-alpha-weight 0.25`) + Stage 2 v3 CUDA NVRTC (`GPU-QP2 + V5 + ABPG-g + Bregman KL`) kèm điều chuẩn độ phẳng bề mặt → `city_v3_hybrid.ply` (mục tiêu `>= 36 dB`, VRAM `<= 3.8 GB`).
  - **Stage 4 (`04_stage4_3d_object_separation.py`):** NVRTC kết xuất 56 bản đồ độ sâu trung vị (`~2.5s`), tự tách khối đế đỡ chính (Dominant Support Surface) + chạy `3D Connected Components` tách mọi vật thể rời trong 3D, bỏ phiếu nhãn 3D→2D qua Z-buffer từ `masks_2d/*.npz` (lọc bỏ mask toàn cảnh `area_frac > 0.50`) và chẻ cụm chạm nhau bằng Co-Mask Affinity → `city_segmented_splats.npz`, `objects_manifest.json`, `objects\splats\<obj_id>.splat`, `segmentation_3d_audit.png`.
  - **Stage 5 (`05_stage5_dca_mesh_quad_viewer.py`):** Tinh chỉnh giữ cạnh sắc Bài báo 3 DCA + TSDF/Marching Cubes GPU 1 lượt (`cuBLAS torch.bmm`, `tile=24, chunk=512`), truyền `object_id` sang tam giác, đóng nắp đáy phẳng tại bề mặt tiếp xúc cho vật thể tách rời, nén Planar-Aware QEM (`pyfqmr`, khóa cạnh sắc $z_e$, còn `~30k–65k` tris toàn cảnh), `xatlas` UV 1 lượt + Shared 4K `sRGB` Texture Atlas, và gộp tam giác đồng phẳng sang tứ giác (Quad-Dominant `.obj`) → xuất `lowpoly_city_modular.glb` (multi-node), `lowpoly_city_quad.obj`, thư mục riêng `objects\glb\` & `objects\obj_quad\`, và trình xem WebGL 2.0 Offline `lowpoly_city_interactive_viewer.html` (chuyển `3DGS ↔ Mesh .glb ↔ Wireframe`, **bộ lọc danh mục động sinh từ `objects_manifest.json`**, bấm chọn từng vật thể cô lập xoay 360°), kiểm chứng bằng Playwright Edge (`0` lỗi).

---

## 19. Hạng Mục 19 — YOLO-Guided Part-Aware 3D Point Cloud & Full Pure-DCA 3DGS (Bài Báo 2, 0% Brush) Trên Eastern Female Swordsman (HOÀN TẤT TRỌN BỘ 5 GIAI ĐOẠN ✅)
- **Thư mục làm việc cô lập & Dữ liệu đầu vào:**
  - Thư mục cô lập riêng: `c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_yolo_dca_3dgs\` (tuyệt đối không sửa `CPP_Stochastic_DCA\` và không sửa `stage2_v3_bregman_abpg_v5\`).
  - Tái sử dụng 36 ảnh `1536×1536` RGBA + camera/sparse COLMAP+DCA-BA (`1,178` điểm 3D) từ `eastern_swordsman_uniform36_4tier\`.
- **GĐ1 v1.2 (Đã đóng băng làm mốc đối chiếu trong `stage1_yolo\`):**
  - Single-model Text-Prompted `YOLOE` (`yoloe-11s-seg.pt 26.52 MB` + `MobileCLIPTS 573 MB`), `6/6 QA PASS`, `48.07s`, Peak VRAM `1,228 MB`, `92.29%` Cross-View, tách 4 phần (`person`, `sword`, `table`, `tree`).
- **GĐ1 + GĐ2 Hợp Nhất — Kiến Trúc Tổng Quát 3D-First (0% CLIP, 0% Hard-Code/Prompt, ĐÃ HOÀN TẤT ✅):**
  - **Thư mục & 6 module (`general_3d_decomp\`):** `mod_g01_photo_consistent_surface.py`, `mod_g02_pluggable_yolo_backends.py`, `mod_g03_general_3d_grouping.py`, `mod_g04_pointcloud_and_reproj.py`, `mod_g05_compare_visuals_and_viewer.py`, `01b_run_general_3d_decomp_benchmark.py`.
  - **Bề mặt 3D dùng chung (`8.69s`, Peak VRAM `581.5 MB`):** Visual Hull `192³` (`35/36` hits khoét sạch gầm bàn) → 2 pass GPU Photo-Consistency Space Carving (`3,209` voxel lõm bị gọt) → loại hốc kín trong ruột (`vis == 0`) còn `64,802` voxel bề mặt (`voxel_size = 1.036 cm`), `5,796` 3D Supervoxel (`18,554` cạnh) → lấy mẫu RGB trung vị trực tiếp `1536×1536` (`3.18s`) + trộn `940` điểm SIFT → **`65,742` điểm 3D thô** (`part_init_pointcloud.npz` & `.ply`).
  - **Benchmark 3 backend Ultralytics 0-CLIP (`59.80s` tổng, `FG Coverage = 100%`, `BG Leak = 0.000%`, khắc phục sạch mọi lỗ hổng của v1.2):**
    - **`yolo11n-seg.pt` (`5.90 MB`, `0 MB CLIP` — NGƯỜI DÙNG ĐÃ CHỌN LÀM ĐẦU VÀO GĐ3+):** `6.59s` (`5.46 FPS`, `62.1 MB` VRAM), `3.89s` gom cụm, **`2` khối sạch** (`Obj_1 person: 54.23% / 35,862 pts`, `Obj_2 bench: 45.77% / 29,880 pts`), **`99.97%` Cross-View**.
    - `FastSAM-s.pt` (`22.75 MB`, `0 MB CLIP`): `3.21s` (`11.23 FPS`, `121.4 MB` VRAM), `7` khối sạch, `99.51%` Cross-View.
    - `yoloe-11s-seg-pf.pt` (`26.65 MB`, `0 MB CLIP`): `3.24s` (`11.12 FPS`, `187.9 MB` VRAM), `9` khối, `99.45%` Cross-View.
  - **Đầu ra & Viewer (`general_3d_decomp\outputs\eastern_swordsman\`):** `yolo11n-seg\part_init_pointcloud.npz` (khóa cho GĐ3+), `benchmark_summary.json`, `general_3d_decomp_viewer.html` (WebGL 2.0 Explode Viewer, `node --check` PASS, Playwright Edge `0` lỗi, `124–144 FPS`).
- **GĐ3 — Pha 1 DCA Bài Báo 2 (`GPU-QP2 + Bregman KL + V5`, `0% Brush`, ĐÃ HOÀN TẤT ✅):**
  - **Thư mục & 5 module (`stage3_dca_phase1\`):** `mod_s3_01_init_loader.py`, `mod_s3_02_part_morton_and_reg.py` (CPU finite-diff self-test `rel_err = 1.105e-11`), `mod_s3_03_dca_phase1_solver.py`, `mod_s3_04_visuals_and_viewer.py`, `03_run_stage3_dca_phase1.py`.
  - **Cơ chế Pha 1:** Giữ nguyên đúng `65,742` điểm từ `yolo11n-seg`, tắt `SH` (`use_sh=False`), khóa dạng cầu gần đẳng hướng (`AR <= 1.60 → 1.80`), dùng `FastGpuQP2BregmanSh2Engine` (CUDA NVRTC) + `Part-Aware Morton Pairing` (`cross_part_pairs = 0`, `10,813` cặp `person` + `9,636` cặp `bench`) + `PartKnnStructureRegularizer` (`k=6`, `w_lap=20.0`, `w_anc=2.0`) + `Bregman KL Opacity` + `V5` chạy `18` bước `P1A @768px` + `18` bước `P1B @1024px`.
  - **Kết quả đo định lượng 36 góc `@1024px` (Trước Step 0 → Sau Step 36, `stage3_phase1_report.json`):**
    - `Objective Loss`: `0.05315 → 0.01634` (`-69.3%`, giảm `3.25×`).
    - `Full PSNR`: `21.437 → 30.339 dB` (**`+8.902 dB`**, RMSE giảm `2.79×` từ `0.08475 → 0.03041`).
    - `BBox-PSNR`: `17.763 → 26.621 dB` (**`+8.858 dB`**, RMSE giảm `2.77×` từ `0.12937 → 0.04666`).
    - `SSIM`: `0.8520 → 0.9455` (`1 - SSIM` giảm `2.71×`); `Alpha-IoU`: `0.8442 → 0.9734` (`1 - IoU` giảm `5.86×`).
    - `Tenengrad ratio vs GT`: `0.2310 → 0.6017` (`2.60×` sắc nét hơn); 4 tầng góc `T1/T2/T3/T4`: `30.53 / 30.26 / 30.24 / 30.41 dB`.
    - `Xê dịch 3D` $\|\Delta\mu_i\|$: trung bình `40.83 mm`, trung vị `32.52 mm`, p90 `83.66 mm`, max `252.93 mm` (`Obj_1 person`: `40.18 mm`; `Obj_2 bench`: `41.60 mm`).
    - `Độ chuẩn tối ưu & hiệu năng`: `36/36` bước chấp nhận (`0` loại, `17` V5), **`Max KKT = 1.00e-08`**, **`cross_part_pairs = 0`**, thời gian giải **`70.92s`** (`89.17s` tổng), Peak VRAM **`1,907.6 MB / 6.0 GB`**.
    - `Chẩn đoán hình học cuối Pha 1`: `rg_p50` co từ `8.91 → 3.19 mm`; có `10,219` đốm trong suốt (`op < 0.05`, chiếm `15.5%`, gồm `6,133` điểm tối) tạo lấm tấm khi hiển thị dạng điểm đặc ở viewer — sẽ bị cắt bỏ sạch ngay đầu GĐ4 (`prune`).
  - **Đầu ra chính (`stage3_dca_phase1\outputs\yolo11n_seg_phase1\`):** `stage3_phase1_adjusted.npz` (checkpoint khóa đầu vào cho GĐ4), `stage3_phase1_adjusted.ply`, `stage3_phase1_report.json`, `stage3_before_after_point_adjust.png`, `stage3_convergence_and_displacement.png`, `stage3_3d_displacement_heatmap_preview.png`, `stage3_phase1_morph_viewer.html` (`node --check` PASS, Playwright Edge `0` lỗi, `142 FPS`).
- **GĐ4 — Pha 2 Full Pure-DCA 3DGS (`0% Brush`, `SH2`, ĐÃ HOÀN TẤT ✅):**
  - **Thư mục & 4 module (`stage4_dca_phase2\`):** `mod_s4_01_part_densify_and_loader.py` (CPU self-test PASS), `mod_s4_02_dca_phase2_full_solver.py`, `mod_s4_03_visuals_and_audit.py`, `04_run_stage4_dca_phase2.py`.
  - **Cơ chế Pha 2 (100% Pure-DCA, 0% Brush):** Nạp `stage3_phase1_adjusted.npz` (`65,742` điểm) → cắt tỉa đốm chết đầu pha (`op < 0.04`: `65,742 → 56,918` đốm sạch: `31,300` person + `25,618` bench) → mở khóa toàn bộ `13D` Gaussian dị hướng (`AR <= 5.0`) + `24D SH2` (`use_sh=True`) + `GPU-QP2 + Bregman KL Opacity + V5 + ABPG-g (gamma=2)` trên đủ 36 góc `@1024px` theo 3 pha kế tiếp (`P2A 24u: 56.9k → 115k`, `P2B 30u: 115k → 185k`, `P2C 36u polish: 185k`) với **`densify_and_prune_part_aware`** kế thừa `instance_id` cho mọi đốm con (`Obj_1 person: 104,614`, `Obj_2 bench: 80,386`, `8` lần refresh Morton, **`cross_part_pairs = 0`**).
  - **Kết quả đo định lượng 36 góc `@1024px` (`stage4_phase2_report.json`):**
    - **Full PSNR:** `21.437 (Init) → 30.339 (Pha 1) → 38.283 dB (Pha 2)` (**`+16.846 dB`** so với Init PC, **`+7.944 dB`** so với Pha 1).
    - **BBox-PSNR:** `17.763 → 26.621 → 34.566 dB` (`+16.803 dB`) · **SSIM:** `0.8520 → 0.9455 → 0.98576` · **Alpha-IoU:** `0.8442 → 0.9734 → 0.97985` · **Tenengrad ratio vs GT:** `23.10% → 60.17% → 85.99%`.
    - **Theo 4 tầng góc (`T1/T2/T3/T4`):** `38.518 / 37.924 / 37.978 / 39.198 dB` (góc đáy `T4 -38°` đạt `39.20 dB`, `BBox 35.56 dB`).
    - **So sánh đối chuẩn (Head-to-Head):**
      - Vượt **Pure-DCA v1 (`31.546 dB / 575.8s`, `13k` đốm, `0% Brush`)**: **`+6.737 dB`** và nhanh hơn `1.29×` (`445.79s` vs `575.80s`).
      - Vượt **Stage 2 v3 Hybrid (`36.880 dB / 318.25s`, có Brush)**: **`+1.403 dB`** dù hoàn toàn **0% Brush**!
      - Tiệm cận sát **Brush 4400 SH3 trên `uniform36` (`38.404 dB / 1006.26s`, `280k` đốm)** chỉ kém `0.121 dB`, trong khi nhanh hơn **`2.26×`**, dùng ít hơn **`1.51×`** số đốm (`185k` vs `280k`), **0% Brush**, và bảo toàn hoàn toàn nhãn khối 3D YOLO (`cross_part_pairs = 0`).
    - **Độ chuẩn tối ưu & phần cứng:** `90` cập nhật (`26/30` nhóm chấp nhận), **`Max KKT = 1.00e-08`**, **`cross_part_pairs = 0`**, `op_med = 0.350`, `rg_p50 = 3.39 mm`, thời gian giải **`445.79s`** (`466.09s` wall gồm eval + poster), Peak VRAM **`2,757.9 MB / 6.0 GB`**.
  - **Đầu ra chính (`stage4_dca_phase2\outputs\yolo11n_seg_phase2\`):** `stage4_pure_dca_3dgs.ply`, `stage4_pure_dca_3dgs.splat`, `stage4_pure_dca_3dgs.npz`, `stage4_phase2_report.json`, `stage4_progression_poster.png` (6×5 tight-crop, đã soi trực quan), `stage4_convergence_and_benchmark.png` (2×2 biểu đồ hội tụ & đối chuẩn, đã soi trực quan).
- **GĐ5 — Trình Xem WebGL 2.0 Offline Hợp Nhất 3 Giai Đoạn & Kiểm Định QA (`stage5_3stage_viewer\`, ĐÃ HOÀN TẤT ✅):**
  - **3 module:** `mod_s5_01_pack_3stages.py` (CPU self-test PASS, sai số FP16 micro-splat `0.029%`), `mod_s5_02_webgl2_3stage_html.py`, `05_build_stage5_3stage_viewer.py`.
  - **Đầu ra (`stage5_3stage_viewer\outputs\yolo11n_seg_3stage\`):** `stage5_3stage_unified_viewer.html` (`18.08 MB` tự chứa offline, `65,742 / 61,565 / 184,944` đốm, chuẩn `#version 300 es`, đủ `precision highp float/int`, 0 `bitfieldExtract`, `cov_scale` thích ứng, SH2 đầy đủ, rèm kéo 50/50 3 giai đoạn, bật/tắt cô lập từng khối `Obj_1 person` / `Obj_2 bench`, 36 camera frustums, 6 góc preset, bảng thông số & thời gian full pipeline).
  - **Kiểm định QA (`stage5_viewer_qa_report.json`, `qa_stage5_3stage_viewer_sheet.png`):** `node --check` PASS, Playwright Edge headless **`passed = True`**, **`console_errors = 0`**, **`page_errors = 0`**, **`gl_error = 0`**, **`110.1 FPS`** (đơn Pha 2: `115.6 FPS`, split 50/50: `106.2–112.5 FPS`, cô lập `Obj_1 person`: `143.9 FPS`), thời gian đóng gói viewer `2.10s`, QA `8.69s` (tổng GĐ5 `11.09s`), GPU VRAM trả về `0 MiB`.
- **Tổng Thời Gian Chạy Full Pipeline (`0% Brush`, từ 36 ảnh `1536×1536` đến Trình Xem WebGL 2.0 3 Giai Đoạn):**
  - **Lõi tính toán (Compute Core — không tính thời gian vẽ poster/QA):** `13.94s` (GĐ0 COLMAP+DCA-BA) + `26.16s` (GĐ1-2 YOLO11n-seg + 3D Carving + Supervoxel) + `70.92s` (GĐ3 Pha 1 DCA) + `445.79s` (GĐ4 Pha 2 Full Pure-DCA 3DGS) + `2.10s` (GĐ5 đóng gói HTML Viewer) = **`558.91s` (`9 phút 18.9 giây`)**.
  - **Toàn trình End-to-End (gồm mọi poster đối chứng, xuất tệp trung gian & Playwright QA):** `13.94s` + `26.16s` + `89.17s` + `466.09s` + `11.09s` = **`606.45s` (`10 phút 06.5 giây`)** — nhanh hơn `1.68×` so với riêng Brush 4400 (`1006.26s`, chưa tính COLMAP/viewer) trong khi đạt `38.283 dB` (`0% Brush`) và có đầy đủ phân tách khối 3D từ YOLO11n-seg!

---

## 20. Hạng Mục 20 — Phương Án B (Hybrid Zoom 1536px + Fast Brush Split/Clone/Prune + Paper V5/GPU-QP2/ABPG-g/Bregman + 3D-First Micro-Splat Parts + Unclipped WebGL 2.0) (HOÀN TẤT ✅)
- **Thư mục làm việc cô lập mới:** `c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts\` (tuyệt đối không sửa mã gốc `CPP_Stochastic_DCA\`, `stage2_v3_bregman_abpg_v5\`, hay `eastern_swordsman_yolo_dca_3dgs\`).
- **Xây dựng song song bởi 5 Subagent (`Model = pro`):**
  - Thời gian viết & kiểm thử CPU song song 5 module (`mod_b01`..`mod_b05` + `run_planB_full_pipeline.py`): **`684.0s`** (`0` xung đột file, `run_planB_full_pipeline.py --dry-run-check` → `ALL 5 MODULES PASS`).
- **Bảng thời gian thực thi tuần tự trên RTX 3050 6GB (`Plan B v3`, GPU sạch `0 MiB` trước khi chạy):**
  - **Stage 1 (`mod_b01`):** Kiểm chứng & nạp bộ `multiscale36` (20 góc toàn thân + 16 góc Zoom cận cảnh `@1536×1536` RGBA, `2,352` điểm SIFT COLMAP+DCA-BA): **`1.989s`**.
  - **Stage 2a (`mod_b01`):** Chạy `brush_app.exe` (`2,900` bước `@1280px`, `SH2`, `43` chu kỳ Split/Clone/Prune, `max_splats=275,000`): **`207.587s`** + lọc đốm ma (`op < 0.020`, `275,000 → 256,511` micro-splats) **`0.528s`** → seed `@1024px`: `PSNR = 35.682 dB`, `Tenengrad = 84.77%`, `rg_p50 = 1.807 mm`, `op_med = 0.1331`.
  - **Stage 2b (`mod_b02` — Bài báo V5 + GPU-QP2 + ABPG-g + Bregman KL):** **`9.811s`** VRAM pack + **`137.456s`** tối ưu 2 pha zero-paging (`+0.887 dB` & `+2.10%` Tenengrad so với seed, `Max KKT = 1.00e-08`, Peak VRAM **`3,416.0 MB / 6.0 GB`**):
    - *Pha 1 (`P1_V5_QP2_Full36_1536_EdgeLock`):* `6` bước toàn bộ 36 góc `@1536×1536` (`54.215s`, `0%` rollback, Peak `2,824.2 MB`, `mon1536 PSNR: 35.683 → 36.204 dB`).
    - *Pha 2 (`P2_V5_QP2_Full36_1024_PeakPSNR`):* `18` bước `@1024×1024` (`88.850s`, `4/6` nhóm chấp nhận, Peak `3,416.0 MB`, `mon1024 PSNR: 35.955 → 36.917 dB`).
  - **Lõi tính toán (`Stage 1 + 2a + 2b`):** **`357.371s` (`5m 57.4s`)** — nhanh hơn **`1.410×`** so với bản 36 ảnh cũ (`503.74s`) và **`1.558×`** so với Pure-DCA (`556.81s` core / `558.91s` có viewer).
  - **Stage 3 (`mod_b03` — Tách vật thể 3D-First trực tiếp trên `256,511` Micro-Splats):** **`17.890s`** (NVRTC depth `20` góc `@512px` `1.045s` + lưới micro-voxel `256³` `93,932` voxel / `600` supervoxel `4.377s` + `FastSAM-s` ra **`7` bộ phận** `7.587s` + `YOLO11n-seg` ra **`4` vật thể** [`person`, `potted plant`, `2× bench`] `1.315s` + làm mịn biên k-NN `k=12` `0.825s`) → **`core + parts = 375.261s`**.
  - **Stage 4 (`mod_b04` — Unclipped `rgb_dc` WebGL 2.0 Viewers + Playwright QA):** **`22.958s`** (xuất `planB_v5_1536.splat` `8.21 MB`, `planB_v5_1536_parts_viewer.html` `18.57 MB` đạt **`91.3 FPS`**, `planB_vs_baselines_split_viewer.html` `54.18 MB` đạt **`77.3–80.8 FPS`**; giữ nguyên dải động `rgb_dc ∈ [-0.040, +1.261]` trước khi cộng SH2, adaptive FP16 `cov_scale = 1,048,576×`, `node --check` PASS, Playwright Edge **`QA_PASS = True`**, `glError = 0`, `0` lỗi console/page).
  - **Stage 5 (`mod_b05` — Poster đối chứng & Báo cáo tổng hợp):** **`18.156s`** (`planB_closeup_sharpness_poster.png`, `planB_3d_parts_and_convergence_poster.png`) + Stage 2b eval `19.585s` → **Tổng E2E: `435.960s` (`7m 16.0s`)**.
- **Kết quả đo chuẩn 36 góc `@1024px` (`multiscale36`, `bg = 0.12`, `planB_master_report.json`):**
  - `Full PSNR = 36.569 dB` (**`+1.013 dB`** vs Old 36 `35.556 dB`, `-0.311 dB` vs `v3 Hybrid = 36.880 dB` do Stage 2a bắt đầu thấp hơn `0.35 dB` ở `2900` vs `3000` bước) · `BBox-PSNR = 34.050 dB` · `SSIM = 0.98118` · `Alpha-IoU = 0.98957` · `Tenengrad = 86.87%` (cận cảnh `view_022_close_face` đạt `Ten = 84.2%`, nhỉnh hơn `+0.3%` so với `v3 Hybrid = 83.9%`).
  - `Toàn thân (20 góc): 36.978 dB` · `Cận cảnh Zoom (16 góc): 36.058 dB` (`close_face = 36.785 dB`, `close_plum_table = 35.331 dB`) · `Mặt sau: 36.789 dB`.
  - Hình học đốm cuối: `rg_p50 = 1.804 mm`, `rmax_p50 = 7.628 mm`, `rmin_p50 = 0.502 mm`, `op_med = 0.1331`, `frac(rgb_dc > 1) = 3.44%`.
- **Tệp đầu ra chính:** `planB_master_report.json`, `planB_closeup_sharpness_poster.png`, `planB_3d_parts_and_convergence_poster.png`, `stage3_parts\planB_v5_1536_parts.npz`, `stage4_viewers\planB_v5_1536_parts_viewer.html`, `stage4_viewers\planB_vs_baselines_split_viewer.html`, `stage4_viewers\planB_webgl_qa_sheet.png`.

---

## 21. Hạng Mục 21 — Stage 5: Tạo Mesh & Xuất `.GLB` 4K Chuẩn Sloyd Bằng Bài Báo 3 DCA (`Surfel -> 2.5D Depth -> Full-3D Mesh Normal-Crease DCA + Hard-Edge Split`) Trên Phương Án B ✅
- **Thư mục cô lập riêng:** `c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts\stage5_paper3_mesh_glb\` *(tuyệt đối không sửa `CPP_Stochastic_DCA\` hay Stage 1–4; tái sử dụng trực tiếp `planB_v5_1536.ply` `256,511` đốm + `planB_v5_1536_parts.npz`)*.
- **Kiến trúc 5 module + điều phối tuần tự (`run_stage5_mesh_pipeline.py`):**
  1. **`mod_m01_dca_surfel_and_depth.py` (`44.78s`, Peak VRAM `1,968.3 MB`):**
     - Lọc Visual Hull 36 góc (`256,511 → 256,342` đốm) + đồ thị $k=7$ khóa ranh giới bộ phận (`1,111,143` cạnh nội bộ, loại bỏ `3,414` cạnh bắc cầu qua nhãn `yolo_id`).
     - **Bài báo 3 Tầng 1 (Part-Aware Surfel-DCA `E(n, mu, z)`):** sai số đồng nhất thức tách DC = **`1.16e-10`**, giảm đơn điệu `-35.72%`.
     - **Bài báo 3 Tầng 2 (NVRTC Median Depth `36×1024²` + 5×5 Repair + 2.5D Depth-DCA):** vá `1,092,798` pixel xuyên, giải mini-batch `6` góc (`563.2 MB` VRAM), sai số DC = **`5.68e-14`**, giảm đơn điệu `-27.4%`.
  2. **`mod_m02_surface_extraction.py` (`26.99s`, Peak VRAM `655.5 MB`):**
     - Chuyển từ COLMAP Poisson (`trim=7.2` + thin-box bị lỗ bàn/váy và vỏ kép `Z-fighting`, `220.2s`, `PSNR 24.16 dB`) sang **Single-Volume Fine Visual-Hull GPU TSDF (`4.0 mm` voxel, lưới `463×366×398`, không hard-code vật thể)** kèm **Single-Field Thin-SDF Union** (`opac >= 0.25` chỉ tại vùng `w_sum <= 1e-4` bên trong Visual Hull) → Gaussian `sigma=0.70` → Marching Cubes `1,953,442` mặt → QEM `pyfqmr` gọn về **`199,188` mặt (`98,563` đỉnh)** + định hướng pháp tuyến theo 36 camera (`mean_visible_dot = 0.3317`). Triệt tiêu 100% lỗ hổng mặt bàn/tà áo & giữ cành hoa mai 2–3 mm.
  3. **`mod_m03_paper3_3d_mesh_dca.py` (`6.34s`, Peak VRAM `127.8 MB`):**
     - **Bài báo 3 Tầng 3 (Full-3D Mesh Normal-Crease DCA `E(N, z) = G - H` trên `199k` mặt + GPU PCG Normal-Snap + Taubin khóa cạnh `(1-z_e^*)^2` + Hard-Edge Normal Split + Truyền nhãn bộ phận khóa theo cạnh sắc):**
       - Sai số đồng nhất thức DC = **`2.91e-11`**, giảm đơn điệu `906k → 207k`.
       - Giảm nhiễu pháp tuyến vùng trơn **`-21.24%`** (`22.174° → 17.465°`), giữ & tăng sắc độ gập tại **`55,348` cạnh sắc (`z_e* >= 0.5`)** (`74.591° → 76.033°`).
  4. **`mod_m04_xatlas_difftex_glb.py` (`50.89s`, Peak VRAM `3,127.6 MB`):**
     - Trải UV `xatlas` cô lập theo bộ phận (`person` weight `1.25`), nướng Top-4 Z-buffer `(fx/z)^2 cos^2`, tối ưu Texture 4K khả vi `140` bước (`L1 + Sobel`), vá hốc cô lập bộ phận + giãn biên `8 px` → `m4_glb_export\atlas_4k_srgb.png` (`4096×4096` RGB).
     - Chuyển chuẩn `Z-up → Y-up` (`y_min = 0.0`) và xuất **3 file `.glb` hợp lệ 100% (`validate_glb_for_sloyd = True`, `0` lỗi, `0` cảnh báo, `has_color_0 = False`, `max_normal_unit_error = 1.1e-7`, `UV ∈ [0.00098, 0.99895]`):**
       - `planB_paper3_unified.glb` (`33.66 MB`, `199,183` tris, `202,503` verts, 1 node `EasternSwordsman_Paper3_Unified`).
       - `planB_paper3_multipart_yolo4.glb` (`33.66 MB`, `199,183` tris, 4 node: `person`, `potted_plant`, `bench_1`, `bench_2`).
       - `planB_paper3_multipart_fastsam7.glb` (`33.75 MB`, `199,183` tris, 7 node: `part_1`..`part_7`).
  5. **`mod_m05_audit_and_mesh_viewer.py` (`30.26s`, Peak VRAM `806.3 MB`):**
     - **Tổng thời gian toàn tuyến Stage 5 Mesh (`M1..M5`):** **`159.26s` (`2m 39.3s`)**, Đỉnh VRAM **`3,127.6 MB / 6.0 GB`**.
     - **Đánh giá 36 góc `@1024px` (`bg = 0.12`, so với GT):** `Full PSNR = 25.405 dB` (`Toàn thân 20 góc: 27.685 dB`, `view_009 = 28.83 dB`), `BBox-PSNR = 22.891 dB`, `Interior PSNR = 22.833 dB` (lệch do diffuse baseColor tĩnh so với phản xạ `SH2`), `Rim MSE = 52.22%` (viền 1–2 px Z-buffer cứng), `SSIM = 0.88311`, **`Alpha-IoU = 0.95695`**, **`Tenengrad = 1.1076`**.
     - **Trình xem Offline WebGL 2.0 & Kiểm định Playwright Edge (`stage5_viewers\planB_paper3_mesh_viewer.html`, `53.80 MB`):** đạt **`131.03 FPS`**, `node --check = PASS`, **`QA = True` (`0` lỗi console/page/WebGL)**, hỗ trợ PBR 4K / MatCap Before-After / Split 50-50 / Crease Map $z_e$ / Wireframe / 3D Parts Explode (`YOLO-4` & `FastSAM-7`).
     - **Poster kiểm định trực quan:** `stage5_paper3_matcap_crease_poster.png`, `stage5_mesh_vs_3dgs_pbr_poster.png`, `stage5_webgl_qa_sheet.png`, `stage5_master_report.json`.
