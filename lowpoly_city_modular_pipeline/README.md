# Lowpoly City — Modular 3D Map Reconstruction Pipeline (Stage 0 → Stage 5)

Pipeline tái tạo bản đồ 3D đa đối tượng **tổng quát 100% (0% hardcode ngữ nghĩa cảnh)** từ ảnh chụp đa góc / đa cự ly trên đối tượng chuẩn **Lowpoly City** (`56` góc `1536×1536` RGBA) đến xuất **`.glb` đa node modular, Quad `.obj`, Atlas `4096×4096` sRGB, 205 đối tượng `.splat`/`.glb`/`.obj` tách rời** và **Trình xem tương tác 100% Offline WebGL 2.0 (`108–137 FPS`)**.

> **Lưu ý tệp nặng không đẩy lên GitHub:** Theo giới hạn dung lượng Git, các tệp trung gian thô (`*.npz`, `*.ply`, `weights/*.pt`, `masks_2d/`, `clean_colmap_scene/`, `capture_1536/images/`, `_browser_cache/`) được loại trừ trong `.gitignore`. Toàn bộ mã nguồn (`.py`, `.cu`), báo cáo (`.md`, `.json`), poster kiểm định (`.png`), trình xem tương tác WebGL 2.0 (`.html`), tệp master `.glb` / Quad `.obj` / Atlas 4K và đầy đủ `205` tài nguyên rời từng đối tượng (`.splat`, `.glb`, `.obj`) đều có mặt đầy đủ tại nhánh này.

---

## Tổng Quan Kết Quả Từng Giai Đoạn (`Stage 0 → Stage 5`)

| Giai đoạn | Công nghệ cốt lõi | Kết quả định lượng đã kiểm chứng | Báo cáo / Trình xem |
| :--- | :--- | :--- | :--- |
| **Stage 0** (`capture_1536/`) | Tự động chụp quỹ đạo cầu + tách nền kép Đen/Trắng RGBA | `56/56` khung hình `1536×1536` RGBA sạch nền (`corner_alpha_max = 0`), kiểm định toàn vẹn `PASSED` | [lowpoly_city_capture_inspector.html](lowpoly_city_capture_inspector.html) |
| **Stage 1 v2** (`stage1_detect_v2_fastsam/`) | `FastSAM-s.pt` 6-crop tiling không phụ thuộc nhãn (class-agnostic) | `27,620` mặt nạ đối tượng (`493.2` mặt nạ/góc), vùng cận `zoom_tile_gain = +205.09%`, thời gian `395.16s` | [stage1_detection_inspector.html](stage1_detect_v2_fastsam/stage1_detection_inspector.html) |
| **Stage 2** (`stage2_sfm/`) | `COLMAP 4.2.1 CUDA` + `C++ Stochastic DCA-BA` (`SO(3) × R^3`) | Ghép mù `50/56` góc (`4,580` điểm 3D), sai số tiêu cự **`0.1938%`**, sai số xoay trung bình **`0.0479°`** (`0.515s` C++ DCA-BA), tổng `37.00s` | [stage2_summary.json](stage2_sfm/stage2_summary.json) |
| **Stage 3 A1** (`stage3_v5_dca_a1/`) | `Brush 800×800` (`158.44s`) + `V5_DCA` SH2 CUDA (`598.44s`) | `242,015` đốm `SH2` hoạt động, PSNR 50 góc **`36.473 dB`**, SSIM **`0.9835`**, Alpha-IoU **`0.9975`**, 20 góc cận **`34.788 dB`** (`+1.340 dB`), KKT `1.00e-8` | [STAGE3_A1_V5_DCA_REPORT.md](stage3_v5_dca_a1/STAGE3_A1_V5_DCA_REPORT.md) · [lowpoly_city_a1_before_vs_after_viewer.html](stage3_v5_dca_a1/lowpoly_city_a1_before_vs_after_viewer.html) |
| **Stage 4** (`stage4_object_sep/`) | `3D-First` Support-Plane RANSAC + Z-buffer CUDA Depth + Multi-View Co-Mask Affinity | Bảo toàn **`100%`** (`242,015 / 242,015` đốm) thành **`205` đối tượng** (`1` base support + `181` grounded + `23` elevated), độ nghiêng mặt nền `1.0982°`, Co-Mask cắt `580` cạnh (`5` cụm), tổng **`126.16s`**, **`108.81 FPS`**, QA **`16/16 PASS`** | [STAGE4_3D_FIRST_REPORT.md](stage4_object_sep/STAGE4_3D_FIRST_REPORT.md) · [lowpoly_city_stage4_objects_viewer.html](stage4_object_sep/lowpoly_city_stage4_objects_viewer.html) |
| **Stage 5** (`stage5_mesh_export/`) | GPU Visual-Hull TSDF + `cuBLAS torch.bmm` + Paper 3 2.5D/3D DCA + Bottom-Cap + QEM/Quad + 4K Diff-Tex | Lưới modular `205/205` node (`100%` coverage), **`113,890` tris** (`13,017` quads thực + `87,856` res tris, đóng đáy `178` khối), giảm năng lượng DCA đơn điệu (`-31.15%` / `-61.62%`), `.glb` **`24.85 MB`**, Quad `.obj` **`26.40 MB`**, Alpha-IoU 50 góc **`0.9750`** (PSNR `22.660 dB`), **`137.36 FPS`**, **`7/7` Audit & `19/19` QA PASS** (`592.23s`) | [STAGE5_MODULAR_MESH_REPORT.md](stage5_mesh_export/STAGE5_MODULAR_MESH_REPORT.md) · [lowpoly_city_stage5_modular_viewer.html](stage5_mesh_export/lowpoly_city_stage5_modular_viewer.html) |

---

## Ảnh Kết Quả Kiểm Định Trực Quan

| Stage 4 — Phân Tách 3D-First & Co-Mask (`205` Đối Tượng) | Stage 4 — Bảng Kiểm Định WebGL 2.0 (`108.81 FPS`) |
| :---: | :---: |
| ![Stage 4 Segmentation](stage4_object_sep/segmentation_3d_audit.png) | ![Stage 4 WebGL QA](stage4_object_sep/qa_stage4_webgl_audit_sheet.png) |

| Stage 5 — Topo Lưới & 7/7 Quality Gates (`PASS`) | Stage 5 — Bảng Kiểm Định WebGL 2.0 Hybrid (`137.36 FPS`) |
| :---: | :---: |
| ![Stage 5 Mesh Audit](stage5_mesh_export/stage5_mesh_and_topology_audit.png) | ![Stage 5 WebGL QA](stage5_mesh_export/qa_stage5_webgl_audit_sheet.png) |

---

## Trình Xem Tương Tác Offline (`#version 300 es`, Zero CDN)

Mở trực tiếp các file `.html` sau bằng **Microsoft Edge** hoặc **Google Chrome** sau khi clone:

- **Stage 5 — Hybrid 3DGS SH2 ↔ Modular `.glb` ↔ Quad Wireframe (205 Đối tượng, Explode / Hide Base / Isolate):**  
  [`stage5_mesh_export/lowpoly_city_stage5_modular_viewer.html`](stage5_mesh_export/lowpoly_city_stage5_modular_viewer.html) (`34.79 MB`, `137.36 FPS`)
- **Stage 4 — `3D-First` Modular 3DGS (`205` Đối tượng, SH2 / Object IDs / Hybrid / Explode):**  
  [`stage4_object_sep/lowpoly_city_stage4_objects_viewer.html`](stage4_object_sep/lowpoly_city_stage4_objects_viewer.html) (`17.34 MB`, `108.81 FPS`)
- **Stage 3 A1 — So sánh Kéo Rèm 50/50 `Brush 800` vs `V5_DCA SH2`:**  
  [`stage3_v5_dca_a1/lowpoly_city_a1_before_vs_after_viewer.html`](stage3_v5_dca_a1/lowpoly_city_a1_before_vs_after_viewer.html) (`32.08 MB`) · [`lowpoly_city_a1_v5_dca_50cams_viewer.html`](stage3_v5_dca_a1/lowpoly_city_a1_v5_dca_50cams_viewer.html) (`16.09 MB`)
- **Stage 0 & 1 & 2/3a — Bộ kiểm tra ảnh chụp, mặt nạ FastSAM và đám mây điểm khởi tạo:**  
  [`lowpoly_city_capture_inspector.html`](lowpoly_city_capture_inspector.html) · [`stage1_detect_v2_fastsam/stage1_detection_inspector.html`](stage1_detect_v2_fastsam/stage1_detection_inspector.html) · [`stage3a_init_pc/lowpoly_city_init_pc_viewer.html`](stage3a_init_pc/lowpoly_city_init_pc_viewer.html)

---

## Tài Nguyên 3D Đã Xuất (Master & 205 Đối Tượng Rời)

- **Master Multi-Node glTF 2.0 (`205` nodes, Atlas 4K sRGB nhúng):** [`stage5_mesh_export/lowpoly_city_modular.glb`](stage5_mesh_export/lowpoly_city_modular.glb) (`24.85 MB`)
- **Master Quad-Dominant Wavefront OBJ + MTL + 4K Atlas PNG:**  
  [`stage5_mesh_export/lowpoly_city_quad.obj`](stage5_mesh_export/lowpoly_city_quad.obj) (`26.40 MB`) · [`stage5_mesh_export/lowpoly_city_quad.mtl`](stage5_mesh_export/lowpoly_city_quad.mtl) · [`stage5_mesh_export/atlas_4k_srgb.png`](stage5_mesh_export/atlas_4k_srgb.png) (`16.52 MB`)
- **Tài nguyên tách rời từng đối tượng (`205` đối tượng = `1` support + `181` grounded + `23` elevated):**
  - `stage4_object_sep/objects/splats/` (`205` tệp `.splat` 3DGS chuẩn 32-byte)
  - `stage5_mesh_export/objects/glb/` (`205` tệp `.glb` độc lập kèm texture cắt gọn)
  - `stage5_mesh_export/objects/obj_quad/` (`205` tệp Quad `.obj`)

---

## Cấu Trúc Mã Nguồn Chính

```text
lowpoly_city_modular_pipeline/
├── 00_capture_lowpoly_city_56.py              # Stage 0: Chụp quỹ đạo 56 góc đa tầng & tách nền RGBA
├── mod_01_city_camera_plan.py                 #          Lập lịch camera cầu + 4 góc phần tư cận cảnh
├── mod_02_audit_coverage_occlusion.py         #          Kiểm định độ phủ & che khuất
├── mod_03_build_capture_gallery_viewer.py     #          Trình xem gallery WebGL/HTML
├── stage1_detect_v2_fastsam/                  # Stage 1: FastSAM-s 6-crop prompt-free 2D masks
├── stage2_sfm/                                # Stage 2: COLMAP CUDA + C++ Stochastic DCA-BA
├── stage3a_init_pc/                           # Stage 3a: Khởi tạo đám mây điểm MVS + FastSAM
├── stage3_v5_dca_a1/                          # Stage 3: Brush 800x800 + V5_DCA SH2 CUDA 1024px
├── stage4_object_sep/                         # Stage 4: 3D-First Object Separation + Co-Mask
│   ├── stage4_depth_zbuf_kernels.cu           #          CUDA NVRTC Median Depth & Z-buffer Voting
│   ├── mod_s4_01_depth_and_voting.py          #          Chiếu Z-buffer 50 góc & lọc mask khổng lồ
│   ├── mod_s4_02_3d_first_segmentation.py     #          RANSAC mặt nền + 3D CC + Co-Mask splitting
│   ├── mod_s4_03_audit_and_posters.py         #          Kiểm định & xuất poster 300 DPI
│   ├── mod_s4_04_build_s4_viewer.py           #          Trình xem WebGL 2.0 205 đối tượng
│   ├── mod_s4_05_playwright_qa.py             #          Playwright Edge WebGL 2.0 QA (16/16 PASS)
│   └── 04_run_stage4_pipeline.py              #          Bộ điều phối Stage 4
└── stage5_mesh_export/                        # Stage 5: Modular Mesh, 4K Atlas, GLB & Quad OBJ
    ├── mod_s5_01_tsdf_mc_and_dca.py           #          Visual-Hull TSDF + cuBLAS torch.bmm + Paper 3 DCA
    ├── mod_s5_02_modular_split_cap_qem.py     #          Tách đối tượng + Bottom-Cap + QEM + Quad pairing
    ├── mod_s5_03_atlas_glb_and_obj.py         #          4K Diff-Tex + Multi-Node .glb + Quad .obj
    ├── mod_s5_04_build_s5_viewer.py           #          Trình xem Hybrid 3DGS ↔ Mesh ↔ Wireframe
    ├── mod_s5_05_audit_qa_and_report.py       #          Kiểm định 3D/50 góc + Playwright QA (19/19 PASS)
    └── 05_run_stage5_pipeline.py              #          Bộ điều phối Stage 5
```
