# Simple Japanese Tree — Stage 3 Mesh Reconstruction (0% Deep Learning)

Chuỗi tái tạo mesh **100% thuần toán học (0% Deep Learning)** từ dữ liệu đa góc nhìn của mô hình [*Simple Japanese Tree*](https://sketchfab.com/3d-models/simple-japanese-tree-07073d2c174343ad86b7c53bc30055e0) (12 ảnh toàn cây `512×512` + 6 ảnh cận train `768×768` + 2 ảnh cận holdout `close_03`, `close_07` tuyệt đối không rò rỉ vào tối ưu).

- **Bản chính (Reference):** **`v3.1 Baseline (MT + Paper 3 DCA)`** — giữ cân bằng tốt nhất giữa độ kín (`0/0` watertight), độ nét texture (`All-20 29.11 dB / Holdout 25.07 dB`) và đường bao (`Holdout IoU 0.9674`).
- **Chuỗi thực nghiệm cô lập (`Exp 1 → Exp 3 v2`):** Đánh giá các hướng thuần toán (song ánh `3DGS ↔ Mesh`, hậu xử lý phẳng `2D RGB + QEF + QEM`, và tái tạo trực tiếp `Solid SDF + Red-Black GPU 3D Normal DCA + Manifold Dual Contouring`).

---

## Bảng So Sánh Định Lượng Đã Kiểm Chứng

*Nguồn số liệu đối chiếu:* [`docs/CHECKPOINT_RESUME.md`](../docs/CHECKPOINT_RESUME.md) (mục 6). Cấu hình: Ryzen 5 7640HS, 16 GB RAM, RTX 3050 6GB.

| Biến thể | `V / F` | `Genus` | `smooth_rms_deg` | `q < 0.1` | `Holdout IoU` | `All-20 / Holdout PSNR` | `GLB size / open_edges` | Core runtime & peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v3.1 Baseline (`MT+DCA`)** | `81,380 / 162,832` | `19` | `23.03°` | `4.83%` | `0.9674` | **`29.11 / 25.07 dB`** | `11.80 MB / 0` | `31.41s` (MT) + `55.64s` (Bake+QA) / `1.24 GB` |
| **Exp 1B (`Bijective RGB`)** | `82,985 / 166,042` | `19` | `29.48°` | — | **`0.9705`** | `28.48 dB / —` | `— / 0` (NPZ) | `127.6s` (tổng) / — |
| **Exp 2 (`RGB Planar Post`)** | `41,337 / 82,746` | `19` | `19.91°` | `1.23%` | — | `28.77 / 24.90 dB` | `8.64 MB / 0` | `37.7s` / `0.63 GB` |
| **Exp 3 v1 (`256³ SDF+DCA+DC`)** | `117,108 / 234,232` | **`5`** | **`8.11°`** | **`0.087%`** | — | `27.53 / 24.20 dB` | `— / 3` (`0` NPZ) | `32.29s` / `1.67 GB` |
| **Exp 3 v2 (`224³ n_mv+DCA+Coplanar QEM`)** | **`21,590 / 43,256`** | `20` | `25.17°` | — | — *(Train `0.9697`)* | `27.97 / 24.34 dB` | **`6.92 MB / 0`** | **`30.26s`** (`+47.27s` bake) / `1.14 GB` |

### Nhận xét kỹ thuật nhanh
- **`v3.1 Baseline`:** Đạt kỷ lục quang trắc (`29.11 / 25.07 dB`, `SSIM 0.9658`), tách cạnh sắc theo `dca_face_normals` (`35°`), lấp vùng khuất bằng `mesh_surface_seen_diffusion`, đáy phẳng kín `0/0`.
- **`Exp 1B`:** Kéo khít `Mesh↔3DGS` (`-11.7%` / `-19.8%`) và đạt `Holdout IoU 0.9705` cao nhất, nhưng kéo đỉnh theo từng splat nhiễu làm tăng độ rỗ (`29.48°`).
- **`Exp 2`:** Giảm nửa số mặt (`82.7k` F), `q<0.1` giảm `~4×` (`1.23%`), nhưng chạm trần hậu xử lý khi QEM làm mất một phần độ phẳng (`Genus` giữ `19`).
- **`Exp 3 v1`:** Trị sạch rỗ vỏ cam (`8.11°`, `Real dih <5° = 78.56%`, `q<0.1 = 0.087%`) và hạ mạnh **`Genus 19 → 5`**, `DC err = 9.84e-16`, nhưng `∇EDT` làm bo tròn cạnh đa diện.
- **`Exp 3 v2`:** Khôi phục cạnh đa diện nhờ pháp tuyến đa góc `n_mv` + QEM đồng phẳng, nén gọn nhất (`43.2k` F, GLB **`6.92 MB`**, `0/0` open/NM trong cả `.glb`), nhưng `trunc=2.5h @224³` làm `Genus` bật lại `20` và QEM sâu gây rỗ nhẹ (`25.17°`).

---

## Cấu Trúc Mã Nguồn

| Thư mục | Vai trò |
| :--- | :--- |
| [`stage12/`](stage12/) | Stage 1 (Visual Hull + COLMAP priors) & Stage 2 (3DGS Brush + tinh chỉnh ảnh cận) |
| [`v3_1_baseline/`](v3_1_baseline/) | Pipeline Stage 3 v3.1 chính (`CoMe-Lite` → `Solid CoMe-Depth MT` → `Paper 3 DCA` → `2K Anti-Bleed Bake + GLB/Viewer`) |
| [`v4_planar/`](v4_planar/) | Nhánh thử nghiệm v4 (làm sạch sliver, VSA + gộp mặt phẳng toàn cục, QEF/QEM, UV theo facet) |
| [`input_inspector/`](input_inspector/) | Trình chẩn đoán đầu vào thật (`18,970` splat CoMe, 18 góc train, kiểm tra điểm mù `el > +38°` & `el < -5°`) |
| [`exp1_bijective_rgb/`](exp1_bijective_rgb/) | Thực nghiệm 1: Tối ưu song ánh `3DGS ↔ Mesh` kết hợp RGB |
| [`exp2_rgb_planar_post/`](exp2_rgb_planar_post/) | Thực nghiệm 2: Hậu xử lý phẳng `2D RGB + 3DGS Anchor + QEF + QEM` |
| [`exp3_sdf_dca_dc/`](exp3_sdf_dca_dc/) | Thực nghiệm 3 v1: `Solid SDF 256³ + Red-Black GPU 3D Normal DCA + Manifold Dual Contouring` |
| [`exp3_sdf_dca_dc_v2/`](exp3_sdf_dca_dc_v2/) | Thực nghiệm 3 v2: `224³ + n_mv + Cân lực DCA + Coplanar QEM` |

---

## Poster & Trình Xem 3D Offline (`WebGL 2.0`)

Toàn bộ poster và trình xem offline nằm tại [`../results_showcase/simple_japanese_tree_stage3/`](../results_showcase/simple_japanese_tree_stage3/):

- **Poster tổng hợp:**
  - [`v3_1_final_poster.png`](../results_showcase/simple_japanese_tree_stage3/v3_1_final_poster.png) — Kết quả bản chính `v3.1`
  - [`exp3_v1_final_poster.png`](../results_showcase/simple_japanese_tree_stage3/exp3_v1_final_poster.png) — Kết quả `Exp 3 v1` (`256³`, `Genus 5`, `smooth_rms 8.11°`)
  - [`exp3_v2_final_poster.png`](../results_showcase/simple_japanese_tree_stage3/exp3_v2_final_poster.png) — Kết quả `Exp 3 v2` (`224³`, `43.2k` F, GLB `6.92 MB`)
- **Trình xem 3D tương tác (mở trực tiếp bằng Edge / Chrome):**
  - [`v3_1_viewer.html`](../results_showcase/simple_japanese_tree_stage3/v3_1_viewer.html) — Trình xem 2K `v3.1 Baseline`
  - [`exp2_ab_viewer.html`](../results_showcase/simple_japanese_tree_stage3/exp2_ab_viewer.html) — So sánh A/B `Exp 2 (RGB Planar Post)`
  - [`exp3_v1_ab_viewer.html`](../results_showcase/simple_japanese_tree_stage3/exp3_v1_ab_viewer.html) — So sánh A/B `Exp 3 v1`
  - [`exp3_v2_ab_viewer.html`](../results_showcase/simple_japanese_tree_stage3/exp3_v2_ab_viewer.html) — So sánh A/B `Exp 3 v2`
  - [`exp3_v2_viewer.html`](../results_showcase/simple_japanese_tree_stage3/exp3_v2_viewer.html) — Trình xem 2K `Exp 3 v2`
