# Báo Cáo Dừng Sớm (Early-Stop) · Swordsman 36 · DCA Free (`epsilon02`)

**Ngày chốt:** 2026-12-13 | **Thiết bị:** RTX 3050 6 GB · Ryzen 5 7640HS | **Seed:** `42` | **Môi trường:** Stage 2 (`free`, không GPU-QP2)

## 1. Cấu hình thực nghiệm & Quy tắc dừng sớm

- **Dữ liệu (`36 + 5`):** `36` ảnh train `1536×1536` và `5` ảnh validation `768×768` (chưa chấm tập test `5` góc). Tái sử dụng trực tiếp đầu ra Stage 1 (`clean_colmap_scene`, `1.178` điểm khởi tạo; mốc thời gian Stage 1 lịch sử `13,943 s`, không chạy lại trong phiên này).
- **Thuật toán:** Brush + Adam tối ưu tham số trên GPU (`--total-steps 6000`, `--sh-degree 3`, `--refine-every 75`, `--export-every 75`), **không chạy GPU-QP2**. Bộ chọn tách đốm dùng DCA `free` (Rust CPU, không áp trần `N` cố định).
- **Quy tắc dừng sớm theo RMSE tương đối:** Tại mỗi mốc kiểm tra cách nhau `75` bước, tính trung bình số học foreground RMSE trên `5` góc validation từ `foreground_psnr_db`:
  $$\mathrm{RMSE}_{255} = \frac{1}{5}\sum_{i=1}^{5} 255 \cdot 10^{-\mathrm{PSNR}_{\mathrm{FG},i}/20}$$
  Tính độ lệch tương đối qua cửa sổ `5` mốc (`375` bước): $\Delta_t = \left|\mathrm{RMSE}_t / \mathrm{RMSE}_{t-5} - 1\right|$. Dừng tiến trình khi $\Delta_t < 0{,}02$ (`2%`) ở **`3` mốc kiểm tra liên tiếp** (`streak >= 3`). Điểm `best.ply` chọn mốc có `rmse255` nhỏ nhất.
- **Ngưỡng cổng validation (tham chiếu):** `FG PSNR >= 23,515736 dB`, `Alpha IoU >= 0,952620`, `FG Edge MAE <= 0,027610`.

## 2. Kết quả chính (`epsilon02/free`)

| Chỉ số | Giá trị tại mốc dừng / tốt nhất (`step 2175`) | Ghi chú |
|---|---:|---|
| Bước dừng & mốc tốt nhất (`best = last`) | `2175` / `6000` | `29` mốc chấm (`75..2175`) |
| Số Gaussian (`N`) | `231.318` | Từ `1.178` điểm Stage 1 |
| Thời gian thực tới khi chấm xong (`wall_s`) | `224,85 s` | Từ lúc mở tiến trình, gồm xuất PLY + chấm chặn |
| Thời gian train + xuất PLY (`train_export_s`) | `214,17 s` | Đã trừ thời gian chờ chấm (`eval_wait`) |
| Tổng thời gian nhánh (`elapsed`) | `225,12 s` | Gồm thời gian đóng tiến trình |
| Thời gian chấm tại mốc `2175` (`eval_s`) | `0,61 s` | Chấm `5` ảnh validation `@768px` |
| Toàn ảnh PSNR (`psnr_db`) | `27,8561 dB` | Validation `5` góc |
| Chủ thể FG PSNR (`foreground_psnr_db`) | `23,5159 dB` | Đạt ngưỡng `>= 23,5157 dB` |
| Alpha IoU (`alpha_iou`) | `0,958706` | Đạt ngưỡng `>= 0,952620` |
| Sai số biên chủ thể (`foreground_edge_mae`) | `0,026513` | Đạt ngưỡng `<= 0,027610` |
| Foreground RMSE (`rmse255`) | `17,0185` | Thấp nhất toàn lượt chạy |
| Độ lệch tương đối `375` bước (`relative_change`) | `1,94%` (`0,019417`) | Chuỗi `streak = 3` (`stop = True`) |
| Trạng thái cổng validation (`passed`) | **ĐẠT (`True`)** | Lần đầu đạt cả `3` cổng đúng tại bước `2175` |

### Diễn biến các mốc tiêu biểu (`curve.csv`)

| Bước | `N` | `wall_s` (s) | `train_export_s` (s) | FG PSNR (dB) | `rmse255` | `relative_change` | `streak` | Đạt cổng |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `75` | `1.178` | `10,73` | `8,41` | `12,6339` | `59,8423` | — | `0` | Không |
| `900` | `62.793` | `76,43` | `72,16` | `22,1336` | `20,0265` | `23,39%` | `0` | Không |
| `1800` | `185.812` | `175,23` | `167,38` | `23,3473` | `17,3555` | `1,66%` | `1` | Không |
| `1875` | `195.407` | `184,74` | `176,47` | `23,4396` | `17,1721` | `2,75%` | `0` | Không |
| `2025` | `214.019` | `204,24` | `194,89` | `23,4229` | `17,2019` | `1,35%` | `1` | Không |
| `2100` | `222.780` | `214,53` | `204,49` | `23,4051` | `17,2368` | `1,12%` | `2` | Không |
| **`2175`** | **`231.318`** | **`224,85`** | **`214,17`** | **`23,5159`** | **`17,0185`** | **`1,94%`** | **`3`** | **Đạt (Dừng)** |

## 3. Lưu ý phương pháp & Giới hạn đối chiếu

1. **Ước lượng tổng thời gian `~247 s` (không phải đo liên tục):** Mốc `~247 s` là ước lượng ghép cộng (Stage 1 tái sử dụng `13,943 s` + Stage 2 dừng sớm `225,12 s` + warmup `~5 s` + xuất/đóng gói viewer `~3 s`), **không phải** phép đo đồng hồ liên tục một mạch từ đầu đến cuối.
2. **Không dùng GPU-QP2:** Phiên này chỉ chạy Brush + Adam trên GPU kết hợp bộ chọn tách đốm DCA `free` trên CPU; không chạy bộ tinh chỉnh `GPU-QP2`.
3. **Không so trực tiếp 1-1 với các mốc cũ:** Không đối chiếu trực tiếp với đồng hồ cũ `308,6 s`, mốc Stage 2 v3 (`318,25 s`, có `GPU-QP2`), hay `full01`/`free01` do khác lịch learning rate (`total-steps = 6000` vs `3000`), khác cách tính đồng hồ (chặn xuất PLY và chấm mỗi `75` bước), chỉ chạy một seed (`42`), chỉ đánh giá trên `5` ảnh validation (`36 + 5`, chưa chấm tập test `5` góc), và chưa xác minh độc lập khả năng holdout ở Stage 1.

## 4. Tệp liên kết (cùng thư mục)

- Dữ liệu đường cong huấn luyện: [curve.csv](curve.csv)
- Kết quả tổng hợp JSON (`sha256` của `best.ply`: `9a7617cb...44b`): [result.json](result.json)
- Trình xem 3D WebGL mốc tốt nhất (`2175` bước, `231.318` đốm): [DCA_best.html](DCA_best.html)
