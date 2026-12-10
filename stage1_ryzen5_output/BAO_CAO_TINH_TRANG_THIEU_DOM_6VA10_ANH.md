# Báo cáo tình trạng tái tạo 6 ảnh / 10 ảnh và hiện tượng thiếu đốm

**Ngày rà soát:** 10/12/2026
**Đối tượng:** Eastern Female Swordsman, pipeline chụp RGBA → Stage 1 khởi tạo hull → Stage 2 3D Gaussian Splatting (3DGS).
**Phạm vi:** các lần chạy 6 góc nhìn, 10 góc nhìn adaptive validation, Test 2 late densification và Test 3 dense initialization + late densification.

## 1. Tóm tắt

Có chạy cả bộ 6 ảnh và bộ 10 ảnh. Đây là các ảnh chụp/render đầu vào thật ở độ phân giải 1536×1536, không phải chỉ số ảnh giả lập. Mỗi bộ chỉ có hai cao độ camera (trên +18°, thấp −15°); bộ 10 ảnh tăng số phương vị quanh vật thể chứ không bổ sung thêm cao độ.

Hiện tượng thiếu đốm/chi tiết nhỏ là có thật khi xem các góc trên và góc chéo. Thử tăng mật độ Gaussian trong Test 2 và Test 3 đã tăng số splat cuối từ khoảng 53 nghìn lên khoảng 79 nghìn, nhưng các điểm ảnh đánh giá màu/độ giống ảnh không tăng tương ứng. Kết quả hiện tại phù hợp với tổ hợp nguyên nhân: **quan sát còn thưa theo chiều cao và vùng khuất, khởi tạo hình học làm trơn/bao kín chi tiết nhỏ, cùng ngưỡng/pruning và regularizer của 3DGS**. Chưa có phép đo chuyên biệt nào đếm “đốm” vật thể thực tế, nên chưa thể quy toàn bộ lỗi cho một nguyên nhân đơn lẻ.

## 2. Đã thử những gì

| Lần chạy | Đầu vào và thay đổi | Kết quả chính | Đánh giá |
|---|---|---|---|
| **6 ảnh, validation** | 6 ảnh: 3 góc trên tại azimuth 0°/120°/240° và 3 góc thấp tại 60°/180°/300°. Early stop theo 6 góc giữ lại. | 53.600 splat; 200 cập nhật; 72/100 nhóm cập nhật được chấp nhận; 324,5 giây. PSNR/SSIM trên ảnh học: **31,77 dB / 0,9767**. Góc giữ lại: **20,44 dB / 0,8762**, alpha IoU **0,8543**. | Khớp ảnh học tốt, nhưng chất lượng góc chưa thấy khi học còn thấp; dừng ở bước 200 vì validation plateau. |
| **10 ảnh, adaptive validation** | 10 ảnh, vẫn chỉ hai cao độ; azimuth trên 0°/72°/144°/216°/288°, góc thấp 12°/84°/156°/228°/300°. Tiếp tục học đến plateau. | 53.255 splat; 280 cập nhật; 100/140 nhóm được chấp nhận; 550 giây. Ảnh học: **30,99 dB / 0,9756**. 6 góc giữ lại: **24,96 dB / 0,9170**, alpha IoU **0,9550**. | Điểm góc giữ lại tăng rõ so với lần 6 ảnh, nhưng đây không phải phép A/B hoàn toàn đồng nhất: lịch học và điểm dừng khác nhau. |
| **Test 2: densify muộn ở Stage 2** | Giữ khởi tạo 38.000 điểm; tăng mục tiêu densify ở các pha lên 54.000 và 80.000. | 79.309 splat cuối; 168 cập nhật; 173 giây. Ảnh học: **30,30 dB / 0,9680**; studio background **31,46 dB / 0,9698**. So với baseline ghi trong báo cáo: PSNR học −0,45 dB, SSIM −0,00594; góc novel PSNR −0,09 dB, SSIM −0,00136. | Có thêm Gaussian nhưng chất lượng ảnh tổng thể giảm nhẹ. Tăng số điểm đơn thuần chưa khắc phục được chi tiết thiếu. |
| **Test 3: hull dày + densify muộn** | Tăng khởi tạo connected từ 38.000 lên 50.000 điểm; lưới hull mịn hơn; giữ lịch densify muộn như Test 2. | 79.290 splat cuối; 168 cập nhật; 173,8 giây. Ảnh học: **30,61 dB / 0,9693**; studio **31,70 dB / 0,9708**. Góc giữ lại novel PSNR **−0,10 dB**, SSIM **−0,00130** so với baseline; lower heldout PSNR **−0,27 dB**, SSIM **−0,00189**. | Hình học hull/alpha IoU khá hơn ở một số tập, nhưng màu/chi tiết không tốt hơn baseline. Chưa chứng minh được hull dày giúp phục hồi các đốm nhỏ. |

**Lưu ý về tính so sánh:** 6 ảnh và 10 ảnh có số ảnh, góc chụp, lịch cập nhật và điểm dừng khác nhau. Chỉ số validation 6 ảnh và 10 ảnh cho thấy xu hướng có lợi cho 10 ảnh, nhưng không phải thí nghiệm A/B chỉ đổi duy nhất số ảnh. Các số baseline trong Test 2/3 lấy từ báo cáo so sánh của chính lần chạy đó.

## 3. Dấu hiệu trực quan và số liệu liên quan

- Ảnh audit WebGL của hai lần 6/10 ảnh cho thấy phần thân/vạt áo và bàn/vật thể nhìn được ở góc gần chính diện, nhưng các góc top-down và chéo xuất hiện vùng hình học dày, nhòe hoặc sai hình. Đây là bằng chứng lỗi hình học/quan sát đa góc, không chỉ là khác biệt màu.
- Stage 2 dùng mô hình Gaussian mức **SH bậc 0** trong viewer audit; màu mỗi splat gần như cố định theo hướng nhìn. Điều này hạn chế khả năng mô phỏng thay đổi màu/phản xạ theo góc.
- Bán kính/scale trung vị được ghi trong audit khoảng **6,36–7,32 mm** (P90 khoảng 10,49–10,61 mm) ở các mô hình 6/10 ảnh. Những đốm nhỏ hơn kích thước phủ hiệu dụng này dễ bị hòa vào splat lân cận hoặc mất khi downsample/render.
- Test 3 khởi tạo 50.000 điểm từ hull nhưng báo **2 thành phần 3D**. Hull được carve khoảng 4,64% voxel (Test 2: 5,31%); đây là dấu hiệu biểu diễn hình học còn thô theo lưới, không phải phép đo trực tiếp số đốm bị mất.
- Mã densify có lọc opacity (`sigmoid(opacity) >= 0.008`) và chỉ cho phép tăng trưởng trong vùng hull `rho <= 1`; các con sinh ra ngoài hull cũng bị loại. Điều này giữ Gaussian trong vỏ hình học nhưng có thể loại ứng viên nằm ở chi tiết nhỏ/lồi hẹp nếu hull chưa bao phủ đúng.

## 4. Vì sao có thể thiếu đốm

### Nguyên nhân được dữ liệu hỗ trợ mạnh

1. **Thiếu quan sát ở cao độ và vùng khuất.** 6 ảnh chỉ có hai cao độ, còn 10 ảnh cũng chỉ thêm phương vị ở chính hai cao độ đó. Chi tiết nhỏ ở mặt trên/dưới, sau vật thể hoặc bị che trong mọi ảnh học không có đủ bằng chứng để tái tạo ổn định. Bộ 10 ảnh giúp góc giữ lại tốt hơn, nhưng không loại bỏ vùng mù.
2. **Khởi tạo hull không giữ chi tiết nhỏ.** Visual hull suy ra thể tích từ silhouette; chi tiết màu/texture bên trong silhouette không xác định được bằng hull. Lưới voxel, lấy mẫu bề mặt và điểm Gaussian khởi tạo có thể làm mất đốm nhỏ ngay từ đầu.
3. **Gaussian quá lớn hoặc bị hòa lẫn.** Scale trung vị cỡ 6–7 mm, cộng với Gaussian elliptical splat và downsample 1536→1024/768 trong huấn luyện, làm các chấm nhỏ hơn footprint bị trộn với màu nền/lân cận.
4. **Pruning và ràng buộc bảo toàn bề mặt.** Opacity thấp bị lọc; densification bị giới hạn trong hull/superellipse; regularizer liên thông, k-NN, shell và silhouette ưu tiên bề mặt ổn định, ít nhiễu. Các lựa chọn này có thể xóa những điểm nhỏ, rời rạc dù chúng giống “đốm” về mặt thị giác.
5. **Mật độ cao hơn không đồng nghĩa chi tiết tốt hơn.** Test 2/3 đạt ~79 nghìn splat nhưng điểm màu/SSIM vẫn thấp hơn baseline nhẹ. Điểm mới có thể phân bổ sai vùng hoặc bị regularizer/pruning chi phối thay vì tập trung vào vị trí đốm.

### Những điều chưa thể kết luận

- Chưa có mask/ground truth đánh dấu từng đốm, phép đo recall theo vùng hoặc so sánh zoom crop nên chưa biết chính xác đốm nào bị mất và kích thước ngưỡng là bao nhiêu.
- Chưa có ablation chỉ thay đổi một yếu tố (số ảnh, góc cao độ, opacity prune, shell/knn, độ phân giải, SH degree). Vì vậy chưa thể khẳng định một thông số cụ thể là thủ phạm duy nhất.
- Ảnh đầu vào là render từ model Sketchfab có alpha matte; kết quả tái tạo lại ảnh render đó, không phải xác minh hình học gốc của tài sản 3D.

## 5. Kết luận tình trạng

**Có kết quả cả 6 ảnh và 10 ảnh.** Trong các lần validation hiện có, bộ 10 ảnh tổng quát hóa sang 6 góc giữ lại tốt hơn rõ rệt (24,96 dB / 0,9170 so với 20,44 dB / 0,8762), nhưng vẫn chưa tái tạo được chi tiết nhỏ ổn định. Densify muộn và hull dày đã được thử; tăng số splat lên ~79 nghìn chưa giải quyết thiếu đốm và có thể làm điểm màu giảm nhẹ.

Do đó trạng thái nên ghi là: **pipeline chạy được, mô hình tổng thể có hình, nhưng chất lượng chi tiết cục bộ/đốm nhỏ chưa đạt; nguyên nhân có khả năng nằm ở quan sát/góc chụp + độ phân giải biểu diễn và ràng buộc hull/regularization, cần ablation có kiểm soát để phân định.**

## 6. Việc nên làm tiếp theo để xác nhận

1. Chọn 3–5 vùng có đốm rõ trên ảnh gốc; tạo crop/mask và đo recall/precision hoặc ít nhất đối chiếu ảnh render cùng camera ở độ phóng đại cố định.
2. Chụp thêm ảnh đúng cao độ của các vùng thiếu (góc trên và góc thấp hơn), giữ cố định pipeline còn lại; so sánh 6, 10 và bộ có thêm cao độ trên cùng camera holdout.
3. Chạy ablation có kiểm soát: cùng initialization, cùng số bước, lần lượt bật/tắt pruning opacity, bounded densify/hull, và connectivity/KNN/shell. Ghi số splat bị prune/thêm theo từng vùng.
4. Thử crop ROI độ phân giải cao và giảm footprint/scale tối thiểu của splat; đánh giá riêng crop đốm, không chỉ PSNR toàn ảnh.
5. Nếu đốm đổi màu/độ sáng theo góc, kiểm tra SH bậc cao hơn; nếu đó là gờ/lỗ hình học thì cần ảnh có parallax/góc cao độ bổ sung, SH không thay thế dữ liệu hình học.

## 7. Tệp kết quả tham chiếu

- 6 ảnh: [metrics_connected_train.json](eastern_swordsman_6view_validation_es_20261210/metrics_connected_train.json), [log validation](eastern_swordsman_6view_validation_es_20261210/logs/stage2_6view_validation.log), [ảnh audit](eastern_swordsman_6view_validation_es_20261210/stage2_6view_webgl.png).
- 10 ảnh adaptive: [metrics_connected_train.json](eastern_swordsman_10view_adaptive_validation_20261210/metrics_connected_train.json), [log chạy](eastern_swordsman_10view_adaptive_validation_20261210/adaptive_run.log), [ảnh audit](eastern_swordsman_10view_adaptive_validation_20261210/stage2_10view_webgl.png).
- Test 2: [test2_summary.json](eastern_swordsman_test2_stage2_late_densify_10view_20261210/test2_summary.json), [log train](eastern_swordsman_test2_stage2_late_densify_10view_20261210/02_train_test2.log).
- Test 3: [test3_summary.json](eastern_swordsman_test3_combined_dense_late_10view_20261210/test3_summary.json), [log hull](eastern_swordsman_test3_combined_dense_late_10view_20261210/01_hull_test3.log), [ảnh so sánh holdout](eastern_swordsman_test3_combined_dense_late_10view_20261210/swordsman_test3_vs_baseline.png).
