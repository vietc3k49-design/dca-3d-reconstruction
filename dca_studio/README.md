# DCA Studio • Dựng 3D từ ảnh

Chạy trên máy Windows hiện tại. Nhấp đúp **Mo DCA Studio.cmd** để mở ứng dụng trong trình duyệt. Nếu trang chưa tự hiện, mở [DCA Studio trên máy này](http://127.0.0.1:8765/). Giữ cửa sổ lệnh mở khi dựng. Nhấn Ctrl+C trong cửa sổ lệnh sau khi đã lưu kết quả để tắt máy chủ.

## Cài đặt từ GitHub trên Windows

Chạy trong thư mục gốc của repo với Python 3.11. Cài COLMAP 4.2.1 có hỗ trợ GPU, Rust stable hỗ trợ edition 2024 và Visual Studio Build Tools cho C++. Đặt COLMAP trong thư mục "tools/colmap/bin" hoặc đặt biến môi trường DCA_COLMAP_EXE trỏ đến colmap.exe.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r dca_studio/requirements.txt
cargo build --manifest-path dca_studio/brush_dca/Cargo.toml --locked --release -p brush-app --bin brush_diag_experiment
.\.venv\Scripts\python.exe -X utf8 -B dca_studio/server.py
~~~

Để dùng AI GPU 288, cài thêm PyTorch hỗ trợ CUDA và onnx 1.17.0 vào cùng môi trường. Chọn **AI GPU 288** trong giao diện. Với ảnh PNG đã có alpha, chọn **Giữ nền** để dùng trực tiếp alpha. Để chạy kiểm thử, cài thêm httpx và playwright trong môi trường Python có Microsoft Edge trên máy.

Thư mục [brush_dca](brush_dca/) chứa mã dựng bản desktop tùy chỉnh từ [Brush](https://github.com/ArthurBrussee/brush) theo [Apache 2.0](brush_dca/LICENSE). Các thay đổi gồm bộ chọn DCA, DCA Free, chế độ thử nghiệm tối ưu và ghi tiến độ. Studio tự tìm bản release trong brush_dca/target/release. Biến DCA_BRUSH_EXE có ưu tiên cao nhất. Nếu dùng Brush thông thường, bộ chọn DCA tùy chỉnh sẽ không hoạt động.

## Ghép ảnh và thời gian đo

Từ 8 ảnh, Studio giữ 3 ảnh liền trước và sau theo vòng, đồng thời sàng lọc các cặp xa bằng tối đa 320 mô tả SIFT mỗi ảnh. Nên nhập ảnh theo thứ tự chụp. COLMAP xác minh hình học các cặp đã chọn. Mapper tối ưu cục bộ 3 camera, tối đa 6 vòng cục bộ và 15 vòng toàn cục. Bộ 2–7 ảnh giữ thiết lập cũ và ghép tất cả các cặp. Bộ đặc trưng trống hoặc quá ít sẽ dùng đủ cặp.

| Bộ ảnh | Chế độ | Ghép được | Matching + Mapper | Toàn bộ |
|---|---|---:|---:|---:|
| Tượng gỗ, AI GPU 288 | Nhanh | 34/34 | 29,25 s | 95,10 s |
| Tượng gỗ, AI GPU 288 | Tiêu chuẩn | 34/34 | 29,97 s | 188,62 s |
| Swordsman, alpha sẵn có | Nhanh | 36/36 | 9,36 s | 60,48 s |
| Swordsman, alpha sẵn có | Tiêu chuẩn | 36/36 | 7,93 s | 153,80 s |

Các số liệu trên là từng lượt đo thử nghiệm trên một máy, gồm chuẩn bị ảnh đến xuất HTML. Tốc độ phụ thuộc GPU, số đặc trưng, góc chụp và nền. Chế độ Tiêu chuẩn dùng AdamScaled và bộ chọn DCA Free. Quy tắc dừng sớm theo RMSE trên tập validation vẫn thuộc thử nghiệm riêng.


## Tạo dự án

1. Kéo thả hoặc chọn **2–50 ảnh** JPG, PNG hoặc WebP tĩnh. Có thể thêm ảnh nhiều lần, bấm dấu × để bỏ từng ảnh. Khi vượt quá 50 ảnh, ứng dụng từ chối cả lượt thêm mới và giữ nguyên danh sách trước đó.
2. Đặt tên nếu cần. Chọn **Nhanh** để xem thử hoặc **Tiêu chuẩn** để lấy nhiều chi tiết hơn. Nhấn **Bắt đầu dựng 3D**.
3. Theo dõi số ảnh ghép được và tiến độ. Ứng dụng chạy từng dự án một trên GPU của máy. Có thể dừng lượt đang chạy. Dừng sẽ mất tiến trình của lượt đó. Nếu tải lại trang, vào **Dự án của tôi** để xem trạng thái.
4. Kéo để xoay, cuộn để thu phóng, kéo chuột phải để di chuyển. Đổi góc bằng hai mũi tên. Tải **Trình xem HTML** để mở lại ngoại tuyến trên trình duyệt hỗ trợ WebGL 2. Tải **PLY** để giữ tham số Gaussian kèm màu theo hướng nhìn, hoặc **SPLAT** để dùng màu cơ bản với trình xem tương thích. PLY là dữ liệu Gaussian 3D, không có các mặt tam giác để in 3D.

## Tách nền và căn tâm

- **AI GPU 288** (API `background=gpu`) dành cho một vật tương đối nhỏ, luôn ở gần giữa khung hình. Studio nạp U²-NetP trong khi COLMAP ghép ảnh, ước lượng tâm từ trục camera và điều chỉnh vùng cắt theo khoảng cách. Mạng dùng FP16 với CUDA Graphs, mỗi lô tối đa 6 ảnh. Bộ lọc theo biên tinh chỉnh mặt nạ trên ảnh giảm 4 lần mỗi chiều. Ảnh có nền trong suốt giữ nguyên alpha. Nếu không thể dùng CUDA, không xác định được tâm hoặc gặp mặt nạ rỗng, quá lớn hay chạm mép vùng cắt, Studio thử lại cả bộ bằng Tự động trước khi ghi ảnh. Khi có nhiều vật hoặc chi tiết rất mảnh, kiểm tra lại ảnh xem trước.
- Trang kết quả hiển thị thời gian tính mặt nạ, trung bình theo lô và thời gian cả bước tách nền. Trong state.json, `mask_compute_ms` tính từ khi đã đọc ảnh, bao gồm xác định tâm, suy luận và tinh chỉnh. `mask_read_ms` đo đọc ảnh. `mask_average_ms` chỉ chia cho các ảnh thực sự cần tách. `mask_init_ms` là thời gian khởi tạo GPU một lần của tiến trình. `segmentation_seconds` còn gồm ghi PNG, tạo ảnh xem trước, lọc điểm và cắt ảnh. Trường `gpu_fallback` ghi nguyên nhân chuyển chế độ nếu có.
- Máy thử dùng PyTorch 2.5.1+cu121 và ONNX 1.17.0. Nếu môi trường chưa có ONNX, từ thư mục dự án chạy `python -m pip install --target dca_studio/.gpu_deps onnx==1.17.0` trong môi trường có NumPy và protobuf tương thích. GPU chỉ hỗ trợ đúng trọng số đi kèm. Trên máy không có thư viện CUDA, các chế độ cũ vẫn dùng được.

- **Tự động** được chọn sẵn trên giao diện. U²-NetP nhận diện vật thể nổi bật trên từng ảnh đã hiệu chỉnh. Ứng dụng ước lượng tâm 3D từ các góc nhìn, kiểm tra lại vùng quanh vật và tinh chỉnh biên bằng GrabCut. Nếu thiếu trọng số hoặc ONNX Runtime, GrabCut dùng điểm chọn hoặc tâm ảnh để khởi tạo. Kết quả dự phòng phụ thuộc vào độ tương phản với nền.
- **Dùng mẫu ảnh đầu** (API `background=template`) dùng GrabCut cho ảnh đầu đã ghép chưa có alpha, sau đó chiếu tâm 3D và điều chỉnh kích thước mẫu theo camera. Nếu thiếu tâm hoặc khớp yếu, chạy lại GrabCut trên ảnh đó. Phù hợp với vật đặc ở giữa ảnh, hình dáng ít thay đổi. Mặt nạ cạnh dài tối đa 256 px có thể mất chi tiết mảnh. `mask_compute_ms` gồm tính tâm và tạo mặt nạ thu nhỏ, `mask_read_ms` đo đọc ảnh thu nhỏ, `segmentation_seconds` đo toàn bộ bước gồm xuất ảnh, lọc điểm và cắt ảnh.
- **Không AI** (API `background=fast`) dùng GrabCut quanh tâm ảnh thu nhỏ. Khi có ít nhất 4 mặt nạ và ước lượng được tâm 3D, ứng dụng kiểm tra vùng vật thể qua nhiều góc rồi tinh chỉnh đường biên. Phù hợp với một vật ở giữa ảnh và nền tương phản. Có thể mất chi tiết mảnh hoặc dính nền cùng màu. Không nạp ONNX.
- **Chọn vật** dùng vị trí trên ảnh đầu tiên và màu sắc để hỗ trợ chọn vùng qua các ảnh. Hãy chạm vào giữa phần đặc của vật. Nếu ảnh đầu tiên không ghép được, ứng dụng yêu cầu đổi ảnh hoặc dùng Tự động. Với ảnh đã có nền trong suốt, ứng dụng ưu tiên alpha có sẵn.
- **Giữ nền** dùng quy trình cũ. Dùng cho phòng, phong cảnh hoặc khi muốn giữ toàn bộ ảnh. API cũ không gửi trường background vẫn giữ nguyên hành vi này.

Đặt vật đứng yên, đi vòng quanh vật và giữ cùng tiêu cự. Nền tĩnh hỗ trợ ghép camera. Xoay vật trên bàn trong khi máy ảnh đứng yên có thể làm sai hình học. Ảnh quá mờ, vật trong suốt hoặc bị che, và nhiều vật tương tự nhau có thể làm sai đường biên. Xem ảnh **masks.jpg** ở trang kết quả để kiểm tra từng góc đã ghép.

Sau khi ghép, chỉ giữ điểm có ít nhất hai góc nhìn xác nhận và quá nửa số góc quan sát nằm trong vùng vật thể. Cắt ảnh có lề, dịch tâm quang học và tọa độ điểm cùng một lượng. Trình xem dùng chung tâm xoay và hướng thẳng đứng ước lượng từ các máy ảnh. Tệp PLY và SPLAT giữ hệ tọa độ của mô hình.

Mọi bước xử lý diễn ra trên máy. Cần OpenCV, NumPy, Pillow và onnxruntime. Trọng số đi kèm [U²-NetP từ rembg](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx) có SHA-256 `309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8`. Không tải ảnh lên dịch vụ nhận diện.

Nếu máy chủ cũ vẫn mở, chạy lại **Mo DCA Studio.cmd** để dùng bản mới trên cổng 8766. Hai phiên cùng dùng thư mục dự án. Chỉ dựng trên một phiên tại một thời điểm. Sau khi thoát cả hai phiên và mở lại, cổng mặc định là 8765.

## Chọn ảnh tốt

Nên chụp 12–36 góc trở lên, có vùng chung khoảng 60–80% giữa hai góc liền kề. Di chuyển quanh vật thể tĩnh, giữ cùng mức zoom và ánh sáng, chụp thêm các góc cao và thấp. Hai ảnh chỉ cho thấy một phần vật thể và có thể không ghép được. Ảnh chụp cùng vị trí, phông trơn, phản chiếu mạnh, chuyển động hoặc nhiều vật thể khác nhau dễ làm việc ghép góc thất bại. Nếu ứng dụng chỉ ghép được ít góc, hãy thay ảnh mờ hoặc thêm góc trung gian rồi thử lại.

Mỗi ảnh tối đa 25 MiB và 60 triệu điểm ảnh, cạnh ngắn ít nhất 128 px. Không nhận ảnh động hoặc các tệp có nội dung trùng hệt nhau. Ứng dụng tự sửa hướng theo EXIF, tạo bản sao xử lý có cạnh dài tối đa 2.048 px và giữ kênh trong suốt nếu có. Ảnh gốc trên máy không thay đổi.

## Lưu trên máy

Máy chủ chỉ lắng nghe tại 127.0.0.1 trên cổng 8765. Mỗi lượt lưu riêng trong thư mục [stage1_ryzen5_output/DCA_Studio](../stage1_ryzen5_output/DCA_Studio/), gồm ảnh bìa thu nhỏ, thông tin dự án, nhật ký và các tệp đầu ra khi thành công. Bản sao xử lý và dữ liệu ghép ảnh được dọn khi lượt chạy kết thúc bình thường hoặc được dừng từ giao diện. Nếu tắt đột ngột có thể còn tệp tạm. Tên dự án chỉ dùng để hiển thị. Tên thư mục là mã dự án trong thanh địa chỉ.

## Cấu hình đã thử

- Python 3.11, Pillow, NumPy, Starlette, python-multipart và Uvicorn đã có trên máy này. Trình duyệt thử nghiệm là Microsoft Edge.
- COLMAP 4.2.1 tại `C:/doan/tools/colmap/bin/colmap.exe` dùng SIFT trên GPU, ghép theo chính sách trên và chọn nhóm ảnh liên thông có nhiều góc nhất.
- Brush tùy biến tại `D:/swordsman_free_b/release/brush_diag_experiment.exe` có thể thay bằng biến môi trường `DCA_BRUSH_EXE`. Nếu thiếu, ứng dụng dùng Brush thường tại `C:/doan/tools/brush/brush_app.exe` hoặc `BRUSH_EXE`. Trên máy khác cần chuẩn bị các công cụ tương ứng.
- Chế độ Nhanh dùng Brush + DCA, 900 bước, 896 px, SH1. Chế độ Tiêu chuẩn dùng Brush + DCA Free, 3.000 bước, 1.280 px, SH2. Nếu số Gaussian tăng quá 420.000 trước bước 1.950, ứng dụng thử lại một lần với DCA giới hạn 320.000 Gaussian. GPU 6 GB có thể hết bộ nhớ ở cảnh phức tạp.
- Ảnh chim bói cá trên màn hình chọn tệp là minh họa do AI tạo, không tham gia dựng. Phông Manrope đi kèm giấy phép trong `web/manrope-LICENSE.txt`.

## Kiểm tra cho người phát triển

Chạy từ thư mục gốc của repo. Kiểm thử giao diện dùng Playwright và Edge trên cổng tạm. Kiểm thử máy chủ dùng TestClient và httpx. Các lệnh dưới đây không huấn luyện trên GPU.

```powershell
python -X utf8 -B -m unittest discover -s dca_studio -v
python -X utf8 -B -m unittest dca_studio.viewer.test_export -v
node --check dca_studio/web/studio.js
node --check dca_studio/viewer/renderer.js
```
