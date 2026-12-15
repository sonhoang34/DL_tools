# VisionTrainDL Studio V2

Ứng dụng huấn luyện & kiểm thử Deep Learning cho Machine Vision (PySide6 + Ultralytics YOLO + ResNet18 Anomaly), mã nguồn mở thuần Python để dễ tùy biến và phát triển tiếp.

## Khởi chạy nhanh
```bat
python main.py
```
Hoặc nhấp đúp vào `run.bat`.

*(Backend **Ultralytics** dùng được mọi đời model của Ultralytics: YOLO26, YOLO11, YOLOv8… Nếu muốn chạy offline, copy các file `.pt` / `.pth` như `yolo26n.pt`, `yolo26n-cls.pt`, `yolo11n-obb.pt`, `yolo11n-seg.pt`, `resnet18-f37072fd.pth` vào thư mục `models/` — mọi file `.pt` trong đó đều tự hiện trong danh sách model.)*

## Các chức năng chính

### 1. Tab Gán nhãn & Dữ liệu
- Hỗ trợ đủ **4 kiểu bài toán**:
  - **Classification**: gán nhãn cả ảnh (click hoặc phím tắt `1-9`).
  - **Object Detection**: vẽ khung chữ nhật (Box), kéo 4 góc chỉnh kích thước, di chuyển.
  - **OBB Detection**: vẽ khung xoay có hướng (Rotated Box), kéo chấm vàng để xoay góc trực tiếp.
  - **Segmentation**: vẽ đa giác (Polygon), click đỉnh, nhấp đúp / chuột phải / Enter để khép kín, kéo đỉnh để chỉnh.
- **Sửa lớp (Edit Class)**: đổi tên đồng bộ, chọn màu, chỉnh độ dày viền, chỉnh độ trong suốt overlay, bật/tắt hiển thị từng lớp.
- **Undo / Redo (`Ctrl+Z` / `Ctrl+Y`)** riêng cho từng ảnh.
- **Danh sách ảnh**: hiện đường dẫn theo thư mục con (phân biệt ảnh trùng tên giữa các track), lọc *Chưa gán nhãn / Đã gán nhãn*, ô tìm kiếm; phím `A` / `D` chuyển ảnh, `N` nhảy tới ảnh **chưa gán nhãn** tiếp theo.
- **Nạp lại Dataset sẵn có**: tự động nhận diện định dạng **YOLO**, **COCO JSON**, hoặc **Classification Folder**.
- **Augmentation + Preview trực tiếp**: nhiễu (Gaussian, Salt & Pepper), xoay ảnh, dịch chuyển + padding (đen / trắng / lặp viền), lật ngang/dọc, sáng/tối, tương phản, làm mờ — kèm xem trước ảnh và tọa độ nhãn sau biến đổi.
- **Xuất Dataset**: chọn vị trí lưu, chọn định dạng (**YOLO / COCO / Classification Folder**), chia tỷ lệ **`Train / Valid / Test`**, chỉ áp dụng Augmentation lên tập `Train` sau khi đã chia để tránh rò rỉ dữ liệu.
  - **Chia theo nhóm** (thư mục con hoặc tiền tố tên file): mọi frame của cùng một track / video / lô luôn nằm chung một tập, tránh kết quả Test bị ảo do ảnh gần trùng nhau.
  - Ảnh gốc được sao chép nguyên vẹn (không chuyển sang PNG); chỉ ảnh Augment mới được mã hóa lại.
- **Lưu dự án an toàn**: `_vtdl_project.json` được ghi nguyên tử, luôn giữ bản trước ở `_vtdl_project.json.bak`; file hỏng sẽ tự khôi phục từ bản sao lưu.

### 2. Tab Huấn luyện (Train + Valid)
- Chọn kiểu bài toán (`Classification`, `Object Detection`, `OBB Detection`, `Segmentation`).
- Chọn model pretrained có sẵn theo đúng bài toán hoặc chọn file `.pt` tùy chỉnh để train tiếp (fine-tune).
- Chọn chạy **CPU / GPU (CUDA)** và nút **Dừng an toàn** vẫn lưu model tốt nhất.
- **Nạp dữ liệu nhanh**: số `workers` nạp ảnh song song và cache ảnh vào RAM / ổ đĩa (YOLO) để GPU không phải chờ.
- **Cân bằng lớp** (TorchVision): lớp ít ảnh được lấy mẫu nhiều hơn; log cảnh báo khi dữ liệu lệch ≥ 3 lần.
- Biểu đồ trực tiếp: **Train Loss vs Val Loss** (đánh dấu Best Epoch) và **thang đo đánh giá tương ứng bài toán** (`Top-1 Acc`, `mAP@50`, `mAP@50-95`, `Mask mAP@50`, `Mask mAP@50-95`, `Precision`, `Recall`, `F1-Score`, tốc độ `ms/ảnh`).

### 3. Tab Đánh giá (Test độc lập)
- Hỗ trợ chọn đủ bài toán (`Classification`, `Object Detection`, `OBB Detection`, `Segmentation`, `Anomaly Detection`).
- Đánh giá trên tập **Test độc lập** (hoặc `data.yaml` có mục `test`), hiển thị bảng chỉ số, **Confusion Matrix**, lọc và xem trực tiếp các ảnh đoán sai / nghi lọt lỗi / báo giả.
- Detection / OBB / Segmentation: từng ảnh được so khớp theo **IoU ≥ 0.5**, tách riêng *lọt lỗi*, *báo giả* và *sai lớp*.
- **Anomaly**: chỉnh ngưỡng và xem ngay tỷ lệ lọt lỗi / báo giả; nút **0% lọt lỗi**, **Tối ưu F1** và **Lưu ngưỡng vào model**.
- **Xuất CSV** (mở được bằng Excel): kết quả từng ảnh + bảng chỉ số.

### 4. Tab Anomaly Detection
- Học mẫu OK bằng ResNet18, lưu/nạp model `.npz`, xem heatmap bất thường trực tiếp và đánh giá **AUROC** ở Tab 3.

### 5. Tab Auto Label hàng loạt
- Nạp model `.pt`, chạy dự đoán toàn bộ thư mục ảnh, xem trước kết quả rồi **chuyển sang Tab Gán nhãn để duyệt/sửa** hoặc **lưu thẳng thành Dataset**.
- **Chọn lớp cần đánh nhãn**: bấm *Đọc lớp từ model* rồi tick các lớp muốn lấy (có ô tìm kiếm). Chỉ những lớp được chọn mới được thêm vào dự án — dùng model COCO để đánh "person" sẽ không còn kéo theo 80 lớp.
- **Ảnh đã có nhãn**:
  - *Chỉ ảnh chưa có nhãn* (mặc định): ảnh đã gán giữ nguyên.
  - *Thêm vào nhãn cũ*: giữ nhãn vẽ tay, thêm dự đoán mới, bỏ nhãn trùng.
  - *Thay lớp đã chọn*: lớp khác giữ nguyên.
  - *Bỏ nhãn cũ, chỉ dùng kết quả mới*: không dùng nhãn/lớp có sẵn trong thư mục — chỉ có các lớp đã tick (bản cũ giữ ở `.bak` khi chuyển sang Tab Gán nhãn).
- Khi thư mục ảnh đã có nhãn, app cảnh báo ngay dưới ô thư mục; danh sách kết quả ghi rõ ảnh nào **nhãn mới**, ảnh nào **giữ nhãn cũ**.

## Thư mục kết quả (`runs/`)

Mọi kết quả được gom theo loại hành động; mỗi lần chạy một thư mục riêng có mốc thời gian, không bao giờ ghi đè:

```
runs/
├─ train/    2026-12-09_1430_cls_exp/      weights/best.pt, biểu đồ, train_log.txt
├─ eval/     2026-12-09_1500_cls_exp/      confusion_matrix.png, results.csv, results_metrics.csv
└─ anomaly/  2026-12-09_1800_anomaly_OK/   anomaly_model.npz
```

Tên thư mục eval lấy theo tên phiên train của model được đánh giá. Ở Tab Anomaly, để trống ô "File lưu Model" để tự lưu vào `runs/anomaly/`.

## Tiền xử lý đi kèm model

Khi ảnh được tạo ở Tab 1 (Tiền xử lý hàng loạt), thư mục kết quả có file `_vtdl_preprocess.json` ghi lại các bước đã dùng. File này đi theo **dataset xuất ra** và được lưu cạnh **model sau khi train** (`<model>.preprocess.json`). Khi Đánh giá hoặc Auto Label trên ảnh **thô**, app tự áp dụng đúng các bước đó (crop, xoay, letterbox, CLAHE...) trước khi đưa vào model và chuyển tọa độ kết quả về ảnh gốc — tránh lệch giữa ảnh lúc train và lúc dùng.

## Cài đặt, nhật ký lỗi

- Đường dẫn, tham số và thiết bị được ghi nhớ giữa các lần mở app (`.vtdl_settings.ini`).
- Lỗi bất ngờ được hiển thị và ghi chi tiết vào `logs/vtdl.log`.
