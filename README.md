# VisionTrainDL Studio V2

Ứng dụng huấn luyện & kiểm thử Deep Learning cho Machine Vision (PySide6 + Ultralytics YOLO + ResNet18 Anomaly), mã nguồn mở thuần Python để dễ tùy biến và phát triển tiếp.

## Khởi chạy nhanh
```bat
python main.py
```
Hoặc nhấp đúp vào `run.bat`.

*(Nếu muốn chạy offline sẵn các trọng số pretrained, copy các file `.pt` / `.pth` như `yolo11n.pt`, `yolo11n-cls.pt`, `yolo11n-obb.pt`, `yolo11n-seg.pt`, `resnet18-f37072fd.pth` vào thư mục `models/`.)*

## Các chức năng chính

### 1. Tab Gán nhãn & Dữ liệu
- Hỗ trợ đủ **4 kiểu bài toán**:
  - **Classification**: gán nhãn cả ảnh (click hoặc phím tắt `1-9`).
  - **Object Detection**: vẽ khung chữ nhật (Box), kéo 4 góc chỉnh kích thước, di chuyển.
  - **OBB Detection**: vẽ khung xoay có hướng (Rotated Box), kéo chấm vàng để xoay góc trực tiếp.
  - **Segmentation**: vẽ đa giác (Polygon), click đỉnh, nhấp đúp / chuột phải / Enter để khép kín, kéo đỉnh để chỉnh.
- **Sửa lớp (Edit Class)**: đổi tên đồng bộ, chọn màu, chỉnh độ dày viền, chỉnh độ trong suốt overlay, bật/tắt hiển thị từng lớp.
- **Undo / Redo (`Ctrl+Z` / `Ctrl+Y`)** riêng cho từng ảnh.
- **Nạp lại Dataset sẵn có**: tự động nhận diện định dạng **YOLO**, **COCO JSON**, hoặc **Classification Folder**.
- **Augmentation + Preview trực tiếp**: nhiễu (Gaussian, Salt & Pepper), xoay ảnh, dịch chuyển + padding (đen / trắng / lặp viền), lật ngang/dọc, sáng/tối, tương phản, làm mờ — kèm xem trước ảnh và tọa độ nhãn sau biến đổi.
- **Xuất Dataset**: chọn vị trí lưu, chọn định dạng (**YOLO / COCO / Classification Folder**), chia tỷ lệ **`Train / Valid / Test`**, chỉ áp dụng Augmentation lên tập `Train` sau khi đã chia để tránh rò rỉ dữ liệu.
  - **Chia theo nhóm** (thư mục con hoặc tiền tố tên file): mọi frame của cùng một track / video / lô luôn nằm chung một tập, tránh kết quả Test bị ảo do ảnh gần trùng nhau.
  - Ảnh gốc được sao chép nguyên vẹn (không chuyển sang PNG); chỉ ảnh Augment mới được mã hóa lại.
- **Lưu dự án an toàn**: `_vtdl_project.json` được ghi nguyên tử, luôn giữ bản trước ở `_vtdl_project.json.bak`; file hỏng sẽ tự khôi phục từ bản sao lưu.
- **Auto Label nhanh tích hợp**: nạp model `.pt`, gán nhãn ảnh hiện tại hoặc toàn bộ ảnh để sửa ngay trên canvas.

### 2. Tab Huấn luyện (Train + Valid)
- Chọn kiểu bài toán (`Classification`, `Object Detection`, `OBB Detection`, `Segmentation`).
- Chọn model pretrained có sẵn theo đúng bài toán hoặc chọn file `.pt` tùy chỉnh để train tiếp (fine-tune).
- Chọn chạy **CPU / GPU (CUDA)** và nút **Dừng an toàn** vẫn lưu model tốt nhất.
- Biểu đồ trực tiếp: **Train Loss vs Val Loss** (đánh dấu Best Epoch) và **thang đo đánh giá tương ứng bài toán** (`Top-1 Acc`, `mAP@50`, `mAP@50-95`, `Mask mAP@50`, `Mask mAP@50-95`, `Precision`, `Recall`, `F1-Score`, tốc độ `ms/ảnh`).

### 3. Tab Đánh giá (Test độc lập)
- Hỗ trợ chọn đủ bài toán (`Classification`, `Object Detection`, `OBB Detection`, `Segmentation`, `Anomaly Detection`).
- Đánh giá trên tập **Test độc lập** (hoặc `data.yaml` có mục `test`), hiển thị bảng chỉ số, **Confusion Matrix**, lọc và xem trực tiếp các ảnh đoán sai / nghi lọt lỗi / báo giả.

### 4. Tab Anomaly Detection
- Học mẫu OK bằng ResNet18, lưu/nạp model `.npz`, xem heatmap bất thường trực tiếp và đánh giá **AUROC** ở Tab 3.

### 5. Tab Auto Label hàng loạt
- Nạp model `.pt`, chạy dự đoán toàn bộ thư mục ảnh, xem trước kết quả rồi **chuyển sang Tab Gán nhãn để duyệt/sửa** hoặc **lưu thẳng thành Dataset**.
