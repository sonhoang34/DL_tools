# Hướng dẫn mở rộng (Plugin Architecture)

VisionTrainDL Studio V2 sử dụng kiến trúc **TaskRegistry + BackendRegistry** để bạn có thể thêm họ model mới (như `timm`, `Anomalib`, `MMDetection`, `PaddleOCR`...) hoặc thêm bài toán mới mà gần như **không phải sửa giao diện UI**.

---

## 1. Thêm một Model Backend mới (VD: `timm`, `Anomalib`, `PaddleOCR`)

### Bước 1: Tạo 1 file mới trong `core/backends/` (VD: `core/backends/my_backend.py`)
```python
from core.backend_base import BaseModelBackend, EvalResult, TrainCallbacks, TrainConfig
from core.types import TaskType

class MyCustomBackend(BaseModelBackend):
    backend_id = "my_custom_backend"
    display_name = "My Custom AI Framework"
    supported_tasks = {TaskType.CLASSIFICATION}   # hoặc DETECTION / OBB / SEGMENTATION / ANOMALY
    model_extensions = (".myckpt",)               # đuôi file riêng để Eval/AutoLabel tự nhận diện

    def list_models(self, task: TaskType):
        return [("my_model_small", "MyModel Small"), ("my_model_base", "MyModel Base")]

    def train(self, cfg: TrainConfig, cb: TrainCallbacks):
        # Vòng lặp train của bạn -> gọi cb.on_epoch({...}) và cb.on_log("...")
        return "path/to/best.myckpt", "Train thành công!"

    def evaluate(self, task, model_path, test_path, conf, iou, device, progress_cb=None):
        # Trả về EvalResult(...)
        ...

    def predict_batch(self, model_path, image_paths, task, conf, iou, device, progress_cb=None, is_stop_requested=None):
        # Trả về (predictions_dict, class_names, effective_task)
        ...
```

### Bước 2: Đăng ký trong `core/backends/__init__.py`
```python
from .my_backend import MyCustomBackend
BackendRegistry.register(MyCustomBackend())
```
👉 **Xong!** Backend mới sẽ **tự động xuất hiện** ở:
- Tab **Huấn luyện** (dropdown `Model Backend` + danh sách model)
- Tab **Đánh giá (Test)** (dropdown `Backend` + tự động nhận diện theo đuôi file model)
- Tab **Auto Label hàng loạt**

*(Bạn có thể xem mẫu hoàn chỉnh tại `core/backends/torchvision_cls_backend.py` — plugin PyTorch/TorchVision đã tích hợp sẵn song song với Ultralytics YOLO).*

---

## 2. Thêm một Bài toán mới (VD: `OCR`, `POSE`)

1. Thêm mục mới vào `TaskType` trong `core/types.py`.
2. Đăng ký `TaskSpec` mới trong `core/task_registry.py` (khai báo tên hiển thị, kiểu hình vẽ trên canvas, định dạng xuất, kích thước ảnh mặc định, tiêu đề biểu đồ thang đo).
3. Dùng trường mở rộng `Annotation.extra` (dạng `dict`, đã tự động lưu/khôi phục JSON, Undo/Redo và giữ nguyên khi Augmentation) để lưu dữ liệu phụ như `{"text": "LOT-2026"}` hoặc `{"keypoints": [...]}`.
4. Đăng ký 1 `BaseModelBackend` hỗ trợ bài toán mới đó vào `BackendRegistry`.
