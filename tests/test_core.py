from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure project root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Keep GUI tests away from the user's real saved settings
os.environ.setdefault("VTDL_SETTINGS_FILE", os.path.join(tempfile.gettempdir(), "vtdl_test_settings.ini"))
os.environ.setdefault("VTDL_RUNS_DIR", os.path.join(tempfile.gettempdir(), "vtdl_test_runs"))
os.environ.setdefault("VTDL_LOG_DIR", os.path.join(tempfile.gettempdir(), "vtdl_test_logs"))

import numpy as np

from core.anomaly_engine import compute_auroc
from core.augmentation import AugmentConfig, apply_augmentation
from core.dataset_io import ExportOptions, export_dataset, load_existing_dataset
from core.io_utils import imwrite_unicode, imread_unicode
from core.preprocess_engine import PreprocessBatchWorker, PreprocessConfig, apply_preprocess
from core.project_store import ProjectStore
from core.types import Annotation, TaskType


def _make_dummy_image(w: int = 240, h: int = 180, color=(80, 120, 160)) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = color
    img[40:120, 60:160] = (200, 220, 240)
    return img


class TestCorePipeline(unittest.TestCase):
    def test_project_store_class_edit_and_undo_redo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "sample_1.png"
            imwrite_unicode(p1, _make_dummy_image())

            store = ProjectStore()
            store.load_from_folder(root, [p1], default_task=TaskType.DETECTION)

            # Edit class
            c0 = store.update_class(0, name="Scratch", color="#FF00AA", border_width=5, overlay_alpha=0.55)
            self.assertEqual(c0.name, "Scratch")
            self.assertEqual(c0.color, "#FF00AA")
            self.assertEqual(c0.border_width, 5)
            self.assertAlmostEqual(c0.overlay_alpha, 0.55)

            # Set annotations + Undo / Redo
            a1 = [Annotation(0, "bbox", [(20, 20), (100, 100)])]
            a2 = [Annotation(0, "bbox", [(20, 20), (100, 100)]), Annotation(1, "bbox", [(110, 40), (180, 140)])]
            store.set_annotations(p1, a1, record_undo=True)
            store.set_annotations(p1, a2, record_undo=True)
            self.assertEqual(len(store.get_annotations(p1)), 2)
            self.assertTrue(store.can_undo(p1))

            restored1 = store.undo(p1)
            self.assertEqual(len(restored1), 1)
            self.assertTrue(store.can_redo(p1))

            restored2 = store.redo(p1)
            self.assertEqual(len(restored2), 2)

            # Reload from disk
            store2 = ProjectStore()
            existed = store2.load_from_folder(root, [p1])
            self.assertTrue(existed)
            self.assertEqual(store2.get_class(0).name, "Scratch")
            self.assertEqual(len(store2.get_annotations(p1)), 2)

    def test_augmentation_all_shapes_and_paddings(self) -> None:
        img = _make_dummy_image(240, 180)
        anns_by_type = [
            [Annotation(0, "image", [])],
            [Annotation(0, "bbox", [(60, 40), (160, 120)])],
            [Annotation(0, "obb", [(70, 45), (150, 45), (150, 115), (70, 115)])],
            [Annotation(0, "polygon", [(70, 45), (150, 45), (160, 90), (120, 120), (65, 100)])],
        ]
        for pad_mode in ("black", "white", "replicate"):
            cfg = AugmentConfig(
                enabled=True,
                rotate_enabled=True,
                rotate_limit=15.0,
                translate_enabled=True,
                translate_x_pct=8.0,
                translate_y_pct=8.0,
                padding_mode=pad_mode,
                flip_h=True,
                flip_v=True,
                noise_enabled=True,
                gaussian_noise_std=10.0,
                salt_pepper_prob=0.01,
                brightness_enabled=True,
                brightness_limit=20.0,
                contrast_enabled=True,
                contrast_limit=0.15,
                blur_enabled=True,
                blur_kernel=3,
            )
            for anns in anns_by_type:
                rng = np.random.default_rng(123)
                out_img, out_anns, summary = apply_augmentation(img, anns, cfg, rng)
                self.assertEqual(out_img.shape, img.shape)
                self.assertEqual(len(out_anns), 1)
                self.assertEqual(out_anns[0].shape_type, anns[0].shape_type)
                self.assertGreater(len(summary), 0)

    def test_export_and_reimport_yolo_detect_obb_seg_coco_cls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src"
            src_dir.mkdir()
            imgs = []
            for i in range(10):
                p = src_dir / f"ảnh_mẫu_{i}.png"  # Vietnamese filename test!
                imwrite_unicode(p, _make_dummy_image())
                imgs.append(p)
                self.assertIsNotNone(imread_unicode(p))

            aug = AugmentConfig(enabled=True, copies_per_image=2)

            # 1) Detection -> YOLO -> Re-import
            st_det = ProjectStore()
            st_det.load_from_folder(src_dir, imgs, default_task=TaskType.DETECTION)
            for idx, p in enumerate(imgs):
                st_det.set_annotations(p, [Annotation(idx % 2, "bbox", [(40, 30), (150, 130)])], record_undo=False)
            out_yolo_det = root / "out_yolo_det"
            s_det = export_dataset(
                st_det,
                ExportOptions(out_yolo_det, "yolo", 0.6, 0.2, 0.2, augment_config=aug),
            )
            self.assertGreater(s_det.augmented_train_added, 0)
            self.assertEqual(s_det.val_count, 2)
            self.assertEqual(s_det.test_count, 2)
            # Verify val & test have NO _aug files (zero leakage!)
            self.assertFalse(any("_aug" in f.name for f in (out_yolo_det / "images" / "val").glob("*.png")))
            self.assertFalse(any("_aug" in f.name for f in (out_yolo_det / "images" / "test").glob("*.png")))
            re_det, _ = load_existing_dataset(out_yolo_det)
            self.assertEqual(re_det.task, TaskType.DETECTION)
            self.assertEqual(len(re_det.classes), 2)

            # 2) OBB -> YOLO -> Re-import
            st_obb = ProjectStore()
            st_obb.root_dir = src_dir
            st_obb.image_paths = imgs[:6]
            st_obb.task = TaskType.OBB
            for p in imgs[:6]:
                st_obb.set_annotations(p, [Annotation(0, "obb", [(50, 40), (140, 45), (135, 120), (45, 115)])], record_undo=False)
            out_obb = root / "out_yolo_obb"
            export_dataset(st_obb, ExportOptions(out_obb, "yolo", 0.7, 0.15, 0.15))
            re_obb, _ = load_existing_dataset(out_obb)
            self.assertEqual(re_obb.task, TaskType.OBB)

            # 3) Segmentation -> COCO -> Re-import
            st_seg = ProjectStore()
            st_seg.root_dir = src_dir
            st_seg.image_paths = imgs[:6]
            st_seg.task = TaskType.SEGMENTATION
            for p in imgs[:6]:
                st_seg.set_annotations(
                    p,
                    [Annotation(1, "polygon", [(50, 40), (140, 40), (160, 90), (120, 130), (50, 110)])],
                    record_undo=False,
                )
            out_coco = root / "out_coco_seg"
            export_dataset(st_seg, ExportOptions(out_coco, "coco", 0.7, 0.15, 0.15))
            re_seg, _ = load_existing_dataset(out_coco)
            self.assertEqual(re_seg.task, TaskType.SEGMENTATION)

            # 4) Classification -> Folder (Vietnamese class name) -> Re-import
            st_cls = ProjectStore()
            st_cls.root_dir = src_dir
            st_cls.image_paths = imgs[:8]
            st_cls.task = TaskType.CLASSIFICATION
            st_cls.update_class(0, name="Táo")
            st_cls.update_class(1, name="Đào")
            for idx, p in enumerate(imgs[:8]):
                st_cls.set_annotations(p, [Annotation(idx % 2, "image", [])], record_undo=False)
            out_cls = root / "out_cls"
            export_dataset(st_cls, ExportOptions(out_cls, "cls_folder", 0.75, 0.25, 0.0, augment_config=aug))
            re_cls, _ = load_existing_dataset(out_cls)
            self.assertEqual(re_cls.task, TaskType.CLASSIFICATION)
            self.assertEqual(sorted(c.name for c in re_cls.classes), ["Táo", "Đào"])

    def test_anomaly_auroc(self) -> None:
        auc = compute_auroc([0, 0, 0, 1, 1, 1], [0.1, 0.2, 0.25, 0.6, 0.8, 0.9])
        self.assertAlmostEqual(auc, 1.0)

    def test_preprocess_pipeline_and_batch_worker(self) -> None:
        img = _make_dummy_image(320, 200)
        for vop in ("none", "otsu", "adaptive", "canny", "morph_open", "morph_close"):
            for dn in ("none", "gaussian", "median", "bilateral"):
                cfg = PreprocessConfig(
                    crop_enabled=True,
                    crop_top_pct=5.0,
                    crop_bottom_pct=5.0,
                    crop_left_pct=5.0,
                    crop_right_pct=5.0,
                    rotate_deg=90,
                    flip_h=True,
                    resize_enabled=True,
                    resize_w=256,
                    resize_h=256,
                    resize_mode="letterbox_black",
                    grayscale=(vop == "otsu"),
                    auto_wb=True,
                    clahe_enabled=True,
                    gamma_enabled=True,
                    gamma_val=1.2,
                    bc_enabled=True,
                    brightness=10.0,
                    contrast=1.1,
                    denoise_mode=dn,
                    denoise_ksize=3,
                    sharpen_enabled=True,
                    sharpen_strength=0.8,
                    vision_op=vop,
                )
                out, ms, steps = apply_preprocess(img, cfg)
                self.assertEqual(out.shape, (256, 256, 3))
                self.assertGreaterEqual(ms, 0.0)
                self.assertGreater(len(steps), 3)

        # Test batch save worker with Unicode filenames
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "ảnh_gốc"
            dst = root / "ảnh_xử_lý"
            src.mkdir()
            paths = []
            for i in range(3):
                p = src / f"mẫu_{i}.png"
                imwrite_unicode(p, img)
                paths.append(p)
            worker = PreprocessBatchWorker(paths, src, dst, PreprocessConfig(resize_enabled=True, resize_w=128, resize_h=128))
            results = []
            worker.finished_signal.connect(lambda ok, msg, od, cnt: results.append((ok, od, cnt)))
            worker.run()
            self.assertEqual(len(results), 1)
            self.assertTrue(results[0][0])
            self.assertEqual(results[0][2], 3)
            saved_img = imread_unicode(dst / "mẫu_0.png")
            self.assertIsNotNone(saved_img)
            self.assertEqual(saved_img.shape[:2], (128, 128))

    def test_obb_4point_click_and_quad_ordering(self) -> None:
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtWidgets import QApplication
        from ui.widgets.canvas import LabelingCanvas, _order_quad_points

        # Bowtie points should be reordered cleanly
        bowtie = [(0.0, 0.0), (100.0, 100.0), (100.0, 0.0), (0.0, 100.0)]
        ordered = _order_quad_points(bowtie)
        self.assertEqual(len(ordered), 4)

        app = QApplication.instance() or QApplication([])
        canvas = LabelingCanvas()
        canvas.resize(400, 300)
        canvas.set_task(TaskType.OBB)
        canvas.set_image_bgr(_make_dummy_image(240, 180), [], fit=True)

        emitted = []
        canvas.annotations_changed.connect(lambda anns: emitted.append(anns))

        pts_img = [(40.0, 40.0), (160.0, 45.0), (155.0, 130.0), (35.0, 125.0)]
        for x, y in pts_img:
            scr = canvas.img_to_screen(x, y)
            ev = QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                scr,
                scr,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            canvas.mousePressEvent(ev)

        self.assertEqual(len(emitted), 1)
        self.assertEqual(len(canvas.annotations), 1)
        self.assertEqual(canvas.annotations[0].shape_type, "obb")
        self.assertEqual(len(canvas.annotations[0].points), 4)
        canvas.grab()
        app.processEvents()

    def test_plugin_registry_and_annotation_extra_and_torchvision_e2e(self) -> None:
        import core.backends  # noqa: F401
        from core.backend_base import BackendRegistry, BaseModelBackend, TrainCallbacks, TrainConfig
        from core.task_registry import TaskRegistry
        from core.eval_engine import EvalWorker
        from core.autolabel_engine import AutoLabelWorker

        # 1) Annotation.extra roundtrip + preservation through augmentation
        ann = Annotation(0, "bbox", [(30, 30), (150, 130)], extra={"ocr_text": "LOT-9988"})
        ann_rt = Annotation.from_dict(ann.to_dict())
        self.assertEqual(ann_rt.extra.get("ocr_text"), "LOT-9988")
        _, aug_anns, _ = apply_augmentation(_make_dummy_image(), [ann], AugmentConfig(enabled=True, rotate_limit=5.0), np.random.default_rng(7))
        self.assertEqual(aug_anns[0].extra.get("ocr_text"), "LOT-9988")

        # 2) TaskRegistry & BackendRegistry checks
        self.assertGreaterEqual(len(TaskRegistry.labeling_tasks()), 4)
        cls_backends = [b.backend_id for b in BackendRegistry.for_task(TaskType.CLASSIFICATION)]
        self.assertIn("ultralytics_yolo", cls_backends)
        self.assertIn("torchvision_cls", cls_backends)
        self.assertEqual(BackendRegistry.resolve_for_model("model.tvcls.pt", TaskType.CLASSIFICATION).backend_id, "torchvision_cls")
        self.assertEqual(BackendRegistry.resolve_for_model("yolo11n.pt", TaskType.DETECTION).backend_id, "ultralytics_yolo")
        self.assertEqual(BackendRegistry.resolve_for_model("model.npz", TaskType.ANOMALY).backend_id, "resnet18_anomaly")

        # 3) Dynamic custom plugin backend registration
        class DummyBackend(BaseModelBackend):
            backend_id = "dummy_plugin"
            display_name = "Dummy Plugin"
            supported_tasks = {TaskType.DETECTION}
            model_extensions = (".dummy",)

            def list_models(self, task: TaskType):
                return [("dummy_v1", "Dummy V1")]

        BackendRegistry.register(DummyBackend())
        try:
            self.assertEqual(BackendRegistry.resolve_for_model("test.dummy", TaskType.DETECTION).backend_id, "dummy_plugin")
        finally:
            BackendRegistry.unregister("dummy_plugin")

        # 4) End-to-end 1-epoch TorchVision ResNet18 train -> eval -> auto-label!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val", "test"):
                for cname, col in (("OK", (40, 180, 40)), ("NG", (40, 40, 200))):
                    d = root / "ds" / split / cname
                    d.mkdir(parents=True, exist_ok=True)
                    for i in range(2):
                        imwrite_unicode(d / f"{cname}_{i}.png", _make_dummy_image(96, 96, col))

            tv_backend = BackendRegistry.get("torchvision_cls")
            epochs_seen = []
            cfg = TrainConfig(
                task=TaskType.CLASSIFICATION,
                dataset_path=str(root / "ds"),
                model_path="tv:resnet18",
                backend_id="torchvision_cls",
                device="cpu",
                epochs=1,
                imgsz=64,
                batch=2,
                project_dir=str(root / "runs"),
                run_name="tv_smoke",
            )
            best_pt, _ = tv_backend.train(
                cfg,
                TrainCallbacks(
                    on_log=lambda _: None,
                    on_epoch=lambda ep: epochs_seen.append(ep),
                    is_stop_requested=lambda: False,
                ),
            )
            self.assertTrue(Path(best_pt).is_file())
            self.assertTrue(best_pt.endswith(".tvcls.pt"))
            self.assertEqual(len(epochs_seen), 1)

            # Eval via generic EvalWorker (auto-detects torchvision_cls from .tvcls.pt!)
            eval_out = []
            ew = EvalWorker(TaskType.CLASSIFICATION, best_pt, str(root / "ds"), device="cpu")
            ew.finished_signal.connect(lambda ok, msg, res: eval_out.append((ok, res)))
            ew.run()
            self.assertTrue(eval_out and eval_out[0][0])
            self.assertIn("Top-1 Accuracy", eval_out[0][1].metrics)

            # AutoLabel via generic AutoLabelWorker (auto-detects torchvision_cls!)
            al_out = []
            test_imgs = [root / "ds" / "test" / "OK" / "OK_0.png", root / "ds" / "test" / "NG" / "NG_0.png"]
            aw = AutoLabelWorker(best_pt, test_imgs, TaskType.CLASSIFICATION, conf=0.05, device="cpu")
            aw.finished_signal.connect(lambda ok, msg, preds, names, t: al_out.append((ok, preds, names, t)))
            aw.run()
            self.assertTrue(al_out and al_out[0][0])
            self.assertEqual(len(al_out[0][1]), 2)
            self.assertEqual(sorted(al_out[0][2]), ["NG", "OK"])

    def test_gui_smoke_all_tabs_and_dialogs(self) -> None:
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        from ui.widgets.augment_dialog import AugmentPreviewDialog
        from ui.widgets.class_dialog import ClassEditDialog
        from ui.widgets.export_dialog import ExportDatasetDialog

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        self.assertEqual(win.tabs.count(), 6)

        # Smoke test PreprocessTab preview & presets
        img = _make_dummy_image()
        win.preprocess_tab._cur_img_bgr = img
        for idx in range(win.preprocess_tab.cmb_preset.count()):
            win.preprocess_tab.cmb_preset.setCurrentIndex(idx)
        win.preprocess_tab.proc_canvas.grab()

        # Render canvas for all 4 task modes
        win.label_tab.canvas.set_image_bgr(
            img,
            [
                Annotation(0, "bbox", [(20, 20), (100, 100)]),
                Annotation(1, "obb", [(110, 30), (190, 40), (180, 120), (100, 110)]),
                Annotation(0, "polygon", [(30, 110), (90, 110), (80, 160), (25, 150)]),
            ],
        )
        win.label_tab.canvas.grab()

        # Charts update
        win.train_tab.loss_chart.append_point(1, {"Train Loss": 1.2, "Val Loss": 1.3}, best_epoch=1)
        win.train_tab.loss_chart.append_point(2, {"Train Loss": 0.8, "Val Loss": 0.9}, best_epoch=2)
        win.train_tab.loss_chart.grab()

        # Dialogs instantiate cleanly
        d1 = ClassEditDialog(win.label_tab.store.classes[0])
        self.assertEqual(d1.get_values()[0], "OK")
        d2 = AugmentPreviewDialog(AugmentConfig(enabled=True), img, [Annotation(0, "bbox", [(20, 20), (100, 100)])], win.label_tab.store.classes, TaskType.DETECTION)
        self.assertTrue(d2.get_config().enabled)
        d3 = ExportDatasetDialog(TaskType.SEGMENTATION, 10, 8, AugmentConfig(enabled=True))
        self.assertEqual(d3.cmb_format.count(), 2)

        win.close()
        app.processEvents()


class TestRobustness(unittest.TestCase):
    def test_project_store_atomic_save_backup_and_corrupt_recovery(self) -> None:
        from core.project_store import BACKUP_SUFFIX, PROJECT_FILENAME

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "a.png"
            imwrite_unicode(img, _make_dummy_image())

            st = ProjectStore()
            st.load_from_folder(root, [img], default_task=TaskType.DETECTION)
            st.set_annotations(img, [Annotation(0, "bbox", [(1, 1), (20, 20)])])
            st.set_annotations(img, [Annotation(1, "bbox", [(2, 2), (30, 30)])])
            proj = root / PROJECT_FILENAME
            bak = root / (PROJECT_FILENAME + BACKUP_SUFFIX)
            self.assertTrue(proj.is_file() and bak.is_file())
            self.assertFalse((root / (PROJECT_FILENAME + ".tmp")).exists())

            # Corrupt main file -> recovered from .bak, with a warning
            proj.write_text("{ broken json", encoding="utf-8")
            st2 = ProjectStore()
            self.assertTrue(st2.load_from_folder(root, [img]))
            self.assertIsNotNone(st2.last_load_warning)
            self.assertEqual(len(st2.get_annotations(img)), 1)

            # Both corrupt -> corrupt file preserved, never silently overwritten
            proj.write_text("{ broken", encoding="utf-8")
            bak.write_text("{ broken", encoding="utf-8")
            st3 = ProjectStore()
            self.assertFalse(st3.load_from_folder(root, [img]))
            self.assertIsNotNone(st3.last_load_warning)
            self.assertEqual(len(list(root.glob("_vtdl_project.corrupt-*.json"))), 1)

    def test_project_store_batch_saves_once_and_autosave_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = [root / f"{i}.png" for i in range(20)]
            st = ProjectStore()
            st.load_from_folder(root, imgs)
            calls = []
            orig_serialize = st._serialize
            st._serialize = lambda: (calls.append(1), orig_serialize())[1]
            with st.batch():
                for p in imgs:
                    st.set_annotations(p, [Annotation(0, "bbox", [(0, 0), (5, 5)])], record_undo=False)
            self.assertEqual(len(calls), 1)

            preview = ProjectStore()
            preview.autosave = False
            preview.root_dir = root / "sub"
            (root / "sub").mkdir()
            preview.set_annotations(imgs[0], [Annotation(0, "image", [])])
            self.assertFalse((root / "sub" / "_vtdl_project.json").exists())
            # deepcopy must not try to copy UI callbacks
            preview.on_save_error = lambda m: None
            self.assertIsNone(preview.snapshot_copy().on_save_error)

    def test_group_split_keeps_tracks_together(self) -> None:
        from core.dataset_io import _group_key, _stratified_split

        items = []
        for t in range(10):
            for f in range(6):
                items.append((Path(f"/data/track_{t:03d}/f{f:04d}.jpg"), [Annotation(t % 2, "image", [])]))
        tr, va, te = _stratified_split(items, 0.6, 0.2, 0.2, seed=1, group_by="parent_dir")
        self.assertEqual(len(tr) + len(va) + len(te), len(items))
        owner = {}
        for name, split in (("train", tr), ("val", va), ("test", te)):
            for p, _ in split:
                g = _group_key(p, "parent_dir")
                self.assertEqual(owner.setdefault(g, name), name, f"group {g} leaked across splits")
        self.assertTrue(va and te)

        # Per-image mode keeps the historical counts
        flat = [(Path(f"/x/{i}.jpg"), [Annotation(0, "image", [])]) for i in range(10)]
        tr, va, te = _stratified_split(flat, 0.6, 0.2, 0.2)
        self.assertEqual((len(tr), len(va), len(te)), (6, 2, 2))

    def test_export_copies_originals_and_coco_polygon_area(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            imgs = []
            for i in range(6):
                p = src / f"img_{i}.jpg"
                imwrite_unicode(p, _make_dummy_image())
                imgs.append(p)
            st = ProjectStore()
            st.root_dir = src
            st.image_paths = imgs
            st.task = TaskType.SEGMENTATION
            tri = [(0, 0), (100, 0), (0, 100)]  # area 5000, bbox area 10000
            for p in imgs:
                st.set_annotations(p, [Annotation(0, "polygon", tri)], record_undo=False)
            out = root / "coco"
            export_dataset(st, ExportOptions(out, "coco", 1.0, 0.0, 0.0))
            files = list((out / "train").glob("*.jpg"))
            self.assertEqual(len(files), 6)
            self.assertEqual(files[0].stat().st_size, imgs[0].stat().st_size)  # byte copy, not re-encoded
            doc = json.loads((out / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(doc["annotations"][0]["area"], 5000.0, places=1)

            # clear_output removes stale exports but refuses to touch source images
            (out / "train" / "stale.jpg").write_bytes(b"x")
            export_dataset(st, ExportOptions(out, "coco", 1.0, 0.0, 0.0, clear_output=True))
            self.assertFalse((out / "train" / "stale.jpg").exists())
            with self.assertRaises(ValueError):
                export_dataset(st, ExportOptions(src, "coco", 1.0, 0.0, 0.0, clear_output=True))
            self.assertEqual(len(collect_images_for_test(src)), 6)

    def test_iou_matching_and_coreset(self) -> None:
        import torch
        from core.anomaly_engine import greedy_coreset
        from core.backends.yolo_backend import _match_objects

        gts = [(0, np.array([0, 0, 10, 10.0])), (1, np.array([20, 20, 30, 30.0]))]
        # same count as GT but the second box is in the wrong place -> must be an error now
        preds = [(0, np.array([0, 0, 10, 10.0]), 0.9), (1, np.array([50, 50, 60, 60.0]), 0.8)]
        self.assertEqual(_match_objects(gts, preds), (1, 1, 1, 0))
        preds_wrong_cls = [(0, np.array([0, 0, 10, 10.0]), 0.9), (0, np.array([20, 20, 30, 30.0]), 0.8)]
        self.assertEqual(_match_objects(gts, preds_wrong_cls), (1, 0, 0, 1))
        obb = [(0, np.array([[0, 0], [10, 0], [10, 10], [0, 10.0]]))]
        self.assertEqual(_match_objects(obb, [(0, obb[0][1] + 1.0, 0.9)]), (1, 0, 0, 0))

        rng = np.random.default_rng(0)
        feats = rng.normal(size=(2000, 16)).astype(np.float32) * 0.01
        feats[1234] = 50.0  # rare outlier patch must be kept by k-center
        sel = greedy_coreset(feats, 50, torch.device("cpu"), proj_dim=8)
        self.assertEqual(len(set(sel.tolist())), 50)
        self.assertIn(1234, sel.tolist())

    def test_eval_worker_stop_and_cls_dir_resolution(self) -> None:
        from core.eval_engine import EvalWorker
        from core.io_utils import resolve_cls_eval_dir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train" / "A").mkdir(parents=True)
            (root / "val" / "A").mkdir(parents=True)
            self.assertEqual(resolve_cls_eval_dir(root), (root / "val").resolve())
            (root / "test" / "A").mkdir(parents=True)
            self.assertEqual(resolve_cls_eval_dir(root), (root / "test").resolve())

        w = EvalWorker(TaskType.CLASSIFICATION, "x.tvcls.pt", "nowhere")
        w.request_stop()
        out = []
        w.finished_signal.connect(lambda ok, msg, res: out.append((ok, msg)))
        from core.eval_engine import _StopRequested
        with self.assertRaises(_StopRequested):
            w._progress(1, 2, "x")


class TestClassificationYaml(unittest.TestCase):
    def test_cls_export_writes_yaml_usable_everywhere(self) -> None:
        import yaml

        import core.backends  # noqa: F401
        from core.backend_base import BackendRegistry, TrainCallbacks, TrainConfig
        from core.backends.yolo_backend import resolve_yolo_dataset_source
        from core.io_utils import resolve_cls_eval_dir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            imgs = []
            for i in range(12):
                p = src / f"img_{i}.png"
                imwrite_unicode(p, _make_dummy_image(64, 64, (40, 180, 40) if i % 2 else (40, 40, 200)))
                imgs.append(p)
            st = ProjectStore()
            st.root_dir = src
            st.image_paths = imgs
            st.task = TaskType.CLASSIFICATION
            for i, p in enumerate(imgs):
                st.set_annotations(p, [Annotation(i % 2, "image", [])], record_undo=False)
            out = root / "cls"
            summary = export_dataset(st, ExportOptions(out, "cls_folder", 0.5, 0.25, 0.25))

            y = summary.yaml_path
            self.assertIsNotNone(y)
            data = yaml.safe_load(y.read_text(encoding="utf-8"))
            self.assertEqual(data["task"], "classify")
            self.assertEqual(data["names"], {0: "OK", 1: "NG"})

            # Re-import must stay Classification (not be mistaken for a YOLO labels dataset)
            re_st, _ = load_existing_dataset(out)
            self.assertEqual(re_st.task, TaskType.CLASSIFICATION)
            re_st2, _ = load_existing_dataset(y)
            self.assertEqual(re_st2.task, TaskType.CLASSIFICATION)

            # Every consumer accepts the yaml as well as the folder
            self.assertEqual(Path(resolve_yolo_dataset_source(str(y), TaskType.CLASSIFICATION)), out.resolve())
            self.assertEqual(resolve_cls_eval_dir(y), (out / "test").resolve())
            tv = BackendRegistry.get("torchvision_cls")
            best, _ = tv.train(
                TrainConfig(TaskType.CLASSIFICATION, str(y), "tv:resnet18", "torchvision_cls", "cpu",
                            epochs=1, imgsz=64, batch=4, project_dir=str(root / "runs")),
                TrainCallbacks(on_log=lambda _: None, on_epoch=lambda _: None, is_stop_requested=lambda: False),
            )
            res = tv.evaluate(TaskType.CLASSIFICATION, best, str(y), 0.25, 0.5, "cpu")
            self.assertGreater(res.metrics["Số ảnh Test"], 0)


class TestRound2(unittest.TestCase):
    def test_backend_follows_model_file_over_selected_backend(self) -> None:
        import core.backends  # noqa: F401
        from core.backend_base import BackendRegistry

        b = BackendRegistry.resolve_for_model("x/best.tvcls.pt", TaskType.CLASSIFICATION, "ultralytics_yolo")
        self.assertEqual(b.backend_id, "torchvision_cls")
        # Architecture names (not files) keep the explicitly selected backend
        b = BackendRegistry.resolve_for_model("tv:resnet18", TaskType.CLASSIFICATION, "torchvision_cls")
        self.assertEqual(b.backend_id, "torchvision_cls")
        b = BackendRegistry.resolve_for_model("yolo11n-cls.pt", TaskType.CLASSIFICATION, "ultralytics_yolo")
        self.assertEqual(b.backend_id, "ultralytics_yolo")

    def test_preprocess_batch_never_overwrites_same_names(self) -> None:
        from core.preprocess_engine import PREPROCESS_MARKER

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = []
            for d in ("track_000", "track_001"):
                p = root / "src" / d / "f0000.jpg"
                imwrite_unicode(p, _make_dummy_image())
                imgs.append(p)
            p = root / "src" / "track_001" / "f0000.png"
            imwrite_unicode(p, _make_dummy_image())
            imgs.append(p)
            out = root / "out"
            w = PreprocessBatchWorker(imgs, root / "src", out, PreprocessConfig(output_ext=".png"), preserve_subdirs=False)
            res = []
            w.finished_signal.connect(lambda ok, msg, d, n: res.append((ok, n)))
            w.run()
            self.assertEqual(res[0], (True, 3))
            self.assertEqual(len(list(out.glob("*.png"))), 3)
            self.assertTrue((out / PREPROCESS_MARKER).is_file())

    def test_preprocess_geometry_matches_pixels(self) -> None:
        from core.preprocess_engine import preprocess_geometry, transform_points

        img = np.zeros((300, 400, 3), np.uint8)
        img[100:110, 250:260] = (0, 0, 255)  # red square centred at (255, 105); padding is never red
        for cfg in (
            PreprocessConfig(crop_enabled=True, crop_left_pct=10, crop_top_pct=5, rotate_deg=90, resize_w=320, resize_h=320),
            PreprocessConfig(rotate_deg=270, flip_h=True, resize_mode="stretch", resize_w=200, resize_h=500),
            PreprocessConfig(rotate_deg=180, flip_v=True, resize_mode="keep_aspect_max", resize_w=256, resize_h=256),
            PreprocessConfig(resize_mode="letterbox_white", resize_w=640, resize_h=640),
        ):
            out, _, _ = apply_preprocess(img, cfg)
            M, (ow, oh) = preprocess_geometry(300, 400, cfg)
            self.assertEqual((ow, oh), (out.shape[1], out.shape[0]))
            (x, y), = transform_points([(255.0, 105.0)], M)
            ys, xs = np.where((out[:, :, 2] > 150) & (out[:, :, 0] < 100))
            self.assertLess(abs(xs.mean() - x), 2.5, cfg)
            self.assertLess(abs(ys.mean() - y), 2.5, cfg)
            # inverse brings it back
            (rx, ry), = transform_points([(x, y)], np.linalg.inv(M))
            self.assertAlmostEqual(rx, 255.0, places=3)
            self.assertAlmostEqual(ry, 105.0, places=3)

    def test_preprocess_travels_dataset_to_model_to_inference(self) -> None:
        from core.preprocess_engine import PREPROCESS_MARKER, model_sidecar_path, write_preprocess_marker
        from core.preprocess_link import (
            attach_preprocess_to_model,
            map_annotations_to_raw,
            prepare_autolabel_input,
            prepare_eval_input,
        )

        cfg = PreprocessConfig(crop_enabled=True, crop_left_pct=20, resize_w=128, resize_h=128, grayscale=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Preprocessed labeled folder -> export carries the marker
            pre = root / "pre"
            imgs = []
            for i in range(6):
                p = pre / f"{i}.png"
                imwrite_unicode(p, _make_dummy_image(128, 128))
                imgs.append(p)
            write_preprocess_marker(pre, cfg)
            st = ProjectStore()
            st.autosave = False
            st.root_dir = pre
            st.image_paths = imgs
            st.task = TaskType.CLASSIFICATION
            for i, p in enumerate(imgs):
                st.set_annotations(p, [Annotation(i % 2, "image", [])], record_undo=False)
            ds = root / "ds"
            summary = export_dataset(st, ExportOptions(ds, "cls_folder", 0.5, 0.25, 0.25))
            self.assertTrue((ds / PREPROCESS_MARKER).is_file())

            # Training attaches it to the model
            model = root / "best.tvcls.pt"
            model.write_bytes(b"x")
            self.assertIsNotNone(attach_preprocess_to_model(str(summary.yaml_path), str(model)))
            self.assertTrue(model_sidecar_path(model).is_file())

            # Preprocessed test set -> untouched; raw test set -> processed temp copy
            same, prep, note = prepare_eval_input(TaskType.CLASSIFICATION, str(model), str(ds))
            self.assertEqual(same, str(ds))
            self.assertIsNone(prep)
            raw = root / "raw_test"
            for c in ("OK", "NG"):
                imwrite_unicode(raw / c / "a.jpg", _make_dummy_image(400, 300))
            new_path, prep, note = prepare_eval_input(TaskType.CLASSIFICATION, str(model), str(raw))
            try:
                self.assertIsNotNone(prep)
                self.assertIn("Crop", note)
                processed = collect_images_for_test(Path(new_path) / "OK")
                self.assertEqual(imread_unicode(processed[0]).shape[:2], (128, 128))
                self.assertEqual(Path(prep.original(str(processed[0]))), (raw / "OK" / "a.jpg").resolve())
            finally:
                prep.cleanup()

            # Auto-label: predictions are mapped back onto the raw image
            raw_img = raw / "OK" / "a.jpg"
            paths, prep, inv, note = prepare_autolabel_input(str(model), [raw_img])
            try:
                self.assertIsNotNone(prep)
                key = str(raw_img.resolve())
                box = Annotation(0, "bbox", [(0.0, 16.0), (128.0, 112.0)])  # full processed width
                (mapped,) = map_annotations_to_raw([box], inv[key], (400, 300))
                (x1, y1), (x2, y2) = mapped.points
                self.assertAlmostEqual(x1, 80.0, delta=1.0)  # 20% left crop of a 400px-wide image
                self.assertAlmostEqual(x2, 400.0, delta=1.0)
            finally:
                prep.cleanup()

    def test_yolo_labels_follow_preprocessing_in_eval(self) -> None:
        import yaml as _yaml

        from core.preprocess_engine import write_preprocess_marker  # noqa: F401
        from core.preprocess_link import _transform_yolo_line
        from core.preprocess_engine import preprocess_geometry

        cfg = PreprocessConfig(rotate_deg=90, resize_w=100, resize_h=100, resize_mode="stretch")
        M, new_wh = preprocess_geometry(200, 400, cfg)  # raw 400x200
        # box covering the left half of the raw image -> after 90° CW it is the top half
        line = _transform_yolo_line("0 0.25 0.5 0.5 1.0", M, (400, 200), new_wh, TaskType.DETECTION)
        cid, cx, cy, bw, bh = line.split()
        self.assertAlmostEqual(float(cx), 0.5, places=3)
        self.assertAlmostEqual(float(cy), 0.25, places=3)
        self.assertAlmostEqual(float(bw), 1.0, places=3)
        self.assertAlmostEqual(float(bh), 0.5, places=3)
        self.assertTrue(_yaml)

    def test_anomaly_threshold_what_if(self) -> None:
        from core.backend_base import EvalResult, SampleEvalRecord
        from core.backends.anomaly_backend import anomaly_threshold_suggestions, apply_anomaly_threshold

        samples = [SampleEvalRecord(f"ok{i}", "OK", "", s, False) for i, s in enumerate([0.1, 0.2, 0.3, 0.45])] + [
            SampleEvalRecord(f"ng{i}", "NG", "", s, False) for i, s in enumerate([0.4, 0.7, 0.9])
        ]
        res = EvalResult(task=TaskType.ANOMALY, metrics={}, class_names=["OK", "NG"], samples=samples)
        apply_anomaly_threshold(res, 0.5)
        self.assertAlmostEqual(res.metrics["Tỷ lệ lọt lỗi (FN)"], 1 / 3)
        sug = anomaly_threshold_suggestions(res)
        self.assertAlmostEqual(sug["zero_escape"], 0.4)
        apply_anomaly_threshold(res, sug["zero_escape"])
        self.assertEqual(res.metrics["Tỷ lệ lọt lỗi (FN)"], 0.0)
        self.assertAlmostEqual(res.metrics["Tỷ lệ báo giả (FP)"], 0.25)
        self.assertEqual(sum(s.is_error for s in res.samples), 1)

        from core.anomaly_engine import AnomalyDetector

        with tempfile.TemporaryDirectory() as tmp:
            mp = Path(tmp) / "m.npz"
            np.savez_compressed(str(mp), memory_bank=np.zeros((2, 3), np.float32), threshold=np.array([0.5], np.float32),
                                ok_mean=np.array([0.1], np.float32), ok_std=np.array([0.1], np.float32),
                                img_size=np.array([224], np.int32))
            AnomalyDetector.update_threshold_in_file(mp, 0.4)
            self.assertAlmostEqual(float(np.load(str(mp))["threshold"][0]), 0.4, places=5)

    def test_torchvision_class_balance(self) -> None:
        import core.backends  # noqa: F401
        from core.backend_base import BackendRegistry, TrainCallbacks, TrainConfig

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val"):
                for cname, n in (("OK", 12), ("NG", 2)):
                    for i in range(n):
                        imwrite_unicode(root / "ds" / split / cname / f"{i}.png", _make_dummy_image(48, 48))
            logs = []
            BackendRegistry.get("torchvision_cls").train(
                TrainConfig(TaskType.CLASSIFICATION, str(root / "ds"), "tv:resnet18", "torchvision_cls", "cpu",
                            epochs=1, imgsz=64, batch=4, project_dir=str(root / "runs"), class_balance=True),
                TrainCallbacks(on_log=logs.append, on_epoch=lambda _: None, is_stop_requested=lambda: False),
            )
            self.assertTrue(any("Cân bằng lớp: BẬT" in m for m in logs))
            self.assertTrue(any("NG=2" in m for m in logs))

    def test_logging_hook_writes_file(self) -> None:
        import sys as _sys

        from core.app_logging import setup_logging

        import threading as _threading

        seen = []
        old_hook = _sys.excepthook
        old_thread_hook = _threading.excepthook
        try:
            log_path = setup_logging(on_unhandled=lambda s, p: seen.append(s))
            try:
                raise ValueError("boom-test")
            except ValueError:
                _sys.excepthook(*_sys.exc_info())
            self.assertTrue(seen and "boom-test" in seen[0])
            self.assertIn("boom-test", Path(log_path).read_text(encoding="utf-8"))
        finally:
            _sys.excepthook = old_hook
            _threading.excepthook = old_thread_hook

    def test_gui_settings_filter_and_csv(self) -> None:
        from PySide6.QtWidgets import QApplication

        from ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        settings_file = Path(os.environ["VTDL_SETTINGS_FILE"])
        if settings_file.exists():
            settings_file.unlink()
        win = MainWindow()
        win.train_tab.spin_epochs.setValue(77)
        win.train_tab.spin_workers.setValue(3)
        win.eval_tab.test_edit.setText("C:/some/test")
        win._save_settings()
        win2 = MainWindow()
        self.assertEqual(win2.train_tab.spin_epochs.value(), 77)
        self.assertEqual(win2.train_tab.spin_workers.value(), 3)
        self.assertEqual(win2.eval_tab.test_edit.text(), "C:/some/test")

        # Label list: sub-folder names, filter, search, next-unlabeled
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d in ("track_000", "track_001"):
                for i in range(2):
                    imwrite_unicode(root / d / f"f{i}.png", _make_dummy_image(64, 64))
            lt = win2.label_tab
            lt.open_folder_path(root)
            texts = [lt.img_list.item(i).text() for i in range(lt.img_list.count())]
            self.assertTrue(any("track_001/f0.png" in t for t in texts))
            first = lt._current_img_path
            lt.store.set_annotations(first, [Annotation(0, "image", [])], record_undo=False)
            lt.cmb_img_filter.setCurrentIndex(1)  # unlabeled only
            self.assertEqual(lt.img_list.count(), 3)
            lt.img_search_edit.setText("track_001")
            self.assertEqual(lt.img_list.count(), 2)
            lt._next_unlabeled_image()
            self.assertFalse(lt.store.is_labeled(lt._current_img_path))
            self.assertNotEqual(lt._current_img_path, first)

            self.assertEqual(win2.eval_tab._format_metric("Số vật thể lọt (FN)", 13.0), "13")
            self.assertEqual(win2.eval_tab._format_metric("Tỷ lệ lọt lỗi (FN)", 0.25), "25.00%")
            # close while the project folder still exists (closing saves the project)
            win.close()
            win2.close()
            app.processEvents()


class TestRunsLayout(unittest.TestCase):
    def test_train_and_eval_go_to_runs_train_and_runs_eval(self) -> None:
        import core.backends  # noqa: F401
        from core.eval_engine import EvalWorker
        from core.run_dirs import runs_root
        from core.train_engine import TrainWorker
        from core.backend_base import TrainConfig

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = os.environ.get("VTDL_RUNS_DIR")
            os.environ["VTDL_RUNS_DIR"] = str(root / "runs")
            try:
                for split in ("train", "val", "test"):
                    for cname in ("OK", "NG"):
                        for i in range(2):
                            imwrite_unicode(root / "ds" / split / cname / f"{i}.png", _make_dummy_image(48, 48))
                done = []
                tw = TrainWorker(TrainConfig(TaskType.CLASSIFICATION, str(root / "ds"), "tv:resnet18", "torchvision_cls",
                                             "cpu", epochs=1, imgsz=64, batch=4, run_name="my run"))
                tw.finished_signal.connect(lambda ok, msg, best: done.append((ok, best)))
                tw.run()
                ok, best = done[0]
                self.assertTrue(ok)
                run_dir = Path(best).parent
                self.assertEqual(run_dir.parent, runs_root() / "train")
                self.assertTrue(run_dir.name.endswith("_cls_my_run"))
                self.assertTrue((run_dir / "train_log.txt").is_file())

                outs = []
                for _ in range(2):  # two evaluations never overwrite each other
                    ew = EvalWorker(TaskType.CLASSIFICATION, best, str(root / "ds"), device="cpu")
                    ew.finished_signal.connect(lambda ok, msg, res: outs.append(res))
                    ew.run()
                eval_dirs = {Path(r.out_dir) for r in outs}
                self.assertEqual(len(eval_dirs), 2)
                for d in eval_dirs:
                    self.assertEqual(d.parent, runs_root() / "eval")
                    self.assertTrue(d.name.endswith("_cls_my_run") or "_cls_my_run_" in d.name, d.name)
                    for f in ("confusion_matrix.png", "results.csv", "results_metrics.csv"):
                        self.assertTrue((d / f).is_file(), f)
                self.assertEqual(sorted(p.name for p in (root / "runs").iterdir()), ["eval", "train"])
            finally:
                if old is None:
                    os.environ.pop("VTDL_RUNS_DIR", None)
                else:
                    os.environ["VTDL_RUNS_DIR"] = old


class TestEvalOverlay(unittest.TestCase):
    def test_match_details_and_preview_rendering_all_tasks(self) -> None:
        from PySide6.QtWidgets import QApplication

        from core.backend_base import SampleEvalRecord
        from core.backends.yolo_backend import _match_details
        from ui.widgets.eval_overlay import render_sample

        gts = [(0, np.array([0, 0, 10, 10.0])), (1, np.array([20, 20, 30, 30.0])), (1, np.array([60, 60, 70, 70.0]))]
        preds = [(0, np.array([0, 0, 10, 10.0]), 0.9), (0, np.array([20, 20, 30, 30.0]), 0.8), (2, np.array([90, 90, 99, 99.0]), 0.7)]
        self.assertEqual(_match_details(gts, preds), (["match", "wrong_cls", "missed"], ["match", "wrong_cls", "false"]))

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            img_p = Path(tmp) / "x.png"
            imwrite_unicode(img_p, _make_dummy_image(120, 90))
            objs = [
                {"src": "gt", "name": "vết nứt", "shape": "bbox", "points": [[10, 10], [50, 50]], "conf": None, "status": "missed"},
                {"src": "pred", "name": "lõm", "shape": "poly", "points": [[60, 10], [100, 20], [80, 60]], "conf": 0.4, "status": "false"},
            ]
            cases = [
                (TaskType.CLASSIFICATION, SampleEvalRecord(str(img_p), "Táo", "Đào", 0.8, True, "Đoán sai")),
                (TaskType.DETECTION, SampleEvalRecord(str(img_p), "1 obj", "1 obj", 0.4, True, "Lọt lỗi 1", None, objs)),
                (TaskType.ANOMALY, SampleEvalRecord(str(img_p), "OK", "OK", 0.1, False, "Chính xác", _make_dummy_image(120, 90))),
            ]
            for task, smp in cases:
                pm = render_sample(smp, task, 500, 400, threshold=0.3)
                self.assertFalse(pm.isNull(), task)
                self.assertLessEqual(pm.width(), 500)
                self.assertLessEqual(pm.height(), 400)
        self.assertIsNotNone(app)


class TestAutoLabelClasses(unittest.TestCase):
    def _store(self, root: Path, n: int = 3) -> ProjectStore:
        st = ProjectStore()
        st.autosave = False
        st.root_dir = root
        st.image_paths = [root / f"{i}.png" for i in range(n)]
        st.classes = []
        st.task = TaskType.DETECTION
        return st

    def test_class_filter_and_merge_modes(self) -> None:
        from core.autolabel_merge import apply_autolabel

        names = ["person", "car", "bus"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def preds():
                return {
                    str((root / "0.png").resolve()): [Annotation(0, "bbox", [(0, 0), (10, 10)], 0.9),
                                                      Annotation(1, "bbox", [(20, 20), (40, 40)], 0.8)],
                    str((root / "1.png").resolve()): [Annotation(2, "bbox", [(5, 5), (50, 50)], 0.7),
                                                      Annotation(0, "bbox", [(60, 60), (80, 80)], 0.6)],
                }

            # Only the selected class is kept and only it is added to the project (no 80 COCO classes)
            st = self._store(root)
            st.add_class("vết nứt")
            st.set_annotations(root / "1.png", [Annotation(0, "bbox", [(1, 1), (9, 9)])], record_undo=False)
            stats = apply_autolabel(st, preds(), names, "unlabeled_only", ["person"])
            self.assertEqual(sorted(c.name for c in st.classes), ["person", "vết nứt"])
            self.assertEqual(stats.images_skipped_labeled, 1)
            self.assertEqual(len(st.get_annotations(root / "0.png")), 1)  # car dropped
            self.assertEqual(len(st.get_annotations(root / "1.png")), 1)  # manual label untouched

            # append: keep the manual label, add new ones, skip duplicates on a second run
            st = self._store(root)
            manual = st.add_class("vết nứt").class_id
            st.set_annotations(root / "1.png", [Annotation(manual, "bbox", [(1, 1), (9, 9)])], record_undo=False)
            apply_autolabel(st, preds(), names, "append", None)
            self.assertEqual(len(st.get_annotations(root / "1.png")), 3)
            again = apply_autolabel(st, preds(), names, "append", None)
            self.assertEqual(again.labels_added, 0)
            self.assertGreaterEqual(again.duplicates_skipped, 2)

            # replace: only labels of the selected classes are replaced
            st = self._store(root)
            manual = st.add_class("vết nứt").class_id
            person = st.add_class("person").class_id
            st.set_annotations(root / "1.png", [Annotation(manual, "bbox", [(1, 1), (9, 9)]),
                                                Annotation(person, "bbox", [(90, 90), (99, 99)])], record_undo=False)
            stats = apply_autolabel(st, preds(), names, "replace", ["person"])
            anns = st.get_annotations(root / "1.png")
            self.assertEqual(sorted(st.get_class(a.class_id).name for a in anns), ["person", "vết nứt"])
            self.assertEqual(stats.labels_removed, 1)
            self.assertTrue(st.can_undo(root / "1.png"))

            # classification: a filtered-out prediction leaves the image unlabeled, never forced
            st = self._store(root)
            st.task = TaskType.CLASSIFICATION
            cls_preds = {str((root / "0.png").resolve()): [Annotation(1, "image", [], 0.9)]}
            apply_autolabel(st, cls_preds, ["OK", "NG"], "unlabeled_only", ["OK"])
            self.assertFalse(st.is_labeled(root / "0.png"))

    def test_one_label_per_object(self) -> None:
        from core.autolabel_merge import apply_autolabel, suppress_overlaps

        # same capsule predicted as pill_2 (0.86) and pill_4 (0.01) + a duplicate pill_4 box
        anns = [Annotation(1, "bbox", [(10, 10), (60, 40)], 0.86),
                Annotation(3, "bbox", [(12, 11), (61, 42)], 0.01),
                Annotation(3, "bbox", [(11, 9), (59, 41)], 0.02),
                Annotation(3, "bbox", [(100, 100), (150, 130)], 0.03)]
        kept, n = suppress_overlaps(anns)
        self.assertEqual(n, 2)
        self.assertEqual(sorted((a.class_id, a.confidence) for a in kept), [(1, 0.86), (3, 0.03)])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = [root / "a.png"]
            preds = {str(imgs[0].resolve()): anns}
            names = ["pill_1", "pill_2", "pill_3", "pill_4"]
            for one, expected in ((False, 4), (True, 2)):
                st = self._store(root, 1)
                stats = apply_autolabel(st, preds, names, "unlabeled_only", None, record_undo=False, one_label_per_object=one)
                self.assertEqual(len(st.get_annotations(imgs[0])), expected)
            # append: a new box (any class) on top of an existing manual label is not added
            st = self._store(root, 1)
            manual = st.add_class("pill").class_id
            st.set_annotations(imgs[0], [Annotation(manual, "bbox", [(10, 10), (60, 40)])], record_undo=False)
            stats = apply_autolabel(st, preds, names, "append", None, record_undo=False)
            got = st.get_annotations(imgs[0])
            self.assertEqual(len(got), 2)  # manual 'pill' + the separate pill_4 at (100,100)
            self.assertEqual(stats.duplicates_skipped, 1)

    def test_model_class_names_and_worker_filter(self) -> None:
        import ultralytics

        import core.backends  # noqa: F401
        from core.autolabel_engine import AutoLabelWorker, read_model_class_names

        model = ROOT / "models" / "yolo11n.pt"
        if not model.is_file():
            self.skipTest("yolo11n.pt not available offline")
        names = read_model_class_names(str(model), TaskType.DETECTION)
        self.assertEqual(len(names), 80)
        self.assertEqual(names[0], "person")
        bus = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
        out = []
        w = AutoLabelWorker(str(model), [bus], TaskType.DETECTION, conf=0.3, device="cpu", class_filter=["bus"])
        w.finished_signal.connect(lambda ok, msg, preds, n, t: out.append((ok, preds)))
        w.run()
        ok, preds = out[0]
        self.assertTrue(ok)
        anns = list(preds.values())[0]
        self.assertTrue(anns)
        self.assertTrue(all(names[a.class_id] == "bus" for a in anns))

    def test_fresh_mode_ignores_existing_project(self) -> None:
        from core.autolabel_merge import apply_autolabel, existing_project_summary

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = [root / "a.png", root / "b.png"]
            for p in imgs:
                imwrite_unicode(p, _make_dummy_image(64, 64))
            old = ProjectStore()
            old.load_from_folder(root, imgs, default_task=TaskType.DETECTION)
            old.classes = []
            car = old.add_class("car").class_id
            old.add_class("dog")
            old.set_annotations(imgs[0], [Annotation(car, "bbox", [(1, 1), (9, 9)])], record_undo=False)
            self.assertEqual(existing_project_summary(root), (1, 2))

            preds = {str(p.resolve()): [Annotation(0, "bbox", [(10, 10), (30, 30)], 0.9)] for p in imgs}
            # default mode keeps the old project: old classes + old labels stay -> the reported confusion
            kept = ProjectStore()
            kept.autosave = False
            kept.load_from_folder(root, imgs, quarantine_corrupt=False)
            st = apply_autolabel(kept, preds, ["person", "car"], "unlabeled_only", ["person"])
            self.assertEqual(sorted(c.name for c in kept.classes), ["car", "dog", "person"])
            self.assertEqual(st.skipped_keys, {kept.image_key(imgs[0])})
            self.assertEqual(st.changed_keys, {kept.image_key(imgs[1])})
            # fresh mode: start from an empty store -> only the selected class and new labels
            fresh = ProjectStore()
            fresh.autosave = False
            fresh.root_dir = root
            fresh.image_paths = imgs
            fresh.classes = []
            st = apply_autolabel(fresh, preds, ["person", "car"], "fresh", ["person"])
            self.assertEqual([c.name for c in fresh.classes], ["person"])
            self.assertEqual(st.images_changed, 2)

    def test_class_filter_widget(self) -> None:
        from PySide6.QtWidgets import QApplication

        from ui.widgets.class_filter import ClassFilterWidget

        app = QApplication.instance() or QApplication([])
        w = ClassFilterWidget(lambda: ["person", "car", "truck"])
        self.assertIsNone(w.selected_names())  # not loaded -> no filter
        self.assertTrue(w.load_from_model())
        self.assertIsNone(w.selected_names())  # all ticked -> no filter
        w.search_edit.setText("ca")
        w._set_all(False)  # only the visible 'car' is unticked
        self.assertEqual(w.selected_names(), ["person", "truck"])
        w.set_class_names(["person", "car", "truck", "bus"])  # previous ticks kept, new class ticked
        self.assertEqual(w.selected_names(), ["person", "truck", "bus"])
        self.assertIsNotNone(app)


class TestLabelingPerformance(unittest.TestCase):
    def test_store_caches_and_deferred_save(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = [root / f"t{i // 5}" / f"{i}.png" for i in range(20)]
            st = ProjectStore()
            st.load_from_folder(root, imgs)
            # cached keys stay relative to the project folder
            self.assertEqual(st.image_key(imgs[7]), "t1/7.png")
            self.assertEqual(st.image_key(imgs[7]), "t1/7.png")
            # deferred save: edits only schedule, flush writes once
            scheduled = []
            st.save_scheduler = lambda: scheduled.append(1)
            for p in imgs[:3]:
                st.set_annotations(p, [Annotation(1, "bbox", [(0, 0), (5, 5)])])
            self.assertEqual(len(scheduled), 3)
            self.assertFalse((root / "_vtdl_project.json").exists())
            st.flush()
            self.assertTrue((root / "_vtdl_project.json").exists())
            # incremental serializer == plain json of the payload, before and after an edit
            self.assertEqual(json.loads(st._serialize()), json.loads(json.dumps(st._payload())))
            st.set_annotations(imgs[1], [Annotation(0, "polygon", [(1, 1), (9, 1), (5, 8)])])
            self.assertEqual(json.loads(st._serialize()), json.loads(json.dumps(st._payload())))
            self.assertEqual(st.class_counts(), {1: 2, 0: 1})
            self.assertIsNone(st.snapshot_copy().save_scheduler)

    def test_canvas_cached_layer_is_pixel_identical(self) -> None:
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication

        from core.types import ClassConfig
        from ui.widgets.canvas import LabelingCanvas

        app = QApplication.instance() or QApplication([])
        rng = np.random.default_rng(3)
        cv = LabelingCanvas()
        cv.resize(700, 450)
        cv.set_task(TaskType.DETECTION)
        cv.set_classes([ClassConfig(0, "a", "#22C55E"), ClassConfig(1, "b", "#EF4444")])
        anns = []
        for i in range(60):
            x, y = rng.uniform(0, 1500), rng.uniform(0, 800)
            anns.append(Annotation(i % 2, "bbox", [(x, y), (x + 150, y + 100)], 0.7) if i % 2 else
                        Annotation(i % 2, "polygon", [(x, y), (x + 90, y + 10), (x + 60, y + 80)]))
        cv.set_image_bgr(np.full((900, 1600, 3), 110, np.uint8), anns, fit=True)
        cv.selected_idx = 4

        def grab():
            img = QImage(cv.size(), QImage.Format.Format_ARGB32_Premultiplied)
            cv.render(img)
            return img

        idle = grab()
        for mode in ("move_shape", "drag_vertex", "draw_bbox"):
            cv._mode = mode
            grab()
            self.assertTrue(grab() == idle, mode)
        cv._mode = "idle"
        self.assertIsNotNone(app)


class TestYoloeFewShot(unittest.TestCase):
    def test_reference_collection_from_project(self) -> None:
        from core.fewshot_yoloe import collect_references, example_counts

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = [root / f"{i}.png" for i in range(4)]
            st = ProjectStore()
            st.autosave = False
            st.load_from_folder(root, imgs)
            st.classes = []
            crack = st.add_class("vết nứt").class_id
            dent = st.add_class("lõm").class_id
            st.add_class("bụi")  # no example at all
            st.set_annotations(imgs[0], [Annotation(crack, "bbox", [(1, 1), (20, 20)]),
                                         Annotation(dent, "polygon", [(30, 30), (60, 30), (45, 60)])], record_undo=False)
            st.set_annotations(imgs[2], [Annotation(crack, "bbox", [(5, 5), (40, 40)])], record_undo=False)
            boxes, images = example_counts(st)
            self.assertEqual(boxes, {"vết nứt": 2, "lõm": 1})
            self.assertEqual(images, {"vết nứt": 2, "lõm": 1})
            ref = collect_references(st, ["vết nứt", "lõm"])
            self.assertEqual(len(ref.images), 2)
            first = ref.images[0]
            self.assertEqual(first.class_idx.tolist(), [0, 1])
            self.assertEqual(first.boxes[1].tolist(), [30.0, 30.0, 60.0, 60.0])  # polygon -> its box
            only_dent = collect_references(st, ["lõm"])
            self.assertEqual([r.path.name for r in only_dent.images], ["0.png"])

    def test_yoloe_prototypes_label_other_images(self) -> None:
        import ultralytics

        from core.fewshot_yoloe import FewShotAutoLabelWorker, ReferenceImage, ReferenceSet, list_yoloe_models

        models = list_yoloe_models()
        if not models:
            self.skipTest("no yoloe-*.pt in models/")
        assets = Path(ultralytics.__file__).parent / "assets"
        bus, zid = assets / "bus.jpg", assets / "zidane.jpg"
        # Two person boxes on bus.jpg as the only examples (pixel coords from the image)
        boxes = np.array([[48, 398, 245, 902], [221, 405, 345, 857]], dtype=np.float32)
        ref = ReferenceSet(["người"], [ReferenceImage(bus, boxes, np.array([0, 0]))], {"người": 2}, {"người": 1})
        for task, shape in ((TaskType.DETECTION, "bbox"), (TaskType.SEGMENTATION, "polygon")):
            out = []
            w = FewShotAutoLabelWorker(models[0][0], [zid], ref, task, conf=0.25, device="cpu")
            w.finished_signal.connect(lambda ok, msg, preds, names, t: out.append((ok, msg, preds, names)))
            w.run()
            ok, msg, preds, names = out[0]
            self.assertTrue(ok, msg)
            self.assertEqual(names, ["người"])
            anns = list(preds.values())[0]
            self.assertGreaterEqual(len(anns), 2)  # both players found on an unseen image
            self.assertTrue(all(a.shape_type == shape for a in anns))
        bad = []
        w = FewShotAutoLabelWorker(models[0][0], [zid], ref, TaskType.CLASSIFICATION, device="cpu")
        w.finished_signal.connect(lambda ok, msg, *_: bad.append(ok))
        w.run()
        self.assertEqual(bad, [False])


class TestFewShotTraining(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._old_runs = os.environ.get("VTDL_RUNS_DIR")
        os.environ["VTDL_RUNS_DIR"] = str(self.root / "runs")

    def tearDown(self) -> None:
        if self._old_runs is None:
            os.environ.pop("VTDL_RUNS_DIR", None)
        else:
            os.environ["VTDL_RUNS_DIR"] = self._old_runs
        self._tmp.cleanup()

    def test_background_images(self) -> None:
        d = self.root / "imgs"
        imgs = [d / f"{i}.png" for i in range(3)]
        for p in imgs:
            imwrite_unicode(p, _make_dummy_image(64, 64))
        st = ProjectStore()
        st.load_from_folder(d, imgs, default_task=TaskType.DETECTION)
        st.set_annotations(imgs[0], [Annotation(0, "bbox", [(1, 1), (20, 20)])])
        st.set_annotations(imgs[1], [Annotation(0, "bbox", [(2, 2), (30, 30)])])
        st.set_background(imgs[1], True)  # marking removes its labels (undoable)
        self.assertTrue(st.is_background(imgs[1]))
        self.assertFalse(st.is_labeled(imgs[1]))
        self.assertTrue(st.is_reviewed(imgs[1]))
        self.assertFalse(st.is_reviewed(imgs[2]))
        st.undo(imgs[1])  # labels back -> no longer "empty"
        self.assertFalse(st.is_background(imgs[1]))
        st.set_background(imgs[2], True)
        st.save()
        st2 = ProjectStore()
        st2.load_from_folder(d, imgs)
        self.assertTrue(st2.is_background(imgs[2]))
        out = export_dataset(st2, ExportOptions(self.root / "ds", "yolo", 1.0, 0.0, 0.0))
        self.assertEqual(out.train_count, 3)  # 2 labeled + 1 background
        empty_labels = [f for f in (self.root / "ds" / "labels" / "train").glob("*.txt") if not f.read_text().strip()]
        self.assertEqual(len(empty_labels), 1)

    def test_plan_and_prototype_classifier(self) -> None:
        from core.autolabel_engine import AutoLabelWorker
        from core.eval_engine import EvalWorker
        from core.fewshot_train import FewShotTrainWorker, analyse_project, list_fewshot_models, read_fewshot_meta

        d = self.root / "cls"
        colors = {"đỏ": (40, 40, 220), "xanh": (60, 200, 60), "lam": (220, 80, 40)}
        rng = np.random.default_rng(0)
        imgs, labels = [], []
        for name, col in colors.items():
            for i in range(6):
                img = np.clip(np.full((80, 80, 3), col, np.float32) + rng.normal(0, 18, (80, 80, 3)), 0, 255).astype(np.uint8)
                p = d / f"{name}_{i}.png"
                imwrite_unicode(p, img)
                imgs.append(p)
                labels.append(name)
        st = ProjectStore()
        st.autosave = False
        st.load_from_folder(d, imgs, default_task=TaskType.CLASSIFICATION)
        st.classes = []
        ids = {n: st.add_class(n).class_id for n in colors}
        self.assertFalse(analyse_project(st).ok)  # nothing labeled yet
        shots = [(p, n) for p, n in zip(imgs, labels) if int(p.stem.split("_")[1]) < 3]  # 3 shots per class
        for p, n in shots:
            st.set_annotations(p, [Annotation(ids[n], "image", [])], record_undo=False)
        plan = analyse_project(st)
        self.assertTrue(plan.ok)
        self.assertTrue(any("nên ≥" in w for w in plan.warnings))

        res = []
        w = FewShotTrainWorker(st.snapshot_copy(), "màu", device="cpu")
        w.finished_signal.connect(lambda ok, msg, path, meta: res.append((ok, msg, path, meta)))
        w.run()
        ok, msg, path, meta = res[0]
        self.assertTrue(ok, msg)
        self.assertTrue(path.endswith(".fscls.npz"))
        self.assertEqual(read_fewshot_meta(path)["classes"], list(colors))
        self.assertEqual([p for p, _, _ in list_fewshot_models(TaskType.CLASSIFICATION)], [path])

        unseen = [(p, n) for p, n in zip(imgs, labels) if int(p.stem.split("_")[1]) >= 3]
        al = []
        aw = AutoLabelWorker(path, [p for p, _ in unseen], TaskType.CLASSIFICATION, conf=0.05, device="cpu")
        aw.finished_signal.connect(lambda ok, msg, preds, names, t: al.append((ok, preds, names)))
        aw.run()
        ok, preds, names = al[0]
        self.assertTrue(ok)
        correct = sum(1 for p, n in unseen if preds[str(p.resolve())] and names[preds[str(p.resolve())][0].class_id] == n)
        self.assertEqual(correct, len(unseen))

        for split, items in (("test", unseen),):
            for p, n in items:
                imwrite_unicode(self.root / "testset" / split / n / p.name, imread_unicode(p))
        ev = []
        ew = EvalWorker(TaskType.CLASSIFICATION, path, str(self.root / "testset"), device="cpu")
        ew.finished_signal.connect(lambda ok, msg, r: ev.append((ok, r)))
        ew.run()
        self.assertTrue(ev[0][0])
        self.assertAlmostEqual(ev[0][1].metrics["Top-1 Accuracy"], 1.0)

    def test_yolo_fewshot_finetune_smoke(self) -> None:
        from core.fewshot_train import FewShotTrainWorker, fewshot_yolo_settings, list_fewshot_models

        if not (ROOT / "models" / "yolo11n.pt").is_file():
            self.skipTest("yolo11n.pt not available offline")
        epochs, batch, extra = fewshot_yolo_settings(TaskType.SEGMENTATION, 10)
        self.assertEqual((epochs, extra["freeze"], extra["copy_paste"]), (240, 10, 0.3))
        d = self.root / "det"
        imgs = []
        st = ProjectStore()
        st.autosave = False
        st.load_from_folder(d, [], default_task=TaskType.DETECTION)
        st.classes = []
        cid = st.add_class("hộp").class_id
        rng = np.random.default_rng(2)
        for i in range(5):
            img = np.full((160, 160, 3), 90, np.uint8)
            x, y = int(rng.integers(10, 90)), int(rng.integers(10, 90))
            img[y : y + 50, x : x + 50] = (30, 200, 240)
            p = d / f"{i}.png"
            imwrite_unicode(p, img)
            imgs.append(p)
            st.image_paths.append(p)
            st.set_annotations(p, [Annotation(cid, "bbox", [(x, y), (x + 50, y + 50)])], record_undo=False)
        res = []
        w = FewShotTrainWorker(st.snapshot_copy(), "hop", device="cpu", base_model=str(ROOT / "models" / "yolo11n.pt"),
                               epochs=2, imgsz=160)
        w.finished_signal.connect(lambda ok, msg, path, meta: res.append((ok, msg, path, meta)))
        w.run()
        ok, msg, path, meta = res[0]
        self.assertTrue(ok, msg)
        self.assertTrue(Path(path).is_file())
        self.assertEqual(meta["type"], "yolo_finetune")
        self.assertEqual(meta["frozen_layers"], 10)
        self.assertIn("recommended_conf", meta)
        self.assertEqual(list_fewshot_models(TaskType.DETECTION)[0][0], path)
        self.assertEqual(list_fewshot_models(TaskType.SEGMENTATION), [])

    def test_fewshot_dialog_builds(self) -> None:
        from PySide6.QtWidgets import QApplication

        from ui.widgets.fewshot_dialog import FewShotTrainDialog

        app = QApplication.instance() or QApplication([])
        st = ProjectStore()
        st.autosave = False
        st.task = TaskType.OBB
        dlg = FewShotTrainDialog(st)
        self.assertFalse(dlg.btn_start.isEnabled())  # nothing labeled -> blocked with an explanation
        self.assertIsNotNone(app)


def collect_images_for_test(folder: Path):
    from core.io_utils import collect_images

    return collect_images(folder)


if __name__ == "__main__":
    unittest.main(verbosity=2)
