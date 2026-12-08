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
            orig_payload = st._payload
            st._payload = lambda: (calls.append(1), orig_payload())[1]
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


def collect_images_for_test(folder: Path):
    from core.io_utils import collect_images

    return collect_images(folder)


if __name__ == "__main__":
    unittest.main(verbosity=2)
