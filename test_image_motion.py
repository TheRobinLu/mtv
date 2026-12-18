import os
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from image_motion import (AnimatedSource, EFFECTS, FRAMES, Motion, MotionDialog,
                          export_animated_webp, export_mp4, export_webp, motion_device, mp4_encoder)
from mtv import tool


class MotionTests(unittest.TestCase):
    def test_webp_exports_prefer_gpu_for_static_and_animated_sources(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        for animated in (False, True):
            with self.subTest(animated=animated):
                jobs = []
                def job_type(fn):
                    jobs.append(fn)
                    return Mock()
                dialog = MotionDialog(job_type)
                self.assertTrue(dialog.prefer_gpu.isChecked())
                dialog.source = Path("source.webp")
                dialog.photo = Image.new("RGBA", (30, 30), "red")
                dialog.canvas.load(dialog.photo)
                dialog.fill_mask(255)
                source = Mock() if animated else None
                dialog.animated_source = source
                with patch("image_motion.motion_device", return_value=("cuda:0", "GPU：Test GPU")) as select, \
                     patch("image_motion.Motion") as motion, \
                     patch("image_motion.export_webp") as export_static, \
                     patch("image_motion.export_animated_webp") as export_animated, \
                     patch.object(QFileDialog, "getSaveFileName", return_value=("output.webp", "")):
                    dialog.export()
                    select.assert_called_once_with(True)
                    self.assertEqual(motion.call_args.kwargs["device"], "cuda:0")
                    jobs[0]()
                    if animated:
                        export_animated.assert_called_once_with(motion.return_value, source, "output.webp")
                        export_static.assert_not_called()
                    else:
                        export_static.assert_called_once_with(motion.return_value, "output.webp")
                        export_animated.assert_not_called()
                    dialog.job.result.connect.call_args.args[0]("output.webp")
                    self.assertIn("<a href=", dialog.status.text())
                    self.assertIn("output.webp", dialog.status.text())
                dialog.job = None
                dialog.reject()
        self.assertIsNotNone(app)

    def test_device_selection_reports_cpu_when_cuda_is_unavailable(self):
        self.assertEqual(motion_device(False), ("cpu", "CPU（手动选择）"))
        with patch.dict("sys.modules", {"torch": None}):
            device, label = motion_device()
        self.assertEqual(device, "cpu")
        self.assertIn("未安装", label)

    def test_dialog_uses_selected_device_and_shows_encoder(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        dialog = MotionDialog(None)
        dialog.source = Path("source.png")
        dialog.photo = Image.new("RGBA", (30, 30), "red")
        dialog.canvas.load(dialog.photo)
        dialog.fill_mask(255)
        dialog.prefer_gpu.setChecked(False)
        self.assertEqual(dialog.motion().device, "cpu")
        self.assertIn("手动选择", dialog.device_info.text())
        dialog.prefer_gpu.setChecked(True)
        with patch("image_motion.motion_device", return_value=("cuda:0", "GPU：Test GPU")), \
             patch("image_motion.Motion") as motion, \
             patch("image_motion.mp4_encoder", return_value=("h264_nvenc", "MP4 编码：NVIDIA NVENC")), \
             patch.object(QFileDialog, "getSaveFileName", return_value=("", "")):
            motion.return_value.device = "cuda:0"
            dialog.export(format="mp4")
            self.assertEqual(motion.call_args.kwargs["device"], "cuda:0")
            self.assertIn("Test GPU", dialog.device_info.text())
            self.assertIn("NVENC", dialog.device_info.text())
        dialog.reject()
        self.assertIsNotNone(app)

    def test_mp4_encoder_selection_reports_missing_nvenc_and_errors(self):
        with patch("image_motion.subprocess.check_output", return_value=" V..... libx264"):
            self.assertEqual(mp4_encoder("cuda:0"), ("libx264", "MP4 编码：CPU（FFmpeg 未提供 NVENC）"))
        with patch("image_motion.subprocess.check_output", return_value=" V....D h264_nvenc"):
            self.assertEqual(mp4_encoder("cuda:0")[0], "h264_nvenc")
        with patch("image_motion.subprocess.check_output", side_effect=subprocess.CalledProcessError(1, "ffmpeg")):
            with self.assertRaises(subprocess.CalledProcessError):
                mp4_encoder("cuda:0")

    def test_mp4_pads_odd_dimensions_flattens_alpha_and_preserves_static_duration(self):
        photo = Image.new("RGBA", (81, 63), (255, 0, 0, 0))
        ImageDraw.Draw(photo).rectangle((20, 10, 60, 50), fill=(20, 40, 60, 255))
        motion = Motion(photo, Image.new("L", photo.size, 255), "细雨朦朦", 70)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "motion.mp4"
            export_mp4(motion, path)
            probe = json.loads(subprocess.check_output(
                [tool("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))
            stream = probe["streams"][0]
            self.assertEqual((stream["width"], stream["height"]), (82, 64))
            self.assertEqual(stream["codec_name"], "h264")
            self.assertAlmostEqual(float(probe["format"]["duration"]), 4, places=2)
            raw = subprocess.check_output(
                [tool("ffmpeg"), "-v", "error", "-i", str(path), "-frames:v", "1",
                 "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            frame = np.frombuffer(raw, np.uint8).reshape(64, 82, 3)
            self.assertLess(frame[:5, :5].max(), 10)
            self.assertGreater(frame[30, 40].max(), 30)

    def test_mp4_animated_source_preserves_timing_and_source_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = Image.new("RGBA", (80, 80), "red")
            second = Image.new("RGBA", first.size, "blue")
            source_path, output = root / "source.webp", root / "output.mp4"
            first.save(source_path, save_all=True, append_images=[second],
                       duration=[170, 310], loop=0, lossless=True)
            mask = Image.new("L", first.size)
            ImageDraw.Draw(mask).rectangle((30, 30, 50, 50), fill=255)
            motion = Motion(first, mask, "细雨朦朦", 70)
            export_mp4(motion, output, source=AnimatedSource(source_path, first.size))
            info = json.loads(subprocess.check_output(
                [tool("ffprobe"), "-v", "error", "-show_format", "-of", "json", str(output)]))
            self.assertAlmostEqual(float(info["format"]["duration"]), 0.480, delta=0.005)
            for time, channel in ((0, 0), (0.25, 2)):
                raw = subprocess.check_output(
                    [tool("ffmpeg"), "-v", "error", "-ss", str(time), "-i", str(output),
                     "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
                self.assertGreater(np.frombuffer(raw, np.uint8).reshape(80, 80, 3)[5, 5, channel], 230)

    def test_large_stars_have_cross_rays_and_twinkle_within_selection(self):
        photo = Image.new("RGBA", (100, 100), (0, 0, 0, 128))
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((20, 20, 80, 80), fill=255)
        motion = Motion(photo, mask, "星空闪烁", 70)
        self.assertGreaterEqual(len(motion.large_stars), 1)
        self.assertLessEqual(len(motion.large_stars), 5)
        for x, y, _, _, _ in motion.large_stars:
            self.assertGreater(mask.getpixel((x, y)), 0)
        motion.stars = []
        motion.large_stars = [(50, 50, 0, 1, 1)]

        bright = motion.frame(0)
        self.assertGreater(bright.getpixel((54, 50))[0], bright.getpixel((54, 54))[0])
        self.assertGreater(bright.getpixel((50, 54))[0], bright.getpixel((54, 54))[0])
        self.assertEqual(bright.getpixel((50, 50))[3], 128)
        np.testing.assert_array_equal(motion.frame(FRAMES // 2), photo)
        np.testing.assert_array_equal(motion.frame(FRAMES), bright)
        np.testing.assert_array_equal(np.asarray(bright)[np.asarray(mask) == 0],
                                      np.asarray(photo)[np.asarray(mask) == 0])

    def test_zoom_preserves_full_resolution_mask_and_brush_coordinates(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        dialog = MotionDialog(None)
        dialog.resize(800, 600)
        dialog.canvas.load(Image.new("RGBA", (1200, 800), "black"))
        dialog.canvas.radius = 2
        dialog.show()
        app.processEvents()

        self.assertEqual(dialog.canvas.mask.size, (1200, 800))
        QTest.mouseClick(dialog.canvas, Qt.MouseButton.LeftButton, pos=QPoint(210, 105))
        self.assertEqual(dialog.canvas.mask.getpixel((400, 200)), 255)
        before = dialog.canvas.mask.tobytes()
        dialog.zoom.setValue(200)
        app.processEvents()
        self.assertEqual(dialog.canvas.mask.tobytes(), before)
        self.assertGreater(dialog.scroll.horizontalScrollBar().maximum(), 0)
        self.assertGreater(dialog.scroll.verticalScrollBar().maximum(), 0)
        dialog.canvas.erase = True
        QTest.mouseClick(dialog.canvas, Qt.MouseButton.LeftButton, pos=QPoint(420, 210))
        self.assertEqual(dialog.canvas.mask.getpixel((400, 200)), 0)
        self.assertEqual(dialog.canvas.mask.getpixel((397, 200)), 255)
        horizontal = dialog.scroll.horizontalScrollBar()
        vertical = dialog.scroll.verticalScrollBar()
        horizontal.setValue(round(horizontal.maximum() * 0.7))
        vertical.setValue(round(vertical.maximum() * 0.3))
        viewport = dialog.scroll.viewport()
        center = ((horizontal.value() + viewport.width() / 2) / dialog.canvas.width(),
                  (vertical.value() + viewport.height() / 2) / dialog.canvas.height())
        dialog.zoom.setValue(400)
        app.processEvents()
        self.assertAlmostEqual((horizontal.value() + viewport.width() / 2) / dialog.canvas.width(),
                               center[0], delta=0.01)
        self.assertAlmostEqual((vertical.value() + viewport.height() / 2) / dialog.canvas.height(),
                               center[1], delta=0.01)
        dialog.reject()

    def test_new_effects_move_different_regions_and_follow_strength(self):
        rng = np.random.default_rng(42)
        pixels = rng.integers(10, 246, (200, 200, 4), dtype=np.uint8)
        pixels[:, :, 3] = 255
        photo = Image.fromarray(pixels)
        mask = Image.new("L", photo.size, 255)
        original = pixels[:, :, :3].astype(int)
        changes = {}
        for effect in ("烟汽扰动", "长发飘逸", "枝叶摇曳"):
            with self.subTest(effect=effect):
                strong = np.asarray(Motion(photo, mask, effect, 100).frame(12))[:, :, :3].astype(int)
                weak = np.asarray(Motion(photo, mask, effect, 10).frame(12))[:, :, :3].astype(int)
                changes[effect] = np.abs(strong - original).mean(axis=2)
                self.assertGreater(changes[effect].mean(), np.abs(weak - original).mean())
        hair = changes["长发飘逸"]
        leaves = changes["枝叶摇曳"]
        self.assertGreater(hair[170:200, 20:180].mean(), hair[:30, 20:180].mean() * 2)
        self.assertGreater(leaves[:30, 20:180].mean(), leaves[170:200, 20:180].mean() * 2)
        self.assertFalse(np.array_equal(changes["烟汽扰动"], hair))
        self.assertFalse(np.array_equal(hair, leaves))

    def test_animated_webp_preserves_original_frames_timing_and_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            source_path = Path(tmp) / "source.webp"
            output_path = Path(tmp) / "output.webp"
            first = Image.new("RGBA", (100, 100), (20, 40, 60, 255))
            second = Image.new("RGBA", first.size, (80, 100, 120, 255))
            first.save(source_path, save_all=True, append_images=[second], duration=[170, 310],
                       loop=3, lossless=True)
            mask = Image.new("L", first.size)
            ImageDraw.Draw(mask).rectangle((20, 20, 80, 80), fill=255)
            motion = Motion(first, mask, "星空闪烁", 70)
            motion.stars = [(50, 50, 0, 1)]
            motion.large_stars = []
            source = AnimatedSource(source_path, first.size)

            export_animated_webp(motion, source, output_path)

            with Image.open(output_path) as output:
                self.assertTrue(output.is_animated)
                self.assertEqual(output.info["loop"], 3)
                elapsed = 0
                first_pixel = second_pixel = None
                for index in range(output.n_frames):
                    output.seek(index)
                    output.load()
                    if elapsed == 0:
                        first_pixel = output.convert("RGBA")
                    if elapsed == 170:
                        second_pixel = output.convert("RGBA")
                    elapsed += output.info["duration"]
                self.assertEqual(elapsed, 480)
                self.assertIsNotNone(second_pixel)
                self.assertEqual(first_pixel.getpixel((0, 0)), first.getpixel((0, 0)))
                self.assertEqual(second_pixel.getpixel((0, 0)), second.getpixel((0, 0)))
                self.assertGreater(first_pixel.getpixel((50, 50))[0], first.getpixel((50, 50))[0])

    def test_new_effects_overlay_animated_webp(self):
        rng = np.random.default_rng(7)
        first = Image.fromarray(rng.integers(0, 256, (80, 80, 3), dtype=np.uint8)).convert("RGBA")
        second = Image.fromarray(rng.integers(0, 256, (80, 80, 3), dtype=np.uint8)).convert("RGBA")
        mask = Image.new("L", first.size)
        ImageDraw.Draw(mask).rectangle((10, 10, 69, 69), fill=255)
        outside = np.asarray(mask) == 0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.webp"
            first.save(path, save_all=True, append_images=[second], duration=[170, 310], loop=0, lossless=True)
            source = AnimatedSource(path, first.size)
            for effect in ("烟汽扰动", "长发飘逸", "枝叶摇曳"):
                with self.subTest(effect=effect):
                    output_path = Path(tmp) / f"{effect}.webp"
                    export_animated_webp(Motion(first, mask, effect, 100), source, output_path)
                    with Image.open(output_path) as output:
                        frame = np.asarray(output.convert("RGBA"))
                        np.testing.assert_array_equal(frame[outside], np.asarray(first)[outside])
                        self.assertFalse(np.array_equal(frame, np.asarray(first)))
                        duration = 0
                        for index in range(output.n_frames):
                            output.seek(index)
                            output.load()
                            duration += output.info["duration"]
                        self.assertEqual(duration, 480)

    def test_open_and_preview_animated_webp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            source_path = Path(tmp) / "source.webp"
            first = Image.new("RGBA", (30, 30), "red")
            second = Image.new("RGBA", first.size, "blue")
            first.save(source_path, save_all=True, append_images=[second], duration=[200, 300],
                       loop=0, lossless=True)
            dialog = MotionDialog(None)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source_path), "")):
                dialog.open_photo()
            self.assertIsNotNone(dialog.animated_source)
            self.assertIn("<a href=", dialog.status.text())
            self.assertIn("source.webp", dialog.status.text())
            dialog.fill_mask(255)
            dialog.preview()
            self.assertTrue(dialog.timer.isActive())
            self.assertFalse(dialog.canvas.editing)
            dialog.zoom.setValue(200)
            self.assertTrue(dialog.timer.isActive())
            self.assertEqual(dialog.canvas.size().toTuple(), (60, 60))
            dialog.stop_preview()
            self.assertTrue(dialog.canvas.editing)
            dialog.reject()
        self.assertIsNotNone(app)

    def test_starlight_is_brighter_and_twinkles_without_darkening(self):
        photo = Image.new("RGBA", (100, 100), (30, 60, 240, 128))
        mask = Image.new("L", photo.size, 255)
        animation = Motion(photo, mask, "星空闪烁", 70)
        animation.stars = [(50, 50, 0, 1)]
        animation.large_stars = []

        bright = animation.frame(0).getpixel((50, 50))
        dark = animation.frame(FRAMES // 2).getpixel((50, 50))
        self.assertGreaterEqual(bright[0], 225)
        self.assertGreaterEqual(bright[2], 250)
        self.assertEqual(bright[3], 128)
        self.assertEqual(dark, photo.getpixel((50, 50)))

        weaker = Motion(photo, mask, "星空闪烁", 35)
        weaker.stars = animation.stars
        weaker.large_stars = []
        self.assertLess(weaker.frame(0).getpixel((50, 50))[0], bright[0])

    def test_fine_rain_falls_down_and_loops(self):
        photo = Image.new("RGBA", (80, 80), (0, 0, 0, 255))
        animation = Motion(photo, Image.new("L", photo.size, 255), "细雨朦朦", 70)
        animation.raindrops = [(40, 20, 8, 48, 120)]

        first = animation.frame(0)
        falling = animation.frame(12)
        self.assertGreater(first.getpixel((40, 20))[0], 0)
        self.assertEqual(falling.getpixel((40, 20)), photo.getpixel((40, 20)))
        self.assertGreater(falling.getpixel((40, 32))[0], 0)
        np.testing.assert_array_equal(np.asarray(animation.frame(FRAMES)), np.asarray(first))

    def test_mask_and_loop_for_each_effect(self):
        rng = np.random.default_rng(12)
        photo = Image.fromarray(rng.integers(0, 180, (100, 160, 3), dtype=np.uint8)).convert("RGBA")
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((35, 18, 131, 80), fill=255)
        outside = np.asarray(mask) == 0
        with tempfile.TemporaryDirectory() as tmp:
            for effect in EFFECTS:
                with self.subTest(effect=effect):
                    animation = Motion(photo, mask, effect, 90)
                    a, b = animation.frame(0), animation.frame(10)
                    self.assertFalse(np.array_equal(a, b))
                    np.testing.assert_array_equal(np.asarray(b)[outside], np.asarray(photo)[outside])
                    np.testing.assert_array_equal(a, animation.frame(FRAMES))
                    path = Path(tmp) / "动效.webp"
                    export_webp(animation, path)
                    with Image.open(path) as output:
                        self.assertTrue(output.is_animated)
                        self.assertEqual(output.info["loop"], 0)
                        ms = 0
                        for i in range(output.n_frames):
                            output.seek(i)
                            output.load()
                            ms += output.info["duration"]
                        self.assertAlmostEqual(ms, 4000, delta=3)

    def test_empty_selection(self):
        with self.assertRaises(ValueError):
            Motion(Image.new("RGBA", (20, 20)), Image.new("L", (20, 20)), EFFECTS[0], 70)


class CudaMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device, label = motion_device()
        if cls.device == "cpu":
            raise unittest.SkipTest(label)

    def test_all_gpu_effects_animate_loop_and_preserve_unselected_pixels(self):
        rng = np.random.default_rng(42)
        photo = Image.fromarray(rng.integers(10, 180, (100, 160, 4), dtype=np.uint8))
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((35, 18, 131, 80), fill=255)
        original = np.asarray(photo)
        for effect in EFFECTS:
            with self.subTest(effect=effect):
                motion = Motion(photo, mask, effect, 90, device=self.device)
                self.assertEqual(motion.gpu.photo.device.type, "cuda")
                first, later = np.asarray(motion.frame(0)), np.asarray(motion.frame(10.5))
                self.assertFalse(np.array_equal(first, later))
                np.testing.assert_array_equal(later[np.asarray(mask) == 0], original[np.asarray(mask) == 0])
                np.testing.assert_array_equal(first, np.asarray(motion.frame(FRAMES)))
                weaker = Motion(photo, mask, effect, 10, device=self.device)
                strong_diff = np.abs(later.astype(float) - original).mean()
                weak_diff = np.abs(np.asarray(weaker.frame(10.5)).astype(float) - original).mean()
                self.assertGreater(strong_diff, weak_diff)
                changed_source = Image.new("RGBA", photo.size, (25, 80, 140, 180))
                changed = np.asarray(motion.frame(10.5, changed_source))
                np.testing.assert_array_equal(changed[np.asarray(mask) == 0],
                                              np.asarray(changed_source)[np.asarray(mask) == 0])

    def test_gpu_export_webp_and_nvenc_mp4(self):
        photo = Image.new("RGBA", (160, 100), (20, 40, 60, 255))
        motion = Motion(photo, Image.new("L", photo.size, 255), "细雨朦朦", 70, device=self.device)
        encoder, _ = mp4_encoder(self.device)
        if encoder != "h264_nvenc":
            self.skipTest("FFmpeg 未提供 NVENC")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            webp, mp4 = root / "motion.webp", root / "motion.mp4"
            export_webp(motion, webp)
            with Image.open(webp) as result:
                self.assertTrue(result.is_animated)
            export_mp4(motion, mp4, encoder=encoder)
            stream = json.loads(subprocess.check_output(
                [tool("ffprobe"), "-v", "error", "-show_streams", "-of", "json", str(mp4)]))["streams"][0]
            self.assertIn("nvenc", stream["tags"]["encoder"].lower())
            self.assertAlmostEqual(float(stream["duration"]), 4, places=2)
            source_path = root / "source.webp"
            photo.save(source_path, save_all=True, append_images=[Image.new("RGBA", photo.size, "blue")],
                       duration=[170, 310], loop=0, lossless=True)
            source = AnimatedSource(source_path, photo.size)
            export_animated_webp(motion, source, webp)
            with Image.open(webp) as result:
                self.assertTrue(result.is_animated)
                elapsed = 0
                for index in range(result.n_frames):
                    result.seek(index)
                    result.load()
                    elapsed += result.info["duration"]
                self.assertEqual(elapsed, 480)
            export_mp4(motion, mp4, source=source, encoder=encoder)
            stream = json.loads(subprocess.check_output(
                [tool("ffprobe"), "-v", "error", "-show_streams", "-of", "json", str(mp4)]))["streams"][0]
            self.assertAlmostEqual(float(stream["duration"]), 0.480, delta=0.005)
