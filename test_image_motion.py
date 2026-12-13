import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from image_motion import AnimatedSource, EFFECTS, FRAMES, Motion, MotionDialog, export_animated_webp, export_webp


class MotionTests(unittest.TestCase):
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
