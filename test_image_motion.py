import os
import json
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox, QPushButton, QSpinBox

from appearance import ThumbnailFileDialog
from image_motion import (AnimatedSource, BRUSH_SHAPES, EFFECTS, FRAMES, FPS, PAN_EFFECT, PAN_FPS,
                          PAN_MAX_FRAMES, Motion, MotionDialog, PanFrame, PanMotion, VideoSource,
                          export_animated_webp, export_frames, export_mp4, export_webp, motion_device, mp4_encoder)
from mtv import tool


class MotionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        settings = QSettings(str(Path(temp.name) / "settings.ini"), QSettings.Format.IniFormat)
        settings_patch = patch("appearance.QSettings", return_value=settings)
        settings_patch.start()
        self.addCleanup(settings_patch.stop)

    def test_parallel_pan_frames_preserve_order_and_report_failures(self):
        pixels = np.zeros((40, 100, 4), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(100)
        pixels[:, :, 3] = 255
        motion = PanMotion(Image.fromarray(pixels), PanFrame(0, 0, 1), PanFrame(1, 0, 1), 8)
        original = motion.frame
        expected = [original(i).tobytes() for i in range(motion.frame_count)]
        barrier = threading.Barrier(2)
        def frame(i):
            if i < 2:
                barrier.wait(timeout=5)
            return original(i)
        with patch("image_motion.os.cpu_count", return_value=4), patch.object(motion, "frame", side_effect=frame):
            self.assertEqual([frame.tobytes() for frame in export_frames(motion, parallel=True)], expected)

        def fail(i):
            if i == 2:
                raise ValueError("frame failed")
            return original(i)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output.mp4"
            output.write_bytes(b"existing")
            with patch("image_motion.os.cpu_count", return_value=4), patch.object(motion, "frame", side_effect=fail):
                with self.assertRaisesRegex(ValueError, "frame failed"):
                    export_mp4(motion, output)
            self.assertEqual(output.read_bytes(), b"existing")

    def test_parallel_cpu_effect_frames_match_serial_output(self):
        photo = Image.new("RGBA", (90, 60), (25, 50, 75, 255))
        ImageDraw.Draw(photo).rectangle((20, 10, 70, 50), fill=(120, 80, 40, 255))
        for effect in EFFECTS:
            with self.subTest(effect=effect):
                motion = Motion(photo, Image.new("L", photo.size, 255), effect, 70)
                expected = [motion.frame(i).tobytes() for i in range(motion.frame_count)]
                with patch("image_motion.os.cpu_count", return_value=4):
                    actual = [frame.tobytes() for frame in export_frames(motion, parallel=True)]
                self.assertEqual(actual, expected)

    def test_pan_duration_frame_limits_and_400_frame_exports(self):
        pixels = np.zeros((80, 1600, 4), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(1600) % 256
        pixels[:, :, 3] = 255
        photo = Image.fromarray(pixels)
        start, end = PanFrame(0, 0, 1), PanFrame(1, 0, 1)
        for value in (0, 2, PAN_MAX_FRAMES + 1, 2.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                PanMotion(photo, start, end, value)
        shortest = PanMotion(photo, start, end, 3)
        self.assertNotEqual(shortest.frame(0).tobytes(), shortest.frame(1).tobytes())
        np.testing.assert_array_equal(shortest.frame(0), shortest.frame(2))
        motion = PanMotion(photo, start, end, 400, round_trip=False)
        with tempfile.TemporaryDirectory() as tmp:
            webp, mp4 = Path(tmp) / "pan.webp", Path(tmp) / "pan.mp4"
            webp_progress = []
            export_webp(motion, webp, progress=webp_progress.append)
            self.assertEqual((webp_progress[0], webp_progress[-1]), (0, 100))
            self.assertEqual(webp_progress, sorted(webp_progress))
            self.assertTrue(any(0 < value < 100 for value in webp_progress))
            with Image.open(webp) as output:
                total_ms = 0
                for index in range(output.n_frames):
                    output.seek(index)
                    output.load()
                    total_ms += output.info["duration"]
                self.assertTrue(output.is_animated)
                self.assertAlmostEqual(total_ms, 400000 / PAN_FPS, delta=3)
                np.testing.assert_array_equal(output.convert("RGBA"), motion.frame(399))
            mp4_progress = []
            export_mp4(motion, mp4, progress=mp4_progress.append)
            self.assertEqual((mp4_progress[0], mp4_progress[-1]), (0, 100))
            self.assertEqual(mp4_progress, sorted(mp4_progress))
            info = json.loads(subprocess.check_output(
                [tool("ffprobe"), "-v", "error", "-count_frames", "-select_streams", "v:0",
                 "-show_entries", "stream=nb_read_frames,duration,r_frame_rate", "-of", "json", str(mp4)]))["streams"][0]
            self.assertEqual(int(info["nb_read_frames"]), 400)
            self.assertEqual(info["r_frame_rate"], f"{PAN_FPS}/1")
            self.assertAlmostEqual(float(info["duration"]), 400 / PAN_FPS, delta=.002)

    def test_pan_duration_units_preserve_frames_and_export_seconds(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.png"
            Image.new("RGBA", (320, 160), "red").save(path)
            dialog = MotionDialog(None)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                dialog.open_photo()
            dialog.select_effect(PAN_EFFECT)
            dialog.show()
            app.processEvents()
            self.assertEqual(dialog.pan_duration.value(), 96)
            self.assertEqual(dialog.pan_seconds.value(), 4)
            dialog.preview()
            dialog.pan_duration_unit.setCurrentText("秒")
            self.assertTrue(dialog.timer.isActive())
            self.assertIs(dialog.pan_duration_stack.currentWidget(), dialog.pan_seconds)
            dialog.pan_seconds.lineEdit().setFocus()
            dialog.pan_seconds.lineEdit().selectAll()
            QTest.keyClicks(dialog.pan_seconds.lineEdit(), "1.250")
            with patch.object(QFileDialog, "getOpenFileName", return_value=("", "")) as picker:
                QTest.keyClick(dialog.pan_seconds.lineEdit(), Qt.Key.Key_Return)
                picker.assert_not_called()
            self.assertFalse(dialog.timer.isActive())
            self.assertEqual(dialog.pan_duration.value(), 30)
            self.assertEqual(dialog.motion().frame_count, 30)
            mp4 = Path(tmp) / "seconds.mp4"
            export_mp4(dialog.motion(), mp4)
            stream = json.loads(subprocess.check_output(
                [tool("ffprobe"), "-v", "error", "-count_frames", "-select_streams", "v:0",
                 "-show_entries", "stream=nb_read_frames,duration", "-of", "json", str(mp4)]))["streams"][0]
            self.assertEqual(int(stream["nb_read_frames"]), 30)
            self.assertAlmostEqual(float(stream["duration"]), 1.25, delta=.002)
            dialog.pan_duration_unit.setCurrentText("帧")
            dialog.pan_duration.lineEdit().setFocus()
            dialog.pan_duration.lineEdit().selectAll()
            QTest.keyClicks(dialog.pan_duration.lineEdit(), "49")
            with patch.object(QFileDialog, "getOpenFileName", return_value=("", "")) as picker:
                QTest.keyClick(dialog.pan_duration.lineEdit(), Qt.Key.Key_Return)
                picker.assert_not_called()
            self.assertEqual(dialog.pan_seconds.value(), 2.042)
            dialog.pan_duration_unit.setCurrentText("秒")
            self.assertEqual(dialog.pan_duration.value(), 49)
            dialog.pan_seconds.setValue(1.020)
            self.assertEqual((dialog.pan_duration.value(), dialog.pan_seconds.value()), (24, 1.0))
            dialog.pan_seconds.setValue(1.021)
            self.assertEqual((dialog.pan_duration.value(), dialog.pan_seconds.value()), (25, 1.042))
            dialog.pan_seconds.setValue(0.125)
            self.assertEqual(dialog.pan_duration.value(), 3)
            dialog.pan_seconds.setValue(1000)
            self.assertEqual(dialog.pan_duration.value(), PAN_MAX_FRAMES)
            dialog.pan_duration_unit.setCurrentText("帧")
            self.assertEqual(dialog.pan_duration.value(), PAN_MAX_FRAMES)
            dialog.reject()

    def test_pan_crops_at_selected_positions_and_returns_to_first_frame(self):
        pixels = np.zeros((160, 320, 4), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(320) % 256
        pixels[:, :, 3] = 255
        photo = Image.fromarray(pixels)
        motion = PanMotion(photo, PanFrame(.2, 0, 1), PanFrame(.8, 0, 1), 2 * PAN_FPS)
        self.assertEqual(motion.photo.size, (90, 160))
        self.assertEqual(motion.frame_count, 2 * PAN_FPS)
        self.assertEqual(motion.frame(0).getpixel((0, 0))[0], 46)
        self.assertEqual(motion.frame(PAN_FPS).getpixel((0, 0))[0], 184)
        self.assertGreater(motion.frame(PAN_FPS // 2).getpixel((0, 0))[0], 46)
        self.assertLess(motion.frame(PAN_FPS + PAN_FPS // 2).getpixel((0, 0))[0], 184)
        np.testing.assert_array_equal(motion.frame(motion.frame_count - 1), motion.frame(0))
        np.testing.assert_array_equal(motion.frame(motion.frame_count), motion.frame(0))
        for start, end in ((PanFrame(.5, 0, 1), PanFrame(.5, 0, 1)),
                           (PanFrame(-.1, 0, 1), PanFrame(1, 0, 1)),
                           (PanFrame(0, .8, .5), PanFrame(1, 0, 1))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                PanMotion(photo, start, end, 2 * FPS)
        with self.assertRaises(ValueError):
            PanMotion(Image.new("RGBA", (90, 160)), PanFrame(0, 0, 1), PanFrame(1, 0, 1), 2 * FPS)

    def test_pan_eases_at_start_end_and_round_trip_turn(self):
        pixels = np.zeros((160, 320, 4), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(320) % 256
        pixels[:, :, 3] = 255
        photo = Image.fromarray(pixels)
        start, end = PanFrame(.2, 0, 1), PanFrame(.8, 0, 1)
        single = PanMotion(photo, start, end, 21, round_trip=False)
        positions = [single.frame(i).getpixel((0, 0))[0] for i in range(single.frame_count)]
        self.assertEqual((positions[0], positions[-1]), (46, 184))
        self.assertEqual(positions, sorted(positions))
        self.assertLess(positions[2] - positions[0], positions[10] - positions[8])
        self.assertLess(positions[20] - positions[18], positions[10] - positions[8])

        trip = PanMotion(photo, start, end, 41)
        positions = [trip.frame(i).getpixel((0, 0))[0] for i in range(trip.frame_count)]
        self.assertEqual((positions[0], positions[20], positions[40]), (46, 184, 46))
        self.assertEqual(positions[:21], sorted(positions[:21]))
        self.assertEqual(positions[20:], sorted(positions[20:], reverse=True))
        self.assertLess(positions[2] - positions[0], positions[10] - positions[8])
        self.assertLess(positions[20] - positions[18], positions[10] - positions[8])
        self.assertLess(positions[20] - positions[22], positions[28] - positions[30])
        self.assertLess(positions[38] - positions[40], positions[28] - positions[30])
        np.testing.assert_array_equal(trip.frame(0), trip.frame(41))

    def test_pan_export_webp_and_mp4_use_portrait_crop_and_round_trip_duration(self):
        pixels = np.zeros((160, 320, 4), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(320) % 256
        pixels[:, :, 3] = 255
        motion = PanMotion(Image.fromarray(pixels), PanFrame(0, 0, 1), PanFrame(1, 0, 1), 2 * PAN_FPS)
        with tempfile.TemporaryDirectory() as tmp:
            webp, mp4 = Path(tmp) / "pan.webp", Path(tmp) / "pan.mp4"
            export_webp(motion, webp)
            with Image.open(webp) as output:
                self.assertTrue(output.is_animated)
                self.assertEqual(output.size, (90, 160))
                elapsed = 0
                frames = []
                for index in range(output.n_frames):
                    output.seek(index)
                    output.load()
                    elapsed += output.info["duration"]
                    frames.append(output.convert("RGBA"))
                self.assertAlmostEqual(elapsed, 2000, delta=3)
                np.testing.assert_array_equal(frames[0], frames[-1])
                self.assertEqual(max(frame.getpixel((0, 0))[0] for frame in frames), 230)
            export_mp4(motion, mp4)
            probe = json.loads(subprocess.check_output(
                [tool("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(mp4)]))
            self.assertEqual((probe["streams"][0]["width"], probe["streams"][0]["height"]), (90, 160))
            self.assertAlmostEqual(float(probe["format"]["duration"]), 2, places=2)

    def test_one_way_pan_reaches_endpoint_in_webp_and_mp4(self):
        pixels = np.zeros((160, 320, 4), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(320) % 256
        pixels[:, :, 3] = 255
        motion = PanMotion(Image.fromarray(pixels), PanFrame(.2, 0, 1), PanFrame(.8, 0, 1),
                           2 * PAN_FPS, round_trip=False)
        positions = [motion.frame(i).getpixel((0, 0))[0] for i in range(motion.frame_count)]
        self.assertEqual((positions[0], positions[-1]), (46, 184))
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(motion.frame(motion.frame_count).getpixel((0, 0))[0], 46)
        with tempfile.TemporaryDirectory() as tmp:
            webp, mp4 = Path(tmp) / "pan.webp", Path(tmp) / "pan.mp4"
            export_webp(motion, webp)
            with Image.open(webp) as output:
                self.assertEqual(output.info["loop"], 0)
                frames, elapsed = [], 0
                for index in range(output.n_frames):
                    output.seek(index)
                    output.load()
                    elapsed += output.info["duration"]
                    frames.append(output.convert("RGBA"))
                self.assertAlmostEqual(elapsed, 2000, delta=3)
                self.assertEqual((frames[0].getpixel((0, 0))[0], frames[-1].getpixel((0, 0))[0]), (46, 184))
            export_mp4(motion, mp4)
            raw = subprocess.check_output(
                [tool("ffmpeg"), "-v", "error", "-i", str(mp4),
                 "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            frames = np.frombuffer(raw, np.uint8).reshape(-1, 160, 90, 3)
            self.assertEqual(len(frames), 2 * PAN_FPS)
            self.assertAlmostEqual(int(frames[0, 0, 0, 0]), 46, delta=5)
            self.assertAlmostEqual(int(frames[-1, 0, 0, 0]), 184, delta=5)

    def test_pan_moves_and_zooms_between_independent_frames(self):
        pixels = np.zeros((160, 320, 4), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(320) % 256
        pixels[:, :, 1] = np.arange(160)[:, None]
        pixels[:, :, 3] = 255
        photo = Image.fromarray(pixels)
        start, end = PanFrame(.1, .1, .5), PanFrame(.8, .4, .4)
        motion = PanMotion(photo, start, end, PAN_FPS, round_trip=False)
        first = motion.frame(0)
        middle = motion.frame(5)
        last = motion.frame(PAN_FPS - 1)
        self.assertEqual(first.size, (90, 160))
        for frame, expected in ((first, (50, 56)), (last, (245, 96))):
            red, green, _, _ = frame.getpixel((45, 80))
            self.assertAlmostEqual(red, expected[0], delta=2)
            self.assertAlmostEqual(green, expected[1], delta=2)
        first_span = first.getpixel((45, 120))[1] - first.getpixel((45, 40))[1]
        last_span = last.getpixel((45, 120))[1] - last.getpixel((45, 40))[1]
        self.assertAlmostEqual(first_span, 40, delta=2)
        self.assertAlmostEqual(last_span, 32, delta=2)
        self.assertGreater(middle.getpixel((45, 80))[0], first.getpixel((45, 80))[0])
        self.assertLess(middle.getpixel((45, 80))[1], last.getpixel((45, 80))[1])
        PanMotion(photo, PanFrame(.2, 0, .5), PanFrame(.2, 0, .8), FPS)
        reverse = PanMotion(photo, end, start, PAN_FPS, round_trip=True)
        np.testing.assert_array_equal(reverse.frame(0), last)
        np.testing.assert_array_equal(reverse.frame(PAN_FPS // 2), first)
        np.testing.assert_array_equal(reverse.frame(PAN_FPS - 1), last)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "zoom.webp"
            export_webp(motion, path)
            with Image.open(path) as output:
                self.assertEqual(output.size, (90, 160))
                output.seek(output.n_frames - 1)
                np.testing.assert_array_equal(output.convert("RGBA"), last)
            mp4 = Path(tmp) / "zoom.mp4"
            export_mp4(motion, mp4)
            raw = subprocess.check_output(
                [tool("ffmpeg"), "-v", "error", "-i", str(mp4),
                 "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            frames = np.frombuffer(raw, np.uint8).reshape(-1, 160, 90, 3)
            self.assertEqual(len(frames), PAN_FPS)
            for frame, expected in ((frames[0], (50, 56)), (frames[-1], (245, 96))):
                self.assertAlmostEqual(int(frame[80, 45, 0]), expected[0], delta=5)
                self.assertAlmostEqual(int(frame[80, 45, 1]), expected[1], delta=5)

    def test_pan_drag_moves_and_resizes_each_frame_within_image(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.png"
            Image.new("RGBA", (320, 160), "red").save(path)
            dialog = MotionDialog(None)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                dialog.open_photo()
            dialog.select_effect(PAN_EFFECT)
            dialog.show()
            app.processEvents()
            canvas = dialog.canvas

            def drag(start, end):
                QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(*start))
                event = QMouseEvent(QEvent.Type.MouseMove, QPointF(*end), QPointF(*end), Qt.MouseButton.NoButton,
                                    Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
                QApplication.sendEvent(canvas, event)
                QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(*end))

            drag((1, 1), (23, 41))
            start = canvas.pan_frames[0]
            self.assertLess(start.height, 1)
            self.assertGreater(start.y, 0)
            drag((55, 100), (95, 70))
            moved = canvas.pan_frames[0]
            self.assertGreater(moved.x, start.x)
            self.assertLess(moved.y, start.y)
            self.assertAlmostEqual(moved.height, start.height)
            self.assertEqual(dialog.pan_start.value(), round(moved.x * 100))
            dialog.pan_target.setCurrentIndex(1)
            drag((230, 1), (260, 45))
            end = canvas.pan_frames[1]
            self.assertLess(end.height, 1)
            drag((285, 100), (250, 80))
            moved_end = canvas.pan_frames[1]
            self.assertLess(moved_end.x, end.x)
            self.assertLess(moved_end.y, end.y)
            self.assertEqual(canvas.pan_frames[0], moved)
            for frame in canvas.pan_frames:
                left, top, right, bottom = canvas.pan_rect(frame)
                self.assertGreaterEqual(left, 0)
                self.assertGreaterEqual(top, 0)
                self.assertLessEqual(right, canvas.photo.width)
                self.assertLessEqual(bottom, canvas.photo.height)
                self.assertAlmostEqual((right - left) / (bottom - top), 9 / 16)
            before = list(canvas.pan_frames)
            dialog.zoom.setValue(200)
            app.processEvents()
            self.assertEqual(canvas.pan_frames, before)
            dialog.pan_start.setValue(10)
            self.assertAlmostEqual(canvas.pan_frames[0].x, .1)
            self.assertAlmostEqual(canvas.pan_frames[0].y, moved.y)
            self.assertAlmostEqual(canvas.pan_frames[0].height, moved.height)
            self.assertEqual(dialog.motion().photo.size, (90, 160))
            dialog.zoom.setValue(100)
            dialog.pan_target.setCurrentIndex(0)
            left, top, right, bottom = canvas.pan_rect(canvas.pan_frames[0])
            drag((round((left + right) / 2), round((top + bottom) / 2)), (1000, 1000))
            left, top, right, bottom = canvas.pan_rect(canvas.pan_frames[0])
            self.assertAlmostEqual(right, canvas.photo.width)
            self.assertAlmostEqual(bottom, canvas.photo.height)
            dialog.reject()

    def test_pan_each_corner_resizes_with_opposite_corner_fixed(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.png"
            Image.new("RGBA", (320, 160), "red").save(path)
            dialog = MotionDialog(None)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                dialog.open_photo()
            dialog.select_effect(PAN_EFFECT)
            dialog.show()
            app.processEvents()
            for point, destination, fixed in (((1, 1), (23, 41), (90, 160)),
                                               ((89, 1), (67, 41), (0, 160)),
                                               ((1, 159), (23, 119), (90, 0)),
                                               ((89, 159), (67, 119), (0, 0))):
                with self.subTest(point=point):
                    dialog.canvas.load(dialog.photo)
                    QTest.mousePress(dialog.canvas, Qt.MouseButton.LeftButton, pos=QPoint(*point))
                    event = QMouseEvent(QEvent.Type.MouseMove, QPointF(*destination), QPointF(*destination),
                                        Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                                        Qt.KeyboardModifier.NoModifier)
                    QApplication.sendEvent(dialog.canvas, event)
                    QTest.mouseRelease(dialog.canvas, Qt.MouseButton.LeftButton, pos=QPoint(*destination))
                    frame = dialog.canvas.pan_frames[0]
                    left, top, right, bottom = dialog.canvas.pan_rect(frame)
                    self.assertLess(frame.height, 1)
                    self.assertAlmostEqual(right if fixed[0] else left, fixed[0])
                    self.assertAlmostEqual(bottom if fixed[1] else top, fixed[1])
                    self.assertAlmostEqual((right - left) / (bottom - top), 9 / 16)
            dialog.reject()

    def test_pan_dialog_selects_frames_visually_without_editing_mask(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.png"
            Image.new("RGBA", (320, 160), "red").save(path)
            dialog = MotionDialog(None)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                dialog.open_photo()
            dialog.fill_mask(255)
            before = dialog.canvas.mask.tobytes()
            dialog.select_effect(PAN_EFFECT)
            dialog.show()
            app.processEvents()
            QTest.mouseClick(dialog.canvas, Qt.MouseButton.LeftButton, pos=QPoint(100, 80))
            self.assertEqual(dialog.pan_start.value(), 24)
            dialog.pan_target.setCurrentIndex(1)
            QTest.mouseClick(dialog.canvas, Qt.MouseButton.LeftButton, pos=QPoint(200, 80))
            self.assertEqual(dialog.pan_end.value(), 67)
            self.assertEqual(dialog.canvas.mask.tobytes(), before)
            self.assertFalse(dialog.strength.isEnabled())
            self.assertEqual(dialog.pan_duration.value(), 96)
            self.assertIn(f"{PAN_FPS} 帧", dialog.pan_duration.toolTip())
            dialog.pan_duration.setValue(PAN_MAX_FRAMES + 1)
            self.assertEqual(dialog.pan_duration.value(), PAN_MAX_FRAMES)
            dialog.pan_duration.setValue(2 * PAN_FPS)
            dialog.preview()
            self.assertTrue(dialog.timer.isActive())
            self.assertEqual(dialog.animation.frame_count, 2 * PAN_FPS)
            intervals = [dialog.timer.interval()]
            for _ in range(2):
                dialog.tick()
                intervals.append(dialog.timer.interval())
            self.assertEqual(intervals, [round(1000 * (i + 1) / PAN_FPS) -
                                         round(1000 * i / PAN_FPS) for i in range(3)])
            self.assertEqual(dialog.canvas.pixmap().size().toTuple(), (90, 160))
            self.assertTrue(dialog.animation.round_trip)
            dialog.pan_mode.setCurrentText("单向")
            self.assertFalse(dialog.timer.isActive())
            self.assertEqual(dialog.pan_duration_label.text(), "单向时长")
            self.assertIn("循环播放", dialog.status.text())
            dialog.preview()
            self.assertFalse(dialog.animation.round_trip)
            dialog.stop_preview()
            dialog.select_effect("水波微漾")
            self.assertTrue(dialog.strength.isEnabled())
            self.assertEqual(dialog.canvas.mask.tobytes(), before)
            dialog.reject()

    def test_pan_uses_original_resolution_and_checks_source_changes(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "large.png"
            Image.new("RGB", (1920, 1080), "red").save(path)
            dialog = MotionDialog(None)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                dialog.open_photo()
            self.assertEqual(dialog.photo.size, (1280, 720))
            dialog.select_effect(PAN_EFFECT)
            self.assertEqual(dialog.motion().photo.size, (608, 1080))
            dialog.animated_source = Mock()
            with self.assertRaisesRegex(ValueError, "静态"):
                dialog.motion()
            dialog.animated_source = None
            Image.new("RGB", (100, 50), "blue").save(path)
            with self.assertRaisesRegex(ValueError, "尺寸已更改"):
                dialog.motion()
            dialog.reject()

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
                        export_animated.assert_called_once_with(motion.return_value, source, "output.webp",
                                                                progress=dialog.job.progress.emit)
                        export_static.assert_not_called()
                    else:
                        export_static.assert_called_once_with(motion.return_value, "output.webp",
                                                              progress=dialog.job.progress.emit)
                        export_animated.assert_not_called()
                    self.assertFalse(dialog.export_progress.isHidden())
                    report = dialog.job.progress.connect.call_args.args[0]
                    report(35)
                    self.assertEqual(dialog.export_progress.value(), 35)
                    report(-1)
                    self.assertEqual(dialog.export_progress.maximum(), 0)
                    with patch.object(QMessageBox, "warning") as warning:
                        dialog.job.error.connect.call_args.args[0]("export failed")
                        self.assertIn("export failed", warning.call_args.args[2])
                    dialog.job.finished.connect.call_args_list[0].args[0]()
                    self.assertTrue(dialog.export_progress.isHidden())
                    dialog.job.finished.connect.call_args_list[1].args[0]()
                    self.assertTrue(dialog.isEnabled())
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
            self.assertEqual(stream["r_frame_rate"], f"{FPS}/1")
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
            updates = []
            save = Image.Image.save
            barrier = threading.Barrier(2)
            def save_frame(image, path, *args, **kwargs):
                if Path(path).name in ("frame0.png", "frame1.png"):
                    barrier.wait(timeout=5)
                return save(image, path, *args, **kwargs)
            with patch("image_motion.os.cpu_count", return_value=4), \
                 patch.object(Image.Image, "save", autospec=True, side_effect=save_frame):
                export_mp4(motion, output, source=AnimatedSource(source_path, first.size), progress=updates.append)
            self.assertEqual((updates[0], updates[-1]), (0, 100))
            self.assertEqual(updates[-2], -1)
            self.assertEqual(updates[:-2], sorted(updates[:-2]))
            info = json.loads(subprocess.check_output(
                [tool("ffprobe"), "-v", "error", "-show_format", "-of", "json", str(output)]))
            self.assertAlmostEqual(float(info["format"]["duration"]), 0.480, delta=0.005)
            for time, channel in ((0, 0), (0.25, 2)):
                raw = subprocess.check_output(
                    [tool("ffmpeg"), "-v", "error", "-ss", str(time), "-i", str(output),
                     "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
                self.assertGreater(np.frombuffer(raw, np.uint8).reshape(80, 80, 3)[5, 5, channel], 230)
            original = output.read_bytes()
            def fail_save(image, path, *args, **kwargs):
                if Path(path).name == "frame1.png":
                    raise OSError("frame write failed")
                return save(image, path, *args, **kwargs)
            with patch("image_motion.os.cpu_count", return_value=4), \
                 patch.object(Image.Image, "save", autospec=True, side_effect=fail_save):
                with self.assertRaisesRegex(OSError, "frame write failed"):
                    export_mp4(motion, output, source=AnimatedSource(source_path, first.size))
            self.assertEqual(output.read_bytes(), original)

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

    def test_effect_groups_have_own_parameters_and_local_brush_controls(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        dialog = MotionDialog(None)
        dialog.show()
        app.processEvents()
        for label in (dialog.group_label, dialog.effect_label, dialog.strength_label,
                      dialog.duration_label, dialog.brush_shape_label, dialog.brush_size_label):
            self.assertTrue(label.alignment() & Qt.AlignmentFlag.AlignRight)
        self.assertEqual([dialog.effect_group.itemText(i) for i in range(dialog.effect_group.count())],
                         ["波动", "粒子", "运镜", "万花筒"])
        expected_groups = {
            "波动": ["水波微漾", "窗帘轻摆", "枝叶摇曳", "长发飘逸"],
            "粒子": ["细雨朦朦", "烟汽扰动", "星空闪烁", "飘雪"],
            "运镜": ["运镜"],
            "万花筒": ["分割聚合", "滚动"],
        }
        for group, effects in expected_groups.items():
            dialog.effect_group.setCurrentText(group)
            self.assertEqual([dialog.effect.itemText(i) for i in range(dialog.effect.count())], effects)
        dialog.effect_group.setCurrentText("波动")
        dialog.effect.setCurrentText("水波微漾")
        self.assertEqual(set(dialog.parameter_widgets["水波微漾"]), {"density", "speed"})
        self.assertEqual(dialog.parameter_widgets["水波微漾"]["density"].value(), 5)
        self.assertIs(dialog.parameter_stack.currentWidget(), dialog.effect_panels["水波微漾"])
        self.assertEqual([dialog.brush_shape.itemData(i, Qt.ItemDataRole.UserRole)
                          for i in range(dialog.brush_shape.count())], list(BRUSH_SHAPES))
        self.assertTrue(all(dialog.brush_shape.itemText(i) == ""
                            for i in range(dialog.brush_shape.count())))
        self.assertTrue(all(not dialog.brush_shape.itemIcon(i).isNull()
                            for i in range(dialog.brush_shape.count())))
        self.assertEqual(dialog.brush_shape.itemData(0, Qt.ItemDataRole.ToolTipRole),
                         "笔刷形状：圆形")
        self.assertEqual(dialog.canvas.shape, "圆形")
        self.assertEqual(dialog.brush_size.value(), 18)
        self.assertIs(dialog.radius, dialog.brush_size)
        self.assertIs(dialog.shape, dialog.brush_shape)
        self.assertTrue(dialog.brush_panel.isVisible())
        for effect in EFFECTS:
            with self.subTest(effect=effect):
                dialog.select_effect(effect)
                self.assertTrue(dialog.brush_panel.isVisible())
        dialog.select_effect("飘雪")
        self.assertEqual(set(dialog.parameter_widgets["飘雪"]), {"density", "size", "speed", "sway"})
        self.assertIs(dialog.parameter_stack.currentWidget(), dialog.effect_panels["飘雪"])
        dialog.select_effect("细雨朦朦")
        self.assertEqual(set(dialog.parameter_widgets["细雨朦朦"]),
                         {"density", "length", "angle", "speed"})
        angle = dialog.parameter_widgets["细雨朦朦"]["angle"]
        self.assertEqual((angle.minimum(), angle.maximum(), angle.value()), (-60, 60, 0))
        self.assertEqual(angle.suffix(), "°")
        dialog.select_effect("烟汽扰动")
        self.assertEqual(set(dialog.parameter_widgets["烟汽扰动"]),
                         {"density", "size", "sway", "speed"})
        dialog.select_effect(PAN_EFFECT)
        self.assertFalse(dialog.strength.isEnabled())
        self.assertTrue(dialog.pan_options.isVisible())
        self.assertFalse(dialog.brush_panel.isVisible())
        dialog.select_effect("水波微漾")
        self.assertTrue(dialog.strength.isEnabled())
        self.assertTrue(dialog.brush_panel.isVisible())
        dialog.select_effect("分割聚合")
        self.assertFalse(dialog.brush_panel.isVisible())
        dialog.select_effect("水波微漾")
        texts = [button.text() for button in dialog.findChildren(QPushButton)]
        self.assertIn("全选", texts)
        self.assertIn("清空", texts)
        self.assertEqual(dialog.brush_size.suffix(), " px")
        dialog.reject()

    def test_kaleidoscope_group_is_placeholder_and_disabled(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "photo.png"
            Image.new("RGBA", (64, 48), "red").save(path)
            dialog = MotionDialog(None)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                dialog.open_photo()
            dialog.effect_group.setCurrentText("万花筒")
            dialog.show()
            app.processEvents()
            self.assertEqual(dialog.effect.currentText(), "分割聚合")
            self.assertFalse(dialog.preview_button.isEnabled())
            self.assertFalse(dialog.export_webp_button.isEnabled())
            self.assertFalse(dialog.export_mp4_button.isEnabled())
            self.assertIn("暂未实现", dialog.status.text())
            self.assertIn("暂未实现", dialog.effect_panels["分割聚合"].findChild(QLabel).text())
            with self.assertRaisesRegex(ValueError, "暂未实现"):
                dialog.motion()
            dialog.effect.setCurrentText("滚动")
            self.assertFalse(dialog.preview_button.isEnabled())
            dialog.effect_group.setCurrentText("波动")
            self.assertTrue(dialog.preview_button.isEnabled())
            dialog.reject()

    def test_effect_parameters_change_motion_for_each_effect(self):
        rng = np.random.default_rng(21)
        photo = Image.fromarray(rng.integers(15, 240, (120, 140, 3), dtype=np.uint8)).convert("RGBA")
        mask = Image.new("L", photo.size, 255)
        changing = {
            "水波微漾": ({"density": 5}, {"density": 11}),
            "窗帘轻摆": ({"folds": 2}, {"folds": 7}),
            "枝叶摇曳": ({"frequency": 2}, {"frequency": 7}),
            "长发飘逸": ({"frequency": 2}, {"frequency": 7}),
            "细雨朦朦": ({"density": 1}, {"density": 2.5}),
            "烟汽扰动": ({"density": 0.5}, {"density": 2.5}),
            "星空闪烁": ({"density": 1}, {"density": 2.5}),
            "飘雪": ({"density": 1}, {"density": 2.5}),
        }
        for effect, (first, second) in changing.items():
            with self.subTest(effect=effect):
                a = np.asarray(Motion(photo, mask, effect, 80, params=first).frame(7))
                b = np.asarray(Motion(photo, mask, effect, 80, params=second).frame(7))
                self.assertFalse(np.array_equal(a, b))
        for effect in EFFECTS:
            with self.subTest(effect=effect, parameter="speed"):
                default = Motion(photo, mask, effect, 80)
                faster = Motion(photo, mask, effect, 80, params={"speed": 2})
                self.assertFalse(np.array_equal(np.asarray(default.frame(7)),
                                                np.asarray(faster.frame(7))))
        self.assertFalse(np.array_equal(
            np.asarray(Motion(photo, mask, "星空闪烁", 80, params={"ray_length": 0.5}).frame(0)),
            np.asarray(Motion(photo, mask, "星空闪烁", 80, params={"ray_length": 2.5}).frame(0))))
        self.assertFalse(np.array_equal(
            np.asarray(Motion(photo, mask, "细雨朦朦", 80, params={"length": 0.5}).frame(0)),
            np.asarray(Motion(photo, mask, "细雨朦朦", 80, params={"length": 2.5}).frame(0))))
        self.assertFalse(np.array_equal(
            np.asarray(Motion(photo, mask, "细雨朦朦", 80, params={"angle": -45}).frame(0)),
            np.asarray(Motion(photo, mask, "细雨朦朦", 80, params={"angle": 45}).frame(0))))
        self.assertFalse(np.array_equal(
            np.asarray(Motion(photo, mask, "飘雪", 80, params={"size": 0.5}).frame(0)),
            np.asarray(Motion(photo, mask, "飘雪", 80, params={"size": 2.5}).frame(0))))
        self.assertFalse(np.array_equal(
            np.asarray(Motion(photo, mask, "飘雪", 80, params={"sway": 0.5}).frame(12)),
            np.asarray(Motion(photo, mask, "飘雪", 80, params={"sway": 2.5}).frame(12))))
        self.assertFalse(np.array_equal(
            np.asarray(Motion(photo, mask, "烟汽扰动", 80, params={"size": 0.5}).frame(0)),
            np.asarray(Motion(photo, mask, "烟汽扰动", 80, params={"size": 2.5}).frame(0))))
        self.assertFalse(np.array_equal(
            np.asarray(Motion(photo, mask, "烟汽扰动", 80, params={"sway": 0.5}).frame(12)),
            np.asarray(Motion(photo, mask, "烟汽扰动", 80, params={"sway": 2.5}).frame(12))))

    def test_common_duration_sits_with_strength_and_controls_static_effects(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "photo.png"
            Image.new("RGBA", (64, 48), "red").save(path)
            dialog = MotionDialog(None)
            dialog.show()
            app.processEvents()
            self.assertIs(dialog.duration_label, dialog.pan_duration_label)
            self.assertEqual(dialog.duration_label.text(), "时长")
            self.assertFalse(dialog.pan_options.isAncestorOf(dialog.pan_duration))
            self.assertFalse(dialog.pan_options.isAncestorOf(dialog.pan_seconds))
            self.assertEqual(dialog.pan_duration.value(), 48)
            self.assertAlmostEqual(dialog.pan_seconds.value(), 4.0)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                dialog.open_photo()
            dialog.fill_mask(255)
            dialog.select_effect("细雨朦朦")
            self.assertTrue(dialog.duration_control.isEnabled())
            dialog.pan_seconds.setValue(1.5)
            self.assertEqual(dialog.pan_duration.value(), 18)
            motion = dialog.motion()
            self.assertEqual((motion.frame_count, motion.fps), (18, 12))
            output = Path(tmp) / "duration.webp"
            export_webp(motion, output)
            with Image.open(output) as result:
                elapsed = 0
                for index in range(result.n_frames):
                    result.seek(index)
                    result.load()
                    elapsed += result.info["duration"]
                self.assertAlmostEqual(elapsed, 1500, delta=3)
            dialog.select_effect(PAN_EFFECT)
            self.assertAlmostEqual(dialog.pan_seconds.value(), 1.5)
            self.assertEqual(dialog.pan_duration.value(), 36)
            self.assertEqual(dialog.motion().frame_count, 36)
            dialog.select_effect("水波微漾")
            self.assertAlmostEqual(dialog.pan_seconds.value(), 1.5)
            self.assertEqual(dialog.pan_duration.value(), 18)
            dialog.reject()

    def test_animated_source_keeps_original_duration_with_duration_control_disabled(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.webp"
            first = Image.new("RGBA", (32, 32), "red")
            second = Image.new("RGBA", first.size, "blue")
            first.save(path, save_all=True, append_images=[second], duration=[170, 310],
                       loop=0, lossless=True)
            dialog = MotionDialog(None)
            dialog.show()
            app.processEvents()
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                dialog.open_photo()
            dialog.fill_mask(255)
            self.assertFalse(dialog.duration_control.isEnabled())
            self.assertEqual(dialog.pan_duration_unit.currentText(), "秒")
            self.assertAlmostEqual(dialog.pan_seconds.value(), 0.48, places=3)
            self.assertIn("原时长", dialog.pan_seconds.toolTip())
            self.assertEqual(dialog.motion().frame_count, 48)
            dialog.reject()

    def test_dialog_passes_selected_effect_parameters_to_motion(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "photo.png"
            Image.new("RGBA", (80, 60), "red").save(path)
            dialog = MotionDialog(None)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                dialog.open_photo()
            dialog.select_effect("星空闪烁")
            dialog.parameter_widgets["星空闪烁"]["density"].setValue(2.25)
            dialog.parameter_widgets["星空闪烁"]["ray_length"].setValue(1.75)
            dialog.strength.setValue(55)
            with patch("image_motion.motion_device", return_value=("cpu", "CPU")), \
                 patch("image_motion.Motion") as motion:
                dialog.motion()
            self.assertEqual(motion.call_args.args[2], "星空闪烁")
            self.assertEqual(motion.call_args.args[3], 55)
            self.assertAlmostEqual(motion.call_args.kwargs["params"]["density"], 2.25)
            self.assertAlmostEqual(motion.call_args.kwargs["params"]["ray_length"], 1.75)
            dialog.reject()

    def test_snow_animates_falls_and_respects_mask_and_strength(self):
        photo = Image.new("RGBA", (100, 120), (10, 20, 30, 255))
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((20, 20, 80, 100), fill=255)
        motion = Motion(photo, mask, "飘雪", 80)
        self.assertGreater(len(motion.snowflakes), 0)
        for x, y, *_ in motion.snowflakes:
            self.assertGreater(mask.getpixel((x, y)), 0)
        first, later = np.asarray(motion.frame(0)), np.asarray(motion.frame(16))
        self.assertFalse(np.array_equal(first, later))
        outside = np.asarray(mask) == 0
        np.testing.assert_array_equal(first[outside], np.asarray(photo)[outside])
        np.testing.assert_array_equal(first, np.asarray(motion.frame(FRAMES)))
        self.assertGreater(np.abs(first.astype(int) - np.asarray(photo).astype(int)).mean(),
                           np.abs(np.asarray(Motion(photo, mask, "飘雪", 20).frame(0)).astype(int)
                                  - np.asarray(photo).astype(int)).mean())

    def test_smoke_particles_rise_fade_loop_and_respect_mask_and_strength(self):
        photo = Image.new("RGBA", (100, 100), (10, 20, 30, 255))
        full_mask = Image.new("L", photo.size, 255)
        motion = Motion(photo, full_mask, "烟汽扰动", 80)
        self.assertGreater(len(motion.smoke_particles), 0)
        self.assertTrue(all(len(particle) == 11 for particle in motion.smoke_particles))
        first, later = np.asarray(motion.frame(0)), np.asarray(motion.frame(16))
        self.assertFalse(np.array_equal(first, later))
        np.testing.assert_array_equal(first, np.asarray(motion.frame(FRAMES)))

        single = Motion(photo, full_mask, "烟汽扰动", 80)
        single.smoke_particles = [(50.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 100.0,
                                   0.0, 1.0, 1.0)]
        np.testing.assert_array_equal(np.asarray(single.frame(0)), np.asarray(photo))
        quarter = np.asarray(single.frame(FRAMES // 4))
        middle = np.asarray(single.frame(FRAMES // 2))
        self.assertGreater(quarter[75, 50, 0], 20)
        self.assertGreater(middle[50, 50, 0], 50)
        np.testing.assert_array_equal(np.asarray(single.frame(FRAMES)),
                                      np.asarray(single.frame(0)))

        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((20, 20, 80, 100), fill=255)
        masked = Motion(photo, mask, "烟汽扰动", 80)
        frame = np.asarray(masked.frame(12))
        self.assertGreater(masked.mask.getpixel((18, 50)), 0)
        self.assertEqual(masked.mask.getpixel((5, 50)), 0)
        outside = np.asarray(mask) == 0
        self.assertGreater(np.abs(frame[outside].astype(int)
                                  - np.asarray(photo)[outside].astype(int)).sum(), 0)
        far = np.asarray(mask.filter(ImageFilter.MaxFilter(17))) == 0
        np.testing.assert_array_equal(frame[far], np.asarray(photo)[far])
        self.assertGreater(np.abs(frame.astype(int) - np.asarray(photo).astype(int)).mean(),
                           np.abs(np.asarray(Motion(photo, mask, "烟汽扰动", 20).frame(12))
                                  .astype(int) - np.asarray(photo).astype(int)).mean())

    def test_brush_shape_thickness_erase_and_zoom_map_to_full_resolution_mask(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "photo.png"
        Image.new("RGBA", (1200, 800), "black").save(path)
        dialog = MotionDialog(None)
        dialog.resize(800, 600)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            dialog.open_photo()
        dialog.show()
        app.processEvents()
        canvas = dialog.canvas
        self.assertEqual(canvas.mask.size, (1200, 800))
        self.assertIsNone(canvas.mask.getbbox())
        self.assertTrue((np.asarray(canvas.mask) == 0).all())

        def click_photo(x, y):
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                             pos=QPoint(round(x * canvas.width() / 1200),
                                        round(y * canvas.height() / 800)))
            app.processEvents()

        dialog.brush_size.setValue(8)
        click_photo(400, 200)
        small_area = int(np.asarray(canvas.mask).astype(bool).sum())
        self.assertGreater(small_area, 0)
        self.assertEqual(canvas.mask.getpixel((400, 200)), 255)
        self.assertEqual(canvas.mask.getpixel((0, 0)), 0)
        dialog.clear_button.click()
        self.assertIsNone(canvas.mask.getbbox())
        dialog.brush_size.setValue(24)
        click_photo(400, 200)
        large_area = int(np.asarray(canvas.mask).astype(bool).sum())
        self.assertGreater(large_area, small_area * 2)
        self.assertIs(canvas.radius, 24)

        radius = max(1, round(dialog.brush_size.value() * 1200 / canvas.width()))
        dialog.select_brush_shape("方形")
        dialog.clear_button.click()
        click_photo(400, 200)
        self.assertEqual(canvas.mask.getpixel((400 + round(radius * 0.8), 200 + round(radius * 0.8))), 255)
        dialog.select_brush_shape("圆形")
        dialog.clear_button.click()
        click_photo(400, 200)
        self.assertEqual(canvas.mask.getpixel((400 + round(radius * 0.8), 200 + round(radius * 0.8))), 0)
        dialog.select_brush_shape("横条")
        dialog.clear_button.click()
        click_photo(400, 200)
        self.assertEqual(canvas.mask.getpixel((400 + radius, 200)), 255)
        self.assertEqual(canvas.mask.getpixel((400, 200 + round(radius * 0.8))), 0)
        dialog.select_brush_shape("竖条")
        dialog.clear_button.click()
        click_photo(400, 200)
        self.assertEqual(canvas.mask.getpixel((400, 200 + radius)), 255)
        self.assertEqual(canvas.mask.getpixel((400 + round(radius * 0.8), 200)), 0)
        dialog.select_brush_shape("左斜")
        dialog.clear_button.click()
        click_photo(400, 200)
        self.assertEqual(canvas.mask.getpixel((400 + radius, 200 + radius)), 255)
        self.assertEqual(canvas.mask.getpixel((400 + radius, 200 - radius)), 0)
        dialog.select_brush_shape("右斜")
        dialog.clear_button.click()
        click_photo(400, 200)
        self.assertEqual(canvas.mask.getpixel((400 + radius, 200 - radius)), 255)
        self.assertEqual(canvas.mask.getpixel((400 + radius, 200 + radius)), 0)

        dialog.erase.setChecked(True)
        click_photo(400, 200)
        self.assertEqual(canvas.mask.getpixel((400, 200)), 0)
        dialog.erase.setChecked(False)
        dialog.select_brush_shape("圆形")
        dialog.clear_button.click()
        click_photo(400, 200)
        before = canvas.mask.tobytes()
        dialog.zoom.setValue(200)
        app.processEvents()
        self.assertEqual(canvas.mask.tobytes(), before)
        self.assertGreater(dialog.scroll.horizontalScrollBar().maximum(), 0)
        self.assertGreater(dialog.scroll.verticalScrollBar().maximum(), 0)
        dialog.reject()

    def test_zoom_keeps_view_center(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        dialog = MotionDialog(None)
        dialog.resize(800, 600)
        dialog.canvas.load(Image.new("RGBA", (1200, 800), "black"))
        dialog.show()
        app.processEvents()
        dialog.zoom.setValue(200)
        app.processEvents()
        self.assertGreater(dialog.scroll.horizontalScrollBar().maximum(), 0)
        self.assertGreater(dialog.scroll.verticalScrollBar().maximum(), 0)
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

    def test_ctrl_wheel_zooms_image_in_and_out(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "photo.png"
        Image.new("RGBA", (600, 400), "black").save(path)
        dialog = MotionDialog(None)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            dialog.open_photo()
        dialog.show()
        app.processEvents()

        def wheel(target, delta, modifiers=Qt.KeyboardModifier.ControlModifier):
            event = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, delta),
                                Qt.MouseButton.NoButton, modifiers,
                                Qt.ScrollPhase.NoScrollPhase, False)
            QApplication.sendEvent(target, event)
            app.processEvents()

        self.assertEqual(dialog.zoom.value(), 100)
        wheel(dialog.canvas, 120)
        self.assertEqual(dialog.zoom.value(), 125)
        wheel(dialog.scroll.viewport(), 120)
        self.assertEqual(dialog.zoom.value(), 150)
        wheel(dialog.canvas, -120)
        self.assertEqual(dialog.zoom.value(), 125)
        wheel(dialog.canvas, -120, Qt.KeyboardModifier.NoModifier)
        self.assertEqual(dialog.zoom.value(), 125)
        dialog.zoom.setValue(dialog.zoom.minimum())
        wheel(dialog.canvas, -120)
        self.assertEqual(dialog.zoom.value(), 25)
        dialog.zoom.setValue(dialog.zoom.maximum())
        wheel(dialog.canvas, 120)
        self.assertEqual(dialog.zoom.value(), 800)
        dialog.reject()

    def test_brush_paints_local_region_used_by_dialog_motion(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "photo.png"
            Image.new("RGBA", (120, 80), (20, 40, 60, 255)).save(path)
            dialog = MotionDialog(None)
            dialog.show()
            app.processEvents()
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                dialog.open_photo()
            dialog.select_effect("细雨朦朦")
            with self.assertRaisesRegex(ValueError, "请先选择一个区域"):
                dialog.motion()
            dialog.brush_size.setValue(16)
            canvas = dialog.canvas
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                             pos=QPoint(round(30 * canvas.width() / 120), round(40 * canvas.height() / 80)))
            app.processEvents()
            dialog.preview_button.click()
            app.processEvents()
            self.assertTrue(hasattr(dialog, "animation"))
            dialog.stop_preview()
            frame = np.asarray(dialog.motion().frame(0))
            source = np.asarray(Image.open(path).convert("RGBA"))
            self.assertTrue(np.array_equal(frame[0, 0], source[0, 0]))
            self.assertTrue(np.array_equal(frame[79, 119], source[79, 119]))
            self.assertFalse(np.array_equal(frame, source))
            dialog.reject()

    def test_thin_brush_shapes_keep_fixed_2px_side_width(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "photo.png"
        Image.new("RGBA", (1200, 800), "black").save(path)
        dialog = MotionDialog(None)
        dialog.resize(800, 600)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            dialog.open_photo()
        dialog.show()
        app.processEvents()
        canvas = dialog.canvas
        self.assertIn("2px", dialog.brush_size.toolTip())

        def paint(shape, size):
            dialog.select_brush_shape(shape)
            dialog.brush_size.setValue(size)
            dialog.clear_button.click()
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                             pos=QPoint(round(400 * canvas.width() / 1200),
                                        round(200 * canvas.height() / 800)))
            app.processEvents()
            return np.asarray(canvas.mask).astype(bool)

        for shape in ("横条", "竖条", "左斜", "右斜"):
            with self.subTest(shape=shape):
                small = paint(shape, 8)
                small_side = (int(small[:, 400].sum()) if shape != "竖条"
                              else int(small[200, :].sum()))
                small_area = int(small.sum())
                large = paint(shape, 24)
                large_side = (int(large[:, 400].sum()) if shape != "竖条"
                              else int(large[200, :].sum()))
                large_area = int(large.sum())
                self.assertEqual(small_side, large_side)
                self.assertEqual(small_side, 2 if shape in ("横条", "竖条") else 3)
                self.assertGreater(large_area, small_area * 2)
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

            updates = []
            export_animated_webp(motion, source, output_path, progress=updates.append)
            self.assertEqual((updates[0], updates[-1]), (0, 100))
            self.assertEqual(updates[-2], -1)
            self.assertEqual(updates[:-2], sorted(updates[:-2]))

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
        far = np.asarray(mask.filter(ImageFilter.MaxFilter(17))) == 0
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
                        if effect == "烟汽扰动":
                            self.assertGreater(np.abs(frame[outside].astype(int)
                                                      - np.asarray(first)[outside].astype(int)).sum(), 0)
                            np.testing.assert_array_equal(frame[far], np.asarray(first)[far])
                        else:
                            np.testing.assert_array_equal(frame[outside], np.asarray(first)[outside])
                        self.assertFalse(np.array_equal(frame, np.asarray(first)))
                        duration = 0
                        for index in range(output.n_frames):
                            output.seek(index)
                            output.load()
                            duration += output.info["duration"]
                        self.assertEqual(duration, 480)

    def test_open_photo_accepts_thumbnail_file_dialog_selection(self):
        QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "photo.png"
            Image.new("RGB", (32, 24), "red").save(path)
            dialog = MotionDialog(None)
            def accept(self):
                self.selectFile(str(path))
                return QFileDialog.DialogCode.Accepted
            with patch.object(ThumbnailFileDialog, "exec", accept):
                dialog.open_photo()
            self.assertEqual(dialog.source, path.resolve())
            self.assertEqual(dialog.photo.size, (32, 24))
            dialog.reject()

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

    def test_mp4_motion_preview_and_exports_preserve_variable_timing(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, color in (("red", "red"), ("green", "green"), ("blue", "blue")):
                Image.new("RGB", (80, 80), color).save(root / f"{name}.png")
            (root / "frames.txt").write_text(
                "file 'red.png'\noption framerate 1000\nduration 0.120\n"
                "file 'green.png'\noption framerate 1000\nduration 0.280\n"
                "file 'blue.png'\noption framerate 1000\nduration 0.079\n"
                "file 'blue.png'\noption framerate 1000\n", encoding="ascii")
            video = root / "输入视频.mp4"
            subprocess.run(
                [ffmpeg, "-v", "error", "-f", "concat", "-safe", "0", "-i", "frames.txt",
                 "-f", "lavfi", "-i", "sine=frequency=440:duration=0.48", "-map", "0:v:0",
                 "-map", "1:a:0", "-t", "0.480", "-fps_mode", "vfr", "-enc_time_base", "1:1000",
                 "-video_track_timescale", "1000", "-bf", "0", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-c:a", "aac", str(video)], cwd=root, check=True)
            source = VideoSource(video)
            self.assertEqual(source.duration, 480)
            mask = Image.new("L", source.photo.size)
            ImageDraw.Draw(mask).rectangle((25, 25, 55, 55), fill=255)
            motion = Motion(source.photo, mask, "细雨朦朦", 70)
            frames = list(source.frames(motion))
            self.assertEqual([delay for _, delay in frames], [120, 280, 79, 1])
            self.assertGreater(frames[0][0].getpixel((0, 0))[0], 200)
            self.assertGreater(frames[1][0].getpixel((0, 0))[1], 100)
            self.assertGreater(frames[2][0].getpixel((0, 0))[2], 200)
            started = []
            popen = subprocess.Popen
            def start_process(*args, **kwargs):
                process = popen(*args, **kwargs)
                started.append(process)
                return process
            with patch("image_motion.subprocess.Popen", side_effect=start_process):
                preview_frames = source.frames(motion)
                next(preview_frames)
                preview_frames.close()
            self.assertEqual(len(started), 2)
            self.assertTrue(all(process.poll() is not None for process in started))

            dialog = MotionDialog(None)
            dialog.prefer_gpu.setChecked(False)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(video), "")):
                dialog.open_photo()
            self.assertIsInstance(dialog.animated_source, VideoSource)
            dialog.fill_mask(255)
            dialog.preview()
            self.assertTrue(dialog.timer.isActive())
            self.assertFalse(dialog.canvas.editing)
            dialog.stop_preview()
            dialog.reject()
            self.assertIsNotNone(app)

            webp, mp4 = root / "output.webp", root / "output.mp4"
            export_animated_webp(motion, source, webp)
            with Image.open(webp) as result:
                total = 0
                for index in range(result.n_frames):
                    result.seek(index)
                    result.load()
                    total += result.info["duration"]
                self.assertEqual(total, 480)
            export_mp4(motion, mp4, source=source)
            info = json.loads(subprocess.check_output(
                [tool("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(mp4)]))
            self.assertEqual([stream["codec_type"] for stream in info["streams"]], ["video"])
            self.assertAlmostEqual(float(info["format"]["duration"]), .480, delta=.005)
            timing = json.loads(subprocess.check_output(
                [tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_frames",
                 "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(mp4)]))
            times = [float(frame["best_effort_timestamp_time"]) for frame in timing["frames"]]
            raw = subprocess.check_output(
                [ffmpeg, "-v", "error", "-i", str(mp4), "-fps_mode", "passthrough",
                 "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            pixels = np.frombuffer(raw, np.uint8).reshape(-1, 80, 80, 3)
            self.assertEqual(len(pixels), len(times))
            for time, channel in ((.05, 0), (.2, 1), (.45, 2)):
                index = max(i for i, start in enumerate(times) if start <= time)
                self.assertGreater(pixels[index, 0, 0, channel], 100)
            with video.open("ab") as changed:
                changed.write(b"changed")
            with self.assertRaisesRegex(ValueError, "已更改"):
                next(source.frames(motion))

    def test_mp4_motion_rejects_files_without_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio-only.mp4"
            subprocess.run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "anullsrc",
                            "-t", "0.1", "-c:a", "aac", str(path)], check=True)
            with self.assertRaisesRegex(ValueError, "不包含视频"):
                VideoSource(path)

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

    def test_rain_stays_continuous_over_partial_mask(self):
        photo = Image.new("RGBA", (320, 240), (0, 0, 0, 255))
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((80, 60, 240, 180), fill=255)
        animation = Motion(photo, mask, "细雨朦朦", 80)
        counts = []
        for i in range(FRAMES):
            active = np.asarray(animation.frame(i))[:, :, 0] > 0
            counts.append((int(active.sum()), int(active[:120].sum()), int(active[120:].sum())))
        totals = [count[0] for count in counts]
        self.assertGreater(min(totals), 0)
        self.assertGreaterEqual(min(totals), max(totals) * 0.8)
        for total, top, bottom in counts[FRAMES - FPS:]:
            self.assertGreater(total, 0)
            self.assertGreater(top, 0)
            self.assertGreater(bottom, 0)
        np.testing.assert_array_equal(np.asarray(animation.frame(0)),
                                      np.asarray(animation.frame(FRAMES)))

    def test_snow_stays_continuous_over_partial_mask(self):
        photo = Image.new("RGBA", (320, 240), (0, 0, 0, 255))
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((80, 60, 240, 180), fill=255)
        animation = Motion(photo, mask, "飘雪", 80)
        counts = []
        for i in range(FRAMES):
            active = np.asarray(animation.frame(i))[:, :, 0] > 0
            counts.append((int(active.sum()), int(active[:120].sum()), int(active[120:].sum())))
        totals = [count[0] for count in counts]
        self.assertGreater(min(totals), 0)
        self.assertGreaterEqual(min(totals), max(totals) * 0.8)
        for total, top, bottom in counts[FRAMES - FPS:]:
            self.assertGreater(total, 0)
            self.assertGreater(top, 0)
            self.assertGreater(bottom, 0)
        np.testing.assert_array_equal(np.asarray(animation.frame(0)),
                                      np.asarray(animation.frame(FRAMES)))

    def test_rain_fall_angle_tilts_streak_and_movement(self):
        photo = Image.new("RGBA", (100, 100), (0, 0, 0, 255))
        mask = Image.new("L", photo.size, 255)
        for angle, endpoint in ((45, 26), (-45, 14)):
            with self.subTest(angle=angle):
                animation = Motion(photo, mask, "细雨朦朦", 100, params={"angle": angle})
                animation.raindrops = [(20, 10, 10, 48, 120)]
                first = animation.frame(0)
                self.assertGreater(first.getpixel((endpoint, 16))[0], 0)
                self.assertEqual(first.getpixel((40 - endpoint, 16)), photo.getpixel((40 - endpoint, 16)))
                later = animation.frame(12)
                self.assertFalse(np.array_equal(np.asarray(first), np.asarray(later)))
                np.testing.assert_array_equal(np.asarray(animation.frame(FRAMES)), np.asarray(first))

    def test_mask_and_loop_for_each_effect(self):
        rng = np.random.default_rng(12)
        photo = Image.fromarray(rng.integers(0, 180, (100, 160, 3), dtype=np.uint8)).convert("RGBA")
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((35, 18, 131, 80), fill=255)
        outside = np.asarray(mask) == 0
        far = np.asarray(mask.filter(ImageFilter.MaxFilter(17))) == 0
        with tempfile.TemporaryDirectory() as tmp:
            for effect in EFFECTS:
                with self.subTest(effect=effect):
                    animation = Motion(photo, mask, effect, 90)
                    a, b = animation.frame(0), animation.frame(10)
                    self.assertFalse(np.array_equal(a, b))
                    if effect == "烟汽扰动":
                        self.assertGreater(np.abs(np.asarray(b)[outside].astype(int)
                                                  - np.asarray(photo)[outside].astype(int)).sum(), 0)
                        np.testing.assert_array_equal(np.asarray(b)[far], np.asarray(photo)[far])
                    else:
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
        outside = np.asarray(mask) == 0
        far = np.asarray(mask.filter(ImageFilter.MaxFilter(17))) == 0
        for effect in EFFECTS:
            with self.subTest(effect=effect):
                motion = Motion(photo, mask, effect, 90, device=self.device)
                self.assertEqual(motion.gpu.photo.device.type, "cuda")
                first, later = np.asarray(motion.frame(0)), np.asarray(motion.frame(10.5))
                self.assertFalse(np.array_equal(first, later))
                if effect == "烟汽扰动":
                    self.assertGreater(np.abs(later[outside].astype(int)
                                              - original[outside].astype(int)).sum(), 0)
                    np.testing.assert_array_equal(later[far], original[far])
                else:
                    np.testing.assert_array_equal(later[outside], original[outside])
                np.testing.assert_array_equal(first, np.asarray(motion.frame(FRAMES)))
                weaker = Motion(photo, mask, effect, 10, device=self.device)
                strong_diff = np.abs(later.astype(float) - original).mean()
                weak_diff = np.abs(np.asarray(weaker.frame(10.5)).astype(float) - original).mean()
                self.assertGreater(strong_diff, weak_diff)
                changed_source = Image.new("RGBA", photo.size, (25, 80, 140, 180))
                changed = np.asarray(motion.frame(10.5, changed_source))
                if effect == "烟汽扰动":
                    self.assertGreater(np.abs(changed[outside].astype(int)
                                              - np.asarray(changed_source)[outside].astype(int)).sum(), 0)
                    np.testing.assert_array_equal(changed[far], np.asarray(changed_source)[far])
                else:
                    np.testing.assert_array_equal(changed[np.asarray(mask) == 0],
                                                  np.asarray(changed_source)[np.asarray(mask) == 0])

    def test_gpu_rain_angle_tilts_streak_and_loops(self):
        photo = Image.new("RGBA", (100, 100), (0, 0, 0, 255))
        mask = Image.new("L", photo.size, 255)
        for angle, endpoint in ((45, 26), (-45, 14)):
            with self.subTest(angle=angle):
                animation = Motion(photo, mask, "细雨朦朦", 100, device=self.device,
                                   params={"angle": angle})
                animation.raindrops = [(20, 10, 10, 48, 120)]
                first = animation.frame(0)
                self.assertGreater(first.getpixel((endpoint, 16))[0], 0)
                self.assertEqual(first.getpixel((40 - endpoint, 16)), photo.getpixel((40 - endpoint, 16)))
                np.testing.assert_array_equal(np.asarray(animation.frame(FRAMES)), np.asarray(first))

    def test_gpu_rain_stays_continuous_over_partial_mask(self):
        photo = Image.new("RGBA", (320, 240), (0, 0, 0, 255))
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((80, 60, 240, 180), fill=255)
        animation = Motion(photo, mask, "细雨朦朦", 80, device=self.device)
        counts = []
        for i in list(range(0, FRAMES, 4)) + list(range(FRAMES - FPS, FRAMES)):
            active = np.asarray(animation.frame(i))[:, :, 0] > 0
            counts.append((i, int(active.sum()), int(active[:120].sum()), int(active[120:].sum())))
        totals = [count[1] for count in counts]
        self.assertGreater(min(totals), 0)
        self.assertGreaterEqual(min(totals), max(totals) * 0.8)
        for i, total, top, bottom in counts:
            if i >= FRAMES - FPS:
                self.assertGreater(total, 0)
                self.assertGreater(top, 0)
                self.assertGreater(bottom, 0)

    def test_gpu_snow_stays_continuous_over_partial_mask(self):
        photo = Image.new("RGBA", (320, 240), (0, 0, 0, 255))
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((80, 60, 240, 180), fill=255)
        animation = Motion(photo, mask, "飘雪", 80, device=self.device)
        counts = []
        for i in list(range(0, FRAMES, 4)) + list(range(FRAMES - FPS, FRAMES)):
            active = np.asarray(animation.frame(i))[:, :, 0] > 0
            counts.append((i, int(active.sum()), int(active[:120].sum()), int(active[120:].sum())))
        totals = [count[1] for count in counts]
        self.assertGreater(min(totals), 0)
        self.assertGreaterEqual(min(totals), max(totals) * 0.8)
        for i, total, top, bottom in counts:
            if i >= FRAMES - FPS:
                self.assertGreater(total, 0)
                self.assertGreater(top, 0)
                self.assertGreater(bottom, 0)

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
