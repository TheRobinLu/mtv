import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QSettings
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QFileDialog, QMenuBar, QMessageBox

from image_motion import MotionDialog
from studio import APP_VERSION, Studio


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])
        media = patch("studio.QMediaPlayer.setSource")
        media.start()
        cls.addClassCleanup(media.stop)

    def test_startup_has_no_project_data_even_when_example_files_exist(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("相逢.mp3", "lyric.txt", "meet1.jpg", "timeline.csv"):
                (root / name).touch()
            with patch("studio.ROOT", root):
                w = Studio()
                self.assertIsNone(w.audio)
                self.assertIsNone(w.text)
                self.assertEqual(w.images, [])
                self.assertEqual(w.table.rowCount(), 0)
                self.assertEqual([w.title.text(), w.subtitle.text(), w.author.text()], ["", "", ""])
                self.assertIsNone(w.project_path)
                self.assertTrue(w.can_replace())
                w.close()

    def test_about_menu_shows_application_information(self):
        w = Studio()
        menubar = w.findChild(QMenuBar)
        menu = next(action.menu() for action in menubar.actions() if action.text() == "关于")
        with patch.object(QMessageBox, "about") as about:
            menu.actions()[0].trigger()
        self.assertEqual(about.call_args.args[:2], (w, "关于 MTV Studio"))
        message = about.call_args.args[2]
        self.assertIn(f"版本：{APP_VERSION}", message)
        self.assertIn("视频导出", message)
        self.assertIn("贡献者：Robin", message)
        w.close()

    def test_application_windows_use_crystal_logo(self):
        logo = QImage(str(Path(__file__).resolve().with_name("crystal_logo.jpg")))
        self.assertFalse(logo.isNull())
        w = Studio()
        motion = MotionDialog(None)
        for window in (w, motion):
            image = window.windowIcon().pixmap(logo.size()).toImage()
            self.assertFalse(image.isNull())
            for x, y in ((10, 10), (50, 50), (90, 90)):
                self.assertEqual(image.pixelColor(x, y), logo.pixelColor(x, y))
        motion.reject()
        w.close()

    def test_round_trip_recent_and_unsaved_cancel(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            settings = QSettings(str(folder / "recent.ini"), QSettings.Format.IniFormat)
            with patch("studio.QSettings", return_value=settings):
                w = Studio()
                self.assertEqual(w.windowTitle(), "MTV Studio")
                w.new_project()
                self.assertEqual(w.windowTitle(), "未命名项目 — MTV Studio")
                w.audio = folder / "test.wav"
                w.audio.touch()
                w.images = [folder / "b.png", folder / "a.png"]
                for image in w.images:
                    image.touch()
                w.fill([(0.25, 1, "校正")])
                w.table.cellWidget(0, 3).setCurrentIndex(1)
                w.author.setText("作者")
                w.effect_boxes["tone"].setCurrentIndex(1)
                state = w.project_data(folder)
                project = folder / "测试.json"
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(project), "")):
                    self.assertTrue(w.save_project())
                self.assertEqual(w.windowTitle(), "测试.json — MTV Studio")
                self.assertEqual(json.loads(project.read_text(encoding="utf-8")), state)
                self.assertEqual(state["images"], ["b.png", "a.png"])
                self.assertEqual(state["image_cues"], ["b.png"])
                w.author.setText("未保存")
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel):
                    w.new_project()
                self.assertEqual(w.author.text(), "未保存")
                w.author.setText("作者")
                w.close()
                w = Studio()
                w.recent_menu()
                w.recent.actions()[0].trigger()
                self.assertEqual(w.project_path, project)
                self.assertEqual(w.project_data(folder), state)
                w.new_project()
                self.assertIsNone(w.audio)
                self.assertEqual(w.table.rowCount(), 0)
                legacy = dict(state)
                del legacy["image_cues"]
                legacy_path = folder / "legacy.json"
                legacy_path.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
                w.open_project(str(legacy_path))
                self.assertEqual(w.image_selections(), [None])
                w.close()

    def test_replacing_images_requires_confirmation_before_removing_cues(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            first, second = folder / "first.png", folder / "second.png"
            w = Studio()
            w.images = [first, second]
            w.fill([(0, 1, "一"), (1, 2, "二")])
            w.table.cellWidget(0, 3).setCurrentIndex(1)
            w.table.cellWidget(1, 3).setCurrentIndex(2)
            with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(second)], "")):
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
                    w.pick_images()
                self.assertEqual(w.image_selections(), [first, second])
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                    w.pick_images()
            self.assertEqual(w.images, [second])
            self.assertEqual(w.image_selections(), [None, second])
            with patch.object(w, "can_replace", return_value=True):
                w.close()

    def test_loading_timeline_restores_images_and_respects_cancel(self):
        from mtv import save_csv

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            first, second, other, audio = (folder / name for name in ("first.png", "second.png", "other.png", "audio.wav"))
            for path in (first, second, other, audio):
                path.touch()
            timeline = folder / "timeline.csv"
            save_csv(timeline, [(0, 1, "一"), (1, 2, "二")], [None, second], first)
            w = Studio()
            w.audio = audio
            w.images = [other]
            w.fill([(0, 1, "旧")], [other])
            with patch("studio.duration", return_value=3):
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
                    w.read_rows(timeline)
                self.assertEqual(w.image_selections(), [other])
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                    w.read_rows(timeline)
            self.assertEqual(w.images, [first, other, second])
            self.assertEqual(w.image_selections(), [None, second])
            with patch.object(w, "can_replace", return_value=True):
                w.close()

    def test_export_uses_selected_lyric_start_times(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            audio, first, second = (folder / name for name in ("audio.wav", "first.png", "second.png"))
            audio.touch()
            w = Studio()
            w.audio = audio
            w.images = [first, second]
            w.fill([(0.5, 1, "一"), (1.7, 2, "二")])
            self.assertEqual(w.table.cellWidget(0, 3).currentText(), "...")
            self.assertEqual(w.image_selections(), [None, None])
            w.table.cellWidget(1, 3).setCurrentIndex(2)
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(folder / "output.mp4"), "")), \
                 patch("studio.duration", return_value=3), patch("studio.render") as render, \
                 patch.object(w, "run_job") as run:
                w.export()
                run.call_args.args[1]()
            self.assertEqual(render.call_args.kwargs["image_changes"], [(1.7, second)])
            with patch.object(w, "can_replace", return_value=True):
                w.close()
