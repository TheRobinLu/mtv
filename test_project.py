import json
import os
import re
import tempfile
import unittest
from html import unescape
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMenuBar, QMessageBox

from appearance import StatusLabel
from image_motion import MotionDialog
from studio import APP_VERSION, Job, Studio


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])
        media = patch("studio.QMediaPlayer.setSource")
        media.start()
        cls.addClassCleanup(media.stop)

    def test_file_status_click_uses_default_app_and_reports_open_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "测试 & #.json"
            path.touch()
            label = StatusLabel("")
            label.set_file("已保存：", path)
            label.adjustSize()
            label.show()
            self.app.processEvents()
            with patch("appearance.QDesktopServices.openUrl", return_value=True) as open_url:
                x = label.fontMetrics().horizontalAdvance("已保存：") + 10
                QTest.mouseClick(label, Qt.MouseButton.LeftButton, pos=QPoint(x, label.height() // 2))
                self.assertEqual(open_url.call_count, 1)
                self.assertEqual(Path(open_url.call_args.args[0].toLocalFile()), path)
            href = unescape(re.search(r'href="([^"]+)"', label.text()).group(1))
            with patch("appearance.QDesktopServices.openUrl", return_value=False), \
                 patch.object(QMessageBox, "warning") as warning:
                label.linkActivated.emit(href)
                self.assertIn("系统默认程序", warning.call_args.args[2])
            path.unlink()
            with patch("appearance.QDesktopServices.openUrl") as open_url, \
                 patch.object(QMessageBox, "warning") as warning:
                label.linkActivated.emit(href)
                open_url.assert_not_called()
                self.assertIn("不存在", warning.call_args.args[2])
            label.close()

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

    def test_tools_menu_opens_asset_library_without_changing_project(self):
        w = Studio()
        state = w.project_data(Path(tempfile.gettempdir()))
        menu = next(action.menu() for action in w.findChild(QMenuBar).actions() if action.text() == "工具")
        with patch("studio.AssetLibrary") as library:
            next(action for action in menu.actions() if action.text() == "素材库…").trigger()
            library.assert_called_once_with(w)
            library.return_value.exec.assert_called_once()
        self.assertEqual(w.project_data(Path(tempfile.gettempdir())), state)
        w.close()

    def test_tools_menu_opens_audio_editor_without_changing_project(self):
        w = Studio()
        state = w.project_data(Path(tempfile.gettempdir()))
        menu = next(action.menu() for action in w.findChild(QMenuBar).actions() if action.text() == "工具")
        with patch("studio.AudioEditor") as editor:
            next(action for action in menu.actions() if action.text() == "音频编辑…").trigger()
            editor.assert_called_once_with(Job, w)
            editor.return_value.exec.assert_called_once()
        self.assertEqual(w.project_data(Path(tempfile.gettempdir())), state)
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
                w.effect_boxes["aspect"].setCurrentText("横屏 16:9")
                w.effect_boxes["tone"].setCurrentText("冷色")
                self.assertEqual(w.effect_boxes["tone"].currentText(), "冷色")
                state = w.project_data(folder)
                project = folder / "测试.json"
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(project), "")):
                    self.assertTrue(w.save_project())
                self.assertIn("<a href=", w.status.text())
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
                self.assertIn("<a href=", w.status.text())
                self.assertEqual(w.project_data(folder), state)
                w.new_project()
                self.assertIsNone(w.audio)
                self.assertEqual(w.table.rowCount(), 0)
                legacy = dict(state)
                del legacy["image_cues"]
                legacy["effects"] = dict(legacy["effects"])
                del legacy["effects"]["aspect"]
                legacy_path = folder / "legacy.json"
                legacy_path.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
                w.open_project(str(legacy_path))
                self.assertEqual(w.image_selections(), [None])
                self.assertEqual(w.effect_boxes["aspect"].currentText(), "竖屏 9:16")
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

    def test_image_picker_includes_gif(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "动图.gif"
            image.touch()
            w = Studio()
            with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(image)], "")) as picker:
                w.pick_images()
            self.assertIn("*.gif", picker.call_args.args[3])
            self.assertEqual(w.images, [image.resolve()])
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

    def test_saving_timeline_displays_file_link(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "时间轴.csv"
            w = Studio()
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")), \
                 patch.object(w, "rows", return_value=[(0, 1, "歌词")]), \
                 patch.object(w, "image_selections", return_value=[None]):
                w.save()
            self.assertTrue(path.is_file())
            self.assertIn("<a href=", w.status.text())
            self.assertIn("时间轴.csv", w.status.text())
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
            w.effect_boxes["aspect"].setCurrentText("横屏 16:9")
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(folder / "output.mp4"), "")), \
                 patch("studio.duration", return_value=3), patch("studio.render") as render, \
                 patch.object(w, "run_job") as run:
                w.export()
                run.call_args.args[1]()
                run.call_args.args[2](None)
            self.assertIn("<a href=", w.status.text())
            self.assertIn("output.mp4", w.status.text())
            self.assertEqual(render.call_args.kwargs["image_changes"], [(1.7, second)])
            self.assertEqual(render.call_args.kwargs["aspect"], "横屏 16:9")
            with patch.object(w, "can_replace", return_value=True):
                w.close()
