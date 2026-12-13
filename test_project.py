import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QFileDialog, QMenuBar, QMessageBox

from studio import Studio


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def test_about_menu_shows_application_information(self):
        w = Studio()
        menubar = w.findChild(QMenuBar)
        menu = next(action.menu() for action in menubar.actions() if action.text() == "关于")
        with patch.object(QMessageBox, "about") as about:
            menu.actions()[0].trigger()
        self.assertEqual(about.call_args.args[:2], (w, "关于 MTV Studio"))
        message = about.call_args.args[2]
        self.assertIn("版本：0.1.0", message)
        self.assertIn("歌词 MTV", message)
        self.assertIn("贡献者：Robin", message)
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
                w.author.setText("作者")
                w.effect_boxes["tone"].setCurrentIndex(1)
                state = w.project_data(folder)
                project = folder / "测试.json"
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(project), "")):
                    self.assertTrue(w.save_project())
                self.assertEqual(w.windowTitle(), "测试.json — MTV Studio")
                self.assertEqual(json.loads(project.read_text(encoding="utf-8")), state)
                self.assertEqual(state["images"], ["b.png", "a.png"])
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
                w.close()
