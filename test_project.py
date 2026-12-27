import json
import os
import re
import subprocess
import tempfile
import threading
import unittest
from html import unescape
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image
from PySide6.QtCore import QFileInfo, QItemSelectionModel, QPoint, QSettings, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QFileDialog, QListView, QMenuBar, QMessageBox,
                               QPushButton)

import appearance
from appearance import (StatusLabel, ThumbnailFileDialog, ThumbnailIconProvider, open_file_dialog,
                        save_file_dialog)
from mtv import tool
from asset_library import AssetLibrary
from audio_editor import AudioEditor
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

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        settings = QSettings(str(Path(temp.name) / "settings.ini"), QSettings.Format.IniFormat)
        settings_patch = patch("appearance.QSettings", return_value=settings)
        settings_patch.start()
        self.addCleanup(settings_patch.stop)
        project_settings_patch = patch("studio.QSettings", return_value=settings)
        project_settings_patch.start()
        self.addCleanup(project_settings_patch.stop)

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

    def test_tools_menu_opens_material_motion(self):
        w = Studio()
        w.show()
        menu = next(action.menu() for action in w.findChild(QMenuBar).actions() if action.text() == "工具")
        action = next(action for action in menu.actions() if action.text() == "素材动效…")
        action.trigger()
        self.app.processEvents()
        motion = w.motion_dialog
        self.assertEqual(motion.windowTitle(), "素材动效")
        self.assertTrue(motion.isVisible())
        self.assertFalse(motion.isModal())
        self.assertTrue(w.isEnabled())
        QTest.keyClicks(w.title, "Song")
        self.assertEqual(w.title.text(), "Song")
        motion.effect.setCurrentIndex(1)
        action.trigger()
        self.assertIs(w.motion_dialog, motion)
        self.assertEqual(motion.effect.currentIndex(), 1)
        motion.reject()
        self.assertIsNone(w.motion_dialog)
        action.trigger()
        reopened = w.motion_dialog
        self.assertIsNot(reopened, motion)
        self.app.processEvents()
        self.assertIs(w.motion_dialog, reopened)
        with patch.object(w, "can_replace", return_value=True):
            w.close()

    def test_main_window_waits_for_motion_export_before_closing(self):
        w = Studio()
        w.show()
        w.open_motion_tool()
        motion = w.motion_dialog
        motion.timer.start(1000)
        job = Mock()
        job.isRunning.return_value = True
        motion.job = job
        with patch.object(QMessageBox, "warning") as warning:
            self.assertFalse(w.close())
        warning.assert_called_once()
        self.assertTrue(w.isVisible())
        self.assertTrue(motion.isVisible())
        job.isRunning.return_value = False
        self.assertTrue(w.close())
        self.assertFalse(w.isVisible())
        self.assertFalse(motion.isVisible())
        self.assertFalse(motion.timer.isActive())

    def test_open_dialogs_share_directory_across_tools_and_restarts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings_path = root / "settings.ini"
            folders = [root / name for name in ("project", "motion", "audio", "asset", "replacement")]
            for folder in folders:
                folder.mkdir()
            project_file = folders[0] / "project.json"
            image = folders[1] / "image.png"
            audio = folders[2] / "audio.mp3"
            asset = folders[3] / "asset.png"
            replacement = folders[4] / "new.png"
            for path in (image, asset, replacement):
                Image.new("RGB", (64, 32), "red").save(path)
            audio.touch()
            with patch("appearance.QSettings",
                       side_effect=lambda *args: QSettings(str(settings_path), QSettings.Format.IniFormat)):
                w = Studio()
                project_file.write_text(json.dumps(w.project_data(folders[0])), encoding="utf-8")
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(project_file), "")) as picker:
                    w.open_project()
                    self.assertEqual(picker.call_args.args[2], str(Path(__file__).resolve().parent))
                motion = MotionDialog(None)
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(image), "")) as picker:
                    motion.open_photo()
                    self.assertEqual(picker.call_args.args[2], str(folders[0]))
                editor = AudioEditor(None)
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(audio), "")) as picker, \
                     patch("audio_editor.duration", return_value=3), patch.object(editor.player, "setSource"):
                    editor.open_audio()
                    self.assertEqual(picker.call_args.args[2], str(folders[1]))
                library = AssetLibrary(w)
                with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(asset)], "")) as picker:
                    library.add_files()
                    self.assertEqual(picker.call_args.args[2], str(folders[2]))
                library.list.setCurrentRow(0)
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(replacement), "")) as picker, \
                     patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                    library.replace_selected()
                    self.assertEqual(picker.call_args.args[2], str(folders[3]))
                library.close()
                with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(image)], "")) as picker:
                    w.pick_images()
                    self.assertEqual(picker.call_args.args[2], str(folders[4]))
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(audio), "")) as picker:
                    w.pick("audio", "Audio (*.mp3)")
                    self.assertEqual(picker.call_args.args[2], str(folders[1]))
                editor.reject()
                motion.reject()
                with patch.object(w, "can_replace", return_value=True):
                    w.close()
                restarted = Studio()
                with patch.object(QFileDialog, "getOpenFileName", return_value=("", "")) as picker:
                    restarted.pick("audio", "Audio (*.mp3)")
                    restarted.open_project()
                    self.assertEqual([call.args[2] for call in picker.call_args_list],
                                     [str(folders[2]), str(folders[2])])
                restarted.close()
                settings = QSettings(str(settings_path), QSettings.Format.IniFormat)
                settings.setValue("last_open_directory", str(root / "missing"))
                settings.sync()
                with patch.object(QFileDialog, "getOpenFileName", return_value=("", "")) as picker:
                    open_file_dialog(None, "打开", str(root), "All (*)")
                    self.assertEqual(picker.call_args.args[2], str(root))

    def test_visual_file_dialog_shows_thumbnails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "红色.png"
            video = root / "蓝色.mp4"
            Image.new("RGB", (64, 64), "red").save(image)
            subprocess.run([tool("ffmpeg"), "-v", "error", "-f", "lavfi",
                            "-i", "color=blue:s=64x64:d=0.2", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(video)], check=True)
            provider = ThumbnailIconProvider()
            for path, channel in ((image, "red"), (video, "blue")):
                with self.subTest(path=path.name):
                    pixmap = provider.icon(QFileInfo(str(path))).pixmap(64, 64)
                    self.assertFalse(pixmap.isNull())
                    color = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888).pixelColor(32, 32)
                    values = {"red": color.red(), "green": color.green(), "blue": color.blue()}
                    self.assertGreater(values[channel], 150)
                    for other in set(values) - {channel}:
                        self.assertLess(values[other], 80)
            dialog = ThumbnailFileDialog(None, "选择", str(root), "图片 (*.png *.mp4)", multiple=True)
            views = [view for view in dialog.findChildren(QListView)
                     if view.objectName() == "listView"]
            self.assertEqual(len(views), 1)
            self.assertEqual(views[0].viewMode(), QListView.ViewMode.IconMode)
            self.assertIsInstance(dialog.iconProvider(), ThumbnailIconProvider)
            with patch.object(ThumbnailFileDialog, "exec",
                              return_value=QFileDialog.DialogCode.Accepted), \
                 patch.object(ThumbnailFileDialog, "selectedFiles", return_value=[str(image)]):
                paths, _ = open_file_dialog(None, "选择", str(root), "图片 (*.png)", multiple=True)
                self.assertEqual(paths, [str(image)])
            dialog.close()

    def test_visual_open_dialog_uses_last_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            settings = appearance.QSettings("MTVStudio", "LyricStudio")
            settings.setValue("last_open_directory", str(folder))
            settings.sync()
            seen = []
            def reject(self):
                seen.append(self.directory().path())
                return QFileDialog.DialogCode.Rejected
            with patch.object(ThumbnailFileDialog, "exec", reject):
                open_file_dialog(None, "打开图片或视频", "", "图片和视频 (*.png *.mp4)")
            self.assertEqual(len(seen), 1)
            self.assertEqual(Path(seen[0]), folder)

    def test_visual_save_dialog_shows_thumbnails(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            output = folder / "MV-test.mp4"
            with patch.object(ThumbnailFileDialog, "exec",
                              return_value=QFileDialog.DialogCode.Accepted):
                name, _ = save_file_dialog(None, "导出视频", str(output), "MP4 (*.mp4)")
            self.assertEqual(Path(name), output)
            settings = appearance.QSettings("MTVStudio", "LyricStudio")
            self.assertEqual(settings.value("last_open_directory", "", type=str), str(folder))
            dialog = ThumbnailFileDialog(None, "导出视频", str(output), "MP4 (*.mp4)", save=True)
            self.assertEqual(dialog.acceptMode(), QFileDialog.AcceptMode.AcceptSave)
            self.assertEqual(dialog.fileMode(), QFileDialog.FileMode.AnyFile)
            views = [view for view in dialog.findChildren(QListView)
                     if view.objectName() == "listView"]
            self.assertEqual(views[0].viewMode(), QListView.ViewMode.IconMode)
            self.assertIsInstance(dialog.iconProvider(), ThumbnailIconProvider)
            dialog.close()

    def test_open_dialog_reports_settings_write_failure(self):
        settings = Mock()
        settings.value.return_value = ""
        settings.status.return_value = QSettings.Status.AccessError
        settings.Status = QSettings.Status
        with tempfile.TemporaryDirectory() as temp, \
             patch("appearance.QSettings", return_value=settings), \
             patch.object(QFileDialog, "getOpenFileName", return_value=(str(Path(temp) / "image.png"), "")), \
             patch.object(QMessageBox, "warning") as warning:
            result = open_file_dialog(None, "打开", "", "All (*)")
        self.assertTrue(result[0].endswith("image.png"))
        warning.assert_called_once()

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
                self.assertNotIn("motion", state["effects"])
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
                legacy["effects"]["motion"] = "缓慢拉远"
                del legacy["effects"]["aspect"]
                legacy_path = folder / "legacy.json"
                legacy_path.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
                w.open_project(str(legacy_path))
                self.assertEqual(w.image_selections(), [None])
                self.assertEqual(w.effect_boxes["aspect"].currentText(), "竖屏 9:16")
                self.assertNotIn("motion", w.project_data(folder)["effects"])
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
            self.assertIn("*.mp4", picker.call_args.args[3])
            self.assertEqual(w.images, [image.resolve()])
            with patch.object(w, "can_replace", return_value=True):
                w.close()

    def test_timeline_csv_buttons_are_removed(self):
        w = Studio()
        labels = {button.text() for button in w.findChildren(QPushButton)}
        self.assertFalse({"打开时间轴", "保存时间轴"} & labels)
        self.assertTrue({"试听所选行", "暂停", "导出 MP4"} <= labels)
        w.close()

    def test_video_export_progress_is_hidden_on_success_and_error(self):
        w = Studio()
        w.show()
        for fail in (False, True):
            with self.subTest(fail=fail):
                gate = threading.Event()
                done = Mock()
                def work():
                    w.job.progress.emit(37)
                    if not gate.wait(5):
                        raise RuntimeError("test timed out")
                    if fail:
                        raise ValueError("export failed")
                    return "done"
                try:
                    with patch.object(QMessageBox, "warning") as warning:
                        w.run_job("正在生成视频…", work, done, show_progress=True)
                        for _ in range(100):
                            self.app.processEvents()
                            if w.export_progress.value() == 37:
                                break
                            QTest.qWait(10)
                        self.assertFalse(w.export_progress.isHidden())
                        self.assertEqual(w.export_progress.value(), 37)
                        gate.set()
                        self.assertTrue(w.job.wait(5000))
                        self.app.processEvents()
                        self.assertTrue(w.export_progress.isHidden())
                        self.assertTrue(w.isEnabled())
                        if fail:
                            done.assert_not_called()
                            self.assertIn("export failed", warning.call_args.args[2])
                        else:
                            done.assert_called_once_with("done")
                            warning.assert_not_called()
                finally:
                    gate.set()
                    if w.job:
                        w.job.wait(5000)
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
                 patch.object(w, "run_job") as run, patch.object(w, "job", Mock()):
                w.export()
                run.call_args.args[1]()
                run.call_args.args[2](None)
                self.assertEqual(render.call_args.kwargs["progress"], w.job.progress.emit)
                self.assertTrue(run.call_args.kwargs["show_progress"])
            self.assertIn("<a href=", w.status.text())
            self.assertIn("output.mp4", w.status.text())
            self.assertEqual(render.call_args.kwargs["image_changes"], [(1.7, second)])
            self.assertEqual(render.call_args.kwargs["aspect"], "横屏 16:9")
            self.assertEqual(render.call_args.kwargs["clip_start"], 0.0)
            self.assertIsNone(render.call_args.kwargs["clip_end"])
            self.assertEqual(render.call_args.kwargs["part_label"], "完整版")
            with patch.object(w, "can_replace", return_value=True):
                w.close()

    def test_save_dialog_remembers_selected_folder_for_next_dialog(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "导出目录"
            folder.mkdir()
            project = folder / "项目.json"
            w = Studio()
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(project), "")):
                self.assertTrue(w.save_project())
            w.title.setText("歌名")
            with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as dialog:
                w.export()
                self.assertEqual(dialog.call_args.args[2], str(folder / "MV-歌名.mp4"))
            with patch.object(QFileDialog, "getOpenFileName", return_value=("", "")) as dialog:
                w.open_project()
                self.assertEqual(dialog.call_args.args[2], str(folder))
            with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as dialog:
                w.save_project(True)
                self.assertEqual(dialog.call_args.args[2], str(folder / "项目.json"))
            with patch.object(w, "can_replace", return_value=True):
                w.close()

    def test_timeline_displays_mm_ss_x_and_preserves_seconds(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            audio = folder / "audio.wav"
            audio.touch()
            w = Studio()
            w.audio = audio
            w.fill([(0.5, 1.4, "一"), (65.27, 66, "二")])
            self.assertEqual([w.table.item(0, 0).text(), w.table.item(0, 1).text()],
                             ["00:00.5", "00:01.4"])
            self.assertEqual([w.table.item(1, 0).text(), w.table.item(1, 1).text()],
                             ["01:05.3", "01:06.0"])
            self.assertEqual(w.project_data(folder)["timeline"],
                             [["0.5", "1.4", "一"], ["65.27", "66", "二"]])
            with patch("studio.duration", return_value=70):
                self.assertEqual(w.rows(), [(0.5, 1.4, "一"), (65.27, 66.0, "二")])
            w.table.item(0, 0).setText("00:00.8")
            with patch("studio.duration", return_value=70):
                self.assertAlmostEqual(w.rows()[0][0], 0.8)
            self.assertEqual(w.project_data(folder)["timeline"][0][0], "0.8")
            with patch.object(w, "can_replace", return_value=True):
                w.close()

    def test_export_default_name_uses_song_title(self):
        w = Studio()
        w.title.setText("我的歌")
        with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as dialog:
            w.export()
        self.assertEqual(Path(dialog.call_args.args[2]).name, "MV-我的歌.mp4")
        w.title.setText("   ")
        with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as dialog:
            w.export()
        self.assertEqual(Path(dialog.call_args.args[2]).name, "MV.mp4")
        with patch.object(w, "can_replace", return_value=True):
            w.close()

    def test_clicking_selected_timeline_row_clears_all_selection(self):
        w = Studio()
        w.resize(900, 600)
        w.fill([(1, 2, "一"), (3, 4, "二"), (7, 8, "三")])
        w.show()
        self.app.processEvents()
        flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        w.table.selectionModel().select(w.table.model().index(0, 0), flags)
        w.table.selectionModel().select(w.table.model().index(2, 0), flags)
        self.assertEqual(w.selected_timeline_rows(), [0, 2])
        rect = w.table.visualRect(w.table.model().index(0, 0))
        QTest.mouseClick(w.table.viewport(), Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, rect.center())
        self.app.processEvents()
        self.assertEqual(w.selected_timeline_rows(), [])
        rect = w.table.visualRect(w.table.model().index(1, 0))
        QTest.mouseClick(w.table.viewport(), Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, rect.center())
        self.app.processEvents()
        self.assertEqual(w.selected_timeline_rows(), [1])
        with patch.object(w, "can_replace", return_value=True):
            w.close()

    def test_export_with_selected_timeline_rows_uses_lead_in_and_part_label(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            audio, image = folder / "audio.wav", folder / "image.png"
            audio.touch()
            w = Studio()
            w.audio = audio
            w.images = [image]
            w.fill([(1, 2, "一"), (3, 4, "二"), (7, 8, "三")])
            w.table.selectRow(1)
            self.assertEqual(w.selected_timeline_rows(), [1])
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(folder / "output.mp4"), "")), \
                 patch("studio.duration", return_value=9), patch("studio.render") as render, \
                 patch.object(w, "run_job") as run, patch.object(w, "job", Mock()):
                w.export()
                run.call_args.args[1]()
                self.assertEqual(render.call_args.kwargs["clip_start"], 2.5)
                self.assertEqual(render.call_args.kwargs["clip_end"], 4)
                self.assertEqual(render.call_args.kwargs["part_label"], "2/3")
            with patch.object(w, "can_replace", return_value=True):
                w.close()
