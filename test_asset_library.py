import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from asset_library import AssetLibrary, SETTINGS_KEY


class AssetLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        self.window = AssetLibrary(self.settings)
        self.addCleanup(self.window.close)

    def add(self, paths):
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(path) for path in paths], "")):
            self.window.add_files()

    def test_import_persists_deduplicates_filters_and_removes_only_reference(self):
        image, audio, video, lyrics = [self.root / name for name in
                                       ("照片.webp", "音乐.mp3", "视频.mp4", "歌词.txt")]
        for path in (image, audio, video, lyrics):
            path.write_bytes(b"test")
        self.add([image, audio, video, lyrics, image])
        self.assertEqual(len(self.window.paths), 4)
        self.assertIn("1 个重复项", self.window.status.text())
        other = AssetLibrary(QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat))
        self.addCleanup(other.close)
        self.assertEqual(other.paths, [str(p) for p in (image, audio, video, lyrics)])
        self.window.filter.setCurrentText("音频")
        self.assertEqual(self.window.list.count(), 1)
        self.window.list.item(0).setSelected(True)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            self.window.remove_selected()
        self.assertEqual(len(self.window.paths), 4)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_selected()
        self.assertTrue(audio.is_file())
        self.assertNotIn(str(audio), self.settings.value(SETTINGS_KEY, [], type=list))
        self.window.filter.setCurrentText("全部")
        self.assertEqual(self.window.list.count(), 3)

    def test_image_animated_webp_and_lyrics_preview(self):
        image = self.root / "动图.webp"
        first = Image.new("RGBA", (30, 30), "red")
        first.save(image, save_all=True, append_images=[Image.new("RGBA", first.size, "blue")],
                   duration=[170, 310], loop=0, lossless=True)
        lyrics = self.root / "歌词.txt"
        lyrics.write_text("第一行\n第二行", encoding="utf-8-sig")
        self.add([image, lyrics])
        self.window.list.setCurrentRow(0)
        self.assertIs(self.window.views.currentWidget(), self.window.image)
        self.assertTrue(self.window.image.timer.isActive())
        self.assertEqual(self.window.image.source.tell(), 0)
        self.window.image.next_frame()
        self.assertEqual(self.window.image.source.tell(), 1)
        self.window.list.setCurrentRow(1)
        self.assertFalse(self.window.image.timer.isActive())
        self.assertIsNone(self.window.image.source)
        self.assertEqual(self.window.text.toPlainText(), "第一行\n第二行")

    def test_import_and_preview_animated_gif(self):
        image = self.root / "动图.gif"
        first = Image.new("RGB", (30, 30), "red")
        first.save(image, save_all=True, append_images=[Image.new("RGB", first.size, "blue")],
                   duration=[170, 310], loop=0)
        self.add([image])
        self.assertEqual(self.window.paths, [str(image)])
        self.window.list.setCurrentRow(0)
        self.assertIs(self.window.views.currentWidget(), self.window.image)
        self.assertTrue(self.window.image.timer.isActive())
        self.assertEqual(self.window.image.source.tell(), 0)
        self.window.image.next_frame()
        self.assertEqual(self.window.image.source.tell(), 1)

    def test_audio_and_video_preview_and_close_stop_player(self):
        audio, video = self.root / "音频.mp3", self.root / "视频.mp4"
        audio.touch()
        video.touch()
        self.add([audio, video])
        with patch.object(self.window.player, "setSource") as source, \
             patch.object(self.window.player, "play") as play, \
             patch.object(self.window.player, "stop") as stop:
            for index, path in enumerate((audio, video)):
                self.window.list.setCurrentRow(index)
                self.assertEqual(Path(source.call_args.args[0].toLocalFile()), path)
                self.assertTrue(self.window.play_button.isEnabled())
            self.assertEqual(play.call_count, 2)
            self.window.done(0)
            self.assertTrue(source.call_args.args[0].isEmpty())
            self.assertGreaterEqual(stop.call_count, 1)

    def test_missing_and_invalid_files_are_reported(self):
        missing, bad = self.root / "missing.png", self.root / "unsupported.pdf"
        bad.touch()
        with patch.object(QMessageBox, "warning") as warning:
            self.add([missing, bad])
            self.assertIn("格式不支持", warning.call_args.args[2])
        self.assertEqual(self.window.paths, [])
        missing.touch()
        self.add([missing])
        missing.unlink()
        self.window.refresh_list()
        self.assertIn("文件缺失", self.window.list.item(0).text())
        self.window.list.setCurrentRow(0)
        self.assertIn("不存在", self.window.status.text())

    def test_bad_lyrics_report_preview_error(self):
        path = self.root / "歌词.txt"
        path.write_bytes(b"\xff\xfe\xff")
        self.add([path])
        self.window.list.setCurrentRow(0)
        self.assertIn("预览失败", self.window.status.text())

    def test_invalid_stored_records_are_not_overwritten(self):
        self.settings.setValue(SETTINGS_KEY, ["unsupported.pdf"])
        with patch.object(QMessageBox, "warning") as warning:
            window = AssetLibrary(self.settings)
        self.addCleanup(window.close)
        self.assertTrue(window.records_invalid)
        warning.assert_called_once()
        with patch.object(QMessageBox, "warning") as warning:
            self.assertFalse(window.save_paths([]))
        warning.assert_called_once()
        self.assertEqual(self.settings.value(SETTINGS_KEY, [], type=list), ["unsupported.pdf"])

    def test_write_failure_does_not_change_library(self):
        path = self.root / "photo.png"
        path.touch()
        self.window.settings = Mock()
        self.window.settings.status.return_value = QSettings.Status.AccessError
        with patch.object(QMessageBox, "warning") as warning:
            self.add([path])
        self.assertEqual(self.window.paths, [])
        self.assertEqual(self.window.settings.setValue.call_args.args, (SETTINGS_KEY, []))
        self.assertIn("保存素材库失败", warning.call_args.args[2])
