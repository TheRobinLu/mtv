import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from asset_library import AssetLibrary
from studio import Studio


class AssetLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])
        media = patch("studio.QMediaPlayer.setSource")
        media.start()
        cls.addClassCleanup(media.stop)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        settings = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        settings_patch = patch("appearance.QSettings", return_value=settings)
        settings_patch.start()
        self.addCleanup(settings_patch.stop)
        with patch("studio.QSettings", return_value=settings):
            self.project = Studio()
        self.addCleanup(self.close_project)
        self.window = AssetLibrary(self.project)
        self.addCleanup(self.window.close)

    def close_project(self):
        with patch.object(self.project, "can_replace", return_value=True):
            self.project.close()

    def add(self, paths):
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(path) for path in paths], "")):
            self.window.add_files()

    def select(self, kind, path):
        for i in range(self.window.list.count()):
            item = self.window.list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == (kind, str(path)):
                self.window.list.setCurrentItem(item)
                return
        self.fail(f"Missing asset: {kind} {path}")

    def test_project_assets_are_isolated_and_persist_with_project(self):
        audio, lyrics, first, second = [self.root / name for name in
                                        ("song.mp3", "lyrics.txt", "a.png", "b.gif")]
        for path in (audio, lyrics, first, second):
            path.touch()
        self.project.audio, self.project.text, self.project.images = audio, lyrics, [first]
        self.window.refresh_list()
        self.assertEqual(self.window.list.count(), 3)
        self.add([second, second])
        self.assertEqual(self.project.images, [first, second])
        self.assertIn("1 个重复项", self.window.status.text())
        self.assertNotEqual(self.project.project_data(self.root), self.project.saved_state)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel):
            self.assertFalse(self.project.can_replace())
        project_file = self.root / "song.json"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(project_file), "")):
            self.assertTrue(self.project.save_project())
        self.project.new_project()
        self.window.refresh_list()
        self.assertEqual(self.window.list.count(), 0)
        self.project.open_project(str(project_file))
        self.window.refresh_list()
        self.assertEqual(self.window.list.count(), 4)
        self.assertEqual((self.project.audio, self.project.text, self.project.images),
                         (audio, lyrics, [first, second]))

    def test_legacy_global_library_does_not_leak_into_project(self):
        old = self.root / "old.png"
        old.touch()
        self.project.settings.setValue("asset_library/paths", [str(old)])
        self.window.refresh_list()
        self.assertEqual(self.window.list.count(), 0)
        self.assertEqual(self.project.settings.value("asset_library/paths", [], type=list), [str(old)])

    def test_replacing_and_removing_images_updates_cues_after_confirmation(self):
        first, second, replacement = [self.root / name for name in ("a.png", "b.png", "c.png")]
        for path in (first, second, replacement):
            path.touch()
        self.project.images = [first, second]
        self.project.fill([(0, 1, "一"), (1, 2, "二")], [first, second])
        self.window.refresh_list()
        self.select("图片", first)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(replacement), "")):
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
                self.window.replace_selected()
            self.assertEqual(self.project.image_selections(), [first, second])
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                self.window.replace_selected()
        self.assertEqual(self.project.images, [replacement, second])
        self.assertEqual(self.project.image_selections(), [replacement, second])
        self.select("图片", replacement)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            self.window.remove_selected()
        self.assertEqual(self.project.image_selections(), [replacement, second])
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_selected()
        self.assertEqual(self.project.images, [second])
        self.assertEqual(self.project.image_selections(), [None, second])
        self.assertTrue(first.exists())
        self.assertTrue(replacement.exists())
        self.assertEqual(self.project.table.rowCount(), 2)
        project_file = self.root / "project.json"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(project_file), "")):
            self.assertTrue(self.project.save_project())
        self.project.new_project()
        self.project.open_project(str(project_file))
        self.assertEqual(self.project.images, [second])
        self.assertEqual(self.project.image_selections(), [None, second])

    def test_music_and_lyrics_changes_preserve_timeline(self):
        audio, new_audio, lyrics = [self.root / name for name in ("a.mp3", "b.wav", "lyrics.txt")]
        for path in (audio, new_audio, lyrics):
            path.touch()
        self.project.audio, self.project.text = audio, lyrics
        self.project.fill([(0, 1, "歌词")])
        self.window.refresh_list()
        self.select("音频", audio)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(new_audio), "")), \
             patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.replace_selected()
        self.assertEqual(self.project.audio, new_audio)
        self.select("歌词", lyrics)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_selected()
        self.assertIsNone(self.project.text)
        self.assertEqual(self.project.table.item(0, 2).text(), "歌词")
        self.assertTrue(lyrics.exists())

    def test_invalid_additions_and_replacements_do_not_change_project(self):
        audio, other, image, bad = [self.root / name for name in ("a.mp3", "b.wav", "a.png", "bad.pdf")]
        for path in (audio, other, image, bad):
            path.touch()
        self.project.audio, self.project.images = audio, [image]
        self.window.refresh_list()
        with patch.object(QMessageBox, "warning") as warning:
            self.add([other, bad, self.root / "missing.png"])
        self.assertEqual(warning.call_count, 2)
        self.assertEqual(self.project.audio, audio)
        self.select("图片", image)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(other), "")), \
             patch.object(QMessageBox, "warning") as warning:
            self.window.replace_selected()
        warning.assert_called_once()
        self.assertEqual(self.project.images, [image])

    def test_animated_gif_preview_and_missing_file(self):
        image = self.root / "动图.gif"
        first = Image.new("RGB", (30, 30), "red")
        first.save(image, save_all=True, append_images=[Image.new("RGB", first.size, "blue")],
                   duration=[170, 310], loop=0)
        self.add([image])
        self.select("图片", image)
        self.assertIs(self.window.views.currentWidget(), self.window.image)
        self.assertTrue(self.window.image.timer.isActive())
        self.window.image.next_frame()
        self.assertEqual(self.window.image.source.tell(), 1)
        self.window.stop_preview()
        image.unlink()
        self.window.refresh_list()
        self.assertIn("文件缺失", self.window.list.item(0).text())
        self.select("图片", image)
        self.assertIn("不存在", self.window.status.text())

    def test_lyrics_preview_reports_invalid_encoding(self):
        path = self.root / "歌词.txt"
        path.write_bytes(b"\xff\xfe\xff")
        self.add([path])
        self.select("歌词", path)
        self.assertIn("预览失败", self.window.status.text())

    def test_animated_webp_and_audio_preview(self):
        image, audio = self.root / "动图.webp", self.root / "music.mp3"
        first = Image.new("RGBA", (30, 30), "red")
        first.save(image, save_all=True, append_images=[Image.new("RGBA", first.size, "blue")],
                   duration=[170, 310], loop=0, lossless=True)
        audio.touch()
        self.add([image, audio])
        self.select("图片", image)
        self.assertTrue(self.window.image.timer.isActive())
        self.window.image.next_frame()
        self.assertEqual(self.window.image.source.tell(), 1)
        with patch.object(self.window.player, "setSource") as source, \
             patch.object(self.window.player, "play") as play:
            self.select("音频", audio)
            self.assertEqual(Path(source.call_args.args[0].toLocalFile()), audio)
            play.assert_called_once()
            self.assertIsNone(self.window.image.source)

    def test_video_assets_preview_replace_and_persist(self):
        video, image = self.root / "clip.mp4", self.root / "replacement.png"
        video.touch()
        image.touch()
        self.add([video])
        self.assertEqual(self.project.images, [video])
        self.project.fill([(0, 1, "歌词")], [video])
        with patch.object(self.window.player, "setSource") as source, \
             patch.object(self.window.player, "play") as play:
            self.select("视频", video)
            self.assertIs(self.window.views.currentWidget(), self.window.video)
            self.assertEqual(Path(source.call_args.args[0].toLocalFile()), video)
            self.assertTrue(self.window.audio.isMuted())
            play.assert_called_once()
        project_file = self.root / "video-project.json"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(project_file), "")):
            self.assertTrue(self.project.save_project())
        self.project.new_project()
        self.project.open_project(str(project_file))
        self.assertEqual(self.project.images, [video])
        self.assertEqual(self.project.image_selections(), [video])
        self.window.refresh_list()
        with patch.object(self.window.player, "setSource"), patch.object(self.window.player, "play"):
            self.select("视频", video)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(image), "")), \
             patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.replace_selected()
        self.assertEqual(self.project.images, [image])
        self.assertEqual(self.project.image_selections(), [image])
