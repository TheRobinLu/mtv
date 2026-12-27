import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from audio_editor import AudioEditor, trim_mp3
from mtv import tool


class AudioTrimTests(unittest.TestCase):
    def test_trim_keeps_selected_audio_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "原音乐.mp3", root / "裁剪.mp3"
            subprocess.run(
                [tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                 "-f", "lavfi", "-i", "sine=frequency=880:duration=2",
                 "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1", "-c:a", "libmp3lame", str(source)],
                check=True)
            original = source.read_bytes()
            trim_mp3(source, output, 1.25, 2.45)
            pcm = subprocess.check_output(
                [tool("ffmpeg"), "-v", "error", "-i", str(output), "-f", "f32le", "-ac", "1",
                 "-ar", "44100", "-"])
            samples = np.frombuffer(pcm, np.float32)
            self.assertAlmostEqual(len(samples) / 44100, 1.2, delta=0.005)
            spectrum = abs(np.fft.rfft(samples))
            peak = np.fft.rfftfreq(len(samples), 1 / 44100)[spectrum.argmax()]
            self.assertAlmostEqual(peak, 880, delta=2)
            self.assertEqual(source.read_bytes(), original)

    def test_invalid_ranges_and_encoder_failure_preserve_files(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / "source.mp3", Path(temp) / "out.mp3"
            source.write_bytes(b"source")
            output.write_bytes(b"existing")
            with patch("audio_editor.duration", return_value=3):
                for start, end in ((-1, 1), (2, 1), (1, 1), (0, 4), (float("nan"), 2)):
                    with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                        trim_mp3(source, output, start, end)
                with self.assertRaises(ValueError):
                    trim_mp3(source, source, 0, 1)
                with patch("audio_editor.subprocess.run", return_value=Mock(returncode=1, stderr="encoder error")):
                    with self.assertRaisesRegex(ValueError, "encoder error"):
                        trim_mp3(source, output, 0, 1)
            self.assertEqual(source.read_bytes(), b"source")
            self.assertEqual(output.read_bytes(), b"existing")


class AudioEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        settings = QSettings(str(Path(temp.name) / "settings.ini"), QSettings.Format.IniFormat)
        settings_patch = patch("appearance.QSettings", return_value=settings)
        settings_patch.start()
        self.addCleanup(settings_patch.stop)

    def test_open_preview_export_and_cleanup(self):
        jobs = []
        job = Mock()
        job.isRunning.return_value = False
        def job_type(fn):
            jobs.append(fn)
            return job
        dialog = AudioEditor(job_type)
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / "source.mp3", Path(temp) / "output.mp3"
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")), \
                 patch("audio_editor.duration", return_value=10.1239), \
                 patch.object(dialog.player, "setSource"):
                dialog.open_audio()
            self.assertEqual(dialog.end.value(), 10.123)
            dialog.start.setValue(2)
            dialog.end.setValue(4)
            with patch.object(dialog.player, "setPosition") as seek, \
                 patch.object(dialog.player, "play") as play, patch.object(dialog.player, "stop") as stop:
                dialog.preview()
                seek.assert_called_once_with(2000)
                play.assert_called_once()
                dialog.check_preview_end(4000)
                self.assertIsNone(dialog.preview_end)
                self.assertTrue(stop.called)
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")), \
                 patch("audio_editor.trim_mp3", return_value=str(output)) as trim:
                dialog.export()
                jobs[0]()
                trim.assert_called_once_with(source, str(output), 2, 4)
                job.result.connect.call_args.args[0](str(output))
                self.assertIn("<a href=", dialog.status.text())
                job.finished.connect.call_args.args[0]()
                self.assertTrue(dialog.isEnabled())
            with patch.object(dialog.player, "setSource") as clear:
                dialog.done(0)
                self.assertTrue(clear.call_args.args[0].isEmpty())

    def test_preview_retries_seek_when_media_is_already_loaded(self):
        dialog = AudioEditor(Mock())
        dialog.source = Path("audio.mp3")
        dialog.length = 10
        dialog.waveform.set_audio(None, 10)
        dialog._set_time_controls(10)
        dialog.start.setValue(3)
        dialog.end.setValue(5)
        with patch.object(dialog.player, "setPosition") as seek, \
             patch.object(dialog.player, "play"), \
             patch.object(dialog.player, "stop"), \
             patch.object(QMediaPlayer, "position", return_value=0), \
             patch.object(QMediaPlayer, "mediaStatus",
                          return_value=QMediaPlayer.MediaStatus.LoadedMedia):
            dialog.preview()
            self.assertEqual(dialog.waveform.playhead, 3.0)
            self.assertTrue(dialog._retry_timer.isActive())
            dialog._retry_timer.stop()
            dialog._retry_preview_start()
            self.assertEqual([call.args[0] for call in seek.call_args_list], [3000, 3000])

    def test_playhead_tracks_player_position(self):
        dialog = AudioEditor(Mock())
        dialog.waveform.set_audio(None, 10)
        dialog.show()
        self.app.processEvents()
        dialog.player.positionChanged.emit(2500)
        self.app.processEvents()
        self.assertAlmostEqual(dialog.waveform.playhead, 2.5)
        dialog.player.positionChanged.emit(15000)
        self.assertEqual(dialog.waveform.playhead, 10.0)
        dialog.close()

    def test_preview_seeks_to_selection_start_after_media_loads(self):
        dialog = AudioEditor(Mock())
        dialog.source = Path("audio.mp3")
        dialog.length = 10
        dialog.waveform.set_audio(None, 10)
        dialog._set_time_controls(10)
        dialog.start.setValue(3)
        dialog.end.setValue(5)
        with patch.object(dialog.player, "setPosition") as seek, \
             patch.object(dialog.player, "play") as play, \
             patch.object(dialog.player, "stop"), \
             patch.object(QMediaPlayer, "position", return_value=0):
            with patch.object(QMediaPlayer, "mediaStatus",
                              return_value=QMediaPlayer.MediaStatus.LoadingMedia):
                dialog.preview()
            self.assertEqual(seek.call_args.args[0], 3000)
            with patch.object(QMediaPlayer, "mediaStatus",
                              return_value=QMediaPlayer.MediaStatus.LoadedMedia):
                dialog.player.mediaStatusChanged.emit(QMediaPlayer.MediaStatus.LoadedMedia)
            self.assertEqual([call.args[0] for call in seek.call_args_list], [3000, 3000])
            play.assert_called_once()

    def test_waveform_mouse_selection_delete_copy_paste_and_export(self):
        jobs = []
        job = Mock()
        job.isRunning.return_value = False
        def job_type(fn):
            jobs.append(fn)
            return job
        dialog = AudioEditor(job_type)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "source.mp3", root / "edited.mp3"
            subprocess.run(
                [tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                 "-f", "lavfi", "-i", "sine=frequency=880:duration=2",
                 "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1", "-c:a", "libmp3lame", str(source)],
                check=True)
            original = source.read_bytes()
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")), \
                 patch.object(dialog.player, "setSource"):
                dialog.open_audio()
            self.assertAlmostEqual(dialog.length, 4.0, delta=0.08)
            self.assertGreater(len(dialog.samples), 0)
            self.assertGreater(len(dialog.waveform.envelope), 0)
            dialog.resize(820, 400)
            dialog.show()
            self.app.processEvents()
            waveform = dialog.waveform
            y = waveform.height() // 2
            x1, x2 = round(waveform.x_at(1.0)), round(waveform.x_at(2.0))
            QTest.mousePress(waveform, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x1, y))
            QTest.mouseMove(waveform, QPoint(x2, y))
            QTest.mouseRelease(waveform, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x2, y))
            self.app.processEvents()
            self.assertAlmostEqual(dialog.start.value(), 1.0, delta=0.03)
            self.assertAlmostEqual(dialog.end.value(), 2.0, delta=0.03)
            self.assertTrue(dialog.delete_selection())
            self.assertAlmostEqual(dialog.length, 3.0, delta=0.05)
            self.assertEqual(source.read_bytes(), original)
            self.assertAlmostEqual(dialog.waveform.duration, dialog.length, delta=0.001)
            dialog.start.setValue(0)
            dialog.end.setValue(0.5)
            self.assertTrue(dialog.copy_selection())
            copied = len(dialog.clipboard)
            self.assertGreater(copied, 0)
            before_paste = dialog.length
            self.assertTrue(dialog.paste_clipboard())
            self.assertAlmostEqual(dialog.length, before_paste + copied / 44100, delta=0.02)
            self.assertIn("已粘贴", dialog.status.text())
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")), \
                 patch.object(dialog.player, "setSource"):
                dialog.export()
                self.assertTrue(jobs[-1]())
            self.assertTrue(output.is_file())
            from mtv import duration
            self.assertAlmostEqual(duration(output), dialog.length, delta=0.08)
            with patch.object(dialog.player, "setSource"):
                dialog.done(0)
