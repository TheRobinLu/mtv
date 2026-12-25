import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QSettings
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
