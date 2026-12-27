import math
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
                               QWidget)

from appearance import StatusLabel, app_icon, icon, open_file_dialog, save_file_dialog
from mtv import duration, timeline_time, tool

SAMPLE_RATE = 44100
PEAK_COUNT = 1600


def validate_range(start, end, length):
    if not all(math.isfinite(value) for value in (start, end, length)) or not 0 <= start < end <= length:
        raise ValueError("请设置有效的裁剪范围：0 ≤ 开始时间 < 结束时间 ≤ 音频时长。")


def trim_mp3(source, output, start, end):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or (output.exists() and source.samefile(output)):
        raise ValueError("请选择不同于原音频的输出文件。")
    if output.suffix.lower() != ".mp3":
        raise ValueError("输出文件必须使用 .mp3 扩展名。")
    validate_range(start, end, duration(source))
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        result = Path(temp) / "trim.mp3"
        # Decode and re-encode so cuts are not restricted to MP3 packet boundaries.
        completed = subprocess.run(
            [tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(source),
             "-ss", f"{start:.6f}", "-t", f"{end - start:.6f}", "-map", "0:a:0",
             "-vn", "-c:a", "libmp3lame", "-q:a", "2", str(result)],
            capture_output=True, text=True, timeout=300)
        if completed.returncode:
            raise ValueError(f"音频裁剪失败（退出码 {completed.returncode}）：{completed.stderr}")
        os.replace(result, output)
    return str(output)


def decode_audio(source, sample_rate=SAMPLE_RATE):
    completed = subprocess.run(
        [tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(source), "-vn",
         "-f", "f32le", "-ac", "2", "-ar", str(sample_rate), "-"],
        capture_output=True, timeout=300)
    if completed.returncode:
        raise ValueError("无法读取音频波形。")
    samples = np.frombuffer(completed.stdout, dtype="<f4").reshape(-1, 2).copy()
    if not len(samples):
        raise ValueError("音频为空。")
    return samples


def encode_mp3(samples, output, sample_rate=SAMPLE_RATE):
    output = Path(output).resolve()
    if output.suffix.lower() != ".mp3":
        raise ValueError("输出文件必须使用 .mp3 扩展名。")
    if samples is None or not len(samples):
        raise ValueError("没有可导出的音频。")
    pcm = np.ascontiguousarray(samples, dtype="<f4").tobytes()
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        result = Path(temp) / "edit.mp3"
        completed = subprocess.run(
            [tool("ffmpeg"), "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(sample_rate),
             "-ac", "2", "-i", "pipe:0", "-c:a", "libmp3lame", "-q:a", "2", str(result)],
            input=pcm, capture_output=True, timeout=300)
        if completed.returncode:
            error = completed.stderr
            error = error.decode(errors="replace") if isinstance(error, (bytes, bytearray)) else str(error)
            raise ValueError(f"音频导出失败（退出码 {completed.returncode}）：{error}")
        os.replace(result, output)
    return str(output)


def audio_envelope(samples, buckets=PEAK_COUNT):
    if samples is None or not len(samples):
        return np.zeros(0, dtype=np.float32)
    peaks = np.max(np.abs(samples), axis=1) if samples.ndim == 2 else np.abs(samples)
    total = len(peaks)
    if total > buckets:
        edges = np.linspace(0, total, buckets + 1, dtype=np.int64)
        reduced = np.empty(buckets, dtype=np.float32)
        for i in range(buckets):
            start, end = int(edges[i]), int(edges[i + 1])
            reduced[i] = peaks[start:end].max() if end > start else 0.0
        peaks = reduced
    peaks = np.asarray(peaks, dtype=np.float32)
    maximum = float(peaks.max()) if len(peaks) else 0.0
    if maximum > 0:
        peaks = peaks / maximum
    return np.clip(peaks, 0.0, 1.0)


class WaveformWidget(QWidget):
    selectionChanged = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("waveform")
        self.setMinimumHeight(140)
        self.duration = 0.0
        self.envelope = np.zeros(0, dtype=np.float32)
        self.selection_start = 0.0
        self.selection_end = 0.0
        self.playhead = 0.0
        self._anchor = None
        self._dragging = False
        self._moved = False

    def set_audio(self, samples, duration):
        self.set_duration(duration, audio_envelope(samples))

    def set_duration(self, duration, envelope=None):
        self.duration = max(0.0, float(duration))
        if envelope is not None:
            self.envelope = envelope
        self.selection_start = max(0.0, min(self.selection_start, self.duration))
        self.selection_end = max(self.selection_start, min(self.selection_end, self.duration))
        self.update()

    def set_selection(self, start, end):
        if self.duration <= 0:
            self.selection_start = self.selection_end = 0.0
            self.update()
            return
        start = max(0.0, min(float(start), self.duration))
        end = max(0.0, min(float(end), self.duration))
        if end < start:
            start, end = end, start
        if (start, end) != (self.selection_start, self.selection_end):
            self.selection_start, self.selection_end = start, end
            self.update()

    def set_playhead(self, time):
        if self.duration <= 0:
            self.playhead = 0.0
            return
        position = max(0.0, min(float(time), self.duration))
        if position != self.playhead:
            self.playhead = position
            self.update()

    def time_at(self, x):
        if self.duration <= 0 or self.width() <= 0:
            return 0.0
        return max(0.0, min(1.0, x / self.width())) * self.duration

    def x_at(self, time):
        if self.duration <= 0 or self.width() <= 0:
            return 0.0
        return max(0.0, min(1.0, time / self.duration)) * self.width()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.duration > 0:
            self._anchor = self.time_at(event.position().x())
            self._dragging = True
            self._moved = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging and self._anchor is not None and self.duration > 0:
            current = self.time_at(event.position().x())
            if abs(current - self._anchor) > 1e-9:
                self._moved = True
                self.set_selection(self._anchor, current)
                self.selectionChanged.emit(self.selection_start, self.selection_end)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._dragging and self._anchor is not None:
            current = self.time_at(event.position().x())
            if self._moved or abs(current - self._anchor) > 1e-9:
                self.set_selection(self._anchor, current)
                self.selectionChanged.emit(self.selection_start, self.selection_end)
            self._dragging = False
            self._anchor = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        rect = self.rect()
        painter.fillRect(rect, QColor("#1b222c"))
        painter.setPen(QPen(QColor("#394758"), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))
        if self.duration <= 0:
            painter.setPen(QColor("#95a1ae"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "打开音频后显示音轨")
            return
        top, bottom = 22, max(22, rect.height() - 4)
        middle = (top + bottom) / 2
        half = max(1.0, (bottom - top) / 2)
        painter.setPen(QPen(QColor("#33404e"), 1))
        for i in range(1, 8):
            x = round(rect.width() * i / 8)
            painter.drawLine(x, top, x, bottom)
        if len(self.envelope):
            painter.setPen(QPen(QColor("#75d7da"), 1))
            width = max(1, rect.width())
            for x in range(width):
                index = min(len(self.envelope) - 1, int(x * len(self.envelope) / width))
                amplitude = float(self.envelope[index]) * half
                painter.drawLine(x, round(middle - amplitude), x, round(middle + amplitude))
        else:
            painter.setPen(QPen(QColor("#435469"), 1))
            painter.drawLine(0, round(middle), rect.width(), round(middle))
        if self.selection_end > self.selection_start:
            x1, x2 = round(self.x_at(self.selection_start)), round(self.x_at(self.selection_end))
            x2 = max(x1 + 1, x2)
            painter.fillRect(x1, 1, x2 - x1, rect.height() - 2, QColor(117, 215, 218, 60))
            painter.setPen(QPen(QColor("#f0c674"), 1))
            painter.drawLine(x1, 1, x1, rect.height() - 2)
            painter.drawLine(x2, 1, x2, rect.height() - 2)
        playhead_x = round(self.x_at(self.playhead))
        painter.fillRect(playhead_x - 3, 2, 7, 6, QColor("#ff9f7f"))
        painter.setPen(QPen(QColor("#ff9f7f"), 2))
        painter.drawLine(playhead_x, 1, playhead_x, rect.height() - 2)
        painter.setPen(QColor("#cdd9e7"))
        for i in range(8):
            x = round(rect.width() * i / 8)
            label = timeline_time(self.duration * i / 8)
            painter.drawText(x + 3, 15, label)
        painter.end()


class AudioEditor(QDialog):
    def __init__(self, job_type, parent=None):
        super().__init__(parent)
        self.job_type, self.job = job_type, None
        self.source = None
        self.length = 0
        self.samples = None
        self.edited = False
        self.clipboard = None
        self.clipboard_duration = 0.0
        self.preview_end = None
        self._pending_start = None
        self._retry_timer = QTimer(self)
        self._retry_timer.setSingleShot(True)
        self._retry_timer.timeout.connect(self._retry_preview_start)
        self._preview_path = None
        self._syncing = False
        self.setWindowTitle("音频编辑")
        self.setWindowIcon(app_icon())
        self.resize(820, 400)
        layout = QVBoxLayout(self)
        self.info = StatusLabel("打开 MP3，在音轨上用鼠标拖动选择范围，然后删除、拷贝或试听。")
        layout.addWidget(self.info)
        self.waveform = WaveformWidget()
        self.waveform.selectionChanged.connect(self._selection_from_waveform)
        layout.addWidget(self.waveform, 1)
        times = QHBoxLayout()
        layout.addLayout(times)
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for caption, field in (("开始", self.start), ("结束", self.end)):
            field.setDecimals(3)
            field.setRange(0, 0)
            field.setSuffix(" 秒")
            field.valueChanged.connect(self.stop_preview)
            field.valueChanged.connect(self._sync_waveform_selection)
            times.addWidget(QLabel(caption))
            times.addWidget(field)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        for caption, glyph, fn in (("打开 MP3…", "open", self.open_audio),
                                    ("试听选段", "play", self.preview),
                                    ("停止", "pause", self.stop_preview),
                                    ("另存裁剪 MP3…", "save", self.export)):
            button = QPushButton(icon(glyph), caption)
            button.clicked.connect(fn)
            buttons.addWidget(button)
        edit_buttons = QHBoxLayout()
        layout.addLayout(edit_buttons)
        for caption, glyph, fn in (("删除所选", "delete", self.delete_selection),
                                    ("拷贝所选", "copy", self.copy_selection),
                                    ("粘贴", "paste", self.paste_clipboard)):
            button = QPushButton(icon(glyph), caption)
            button.clicked.connect(fn)
            edit_buttons.addWidget(button)
            if fn == self.delete_selection:
                self.delete_button = button
            elif fn == self.copy_selection:
                self.copy_button = button
            else:
                self.paste_button = button
        edit_buttons.addWidget(QLabel("在音轨上按住鼠标左键拖动可重新选择范围"))
        edit_buttons.addStretch(1)
        self.status = StatusLabel("编辑会重新编码为高质量 MP3，原文件保持不变。")
        layout.addWidget(self.status)
        self.player = QMediaPlayer(self)
        self.speaker = QAudioOutput(self)
        self.player.setAudioOutput(self.speaker)
        self.player.positionChanged.connect(self._position_changed)
        self.player.mediaStatusChanged.connect(self._seek_preview_start)
        self.player.errorOccurred.connect(self.media_error)

    def _set_time_controls(self, length):
        maximum = math.floor(length * 1000) / 1000
        self._syncing = True
        try:
            for field in (self.start, self.end):
                field.setMaximum(maximum)
            self.start.setValue(0)
            self.end.setValue(maximum)
        finally:
            self._syncing = False
        self.waveform.set_selection(self.start.value(), self.end.value())

    def _sync_waveform_selection(self, *_):
        if self._syncing:
            return
        self.waveform.set_selection(self.start.value(), self.end.value())

    def _selection_from_waveform(self, start, end):
        if self._syncing:
            return
        self._syncing = True
        try:
            self.start.setValue(max(self.start.minimum(), min(start, self.start.maximum())))
            self.end.setValue(max(self.end.minimum(), min(end, self.end.maximum())))
        finally:
            self._syncing = False
        self.waveform.set_selection(self.start.value(), self.end.value())

    def error(self, message):
        self.status.setText("操作未完成")
        QMessageBox.warning(self, "音频编辑", str(message))

    def media_error(self, code, message):
        if code != QMediaPlayer.Error.NoError:
            self.stop_preview()
            self.error(message or str(code))

    def _discard_preview(self):
        if self._preview_path:
            try:
                os.unlink(self._preview_path)
            except OSError:
                pass
            self._preview_path = None

    def open_audio(self):
        name, _ = open_file_dialog(self, "打开音频", "", "MP3 音频 (*.mp3)")
        if not name:
            return
        try:
            source = Path(name).resolve()
            length = duration(source)
            if not math.isfinite(length) or length <= 0:
                raise ValueError("音频时长无效。")
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            return self.error(exc)
        samples = None
        try:
            samples = decode_audio(source)
        except (ValueError, OSError, subprocess.SubprocessError):
            samples = None
        self.stop_preview()
        self._discard_preview()
        self.source, self.length, self.samples, self.edited = source, length, samples, False
        self.waveform.set_audio(samples, length)
        self._set_time_controls(length)
        self.waveform.set_playhead(0)
        self.info.set_file("", source, f"（时长 {length:.3f} 秒）")
        self.status.setText("拖动鼠标选择范围，可删除、拷贝、粘贴或试听选段。")
        self.player.setSource(QUrl.fromLocalFile(str(source)))

    def selected_range(self):
        if self.source is None:
            raise ValueError("请先打开 MP3 文件。")
        start, end = self.start.value(), self.end.value()
        validate_range(start, end, self.length)
        return start, end

    def _sample_index(self, time):
        if self.samples is None or not len(self.samples) or self.length <= 0:
            return 0
        return round(max(0.0, min(float(time), self.length)) / self.length * len(self.samples))

    def _sample_bounds(self, start, end):
        if self.samples is None or not len(self.samples) or self.length <= 0:
            raise ValueError("未能读取音频内容，无法编辑。")
        first = max(0, min(len(self.samples), self._sample_index(start)))
        last = max(0, min(len(self.samples), self._sample_index(end)))
        if last <= first:
            raise ValueError("请选择有效的音频范围。")
        return first, last

    def _after_edit(self):
        self.edited = True
        self.waveform.set_audio(self.samples, self.length)
        self._set_time_controls(self.length)
        self._discard_preview()

    def delete_selection(self):
        try:
            start, end = self.selected_range()
            first, last = self._sample_bounds(start, end)
            if start <= 1e-9 and end >= self.length - 0.002:
                raise ValueError("不能删除全部音频。")
            self.samples = np.concatenate((self.samples[:first], self.samples[last:]), axis=0)
            self.length -= end - start
            self._after_edit()
            self.status.setText(f"已删除所选音频，当前时长 {self.length:.3f} 秒。")
            return True
        except ValueError as exc:
            self.error(exc)
            return False

    def copy_selection(self):
        try:
            start, end = self.selected_range()
            first, last = self._sample_bounds(start, end)
            self.clipboard = self.samples[first:last].copy()
            self.clipboard_duration = end - start
            self.status.setText(f"已拷贝 {end - start:.3f} 秒音频，可粘贴到当前选择起点。")
            return True
        except ValueError as exc:
            self.error(exc)
            return False

    def paste_clipboard(self):
        try:
            if self.source is None:
                raise ValueError("请先打开 MP3 文件。")
            if self.samples is None or not len(self.samples):
                raise ValueError("未能读取音频内容，无法编辑。")
            if self.clipboard is None or not len(self.clipboard):
                raise ValueError("请先拷贝一段音频。")
            self.selected_range()
            position = max(0, min(len(self.samples), self._sample_index(self.start.value())))
            self.samples = np.concatenate((self.samples[:position], self.clipboard,
                                           self.samples[position:]), axis=0)
            self.length += self.clipboard_duration
            self._after_edit()
            self.status.setText(f"已粘贴音频，当前时长 {self.length:.3f} 秒。")
            return True
        except ValueError as exc:
            self.error(exc)
            return False

    def preview(self):
        try:
            start, end = self.selected_range()
        except ValueError as exc:
            return self.error(exc)
        self.stop_preview()
        if self.edited:
            try:
                path = self._write_preview_wav()
            except OSError as exc:
                return self.error(exc)
            self.player.setSource(QUrl.fromLocalFile(str(path)))
        start_ms, end_ms = round(start * 1000), round(end * 1000)
        self._pending_start = start_ms
        self.preview_end = end_ms
        ready = self.player.mediaStatus() in (QMediaPlayer.MediaStatus.LoadedMedia,
                                              QMediaPlayer.MediaStatus.BufferedMedia)
        # Some Qt multimedia backends ignore a seek issued while stopped or before
        # the media has finished loading; verify shortly after play starts.
        self.player.setPosition(start_ms)
        self.waveform.set_playhead(start)
        self.player.play()
        if ready:
            self._retry_timer.start(20)

    def _seek_preview_start(self, status=None):
        if self._pending_start is None:
            return
        if self.player.mediaStatus() in (QMediaPlayer.MediaStatus.LoadedMedia,
                                         QMediaPlayer.MediaStatus.BufferedMedia):
            if abs(self.player.position() - self._pending_start) > 100:
                self._retry_preview_start()
            elif not self._retry_timer.isActive():
                self._retry_timer.start(20)

    def _retry_preview_start(self):
        target = self._pending_start
        if target is None:
            return
        self._pending_start = None
        self._retry_timer.stop()
        if abs(self.player.position() - target) > 100:
            self.player.setPosition(target)
            self.waveform.set_playhead(target / 1000)

    def _write_preview_wav(self):
        self._discard_preview()
        handle, path = tempfile.mkstemp(prefix="mtv-audio-", suffix=".wav")
        os.close(handle)
        self._preview_path = path
        pcm = (np.clip(self.samples, -1.0, 1.0) * 32767).astype("<i2")
        with wave.open(path, "wb") as output:
            output.setnchannels(2)
            output.setsampwidth(2)
            output.setframerate(SAMPLE_RATE)
            output.writeframes(pcm.tobytes())
        return path

    def _position_changed(self, position):
        self.waveform.set_playhead(position / 1000)
        self.check_preview_end(position)

    def check_preview_end(self, position):
        if self.preview_end is not None and position >= self.preview_end:
            self.stop_preview()

    def stop_preview(self):
        self.preview_end = None
        self._pending_start = None
        self._retry_timer.stop()
        if hasattr(self, "player"):
            self.player.stop()

    def export(self):
        try:
            start, end = self.selected_range()
            edited = None
            if self.edited:
                first, last = self._sample_bounds(start, end)
                edited = self.samples[first:last].copy()
        except ValueError as exc:
            return self.error(exc)
        name, _ = save_file_dialog(
            self, "另存裁剪音频", str(self.source.with_name(self.source.stem + "-裁剪.mp3")), "MP3 音频 (*.mp3)")
        if not name:
            return
        self.stop_preview()
        source = self.source
        if self.edited:
            self.status.setText("正在导出剪辑后的音频…")
            work = lambda: encode_mp3(edited, name)
        else:
            self.status.setText("正在裁剪音频…")
            work = lambda: trim_mp3(source, name, start, end)
        self.setEnabled(False)
        self.job = self.job_type(work)
        self.job.result.connect(lambda path: self.status.set_file("已导出：", path))
        self.job.error.connect(self.error)
        self.job.finished.connect(lambda: self.setEnabled(True))
        self.job.start()

    def done(self, result):
        if self.job and self.job.isRunning():
            return
        self.stop_preview()
        self._discard_preview()
        self.player.setSource(QUrl())
        super().done(result)

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection()
        elif event.matches(QKeySequence.StandardKey.Paste):
            self.paste_clipboard()
        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selection()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.job and self.job.isRunning():
            event.ignore()
        else:
            super().closeEvent(event)
