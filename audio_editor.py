import math
import os
import subprocess
import tempfile
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QDialog, QDoubleSpinBox, QFileDialog, QHBoxLayout,
                               QLabel, QMessageBox, QPushButton, QVBoxLayout)

from appearance import StatusLabel, app_icon, icon, open_file_dialog, save_file_dialog
from mtv import duration, tool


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


class AudioEditor(QDialog):
    def __init__(self, job_type, parent=None):
        super().__init__(parent)
        self.job_type, self.job = job_type, None
        self.source = None
        self.length = 0
        self.preview_end = None
        self.setWindowTitle("音频编辑")
        self.setWindowIcon(app_icon())
        self.resize(620, 220)
        layout = QVBoxLayout(self)
        self.info = StatusLabel("打开 MP3，然后设置要保留的起止时间。")
        layout.addWidget(self.info)
        times = QHBoxLayout()
        layout.addLayout(times)
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for caption, field in (("开始", self.start), ("结束", self.end)):
            field.setDecimals(3)
            field.setRange(0, 0)
            field.setSuffix(" 秒")
            field.valueChanged.connect(self.stop_preview)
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
        self.status = StatusLabel("裁剪会重新编码为高质量 MP3，原文件保持不变。")
        layout.addWidget(self.status)
        self.player = QMediaPlayer(self)
        self.speaker = QAudioOutput(self)
        self.player.setAudioOutput(self.speaker)
        self.player.positionChanged.connect(self.check_preview_end)
        self.player.errorOccurred.connect(self.media_error)

    def error(self, message):
        self.status.setText("操作未完成")
        QMessageBox.warning(self, "音频编辑", str(message))

    def media_error(self, code, message):
        if code != QMediaPlayer.Error.NoError:
            self.stop_preview()
            self.error(message or str(code))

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
        self.stop_preview()
        self.source, self.length = source, length
        for field in (self.start, self.end):
            field.setMaximum(math.floor(length * 1000) / 1000)
        self.start.setValue(0)
        self.end.setValue(self.end.maximum())
        self.info.set_file("", source, f"（时长 {length:.3f} 秒）")
        self.status.setText("设置要保留的开始、结束时间，可先试听选段。")
        self.player.setSource(QUrl.fromLocalFile(str(source)))

    def selected_range(self):
        if self.source is None:
            raise ValueError("请先打开 MP3 文件。")
        start, end = self.start.value(), self.end.value()
        validate_range(start, end, self.length)
        return start, end

    def preview(self):
        try:
            start, end = self.selected_range()
        except ValueError as exc:
            return self.error(exc)
        self.stop_preview()
        self.player.setPosition(round(start * 1000))
        self.preview_end = round(end * 1000)
        self.player.play()

    def check_preview_end(self, position):
        if self.preview_end is not None and position >= self.preview_end:
            self.stop_preview()

    def stop_preview(self):
        self.preview_end = None
        if hasattr(self, "player"):
            self.player.stop()

    def export(self):
        try:
            start, end = self.selected_range()
        except ValueError as exc:
            return self.error(exc)
        name, _ = save_file_dialog(
            self, "另存裁剪音频", str(self.source.with_name(self.source.stem + "-裁剪.mp3")), "MP3 音频 (*.mp3)")
        if not name:
            return
        self.stop_preview()
        self.status.setText("正在裁剪音频…")
        self.setEnabled(False)
        source = self.source
        self.job = self.job_type(lambda: trim_mp3(source, name, start, end))
        self.job.result.connect(lambda path: self.status.set_file("已导出：", path))
        self.job.error.connect(self.error)
        self.job.finished.connect(lambda: self.setEnabled(True))
        self.job.start()

    def done(self, result):
        if self.job and self.job.isRunning():
            return
        self.stop_preview()
        self.player.setSource(QUrl())
        super().done(result)

    def closeEvent(self, event):
        if self.job and self.job.isRunning():
            event.ignore()
        else:
            super().closeEvent(event)
