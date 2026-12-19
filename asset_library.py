import os
from pathlib import Path

from PIL import Image, ImageOps, ImageQt
from PySide6.QtCore import QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                               QSplitter, QStackedWidget, QTextEdit, QVBoxLayout, QWidget)

from appearance import app_icon


ASSET_TYPES = {
    "图片": {".jpg", ".jpeg", ".png", ".webp", ".gif"},
    "音频": {".mp3", ".wav", ".m4a", ".flac", ".ogg"},
    "视频": {".mp4", ".mov", ".mkv", ".webm"},
    "歌词": {".txt", ".lrc"},
}
ASSET_FILTER = ("素材 (*.jpg *.jpeg *.png *.webp *.gif *.mp3 *.wav *.m4a *.flac *.ogg "
                "*.mp4 *.mov *.mkv *.webm *.txt *.lrc)")
SETTINGS_KEY = "asset_library/paths"


def asset_type(path):
    extension = Path(path).suffix.lower()
    return next((kind for kind, extensions in ASSET_TYPES.items() if extension in extensions), None)


def asset_key(path):
    return os.path.normcase(str(Path(path).resolve()))


class ImagePreview(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(250, 180)
        self.image = None
        self.source = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)
        self.failed = None

    def clear_image(self):
        self.timer.stop()
        if self.source:
            self.source.close()
            self.source = None
        self.image = None
        self.clear()

    def load(self, path, failed):
        self.clear_image()
        self.failed = failed
        self.source = Image.open(path)
        self.show_frame()

    def show_frame(self):
        self.source.load()
        frame = ImageOps.exif_transpose(self.source).convert("RGBA")
        self.image = QPixmap.fromImage(ImageQt.ImageQt(frame))
        if self.image.isNull():
            raise ValueError("无法显示图片")
        self.resize_image()
        if getattr(self.source, "is_animated", False):
            duration = self.source.info.get("duration")
            if not isinstance(duration, int) or duration <= 0:
                raise ValueError("动态图片包含无效的帧时长")
            self.timer.start(duration)

    def next_frame(self):
        try:
            self.source.seek((self.source.tell() + 1) % self.source.n_frames)
            self.show_frame()
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            self.clear_image()
            self.failed(exc)

    def resize_image(self):
        if self.image:
            self.setPixmap(self.image.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resize_image()


class AssetLibrary(QDialog):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("素材库")
        self.setWindowIcon(app_icon())
        self.resize(900, 600)
        layout = QVBoxLayout(self)
        tools = QHBoxLayout()
        layout.addLayout(tools)
        add = QPushButton("添加素材…")
        add.clicked.connect(self.add_files)
        tools.addWidget(add)
        remove = QPushButton("移除所选")
        remove.clicked.connect(self.remove_selected)
        tools.addWidget(remove)
        tools.addWidget(QLabel("类型"))
        self.filter = QComboBox()
        self.filter.addItems(["全部", *ASSET_TYPES])
        self.filter.currentTextChanged.connect(self.refresh_list)
        tools.addWidget(self.filter)
        tools.addStretch()

        splitter = QSplitter()
        layout.addWidget(splitter, 1)
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list.currentItemChanged.connect(self.preview)
        splitter.addWidget(self.list)
        preview = QWidget()
        preview_layout = QVBoxLayout(preview)
        self.detail = QLabel("选择素材进行预览")
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        preview_layout.addWidget(self.detail)
        self.views = QStackedWidget()
        self.image = ImagePreview()
        self.video = QVideoWidget()
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        for view in (self.image, self.video, self.text):
            self.views.addWidget(view)
        preview_layout.addWidget(self.views, 1)
        self.play_button = QPushButton("播放")
        self.play_button.clicked.connect(self.toggle_play)
        self.play_button.setEnabled(False)
        preview_layout.addWidget(self.play_button)
        splitter.addWidget(preview)
        splitter.setStretchFactor(1, 1)

        self.status = QLabel("素材库仅记录路径；移除不会删除原文件。")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.video)
        self.player.playbackStateChanged.connect(self.playback_changed)
        self.player.errorOccurred.connect(self.media_error)

        self.paths = self.settings.value(SETTINGS_KEY, [], type=list)
        if not all(isinstance(path, str) and path and asset_type(path) for path in self.paths):
            QMessageBox.warning(self, "素材库", "素材库记录格式无效，未加载记录。请检查应用设置。")
            self.paths = []
            self.records_invalid = True
        else:
            self.records_invalid = False
        self.refresh_list()

    def save_paths(self, paths):
        if self.records_invalid:
            QMessageBox.warning(self, "素材库", "素材库记录格式无效，不能修改，避免覆盖已有数据。")
            return False
        self.settings.setValue(SETTINGS_KEY, paths)
        self.settings.sync()
        if self.settings.status() != QSettings.Status.NoError:
            self.settings.setValue(SETTINGS_KEY, self.paths)
            QMessageBox.warning(self, "素材库", "保存素材库失败，请检查应用设置的访问权限。")
            return False
        self.paths = paths
        return True

    def refresh_list(self):
        self.stop_preview()
        self.list.clear()
        selected_type = self.filter.currentText()
        for path in self.paths:
            kind = asset_type(path)
            if selected_type != "全部" and kind != selected_type:
                continue
            missing = not Path(path).is_file()
            item = QListWidgetItem(f"{'[文件缺失] ' if missing else ''}[{kind}] {Path(path).name}")
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            self.list.addItem(item)
        self.detail.setText("选择素材进行预览")

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "添加素材", "", ASSET_FILTER)
        if not paths:
            return
        existing = {asset_key(path) for path in self.paths}
        added, invalid = [], []
        duplicates = 0
        for path in paths:
            file = Path(path).resolve()
            if not file.is_file() or not asset_type(file):
                invalid.append(str(file))
            elif asset_key(file) in existing:
                duplicates += 1
            else:
                existing.add(asset_key(file))
                added.append(str(file))
        if invalid:
            QMessageBox.warning(self, "无法添加素材", "文件不存在或格式不支持：\n" + "\n".join(invalid))
        if added and not self.save_paths([*self.paths, *added]):
            return
        self.refresh_list()
        self.status.setText(f"已添加 {len(added)} 个素材，跳过 {duplicates} 个重复项；原文件未移动。")

    def remove_selected(self):
        selected = self.list.selectedItems()
        if not selected:
            QMessageBox.information(self, "素材库", "请先选择要移除的素材。")
            return
        if QMessageBox.question(self, "移除素材",
                                f"从素材库移除所选的 {len(selected)} 个素材？原文件不会被删除。",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        removed = {item.data(Qt.ItemDataRole.UserRole) for item in selected}
        if self.save_paths([path for path in self.paths if path not in removed]):
            self.refresh_list()
            self.status.setText(f"已移除 {len(removed)} 个素材，原文件仍保留。")

    def stop_preview(self):
        self.image.clear_image()
        self.player.stop()
        self.player.setSource(QUrl())
        self.play_button.setEnabled(False)
        self.text.clear()

    def preview(self, item, previous):
        self.stop_preview()
        if item is None:
            return
        path = Path(item.data(Qt.ItemDataRole.UserRole))
        self.detail.setText(str(path))
        if not path.is_file():
            self.status.setText(f"文件不存在或无法访问：{path}")
            return
        kind = asset_type(path)
        self.status.setText(f"正在预览：{path.name}")
        try:
            if kind == "图片":
                self.views.setCurrentWidget(self.image)
                self.image.load(path, self.preview_error)
            elif kind == "歌词":
                self.views.setCurrentWidget(self.text)
                if path.stat().st_size > 2 * 1024 * 1024:
                    raise ValueError("歌词文件超过 2 MB，无法预览")
                self.text.setPlainText(path.read_text(encoding="utf-8-sig"))
            else:
                self.views.setCurrentWidget(self.video)
                self.player.setSource(QUrl.fromLocalFile(str(path)))
                self.play_button.setEnabled(True)
                self.player.play()
        except (OSError, UnicodeError, ValueError, Image.DecompressionBombError) as exc:
            self.stop_preview()
            self.preview_error(exc)

    def preview_error(self, exc):
        self.status.setText(f"预览失败：{exc}")

    def media_error(self, error, message):
        if error != QMediaPlayer.Error.NoError:
            self.play_button.setEnabled(False)
            self.preview_error(message or str(error))

    def playback_changed(self, state):
        self.play_button.setText("暂停" if state == QMediaPlayer.PlaybackState.PlayingState else "播放")

    def toggle_play(self):
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def done(self, result):
        self.stop_preview()
        super().done(result)

    def closeEvent(self, event):
        self.stop_preview()
        super().closeEvent(event)
