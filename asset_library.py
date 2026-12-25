import os
from pathlib import Path

from PIL import Image, ImageOps, ImageQt
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                               QSplitter, QStackedWidget, QTextEdit, QVBoxLayout, QWidget)

from appearance import app_icon, open_file_dialog


ASSET_TYPES = {
    "图片": {".jpg", ".jpeg", ".png", ".webp", ".gif"},
    "视频": {".mp4"},
    "音频": {".mp3", ".wav"},
    "歌词": {".txt"},
}
VISUAL_TYPES = {"图片", "视频"}
ASSET_FILTER = "项目素材 (*.jpg *.jpeg *.png *.webp *.gif *.mp4 *.mp3 *.wav *.txt)"
TYPE_FILTERS = {
    "图片": "图片和视频 (*.jpg *.jpeg *.png *.webp *.gif *.mp4)",
    "视频": "图片和视频 (*.jpg *.jpeg *.png *.webp *.gif *.mp4)",
    "音频": "音频 (*.mp3 *.wav)",
    "歌词": "歌词 (*.txt)",
}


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
    def __init__(self, project):
        super().__init__(project)
        self.project = project
        self.setWindowTitle("当前项目素材库")
        self.setWindowIcon(app_icon())
        self.resize(900, 600)
        layout = QVBoxLayout(self)
        tools = QHBoxLayout()
        layout.addLayout(tools)
        add = QPushButton("添加素材…")
        add.clicked.connect(self.add_files)
        tools.addWidget(add)
        replace = QPushButton("替换所选…")
        replace.clicked.connect(self.replace_selected)
        tools.addWidget(replace)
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

        self.status = QLabel("更改立即应用到当前项目；请保存项目。不会修改或删除原文件。")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.video)
        self.player.playbackStateChanged.connect(self.playback_changed)
        self.player.errorOccurred.connect(self.media_error)

        self.refresh_list()

    def refresh_list(self):
        self.stop_preview()
        self.list.clear()
        selected_type = self.filter.currentText()
        entries = ([("音频", self.project.audio)] if self.project.audio else [])
        if self.project.text:
            entries.append(("歌词", self.project.text))
        entries.extend(("视频" if image.suffix.lower() == ".mp4" else "图片", image)
                       for image in self.project.images)
        for kind, path in entries:
            if selected_type != "全部" and kind != selected_type:
                continue
            missing = not path.is_file()
            item = QListWidgetItem(f"{'[文件缺失] ' if missing else ''}[{kind}] {path.name}")
            item.setData(Qt.ItemDataRole.UserRole, (kind, str(path)))
            item.setToolTip(str(path))
            self.list.addItem(item)
        self.detail.setText("选择素材进行预览")

    def add_files(self):
        paths, _ = open_file_dialog(self, "添加素材", "", ASSET_FILTER, multiple=True)
        if not paths:
            return
        audio, text, images = self.project.audio, self.project.text, list(self.project.images)
        existing = {asset_key(path) for path in (audio, text, *images) if path}
        added, invalid, occupied = 0, [], []
        duplicates = 0
        for path in paths:
            file = Path(path).resolve()
            kind = asset_type(file)
            if not file.is_file() or not kind:
                invalid.append(str(file))
            elif asset_key(file) in existing:
                duplicates += 1
            elif (kind == "音频" and audio) or (kind == "歌词" and text):
                occupied.append(str(file))
            else:
                existing.add(asset_key(file))
                if kind == "音频":
                    audio = file
                elif kind == "歌词":
                    text = file
                else:
                    images.append(file)
                added += 1
        if invalid:
            QMessageBox.warning(self, "无法添加素材", "文件不存在或格式不支持：\n" + "\n".join(invalid))
        if occupied:
            QMessageBox.warning(self, "无法添加素材", "项目只能有一个音乐和一个歌词文件，请使用替换：\n" +
                                "\n".join(occupied))
        if added:
            self.project.apply_assets(audio, text, images)
        self.refresh_list()
        self.status.setText(f"已添加 {added} 个素材，跳过 {duplicates} 个重复项；请保存项目。")

    def replace_selected(self):
        selected = self.list.selectedItems()
        if len(selected) != 1:
            QMessageBox.information(self, "替换素材", "请选择一个要替换的素材。")
            return
        kind, old_name = selected[0].data(Qt.ItemDataRole.UserRole)
        old = Path(old_name)
        name, _ = open_file_dialog(self, "替换素材", str(old.parent), TYPE_FILTERS[kind])
        if not name:
            return
        new = Path(name).resolve()
        new_kind = asset_type(new)
        if not new.is_file() or not (new_kind == kind or kind in VISUAL_TYPES and new_kind in VISUAL_TYPES):
            QMessageBox.warning(self, "无法替换素材", "文件不存在或素材类型不匹配。")
            return
        if asset_key(new) == asset_key(old):
            return
        if kind in VISUAL_TYPES and any(asset_key(new) == asset_key(image) for image in self.project.images):
            QMessageBox.warning(self, "无法替换素材", "该素材已在项目中。")
            return
        if QMessageBox.question(self, "替换素材",
                                "替换项目中的素材引用？图片/视频时间轴引用将同步更新；歌词时间轴保留，请检查是否仍然匹配。原文件不会被修改。",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        audio = new if kind == "音频" else self.project.audio
        text = new if kind == "歌词" else self.project.text
        images = [new if image == old else image for image in self.project.images]
        self.project.apply_assets(audio, text, images, {old: new} if kind in VISUAL_TYPES else None)
        self.refresh_list()
        self.status.setText("素材已替换，请保存项目；原文件未修改。")

    def remove_selected(self):
        selected = self.list.selectedItems()
        if not selected:
            QMessageBox.information(self, "素材库", "请先选择要移除的素材。")
            return
        if QMessageBox.question(self, "移除素材",
                                f"从当前项目移除所选的 {len(selected)} 个素材？相关图片/视频时间轴引用将清除；"
                                "歌词时间轴保留，请检查是否仍然匹配；原文件不会被删除。",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        removed = {(kind, Path(path)) for kind, path in
                   (item.data(Qt.ItemDataRole.UserRole) for item in selected)}
        audio = None if ("音频", self.project.audio) in removed else self.project.audio
        text = None if ("歌词", self.project.text) in removed else self.project.text
        images = [image for image in self.project.images if not any((kind, image) in removed for kind in VISUAL_TYPES)]
        self.project.apply_assets(audio, text, images)
        self.refresh_list()
        self.status.setText(f"已移除 {len(removed)} 个素材，请保存项目；原文件仍保留。")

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
        kind, name = item.data(Qt.ItemDataRole.UserRole)
        path = Path(name)
        self.detail.setText(str(path))
        if not path.is_file():
            self.status.setText(f"文件不存在或无法访问：{path}")
            return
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
                self.audio.setMuted(kind == "视频")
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
