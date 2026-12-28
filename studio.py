import json
import os
import re
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile, QSettings, Qt, QThread, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QMenuBar, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from appearance import ExportProgress, StatusLabel, app_icon, apply_theme, icon, open_file_dialog, save_file_dialog
from asset_library import AssetLibrary
from audio_editor import AudioEditor
from image_motion import MotionDialog
from mtv import (ASPECT_RATIOS, FULL_LABEL, OPENING_DURATION, TEXT_EFFECTS, TONES, TRANSITIONS, align, duration,
                 parse_timeline_time, render, seconds_text, timeline_part, timeline_time, validate)

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
PROJECT_FILTER = "MTV 项目 (*.json)"
APP_VERSION = "0.9.2"

APP_CHANGES = """
0.9.3: - 粒子特效功能优化
0.9.2: - 重构素材编辑功能
0.9.1:
  - 增加音频剪辑功能
  - 选择素材/文件以及保存时可显示缩略图
0.9.0:
  - 默认文件夹设置
0.8.0:
  - 优化用户界面
  - 增加分割导出功能

0.7.0:
  - 新增对 mp4 动画的支持
  - 完成素材库功能， 加速mp4 动画处理

0.6.0:
  - 新增对 GIF,WebP 动画的支持
  - 优化片头字幕淡入淡出效果
  - 修复若干已知问题
"""


class TimelineTable(QTableWidget):
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            index = self.indexAt(event.position().toPoint())
            if index.isValid() and any(i.row() == index.row()
                                       for i in self.selectionModel().selectedIndexes()):
                self.clearSelection()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        index = self.indexAt(event.position().toPoint())
        if (event.button() == Qt.MouseButton.LeftButton and index.isValid()
                and self.cellWidget(index.row(), index.column()) is None
                and index.flags() & Qt.ItemFlag.ItemIsEditable):
            self.setCurrentIndex(index)
            self.edit(index)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class Job(QThread):
    result = Signal(object)
    error = Signal(str)
    progress = Signal(int)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            result = self.fn()
        except Exception as exc:
            self.error.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.result.emit(result)


class Studio(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MTV Studio")
        self.setWindowIcon(app_icon())
        self.resize(880, 600)
        self.job = None
        self.motion_dialog = None
        self.audio = self.text = None
        self.images = []
        self.player = QMediaPlayer(self)
        self.speaker = QAudioOutput(self)
        self.player.setAudioOutput(self.speaker)
        self.player.errorOccurred.connect(lambda _, msg: self.error(msg))
        layout = QVBoxLayout(self)
        self.project_path = None
        self.settings = QSettings("MTVStudio", "LyricStudio")
        menubar = QMenuBar(self)
        layout.setMenuBar(menubar)
        menu = menubar.addMenu("文件")
        menu.addAction(icon("new"), "新建", self.new_project, "Ctrl+N")
        menu.addAction(icon("open"), "打开…", self.open_project, "Ctrl+O")
        self.recent = menu.addMenu(icon("clock"), "最近")
        self.recent.aboutToShow.connect(self.recent_menu)
        menu.addAction(icon("save"), "保存", self.save_project, "Ctrl+S")
        menu.addAction(icon("edit"), "另存为…", lambda: self.save_project(True), "Ctrl+Shift+S")
        menu.addSeparator()
        menu.addAction(icon("exit"), "退出", self.close, "Ctrl+Q")
        tools_menu = menubar.addMenu("工具")
        tools_menu.addAction(icon("motion"), "素材动效…", self.open_motion_tool)
        tools_menu.addAction(icon("image"), "素材库…", self.open_asset_library)
        tools_menu.addAction(icon("music"), "音频编辑…", self.open_audio_editor)
        about_menu = menubar.addMenu("关于")
        about_menu.addAction("关于 MTV Studio", self.show_about)
        self.info = QLabel()
        layout.addWidget(self.info)
        opening = QGroupBox(f"片头字幕（视频开头 {OPENING_DURATION} 秒）")
        layout.addWidget(opening)
        credits = QHBoxLayout(opening)
        self.title = QLineEdit()
        self.subtitle = QLineEdit()
        self.author = QLineEdit()
        for label, field, glyph in [("歌名", self.title, "music"), ("副标题", self.subtitle, "title"),
                                    ("作者", self.author, "author")]:
            field.addAction(icon(glyph), QLineEdit.ActionPosition.LeadingPosition)
            field.setPlaceholderText(f"输入{label}，留空不显示")
            credits.addWidget(QLabel(label))
            credits.addWidget(field, 1)
        effects = QGroupBox("导出特效")
        layout.addWidget(effects)
        bar = QHBoxLayout(effects)
        bar.setSpacing(20)
        self.effect_boxes = {}
        for key, label, options, glyph in [("aspect", "画幅", ASPECT_RATIOS, "transition"),
                                           ("transition", "转场", TRANSITIONS, "transition"),
                                           ("tone", "色调", TONES, "tone"), ("text_effect", "片头文字", TEXT_EFFECTS, "title")]:
            box = QComboBox()
            for option in options:
                box.addItem(icon(glyph), option)
            pair = QHBoxLayout()
            pair.setSpacing(4)
            caption = QLabel(label)
            caption.setFixedWidth(caption.sizeHint().width())
            caption.setBuddy(box)
            pair.addWidget(caption)
            pair.addWidget(box, 1)
            bar.addLayout(pair, 1)
            self.effect_boxes[key] = box
        self.table = TimelineTable(0, 4)
        self.table.setHorizontalHeaderLabels(["开始", "结束", "歌词", "图片/视频"])
        self.table.itemChanged.connect(self._time_cell_changed)
        for i, glyph in enumerate(("clock", "clock", "text", "image")):
            self.table.horizontalHeaderItem(i).setIcon(icon(glyph))
        for column in (0, 1):
            self.table.horizontalHeaderItem(column).setToolTip("时间格式 mm:ss.x（也可直接输入秒数）")
        self.table.horizontalHeaderItem(3).setToolTip(
            "选择图片或视频后从该行歌词开始切换；... 表示同上，首个切换前显示首个素材；全部为 ... 时平均切换。")
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 90)
        self.table.setColumnWidth(1, 90)
        self.table.setColumnWidth(3, 180)
        for buttons in [
            [("选音乐", "music", lambda: self.pick("audio", "Audio (*.mp3 *.wav)")),
             ("选歌词", "text", lambda: self.pick("text", "Lyrics (*.txt)")),
             ("选图片/视频", "image", self.pick_images), ("自动对齐", "align", self.auto)],
            [("试听所选行", "play", self.listen), ("暂停", "pause", self.player.pause), ("导出 MP4", "export", self.export)]
        ]:
            bar = QHBoxLayout()
            layout.addLayout(bar)
            for label, glyph, fn in buttons:
                btn = QPushButton(icon(glyph), label)
                btn.setObjectName(glyph)
                btn.clicked.connect(fn)
                bar.addWidget(btn)
        layout.addWidget(self.table)
        self.status = StatusLabel("双击单元格可修改歌词与时间；选中时间轴行可导出所选部分（前移 0.5 秒）。")
        status_bar = QHBoxLayout()
        status_bar.addWidget(self.status, 1)
        self.export_progress = ExportProgress()
        status_bar.addWidget(self.export_progress)
        layout.addLayout(status_bar)
        self.refresh()
        self.saved_state = self.project_data(ROOT)

    def show_about(self):
        QMessageBox.about(self, "关于 MTV Studio",
                          f"MTV Studio\n版本：{APP_VERSION}\n\n"
                          "通过图片和歌曲制作MTV，支持图片动效，字幕和视频导出。\n\n贡献者：Robin")

    def open_motion_tool(self):
        if self.motion_dialog is None:
            self.motion_dialog = MotionDialog(Job, self)
            self.motion_dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            self.motion_dialog.finished.connect(lambda _: setattr(self, "motion_dialog", None))
        if self.motion_dialog.isMinimized():
            self.motion_dialog.showNormal()
        else:
            self.motion_dialog.show()
        self.motion_dialog.raise_()
        self.motion_dialog.activateWindow()

    def open_asset_library(self):
        self.player.pause()
        AssetLibrary(self).exec()

    def apply_assets(self, audio, text, images, replacements=None):
        selected = self.image_selections()
        replacements = replacements or {}
        self.audio, self.text, self.images = audio, text, images
        for i, image in enumerate(selected):
            image = replacements.get(image, image)
            self.set_image_options(self.table.cellWidget(i, 3), image if image in images else None)
        self.refresh()
        self.status.setText("项目素材已更改，请保存项目；歌词时间轴保持不变，请检查是否仍然匹配。")

    def open_audio_editor(self):
        self.player.pause()
        AudioEditor(Job, self).exec()

    def project_data(self, base):
        def asset(path):
            if path is None:
                return None
            return os.path.relpath(path, base) if path.drive.lower() == base.drive.lower() else str(path)
        data = {
            "version": 1, "audio": asset(self.audio), "lyrics": asset(self.text),
            "images": [asset(p) for p in self.images],
            "title": self.title.text(), "subtitle": self.subtitle.text(), "author": self.author.text(),
            "effects": {k: b.currentText() for k, b in self.effect_boxes.items()},
            "timeline": [[self._time_text(i, j) if j < 2 else self.table.item(i, j).text()
                          for j in range(3)] for i in range(self.table.rowCount())],
        }
        selected = self.image_selections()
        if any(selected):
            data["image_cues"] = [asset(p) for p in selected]
        return data

    def remember(self, path):
        paths = self.settings.value("recent", [], type=list)
        self.settings.setValue("recent", [str(path)] + [p for p in paths if p != str(path)][:9])

    def recent_menu(self):
        self.recent.clear()
        for path in self.settings.value("recent", [], type=list):
            self.recent.addAction(icon("file"), path, lambda checked=False, p=path: self.open_project(p))
        if self.recent.isEmpty():
            self.recent.addAction(icon("clock"), "暂无记录").setEnabled(False)

    def mark_saved(self, path):
        self.project_path = path
        self.saved_state = self.project_data(ROOT)
        self.setWindowTitle(f"{path.name if path else '未命名项目'} — MTV Studio")
        if path:
            self.remember(path)

    def save_project(self, save_as=False):
        path = self.project_path
        if save_as or not path:
            name, _ = save_file_dialog(self, "保存项目", str(path or ROOT / "MTV项目.json"), PROJECT_FILTER)
            if not name:
                return False
            path = Path(name).resolve()
        try:
            payload = json.dumps(self.project_data(path.parent), ensure_ascii=False, indent=2).encode("utf-8")
            file = QSaveFile(str(path))
            if not file.open(QIODevice.OpenModeFlag.WriteOnly) or file.write(payload) != len(payload) or not file.commit():
                raise OSError(file.errorString())
        except (ValueError, OSError) as exc:
            self.error(exc)
            return False
        self.mark_saved(path)
        self.status.set_file("项目已保存：", path)
        return True

    def can_replace(self):
        if self.project_data(ROOT) == self.saved_state:
            return True
        btn = QMessageBox.StandardButton
        choice = QMessageBox.question(self, "未保存的修改", "是否先保存当前项目？",
                                      btn.Save | btn.Discard | btn.Cancel, btn.Save)
        return choice == btn.Discard or (choice == btn.Save and self.save_project())

    def new_project(self):
        if not self.can_replace():
            return
        self.audio = self.text = None
        self.images = []
        for field in (self.title, self.subtitle, self.author):
            field.clear()
        for box in self.effect_boxes.values():
            box.setCurrentIndex(0)
        self.table.setRowCount(0)
        self.refresh()
        self.mark_saved(None)
        self.status.setText("新项目：请选择音乐、歌词和图片或视频。")

    def open_project(self, name=None):
        if not name:
            name, _ = open_file_dialog(self, "打开项目", str(ROOT), PROJECT_FILTER)
        if not name:
            return
        path = Path(name).resolve()
        try:
            d = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(d, dict) or d.get("version") != 1:
                raise ValueError("不支持的项目格式或版本")
            def asset(s):
                if not isinstance(s, str) or not s.strip():
                    raise ValueError("无效的素材路径")
                return (path.parent / s).resolve()
            audio, text = [None if d[k] is None else asset(d[k]) for k in ("audio", "lyrics")]
            if not isinstance(d["images"], list):
                raise ValueError("图片列表格式错误")
            images = [asset(s) for s in d["images"]]
            if not all(isinstance(d[k], str) for k in ("title", "subtitle", "author")):
                raise ValueError("片头文字格式错误")
            if not isinstance(d["effects"], dict) or any(
                not isinstance(d["effects"].get(k), str) or b.findText(d["effects"][k]) < 0
                for k, b in self.effect_boxes.items() if k != "aspect"
            ):
                raise ValueError("项目包含不支持的特效")
            if not isinstance(d["timeline"], list) or not all(
                isinstance(row, list) and len(row) == 3 and all(isinstance(s, str) for s in row)
                for row in d["timeline"]
            ):
                raise ValueError("时间轴格式错误")
            cues = d.get("image_cues", [None] * len(d["timeline"]))
            if not isinstance(cues, list) or len(cues) != len(d["timeline"]):
                raise ValueError("图片切换格式错误")
            cues = [None if cue is None else asset(cue) for cue in cues]
            if any(cue is not None and cue not in images for cue in cues):
                raise ValueError("时间轴图片不在素材列表中")
            missing = [str(p) for p in (audio, text, *images) if p and not p.is_file()]
        except (ValueError, OSError, KeyError) as exc:
            return self.error(f"无法打开项目：{exc}")
        if not self.can_replace():
            return
        self.audio, self.text, self.images = audio, text, images
        for k in ("title", "subtitle", "author"):
            getattr(self, k).setText(d[k])
        for k, b in self.effect_boxes.items():
            b.setCurrentText(d["effects"].get(k, b.itemText(0)))
        self.fill(d["timeline"], cues)
        self.refresh()
        self.mark_saved(path)
        self.status.set_file("项目已打开：", path)
        if missing:
            QMessageBox.warning(self, "素材缺失", "请将以下素材放回原位置：\n" + "\n".join(missing))

    def refresh(self):
        self.info.setText(f"音乐：{self.audio.name if self.audio else '未选择'}    歌词：{self.text.name if self.text else '未选择'}    图片/视频：{len(self.images)} 个")
        self.player.setSource(QUrl.fromLocalFile(str(self.audio)) if self.audio and self.audio.is_file() else QUrl())

    def pick(self, field, pattern):
        path, _ = open_file_dialog(self, "选择文件", str(ROOT), pattern)
        if path:
            if not self.confirm_replace_image_cues():
                return
            setattr(self, field, Path(path))
            if field == "audio":
                self.title.setText(self.audio.stem)
                self.subtitle.clear()
                self.author.clear()
            self.table.setRowCount(0)
            self.refresh()

    def pick_images(self):
        paths, _ = open_file_dialog(self, "选择图片/视频（按文件名排序）", str(ROOT),
                                    "图片和视频 (*.jpg *.jpeg *.png *.webp *.gif *.mp4)", multiple=True)
        if paths:
            images = sorted(Path(path).resolve() for path in paths)
            selected = self.image_selections()
            if any(image is not None and image not in images for image in selected):
                if QMessageBox.question(self, "更换图片/视频", "更换素材将清除不在新素材列表中的时间轴选择，是否继续？",
                                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                        QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                    return
            self.images = images
            for i, image in enumerate(selected):
                self.set_image_options(self.table.cellWidget(i, 3), image if image in images else None)
            self.refresh()

    def error(self, msg):
        self.status.setText("操作未完成")
        QMessageBox.warning(self, "MTV", str(msg))

    def set_image_options(self, box, selected=None):
        box.clear()
        box.addItem("...", None)
        names = [image.name for image in self.images]
        for image in self.images:
            label = str(image) if names.count(image.name) > 1 else image.name
            box.addItem(label, str(image.resolve()))
            box.setItemData(box.count() - 1, str(image), Qt.ItemDataRole.ToolTipRole)
        if selected is not None:
            index = box.findData(str(selected.resolve()))
            if index < 0:
                raise ValueError(f"时间轴图片不在素材列表中：{selected}")
            box.setCurrentIndex(index)

    def image_selections(self):
        selected = []
        for i in range(self.table.rowCount()):
            value = self.table.cellWidget(i, 3).currentData()
            selected.append(Path(value) if value else None)
        return selected

    def selected_timeline_rows(self):
        return sorted({index.row() for index in self.table.selectionModel().selectedIndexes()})

    def confirm_replace_image_cues(self):
        if not any(self.image_selections()):
            return True
        return QMessageBox.question(self, "替换时间轴", "此操作将清除当前时间轴的图片选择，是否继续？",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def _time_cell_changed(self, item):
        if item.column() in (0, 1) and item.data(Qt.ItemDataRole.UserRole) is not None:
            self.table.blockSignals(True)
            try:
                item.setData(Qt.ItemDataRole.UserRole, None)
            finally:
                self.table.blockSignals(False)

    def _time_seconds(self, row, column):
        item = self.table.item(row, column)
        stored = item.data(Qt.ItemDataRole.UserRole)
        return float(stored) if stored is not None else parse_timeline_time(item.text())

    def _time_text(self, row, column):
        item = self.table.item(row, column)
        stored = item.data(Qt.ItemDataRole.UserRole)
        return str(stored) if stored is not None else seconds_text(parse_timeline_time(item.text()))

    def fill(self, rows, images=None):
        images = [None] * len(rows) if images is None else images
        if len(images) != len(rows):
            raise ValueError("图片切换数量与歌词行数不一致")
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(rows))
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    if j < 2:
                        item = QTableWidgetItem(timeline_time(float(value)))
                        item.setData(Qt.ItemDataRole.UserRole, str(value))
                    else:
                        item = QTableWidgetItem(str(value))
                    self.table.setItem(i, j, item)
                box = QComboBox()
                box.setToolTip("选择图片或视频从此行开始切换；... 表示同上，全部为 ... 时平均切换。")
                self.set_image_options(box, images[i])
                self.table.setCellWidget(i, 3, box)
        finally:
            self.table.blockSignals(False)
        self.table.clearSelection()
        self.status.setText(f"{len(rows)} 行歌词；图片或视频从所选行开始切换，... 表示同上；全部为 ... 时平均切换。")

    def rows(self):
        if not self.audio or not self.audio.is_file():
            raise ValueError("请先选择有效的音乐文件")
        rows = [(self._time_seconds(i, 0), self._time_seconds(i, 1),
                 self.table.item(i, 2).text()) for i in range(self.table.rowCount())]
        validate(rows, duration(self.audio))
        return rows

    def run_job(self, msg, fn, done, *, show_progress=False):
        self.player.pause()
        self.status.setText(msg)
        self.setEnabled(False)
        self.job = Job(fn)
        self.job.result.connect(done)
        self.job.error.connect(self.error)
        if show_progress:
            self.export_progress.update_progress(0)
            self.export_progress.show()
            self.job.progress.connect(self.export_progress.update_progress)
            self.job.finished.connect(self.export_progress.hide)
        self.job.finished.connect(lambda: self.setEnabled(True))
        self.job.start()

    def closeEvent(self, event):
        if self.motion_dialog and self.motion_dialog.job and self.motion_dialog.job.isRunning():
            QMessageBox.warning(self, "素材动效", "素材动效正在导出，请等待完成后关闭主窗口。")
            event.ignore()
            return
        if (self.job and self.job.isRunning()) or not self.can_replace():
            event.ignore()
        else:
            if self.motion_dialog:
                self.motion_dialog.close()
            event.accept()

    def auto(self):
        if not self.audio or not self.text or not self.audio.is_file() or not self.text.is_file():
            return self.error("请先选择有效的音乐和歌词文件")
        if not self.confirm_replace_image_cues():
            return
        self.run_job("正在本机对齐…", lambda: align(self.audio, self.text), self.fill)

    def listen(self):
        i = self.table.currentRow()
        if i < 0:
            return self.error("请先选择一行")
        try:
            self.player.setPosition(round(1000 * self.rows()[i][0]))
            self.player.play()
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            self.error(exc)

    def export(self):
        title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", self.title.text()).strip(" .")
        default = f"MV-{title}.mp4" if title else "MV.mp4"
        path, _ = save_file_dialog(self, "导出视频", str(ROOT / default), "MP4 (*.mp4)")
        if path:
            try:
                rows = self.rows()
                image_changes = [(row[0], image) for row, image in zip(rows, self.image_selections()) if image]
                selected = self.selected_timeline_rows()
                if selected:
                    selected_start, selected_end = rows[selected[0]][0], rows[selected[-1]][1]
                    clip_start = max(0.0, selected_start - 0.5)
                    clip_end = selected_end
                    part_label = timeline_part(selected_start, selected_end, duration(self.audio))
                else:
                    clip_start, clip_end, part_label = 0.0, None, FULL_LABEL
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                return self.error(exc)
            credits = dict(title=self.title.text(), subtitle=self.subtitle.text(), author=self.author.text())
            effects = {key: box.currentText() for key, box in self.effect_boxes.items()}
            self.run_job("正在生成视频…",
                         lambda: render(self.audio, self.images, rows, path, image_changes=image_changes,
                                        clip_start=clip_start, clip_end=clip_end, part_label=part_label,
                                        progress=self.job.progress.emit, **credits, **effects),
                         lambda _: self.status.set_file("已导出：", path), show_progress=True)


def main():
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
    app = QApplication(sys.argv)
    app.setWindowIcon(app_icon())
    apply_theme(app)
    window = MotionDialog(Job) if "--image-motion" in sys.argv else Studio()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
