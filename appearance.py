import subprocess
from functools import lru_cache
from html import escape
from pathlib import Path

from PySide6.QtCore import QByteArray, QFileInfo, QSettings, QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QImage, QImageReader, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFileDialog, QFileIconProvider, QLabel, QListView, QMessageBox, QProgressBar


_PATHS = {
    "file": "M5 3h9l5 5v13H5z M14 3v6h5",
    "new": "M4 3h10v5h5v13H4z M8 14h7 M11.5 10.5v7",
    "open": "M3 18V5h6l2 3h9v3 M3 19l3-8h16l-3 8z",
    "clock": "M12 3a9 9 0 1 0 .1 0z M12 7v5l4 2",
    "save": "M4 3h13l3 3v15H4z M8 3v6h8V3 M8 21v-8h8v8",
    "edit": "M4 20l5-1 12-12-4-4L5 15z M14 6l4 4",
    "exit": "M10 4H4v16h6 M9 12h12 M16 7l5 5-5 5",
    "music": "M9 17V6l11-3v11 M9 17a3 2 0 1 1-3-2h3 M20 14a3 2 0 1 1-3-2h3",
    "text": "M3 6h18 M3 12h18 M3 18h11",
    "author": "M12 3a4 4 0 1 0 .1 0z M4 21v-2a8 7 0 0 1 16 0v2",
    "image": "M3 4h18v16H3z M4 18l6-7 4 4 3-3 4 5 M16 8h1",
    "align": "M4 12h2 M9 7v10 M12 3v18 M15 8v8 M18 10v4 M21 12h1",
    "play": "M6 3l14 9-14 9z",
    "pause": "M7 4v16 M16 4v16",
    "export": "M4 13v7h16v-7 M12 15V3 M7 8l5-5 5 5",
    "motion": "M3 8h15 M14 4l4 4-4 4 M7 16h14 M11 12l-4 4 4 4",
    "transition": "M3 5h8v14H3z M14 5h7v14h-7 M6 16l2-3",
    "tone": "M12 3s-7 8-7 12a7 7 0 0 0 14 0c0-4-7-12-7-12z M15 17l1-2",
    "title": "M3 5h18 M12 5v15 M8 20h8",
    "delete": "M5 7h14 M9 7V4h6v3 M7 7l1 13h8l1-13 M10 11v6 M14 11v6",
    "copy": "M8 8h11v12H8z M5 16V4h11",
    "paste": "M8 5h8v3H8z M6 6H4v15h16V6h-2",
    "brush_circle": "M12 4a8 8 0 1 0 .1 0z",
    "brush_square": "M5 5h14v14H5z",
    "brush_hbar": "M4 10h16v4H4z",
    "brush_vbar": "M10 4h4v16h-4z",
    "brush_diag_left": "M5 8L16 19L19 16L8 5z",
    "brush_diag_right": "M19 8L8 19L5 16L16 5z",
}


IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"})
VIDEO_SUFFIXES = frozenset({".mp4"})
VISUAL_SUFFIXES = IMAGE_SUFFIXES | VIDEO_SUFFIXES
_ORIGINAL_GET_OPEN_FILE_NAME = QFileDialog.getOpenFileName
_ORIGINAL_GET_OPEN_FILE_NAMES = QFileDialog.getOpenFileNames
_ORIGINAL_GET_SAVE_FILE_NAME = QFileDialog.getSaveFileName
_THUMBNAIL_ICON_PROVIDER = None


class ThumbnailIconProvider(QFileIconProvider):
    def __init__(self):
        super().__init__()
        self._cache = {}

    def icon(self, info):
        if not isinstance(info, QFileInfo) or not info.isFile():
            return super().icon(info)
        suffix = f".{info.suffix().lower()}" if info.suffix() else ""
        if suffix not in VISUAL_SUFFIXES:
            return super().icon(info)
        key = (info.filePath(), info.lastModified().toMSecsSinceEpoch(), info.size())
        if key not in self._cache:
            if len(self._cache) > 500:
                self._cache.clear()
            self._cache[key] = self._load_thumbnail(info.filePath(), suffix) or super().icon(info)
        return self._cache[key]

    def _load_thumbnail(self, path, suffix):
        if suffix in IMAGE_SUFFIXES:
            reader = QImageReader(path)
            reader.setAutoTransform(True)
            image = reader.read()
        else:
            image = self._video_frame(path)
        if image.isNull():
            return None
        size = QSize(128, 128)
        pixmap = QPixmap.fromImage(image).scaled(size, Qt.AspectRatioMode.KeepAspectRatio,
                                                 Qt.TransformationMode.SmoothTransformation)
        return QIcon(pixmap)

    def _video_frame(self, path):
        try:
            from mtv import tool
            completed = subprocess.run(
                [tool("ffmpeg"), "-nostdin", "-v", "error", "-i", path, "-frames:v", "1",
                 "-vf", "scale=128:128:force_original_aspect_ratio=decrease",
                 "-f", "image2pipe", "-vcodec", "png", "-"],
                capture_output=True, timeout=15)
        except (ImportError, OSError, subprocess.SubprocessError, ValueError):
            return QImage()
        if completed.returncode:
            return QImage()
        return QImage.fromData(completed.stdout, "PNG")


def thumbnail_icon_provider():
    global _THUMBNAIL_ICON_PROVIDER
    if _THUMBNAIL_ICON_PROVIDER is None:
        _THUMBNAIL_ICON_PROVIDER = ThumbnailIconProvider()
    return _THUMBNAIL_ICON_PROVIDER


class ThumbnailFileDialog(QFileDialog):
    def __init__(self, parent, title, directory, file_filter, multiple=False, *, save=False):
        super().__init__(parent, title)
        self.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        self.setFileMode(QFileDialog.FileMode.AnyFile if save else
                         (QFileDialog.FileMode.ExistingFiles if multiple
                          else QFileDialog.FileMode.ExistingFile))
        self.setAcceptMode(QFileDialog.AcceptMode.AcceptSave if save
                           else QFileDialog.AcceptMode.AcceptOpen)
        self.setIconProvider(thumbnail_icon_provider())
        self.setViewMode(QFileDialog.ViewMode.List)
        if directory:
            target = Path(str(directory))
            if target.is_dir():
                folder, name = target, ""
            else:
                folder, name = target.parent, target.name
            if folder.is_dir():
                self.setDirectory(str(folder))
            if name and save:
                self.selectFile(name)
        self.setNameFilter(file_filter)
        for view in self.findChildren(QListView):
            if view.objectName() == "listView":
                view.setViewMode(QListView.ViewMode.IconMode)
                view.setFlow(QListView.Flow.LeftToRight)
                view.setResizeMode(QListView.ResizeMode.Adjust)
                view.setMovement(QListView.Movement.Static)
                view.setWrapping(True)
                view.setGridSize(QSize(140, 140))
                view.setIconSize(QSize(112, 112))
        self.setMinimumSize(760, 460)


def _remember_open_directory(parent, settings, selected, multiple):
    if isinstance(selected, (list, tuple)):
        if not selected:
            return
        path = selected[0]
    else:
        path = selected
    if not path:
        return
    settings.setValue("last_open_directory", str(Path(path).resolve().parent))
    settings.sync()
    if settings.status() != settings.Status.NoError:
        QMessageBox.warning(parent, "设置无法保存", "无法保存最近使用的文件夹。")


def open_file_dialog(parent, title, initial, file_filter, *, multiple=False, thumbnails=None):
    settings = QSettings("MTVStudio", "LyricStudio")
    previous = settings.value("last_open_directory", "", type=str)
    directory = previous if previous and Path(previous).is_dir() else initial
    picker = QFileDialog.getOpenFileNames if multiple else QFileDialog.getOpenFileName
    original = _ORIGINAL_GET_OPEN_FILE_NAMES if multiple else _ORIGINAL_GET_OPEN_FILE_NAME
    if thumbnails is None:
        thumbnails = any(suffix in file_filter.lower() for suffix in VISUAL_SUFFIXES)
    if thumbnails and picker is original:
        dialog = ThumbnailFileDialog(parent, title, directory, file_filter, multiple)
        accepted = dialog.exec()
        selected = dialog.selectedFiles() if accepted else []
        result = (selected, "") if multiple else (selected[0] if selected else "", "")
    else:
        result = picker(parent, title, directory, file_filter)
        selected = result[0]
    _remember_open_directory(parent, settings, selected, multiple)
    return result


def save_file_dialog(parent, title, initial, file_filter):
    settings = QSettings("MTVStudio", "LyricStudio")
    previous = settings.value("last_open_directory", "", type=str)
    initial_name = Path(str(initial)).name if initial else ""
    if previous and Path(previous).is_dir():
        directory = str(Path(previous) / initial_name) if initial_name else previous
    else:
        directory = str(initial)
    picker = QFileDialog.getSaveFileName
    thumbnails = any(suffix in file_filter.lower() for suffix in VISUAL_SUFFIXES)
    if thumbnails and picker is _ORIGINAL_GET_SAVE_FILE_NAME:
        dialog = ThumbnailFileDialog(parent, title, directory, file_filter, save=True)
        accepted = dialog.exec()
        selected = dialog.selectedFiles() if accepted else []
        result = (selected[0] if selected else "", "")
    else:
        result = picker(parent, title, directory, file_filter)
        selected = result[0]
    _remember_open_directory(parent, settings, selected, False)
    return result


class StatusLabel(QLabel):
    def __init__(self, text):
        super().__init__(text)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse |
                                     Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
        self.linkActivated.connect(self.open_file)

    def set_file(self, prefix, path, suffix=""):
        path = Path(path).resolve()
        url = QUrl.fromLocalFile(str(path)).toString(QUrl.ComponentFormattingOption.FullyEncoded)
        self.setText(f'{escape(prefix)}<a href="{escape(url, quote=True)}" '
                     f'style="color:#93dfdf">{escape(str(path))}</a>{escape(suffix)}')

    def open_file(self, link):
        url = QUrl(link)
        if not url.isLocalFile() or not Path(url.toLocalFile()).is_file():
            QMessageBox.warning(self, "无法打开文件", "文件不存在或无法访问。")
        elif not QDesktopServices.openUrl(url):
            QMessageBox.warning(self, "无法打开文件", "无法使用系统默认程序打开此文件。")


class ExportProgress(QProgressBar):
    def __init__(self):
        super().__init__()
        self.setRange(0, 100)
        self.setFixedWidth(180)
        self.hide()

    def update_progress(self, value):
        if value < 0:
            self.setRange(0, 0)
        else:
            self.setRange(0, 100)
            self.setValue(value)


@lru_cache(maxsize=1)
def app_icon():
    path = Path(__file__).resolve().parent / "crystal_logo.jpg"
    image = QPixmap(str(path))
    if image.isNull():
        raise RuntimeError(f"无法加载应用图标：{path}")
    return QIcon(image)


@lru_cache(maxsize=None)
def icon(name):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<path d="{_PATHS[name]}" stroke="#bce6ea" stroke-width="1.8" fill="none" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    renderer = QSvgRenderer(QByteArray(svg.encode()))
    result = QIcon()
    for size in (16, 24, 32, 48):
        image = QPixmap(size, size)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        renderer.render(painter)
        painter.end()
        result.addPixmap(image)
    return result


def apply_theme(app):
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    app.setStyleSheet("""
        QWidget { color: #e7eef6; background-color: #161c24; }
        QLabel { background: transparent; }
        QMenuBar, QMenu { background: #202936; }
        QMenuBar::item, QMenu::item { padding: 5px 12px; }
        QMenuBar::item:selected, QMenu::item:selected { background: #34516a; }
        QGroupBox { background: #202936; border: 1px solid #394758;
                    border-radius: 8px; margin-top: 10px; padding: 9px 5px 3px; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #93dfdf; }
        QPushButton, QComboBox, QLineEdit { background: #293545; border: 1px solid #435469;
                    border-radius: 5px; padding: 5px; }
        QPushButton:hover, QComboBox:hover { background: #34475a; }
        QPushButton:pressed { background: #1b5261; }
        QLineEdit:focus, QComboBox:focus, QPushButton:focus, QTableWidget:focus { border: 1px solid #75d7da; }
        QPushButton#export { background: #226371; }
        QPushButton#export:hover { background: #2a7886; }
        QAbstractItemView { background: #1b222c; alternate-background-color: #202936;
                    selection-background-color: #30556a; selection-color: white; }
        QTableWidget { border: 1px solid #394758; gridline-color: #33404e; }
        QHeaderView::section, QTableCornerButton::section { background: #293545; color: #cdd9e7;
                    padding: 4px; border: 1px solid #354354; }
        QWidget:disabled { color: #95a1ae; }
    """)
