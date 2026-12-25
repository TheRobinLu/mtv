from functools import lru_cache
from html import escape
from pathlib import Path

from PySide6.QtCore import QByteArray, QSettings, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox, QProgressBar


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
}


def open_file_dialog(parent, title, initial, file_filter, *, multiple=False):
    settings = QSettings("MTVStudio", "LyricStudio")
    previous = settings.value("last_open_directory", "", type=str)
    directory = previous if previous and Path(previous).is_dir() else initial
    picker = QFileDialog.getOpenFileNames if multiple else QFileDialog.getOpenFileName
    result = picker(parent, title, directory, file_filter)
    selected = result[0]
    if selected:
        path = selected[0] if multiple else selected
        settings.setValue("last_open_directory", str(Path(path).resolve().parent))
        settings.sync()
        if settings.status() != settings.Status.NoError:
            QMessageBox.warning(parent, "设置无法保存", "无法保存最近使用的文件夹。")
    return result


def save_file_dialog(parent, title, initial, file_filter):
    settings = QSettings("MTVStudio", "LyricStudio")
    previous = settings.value("last_open_directory", "", type=str)
    initial_name = Path(str(initial)).name if initial else ""
    if previous and Path(previous).is_dir():
        directory = str(Path(previous) / initial_name) if initial_name else previous
    else:
        directory = str(initial)
    result = QFileDialog.getSaveFileName(parent, title, directory, file_filter)
    selected = result[0]
    if selected:
        settings.setValue("last_open_directory", str(Path(selected).resolve().parent))
        settings.sync()
        if settings.status() != settings.Status.NoError:
            QMessageBox.warning(parent, "设置无法保存", "无法保存最近使用的文件夹。")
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
