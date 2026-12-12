import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageQt
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QSpinBox, QVBoxLayout)

from appearance import icon
from mtv import tool

EFFECTS = ("水波", "窗帘轻摆", "星空闪烁")
FPS, FRAMES = 12, 48


class Motion:
    def __init__(self, photo, mask, effect, strength):
        bounds = mask.getbbox()
        if not bounds:
            raise ValueError("请先涂选一个区域，或点击「全选」。")
        self.photo = photo
        self.effect = effect
        self.strength = strength / 100
        self.mask = mask.filter(ImageFilter.GaussianBlur(max(0.7, min(photo.size) / 550)))
        # Feather inside the painted region, leaving everything outside unchanged.
        self.mask = Image.composite(self.mask, Image.new("L", photo.size), mask)
        self.bounds = bounds
        x0, y0, x1, y1 = bounds
        rng = np.random.default_rng(42)
        self.stars = []
        if effect == "星空闪烁":
            ys, xs = np.nonzero(np.asarray(mask))
            count = min(len(xs), max(1, round(120 * len(xs) / (photo.width * photo.height))))
            for idx in rng.choice(len(xs), count, replace=False):
                self.stars.append((int(xs[idx]), int(ys[idx]), rng.uniform(0, math.tau),
                                   int(rng.integers(1, 4))))
        self.amplitude = min(x1 - x0, y1 - y0) * (.009 if effect == "水波" else .026) * self.strength

    def frame(self, i):
        phase = math.tau * (i % FRAMES) / FRAMES
        if self.effect == "星空闪烁":
            light = Image.new("L", self.photo.size)
            draw = ImageDraw.Draw(light)
            radius = max(1, round(min(self.photo.size) / 500))
            for x, y, angle, speed in self.stars:
                v = round(220 * self.strength * ((1 + math.cos(angle + speed * phase)) / 2) ** 2)
                draw.line((x-radius*2, y, x+radius*2, y), fill=v//3)
                draw.line((x, y-radius*2, x, y+radius*2), fill=v//3)
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=v)
            moved = Image.composite(Image.new("RGBA", self.photo.size, (255, 248, 219)), self.photo, light)
            moved.putalpha(self.photo.getchannel("A"))
        else:
            x0, y0, x1, y1 = self.bounds
            def offset(y):
                t = (y-y0) / (y1-y0)
                if self.effect == "水波":
                    return self.amplitude * math.sin(phase + math.tau * 5*t)
                return self.amplitude * t*t * math.sin(phase - 2*t)
            mesh = []
            step = max(1, (y1-y0)//80)
            for top in range(y0, y1, step):
                bottom = min(top+step, y1)
                a, b = offset(top), offset(bottom)
                mesh.append(((x0, top, x1, bottom),
                             (x0+a, top, x0+b, bottom, x1+b, bottom, x1+a, top)))
            # Keep the original edge where displaced pixels fall outside the image.
            moved = self.photo.transform(self.photo.size, Image.Transform.MESH, mesh, Image.Resampling.BILINEAR)
            moved = Image.composite(moved, self.photo, moved.getchannel("A"))
        return Image.composite(moved, self.photo, self.mask)


def export_webp(motion, path):
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        result = Path(tmp) / "motion.webp"
        with tempfile.TemporaryFile() as log:
            args = [tool("ffmpeg"), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                    "-s", f"{motion.photo.width}x{motion.photo.height}", "-r", str(FPS), "-i", "-",
                    "-c:v", "libwebp_anim", "-lossless", "1", "-loop", "0", str(result)]
            with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log) as proc:
                try:
                    for i in range(FRAMES):
                        proc.stdin.write(motion.frame(i).tobytes())
                except BrokenPipeError:
                    if proc.wait() == 0:
                        raise
                finally:
                    proc.stdin.close()
                if proc.wait():
                    log.seek(0)
                    raise ValueError("WebP 编码失败：" + log.read().decode(errors="replace"))
        with Image.open(result) as check:
            if not check.is_animated:
                raise ValueError("所选区域没有产生可见变化，请选择有纹理的区域或更换特效。")
        os.replace(result, path)
    return str(path)


class Canvas(QLabel):
    def __init__(self):
        super().__init__("打开照片后，在要动的地方涂抹")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.photo = None
        self.last = None
        self.editing = True
        self.radius = 18
        self.erase = False

    def load(self, photo):
        self.photo = photo.copy()
        self.photo.thumbnail((680, 420), Image.Resampling.LANCZOS)
        self.mask = Image.new("L", self.photo.size)
        self.setFixedSize(*self.photo.size)
        self.overlay()

    def show_image(self, image):
        self.setPixmap(QPixmap.fromImage(ImageQt.ImageQt(image)))

    def overlay(self):
        tint = Image.new("RGBA", self.photo.size, (37, 220, 198))
        self.show_image(Image.composite(tint, self.photo, self.mask.point(lambda v: v//3)))

    def paint_at(self, event):
        x, y = event.position().toPoint().toTuple()
        r = self.radius
        draw = ImageDraw.Draw(self.mask)
        ink = 0 if self.erase else 255
        if self.last:
            draw.line([self.last, (x, y)], fill=ink, width=2*r)
        draw.ellipse((x-r, y-r, x+r, y+r), fill=ink)
        self.last = x, y
        self.overlay()

    def mousePressEvent(self, event):
        if self.photo and self.editing and event.button() == Qt.MouseButton.LeftButton:
            self.last = None
            self.paint_at(event)

    def mouseMoveEvent(self, event):
        if self.last and self.editing and event.buttons() & Qt.MouseButton.LeftButton:
            self.paint_at(event)

    def mouseReleaseEvent(self, event):
        self.last = None


class MotionDialog(QDialog):
    def __init__(self, job_type, parent=None):
        super().__init__(parent)
        self.job_type, self.job = job_type, None
        self.source = None
        self.setWindowTitle("图片动效素材工坊")
        self.setWindowIcon(icon("motion"))
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        layout.addLayout(top)
        load = QPushButton(icon("open"), "打开图片")
        load.clicked.connect(self.open_photo)
        top.addWidget(load)
        self.effect = QComboBox()
        self.effect.addItems(EFFECTS)
        top.addWidget(self.effect)
        self.strength = QSpinBox()
        self.strength.setRange(1, 100)
        self.strength.setValue(70)
        self.strength.setSuffix("%")
        top.addWidget(QLabel("强度"))
        top.addWidget(self.strength)
        self.canvas = Canvas()
        layout.addWidget(self.canvas, 1, Qt.AlignmentFlag.AlignCenter)
        edit = QHBoxLayout()
        layout.addLayout(edit)
        edit.addWidget(QLabel("笔刷半径"))
        radius = QSpinBox()
        radius.setRange(2, 100)
        radius.setValue(self.canvas.radius)
        radius.valueChanged.connect(lambda n: setattr(self.canvas, "radius", n))
        edit.addWidget(radius)
        erase = QCheckBox("擦除")
        erase.toggled.connect(lambda on: setattr(self.canvas, "erase", on))
        edit.addWidget(erase)
        for label, fn in [("全选", lambda: self.fill_mask(255)), ("清空", lambda: self.fill_mask(0)),
                          ("预览 / 停止", self.preview), ("导出 WebP", self.export)]:
            button = QPushButton(label)
            button.clicked.connect(fn)
            edit.addWidget(button)
        self.status = QLabel("静态图片 → 涂选区域 → 预览 → 导出 4 秒循环 WebP（最长边 1280 像素）")
        layout.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.effect.currentIndexChanged.connect(self.stop_preview)
        self.strength.valueChanged.connect(self.stop_preview)

    def open_photo(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开静态图片", "", "图片 (*.jpg *.jpeg *.png *.webp)")
        if not path:
            return
        try:
            with Image.open(path) as im:
                if getattr(im, "is_animated", False):
                    raise ValueError("请选择静态图片。已有动图可直接在工作室中使用。")
                photo = ImageOps.exif_transpose(im).convert("RGBA")
                photo.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            return self.error(exc)
        self.stop_preview()
        self.source = Path(path)
        self.photo = photo
        self.canvas.load(photo)
        self.status.setText(f"{self.source.name}　请涂选效果区域，青色表示已选。")

    def fill_mask(self, value):
        if self.source:
            self.stop_preview()
            self.canvas.mask.paste(value, (0, 0, *self.canvas.photo.size))
            self.canvas.overlay()

    def error(self, msg):
        self.status.setText("操作未完成")
        QMessageBox.warning(self, "图片动效", str(msg))

    def stop_preview(self):
        self.timer.stop()
        self.canvas.editing = True
        if self.source:
            self.canvas.overlay()

    def motion(self):
        if not self.source:
            raise ValueError("请先打开一张静态图片。")
        return Motion(self.photo, self.canvas.mask.resize(self.photo.size, Image.Resampling.NEAREST),
                      self.effect.currentText(), self.strength.value())

    def preview(self):
        if self.timer.isActive():
            return self.stop_preview()
        try:
            self.animation = self.motion()
        except ValueError as exc:
            return self.error(exc)
        self.index = 0
        self.canvas.editing = False
        self.tick()
        self.timer.start(round(1000/FPS))

    def tick(self):
        self.canvas.show_image(self.animation.frame(self.index).resize(self.canvas.photo.size, Image.Resampling.BILINEAR))
        self.index = (self.index+1) % FRAMES

    def export(self):
        try:
            animation = self.motion()
        except ValueError as exc:
            return self.error(exc)
        self.stop_preview()
        default = self.source.with_name(f"{self.source.stem}-{self.effect.currentText()}.webp")
        name, _ = QFileDialog.getSaveFileName(self, "导出循环动图", str(default), "WebP (*.webp)")
        if not name:
            return
        if Path(name).resolve() == self.source.resolve():
            return self.error("请选择不同于原图的输出文件。")
        self.status.setText("正在导出循环动图…")
        self.setEnabled(False)
        self.job = self.job_type(lambda: export_webp(animation, name))
        self.job.result.connect(lambda p: self.status.setText(f"已导出：{p}"))
        self.job.error.connect(self.error)
        self.job.finished.connect(lambda: self.setEnabled(True))
        self.job.start()

    def reject(self):
        if not self.job or not self.job.isRunning():
            self.timer.stop()
            super().reject()
