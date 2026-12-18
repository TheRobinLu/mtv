import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, ImageQt
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QScrollArea, QSpinBox, QVBoxLayout)

from appearance import StatusLabel, app_icon, icon
from mtv import tool

EFFECTS = ("水波微漾", "窗帘轻摆", "星空闪烁", "细雨朦朦", "烟汽扰动", "长发飘逸", "枝叶摇曳")
FPS, FRAMES = 12, 48


def motion_device(prefer_gpu=True):
    if not prefer_gpu:
        return "cpu", "CPU（手动选择）"
    try:
        import torch
    except ImportError:
        return "cpu", "CPU（未安装 CUDA 版 PyTorch）"
    if not torch.cuda.is_available():
        return "cpu", "CPU（CUDA 不可用，请检查驱动和 PyTorch）"
    return "cuda:0", f"GPU：{torch.cuda.get_device_name(0)}"


class Motion:
    def __init__(self, photo, mask, effect, strength, *, device="cpu"):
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
        self.large_stars = []
        self.raindrops = []
        if effect == "星空闪烁":
            ys, xs = np.nonzero(np.asarray(mask))
            count = min(len(xs), max(1, round(120 * len(xs) / (photo.width * photo.height))))
            for idx in rng.choice(len(xs), count, replace=False):
                self.stars.append((int(xs[idx]), int(ys[idx]), rng.uniform(0, math.tau),
                                   int(rng.integers(1, 4))))
            count = min(len(xs), max(1, round(5 * len(xs) / (photo.width * photo.height))))
            for idx in rng.choice(len(xs), count, replace=False):
                self.large_stars.append((int(xs[idx]), int(ys[idx]), rng.uniform(0, math.tau),
                                         int(rng.integers(1, 4)), rng.uniform(0.8, 1.3)))
        elif effect == "细雨朦朦":
            ys, xs = np.nonzero(np.asarray(mask))
            count = min(6000, max(1, round(len(xs) * 0.003)))
            for idx in rng.choice(len(xs), count, replace=True):
                self.raindrops.append((int(xs[idx]), int(ys[idx]),
                                       max(2, round(photo.height * rng.uniform(0.006, 0.018))),
                                       max(1, round(photo.height * rng.uniform(0.3, 1.2))),
                                       round(rng.uniform(45, 105) * self.strength)))
        self.amplitude = min(x1 - x0, y1 - y0) * (.009 if effect == "水波微漾" else .026) * self.strength
        self.device = device
        self.gpu = None
        if device != "cpu":
            from motion_gpu import CudaMotion
            self.gpu = CudaMotion(self, device)

    def frame(self, i, photo=None):
        photo = self.photo if photo is None else photo
        phase = math.tau * (i % FRAMES) / FRAMES
        if self.gpu and self.effect in ("细雨朦朦", "星空闪烁"):
            return self.gpu.overlay(photo, i, FRAMES)
        if self.effect == "细雨朦朦":
            rain = Image.new("RGBA", photo.size)
            draw = ImageDraw.Draw(rain)
            for x, y, length, travel, opacity in self.raindrops:
                top = (y + round(travel * (i % FRAMES) / FRAMES)) % photo.height
                bottom = top + length - 1
                color = (210, 225, 255, opacity)
                if bottom < photo.height:
                    draw.line((x, top, x, bottom), fill=color)
                else:
                    draw.line((x, top, x, photo.height - 1), fill=color)
                    draw.line((x, 0, x, bottom % photo.height), fill=color)
            moved = Image.alpha_composite(photo, rain)
            moved.putalpha(photo.getchannel("A"))
        elif self.effect == "星空闪烁":
            light = Image.new("L", photo.size)
            draw = ImageDraw.Draw(light)
            radius = max(1, round(min(photo.size) / 500))
            def brightness(angle, speed):
                intensity = self.strength * ((1 + math.cos(angle + speed * phase)) / 2) ** 2
                return round(255 * (1 - (1 - intensity) ** 2))
            for x, y, angle, speed in self.stars:
                v = brightness(angle, speed)
                draw.line((x-radius*2, y, x+radius*2, y), fill=v//3)
                draw.line((x, y-radius*2, x, y+radius*2), fill=v//3)
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=v)
            rays = Image.new("L", photo.size)
            glow = Image.new("L", photo.size)
            ray_draw, glow_draw = ImageDraw.Draw(rays), ImageDraw.Draw(glow)
            ray_length = max(5, round(min(photo.size) / 50))
            for x, y, angle, speed, size in self.large_stars:
                v = brightness(angle, speed)
                length = max(3, round(ray_length * size))
                core = max(1, round(length / 6))
                glow_draw.ellipse((x-core*2, y-core*2, x+core*2, y+core*2), fill=v//2)
                ray_draw.polygon(((x, y-length), (x+core, y-core), (x+length, y),
                                  (x+core, y+core), (x, y+length), (x-core, y+core),
                                  (x-length, y), (x-core, y-core)), fill=v*2//3)
                ray_draw.ellipse((x-core, y-core, x+core, y+core), fill=v)
            light = ImageChops.lighter(light, glow.filter(ImageFilter.GaussianBlur(max(1, ray_length / 5))))
            light = ImageChops.lighter(light, rays)
            moved = Image.composite(Image.new("RGBA", photo.size, (255, 255, 255)), photo, light)
            moved.putalpha(photo.getchannel("A"))
        elif self.effect in ("烟汽扰动", "长发飘逸", "枝叶摇曳"):
            x0, y0, x1, y1 = self.bounds
            width, height = x1 - x0, y1 - y0
            amplitude = min(width, height) * 0.045 * self.strength

            def point(x, y):
                u, t = (x - x0) / width, (y - y0) / height
                if self.effect == "烟汽扰动":
                    dx = amplitude * (0.65 * math.sin(phase + math.tau * 2 * t + 2 * u)
                                      + 0.35 * math.sin(2 * phase + math.tau * t + 4 * u))
                    dy = amplitude * 0.35 * math.sin(phase + math.tau * t + 3 * u)
                elif self.effect == "长发飘逸":
                    sway = t ** 1.5
                    dx = amplitude * sway * (0.75 * math.sin(phase - 2 * t + 2 * u)
                                             + 0.25 * math.sin(2 * phase + math.tau * u - t))
                    dy = amplitude * 0.15 * sway * math.sin(phase + math.tau * u)
                else:
                    sway = (1 - t) ** 1.5
                    dx = amplitude * sway * (0.75 * math.sin(phase + 2 * u + 2 * t)
                                             + 0.25 * math.sin(2 * phase + math.tau * u))
                    dy = amplitude * 0.2 * sway * math.sin(phase + math.tau * u + t)
                return x + dx, y + dy

            mesh = []
            xstep, ystep = max(1, width // 24), max(1, height // 40)
            for top in range(y0, y1, ystep):
                bottom = min(top + ystep, y1)
                for left in range(x0, x1, xstep):
                    right = min(left + xstep, x1)
                    mesh.append(((left, top, right, bottom),
                                 (*point(left, top), *point(left, bottom),
                                  *point(right, bottom), *point(right, top))))
            if self.gpu:
                return self.gpu.warp(photo, mesh)
            moved = photo.transform(photo.size, Image.Transform.MESH, mesh, Image.Resampling.BILINEAR)
            moved = Image.composite(moved, photo, moved.getchannel("A"))
        else:
            x0, y0, x1, y1 = self.bounds
            def offset(y):
                t = (y-y0) / (y1-y0)
                if self.effect == "水波微漾":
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
            if self.gpu:
                return self.gpu.warp(photo, mesh)
            moved = photo.transform(photo.size, Image.Transform.MESH, mesh, Image.Resampling.BILINEAR)
            moved = Image.composite(moved, photo, moved.getchannel("A"))
        return Image.composite(moved, photo, self.mask)


class AnimatedSource:
    def __init__(self, path, size):
        self.path = Path(path)
        self.size = size
        self.durations = []
        with Image.open(self.path) as image:
            if image.format != "WEBP" or not image.is_animated:
                raise ValueError("请选择动态 WebP 图片。")
            self.loop = image.info.get("loop", 0)
            for index in range(image.n_frames):
                image.seek(index)
                image.load()
                duration = image.info.get("duration")
                if not isinstance(duration, int) or duration <= 0:
                    raise ValueError("动态 WebP 包含无效的帧时长。")
                self.durations.append(duration)
        self.duration = sum(self.durations)
        self.cycles = max(1, round(self.duration / (FRAMES * 1000 / FPS)))

    def frames(self, motion):
        elapsed = 0
        with Image.open(self.path) as image:
            if image.format != "WEBP" or image.n_frames != len(self.durations):
                raise ValueError("源 WebP 已更改，请重新打开。")
            for index, duration in enumerate(self.durations):
                image.seek(index)
                image.load()
                if image.info.get("duration") != duration:
                    raise ValueError("源 WebP 已更改，请重新打开。")
                photo = ImageOps.exif_transpose(image).convert("RGBA")
                if photo.size != self.size:
                    photo = photo.resize(self.size, Image.Resampling.LANCZOS)
                steps = max(1, math.ceil(duration * FPS / 1000))
                for step in range(steps):
                    start = round(step * duration / steps)
                    end = round((step + 1) * duration / steps)
                    phase = FRAMES * self.cycles * (elapsed + start) / self.duration
                    yield motion.frame(phase, photo), end - start
                elapsed += duration


def export_animated_webp(motion, source, path):
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        result = Path(tmp) / "motion.webp"
        frames, durations = [], []
        for frame, duration in source.frames(motion):
            frames.append(frame)
            durations.append(duration)
        frames[0].save(result, format="WEBP", save_all=True, append_images=frames[1:],
                       duration=durations, loop=source.loop, lossless=True)
        with Image.open(result) as check:
            if not check.is_animated:
                raise ValueError("所选区域没有产生可见变化，请选择有纹理的区域或更换特效。")
        os.replace(result, path)
    return str(path)


def export_webp(motion, path):
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        result = Path(tmp) / "motion.webp"
        encode_raw(motion, result, ["-c:v", "libwebp_anim", "-lossless", "1", "-loop", "0"])
        with Image.open(result) as check:
            if not check.is_animated:
                raise ValueError("所选区域没有产生可见变化，请选择有纹理的区域或更换特效。")
        os.replace(result, path)
    return str(path)


def encode_raw(motion, path, options):
    with tempfile.TemporaryFile() as log:
        args = [tool("ffmpeg"), "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                "-s", f"{motion.photo.width}x{motion.photo.height}", "-r", str(FPS), "-i", "-",
                *options, str(path)]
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
                raise ValueError(f"动图编码失败（退出码 {proc.returncode}）：" +
                                 log.read().decode(errors="replace"))


def mp4_encoder(device):
    if device != "cpu":
        encoders = subprocess.check_output([tool("ffmpeg"), "-v", "error", "-encoders"], text=True)
        if "h264_nvenc" in encoders:
            return "h264_nvenc", "MP4 编码：NVIDIA NVENC"
        return "libx264", "MP4 编码：CPU（FFmpeg 未提供 NVENC）"
    return "libx264", "MP4 编码：CPU"


def export_mp4(motion, path, *, source=None, encoder="libx264"):
    path = Path(path)
    options = ["-c:v", encoder]
    if encoder == "h264_nvenc":
        options += ["-gpu", motion.device.split(":")[-1], "-preset", "p4", "-cq", "20"]
    else:
        options += ["-preset", "veryfast", "-crf", "20"]
    # H.264 requires even dimensions; MP4 has no alpha, so transparency is flattened to black.
    options += ["-vf", "format=gbrap,premultiply=inplace=1,format=rgb24,"
                "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
                "-movflags", "+faststart"]
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        folder = Path(tmp)
        result = folder / "motion.mp4"
        if source is None:
            encode_raw(motion, result, options)
        else:
            entries = []
            for index, (frame, milliseconds) in enumerate(source.frames(motion)):
                name = f"frame{index}.png"
                frame.save(folder / name)
                entries.extend([f"file '{name}'", "option framerate 1000", f"duration {milliseconds / 1000:.3f}"])
            # A 1 ms terminal frame preserves the final hold in the VFR output.
            entries[-1] = f"duration {(milliseconds - 1) / 1000:.3f}"
            entries.extend([f"file '{name}'", "option framerate 1000"])
            (folder / "frames.txt").write_text("\n".join(entries) + "\n", encoding="ascii")
            run = subprocess.run(
                [tool("ffmpeg"), "-nostdin", "-v", "error", "-f", "concat", "-safe", "0",
                 "-i", "frames.txt", "-t", f"{source.duration / 1000:.3f}", "-fps_mode", "vfr",
                 "-enc_time_base", "1:1000", "-video_track_timescale", "1000", "-bf", "0",
                 *options, str(result)], cwd=folder, capture_output=True, text=True)
            if run.returncode:
                raise ValueError(f"MP4 编码失败（退出码 {run.returncode}）：{run.stderr}")
        os.replace(result, path)
    return str(path)


class Canvas(QLabel):
    def __init__(self):
        super().__init__("打开照片后，在要动的地方涂抹")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setScaledContents(True)
        self.photo = None
        self.last = None
        self.editing = True
        self.radius = 18
        self.erase = False
        self.zoom = 100

    def load(self, photo):
        self.photo = photo.copy()
        self.fit_scale = min(1, 680 / photo.width, 420 / photo.height)
        self.mask = Image.new("L", self.photo.size)
        self.set_zoom(self.zoom)
        self.overlay()

    def set_zoom(self, value):
        self.zoom = value
        if self.photo:
            scale = self.fit_scale * value / 100
            self.setFixedSize(max(1, round(self.photo.width * scale)),
                              max(1, round(self.photo.height * scale)))

    def show_image(self, image):
        self.setPixmap(QPixmap.fromImage(ImageQt.ImageQt(image)))

    def overlay(self):
        tint = Image.new("RGBA", self.photo.size, (37, 220, 198))
        self.show_image(Image.composite(tint, self.photo, self.mask.point(lambda v: v//3)))

    def paint_at(self, event):
        x = int(event.position().x() * self.photo.width / self.width())
        y = int(event.position().y() * self.photo.height / self.height())
        r = max(1, round(self.radius * self.photo.width / self.width()))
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
        self.animated_source = None
        self.preview_frames = None
        self.setWindowTitle("图片动效素材工坊")
        self.setWindowIcon(app_icon())
        self.resize(880, 650)
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        layout.addLayout(top)
        load = QPushButton(icon("open"), "打开图片")
        load.clicked.connect(self.open_photo)
        top.addWidget(load)
        self.effect = QComboBox()
        self.effect.addItems(EFFECTS)
        self.effect.setToolTip("细雨：涂选雨幕区域；烟汽：涂选烟雾区域；长发：从发根向下涂选；枝叶：从枝干向上涂选。")
        top.addWidget(self.effect)
        self.strength = QSpinBox()
        self.strength.setRange(1, 100)
        self.strength.setValue(70)
        self.strength.setSuffix("%")
        top.addWidget(QLabel("强度"))
        top.addWidget(self.strength)
        self.canvas = Canvas()
        top.addWidget(QLabel("缩放"))
        zoom_out = QPushButton("-")
        zoom_out.setFixedWidth(32)
        zoom_out.setToolTip("缩小视图")
        top.addWidget(zoom_out)
        self.zoom = QSpinBox()
        self.zoom.setRange(25, 800)
        self.zoom.setSingleStep(25)
        self.zoom.setValue(100)
        self.zoom.setSuffix("%")
        self.zoom.setToolTip("100% 为适合窗口的初始视图")
        self.zoom.valueChanged.connect(self.set_zoom)
        top.addWidget(self.zoom)
        zoom_in = QPushButton("+")
        zoom_in.setFixedWidth(32)
        zoom_in.setToolTip("放大视图")
        top.addWidget(zoom_in)
        zoom_out.clicked.connect(self.zoom.stepDown)
        zoom_in.clicked.connect(self.zoom.stepUp)
        devices = QHBoxLayout()
        layout.addLayout(devices)
        self.prefer_gpu = QCheckBox("优先使用 NVIDIA 独显（动图 / MP4）")
        self.prefer_gpu.setChecked(True)
        self.prefer_gpu.setToolTip("静图生成动图、已有动图叠加特效和 MP4 均优先使用 CUDA 计算；"
                                   "仅 WebP 压缩编码仍使用 CPU，MP4 优先使用 NVENC。")
        devices.addWidget(self.prefer_gpu)
        self.device_info = QLabel("渲染设备：预览或导出时检测；WebP 编码：CPU")
        devices.addWidget(self.device_info, 1)
        self.scroll = QScrollArea()
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.setWidget(self.canvas)
        layout.addWidget(self.scroll, 1)
        edit = QHBoxLayout()
        layout.addLayout(edit)
        edit.addWidget(QLabel("笔刷半径"))
        radius = QSpinBox()
        radius.setRange(2, 100)
        radius.setValue(self.canvas.radius)
        radius.setToolTip("缩放视图时保持屏幕上的笔刷大小")
        radius.valueChanged.connect(lambda n: setattr(self.canvas, "radius", n))
        edit.addWidget(radius)
        erase = QCheckBox("擦除")
        erase.toggled.connect(lambda on: setattr(self.canvas, "erase", on))
        edit.addWidget(erase)
        for label, fn in [("全选", lambda: self.fill_mask(255)), ("清空", lambda: self.fill_mask(0)),
                          ("预览 / 停止", self.preview), ("导出 WebP", self.export),
                          ("导出 MP4", lambda: self.export(format="mp4"))]:
            button = QPushButton(label)
            button.clicked.connect(fn)
            edit.addWidget(button)
        self.status = StatusLabel("涂选区域 → 预览 → 导出 WebP：静图 4 秒，动图保留原时长（最长边 1280 像素）")
        layout.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.effect.currentIndexChanged.connect(self.stop_preview)
        self.strength.valueChanged.connect(self.stop_preview)
        self.prefer_gpu.toggled.connect(self.reset_device)

    def reset_device(self):
        self.stop_preview()
        self.device_info.setText("渲染设备：预览或导出时检测；WebP 编码：CPU")

    def set_zoom(self, value):
        if not self.canvas.photo:
            self.canvas.set_zoom(value)
            return
        bars = (self.scroll.horizontalScrollBar(), self.scroll.verticalScrollBar())
        viewport = self.scroll.viewport()
        dimensions = ((self.canvas.width(), viewport.width()), (self.canvas.height(), viewport.height()))
        centers = [(bar.value() + area / 2 - max(0, (area - size) / 2)) / size
                   for bar, (size, area) in zip(bars, dimensions)]
        self.canvas.set_zoom(value)
        dimensions = ((self.canvas.width(), viewport.width()), (self.canvas.height(), viewport.height()))
        for bar, center, (size, area) in zip(bars, centers, dimensions):
            bar.setValue(round(center * size + max(0, (area - size) / 2) - area / 2))

    def open_photo(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开图片", "", "图片 (*.jpg *.jpeg *.png *.webp)")
        if not path:
            return
        try:
            with Image.open(path) as im:
                animated = getattr(im, "is_animated", False)
                if animated and im.format != "WEBP":
                    raise ValueError("仅支持动态 WebP 图片。")
                photo = ImageOps.exif_transpose(im).convert("RGBA")
                photo.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            animated_source = AnimatedSource(path, photo.size) if animated else None
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            return self.error(exc)
        self.stop_preview()
        self.source = Path(path)
        self.animated_source = animated_source
        self.photo = photo
        self.canvas.load(photo)
        self.status.set_file("", self.source, "　请涂选效果区域，青色表示已选。")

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
        if self.preview_frames is not None:
            self.preview_frames.close()
            self.preview_frames = None
        self.canvas.editing = True
        if self.source:
            self.canvas.overlay()

    def motion(self):
        if not self.source:
            raise ValueError("请先打开一张图片。")
        device, label = motion_device(self.prefer_gpu.isChecked())
        self.device_info.setText(f"{label}；WebP 编码：CPU")
        return Motion(self.photo, self.canvas.mask.resize(self.photo.size, Image.Resampling.NEAREST),
                      self.effect.currentText(), self.strength.value(), device=device)

    def preview(self):
        if self.timer.isActive():
            return self.stop_preview()
        try:
            self.animation = self.motion()
        except (ValueError, RuntimeError, OSError) as exc:
            return self.error(exc)
        self.index = 0
        if self.animated_source:
            self.preview_frames = self.animated_source.frames(self.animation)
        self.canvas.editing = False
        self.tick()

    def tick(self):
        try:
            if self.animated_source:
                try:
                    frame, duration = next(self.preview_frames)
                except StopIteration:
                    self.preview_frames = self.animated_source.frames(self.animation)
                    frame, duration = next(self.preview_frames)
            else:
                frame, duration = self.animation.frame(self.index), round(1000/FPS)
                self.index = (self.index+1) % FRAMES
            self.canvas.show_image(frame)
            self.timer.start(duration)
        except (OSError, ValueError, RuntimeError) as exc:
            self.stop_preview()
            self.error(exc)

    def export(self, *, format="webp"):
        try:
            animation = self.motion()
            if format == "mp4":
                encoder, label = mp4_encoder(animation.device)
                self.device_info.setText(self.device_info.text().split("；")[0] + "；" + label)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            return self.error(exc)
        self.stop_preview()
        default = self.source.with_name(f"{self.source.stem}-{self.effect.currentText()}.{format}")
        file_filter = "MP4 (*.mp4)" if format == "mp4" else "WebP (*.webp)"
        name, _ = QFileDialog.getSaveFileName(self, "导出微动素材", str(default), file_filter)
        if not name:
            return
        if Path(name).resolve() == self.source.resolve():
            return self.error("请选择不同于原图的输出文件。")
        self.status.setText("正在导出微动素材…")
        self.setEnabled(False)
        if format == "mp4":
            self.job = self.job_type(lambda: export_mp4(animation, name, source=self.animated_source, encoder=encoder))
        elif self.animated_source:
            self.job = self.job_type(lambda: export_animated_webp(animation, self.animated_source, name))
        else:
            self.job = self.job_type(lambda: export_webp(animation, name))
        self.job.result.connect(lambda p: self.status.set_file("已导出：", p))
        self.job.error.connect(self.error)
        self.job.finished.connect(lambda: self.setEnabled(True))
        self.job.start()

    def reject(self):
        if not self.job or not self.job.isRunning():
            self.stop_preview()
            super().reject()
