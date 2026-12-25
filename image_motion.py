import json
import math
import os
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, ImageQt
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QScrollArea, QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from appearance import ExportProgress, StatusLabel, app_icon, icon, open_file_dialog, save_file_dialog
from mtv import tool

EFFECTS = ("水波微漾", "窗帘轻摆", "星空闪烁", "细雨朦朦", "烟汽扰动", "长发飘逸", "枝叶摇曳")
PAN_EFFECT = "运镜"
FPS, FRAMES = 12, 48
PAN_MIN_FRAMES, PAN_MAX_FRAMES, PAN_FPS = 3, 4000, 24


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
    frame_count = FRAMES
    fps = FPS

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


@dataclass(frozen=True)
class PanFrame:
    x: float
    y: float
    height: float


class PanMotion:
    fps = PAN_FPS

    def __init__(self, photo, start, end, frame_count, *, round_trip=True):
        if photo.width <= photo.height:
            raise ValueError("左右运镜需要横屏图片。")
        if type(frame_count) is not int or not PAN_MIN_FRAMES <= frame_count <= PAN_MAX_FRAMES:
            raise ValueError(f"运镜时长必须为 {PAN_MIN_FRAMES} 至 {PAN_MAX_FRAMES} 帧。")
        self.source = photo
        self.width = max(1, round(photo.height * 9 / 16))
        for frame in (start, end):
            if not isinstance(frame, PanFrame) or not (
                0 < frame.height <= 1 and 0 <= frame.y and frame.y + frame.height <= 1 + 1e-9
                and 0 <= frame.x <= 1
            ):
                raise ValueError("运镜画框必须位于图片内。")
        if start == end:
            raise ValueError("运镜起点和终点不能相同。")
        self.start, self.end = start, end
        self.round_trip = round_trip
        self.frame_count = frame_count
        self.device = "cpu"
        self.photo = self.frame(0)

    def frame(self, i):
        i %= self.frame_count
        if self.round_trip:
            midpoint = self.frame_count // 2
            progress = i / midpoint if i <= midpoint else (self.frame_count - 1 - i) / (self.frame_count - 1 - midpoint)
        else:
            progress = i / (self.frame_count - 1)
        progress = progress * progress * (3 - 2 * progress)
        start_left = self.start.x * (self.source.width - self.start.height * self.source.height * 9 / 16)
        end_left = self.end.x * (self.source.width - self.end.height * self.source.height * 9 / 16)
        y = self.start.y + (self.end.y - self.start.y) * progress
        height = (self.start.height + (self.end.height - self.start.height) * progress) * self.source.height
        left, top = start_left + (end_left - start_left) * progress, y * self.source.height
        return self.source.resize((self.width, self.source.height), Image.Resampling.LANCZOS,
                                  box=(left, top, min(self.source.width, left + height * 9 / 16),
                                       min(self.source.height, top + height)))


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


class VideoSource:
    def __init__(self, path):
        self.path = Path(path)
        stat = self.path.stat()
        self.signature = (stat.st_size, stat.st_mtime_ns)
        probe = subprocess.run(
            [tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=duration", "-of", "json", str(self.path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        if probe.returncode:
            raise ValueError(f"无法读取 MP4：{probe.stderr.strip()}")
        streams = json.loads(probe.stdout).get("streams", [])
        if not streams:
            raise ValueError("MP4 不包含视频轨道。")
        try:
            seconds = float(streams[0]["duration"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("无法确定 MP4 视频时长。") from exc
        if not math.isfinite(seconds) or seconds <= 0 or round(seconds * 1000) < 1:
            raise ValueError("MP4 视频时长无效。")
        self.duration = round(seconds * 1000)
        self.cycles = max(1, round(self.duration / (FRAMES * 1000 / FPS)))
        self.loop = 0
        first = subprocess.run(
            [tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(self.path),
             "-map", "0:v:0", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png",
             "-threads", "1", "pipe:1"],
            capture_output=True)
        if first.returncode or not first.stdout:
            raise ValueError(f"无法解码 MP4 首帧：{first.stderr.decode(errors='replace').strip()}")
        with Image.open(BytesIO(first.stdout)) as image:
            self.photo = image.convert("RGBA")
        self.source_size = self.photo.size
        self.photo.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        self.size = self.photo.size

    def frames(self, motion):
        stat = self.path.stat()
        if (stat.st_size, stat.st_mtime_ns) != self.signature:
            raise ValueError("源 MP4 已更改，请重新打开。")
        probe = [tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_frames",
                 "-show_entries", "frame=best_effort_timestamp_time", "-of", "default=noprint_wrappers=1",
                 str(self.path)]
        decode = [tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(self.path), "-map", "0:v:0",
                  "-an", "-sn", "-dn", "-vf", f"scale={self.size[0]}:{self.size[1]}",
                  "-fps_mode", "passthrough", "-c:v", "rawvideo", "-pix_fmt", "rgba",
                  "-threads", "1", "-f", "rawvideo", "pipe:1"]
        with tempfile.TemporaryFile() as probe_log, tempfile.TemporaryFile() as decode_log:
            timing = subprocess.Popen(probe, stdout=subprocess.PIPE, stderr=probe_log,
                                      text=True, encoding="utf-8", errors="replace")
            decoder = None
            try:
                decoder = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=decode_log)
                def timestamps():
                    for line in timing.stdout:
                        if line.startswith("best_effort_timestamp_time="):
                            try:
                                value = float(line.partition("=")[2])
                            except ValueError as exc:
                                raise ValueError("MP4 包含无效的帧时间。") from exc
                            if not math.isfinite(value):
                                raise ValueError("MP4 包含无效的帧时间。")
                            yield value
                    if timing.wait():
                        probe_log.seek(0)
                        raise ValueError("读取 MP4 帧时间失败：" + probe_log.read().decode(errors="replace").strip())
                times = iter(timestamps())
                try:
                    first = next(times)
                except StopIteration as exc:
                    raise ValueError("MP4 不包含可解码的视频帧。") from exc
                elapsed = 0
                while True:
                    following = next(times, None)
                    end = self.duration if following is None else round((following - first) * 1000)
                    if end <= elapsed or end > self.duration:
                        raise ValueError("MP4 帧时间无效或精度低于 1 毫秒。")
                    data = decoder.stdout.read(self.size[0] * self.size[1] * 4)
                    if len(data) != self.size[0] * self.size[1] * 4:
                        decoder.wait()
                        decode_log.seek(0)
                        raise ValueError("解码 MP4 帧失败：" + decode_log.read().decode(errors="replace").strip())
                    photo = Image.frombytes("RGBA", self.size, data)
                    phase = FRAMES * self.cycles * elapsed / self.duration
                    yield motion.frame(phase, photo), end - elapsed
                    elapsed = end
                    if following is None:
                        break
                if decoder.stdout.read(1):
                    raise ValueError("MP4 帧数量与时间信息不一致。")
                if decoder.wait():
                    decode_log.seek(0)
                    raise ValueError("解码 MP4 失败：" + decode_log.read().decode(errors="replace").strip())
            finally:
                for process in (timing, decoder):
                    if process and process.poll() is None:
                        process.terminate()
                for process in (timing, decoder):
                    if process:
                        process.stdout.close()
                        process.wait()


def export_animated_webp(motion, source, path, *, progress=None):
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        result = Path(tmp) / "motion.webp"
        frames, durations = [], []
        elapsed, last = 0, -1
        if progress:
            progress(0)
        for frame, duration in source.frames(motion):
            frames.append(frame)
            durations.append(duration)
            elapsed += duration
            value = min(80, int(80 * elapsed / source.duration))
            if progress and value != last:
                progress(value)
                last = value
        if progress:
            progress(-1)
        frames[0].save(result, format="WEBP", save_all=True, append_images=frames[1:],
                       duration=durations, loop=source.loop, lossless=True)
        with Image.open(result) as check:
            if not check.is_animated:
                raise ValueError("所选区域没有产生可见变化，请选择有纹理的区域或更换特效。")
        os.replace(result, path)
    if progress:
        progress(100)
    return str(path)


def export_webp(motion, path, *, progress=None):
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        result = Path(tmp) / "motion.webp"
        encode_raw(motion, result, ["-c:v", "libwebp_anim", "-lossless", "1", "-loop", "0"], progress=progress)
        with Image.open(result) as check:
            if not check.is_animated:
                raise ValueError("所选区域没有产生可见变化，请选择有纹理的区域或更换特效。")
        os.replace(result, path)
    if progress:
        progress(100)
    return str(path)


def frame_workers(motion):
    frame_bytes = motion.photo.width * motion.photo.height * 4
    return min(4, os.cpu_count() or 1, max(1, 64 * 1024 * 1024 // frame_bytes))


def export_frames(motion, *, parallel=False):
    if not parallel or motion.device != "cpu":
        for i in range(motion.frame_count):
            yield motion.frame(i)
        return
    workers = min(motion.frame_count, frame_workers(motion))
    if workers == 1:
        for i in range(motion.frame_count):
            yield motion.frame(i)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(motion.frame, i) for i in range(workers))
        next_index = workers
        while pending:
            frame = pending.popleft().result()
            if next_index < motion.frame_count:
                pending.append(pool.submit(motion.frame, next_index))
                next_index += 1
            yield frame


def encode_raw(motion, path, options, *, progress=None, parallel=False):
    last = -1
    if progress:
        progress(0)
    with tempfile.TemporaryFile() as log:
        args = [tool("ffmpeg"), "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                "-s", f"{motion.photo.width}x{motion.photo.height}", "-r", str(motion.fps), "-i", "-",
                *options, str(path)]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log) as proc:
            try:
                with closing(export_frames(motion, parallel=parallel)) as frames:
                    for i, frame in enumerate(frames):
                        proc.stdin.write(frame.tobytes())
                        value = (i + 1) * 95 // motion.frame_count
                        if progress and value != last:
                            progress(value)
                            last = value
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


def export_mp4(motion, path, *, source=None, encoder="libx264", progress=None):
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
            encode_raw(motion, result, options, progress=progress, parallel=True)
        else:
            entries = []
            elapsed, last = 0, -1
            if progress:
                progress(0)
            workers = frame_workers(motion)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = deque()
                for index, (frame, milliseconds) in enumerate(source.frames(motion)):
                    name = f"frame{index}.png"
                    pending.append(pool.submit(frame.save, folder / name))
                    if len(pending) >= workers:
                        pending.popleft().result()
                    entries.extend([f"file '{name}'", "option framerate 1000",
                                    f"duration {milliseconds / 1000:.3f}"])
                    elapsed += milliseconds
                    value = min(80, int(80 * elapsed / source.duration))
                    if progress and value != last:
                        progress(value)
                        last = value
                while pending:
                    pending.popleft().result()
            # A 1 ms terminal frame preserves the final hold in the VFR output.
            entries[-1] = f"duration {(milliseconds - 1) / 1000:.3f}"
            entries.extend([f"file '{name}'", "option framerate 1000"])
            (folder / "frames.txt").write_text("\n".join(entries) + "\n", encoding="ascii")
            if progress:
                progress(-1)
            run = subprocess.run(
                [tool("ffmpeg"), "-nostdin", "-v", "error", "-f", "concat", "-safe", "0",
                 "-i", "frames.txt", "-t", f"{source.duration / 1000:.3f}", "-fps_mode", "vfr",
                 "-enc_time_base", "1:1000", "-video_track_timescale", "1000", "-bf", "0",
                 *options, str(result)], cwd=folder, capture_output=True, text=True)
            if run.returncode:
                raise ValueError(f"MP4 编码失败（退出码 {run.returncode}）：{run.stderr}")
        os.replace(result, path)
    if progress:
        progress(100)
    return str(path)


class Canvas(QLabel):
    pan_frame_changed = Signal(int)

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
        self.pan_enabled = False
        self.pan_frames = []
        self.pan_index = 0
        self.pan_drag = None
        self.display_image = None

    def load(self, photo):
        self.photo = photo.copy()
        self.fit_scale = min(1, 680 / photo.width, 420 / photo.height)
        self.mask = Image.new("L", self.photo.size)
        height = min(1, photo.width * 16 / (9 * photo.height))
        self.pan_frames = [PanFrame(0, 0, height), PanFrame(1, 0, height)]
        self.set_zoom(self.zoom)
        self.overlay()

    def set_zoom(self, value):
        self.zoom = value
        if self.photo:
            scale = self.fit_scale * value / 100
            self.setFixedSize(max(1, round(self.photo.width * scale)),
                              max(1, round(self.photo.height * scale)))

    def show_image(self, image):
        self.display_image = image
        self.update_pixmap()

    def update_pixmap(self):
        if self.display_image is not None:
            pixmap = QPixmap.fromImage(ImageQt.ImageQt(self.display_image))
            self.setScaledContents(False)
            self.setPixmap(pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_pixmap()

    def overlay(self):
        if self.pan_enabled:
            image = self.photo.copy()
            draw = ImageDraw.Draw(image)
            for index in (1 - self.pan_index, self.pan_index):
                left, top, right, bottom = self.pan_rect(self.pan_frames[index])
                color = ("cyan", "yellow")[index]
                draw.rectangle((round(left), round(top), round(right - 1), round(bottom - 1)),
                               outline=color, width=max(1, min(image.size) // 200))
                draw.text((left + 4, top + 4), ("A", "B")[index], fill=color)
                if index == self.pan_index:
                    radius = max(2, round(5 * image.width / self.width()))
                    for x, y in ((left, top), (right, top), (left, bottom), (right, bottom)):
                        draw.rectangle((x-radius, y-radius, x+radius, y+radius), fill=color)
            self.show_image(image)
        else:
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
            if self.pan_enabled:
                self.start_pan_drag(event)
                return
            self.last = None
            self.paint_at(event)

    def mouseMoveEvent(self, event):
        if self.photo and self.editing and self.pan_drag and event.buttons() & Qt.MouseButton.LeftButton:
            self.move_pan_drag(event)
            return
        if self.last and self.editing and event.buttons() & Qt.MouseButton.LeftButton:
            self.paint_at(event)

    def pan_rect(self, frame):
        height = frame.height * self.photo.height
        left = frame.x * (self.photo.width - height * 9 / 16)
        top = frame.y * self.photo.height
        return left, top, left + height * 9 / 16, top + height

    def pan_point(self, event):
        return (event.position().x() * self.photo.width / self.width(),
                event.position().y() * self.photo.height / self.height())

    def set_pan_frame(self, index, left, top, height):
        width = height * 9 / 16
        left = max(0, min(self.photo.width - width, left))
        top = max(0, min(self.photo.height - height, top))
        travel = self.photo.width - width
        self.pan_frames[index] = PanFrame(left / travel if travel > 0 else 0,
                                          top / self.photo.height, height / self.photo.height)
        self.overlay()
        self.pan_frame_changed.emit(index)

    def start_pan_drag(self, event):
        x, y = self.pan_point(event)
        left, top, right, bottom = self.pan_rect(self.pan_frames[self.pan_index])
        tolerance = 9 * self.photo.width / self.width()
        for cx, cy, sx, sy in ((left, top, -1, -1), (right, top, 1, -1),
                               (left, bottom, -1, 1), (right, bottom, 1, 1)):
            if abs(x - cx) <= tolerance and abs(y - cy) <= tolerance:
                self.pan_drag = ("resize", right if sx < 0 else left, bottom if sy < 0 else top, sx, sy)
                return
        if not (left <= x <= right and top <= y <= bottom):
            self.set_pan_frame(self.pan_index, x - (right - left) / 2, y - (bottom - top) / 2, bottom - top)
            left, top, right, bottom = self.pan_rect(self.pan_frames[self.pan_index])
        self.pan_drag = ("move", x, y, left, top, bottom - top)

    def move_pan_drag(self, event):
        x, y = self.pan_point(event)
        if self.pan_drag[0] == "move":
            _, origin_x, origin_y, left, top, height = self.pan_drag
            self.set_pan_frame(self.pan_index, left + x - origin_x, top + y - origin_y, height)
        else:
            _, anchor_x, anchor_y, sx, sy = self.pan_drag
            aspect = 9 / 16
            height = (aspect * sx * (x - anchor_x) + sy * (y - anchor_y)) / (aspect * aspect + 1)
            max_height = min(anchor_y if sy < 0 else self.photo.height - anchor_y,
                             (anchor_x if sx < 0 else self.photo.width - anchor_x) / aspect)
            min_height = min(max_height, max(1, 20 * self.photo.width / self.width()))
            height = max(min_height, min(max_height, height))
            left = anchor_x - height * aspect if sx < 0 else anchor_x
            top = anchor_y - height if sy < 0 else anchor_y
            self.set_pan_frame(self.pan_index, left, top, height)

    def mouseReleaseEvent(self, event):
        self.last = None
        self.pan_drag = None


class MotionDialog(QDialog):
    def __init__(self, job_type, parent=None):
        super().__init__(parent)
        self.job_type, self.job = job_type, None
        self.source = None
        self.animated_source = None
        self.preview_frames = None
        self.setWindowTitle("素材动效")
        self.setWindowIcon(app_icon())
        self.resize(880, 650)
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        layout.addLayout(top)
        load = QPushButton(icon("open"), "打开图片/视频")
        load.clicked.connect(self.open_photo)
        top.addWidget(load)
        self.effect = QComboBox()
        self.effect.addItems((*EFFECTS, PAN_EFFECT))
        self.effect.setToolTip("细雨：涂选雨幕区域；烟汽：涂选烟雾区域；长发：从发根向下涂选；枝叶：从枝干向上涂选。")
        top.addWidget(self.effect)
        self.strength = QSpinBox()
        self.strength.setRange(1, 100)
        self.strength.setValue(70)
        self.strength.setSuffix("%")
        self.strength_label = QLabel("强度")
        top.addWidget(self.strength_label)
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
        self.pan_options = QWidget()
        pan = QHBoxLayout(self.pan_options)
        pan.setContentsMargins(0, 0, 0, 0)
        pan.addWidget(QLabel("调整画框："))
        self.pan_target = QComboBox()
        self.pan_target.addItems(("起点 A", "终点 B"))
        self.pan_target.currentIndexChanged.connect(self.update_pan)
        pan.addWidget(self.pan_target)
        self.pan_start = QSpinBox()
        self.pan_end = QSpinBox()
        for index, (label, box, value) in enumerate((("起点 A", self.pan_start, 0), ("终点 B", self.pan_end, 100))):
            box.setRange(0, 100)
            box.setValue(value)
            box.setSuffix("%")
            box.setToolTip("0% 为最左侧，100% 为最右侧")
            pan.addWidget(QLabel(label))
            pan.addWidget(box)
            box.valueChanged.connect(lambda value, i=index: self.set_pan_percent(i, value))
        pan.addWidget(QLabel("模式"))
        self.pan_mode = QComboBox()
        self.pan_mode.addItem("往返", True)
        self.pan_mode.addItem("单向", False)
        self.pan_mode.setToolTip("单向从 A 移动到 B；循环播放时会从 B 跳回 A。")
        self.pan_mode.currentIndexChanged.connect(self.update_pan)
        pan.addWidget(self.pan_mode)
        self.pan_duration_label = QLabel("往返时长")
        pan.addWidget(self.pan_duration_label)
        self.pan_duration = QSpinBox()
        self.pan_duration.setRange(PAN_MIN_FRAMES, PAN_MAX_FRAMES)
        self.pan_duration.setValue(FRAMES)
        self.pan_duration.setSuffix(" 帧")
        self.pan_duration.setToolTip(f"每秒 {PAN_FPS} 帧；往返时长包含去程和回程。")
        self.pan_duration.valueChanged.connect(self.stop_preview)
        self.pan_seconds = QDoubleSpinBox()
        self.pan_seconds.setDecimals(3)
        self.pan_seconds.setRange(PAN_MIN_FRAMES / PAN_FPS, PAN_MAX_FRAMES / PAN_FPS)
        self.pan_seconds.setSingleStep(1 / PAN_FPS)
        self.pan_seconds.setValue(FRAMES / PAN_FPS)
        self.pan_seconds.setSuffix(" 秒")
        self.pan_seconds.setKeyboardTracking(False)
        self.pan_seconds.setToolTip(f"每秒 {PAN_FPS} 帧，时长四舍五入到最近的帧。")
        for field in (self.pan_duration, self.pan_seconds):
            field.lineEdit().installEventFilter(self)
        self.pan_duration.valueChanged.connect(self.sync_pan_seconds)
        self.pan_seconds.valueChanged.connect(self.set_pan_seconds)
        self.pan_duration_stack = QStackedWidget()
        self.pan_duration_stack.addWidget(self.pan_duration)
        self.pan_duration_stack.addWidget(self.pan_seconds)
        pan.addWidget(self.pan_duration_stack)
        self.pan_duration_unit = QComboBox()
        self.pan_duration_unit.addItems(("帧", "秒"))
        self.pan_duration_unit.currentIndexChanged.connect(self.pan_duration_stack.setCurrentIndex)
        pan.addWidget(self.pan_duration_unit)
        pan.addStretch()
        layout.addWidget(self.pan_options)
        self.pan_options.hide()
        self.canvas.pan_frame_changed.connect(self.sync_pan_percent)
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
        self.radius = QSpinBox()
        self.radius.setRange(2, 100)
        self.radius.setValue(self.canvas.radius)
        self.radius.setToolTip("缩放视图时保持屏幕上的笔刷大小")
        self.radius.valueChanged.connect(lambda n: setattr(self.canvas, "radius", n))
        edit.addWidget(self.radius)
        self.erase = QCheckBox("擦除")
        self.erase.toggled.connect(lambda on: setattr(self.canvas, "erase", on))
        edit.addWidget(self.erase)
        self.mask_buttons = []
        for label, fn in [("全选", lambda: self.fill_mask(255)), ("清空", lambda: self.fill_mask(0)),
                          ("预览 / 停止", self.preview), ("导出 WebP", self.export),
                          ("导出 MP4", lambda: self.export(format="mp4"))]:
            button = QPushButton(label)
            button.clicked.connect(fn)
            edit.addWidget(button)
            if label in ("全选", "清空"):
                self.mask_buttons.append(button)
        self.status = StatusLabel("涂选区域 → 预览 → 导出 WebP：静图 4 秒，动图/视频保留原时长（最长边 1280 像素）")
        status_bar = QHBoxLayout()
        status_bar.addWidget(self.status, 1)
        self.export_progress = ExportProgress()
        status_bar.addWidget(self.export_progress)
        layout.addLayout(status_bar)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.effect.currentIndexChanged.connect(self.stop_preview)
        self.strength.valueChanged.connect(self.stop_preview)
        self.prefer_gpu.toggled.connect(self.reset_device)
        self.effect.currentIndexChanged.connect(self.update_pan)

    def reset_device(self):
        self.stop_preview()
        self.device_info.setText("渲染设备：预览或导出时检测；WebP 编码：CPU")

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            for field in (self.pan_duration, self.pan_seconds):
                if watched is field.lineEdit():
                    field.interpretText()
                    return True
        return super().eventFilter(watched, event)

    def sync_pan_seconds(self, frames):
        blocked = self.pan_seconds.blockSignals(True)
        self.pan_seconds.setValue(frames / PAN_FPS)
        self.pan_seconds.blockSignals(blocked)

    def set_pan_seconds(self, seconds):
        self.pan_duration.setValue(math.floor(seconds * PAN_FPS + 0.5))
        self.sync_pan_seconds(self.pan_duration.value())

    def update_pan(self, *_):
        self.stop_preview()
        enabled = self.effect.currentText() == PAN_EFFECT
        self.pan_options.setVisible(enabled)
        round_trip = self.pan_mode.currentData()
        self.pan_duration_label.setText("往返时长" if round_trip else "单向时长")
        self.strength_label.setEnabled(not enabled)
        self.strength.setEnabled(not enabled)
        self.radius.setEnabled(not enabled)
        self.erase.setEnabled(not enabled)
        for button in self.mask_buttons:
            button.setEnabled(not enabled)
        self.canvas.pan_enabled = enabled
        self.canvas.pan_index = self.pan_target.currentIndex()
        if self.source:
            self.canvas.overlay()
            if enabled:
                hint = "时长为完整往返一次。" if round_trip else "时长为 A 到 B；循环播放时会跳回起点。"
                self.status.setText("选择起点 A 或终点 B；拖动画框移动，拖动角点缩放。 " + hint)

    def set_pan_percent(self, index, value):
        if not self.canvas.photo or not self.canvas.pan_frames:
            return
        self.stop_preview()
        frame = self.canvas.pan_frames[index]
        height = frame.height * self.canvas.photo.height
        left = (self.canvas.photo.width - height * 9 / 16) * value / 100
        self.canvas.set_pan_frame(index, left, frame.y * self.canvas.photo.height, height)

    def sync_pan_percent(self, index):
        frame = self.canvas.pan_frames[index]
        value = round(frame.x * 100)
        box = (self.pan_start, self.pan_end)[index]
        blocked = box.blockSignals(True)
        box.setValue(value)
        box.blockSignals(blocked)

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
        path, _ = open_file_dialog(self, "打开图片或视频", "", "图片和视频 (*.jpg *.jpeg *.png *.webp *.mp4)")
        if not path:
            return
        try:
            if Path(path).suffix.lower() == ".mp4":
                animated_source = VideoSource(path)
                photo, source_size = animated_source.photo, animated_source.source_size
            else:
                with Image.open(path) as im:
                    animated = getattr(im, "is_animated", False)
                    if animated and im.format != "WEBP":
                        raise ValueError("仅支持动态 WebP 图片。")
                    photo = ImageOps.exif_transpose(im).convert("RGBA")
                    source_size = photo.size
                    photo.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                animated_source = AnimatedSource(path, photo.size) if animated else None
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            return self.error(exc)
        self.stop_preview()
        self.source = Path(path)
        self.source_size = source_size
        self.animated_source = animated_source
        self.photo = photo
        self.canvas.load(photo)
        for index in range(2):
            self.sync_pan_percent(index)
        hint = "　请选择起点 A 和终点 B，拖动角点缩放。" if self.canvas.pan_enabled else "　请涂选效果区域，青色表示已选。"
        self.status.set_file("", self.source, hint)

    def fill_mask(self, value):
        if self.source and not self.canvas.pan_enabled:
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
            raise ValueError("请先打开图片或视频。")
        if self.effect.currentText() == PAN_EFFECT:
            if self.animated_source:
                raise ValueError("左右运镜仅支持静态横屏图片。")
            with Image.open(self.source) as image:
                if getattr(image, "is_animated", False):
                    raise ValueError("左右运镜仅支持静态横屏图片。")
                photo = ImageOps.exif_transpose(image).convert("RGBA")
            if photo.size != self.source_size:
                raise ValueError("源图片尺寸已更改，请重新打开图片。")
            animation = PanMotion(photo, *self.canvas.pan_frames, self.pan_duration.value(),
                                  round_trip=self.pan_mode.currentData())
            self.device_info.setText("CPU：裁切运镜；WebP 编码：CPU")
            return animation
        device, label = motion_device(self.prefer_gpu.isChecked())
        self.device_info.setText(f"{label}；WebP 编码：CPU")
        return Motion(self.photo, self.canvas.mask.resize(self.photo.size, Image.Resampling.NEAREST),
                      self.effect.currentText(), self.strength.value(), device=device)

    def preview(self):
        if self.timer.isActive():
            return self.stop_preview()
        try:
            self.animation = self.motion()
        except (ValueError, RuntimeError, OSError, Image.DecompressionBombError) as exc:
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
                frame = self.animation.frame(self.index)
                duration = (round(1000 * (self.index + 1) / self.animation.fps) -
                            round(1000 * self.index / self.animation.fps))
                self.index = (self.index+1) % self.animation.frame_count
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
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError, Image.DecompressionBombError) as exc:
            return self.error(exc)
        self.stop_preview()
        default = self.source.with_name(f"{self.source.stem}-{self.effect.currentText()}.{format}")
        file_filter = "MP4 (*.mp4)" if format == "mp4" else "WebP (*.webp)"
        name, _ = save_file_dialog(self, "导出微动素材", str(default), file_filter)
        if not name:
            return
        if Path(name).resolve() == self.source.resolve():
            return self.error("请选择不同于源素材的输出文件。")
        self.status.setText("正在导出微动素材…")
        self.setEnabled(False)
        self.export_progress.update_progress(0)
        self.export_progress.show()
        if format == "mp4":
            self.job = self.job_type(lambda: export_mp4(animation, name, source=self.animated_source, encoder=encoder,
                                                        progress=self.job.progress.emit))
        elif self.animated_source:
            self.job = self.job_type(lambda: export_animated_webp(animation, self.animated_source, name,
                                                                  progress=self.job.progress.emit))
        else:
            self.job = self.job_type(lambda: export_webp(animation, name, progress=self.job.progress.emit))
        self.job.result.connect(lambda p: self.status.set_file("已导出：", p))
        self.job.error.connect(self.error)
        self.job.progress.connect(self.export_progress.update_progress)
        self.job.finished.connect(self.export_progress.hide)
        self.job.finished.connect(lambda: self.setEnabled(True))
        self.job.start()

    def reject(self):
        if not self.job or not self.job.isRunning():
            self.stop_preview()
            super().reject()
