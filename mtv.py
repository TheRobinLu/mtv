"""Local Mandarin lyric alignment and music video rendering."""
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import numpy as np

MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn"


def lyrics(text):
    return [s.strip() for s in re.sub(r"\[[^\]]*\]", "", text).splitlines() if s.strip()]


def tool(name):
    if getattr(sys, "frozen", False):
        path = Path(sys._MEIPASS, "bin", name + ".exe")
        if not path.is_file():
            raise FileNotFoundError(f"程序缺少 {name}，请重新解压完整发布包")
        return str(path)
    path = shutil.which(name) or Path(os.environ["LOCALAPPDATA"], "Microsoft", "WinGet", "Links", name + ".exe")
    if not Path(path).is_file():
        raise FileNotFoundError(name + " 未安装")
    return str(path)


def duration(audio):
    return float(subprocess.check_output([tool("ffprobe"), "-v", "error", "-show_entries",
                                          "format=duration", "-of", "csv=p=0", audio]))


def ctc_spans(scores, tokens, blank):
    # Viterbi path through alternating blanks and lyric characters.
    states = np.full(2 * len(tokens) + 1, blank)
    states[1::2] = tokens
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    prev = np.full(len(states), -np.inf)
    prev[0] = 0
    trace = np.zeros((len(scores), len(states)), dtype=np.uint8)
    for i, frame in enumerate(scores):
        one = np.r_[-np.inf, prev[:-1]]
        two = np.where(skip, np.r_[-np.inf, -np.inf, prev[:-2]], -np.inf)
        trace[i] = np.where(two > np.maximum(prev, one), 2, one > prev)
        prev = np.maximum(np.maximum(prev, one), two) + frame[states]
    state = len(states) - (1 if prev[-1] >= prev[-2] else 2)
    if not np.isfinite(prev[state]):
        raise ValueError("音频太短，无法容纳歌词")
    path = np.empty(len(scores), dtype=int)
    for i in reversed(range(len(path))):
        path[i] = state
        state -= int(trace[i, state])
    return [(int(path.searchsorted(s)), int(path.searchsorted(s, side="right")))
            for s in range(1, len(states), 2)]


def align(audio, text):
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    lines = lyrics(Path(text).read_text(encoding="utf-8-sig"))
    if not lines:
        raise ValueError("歌词为空")
    model_path = str(Path(sys._MEIPASS, "model")) if getattr(sys, "frozen", False) else MODEL
    proc = Wav2Vec2Processor.from_pretrained(model_path, local_files_only=True)
    vocab = proc.tokenizer.get_vocab()
    def acoustic_text(line):
        # Mandarin vocalises are sometimes written phonetically in Latin letters.
        return re.sub(r"\b(ha|a)\b", lambda m: "哈" if m[0].lower() == "ha" else "啊",
                      line, flags=re.I)
    groups = [[vocab[c] for c in acoustic_text(line) if c in vocab and c.isalnum()] for line in lines]
    for i, group in enumerate(groups, 1):
        if not group:
            raise ValueError(f"歌词第 {i} 行没有可识别的字符")
    blank = proc.tokenizer.pad_token_id
    ids = sorted({blank}.union(*groups))
    index = {v: i for i, v in enumerate(ids)}
    tokens = [index[v] for group in groups for v in group]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2ForCTC.from_pretrained(model_path, local_files_only=True).eval().to(device)
    data = subprocess.check_output([tool("ffmpeg"), "-v", "error", "-i", audio, "-vn",
                                    "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
    wave = np.frombuffer(data, dtype="<f4")
    stride = model.config.inputs_to_logits_ratio
    frames, times = [], []
    with torch.inference_mode():
        for start in range(0, len(wave), 240000):
            end = min(start + 240000, len(wave))
            left = max(0, start - 16000)
            samples = wave[left:min(end + 16000, len(wave))]
            if len(samples) < 400:
                continue
            x = proc(samples, sampling_rate=16000, return_tensors="pt").input_values.to(device)
            scores = model(x).logits[0].log_softmax(-1)[:, ids].cpu().numpy()
            ticks = left + np.arange(len(scores)) * stride
            take = (ticks >= start) & (ticks < end)
            frames.append(scores[take])
            times.extend(ticks[take] / 16000)
    times.append(len(wave) / 16000)
    spans = ctc_spans(np.concatenate(frames), tokens, index[blank])
    rows, offset = [], 0
    for line, group in zip(lines, groups):
        start = times[spans[offset][0]]
        offset += len(group)
        rows.append((round(start, 3), round(times[spans[offset - 1][1]], 3), line))
    return rows


def validate(rows, length):
    if not rows:
        raise ValueError("时间轴为空")
    last = 0
    for i, (start, end, line) in enumerate(rows, 1):
        if not (last <= start < end <= length and line.strip()):
            raise ValueError(f"第 {i} 行：请检查时间范围、顺序及歌词")
        last = end


def stamp(seconds):
    secs, ms = divmod(round(seconds * 1000), 1000)
    mins, secs = divmod(secs, 60)
    hours, mins = divmod(mins, 60)
    return f"{hours:02}:{mins:02}:{secs:02},{ms:03}"


def timeline_time(seconds):
    """Format timeline seconds as mm:ss.x."""
    tenths = round(float(seconds) * 10)
    minutes, remainder = divmod(tenths, 600)
    secs, tenth = divmod(remainder, 10)
    return f"{minutes:02}:{secs:02}.{tenth}"


def parse_timeline_time(text):
    """Parse mm:ss.x (or hh:mm:ss.x / plain seconds) into seconds."""
    value = str(text).strip()
    if not value:
        raise ValueError("时间不能为空")
    parts = value.split(":")
    try:
        if len(parts) == 1:
            seconds = float(parts[0])
        elif len(parts) == 2:
            minutes, secs = int(parts[0]), float(parts[1])
            if not 0 <= secs < 60:
                raise ValueError("秒数必须在 0 到 60 之间")
            seconds = minutes * 60 + secs
        elif len(parts) == 3:
            hours, minutes, secs = int(parts[0]), int(parts[1]), float(parts[2])
            if not 0 <= minutes < 60 or not 0 <= secs < 60:
                raise ValueError("时间格式无效")
            seconds = hours * 3600 + minutes * 60 + secs
        else:
            raise ValueError("时间格式无效")
    except ValueError as exc:
        raise ValueError(f"无效的时间格式：{value}") from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"无效的时间格式：{value}")
    return seconds


def seconds_text(seconds):
    return f"{round(float(seconds), 3):.3f}".rstrip("0").rstrip(".") or "0"


def subtitle_file(path, cues):
    path.write_text("\n\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{s}"
                                for i, (a, b, s) in enumerate(cues, 1)), encoding="utf-8")


KEPT_PUNCTUATION = frozenset("-/：·")


def display_text(text):
    result = []
    punctuation_count = 0
    for char in text:
        if char in KEPT_PUNCTUATION:
            punctuation_count = 0
            result.append(char)
        elif unicodedata.category(char).startswith("P"):
            punctuation_count += 1
            if punctuation_count <= 3:
                result.append(" ")
        else:
            punctuation_count = 0
            result.append(char)
    return "".join(result)


def opening_text(title, subtitle, author):
    lines = [f'<font size="{size}">{clean}</font>'
             for text, size in ((title, 22), (subtitle, 8))
             if (clean := display_text(text.strip())).strip()]
    if (clean_author := display_text(author.strip())).strip():
        if lines:
            # Nonbreaking spaces preserve empty lines when FFmpeg parses SRT.
            lines.extend(["\u00a0", "\u00a0"])
        lines.append(f'<font size="10">{clean_author}</font>')
    return "\n".join(lines)


TRANSITIONS = {"直接切换": None, "交叉淡化": "fade", "向左擦除": "wipeleft", "向下擦除": "wipedown"}
TONES = {"原色": None, "暖色": "colorbalance=rm=.06:bm=-.05",
         "冷色": "colorbalance=rs=-.06:bs=.05:rm=-.06:bm=.05:rh=-.06:bh=.05",
         "黑白": "hue=s=0"}
TEXT_EFFECTS = ("无动画", "淡入淡出")
ASPECT_RATIOS = {"竖屏 9:16": (1080, 1920), "横屏 16:9": (1920, 1080)}
OPENING_DURATION = 18
FULL_LABEL = "完整版"
CORNER_COLORS = (
    (255, 245, 170),  # 淡黄
    (255, 192, 203),  # 粉红
    (173, 216, 230),  # 浅蓝
    (200, 240, 200),  # 浅绿
    (225, 205, 255),  # 淡紫
    (255, 220, 180),  # 浅橙
)


def corner_color():
    red, green, blue = random.choice(CORNER_COLORS)
    return f"&H00{blue:02X}{green:02X}{red:02X}"


def timeline_part(start, end, length, parts=3):
    """Return the 1-based part number of a timeline selection in equal time parts."""
    if not (math.isfinite(length) and length > 0) or parts < 1:
        raise ValueError("时间轴时长无效")
    start = max(0.0, min(float(start), length))
    end = max(start, min(float(end), length))
    middle = (start + end) / 2
    index = min(parts, max(1, int(middle * parts / length) + 1))
    return f"{index}/{parts}"


def render(audio, images, rows, output, *, title="", subtitle="", author="",
           transition="直接切换", tone="原色", text_effect="无动画",
           aspect="竖屏 9:16", image_changes=None, progress=None,
           clip_start=0.0, clip_end=None, part_label=None):
    audio, output = Path(audio).resolve(), Path(output).resolve()
    length = duration(audio)
    validate(rows, length)
    if not images:
        raise ValueError("请至少选择一个图片或视频素材")
    images = [Path(image).resolve() for image in images]
    clip_start = float(clip_start or 0.0)
    clip_end = length if clip_end is None else float(clip_end)
    if not (math.isfinite(clip_start) and math.isfinite(clip_end)
            and 0 <= clip_start < clip_end <= length):
        raise ValueError("导出时间段无效")
    clip_length = clip_end - clip_start
    ffmpeg = tool("ffmpeg")
    fps = 25
    full_total = math.ceil(length * fps)
    total = math.ceil(clip_length * fps)
    if total <= 0:
        raise ValueError("导出时间段过短")
    if image_changes:
        pictures, starts = [images[0]], [0]
        previous_time = -1
        for start, image in image_changes:
            image = Path(image).resolve()
            if not math.isfinite(start) or not (0 <= start < length and previous_time < start):
                raise ValueError("素材开始时间必须按顺序排列并位于歌曲内")
            if image not in images:
                raise ValueError(f"文件不在已选素材中：{image}")
            frame = math.ceil(start * fps - 1e-9)
            if frame >= full_total:
                raise ValueError("素材开始时间过于接近歌曲结尾")
            if frame == 0 and len(starts) == 1:
                pictures[0] = image
            elif frame <= starts[-1]:
                raise ValueError("素材切换间隔过短，无法在视频帧中区分")
            else:
                pictures.append(image)
                starts.append(frame)
            previous_time = start
    else:
        if full_total < len(images):
            raise ValueError("歌曲太短，无法显示所有素材")
        pictures = images
        starts = [full_total * i // len(pictures) for i in range(len(pictures))]
    if clip_start > 0 or clip_end < length:
        offset = clip_start * fps
        local_pictures, local_starts = [pictures[0]], [0]
        for picture, frame in zip(pictures[1:], starts[1:]):
            if frame / fps >= clip_end - 1e-9:
                break
            local = math.ceil(frame - offset - 1e-9)
            if local <= 0:
                local_pictures[0] = picture
            elif local >= total:
                break
            elif local <= local_starts[-1]:
                raise ValueError("素材切换间隔过短，无法在视频帧中区分")
            else:
                local_pictures.append(picture)
                local_starts.append(local)
        pictures, starts = local_pictures, local_starts
    ends = starts[1:] + [total]
    lengths = [end - start for start, end in zip(starts, ends)]
    blend, grade = TRANSITIONS[transition], TONES[tone]
    if text_effect not in TEXT_EFFECTS:
        raise ValueError(f"不支持的文字特效：{text_effect}")
    try:
        width, height = ASPECT_RATIOS[aspect]
    except KeyError as exc:
        raise ValueError(f"不支持的画幅：{aspect}") from exc
    overlap = min(2 * fps, min(lengths)) if blend and len(pictures) > 1 else 0
    clip_lengths = [n + (overlap if i < len(lengths) - 1 else 0)
                    for i, n in enumerate(lengths)]
    work_total = sum(clip_lengths) + total
    stage_progress = [0] * (len(pictures) + 1)
    progress_lock = Lock()
    last_progress = -1
    def report(stage, work):
        nonlocal last_progress
        if progress:
            with progress_lock:
                stage_progress[stage] = max(stage_progress[stage], work)
                value = max(0, min(99, int(sum(stage_progress) * 100 / work_total)))
                if value > last_progress:
                    progress(value)
                    last_progress = value
    report(0, 0)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        def run(*args, step=None):
            command = [ffmpeg, "-nostdin", "-v", "error"]
            if not progress or step is None:
                subprocess.run([*command, *args], cwd=temp, check=True)
                return
            stage, start, weight, frame_count = step
            command += ["-nostats", "-progress", "pipe:1", *args]
            with tempfile.TemporaryFile() as log:
                with subprocess.Popen(command, cwd=temp, stdout=subprocess.PIPE, stderr=log,
                                      text=True, encoding="utf-8", errors="replace") as proc:
                    try:
                        for line in proc.stdout:
                            key, sep, value = line.partition("=")
                            if sep and key == "frame" and value.strip().isdigit():
                                report(stage, start + weight * min(int(value.strip()), frame_count) / frame_count)
                        returncode = proc.wait()
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                    if returncode:
                        log.seek(0)
                        raise ValueError(f"视频编码失败（退出码 {returncode}）："
                                         + log.read().decode(errors="replace").strip())
            report(stage, start + weight)
        cues = []
        for a, b, line in rows:
            if b <= clip_start or a >= clip_end:
                continue
            clean = display_text(line)
            if clean.strip():
                cues.append((max(0.0, a - clip_start), min(clip_length, b - clip_start), clean))
        filters = [grade] if grade else []
        if cues:
            subtitle_file(folder / "lyrics.srt", cues)
            filters.append("subtitles=lyrics.srt:force_style='FontName=KaiTi,FontSize=14,MarginV=40,Outline=1'")
        if part_label is not None:
            color = corner_color()
            corner_title = display_text(title.strip()).strip()
            if corner_title:
                subtitle_file(folder / "corner_title.srt", [(0, clip_length, corner_title)])
                filters.append("subtitles=corner_title.srt:force_style='"
                               f"FontName=SimHei,FontSize=10,Alignment=5,MarginL=20,MarginV=20,"
                               f"PrimaryColour={color},Outline=1'")
            if display_text(str(part_label).strip()).strip():
                subtitle_file(folder / "corner_label.srt",
                              [(0, clip_length, display_text(str(part_label).strip()).strip())])
                filters.append("subtitles=corner_label.srt:force_style='"
                               f"FontName=SimHei,FontSize=10,Alignment=7,MarginR=20,MarginV=20,"
                               f"PrimaryColour={color},Outline=1'")
        opening = opening_text(title, subtitle, author)
        if opening:
            subtitle_file(folder / "opening.srt", [(0, min(OPENING_DURATION, clip_length), opening)])
            opening_file = "opening.srt"
            if text_effect == "淡入淡出":
                # Convert styled SRT first so all three font sizes survive the animation.
                opening_file = "opening.ass"
                run("-i", "opening.srt", opening_file)
                ass = folder / opening_file
                fade_ms = min(600, round(clip_length * 500))
                lines = ass.read_text(encoding="utf-8-sig").splitlines()
                for i, line in enumerate(lines):
                    if line.startswith("Dialogue:"):
                        fields = line.split(",", 9)
                        fields[9] = rf"{{\fad({fade_ms},{fade_ms})}}" + fields[9]
                        lines[i] = ",".join(fields)
                ass.write_text("\n".join(lines) + "\n", encoding="utf-8")
            # libass style overrides use SSA alignment (10 = middle center).
            filters.append(f"subtitles={opening_file}:force_style='FontName=KaiTi,FontSize=18,Alignment=10,Outline=1'")
        clips = [f"clip{i}.mp4" for i in range(len(pictures))]
        workers = min(len(pictures), 4, max(1, (os.cpu_count() or 1) // 2))
        def make_clip(i, image):
            n = clip_lengths[i]
            name = clips[i]
            source = Path(image).resolve()
            animated = False
            video_source = source.suffix.lower() == ".mp4"
            if source.suffix.lower() == ".webp":
                codec = subprocess.check_output([tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
                                                 "-show_entries", "stream=codec_name", "-of", "csv=p=0", source],
                                                text=True).strip()
                animated = codec == "webp_anim"
            elif source.suffix.lower() == ".gif":
                from PIL import Image
                with Image.open(source) as frame:
                    animated = frame.is_animated
            if animated:
                # The WebP demuxer cannot reliably seek back for -stream_loop.
                # Cache one timed cycle in a seekable file before repeating it.
                cycle = folder / f"cycle{i}.mkv"
                run("-i", str(source), "-vf", f"fps={fps}", "-frames:v", str(n),
                    "-c:v", "ffv1", str(cycle), step=(i, 0, n * .25, n))
                source = cycle
            vf = (f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                  f"crop={width}:{height},fps={fps},setsar=1")
            if not animated and not video_source:
                vf += f",tpad=stop_mode=clone:stop_duration={n / fps}"
            run(*(["-stream_loop", "-1"] if animated or video_source else []), "-i", str(source),
                "-map", "0:v:0", "-an", "-vf", vf, "-frames:v", str(n),
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                *(["-threads", "2"] if workers > 1 else []), name,
                step=(i, n * .25 if animated else 0, n * (.75 if animated else 1), n))
        if workers == 1:
            for i, image in enumerate(pictures):
                make_clip(i, image)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(make_clip, i, image) for i, image in enumerate(pictures)]
                try:
                    for future in as_completed(futures):
                        future.result()
                finally:
                    for future in futures:
                        future.cancel()
        post = ",".join(filters) or "null"
        audio_input = (["-ss", f"{clip_start:.6f}", "-t", f"{clip_length:.6f}", "-i", str(audio)]
                       if clip_start > 0 or clip_end < length else ["-i", str(audio)])
        if overlap:
            inputs = [arg for name in clips for arg in ("-i", name)]
            graph = []
            prev = "[0:v]"
            for i in range(1, len(clips)):
                offset = starts[i] / fps
                graph.append(f"{prev}[{i}:v]xfade=transition={blend}:duration={overlap/fps}:offset={offset}[x{i}]")
                prev = f"[x{i}]"
            graph.append(f"{prev}{post}[out]")
            video = [*inputs, *audio_input, "-filter_complex", ";".join(graph),
                     "-map", "[out]", "-map", f"{len(clips)}:a:0"]
        else:
            (folder / "clips.txt").write_text("\n".join(f"file '{c}'" for c in clips), encoding="ascii")
            video = ["-f", "concat", "-safe", "1", "-i", "clips.txt", *audio_input,
                     "-map", "0:v:0", "-map", "1:a:0", "-vf", post]
        run(*video, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", "movie.mp4", step=(len(pictures), 0, total, total))
        os.replace(folder / "movie.mp4", output)
    if progress:
        progress(100)
