"""Local Mandarin lyric alignment and music video rendering."""
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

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


def save_csv(path, rows, images=None, initial_image=None):
    if images is not None and len(images) != len(rows):
        raise ValueError("图片切换数量与歌词行数不一致")
    base = Path(path).resolve().parent
    def relative_image(image):
        image = Path(image).resolve() if image else None
        return os.path.relpath(image, base) if image and image.drive.lower() == base.drive.lower() else image or ""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        if images is not None and any(images):
            writer.writerow(["start", "end", "lyric", "image", "initial_image"])
            for index, (row, image) in enumerate(zip(rows, images)):
                writer.writerow([*row, relative_image(image), relative_image(initial_image) if index == 0 else ""])
        else:
            writer.writerow(["start", "end", "lyric"])
            writer.writerows(rows)


def load_csv(path, *, with_images=False):
    base = Path(path).resolve().parent
    with open(path, encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    rows = [(float(r["start"]), float(r["end"]), r["lyric"]) for r in records]
    if with_images:
        if any(r.get("image", "") is None or r.get("initial_image", "") is None for r in records):
            raise ValueError("时间轴图片列格式错误")
        images = [(base / r["image"]).resolve() if r.get("image", "").strip() else None for r in records]
        initial = [r.get("initial_image", "") for r in records]
        if any(value.strip() for value in initial[1:]):
            raise ValueError("首张图片只能在时间轴第一行指定")
        first = (base / initial[0]).resolve() if initial and initial[0].strip() else None
        return rows, images, first
    return rows


def stamp(seconds):
    secs, ms = divmod(round(seconds * 1000), 1000)
    mins, secs = divmod(secs, 60)
    hours, mins = divmod(mins, 60)
    return f"{hours:02}:{mins:02}:{secs:02},{ms:03}"


def subtitle_file(path, cues):
    path.write_text("\n\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{s}"
                                for i, (a, b, s) in enumerate(cues, 1)), encoding="utf-8")


def display_text(text):
    result = []
    punctuation_count = 0
    for char in text:
        if unicodedata.category(char).startswith("P"):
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


MOTIONS = {"缓慢推近": "1+0.07*on/{n}", "缓慢拉远": "1.07-0.07*on/{n}", "静止": "1"}
TRANSITIONS = {"直接切换": None, "交叉淡化": "fade", "向左擦除": "wipeleft", "向下擦除": "wipedown"}
TONES = {"原色": None, "暖色": "colorbalance=rm=.06:bm=-.05",
         "冷色": "colorbalance=rs=-.06:bs=.05:rm=-.06:bm=.05:rh=-.06:bh=.05",
         "黑白": "hue=s=0"}
TEXT_EFFECTS = ("无动画", "淡入淡出")
ASPECT_RATIOS = {"竖屏 9:16": (1080, 1920), "横屏 16:9": (1920, 1080)}
OPENING_DURATION = 18


def render(audio, images, rows, output, *, title="", subtitle="", author="",
           motion="缓慢推近", transition="直接切换", tone="原色", text_effect="无动画",
           aspect="竖屏 9:16", image_changes=None):
    import math

    audio, output = Path(audio).resolve(), Path(output).resolve()
    length = duration(audio)
    validate(rows, length)
    if not images:
        raise ValueError("请至少选择一张图片")
    images = [Path(image).resolve() for image in images]
    ffmpeg = tool("ffmpeg")
    fps = 25
    total = math.ceil(length * fps)
    if image_changes:
        pictures, starts = [images[0]], [0]
        previous_time = -1
        for start, image in image_changes:
            image = Path(image).resolve()
            if not math.isfinite(start) or not (0 <= start < length and previous_time < start):
                raise ValueError("图片开始时间必须按顺序排列并位于歌曲内")
            if image not in images:
                raise ValueError(f"图片不在已选素材中：{image}")
            frame = math.ceil(start * fps - 1e-9)
            if frame >= total:
                raise ValueError("图片开始时间过于接近歌曲结尾")
            if frame == 0 and len(starts) == 1:
                pictures[0] = image
            elif frame <= starts[-1]:
                raise ValueError("图片切换间隔过短，无法在视频帧中区分")
            else:
                pictures.append(image)
                starts.append(frame)
            previous_time = start
    else:
        if total < len(images):
            raise ValueError("歌曲太短，无法显示所有图片")
        pictures = images
        starts = [total * i // len(pictures) for i in range(len(pictures))]
    ends = starts[1:] + [total]
    lengths = [end - start for start, end in zip(starts, ends)]
    zoom, blend, grade = MOTIONS[motion], TRANSITIONS[transition], TONES[tone]
    if text_effect not in TEXT_EFFECTS:
        raise ValueError(f"不支持的文字特效：{text_effect}")
    try:
        width, height = ASPECT_RATIOS[aspect]
    except KeyError as exc:
        raise ValueError(f"不支持的画幅：{aspect}") from exc
    scaled_width, scaled_height = width * 4 // 3, height * 4 // 3
    overlap = min(2 * fps, min(lengths)) if blend and len(pictures) > 1 else 0
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        def run(*args):
            subprocess.run([ffmpeg, "-nostdin", "-v", "error", *args], cwd=temp, check=True)
        cues = [(a, b, clean) for a, b, line in rows if (clean := display_text(line)).strip()]
        filters = [grade] if grade else []
        if cues:
            subtitle_file(folder / "lyrics.srt", cues)
            filters.append("subtitles=lyrics.srt:force_style='FontName=KaiTi,FontSize=14,MarginV=40,Outline=1'")
        opening = opening_text(title, subtitle, author)
        if opening:
            subtitle_file(folder / "opening.srt", [(0, min(OPENING_DURATION, length), opening)])
            opening_file = "opening.srt"
            if text_effect == "淡入淡出":
                # Convert styled SRT first so all three font sizes survive the animation.
                opening_file = "opening.ass"
                run("-i", "opening.srt", opening_file)
                ass = folder / opening_file
                fade_ms = min(600, round(length * 500))
                lines = ass.read_text(encoding="utf-8-sig").splitlines()
                for i, line in enumerate(lines):
                    if line.startswith("Dialogue:"):
                        fields = line.split(",", 9)
                        fields[9] = rf"{{\fad({fade_ms},{fade_ms})}}" + fields[9]
                        lines[i] = ",".join(fields)
                ass.write_text("\n".join(lines) + "\n", encoding="utf-8")
            # libass style overrides use SSA alignment (10 = middle center).
            filters.append(f"subtitles={opening_file}:force_style='FontName=KaiTi,FontSize=18,Alignment=10,Outline=1'")
        clips = []
        for i, image in enumerate(pictures):
            n = lengths[i]
            if i < len(pictures) - 1:
                n += overlap
            name = f"clip{i}.mp4"
            clips.append(name)
            source = Path(image).resolve()
            animated = False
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
                    "-c:v", "ffv1", str(cycle))
                source = cycle
            vf = (f"scale={scaled_width}:{scaled_height}:force_original_aspect_ratio=increase,"
                  f"crop={scaled_width}:{scaled_height},"
                  f"zoompan=z='{zoom.format(n=n)}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2'"
                  f":d={1 if animated else n}:s={width}x{height}:fps={fps},setsar=1")
            run(*(["-stream_loop", "-1"] if animated else []), "-i", str(source), "-vf", vf, "-frames:v", str(n),
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", name)
        post = ",".join(filters) or "null"
        if overlap:
            inputs = [arg for name in clips for arg in ("-i", name)]
            graph = []
            prev = "[0:v]"
            for i in range(1, len(clips)):
                offset = starts[i] / fps
                graph.append(f"{prev}[{i}:v]xfade=transition={blend}:duration={overlap/fps}:offset={offset}[x{i}]")
                prev = f"[x{i}]"
            graph.append(f"{prev}{post}[out]")
            video = [*inputs, "-i", str(audio), "-filter_complex", ";".join(graph),
                     "-map", "[out]", "-map", f"{len(clips)}:a:0"]
        else:
            (folder / "clips.txt").write_text("\n".join(f"file '{c}'" for c in clips), encoding="ascii")
            video = ["-f", "concat", "-safe", "1", "-i", "clips.txt", "-i", str(audio),
                     "-map", "0:v:0", "-map", "1:a:0", "-vf", post]
        run(*video, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", "movie.mp4")
        os.replace(folder / "movie.mp4", output)
