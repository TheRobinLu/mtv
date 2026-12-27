import unittest
import subprocess
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mtv import (CORNER_COLORS, ctc_spans, display_text, duration, lyrics, opening_text, parse_timeline_time,
                 render, subtitle_file, timeline_part, timeline_time, tool, validate)


class TimelineTests(unittest.TestCase):
    def test_video_clips_are_rendered_concurrently_and_merged_in_order(self):
        barrier = threading.Barrier(2)
        lists = []
        def run(command, *, cwd, check):
            name = command[-1]
            if name.startswith("clip"):
                barrier.wait(timeout=5)
            elif name == "movie.mp4":
                lists.append((Path(cwd) / "clips.txt").read_text())
                (Path(cwd) / name).write_bytes(b"video")
        with tempfile.TemporaryDirectory() as temp, \
             patch("mtv.duration", return_value=2), patch("mtv.tool", return_value="ffmpeg"), \
             patch("mtv.os.cpu_count", return_value=4), patch("mtv.subprocess.run", side_effect=run):
            output = Path(temp) / "output.mp4"
            render("audio.wav", ["first.png", "second.png"], [(0, 1, "lyric")], output)
            self.assertEqual(output.read_bytes(), b"video")
            self.assertEqual(lists, ["file 'clip0.mp4'\nfile 'clip1.mp4'"])

    def test_video_encoder_error_is_reported_without_completion(self):
        from PIL import Image
        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio, image, output = root / "audio.wav", root / "broken.png", root / "out.mp4"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "anullsrc",
                            "-t", "1", str(audio)], check=True)
            image.write_bytes(b"not an image")
            valid = root / "valid.png"
            Image.new("RGB", (64, 64), "red").save(valid)
            output.write_bytes(b"existing")
            updates = []
            with patch("mtv.os.cpu_count", return_value=4), \
                 patch.dict("mtv.ASPECT_RATIOS", {"竖屏 9:16": (90, 160)}):
                with self.assertRaisesRegex(ValueError, "视频编码失败"):
                    render(audio, [image, valid], [(0.8, 1, "歌词")], output, progress=updates.append)
            self.assertEqual(updates[0], 0)
            self.assertNotIn(100, updates)
            self.assertEqual(output.read_bytes(), b"existing")

    def test_static_image_stays_fixed_for_entire_render(self):
        from PIL import Image

        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio, image, video = root / "audio.wav", root / "image.png", root / "out.mp4"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "anullsrc",
                            "-t", "2", str(audio)], check=True)
            pixels = np.zeros((160, 160, 3), np.uint8)
            pixels[:, :, 0] = np.arange(160)
            pixels[:, :, 1] = np.arange(160)[:, None]
            Image.fromarray(pixels).save(image)
            updates = []
            with patch.dict("mtv.ASPECT_RATIOS", {"竖屏 9:16": (90, 160)}):
                render(audio, [image], [(1.8, 2, "歌词")], video, progress=updates.append)
            self.assertEqual((updates[0], updates[-1]), (0, 100))
            self.assertEqual(updates, sorted(updates))
            self.assertTrue(any(0 < value < 100 for value in updates))
            raw = subprocess.check_output(
                [ffmpeg, "-v", "error", "-i", str(video), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            frames = np.frombuffer(raw, np.uint8).reshape(-1, 160, 90, 3)
            self.assertEqual(len(frames), 50)
            self.assertGreater(int(frames[0, 20, 70, 0]), int(frames[0, 20, 20, 0]) + 30)
            self.assertLess(np.abs(frames[0].astype(int) - frames[35].astype(int)).mean(), 1)
            previous = video.read_bytes()
            updates = []
            with patch.dict("mtv.ASPECT_RATIOS", {"竖屏 9:16": (90, 160)}), \
                 patch("mtv.os.replace", side_effect=OSError("cannot replace")):
                with self.assertRaisesRegex(OSError, "cannot replace"):
                    render(audio, [image], [(1.8, 2, "歌词")], video, progress=updates.append)
            self.assertNotIn(100, updates)
            self.assertEqual(video.read_bytes(), previous)

    def test_cool_tone_changes_rendered_colors(self):
        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio, image = root / "audio.wav", root / "image.png"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "anullsrc",
                            "-t", "1", str(audio)], check=True)
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=gray:s=64x64",
                            "-frames:v", "1", str(image)], check=True)
            colors = []
            for tone in ("原色", "冷色"):
                video = root / f"{tone}.mp4"
                render(audio, [image], [(0.8, 1, "歌词")], video, tone=tone)
                raw = subprocess.check_output(
                    [ffmpeg, "-v", "error", "-i", str(video), "-frames:v", "1",
                     "-vf", "crop=2:2:10:10", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
                colors.append(np.frombuffer(raw, np.uint8).reshape(-1, 3)[0].astype(int))
            self.assertLess(colors[1][0], colors[0][0] - 4)
            self.assertGreater(colors[1][2], colors[0][2] + 4)

    def test_landscape_render_uses_16_by_9_dimensions(self):
        ffmpeg = tool("ffmpeg")
        ffprobe = tool("ffprobe")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio, image, video = root / "audio.wav", root / "image.png", root / "out.mp4"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "anullsrc",
                            "-t", "1", str(audio)], check=True)
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64",
                            "-frames:v", "1", str(image)], check=True)
            render(audio, [image], [(0.8, 1, "歌词")], video, aspect="横屏 16:9")
            dimensions = subprocess.check_output(
                [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height", "-of", "csv=s=x:p=0", str(video)], text=True).strip()
            self.assertEqual(dimensions, "1920x1080")

    def test_opening_spacing_with_missing_fields(self):
        gap = "\n\u00a0\n\u00a0\n"
        self.assertEqual(opening_text("Title", "", "Author"),
                         '<font size="22">Title</font>' + gap + '<font size="10">Author</font>')
        self.assertEqual(opening_text("", "Subtitle", "Author"),
                         '<font size="8">Subtitle</font>' + gap + '<font size="10">Author</font>')
        self.assertEqual(opening_text("", "", "Author"), '<font size="10">Author</font>')
        self.assertEqual(opening_text("Title", "Subtitle", ""),
                         '<font size="22">Title</font>\n<font size="8">Subtitle</font>')

    def test_opening_visible_until_18_seconds_with_and_without_fade(self):
        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio, image = root / "audio.wav", root / "image.png"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "anullsrc",
                            "-t", "19", str(audio)], check=True)
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64",
                            "-frames:v", "1", str(image)], check=True)
            for effect in ("无动画", "淡入淡出"):
                with self.subTest(effect=effect), patch.dict("mtv.ASPECT_RATIOS", {"竖屏 9:16": (270, 480)}):
                    video = root / f"{effect}.mp4"
                    render(audio, [image], [(18.5, 19, "歌词")], video,
                           title="Title", author="Author", text_effect=effect)
                    for seconds, visible in ((11, True), (17, True), (18.2, False)):
                        raw = subprocess.check_output(
                            [ffmpeg, "-v", "error", "-ss", str(seconds), "-i", str(video),
                             "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
                        peak = np.frombuffer(raw, np.uint8).max()
                        if visible:
                            self.assertGreater(peak, 40)
                        else:
                            self.assertLess(peak, 10)

    def test_transitions_last_two_seconds_when_images_are_long_enough(self):
        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio.wav"
            def ff(*args):
                return subprocess.check_output([ffmpeg, "-v", "error", *args])
            ff("-f", "lavfi", "-i", "anullsrc", "-t", "6", str(audio))
            images = []
            for color in ("red", "blue"):
                image = root / (color + ".png")
                ff("-f", "lavfi", "-i", "color=" + color, "-frames:v", "1", str(image))
                images.append(image)
            for transition in ("交叉淡化", "向左擦除", "向下擦除"):
                with self.subTest(transition=transition):
                    video = root / "output.mp4"
                    render(audio, images, [(0, 1, "歌词")], video, transition=transition)
                    def pixel(x, y=100):
                        raw = ff("-ss", "4.1", "-i", str(video), "-frames:v", "1",
                                 "-vf", f"crop=2:2:{x}:{y}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
                        return np.frombuffer(raw, np.uint8).reshape(-1, 3)[0]
                    if transition == "交叉淡化":
                        color = pixel(100)
                        self.assertGreater(color[0], 40)
                        self.assertGreater(color[2], 100)
                    elif transition == "向左擦除":
                        left, right = pixel(100), pixel(980)
                        self.assertTrue((left[0] > 200 and right[2] > 200) or
                                        (right[0] > 200 and left[2] > 200))
                    else:
                        top, bottom = pixel(100, 100), pixel(100, 1800)
                        self.assertGreater(top[2], 200)
                        self.assertGreater(bottom[0], 200)

    def test_image_changes_follow_lyric_start_times(self):
        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio.wav"
            def ff(*args):
                return subprocess.check_output([ffmpeg, "-v", "error", *args])
            ff("-f", "lavfi", "-i", "anullsrc", "-t", "3", str(audio))
            images = []
            for color in ("red", "green", "blue"):
                image = root / (color + ".png")
                ff("-f", "lavfi", "-i", "color=" + color, "-frames:v", "1", str(image))
                images.append(image)
            rows = [(0.8, 1.2, "第一行"), (2, 2.6, "第二行")]
            changes = [(rows[0][0], images[1]), (rows[1][0], images[2])]
            for transition in ("直接切换", "交叉淡化"):
                with self.subTest(transition=transition):
                    video = root / "output.mp4"
                    render(audio, images, rows, video, transition=transition,
                           image_changes=changes)
                    raw = ff("-i", str(video), "-vf", "crop=2:2:10:10", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
                    rgb = np.frombuffer(raw, np.uint8).reshape(-1, 4, 3)[:, 0]
                    self.assertEqual(len(rgb), 75)
                    self.assertGreater(rgb[3, 0], 200)
                    self.assertGreater(rgb[43, 1], 100)
                    self.assertGreater(rgb[73, 2], 200)
                    if transition == "直接切换":
                        self.assertGreater(rgb[19, 0], 200)
                        self.assertGreater(rgb[20, 1], 100)
                        self.assertGreater(rgb[49, 1], 100)
                        self.assertGreater(rgb[50, 2], 200)

    def test_invalid_image_change_times_are_rejected(self):
        audio, image = Path("audio.wav"), Path("image.png").resolve()
        rows = [(0, 1, "歌词")]
        with patch("mtv.duration", return_value=3):
            for changes in [[(-0.1, image)], [(0.03, image), (0.04, image)],
                            [(1, image), (0.5, image)], [(3, image)]]:
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    render(audio, [image], rows, "out.mp4", image_changes=changes)

    def test_opening_subtitle_size_with_and_without_fade(self):
        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio, image = root / "audio.wav", root / "image.png"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "anullsrc",
                            "-t", "1", str(audio)], check=True)
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64",
                            "-frames:v", "1", str(image)], check=True)
            for effect in ("无动画", "淡入淡出"):
                converted = []
                def write_subtitles(path, cues):
                    subtitle_file(path, cues)
                    if path.name == "opening.srt":
                        result = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(path),
                                                          "-f", "ass", "-"])
                        converted.append(result.decode("utf-8-sig"))
                with self.subTest(effect=effect), patch("mtv.subtitle_file", side_effect=write_subtitles) as write:
                    render(audio, [image], [(0.8, 1, "Lyric")], root / "out.mp4", title="Title",
                           subtitle="Subtitle", author="Author", text_effect=effect)
                    opening = next(call.args[1] for call in write.call_args_list
                                   if call.args[0].name == "opening.srt")
                    self.assertEqual(opening[0][:2], (0, 1))
                    self.assertEqual(opening[0][2], '<font size="22">Title</font>\n'
                                                   '<font size="8">Subtitle</font>\n'
                                                   '\u00a0\n\u00a0\n'
                                                   '<font size="10">Author</font>')
                    self.assertIn(r"\N" + "\u00a0" + r"\N" + "\u00a0" + r"\N", converted[0])

    def test_display_replaces_each_punctuation_mark_without_changing_line_breaks(self):
        self.assertEqual(display_text("相逢，别离……\nHi! 再见..."), "相逢 别离  \nHi  再见   ")

    def test_display_limits_consecutive_punctuation_to_three_spaces(self):
        self.assertEqual(display_text("甲！！！！！！乙，。！？丙...……丁！ ？！\n！！！...！"),
                         "甲   乙   丙   丁    \n   ")

    def test_display_keeps_hyphen_slash_colon_and_middle_dot(self):
        self.assertEqual(display_text("歌名-副标题/版本：作者·制作，测试"), "歌名-副标题/版本：作者·制作 测试")

    def test_skip_directions_but_keep_repeats(self):
        self.assertEqual(lyrics("[Intro]\n又[声部]相逢\n\n又相逢"), ["又相逢", "又相逢"])

    def test_repeated_characters_require_separate_emissions(self):
        scores = np.log([[.99, .01], [.01, .99], [.99, .01], [.01, .99], [.99, .01]])
        self.assertEqual(ctc_spans(scores, [1, 1], 0), [(1, 2), (3, 4)])

    def test_overlapping_edit_is_rejected(self):
        with self.assertRaises(ValueError):
            validate([(1, 3, "甲"), (2, 4, "乙")], 5)

    def test_animated_webp_keeps_frame_delays_and_loops_until_static_webp(self):
        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            anim, still, audio, video = [root / n for n in ("anim.webp", "still.webp", "a.wav", "v.mp4")]
            def ff(*args):
                return subprocess.check_output([ffmpeg, "-v", "error", *args])
            ff("-f", "lavfi", "-i", "color=red:s=64x64:r=5:d=0.4",
               "-f", "lavfi", "-i", "color=blue:s=64x64:r=5:d=0.2",
               "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-r", "5", "-c:v", "libwebp_anim", str(anim))
            ff("-f", "lavfi", "-i", "color=white:s=64x64", "-frames:v", "1", str(still))
            ff("-f", "lavfi", "-i", "anullsrc", "-t", "2.4", str(audio))
            updates = []
            render(audio, [anim, still], [(2, 2.4, "字幕")], video, progress=updates.append)
            self.assertEqual((updates[0], updates[-1]), (0, 100))
            self.assertEqual(updates, sorted(updates))
            raw = ff("-i", str(video), "-vf", "crop=2:2:10:10", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
            rgb = np.frombuffer(raw, np.uint8).reshape(-1, 4, 3)[:, 0]
            self.assertEqual(len(rgb), 60)
            for frame in (1, 8, 16, 23):
                self.assertGreater(rgb[frame, 0], 200)
            for frame in (11, 26):
                self.assertGreater(rgb[frame, 2], 200)
            self.assertTrue((rgb[31:] > 220).all())

    def test_animated_gif_loops_during_render(self):
        from PIL import Image

        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            anim, audio, video = root / "anim.gif", root / "a.wav", root / "v.mp4"
            Image.new("RGB", (64, 64), "red").save(
                anim, save_all=True, append_images=[Image.new("RGB", (64, 64), "blue")],
                duration=[200, 300], loop=0)
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "anullsrc",
                            "-t", "1.2", str(audio)], check=True)
            render(audio, [anim], [(1, 1.2, "字幕")], video)
            raw = subprocess.check_output(
                [ffmpeg, "-v", "error", "-i", str(video), "-vf", "crop=2:2:10:10",
                 "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            rgb = np.frombuffer(raw, np.uint8).reshape(-1, 4, 3)[:, 0]
            self.assertEqual(len(rgb), 30)
            self.assertGreater(rgb[2, 0], 200)
            self.assertGreater(rgb[8, 2], 100)
            self.assertGreater(rgb[17, 0], 100)

    def test_mp4_asset_loops_and_does_not_mix_its_audio(self):
        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            asset, audio, video = root / "asset.mp4", root / "audio.wav", root / "output.mp4"
            subprocess.run(
                [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x64:r=5:d=0.4",
                 "-f", "lavfi", "-i", "color=blue:s=64x64:r=5:d=0.2",
                 "-f", "lavfi", "-i", "sine=frequency=440:duration=0.6",
                 "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
                 "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-bf", "0", "-c:a", "aac", str(asset)], check=True)
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "anullsrc",
                            "-t", "1.2", str(audio)], check=True)
            updates = []
            with patch.dict("mtv.ASPECT_RATIOS", {"竖屏 9:16": (90, 160)}):
                render(audio, [asset], [(1, 1.2, "字幕")], video, progress=updates.append)
            self.assertEqual((updates[0], updates[-1]), (0, 100))
            self.assertEqual(updates, sorted(updates))
            raw = subprocess.check_output(
                [ffmpeg, "-v", "error", "-i", str(video), "-vf", "crop=2:2:10:10",
                 "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            pixels = np.frombuffer(raw, np.uint8).reshape(-1, 4, 3)[:, 0]
            self.assertEqual(len(pixels), 30)
            for frame in (2, 8, 17, 23):
                self.assertGreater(pixels[frame, 0], 200)
            for frame in (12, 27):
                self.assertGreater(pixels[frame, 2], 200)
            sound = subprocess.check_output(
                [ffmpeg, "-v", "error", "-i", str(video), "-map", "0:a:0", "-f", "s16le", "-"])
            self.assertLessEqual(np.abs(np.frombuffer(sound, np.int16).astype(int)).max(), 1)
            still = root / "still.png"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=green:s=64x64",
                            "-frames:v", "1", str(still)], check=True)
            with patch.dict("mtv.ASPECT_RATIOS", {"竖屏 9:16": (90, 160)}):
                render(audio, [asset, still], [(1, 1.2, "字幕")], video,
                       image_changes=[(.6, still)], transition="交叉淡化")
            raw = subprocess.check_output(
                [ffmpeg, "-v", "error", "-i", str(video), "-vf", "crop=2:2:10:10",
                 "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            pixels = np.frombuffer(raw, np.uint8).reshape(-1, 4, 3)[:, 0]
            self.assertEqual(len(pixels), 30)
            self.assertGreater(pixels[3, 0], 200)
            self.assertGreater(pixels[-1, 1], 100)

    def test_blended_render_preserves_length_and_fades_only_the_title(self):
        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio, video = root / "audio.wav", root / "out.mp4"
            def ff(*args):
                return subprocess.check_output([ffmpeg, "-v", "error", *args])
            ff("-f", "lavfi", "-i", "anullsrc", "-t", "3", str(audio))
            images = []
            for color in ("black", "red", "white"):
                image = root / (color + ".png")
                ff("-f", "lavfi", "-i", "color=" + color, "-frames:v", "1", str(image))
                images.append(image)
            render(audio, images, [(2.5, 3, "歌词")], video, title="相逢",
                   transition="交叉淡化", tone="黑白", text_effect="淡入淡出")
            def frame(seconds):
                raw = ff("-ss", str(seconds), "-i", str(video), "-frames:v", "1",
                         "-vf", "scale=108:192", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
                return np.frombuffer(raw, np.uint8).reshape(192, 108, 3).astype(int)
            self.assertAlmostEqual(duration(video), 3, places=2)
            self.assertLess(frame(0).max(), 10)
            self.assertGreater(frame(.8)[65:130].max(), 100)
            mid = frame(1.52)[10, 10]
            self.assertLess(mid.max() - mid.min(), 3)
            self.assertLess(10, mid.mean())
            self.assertLess(mid.mean(), frame(2)[10, 10].mean() - 10)
            self.assertGreater(frame(2.96)[10, 10].mean(), 220)

    def test_corner_color_uses_random_light_palette_in_ass_bgr_order(self):
        from mtv import corner_color
        self.assertTrue(all(min(component for component in color) >= 160 for color in CORNER_COLORS))
        with patch("mtv.random.choice", return_value=(255, 192, 203)):
            self.assertEqual(corner_color(), "&H00CBC0FF")

    def test_timeline_time_formats_and_parses_mm_ss_x(self):
        self.assertEqual(timeline_time(0.5), "00:00.5")
        self.assertEqual(timeline_time(65.27), "01:05.3")
        self.assertEqual(timeline_time(3599.96), "60:00.0")
        self.assertAlmostEqual(parse_timeline_time("00:00.5"), 0.5)
        self.assertAlmostEqual(parse_timeline_time("01:05.3"), 65.3)
        self.assertAlmostEqual(parse_timeline_time("1:02:03.4"), 3723.4)
        self.assertAlmostEqual(parse_timeline_time("12.5"), 12.5)
        for invalid in ("", "00:60.0", "abc", "-1.0"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_timeline_time(invalid)

    def test_timeline_part_uses_selection_position_in_three_equal_parts(self):
        self.assertEqual(timeline_part(0, 2, 9), "1/3")
        self.assertEqual(timeline_part(3, 5, 9), "2/3")
        self.assertEqual(timeline_part(7, 9, 9), "3/3")

    def test_clip_export_trims_video_and_shows_title_and_part_at_top_corners(self):
        ffmpeg = tool("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio, image, video = root / "audio.wav", root / "image.png", root / "out.mp4"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "anullsrc",
                            "-t", "6", str(audio)], check=True)
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64",
                            "-frames:v", "1", str(image)], check=True)
            with patch.dict("mtv.ASPECT_RATIOS", {"竖屏 9:16": (270, 480)}):
                render(audio, [image], [(3, 4, "歌词")], video, title="歌名", part_label="2/3",
                       clip_start=2.5, clip_end=4.0)
            self.assertAlmostEqual(duration(video), 1.5, places=2)
            raw = subprocess.check_output(
                [ffmpeg, "-v", "error", "-i", str(video), "-frames:v", "1",
                 "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            frame = np.frombuffer(raw, np.uint8).reshape(480, 270, 3)
            self.assertGreater(frame[:80, :120].max(), 50)
            self.assertGreater(frame[:80, 150:].max(), 50)
