import unittest
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mtv import ctc_spans, display_text, duration, lyrics, render, subtitle_file, tool, validate


class TimelineTests(unittest.TestCase):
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
                with self.subTest(effect=effect), patch("mtv.subtitle_file", wraps=subtitle_file) as write:
                    render(audio, [image], [(0.8, 1, "Lyric")], root / "out.mp4", title="Title",
                           subtitle="Subtitle", author="Author", text_effect=effect)
                    opening = next(call.args[1] for call in write.call_args_list
                                   if call.args[0].name == "opening.srt")
                    self.assertEqual(opening[0][2], '<font size="22">Title</font>\n'
                                                   '<font size="8">Subtitle</font>\n'
                                                   '<font size="10">Author</font>')

    def test_display_replaces_each_punctuation_mark_without_changing_line_breaks(self):
        self.assertEqual(display_text("相逢，别离……\nHi! 再见..."), "相逢 别离  \nHi  再见   ")

    def test_display_limits_consecutive_punctuation_to_three_spaces(self):
        self.assertEqual(display_text("甲！！！！！！乙，。！？丙...……丁！ ？！\n！！！...！"),
                         "甲   乙   丙   丁    \n   ")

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
            render(audio, [anim, still], [(2, 2.4, "字幕")], video)
            raw = ff("-i", str(video), "-vf", "crop=2:2:10:10", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
            rgb = np.frombuffer(raw, np.uint8).reshape(-1, 4, 3)[:, 0]
            self.assertEqual(len(rgb), 60)
            for frame in (1, 8, 16, 23):
                self.assertGreater(rgb[frame, 0], 200)
            for frame in (11, 26):
                self.assertGreater(rgb[frame, 2], 200)
            self.assertTrue((rgb[31:] > 220).all())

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
            render(audio, images, [(2.5, 3, "歌词")], video, title="相逢", motion="静止",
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
