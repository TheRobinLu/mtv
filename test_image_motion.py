import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from image_motion import EFFECTS, FRAMES, Motion, export_webp


class MotionTests(unittest.TestCase):
    def test_mask_and_loop_for_each_effect(self):
        rng = np.random.default_rng(12)
        photo = Image.fromarray(rng.integers(0, 180, (100, 160, 3), dtype=np.uint8)).convert("RGBA")
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((35, 18, 131, 80), fill=255)
        outside = np.asarray(mask) == 0
        with tempfile.TemporaryDirectory() as tmp:
            for effect in EFFECTS:
                with self.subTest(effect=effect):
                    animation = Motion(photo, mask, effect, 90)
                    a, b = animation.frame(0), animation.frame(10)
                    self.assertFalse(np.array_equal(a, b))
                    np.testing.assert_array_equal(np.asarray(b)[outside], np.asarray(photo)[outside])
                    np.testing.assert_array_equal(a, animation.frame(FRAMES))
                    path = Path(tmp) / "动效.webp"
                    export_webp(animation, path)
                    with Image.open(path) as output:
                        self.assertTrue(output.is_animated)
                        self.assertEqual(output.info["loop"], 0)
                        ms = 0
                        for i in range(output.n_frames):
                            output.seek(i)
                            output.load()
                            ms += output.info["duration"]
                        self.assertAlmostEqual(ms, 4000, delta=3)

    def test_empty_selection(self):
        with self.assertRaises(ValueError):
            Motion(Image.new("RGBA", (20, 20)), Image.new("L", (20, 20)), EFFECTS[0], 70)
