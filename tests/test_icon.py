"""Tests for the CPU icon preset (no model download / generation).

Run from repo root:  PYTHONPATH=src python -m unittest tests.test_icon
"""

import os
import sys
import unittest

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from PIL import Image, ImageDraw  # noqa: E402

from backend.icon import (  # noqa: E402
    build_icon_prompt,
    build_icon_setting,
    finalize_icon,
    load_icon_presets,
    white_to_alpha,
)


class TestIconPrompt(unittest.TestCase):
    def test_game_prompt(self):
        prompt = build_icon_prompt("magic sword")
        self.assertIn("single game icon of a magic sword", prompt)
        self.assertIn("pure solid white background", prompt)
        self.assertIn("no shadow", prompt)

    def test_styles(self):
        for style in ("game", "app", "3d", "pixel"):
            self.assertIn("cat", build_icon_prompt("cat", style))

    def test_bad_style_and_subject(self):
        with self.assertRaises(ValueError):
            build_icon_prompt("cat", "nope")
        with self.assertRaises(ValueError):
            build_icon_prompt("  ")

    def test_presets_file_loads(self):
        presets = load_icon_presets()
        self.assertIn("game", presets["styles"])
        self.assertIn("openvino-turbo", presets["engines"])


class TestIconSetting(unittest.TestCase):
    def test_openvino_turbo_default(self):
        s = build_icon_setting("treasure chest", seed=42)
        self.assertTrue(s.use_openvino)
        self.assertFalse(s.use_lcm_lora)
        self.assertEqual(
            s.openvino_lcm_model_id, "rupeshs/sdxl-turbo-openvino-int8"
        )
        self.assertTrue(s.use_tiny_auto_encoder)
        self.assertEqual((s.image_width, s.image_height), (512, 512))
        self.assertEqual(s.inference_steps, 2)
        self.assertEqual(s.guidance_scale, 1.0)
        self.assertTrue(s.use_seed)
        self.assertEqual(s.seed, 42)
        self.assertFalse(s.lora.enabled)

    def test_lightning_engine(self):
        s = build_icon_setting("gem", engine="openvino-lightning")
        self.assertIn("SDXL-Lightning", s.openvino_lcm_model_id)

    def test_civitai_engine_without_lora_file(self):
        s = build_icon_setting(
            "gem",
            engine="civitai-lcm-lora",
            lora_path="lora_models/__does_not_exist__.safetensors",
        )
        self.assertFalse(s.use_openvino)
        self.assertTrue(s.use_lcm_lora)
        self.assertEqual(s.lcm_lora.lcm_lora_id, "latent-consistency/lcm-lora-sdxl")
        self.assertFalse(s.lora.enabled)

    def test_bad_engine(self):
        with self.assertRaises(ValueError):
            build_icon_setting("gem", engine="nope")


class TestIconPostprocess(unittest.TestCase):
    def _sample(self):
        im = Image.new("RGBA", (200, 200), (255, 255, 255, 255))
        d = ImageDraw.Draw(im)
        d.ellipse([50, 50, 150, 150], fill=(255, 0, 0, 255))
        d.ellipse([90, 90, 110, 110], fill=(255, 255, 255, 255))
        return im

    def test_white_to_alpha_keeps_inner_white(self):
        im = white_to_alpha(self._sample())
        self.assertEqual(im.getpixel((5, 5))[3], 0)      # background
        self.assertEqual(im.getpixel((70, 100))[3], 255)  # icon body
        self.assertEqual(im.getpixel((100, 100))[3], 255)  # inner white

    def test_finalize_upscales_and_transparent(self):
        im = finalize_icon(self._sample(), transparent=True, output_size=1024)
        self.assertEqual(im.size, (1024, 1024))
        self.assertEqual(im.getpixel((10, 10))[3], 0)

    def test_dirty_corner_artifact_removed(self):
        im = self._sample()
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 45, 45], fill=(95, 120, 125, 255))  # grey-teal smudge
        out = white_to_alpha(im)
        self.assertEqual(out.getpixel((10, 10))[3], 0)
        self.assertEqual(out.getpixel((70, 100))[3], 255)

    def test_finalize_gradient_default(self):
        im = finalize_icon(self._sample(), output_size=512)
        self.assertEqual(im.getpixel((10, 10))[3], 255)
        self.assertNotEqual(im.getpixel((10, 10))[:3], (255, 255, 255))
        self.assertNotEqual(
            im.getpixel((10, 10))[:3], im.getpixel((500, 500))[:3]
        )

    def test_finalize_opaque(self):
        im = finalize_icon(self._sample(), background='white', output_size=512)
        self.assertEqual(im.size, (512, 512))
        self.assertEqual(im.getpixel((10, 10))[3], 255)


if __name__ == "__main__":
    unittest.main()
