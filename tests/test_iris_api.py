"""Tests for the Iris-3B OpenAI-compatible API (no model download / generation).

Run from repo root:
  IRIS_MODEL_ID=rupeshs/iris-3b-int8-ov IRIS_WARMUP=0 PYTHONPATH=src python -m unittest tests.test_iris_api
"""

import os
import sys
import unittest

os.environ["IRIS_MODEL_ID"] = "rupeshs/iris-3b-int8-ov"
os.environ["IRIS_WARMUP"] = "0"
os.environ.pop("SANA_MODEL_ID", None)

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from fastapi.testclient import TestClient  # noqa: E402

from backend.api import openai_images  # noqa: E402


class TestIrisApiConfig(unittest.TestCase):
    def test_backend_selected(self):
        self.assertTrue(openai_images.USE_IRIS)
        self.assertFalse(openai_images.USE_SANA)
        self.assertEqual(openai_images.BACKEND_NAME, "Iris-3B")
        self.assertEqual(openai_images.HUB_MODEL_ID, "rupeshs/iris-3b-int8-ov")
        self.assertEqual(openai_images.DEFAULT_STEPS, 4)
        self.assertEqual(openai_images.MIN_STEPS, 1)
        self.assertEqual(openai_images.MAX_STEPS, 4)

    def test_size_must_be_1024(self):
        self.assertEqual(openai_images._parse_size("1024x1024"), (1024, 1024))
        self.assertEqual(openai_images._parse_size("auto"), (1024, 1024))
        with self.assertRaises(ValueError):
            openai_images._parse_size("512x512")

    def test_steps_range(self):
        self.assertEqual(openai_images._resolve_steps(4, None), 4)
        self.assertEqual(openai_images._resolve_steps(None, "hd"), 4)
        with self.assertRaises(ValueError):
            openai_images._resolve_steps(5, None)


class TestIrisApiRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(openai_images.app)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["backend"], "iris")
        self.assertEqual(payload["model"], "iris-3b")
        self.assertEqual(payload["size"], "1024x1024")
        self.assertEqual(payload["tasks"], ["text_to_image"])

    def test_root_omits_edit_routes(self):
        payload = self.client.get("/").json()
        self.assertEqual(payload["generations"], "/v1/images/generations")
        self.assertNotIn("edits", payload)

    def test_models_include_iris_aliases(self):
        payload = self.client.get("/v1/models").json()
        ids = {item["id"] for item in payload["data"]}
        self.assertIn("iris-3b", ids)
        self.assertIn("rupeshs/iris-3b-int8-ov", ids)

    def test_rejects_unsupported_size(self):
        response = self.client.post(
            "/v1/images/generations",
            json={"prompt": "a red fox", "size": "512x512"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("1024x1024", response.json()["error"]["message"])

    def test_rejects_edits(self):
        response = self.client.post(
            "/v1/images/edits",
            json={"prompt": "make it night", "image": "aaaa"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("text to image", response.json()["error"]["message"])


if __name__ == "__main__":
    unittest.main()
