import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import api


class Smoke(unittest.TestCase):
    client = TestClient(api.app)

    def test_bad_input(self):
        self.assertEqual(
            self.client.post("/predict", files={"file": b"junk"}).status_code, 400
        )

    def test_inference(self):
        self.assertEqual(self.client.get("/health").json()["classes"], 15)
        buf = io.BytesIO()
        Image.new("RGB", (128, 128), "green").save(buf, "PNG")
        with patch("api.advise") as advice:
            data = self.client.post(
                "/predict?advice=false", files={"file": buf.getvalue()}
            ).json()
            self.assertIn("confidence", data)
            advice.assert_not_called()

    def test_unsure(self):
        buf = io.BytesIO()
        Image.new("RGB", (80, 80), "gray").save(buf, "PNG")
        with (
            patch("api.predict", return_value={"unsure": True}),
            patch("api.advise") as advice,
        ):
            self.assertTrue(
                self.client.post("/predict", files={"file": buf.getvalue()}).json()[
                    "unsure"
                ]
            )
            advice.assert_not_called()

    def test_advice(self):
        with patch("api.requests.post") as post:
            post.return_value.json.return_value = {
                "message": {
                    "content": api.json.dumps(dict.fromkeys(api.keys, "sample"))
                }
            }
            self.assertEqual(api.advise({})[0], "Qwen2.5 3B")
            self.assertEqual(post.call_args.kwargs["json"]["model"], "qwen2.5:3b")
            post.side_effect = api.requests.ConnectionError()
            self.assertIn("unavailable", api.advise({})[0])
