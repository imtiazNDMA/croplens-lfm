import io
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from serve_demo import create_app, MAX_UPLOAD


class FakePredictor:
    version = "fixture"
    labels = ["maize_healthy"]

    def predict(self, image):
        return {"label": "maize_healthy", "answer": {"crop": "Maize", "condition": "healthy"}, "raw": "fixture"}


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(FakePredictor())
        self.app.state.photo_check = lambda content, picked: {"status": "passed", "identified_crop": "Maize", "quality": [], "crop_mismatch": False}
        self.client = TestClient(self.app, base_url="http://localhost")

    def image(self, size=(32, 32)):
        stream = io.BytesIO()
        Image.new("RGB", size, "green").save(stream, "PNG")
        return stream.getvalue()

    def test_page_health_and_real_image_request(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertTrue(self.client.get("/health").json()["experimental"])
        response = self.client.post("/predict", content=self.image(), headers={"X-Crop": "Maize"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["condition"], "healthy")
        self.assertEqual(response.json()["model_version"], "fixture")

    def test_missing_corrupt_and_oversized_requests_are_rejected(self):
        for payload, expected in ((b"", 400), (b"not an image", 400), (b"x" * (MAX_UPLOAD + 1), 413)):
            self.assertEqual(self.client.post("/predict", content=payload).status_code, expected)
        self.assertEqual(self.client.post("/predict", content=self.image()).status_code, 200)

    def test_gpu_requests_are_serialized_and_untrusted_host_is_rejected(self):
        self.app.state.inference_gate.acquire()
        try:
            self.assertEqual(self.client.post("/predict", content=self.image()).status_code, 429)
        finally:
            self.app.state.inference_gate.release()
        self.assertEqual(self.client.get("/health", headers={"host": "untrusted.example"}).status_code, 400)

    def test_invalid_model_output_is_an_error_not_a_prediction(self):
        predictor = FakePredictor()
        predictor.predict = lambda image: {"label": "INVALID", "answer": None, "raw": "bad"}
        app = create_app(predictor)
        app.state.photo_check = self.app.state.photo_check
        client = TestClient(app, base_url="http://localhost")
        self.assertEqual(client.post("/predict", content=self.image(), headers={"X-Crop": "Maize"}).status_code, 502)

    def test_unsupported_and_nonplant_photos_never_reach_condition_model(self):
        for check in ({"status": "passed", "identified_crop": "Rice", "quality": []},
                      {"status": "not-a-plant", "identified_crop": None, "quality": []},
                      {"status": "unsupported-crop", "identified_crop": None, "quality": []},
                      {"status": "crop-unclear", "identified_crop": None, "quality": []},
                      {"status": "passed", "identified_crop": "Maize", "quality": ["blurred"]}):
            with self.subTest(check=check):
                self.app.state.photo_check = lambda content, picked: check
                response = self.client.post("/predict", content=self.image())
                self.assertEqual(response.status_code, 200)
                self.assertIsNone(response.json().get("condition"))
                self.assertNotEqual(response.json().get("status"), "screened")

    def test_crop_disagreement_withholds_the_condition(self):
        self.app.state.photo_check = lambda content, picked: {"status": "passed", "identified_crop": "Wheat", "quality": []}
        response = self.client.post("/predict", content=self.image())
        self.assertEqual(response.json().get("status"), "unsupported-crop")
        self.assertIsNone(response.json().get("condition"))

        predictor = FakePredictor()
        predictor.labels = ["maize_healthy", "wheat_healthy"]
        app = create_app(predictor, photo_check=self.app.state.photo_check)
        client = TestClient(app, base_url="http://localhost")
        result = client.post("/predict", content=self.image(), headers={"X-Crop": "Wheat"}).json()
        self.assertEqual(result["status"], "model-disagreement")
        self.assertIsNone(result["condition"])

    def test_missing_or_failed_photo_check_fails_closed(self):
        self.app.state.photo_check = None
        self.assertEqual(self.client.post("/predict", content=self.image()).status_code, 503)
        def unavailable(content, picked):
            raise RuntimeError("photo check unavailable")
        self.app.state.photo_check = unavailable
        self.assertEqual(self.client.post("/predict", content=self.image()).status_code, 503)

    def test_picked_crop_is_validated_and_photo_suggestion_cannot_change_it(self):
        self.assertEqual(self.client.post("/predict", content=self.image(), headers={"X-Crop": "Banana"}).status_code, 422)
        self.app.state.photo_check = lambda content, picked: {"status": "passed", "identified_crop": "Cotton", "quality": [], "crop_mismatch": True}
        result = self.client.post("/predict", content=self.image(), headers={"X-Crop": "Maize"}).json()
        self.assertEqual(result.get("status"), "screened")
        self.assertEqual(result.get("crop"), "Maize")
        self.assertIn("could not verify", result["message"])

    def test_auto_is_only_a_crop_suggestion_and_rice_selection_never_runs_model(self):
        result = self.client.post("/predict", content=self.image()).json()
        self.assertEqual(result["status"], "crop-confirmation-required")
        self.assertIsNone(result["condition"])
        self.app.state.photo_check = None
        result = self.client.post("/predict", content=self.image(), headers={"X-Crop": "Rice"}).json()
        self.assertEqual(result["status"], "unsupported-crop")
        self.assertIsNone(result["condition"])


if __name__ == "__main__":
    unittest.main()
