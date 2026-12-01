import unittest

import httpx

from photo_check_client import PhotoCheckClient


class PhotoClientTests(unittest.TestCase):
    def test_reuses_independent_route_and_validates_response(self):
        def handle(request):
            self.assertEqual(request.url.path, "/api/crop-classification/check")
            self.assertIn(b"Auto", request.content)
            return httpx.Response(200, json={"status": "passed", "identified_crop": "Rice", "quality": []})
        client = PhotoCheckClient("http://127.0.0.1:9988", httpx.Client(transport=httpx.MockTransport(handle)))
        self.assertEqual(client(b"photo", None)["identified_crop"], "Rice")

    def test_public_targets_and_invalid_responses_are_refused(self):
        for url in ("https://example.com", "http://8.8.8.8", "http://user:password@localhost", "file:///tmp/service"):
            with self.assertRaises(ValueError):
                PhotoCheckClient(url)
        for body in ({"status": "passed"}, {"status": "passed", "identified_crop": "Banana"}):
            client = PhotoCheckClient("http://localhost", httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))))
            with self.assertRaises(ValueError):
                client(b"photo", None)


if __name__ == "__main__":
    unittest.main()
