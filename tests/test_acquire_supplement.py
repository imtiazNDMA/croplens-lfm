import unittest

from PIL import Image, ImageDraw

from acquire_supplement import SOURCES, dhash, is_near
from shortcut_checks import as_words


class SupplementTests(unittest.TestCase):
    def test_duplicate_filter_catches_transformed_photos(self):
        image = Image.new("RGB", (224, 224), "white")
        draw = ImageDraw.Draw(image)
        draw.polygon([(12, 15), (182, 42), (83, 200)], fill="black")
        known = as_words([dhash(image)])
        for operation in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.ROTATE_90):
            self.assertTrue(is_near(image.transpose(operation), known, threshold=0))
        self.assertFalse(is_near(Image.new("RGB", (224, 224), "white"), known, threshold=0))
        self.assertFalse(is_near(image, as_words([])))

    def test_only_unambiguous_existing_labels_are_mapped(self):
        self.assertEqual(SOURCES["sugarcane"]["label_mapping"], {"Healthy": "sugarcane_healthy"})
        self.assertEqual(SOURCES["plantdoc"]["label_mapping"], {"Corn Gray leaf spot": "maize_gray_leaf_spot"})


if __name__ == "__main__":
    unittest.main()
