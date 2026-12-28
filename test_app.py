"""Regression checks for the form, bundled model and prediction validation.

Run from the repository root with python -m unittest test_app.
"""
import unittest

from app import app


class CropVistaTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.form = dict(
            season="Kharif", crop="Rice", area="10", rainfall="140",
            temperature="24", pH="6", nitrogen="20",
        )

    def test_form_and_about_page(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"/about", home.data)
        self.assertIn(b"select.js", home.data)
        with self.client.get("/static/assets/js/select.js") as script:
            self.assertEqual(script.status_code, 200)
        self.assertIn(b"About Crop Vista", self.client.get("/about").data)

    def test_prediction_uses_bundled_model(self):
        result = self.client.post("/predict", data=self.form)
        self.assertEqual(result.status_code, 200)
        self.assertIn(b"Rice", result.data)
        self.assertRegex(result.data, rb"[0-9]+(?:\.[0-9]+)? Tonnes")

    def test_invalid_inputs_are_rejected(self):
        for key, value in [
            ("area", "0"), ("area", "-2"), ("area", "nan"),
            ("temperature", "hot"), ("rainfall", "inf"),
            ("crop", "unknown"), ("season", "unknown"),
        ]:
            with self.subTest(key=key, value=value):
                response = self.client.post("/predict", data={**self.form, key: value})
                self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
