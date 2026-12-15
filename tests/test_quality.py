"""Offline behavioral regression tests; test doubles do not run diffusion."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from PIL import Image, ImageDraw
from vton import quality_backend as qb
from integration.pipeline import run_tryon, category_for_outfit, garment_options_for_collection


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.person = self.root / "person.png"
        self.garment = self.root / "garment.png"
        self.generated = self.root / "result.png"
        for path, rgb in [(self.person, "red"), (self.garment, "green"), (self.generated, "lime")]:
            image = Image.new("RGB", (200, 300), "gray")
            ImageDraw.Draw(image).rectangle((50, 60, 150, 260), fill=rgb)
            image.save(path)
    def tearDown(self):
        self.tmp.cleanup()
    def test_dress_region(self):
        self.assertEqual(category_for_outfit("Dress"), "Dress")
        self.assertEqual(category_for_outfit("Gown"), "Dress")
        self.assertEqual(category_for_outfit("Jeans"), "Lower-body")
        self.assertEqual(category_for_outfit("Shirt"), "Upper-body")
        self.assertIn("Dress", garment_options_for_collection("All types"))
    def test_garment_type_mandatory(self):
        result = run_tryon(str(self.person), str(self.garment), None)
        self.assertIsNone(result[0])
        self.assertIn("Select a garment type", result[2])
    def test_cloud_consent(self):
        with patch.object(qb, "cloud_generate") as call:
            result = run_tryon(str(self.person), str(self.garment), "Dress", qb.CLOUD, False)
        call.assert_not_called()
        self.assertIsNone(result[0])
        self.assertIn("consent", result[2])
    def test_cloud_region_dispatch(self):
        with patch.object(qb, "cloud_generate", return_value=str(self.generated)) as call:
            result = run_tryon(str(self.person), str(self.garment), "Dress", qb.CLOUD, True, 50, 42)
        call.assert_called_once_with(str(self.person), str(self.garment), "Dress", 50, 42)
        self.assertEqual(result[0], str(self.generated))
        self.assertEqual(result[0], result[1])
        self.assertIsNone(result[3])
    def test_local_mask_and_result(self):
        with patch("vton.catvton_backend.generate", return_value=(str(self.generated), str(self.garment))) as call:
            result = run_tryon(str(self.person), str(self.garment), "Dress", qb.LOCAL, False)
        self.assertEqual(result[0], str(self.generated))
        self.assertEqual(result[3], str(self.garment))
        self.assertEqual(call.call_args.args[2], "Dress")
    def test_model_failure_no_fallback(self):
        with patch("vton.catvton_backend.generate", side_effect=RuntimeError("CUDA unavailable")):
            result = run_tryon(str(self.person), str(self.garment), "Dress")
        self.assertIsNone(result[0])
        self.assertIn("CUDA unavailable", result[2])
        self.assertIsNone(result[1])
    def test_unchanged_and_blank_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "unchanged"):
            qb.validate_result(self.person, self.person)
        blank = self.root / "blank.png"
        Image.new("RGB", (200, 300), "black").save(blank)
        with self.assertRaisesRegex(RuntimeError, "blank"):
            qb.validate_result(self.person, blank)
    def test_remote_payload(self):
        # Assert that the automatic mask layer and overall garment category are sent.
        client = Mock()
        client.view_api.return_value = {"named_endpoints": {"/submit_function": {}}}
        client.submit.return_value.result.return_value = str(self.generated)
        def handle_file(p):
            return p
        with patch("gradio_client.Client", return_value=client), patch("gradio_client.handle_file", side_effect=handle_file), patch.object(qb, "OUTPUT_DIR", self.root):
            name = qb.cloud_generate(str(self.person), str(self.garment), "Dress", 50, 42)
        self.assertTrue(Path(name).exists())
        args, kwargs = client.submit.call_args
        self.assertEqual(args[2], "overall")
        self.assertEqual(args[6], "result only")
        self.assertEqual(len(args[0]["layers"]), 1)
        self.assertEqual(kwargs["api_name"], "/submit_function")

if __name__ == "__main__":
    unittest.main()
