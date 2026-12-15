"""Offline regression tests for safe base staging and actionable error reporting."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vton.catvton_worker import BASE_MODEL, BASE_FILES, image_size, prepare_base_checkpoint
from vton.catvton_backend import summarize_failure


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.snapshot = self.root / "source"
        self.dest = self.root / "staged"
        for source in BASE_FILES:
            file = self.snapshot / source
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps({"in_channels": 9}) if source == "unet/config.json" else "fixture", encoding="utf-8")
        # The legacy unsafe-format file must not be copied even if it exists.
        (self.snapshot / "unet/diffusion_pytorch_model.bin").write_bytes(b"legacy")
        self.download = Mock(return_value=str(self.snapshot))

    def test_selects_only_fp16_safetensors_and_config(self):
        result = prepare_base_checkpoint(self.dest, self.download)
        self.assertEqual(result, str(self.dest))
        self.download.assert_called_once_with(repo_id=BASE_MODEL, allow_patterns=list(BASE_FILES))
        self.assertTrue((self.dest / "unet/diffusion_pytorch_model.safetensors").is_file())
        self.assertTrue((self.dest / "safety_checker/model.safetensors").is_file())
        self.assertEqual(set(p.relative_to(self.dest).as_posix() for p in self.dest.rglob("*") if p.is_file()),
                         set(BASE_FILES.values()))
        self.assertFalse(list(self.dest.rglob("*.bin")))
        # Sources are left untouched.
        self.assertTrue((self.snapshot / "unet/diffusion_pytorch_model.fp16.safetensors").is_file())

    def test_cross_drive_copy_fallback(self):
        with patch("vton.catvton_worker.os.link", side_effect=OSError("different volume")):
            prepare_base_checkpoint(self.dest, self.download)
        for source, destination in BASE_FILES.items():
            self.assertEqual((self.snapshot / source).read_bytes(), (self.dest / destination).read_bytes())

    def test_missing_checkpoint_fails_without_pickle_fallback(self):
        (self.snapshot / "unet/diffusion_pytorch_model.fp16.safetensors").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing required model file"):
            prepare_base_checkpoint(self.dest, self.download)

    def test_wrong_architecture_fails(self):
        (self.snapshot / "unet/config.json").write_text('{"in_channels": 4}')
        with self.assertRaisesRegex(RuntimeError, "9-channel"):
            prepare_base_checkpoint(self.dest, self.download)

    def test_explicit_low_vram_mode_only(self):
        with patch.dict(os.environ, {"CATVTON_LOW_VRAM": "1"}):
            self.assertEqual(image_size(), (512, 768))
        with patch.dict(os.environ, {"CATVTON_LOW_VRAM": "0"}):
            self.assertEqual(image_size(), (768, 1024))

    def test_diagnostics_show_stage_and_actual_error_first(self):
        stderr = ("FutureWarning: noise\nFetching files...\n"
                  "CATVTON_STAGE: Loading CatVTON diffusion pipeline\n"
                  "CATVTON_ERROR: OutOfMemoryError: CUDA out of memory\n"
                  "Traceback...\nCUDA out of memory")
        msg = summarize_failure(stderr, "", "outputs/worker.log")
        self.assertIn("Loading CatVTON diffusion pipeline: OutOfMemoryError: CUDA out of memory", msg)
        self.assertIn("CATVTON_LOW_VRAM=1", msg)
        self.assertIn("outputs/worker.log", msg)
        self.assertNotIn("FutureWarning", msg)

    def test_legacy_worker_reports_last_error(self):
        msg = summarize_failure("FutureWarning...\nTraceback...\nImportError: cannot import name 'X'", "", "log")
        self.assertIn("ImportError: cannot import name 'X'", msg)
        self.assertIn("dependencies", msg)
        self.assertNotIn("FutureWarning", msg)

if __name__ == "__main__":
    unittest.main()
