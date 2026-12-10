"""Tests for SDXL setup and cache detection in start_library.py."""
from pathlib import Path
import tempfile
import unittest

import start_library


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"stub")


class StartLibrarySdxlTests(unittest.TestCase):
    def test_wants_sdxl_inpaint_flags(self):
        self.assertFalse(start_library.wants_sdxl_inpaint([]))
        self.assertTrue(start_library.wants_sdxl_inpaint(["--fill-occlusions"]))
        self.assertTrue(
            start_library.wants_sdxl_inpaint(["--fill-occlusions", "--fill-mode", "inpaint"])
        )
        self.assertTrue(
            start_library.wants_sdxl_inpaint(["--fill-occlusions", "--fill-mode=inpaint"])
        )
        self.assertFalse(
            start_library.wants_sdxl_inpaint(["--fill-occlusions", "--fill-mode", "extend"])
        )
        self.assertFalse(
            start_library.wants_sdxl_inpaint(["--fill-occlusions", "--fill-mode=extend"])
        )
        self.assertFalse(
            start_library.wants_sdxl_inpaint(["--fill-occlusions", "--pipeline", "echo ok"])
        )
        self.assertFalse(
            start_library.wants_sdxl_inpaint(["--fill-occlusions", "--pipeline=echo"])
        )

    def test_has_cached_sdxl_weights_checks_complete_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            hf_home = Path(tmp)
            self.assertFalse(start_library.has_cached_sdxl_weights(str(hf_home)))

            snap = (
                hf_home
                / "hub"
                / start_library.SDXL_MODEL_REPO_DIR
                / "snapshots"
                / "rev1"
            )
            for rel in (
                "model_index.json",
                "scheduler/scheduler_config.json",
                "unet/config.json",
                "vae/config.json",
                "text_encoder/config.json",
                "text_encoder_2/config.json",
                "unet/diffusion_pytorch_model.fp16.safetensors",
                "vae/diffusion_pytorch_model.fp16.safetensors",
                "text_encoder/model.fp16.safetensors",
                "text_encoder_2/model.fp16.safetensors",
            ):
                _touch(snap / rel)

            self.assertTrue(start_library.has_cached_sdxl_weights(str(hf_home), prefer_fp16=True))
            self.assertFalse(start_library.has_cached_sdxl_weights(str(hf_home), prefer_fp16=False))
            self.assertTrue(start_library.has_cached_sdxl_weights(str(hf_home), prefer_fp16=None))

            for rel in (
                "unet/diffusion_pytorch_model.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
                "text_encoder/model.safetensors",
                "text_encoder_2/model.safetensors",
            ):
                _touch(snap / rel)
            self.assertTrue(start_library.has_cached_sdxl_weights(str(hf_home), prefer_fp16=False))


if __name__ == "__main__":
    unittest.main()
