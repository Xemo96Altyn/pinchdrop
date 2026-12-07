"""Tests for conservative, opt-in background extension."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fill_splats import _fields, fill_splats, main


def scene(rear=False):
    x, y = np.meshgrid(np.linspace(-0.64, 0.64, 65), np.linspace(-0.48, 0.48, 49))
    foreground = np.abs(x) < 0.1
    z = np.where(foreground, 2.0, 4.0)
    pos = np.stack((x * z, y * z, z), -1).reshape(-1, 3).astype("<f4")
    records = np.zeros((pos.shape[0], 32), np.uint8)
    records[:, :12] = pos.view(np.uint8).reshape(-1, 12)
    records[:, 12:24] = np.full_like(pos, 0.025).view(np.uint8).reshape(-1, 12)
    records[:, 24:28] = np.where(foreground.reshape(-1, 1), [220, 40, 30, 240], [30, 100, 180, 240])
    records[:, 28:32] = [255, 128, 128, 128]
    if rear:
        layer = records[foreground.ravel()].copy()
        pos = _fields(layer, 0, 3) * 2
        layer[:, :12] = pos.astype("<f4").view(np.uint8).reshape(-1, 12)
        layer[:, 24:27] = [30, 100, 180]
        records = np.concatenate((records, layer))
    return records


class FillTests(unittest.TestCase):
    def test_appends_only_background_behind_foreground_and_preserves_source(self):
        original = scene()
        saved = original.copy()
        result = fill_splats(original, resolution=65, radius=8)
        np.testing.assert_array_equal(original, saved)
        np.testing.assert_array_equal(result[:len(original)], original)
        added = result[len(original):]
        self.assertGreater(len(added), 0)
        positions = _fields(added, 0, 3)
        np.testing.assert_allclose(positions[:, 2], 4)
        self.assertTrue((np.abs(positions[:, 0] / positions[:, 2]) < 0.1).all())
        np.testing.assert_array_equal(added[:, 24:32], np.tile([30, 100, 180, 240, 255, 128, 128, 128], (len(added), 1)))
        scales = _fields(added, 12, 3)
        self.assertTrue(((scales >= 0.025) & (scales <= 0.05)).all())

    def test_native_hidden_layer_is_not_duplicated(self):
        original = scene(rear=True)
        np.testing.assert_array_equal(fill_splats(original, resolution=65), original)

    def test_no_fill_on_flat_surface_or_small_depth_changes(self):
        for depth in (4, 3.8):
            original = scene()
            pos = _fields(original, 0, 3)
            uv = pos[:, :2] / pos[:, 2:3]
            z = np.where(pos[:, 2] == 2, depth, 4)
            pos = np.column_stack((uv * z[:, None], z)).astype("<f4")
            original[:, :12] = pos.view(np.uint8).reshape(-1, 12)
            np.testing.assert_array_equal(fill_splats(original, resolution=65), original)

    def test_radius_and_budget_bound_extension(self):
        original = scene()
        small = fill_splats(original, resolution=65, radius=1)
        large = fill_splats(original, resolution=65, radius=8)
        self.assertGreater(len(large), len(small))
        bounded = fill_splats(original, resolution=65, max_added=7)
        self.assertEqual(len(bounded), len(original) + 7)
        np.testing.assert_array_equal(fill_splats(original, max_added=0), original)

    def test_isolated_far_outlier_cannot_seed_fill(self):
        original = scene()
        pos = _fields(original, 0, 3)
        uv = pos[:, :2] / pos[:, 2:3]
        z = np.full(len(pos), 2.0)
        z[len(z) // 2] = 4
        pos = np.column_stack((uv * z[:, None], z)).astype("<f4")
        original[:, :12] = pos.view(np.uint8).reshape(-1, 12)
        np.testing.assert_array_equal(fill_splats(original, resolution=65), original)

    def test_no_fill_into_empty_cells_or_from_transparent_sources(self):
        original = scene()
        pos = _fields(original, 0, 3)
        original = original[np.abs(pos[:, 1] / pos[:, 2]) > 0.06]
        result = fill_splats(original, resolution=65)
        added = _fields(result[len(original):], 0, 3)
        self.assertTrue((np.abs(added[:, 1] / added[:, 2]) >= 0.06 - 1e-6).all())
        original[:, 27] = 0
        np.testing.assert_array_equal(fill_splats(original), original)

    def test_invalid_geometry_and_degenerate_clouds_are_safe(self):
        for value in (np.nan, np.inf, -1, 0):
            original = scene()
            pos = _fields(original, 0, 3)
            pos[:, 2] = value
            original[:, :12] = pos.astype("<f4").view(np.uint8).reshape(-1, 12)
            np.testing.assert_array_equal(fill_splats(original), original)
        empty = np.empty((0, 32), np.uint8)
        self.assertEqual(fill_splats(empty).shape, (0, 32))
        np.testing.assert_array_equal(fill_splats(scene()[:1]), scene()[:1])

    def test_scale_growth_stays_finite_for_extreme_anisotropic_donors(self):
        original = scene()
        scales = _fields(original, 12, 3)
        scales[:] = [np.finfo(np.float32).max, 0.0001, 0.0001]
        original[:, 12:24] = scales.view(np.uint8).reshape(-1, 12)
        with np.errstate(over="raise", invalid="raise"):
            result = fill_splats(original, resolution=65)
        self.assertGreater(len(result), len(original))
        self.assertTrue(np.isfinite(_fields(result, 12, 3)).all())

    def test_cli_roundtrip_and_rejects_malformed_or_inplace_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / "in.splat", Path(directory) / "out.splat"
            original = scene()
            original.tofile(source)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(source), "-o", str(target), "--resolution", "65"]), 0)
            result = np.fromfile(target, np.uint8).reshape(-1, 32)
            np.testing.assert_array_equal(result[:len(original)], original)
            self.assertGreater(len(result), len(original))
            for args in ([str(source), "-o", str(source)],
                         [str(source), "-o", str(target), "--radius", "0"]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(args)
            self.assertEqual(source.read_bytes(), original.tobytes())
            alias = Path(directory) / "alias.splat"
            os.link(source, alias)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([str(source), "-o", str(alias)])
            self.assertEqual(source.read_bytes(), original.tobytes())
            source.write_bytes(b"broken")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([str(source), "-o", str(target)])


if __name__ == "__main__":
    unittest.main()
