"""Unit tests for Variant B occlusion inpainting, depth alignment, and Gaussian merging."""
import gc
import os
from pathlib import Path
import tempfile
from typing import NamedTuple
import unittest

import numpy as np
from plyfile import PlyData
import torch

import inpaint_scene
from inpaint_scene import (
    _prefill_masked_background,
    align_background_depth,
    attach_person_accessories,
    compute_context_crop,
    detect_depth_bridge_occluders,
    filter_semantic_masks_by_depth,
    merge_scene_gaussians,
    save_ply_fast,
)
import ply_to_splat


class _DummyGaussians(NamedTuple):
    mean_vectors: torch.Tensor
    singular_values: torch.Tensor
    quaternions: torch.Tensor
    colors: torch.Tensor
    opacities: torch.Tensor


class InpaintSceneTests(unittest.TestCase):
    def test_depth_bridge_detects_pillar_and_ignores_tilted_floor(self):
        v = np.linspace(0.0, 1.0, 128)[:, None]
        z_floor = 1.0 / (0.1 + 0.3 * v)
        z_map = np.broadcast_to(z_floor, (128, 128)).copy()
        # No occluder yet: pure tilted floor must yield zero false positives.
        self.assertFalse(detect_depth_bridge_occluders(z_map).any())

        # Add a central vertical pillar at z = 1.5 m in front of the floor.
        pillar = np.zeros((128, 128), dtype=bool)
        pillar[15:120, 52:76] = True
        z_map[pillar] = 1.5

        mask = detect_depth_bridge_occluders(z_map)
        self.assertGreater(mask[pillar].mean(), 0.90)
        self.assertFalse(mask[~pillar].any())

    def test_depth_bridge_ignores_flat_scene(self):
        z_map = np.full((128, 128), 5.0, dtype=np.float64)
        self.assertFalse(detect_depth_bridge_occluders(z_map).any())

    def test_depth_bridge_ignores_distant_building_against_sky(self):
        z_map = np.full((128, 128), 200.0, dtype=np.float64)
        fg = np.zeros((128, 128), dtype=bool)
        fg[24:112, 16:36] = True
        z_map[fg] = 1.6

        building = np.zeros((128, 128), dtype=bool)
        building[16:116, 78:112] = True
        z_map[building] = 30.0

        mask = detect_depth_bridge_occluders(z_map)
        self.assertGreater(mask[fg].mean(), 0.90)
        self.assertFalse(mask[building].any())

    def test_semantic_filter_uses_stricter_parallax_for_non_person(self):
        h, w = 128, 128
        yy, xx = np.mgrid[0:h, 0:w]
        z_map = np.full((h, w), 25.0, dtype=np.float64)
        obj = (yy >= 30) & (yy < 90) & (xx >= 40) & (xx < 80)
        # 1/7.6 - 1/25 = 0.0916: passes person threshold (0.08), fails non-person (0.25).
        z_map[obj] = 7.6

        car_rejected = filter_semantic_masks_by_depth([(obj, 3)], z_map)
        self.assertFalse(car_rejected.any())

        person_accepted = filter_semantic_masks_by_depth([(obj, 1)], z_map)
        self.assertTrue(person_accepted[obj].all())

        # only_labels={1} must skip non-person items even if very close.
        z_map[obj] = 1.5
        self.assertFalse(filter_semantic_masks_by_depth([(obj, 3)], z_map, only_labels={1}).any())
        self.assertTrue(filter_semantic_masks_by_depth([(obj, 3)], z_map).any())

    def test_semantic_depth_filter_accepts_standing_person_and_rejects_wall_poster(self):
        h, w = 128, 128
        yy, xx = np.mgrid[0:h, 0:w]
        # Background: upper wall at 6 m, lower floor sloping from 6 m down to 2 m at bottom.
        z_map = np.where(yy < 75, 6.0, 1.0 / (1.0 / 6.0 + (yy - 75) / 53.0 * (1.0 / 2.0 - 1.0 / 6.0)))

        # Standing person from y=25..110, x=48..80: feet at y~95..110 match floor depth (~2.6 m).
        person = (yy >= 25) & (yy < 110) & (xx >= 48) & (xx < 80)
        z_map[person] = 2.6

        # Flat wall poster on upper wall at y=20..50, x=12..34 with exact wall depth (6.0 m).
        poster = (yy >= 20) & (yy < 50) & (xx >= 12) & (xx < 34)

        accepted = filter_semantic_masks_by_depth([person, poster], z_map, depth_ratio=1.15)
        self.assertTrue(accepted[person].all())
        self.assertFalse(accepted[poster].any())

    def test_semantic_depth_filter_drops_distant_object_and_snaps_boundary(self):
        h, w = 128, 128
        yy, xx = np.mgrid[0:h, 0:w]
        z_map = np.full((h, w), 25.0, dtype=np.float64)

        # Distant car at 15 m against 25 m background: 1/15 - 1/25 = 0.0267 < 0.08 -> rejected.
        car = (yy >= 40) & (yy < 80) & (xx >= 80) & (xx < 118)
        z_map[car] = 15.0

        # Close person at 1.8 m with an oversized semantic mask spilling 3 px onto background.
        person_true = (yy >= 20) & (yy < 108) & (xx >= 24) & (xx < 56)
        person_oversized = (yy >= 17) & (yy < 108) & (xx >= 21) & (xx < 59)
        z_map[person_true] = 1.8

        accepted = filter_semantic_masks_by_depth([car, person_oversized], z_map)
        self.assertFalse(accepted[car].any())
        self.assertTrue(accepted[person_true].all())
        # Oversized upper/side spill into 25 m background must be trimmed away.
        spill = person_oversized & ~person_true
        self.assertLess(float(accepted[spill].mean()), 0.20)

    def test_compute_context_crop_pads_and_clamps(self):
        mask = np.zeros((600, 800), dtype=bool)
        mask[50:150, 700:790] = True
        y0, y1, x0, x1 = compute_context_crop(mask, 600, 800, min_pad_frac=0.45, min_pad_px=192)
        self.assertEqual(y0, 0)
        self.assertEqual(y1, 150 + 192)
        self.assertEqual(x0, 700 - 192)
        self.assertEqual(x1, 800)

    def test_prefill_masked_background_removes_foreground_and_preserves_unmasked(self):
        img = np.full((64, 64, 3), (30, 140, 210), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=bool)
        mask[20:44, 22:42] = True
        img[mask] = (240, 20, 20)

        filled = _prefill_masked_background(img, mask)
        self.assertTrue(np.array_equal(filled[~mask], img[~mask]))
        self.assertLess(int(filled[mask][:, 0].max()), 60)
        self.assertGreater(int(filled[mask][:, 2].min()), 180)

    def test_project_cache_defaults_inside_library_cache(self):
        expected = Path(__file__).resolve().parents[1] / "library" / ".cache"
        self.assertEqual(inpaint_scene._PROJECT_CACHE, expected)
        self.assertEqual(Path(os.environ["HF_HOME"]).parent, expected)
        self.assertEqual(Path(os.environ["TORCH_HOME"]).parent, expected)

    def test_align_background_depth_recovers_plane_with_zero_seam(self):
        h, w = 128, 128
        yy, xx = np.mgrid[0:h, 0:w]
        u = xx / float(w) - 0.5
        v = yy / float(h) - 0.5
        d_true = 0.25 + 0.08 * u + 0.14 * v
        z_true = 1.0 / d_true

        mask = (yy >= 40) & (yy < 90) & (xx >= 48) & (xx < 80)
        z_orig = z_true.copy()
        z_orig[mask] = 1.4  # foreground occluder

        # Perturb pass-2 disparity with affine scale/shift plus smooth local drift.
        drift = 0.015 * np.sin(2.5 * u) * np.cos(2.5 * v)
        d_bg_perturbed = (d_true - 0.04) / 1.35 + drift
        z_bg = 1.0 / d_bg_perturbed

        z_aligned = align_background_depth(z_orig, z_bg, mask, solve_grid=64)
        rel_err_inside = np.abs(z_aligned[mask] - z_true[mask]) / z_true[mask]
        self.assertLess(float(np.median(rel_err_inside)), 0.015)

        # Seam across the 1px mask border must vanish.
        border_out = np.zeros_like(mask)
        border_out[39, 48:80] = True
        border_in = np.zeros_like(mask)
        border_in[40, 48:80] = True
        seam = np.abs(z_aligned[border_in] - z_orig[border_out]).max()
        expected_step = np.abs(z_true[border_in] - z_true[border_out]).max()
        self.assertLess(float(seam), float(expected_step) * 2.0 + 0.03)

    def test_merge_scene_gaussians_preserves_layer0_drops_native_rear_and_keeps_bg_behind(self):
        g = 16
        n0 = g * g
        yy, xx = np.mgrid[0:g, 0:g]
        u = (xx - g / 2.0) / 16.0
        v = (yy - g / 2.0) / 16.0

        fg_mask = (yy >= 4) & (yy < 12) & (xx >= 5) & (xx < 11)
        inpaint_mask = fg_mask.copy()
        inpaint_mask[3:13, 4:12] = True

        z0 = np.where(fg_mask, 2.0, 5.0).astype(np.float32)
        # Put one floating/stretched cliff splat right outside the fg edge at (4, 4).
        z0[4, 4] = 3.2
        cliff_idx = 4 * g + 4
        m0 = np.stack((u * z0, v * z0, z0), axis=-1).reshape(n0, 3)
        # Native Layer 1: surface splats on fg (z=2.0) must stay, blurry rear splats (z=4.2) behind fg must drop.
        z1 = np.where(fg_mask, 4.2, 5.0).astype(np.float32)
        z1[6, 7] = 2.05  # normal foreground surface Layer-1 splat -> must be preserved!
        m1 = np.stack((u * z1, v * z1, z1), axis=-1).reshape(n0, 3)
        o0 = np.full(n0, 0.95, dtype=np.float32)
        o1 = np.where(fg_mask.ravel(), 0.70, 0.01).astype(np.float32)

        s0_arr = np.full((n0, 3), 0.02, dtype=np.float32)
        s0_arr[cliff_idx] = [0.40, 0.02, 0.02]
        s1_arr = np.full((n0, 3), 0.02, dtype=np.float32)

        g_orig = _DummyGaussians(
            mean_vectors=torch.from_numpy(np.concatenate((m0, m1), axis=0)).unsqueeze(0),
            singular_values=torch.from_numpy(np.concatenate((s0_arr, s1_arr), axis=0)).unsqueeze(0),
            quaternions=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, 2 * n0, 1),
            colors=torch.full((1, 2 * n0, 3), 0.6, dtype=torch.float32),
            opacities=torch.from_numpy(np.concatenate((o0, o1), axis=0)).unsqueeze(0),
        )

        # Pass-2 background at raw z = 3.0; aligned target z = 5.0 (or 1.8 inside contact zone to test clamping).
        z_bg_raw = np.full((g, g), 3.0, dtype=np.float32)
        mb = np.stack((u * z_bg_raw, v * z_bg_raw, z_bg_raw), axis=-1).reshape(n0, 3)
        g_bg = _DummyGaussians(
            mean_vectors=torch.from_numpy(mb).unsqueeze(0),
            singular_values=torch.full((1, n0, 3), 0.02, dtype=torch.float32),
            quaternions=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, n0, 1),
            colors=torch.full((1, n0, 3), 0.2, dtype=torch.float32),
            opacities=torch.full((1, n0), 0.9, dtype=torch.float32),
        )

        z_bg_aligned = np.full((g, g), 5.0, dtype=np.float64)
        z_bg_aligned[6, 7] = 1.8

        merged = merge_scene_gaussians(
            g_orig, g_bg, fg_mask, inpaint_mask, z_bg_aligned, grid_size=g
        )

        # Layer 0 must drop only the cliff floater while keeping all foreground & background splats intact.
        kept_l0_n = n0 - 1
        keep_mask = np.ones(n0, dtype=bool)
        keep_mask[cliff_idx] = False
        self.assertTrue(
            torch.equal(merged.mean_vectors[0, :kept_l0_n], g_orig.mean_vectors[0, :n0][keep_mask])
        )
        self.assertTrue(
            torch.equal(merged.colors[0, :kept_l0_n], g_orig.colors[0, :n0][keep_mask])
        )

        # Exactly 1 surface Layer 1 splat (at 6,7) should survive, while blurry rear (z=4.2) drops.
        tail_pos = merged.mean_vectors[0, kept_l0_n:].numpy()
        tail_col = merged.colors[0, kept_l0_n:].numpy()
        orig_l1_kept = tail_pos[tail_col[:, 0] > 0.4]
        self.assertEqual(len(orig_l1_kept), 1)
        self.assertAlmostEqual(float(orig_l1_kept[0, 2]), 2.05, places=4)

        added = tail_pos[tail_col[:, 0] < 0.4]
        self.assertGreater(len(added), 0)
        # Dense Layer 0 fill keeps at most one splat per grid cell.
        self.assertLessEqual(len(added), n0)

        added_u = added[:, 0] / added[:, 2]
        added_v = added[:, 1] / added[:, 2]
        for x_val, y_val, z_val in zip(added_u, added_v, added[:, 2]):
            ix = int(round(x_val * 16.0 + g / 2.0))
            iy = int(round(y_val * 16.0 + g / 2.0))
            if fg_mask[iy, ix]:
                self.assertGreaterEqual(z_val, 2.0 * 1.05)
            else:
                self.assertGreaterEqual(z_val, 5.0 * 1.00)

    def test_merge_scene_gaussians_preserves_surface_layer1_outside_mask(self):
        g = 48
        n0 = g * g
        yy, xx = np.mgrid[0:g, 0:g]
        u = (xx - g / 2.0) / 48.0
        v = (yy - g / 2.0) / 48.0
        fg_mask = (yy >= 20) & (yy < 28) & (xx >= 20) & (xx < 28)
        inpaint_mask = fg_mask.copy()

        z0 = np.where(fg_mask, 2.0, 5.0).astype(np.float32)
        m0 = np.stack((u * z0, v * z0, z0), axis=-1).reshape(n0, 3)
        z1 = np.full((g, g), 5.0, dtype=np.float32)
        z1[0, 0] = 6.0
        m1 = np.stack((u * z1, v * z1, z1), axis=-1).reshape(n0, 3)
        o0 = np.full(n0, 0.95, dtype=np.float32)
        o1 = np.full(n0, 0.50, dtype=np.float32)

        g_orig = _DummyGaussians(
            mean_vectors=torch.from_numpy(np.concatenate((m0, m1), axis=0)).unsqueeze(0),
            singular_values=torch.full((1, 2 * n0, 3), 0.01, dtype=torch.float32),
            quaternions=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, 2 * n0, 1),
            colors=torch.full((1, 2 * n0, 3), 0.6, dtype=torch.float32),
            opacities=torch.from_numpy(np.concatenate((o0, o1), axis=0)).unsqueeze(0),
        )
        g_bg = _DummyGaussians(
            mean_vectors=torch.from_numpy(m0.copy()).unsqueeze(0),
            singular_values=torch.full((1, n0, 3), 0.01, dtype=torch.float32),
            quaternions=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, n0, 1),
            colors=torch.full((1, n0, 3), 0.2, dtype=torch.float32),
            opacities=torch.full((1, n0), 0.9, dtype=torch.float32),
        )
        merged = merge_scene_gaussians(
            g_orig, g_bg, fg_mask, inpaint_mask, np.full((g, g), 5.0), grid_size=g
        )
        # All outside surface Layer 1 splats (2304 - 64 = 2240) must be preserved, while rear
        # Layer 1 splats (z=5.0) behind the 8x8 foreground (z=2.0) are dropped.
        kept_mid = merged.mean_vectors[0, n0:].numpy()
        l1_kept = kept_mid[merged.colors[0, n0:, 0].numpy() > 0.4]
        self.assertEqual(len(l1_kept), n0 - int(fg_mask.sum()))

    def test_attach_person_accessories_keeps_held_bag_and_rejects_car_or_distant_bag(self):
        z_map = np.full((64, 64), 10.0, dtype=np.float64)
        person = np.zeros((64, 64), dtype=bool)
        person[16:48, 24:40] = True
        z_map[person] = 2.0

        held_bag = np.zeros((64, 64), dtype=bool)
        held_bag[30:40, 41:48] = True  # touches within 10 px of col 40
        z_map[held_bag] = 1.8

        touching_car = np.zeros((64, 64), dtype=bool)
        touching_car[24:36, 40:50] = True
        z_map[touching_car] = 2.0

        distant_touching_bag = np.zeros((64, 64), dtype=bool)
        distant_touching_bag[18:24, 41:46] = True
        z_map[distant_touching_bag] = 6.0

        unrelated_bag = np.zeros((64, 64), dtype=bool)
        unrelated_bag[5:12, 2:10] = True
        z_map[unrelated_bag] = 2.0

        merged = attach_person_accessories(
            person,
            [
                (held_bag, 31),
                (touching_car, 3),
                (distant_touching_bag, 31),
                (unrelated_bag, 31),
            ],
            z_map,
        )
        self.assertTrue(merged[held_bag].all())
        self.assertFalse(merged[touching_car & ~person & ~held_bag].any())
        self.assertFalse(merged[distant_touching_bag].any())
        self.assertFalse(merged[unrelated_bag].any())

    def test_merge_scene_gaussians_keeps_bg_surface_layer1_and_drops_bg_rear_layer1(self):
        g = 32
        n0 = g * g
        yy, xx = np.mgrid[0:g, 0:g]
        u = (xx - g / 2.0) / 32.0
        v = (yy - g / 2.0) / 32.0
        fg_mask = (yy >= 10) & (yy < 22) & (xx >= 10) & (xx < 22)
        inpaint_mask = fg_mask.copy()

        z_orig0 = np.where(fg_mask, 2.0, 5.0).astype(np.float32)
        m_orig0 = np.stack((u * z_orig0, v * z_orig0, z_orig0), axis=-1).reshape(n0, 3)
        g_orig = _DummyGaussians(
            mean_vectors=torch.from_numpy(m_orig0).unsqueeze(0),
            singular_values=torch.full((1, n0, 3), 0.01, dtype=torch.float32),
            quaternions=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, n0, 1),
            colors=torch.full((1, n0, 3), 0.6, dtype=torch.float32),
            opacities=torch.full((1, n0), 0.95, dtype=torch.float32),
        )

        z_bg0 = np.full((g, g), 5.0, dtype=np.float32)
        m_bg0 = np.stack((u * z_bg0, v * z_bg0, z_bg0), axis=-1).reshape(n0, 3)
        # Top half of Layer 1 sits on surface (5.0m); bottom half is rear (8.0m > 1.12 * 5.0).
        is_top = yy < 16
        z_bg1 = np.where(is_top, 5.0, 8.0).astype(np.float32)
        m_bg1 = np.stack((u * z_bg1, v * z_bg1, z_bg1), axis=-1).reshape(n0, 3)
        c_bg0 = np.full((n0, 3), 0.15, dtype=np.float32)
        c_bg1 = np.broadcast_to(
            np.where(is_top.reshape(n0, 1), np.float32(0.35), np.float32(0.85)),
            (n0, 3),
        ).copy()

        g_bg = _DummyGaussians(
            mean_vectors=torch.from_numpy(np.concatenate((m_bg0, m_bg1), axis=0)).unsqueeze(0),
            singular_values=torch.full((1, 2 * n0, 3), 0.01, dtype=torch.float32),
            quaternions=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, 2 * n0, 1),
            colors=torch.from_numpy(np.concatenate((c_bg0, c_bg1), axis=0)).unsqueeze(0),
            opacities=torch.full((1, 2 * n0), 0.9, dtype=torch.float32),
        )
        merged = merge_scene_gaussians(
            g_orig, g_bg, fg_mask, inpaint_mask, np.full((g, g), 5.0), grid_size=g
        )
        cols = merged.colors[0, :, 0].numpy()
        surf_bg1_kept = int((np.isclose(cols, 0.35, atol=1e-3)).sum())
        rear_bg1_kept = int((np.isclose(cols, 0.85, atol=1e-3)).sum())
        expected_top_inpaint = int((inpaint_mask & is_top).sum())
        self.assertEqual(surf_bg1_kept, expected_top_inpaint)
        self.assertEqual(rear_bg1_kept, 0)

    def test_merge_scene_gaussians_keeps_large_surface_layer1_on_foreground_and_compensates_scale(self):
        g = 48
        n0 = g * g
        yy, xx = np.mgrid[0:g, 0:g]
        u = (xx - g / 2.0) / float(g)
        v = (yy - g / 2.0) / float(g)

        fg_mask = (yy >= 16) & (yy < 28) & (xx >= 18) & (xx < 30)
        inpaint_mask = fg_mask.copy()
        inpaint_mask[14:30, 16:32] = True

        z0 = np.where(fg_mask, 2.0, 5.0).astype(np.float32)
        m0 = np.stack((u * z0, v * z0, z0), axis=-1).reshape(n0, 3)

        # Native Layer 1: foreground interior has large surface backing splats (z=2.0, s=0.20 -> ang=0.10 > ang_cliff=0.0431),
        # one rear fog splat inside fg at (20, 22) (z=5.0), and one stretched cliff floater just outside fg at (15, 22) (z=3.0, s=0.30).
        z1 = z0.copy()
        z1[20, 22] = 5.0
        z1[15, 22] = 3.0
        m1 = np.stack((u * z1, v * z1, z1), axis=-1).reshape(n0, 3)

        s0_arr = np.full((n0, 3), 0.01, dtype=np.float32)
        # Mark large foreground surface Layer 1 splats with s=0.20 (ang = 0.10 > ang_cliff = 0.0431).
        fg_interior_flat = fg_mask.ravel().copy()
        fg_interior_flat[20 * g + 22] = False
        s1_arr = np.full((n0, 3), 0.01, dtype=np.float32)
        s1_arr[fg_interior_flat] = 0.20
        s1_arr[15 * g + 22] = 0.30  # cliff floater (z=3.0 > 2.0*1.12, ang=0.10 > ang_cliff)

        c0_arr = np.full((n0, 3), 0.50, dtype=np.float32)
        c1_arr = np.full((n0, 3), 0.50, dtype=np.float32)
        c1_arr[fg_interior_flat] = 0.72  # distinctive tag for large surface fg Layer 1
        c1_arr[20 * g + 22] = 0.91  # distinctive tag for rear fg Layer 1
        c1_arr[15 * g + 22] = 0.92  # distinctive tag for silhouette cliff Layer 1

        g_orig = _DummyGaussians(
            mean_vectors=torch.from_numpy(np.concatenate((m0, m1), axis=0)).unsqueeze(0),
            singular_values=torch.from_numpy(np.concatenate((s0_arr, s1_arr), axis=0)).unsqueeze(0),
            quaternions=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, 2 * n0, 1),
            colors=torch.from_numpy(np.concatenate((c0_arr, c1_arr), axis=0)).unsqueeze(0),
            opacities=torch.full((1, 2 * n0), 0.90, dtype=torch.float32),
        )

        z_bg = np.full((g, g), 5.0, dtype=np.float32)
        m_bg = np.stack((u * z_bg, v * z_bg, z_bg), axis=-1).reshape(n0, 3)
        g_bg = _DummyGaussians(
            mean_vectors=torch.from_numpy(m_bg).unsqueeze(0),
            singular_values=torch.full((1, n0, 3), 0.01, dtype=torch.float32),
            quaternions=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, n0, 1),
            colors=torch.full((1, n0, 3), 0.20, dtype=torch.float32),
            opacities=torch.full((1, n0), 0.90, dtype=torch.float32),
        )

        merged = merge_scene_gaussians(
            g_orig, g_bg, fg_mask, inpaint_mask, np.full((g, g), 5.0), grid_size=g
        )
        cols = merged.colors[0, :, 0].numpy()
        scales = merged.singular_values[0].numpy()

        # All 143 large foreground surface Layer 1 splats must survive.
        large_fg_mask = np.isclose(cols, 0.72, atol=1e-3)
        self.assertEqual(int(large_fg_mask.sum()), int(fg_interior_flat.sum()))
        # Rear foreground Layer 1 and stretched silhouette cliff Layer 1 must be dropped.
        self.assertEqual(int(np.isclose(cols, 0.91, atol=1e-3).sum()), 0)
        self.assertEqual(int(np.isclose(cols, 0.92, atol=1e-3).sum()), 0)

        # Verify dilution scale compensation on g_orig splats.
        n_orig_total = 2 * n0
        n_final = merged.mean_vectors.shape[1]
        self.assertGreater(n_final, n_orig_total)
        expected_boost = min(1.25, (float(n_final) / float(n_orig_total)) ** 0.78)
        self.assertAlmostEqual(
            float(scales[large_fg_mask][0, 0]), 0.20 * expected_boost, places=5
        )
        l0_mask = np.isclose(cols, 0.50, atol=1e-3)
        self.assertAlmostEqual(
            float(scales[l0_mask][0, 0]), 0.01 * expected_boost, places=5
        )

        # With an empty inpaint_mask (no bg splats added), g_orig scales stay at 1.0x.
        empty = np.zeros((g, g), dtype=bool)
        merged_empty = merge_scene_gaussians(
            g_orig, g_bg, empty, empty, np.full((g, g), 5.0), grid_size=g
        )
        self.assertAlmostEqual(
            float(merged_empty.singular_values[0, 0, 0]), 0.01, places=6
        )

    def test_save_ply_fast_roundtrip_and_ply_to_splat(self):
        n = 4
        xyz = np.array(
            [
                [0.1, -0.2, 1.5],
                [-0.3, 0.4, 2.0],
                [0.0, 0.0, 3.0],
                [0.5, -0.1, 4.0],
            ],
            dtype=np.float32,
        )
        scales = np.array(
            [
                [0.01, 0.02, 0.005],
                [0.03, 0.01, 0.02],
                [0.015, 0.015, 0.015],
                [0.02, 0.04, 0.01],
            ],
            dtype=np.float32,
        )
        quats = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.70710677, 0.70710677, 0.0, 0.0],
                [0.5, 0.5, 0.5, 0.5],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        lin_rgb = np.array(
            [
                [0.001, 0.25, 0.8],
                [0.5, 0.5, 0.5],
                [0.0, 1.0, 0.05],
                [0.2, 0.3, 0.4],
            ],
            dtype=np.float32,
        )
        opacities = np.array([0.1, 0.5, 0.85, 0.99], dtype=np.float32)

        g = _DummyGaussians(
            mean_vectors=torch.from_numpy(xyz).unsqueeze(0),
            singular_values=torch.from_numpy(scales).unsqueeze(0),
            quaternions=torch.from_numpy(quats).unsqueeze(0),
            colors=torch.from_numpy(lin_rgb).unsqueeze(0),
            opacities=torch.from_numpy(opacities).unsqueeze(0),
        )

        with tempfile.TemporaryDirectory() as tmp:
            ply_path = Path(tmp) / "test.ply"
            splat_path = Path(tmp) / "test.splat"
            save_ply_fast(g, 512.0, (480, 640), ply_path)
            self.assertTrue(ply_path.is_file())

            with open(ply_path, "rb") as f:
                ply = PlyData.read(f)
            names = [el.name for el in ply.elements]
            self.assertEqual(
                names,
                [
                    "vertex",
                    "extrinsic",
                    "intrinsic",
                    "image_size",
                    "frame",
                    "disparity",
                    "color_space",
                    "version",
                ],
            )
            v = ply["vertex"]
            self.assertEqual(len(v.data), n)
            np.testing.assert_allclose(np.asarray(v["x"]), xyz[:, 0], atol=1e-6)
            np.testing.assert_allclose(np.asarray(v["y"]), xyz[:, 1], atol=1e-6)
            np.testing.assert_allclose(np.asarray(v["z"]), xyz[:, 2], atol=1e-6)
            np.testing.assert_allclose(
                np.exp(np.asarray(v["scale_0"])), scales[:, 0], rtol=1e-5
            )
            sig_opac = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"])))
            np.testing.assert_allclose(sig_opac, opacities, atol=1e-5)
            np.testing.assert_allclose(np.asarray(v["rot_0"]), quats[:, 0], atol=1e-6)
            np.testing.assert_allclose(
                np.asarray(ply["intrinsic"]["intrinsic"]),
                np.array([512.0, 0.0, 320.0, 0.0, 512.0, 240.0, 0.0, 0.0, 1.0], dtype=np.float32),
                atol=1e-5,
            )
            self.assertEqual(list(ply["image_size"]["image_size"]), [640, 480])
            self.assertEqual(list(ply["frame"]["frame"]), [1, n])

            rc = ply_to_splat.main([str(ply_path), "-o", str(splat_path), "--min-depth", "0.3"])
            self.assertEqual(rc, 0)
            self.assertEqual(splat_path.stat().st_size, n * 32)
            del ply, v
            gc.collect()


if __name__ == "__main__":
    unittest.main()
