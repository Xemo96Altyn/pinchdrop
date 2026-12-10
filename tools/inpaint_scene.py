#!/usr/bin/env python3
"""Context-aware occlusion completion for single-photo ML-SHARP scenes (Variant B).

Pipeline:
1. Run ML-SHARP (pass 1) on the source photo -> original 3D Gaussians + Layer 0 depth.
2. Detect occluding foreground objects using a hybrid mask:
   - semantic instance masks (Mask R-CNN) validated against a background depth jump
     (with the bottom 20% excluded so standing feet on a floor are not rejected), OR
   - bidirectional depth-bridge detection (catches poles, trees, statues, etc.).
3. Inpaint the dilated occluder mask in 2D RGB with Big-LaMa (TorchScript).
4. Run ML-SHARP (pass 2) on the clean background image with the exact same f_px.
5. Align pass-2 inverse depth (1/z) to pass-1 outside the mask via robust affine fit
   plus a 2D discrete Laplace seam solver across the mask boundary.
6. Rescale selected pass-2 background Gaussians along camera rays, enforce depth safety
   behind the original foreground, prune obscured native Layer 1 splats, and save .ply.
"""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
import torch
import torch.nn.functional as F

LAMA_MODEL_URL = (
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
)
SDXL_INPAINT_MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
SHARP_DEFAULT_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
COCO_PERSON_ACCESSORY_LABELS = frozenset({
    27,  # backpack
    28,  # umbrella
    31,  # handbag
    32,  # tie
    33,  # suitcase
    41,  # skateboard
    43,  # tennis racket
    44,  # bottle
    47,  # cup
    73,  # laptop
    77,  # cell phone
    84,  # book
})


def _select_device(requested: str = "default") -> torch.device:
    if requested != "default":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "mps") and torch.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _disk_kernel(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= (r * r)


def _window_max_excl(arr: np.ndarray, width: int, axis: int, side: str) -> np.ndarray:
    """Maximum over the exclusive 1D window [i - width, i - 1] or [i + 1, i + width]."""
    w = max(1, int(width))
    c = w // 2
    if axis == 0:
        out = _window_max_excl(arr.T, w, axis=1, side=side).T
        return out
    n = arr.shape[1]
    padded = np.pad(arr, ((0, 0), (w, w)), mode="edge")
    filtered = ndimage.maximum_filter1d(padded, size=w, axis=1, mode="nearest")
    if side == "left":
        start = c
    elif side == "right":
        start = w + 1 + c
    else:
        raise ValueError(f"unknown side {side!r}")
    return filtered[:, start:start + n]


def _window_any_excl(mask: np.ndarray, width: int, axis: int, side: str) -> np.ndarray:
    """Boolean OR over the exclusive 1D window [i - width, i - 1] or [i + 1, i + width]."""
    return _window_max_excl(mask.astype(np.uint8), width, axis=axis, side=side) > 0


def detect_depth_bridge_occluders(
    z_map: np.ndarray,
    *,
    depth_ratio: float = 1.15,
    min_disparity_jump: float = 0.12,
    max_width_frac: float = 0.45,
    min_area_frac: float = 0.005,
    jump_ratio: float = 1.08,
    jump_step: int = 3,
    border_margin: int = 8,
) -> np.ndarray:
    """Detect foreground occluders flanked by deeper background on opposite sides.

    Requires both a relative depth ratio and a minimum inverse-depth (parallax) jump so
    distant buildings/lampposts against sky are ignored while foreground occluders are
    captured and closed via depth-consistent region growing.
    """
    z = np.asarray(z_map, dtype=np.float64)
    h, w = z.shape
    if h < 8 or w < 8:
        return np.zeros((h, w), dtype=bool)

    valid = np.isfinite(z) & (z > 0.05) & (z < 1e4)
    z_safe = np.where(valid, z, np.nan)
    # Fill isolated invalid pixels with median so NaNs don't break scans.
    if not valid.all():
        med = np.nanmedian(z_safe)
        z_clean = np.where(valid, z_safe, med if np.isfinite(med) else 1.0)
    else:
        z_clean = z.copy()

    # Clamp outermost pixels inward so predictor boundary artifacts never act as deep anchors.
    m = min(border_margin, h // 8, w // 8)
    if m > 0:
        z_clean = np.pad(z_clean[m : h - m, m : w - m], ((m, m), (m, m)), mode="edge")

    detected = np.zeros((h, w), dtype=bool)
    splits = (
        (0.10, 0.90),
        (0.25, 0.75),
        (0.50, 0.50),
        (0.75, 0.25),
        (0.90, 0.10),
    )

    for axis, length in ((1, w), (0, h)):
        max_span = max(6, int(round(max_width_frac * length)))
        step = min(jump_step, max(1, max_span // 4))
        z_work = z_clean if axis == 1 else z_clean.T
        disp_work = 1.0 / np.maximum(z_work, 0.05)

        # Steep outward depth jumps (prevents smooth convex corners from matching).
        jump_left = np.zeros_like(z_work, dtype=bool)
        jump_right = np.zeros_like(z_work, dtype=bool)
        jump_left[:, step:] = z_work[:, :-step] > z_work[:, step:] * jump_ratio
        jump_right[:, :-step] = z_work[:, step:] > z_work[:, :-step] * jump_ratio

        axis_hit = np.zeros_like(z_work, dtype=bool)
        for f1, f2 in splits:
            w1 = max(2, int(round(f1 * max_span)))
            w2 = max(2, int(round(f2 * max_span)))
            left_max = _window_max_excl(z_work, w1, axis=1, side="left")
            right_max = _window_max_excl(z_work, w2, axis=1, side="right")
            disp_left = 1.0 / np.maximum(left_max, 0.05)
            disp_right = 1.0 / np.maximum(right_max, 0.05)
            left_jump = _window_any_excl(jump_left, w1, axis=1, side="left") | jump_left
            right_jump = _window_any_excl(jump_right, w2, axis=1, side="right") | jump_right
            hit = (
                (left_max > z_work * depth_ratio)
                & (right_max > z_work * depth_ratio)
                & ((disp_work - disp_left) >= min_disparity_jump)
                & ((disp_work - disp_right) >= min_disparity_jump)
                & left_jump
                & right_jump
            )
            axis_hit |= hit

        detected |= axis_hit if axis == 1 else axis_hit.T

    detected &= valid
    if m > 0:
        detected[:m, :] = False
        detected[h - m :, :] = False
        detected[:, :m] = False
        detected[:, w - m :] = False
    if not detected.any():
        return detected

    close_r = max(1, min(5, min(h, w) // 64))
    detected = ndimage.binary_closing(detected, structure=_disk_kernel(close_r))
    detected = ndimage.binary_fill_holes(detected)

    labels, count = ndimage.label(detected)
    if count == 0:
        return np.zeros((h, w), dtype=bool)
    min_pixels = max(8, int(round(min_area_frac * h * w)))
    counts = np.bincount(labels.ravel())
    keep = np.zeros(count + 1, dtype=bool)
    keep[1:] = counts[1:] >= min_pixels
    detected = keep[labels]
    if not detected.any():
        return detected

    # Depth-consistent region growing to close interior gaps in non-COCO occluders.
    grown_all = np.zeros((h, w), dtype=bool)
    labels, count = ndimage.label(detected)
    ring_outer = _disk_kernel(20)
    ring_inner = _disk_kernel(4)
    local_struct = _disk_kernel(36)
    for cid in range(1, count + 1):
        comp = labels == cid
        comp_z = z[comp]
        z_lo = float(np.percentile(comp_z, 10))
        z_hi = float(np.percentile(comp_z, 90))
        ring = (
            ndimage.binary_dilation(comp, structure=ring_outer)
            & ~ndimage.binary_dilation(comp, structure=ring_inner)
            & valid
        )
        ring_vals = z[ring]
        deeper_vals = ring_vals[ring_vals > z_hi * 1.12]
        if len(deeper_vals) >= 20:
            z_bg_ring = float(np.median(deeper_vals))
            z_upper = min(z_hi * 1.18, z_bg_ring / 1.12)
            local_box = ndimage.binary_dilation(comp, structure=local_struct)
            cand = (
                local_box
                & valid
                & (z >= z_lo * 0.82)
                & (z <= z_upper)
            )
            if m > 0:
                cand[:m, :] = False
                cand[h - m :, :] = False
                cand[:, :m] = False
                cand[:, w - m :] = False
            grown_all |= ndimage.binary_propagation(comp, mask=cand | comp)
        else:
            grown_all |= comp

    grown_all = ndimage.binary_closing(grown_all, structure=_disk_kernel(close_r))
    grown_all = ndimage.binary_fill_holes(grown_all)
    if m > 0:
        grown_all[:m, :] = False
        grown_all[h - m :, :] = False
        grown_all[:, :m] = False
        grown_all[:, w - m :] = False
    return grown_all


def filter_semantic_masks_by_depth(
    masks: list[Any] | np.ndarray,
    z_map: np.ndarray,
    *,
    depth_ratio: float = 1.15,
    min_disparity_jump: float = 0.08,
    non_person_disparity_jump: float = 0.25,
    only_labels: set[int] | None = None,
    bottom_exclude_frac: float = 0.20,
    min_deeper_frac: float = 0.25,
    min_area_frac: float = 0.002,
    max_area_frac: float = 0.65,
    refine_with_depth: bool = True,
) -> np.ndarray:
    """Keep only semantic instance masks that sit in front of a deeper background.

    Accepts either plain binary masks or `(mask, coco_label)` tuples. People (`label == 1`)
    use `min_disparity_jump`, while non-person objects use the stricter
    `non_person_disparity_jump` so mid-distance parked cars are not unnecessarily replaced.
    """
    z = np.asarray(z_map, dtype=np.float64)
    h, w = z.shape
    combined = np.zeros((h, w), dtype=bool)
    if len(masks) == 0:
        return combined

    outer_struct = _disk_kernel(18)
    inner_struct = _disk_kernel(4)
    erode_struct = _disk_kernel(3)
    band_struct = _disk_kernel(10)
    valid_z = np.isfinite(z) & (z > 0.05)

    for item in masks:
        if isinstance(item, tuple) and len(item) == 2:
            raw, label = item
            if only_labels is not None and int(label) not in only_labels:
                continue
            req_disp = min_disparity_jump if int(label) == 1 else non_person_disparity_jump
        else:
            raw = item
            req_disp = min_disparity_jump
        m = np.asarray(raw, dtype=bool)
        if m.shape != (h, w):
            continue
        area_frac = float(m.mean())
        if not (min_area_frac <= area_frac <= max_area_frac):
            continue

        m_inner = ndimage.binary_erosion(m, structure=erode_struct)
        if not m_inner.any():
            m_inner = m
        z_inside = z[m_inner]
        z_inside = z_inside[np.isfinite(z_inside) & (z_inside > 0.05)]
        if len(z_inside) == 0:
            continue
        z_obj = float(np.median(z_inside))

        ring = ndimage.binary_dilation(m, structure=outer_struct) & ~ndimage.binary_dilation(
            m, structure=inner_struct
        )
        ys = np.flatnonzero(m.any(axis=1))
        if len(ys) == 0:
            continue
        y_min, y_max = int(ys[0]), int(ys[-1])
        y_cut = int(round(y_max - bottom_exclude_frac * (y_max - y_min + 1)))
        if y_cut > y_min:
            ring_trimmed = ring.copy()
            ring_trimmed[y_cut:, :] = False
            if ring_trimmed.sum() >= 20:
                ring = ring_trimmed

        z_ring = z[ring]
        z_ring = z_ring[np.isfinite(z_ring) & (z_ring > 0.05)]
        if len(z_ring) < 20:
            continue

        deeper_frac = float((z_ring > z_obj * depth_ratio).mean())
        p75_ring = float(np.percentile(z_ring, 75))
        disp_diff = (1.0 / max(z_obj, 0.05)) - (1.0 / np.maximum(z_ring, 0.05))
        p75_disp = float(np.percentile(disp_diff, 75))
        if not (
            deeper_frac >= min_deeper_frac
            and p75_ring > z_obj * depth_ratio
            and p75_disp >= req_disp
        ):
            continue

        if refine_with_depth:
            band = ndimage.binary_dilation(m, structure=band_struct) & ~ndimage.binary_erosion(
                m, structure=band_struct
            )
            if y_cut > y_min:
                band[y_cut:, :] = False
            m = m & ~(band & valid_z & (z > z_obj * 1.25))
            m_core = ndimage.binary_erosion(m, structure=erode_struct)
            if m_core.any():
                attach_band = ndimage.binary_dilation(m, structure=_disk_kernel(28))
                y_attach_cut = int(round(y_max - 0.15 * (y_max - y_min + 1)))
                if y_attach_cut > y_min:
                    attach_band[y_attach_cut:, :] = False
                fringe_cand = m | (
                    attach_band & valid_z & (z >= z_obj * 0.65) & (z <= z_obj * 1.14)
                )
                m = m | ndimage.binary_propagation(m_core, mask=fringe_cand)
            m = ndimage.binary_fill_holes(m)

        combined |= m

    return combined


def attach_person_accessories(
    person_mask: np.ndarray,
    semantic_instances: list[tuple[np.ndarray, int]],
    z_map: np.ndarray,
    *,
    touch_radius: int = 10,
    min_z_ratio: float = 0.55,
    max_z_ratio: float = 1.25,
    max_area_frac: float = 0.15,
) -> np.ndarray:
    """Attach carried/held COCO accessories (bags, umbrellas, etc.) touching a person mask."""
    out = np.asarray(person_mask, dtype=bool).copy()
    if not out.any() or not semantic_instances:
        return out

    z = np.asarray(z_map, dtype=np.float64)
    valid_z = np.isfinite(z) & (z > 0.05)
    z_person_vals = z[out & valid_z]
    if len(z_person_vals) == 0:
        return out
    z_person = float(np.median(z_person_vals))
    touch_zone = ndimage.binary_dilation(out, structure=_disk_kernel(touch_radius))

    for m_raw, label in semantic_instances:
        if label not in COCO_PERSON_ACCESSORY_LABELS:
            continue
        m = np.asarray(m_raw, dtype=bool)
        if not m.any() or float(m.mean()) > max_area_frac:
            continue
        if not (m & touch_zone).any():
            continue
        z_acc_vals = z[m & valid_z]
        if len(z_acc_vals) == 0:
            continue
        z_acc = float(np.median(z_acc_vals))
        if z_person * min_z_ratio <= z_acc <= z_person * max_z_ratio:
            out |= m

    return ndimage.binary_fill_holes(out)


def detect_semantic_masks(
    image_rgb: np.ndarray,
    grid_size: int,
    device: torch.device,
    *,
    score_thresh: float = 0.55,
    max_side: int = 1024,
) -> list[tuple[np.ndarray, int]]:
    """Run Torchvision Mask R-CNN v2 and return `(binary_mask, coco_label)` pairs."""
    from torchvision.models.detection import (
        MaskRCNN_ResNet50_FPN_V2_Weights,
        maskrcnn_resnet50_fpn_v2,
    )

    h, w = image_rgb.shape[:2]
    pil_im = Image.fromarray(image_rgb)
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        new_w = max(8, int(round(w * scale)))
        new_h = max(8, int(round(h * scale)))
        pil_im = pil_im.resize((new_w, new_h), Image.BILINEAR)

    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn_v2(weights=weights, progress=True)
    model.eval().to(device)
    try:
        tensor_in = weights.transforms()(pil_im).to(device)
        with torch.no_grad():
            pred = model([tensor_in])[0]
        scores = pred["scores"].detach().cpu().numpy()
        labels = pred["labels"].detach().cpu().numpy()
        masks = pred["masks"].detach().cpu().numpy()
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out: list[tuple[np.ndarray, int]] = []
    for i, score in enumerate(scores):
        if float(score) < score_thresh:
            continue
        m = masks[i, 0] > 0.45
        if not m.any():
            continue
        m_pil = Image.fromarray(m.astype(np.uint8) * 255).resize(
            (grid_size, grid_size), Image.NEAREST
        )
        out.append((np.asarray(m_pil) > 127, int(labels[i])))
    return out


def build_occluder_mask(
    image_rgb: np.ndarray,
    z_map: np.ndarray,
    *,
    device: torch.device,
    depth_ratio: float = 1.15,
    score_thresh: float = 0.55,
    dilate_px: int = 9,
    use_semantic: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(fg_mask, inpaint_mask)` on the `(H, W)` SHARP grid."""
    h, w = z_map.shape
    semantic_instances: list[tuple[np.ndarray, int]] = []
    has_person = False
    if use_semantic:
        semantic_instances = detect_semantic_masks(
            image_rgb, h, device, score_thresh=score_thresh
        )
        person_mask = filter_semantic_masks_by_depth(
            semantic_instances,
            z_map,
            depth_ratio=depth_ratio,
            only_labels={1},
        )
        if float(person_mask.mean()) >= 0.001:
            fg_mask = attach_person_accessories(
                person_mask, semantic_instances, z_map
            )
            has_person = True
        else:
            non_person_mask = filter_semantic_masks_by_depth(
                semantic_instances,
                z_map,
                depth_ratio=depth_ratio,
                non_person_disparity_jump=0.25,
            )
            bridge_mask = detect_depth_bridge_occluders(z_map, depth_ratio=depth_ratio)
            fg_mask = non_person_mask | bridge_mask
    else:
        fg_mask = detect_depth_bridge_occluders(z_map, depth_ratio=depth_ratio)

    fg_frac = float(fg_mask.mean())
    if fg_frac < 0.001:
        empty = np.zeros((h, w), dtype=bool)
        return empty, empty

    if fg_frac > 0.60:
        # Too much of the frame masked: keep only compact instances (< 45%) so LaMa has context.
        trimmed = np.zeros((h, w), dtype=bool)
        if semantic_instances:
            trimmed = filter_semantic_masks_by_depth(
                semantic_instances,
                z_map,
                depth_ratio=depth_ratio,
                non_person_disparity_jump=0.25,
                only_labels={1} if has_person else None,
                max_area_frac=0.45,
            )
            if has_person and float(trimmed.mean()) >= 0.001:
                trimmed = attach_person_accessories(
                    trimmed, semantic_instances, z_map
                )
        if trimmed.mean() >= 0.001 and trimmed.mean() <= 0.60:
            fg_mask = trimmed
        else:
            labels, count = ndimage.label(fg_mask)
            counts = np.bincount(labels.ravel())
            keep = np.zeros(count + 1, dtype=bool)
            for idx in range(1, count + 1):
                if counts[idx] <= int(0.45 * h * w):
                    keep[idx] = True
            fg_mask = keep[labels]
            if fg_mask.mean() < 0.001:
                empty = np.zeros((h, w), dtype=bool)
                return empty, empty

    inpaint_mask = ndimage.binary_dilation(fg_mask, structure=_disk_kernel(dilate_px))
    h_mask = inpaint_mask.shape[0]
    bottom_strip = min(14, h_mask)
    if bottom_strip > 0 and inpaint_mask[h_mask - bottom_strip :, :].any():
        cols_near_bottom = inpaint_mask[h_mask - bottom_strip :, :].any(axis=0)
        inpaint_mask[h_mask - bottom_strip :, cols_near_bottom] = True
    return fg_mask, inpaint_mask


def pad_to_modulo(tensor: torch.Tensor, mod: int = 8) -> tuple[torch.Tensor, tuple[int, int]]:
    """Reflect-pad a 4D `(B, C, H, W)` tensor on right/bottom so H and W are divisible by `mod`."""
    if tensor.ndim != 4:
        raise ValueError(f"expected 4D tensor, got {tensor.ndim}D")
    _, _, h, w = tensor.shape
    pad_h = (mod - (h % mod)) % mod
    pad_w = (mod - (w % mod)) % mod
    if pad_h == 0 and pad_w == 0:
        return tensor, (h, w)
    # Reflect padding requires pad < dimension; replicate if a tiny tensor is smaller.
    mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
    padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
    return padded, (h, w)


def load_lama_model(
    device: torch.device, checkpoint_path: Path | None = None
) -> torch.jit.ScriptModule:
    """Load (and cache/download if missing) the TorchScript Big-LaMa checkpoint."""
    if checkpoint_path is None:
        checkpoint_path = Path(torch.hub.get_dir()) / "checkpoints" / "big-lama.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint_path.is_file():
        print(f"[inpaint] downloading Big-LaMa checkpoint -> {checkpoint_path}", flush=True)
        torch.hub.download_url_to_file(LAMA_MODEL_URL, str(checkpoint_path), progress=True)
    model = torch.jit.load(str(checkpoint_path), map_location=device)
    model.eval()
    return model


def _feather_composite(
    base_rgb: np.ndarray,
    filled_rgb: np.ndarray,
    mask_full: np.ndarray,
    *,
    sigma: float = 1.5,
    erode_iters: int = 3,
) -> np.ndarray:
    """Composite `filled_rgb` inside `mask_full` onto `base_rgb` with a soft inner feather."""
    alpha = ndimage.gaussian_filter(mask_full.astype(np.float32), sigma=sigma)
    alpha = np.where(mask_full, np.maximum(alpha, 0.0), 0.0)
    inner_core = ndimage.binary_erosion(mask_full, iterations=erode_iters)
    alpha = np.where(inner_core, 1.0, alpha)[..., None]
    blended = base_rgb.astype(np.float32) * (1.0 - alpha) + filled_rgb.astype(np.float32) * alpha
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def inpaint_lama(
    image_rgb: np.ndarray,
    mask_bool: np.ndarray,
    model: torch.jit.ScriptModule,
    device: torch.device,
    *,
    max_size: int = 1024,
) -> np.ndarray:
    """Context-aware 2D background fill with Big-LaMa; pixels outside `mask_bool` stay exact."""
    h, w = image_rgb.shape[:2]
    mask_u8 = mask_bool.astype(np.uint8) * 255
    mask_full = np.asarray(Image.fromarray(mask_u8).resize((w, h), Image.NEAREST)) > 127
    if not mask_full.any():
        return image_rgb.copy()

    scale = min(1.0, float(max_size) / float(max(h, w)))
    work_w = max(8, int(round(w * scale)))
    work_h = max(8, int(round(h * scale)))

    if work_w != w or work_h != h:
        img_work = np.asarray(
            Image.fromarray(image_rgb).resize((work_w, work_h), Image.BILINEAR)
        )
        mask_work = (
            np.asarray(
                Image.fromarray(mask_full.astype(np.uint8) * 255).resize(
                    (work_w, work_h), Image.NEAREST
                )
            )
            > 127
        )
    else:
        img_work = image_rgb
        mask_work = mask_full

    img_t = (
        torch.from_numpy(img_work.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device)
        / 255.0
    )
    mask_t = (
        torch.from_numpy(mask_work.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    )

    img_pad, orig_hw = pad_to_modulo(img_t, mod=8)
    mask_pad, _ = pad_to_modulo(mask_t, mod=8)

    with torch.no_grad():
        out = model(img_pad, mask_pad)
    out = out[:, :, : orig_hw[0], : orig_hw[1]]
    out_np = out[0].permute(1, 2, 0).detach().cpu().numpy()
    # Handle either [0, 1] or [0, 255] TorchScript exports dynamically.
    if float(np.nanmax(out_np)) <= 1.5:
        out_np = out_np * 255.0
    out_u8 = np.clip(np.rint(out_np), 0, 255).astype(np.uint8)

    if (work_w, work_h) != (w, h):
        out_full = np.asarray(Image.fromarray(out_u8).resize((w, h), Image.BICUBIC))
    else:
        out_full = out_u8

    return _feather_composite(image_rgb, out_full, mask_full, sigma=1.5, erode_iters=3)


def compute_context_crop(
    mask_bool: np.ndarray,
    h: int,
    w: int,
    *,
    min_pad_frac: float = 0.45,
    min_pad_px: int = 192,
) -> tuple[int, int, int, int]:
    """Compute a padded context bounding box `(y0, y1, x0, x1)` around `mask_bool`."""
    ys, xs = np.nonzero(mask_bool)
    if len(ys) == 0:
        return 0, h, 0, w
    ymin, ymax = int(ys.min()), int(ys.max())
    xmin, xmax = int(xs.min()), int(xs.max())
    bh = ymax - ymin + 1
    bw = xmax - xmin + 1
    pad = max(int(min_pad_px), int(round(min_pad_frac * max(bw, bh))))
    return (
        max(0, ymin - pad),
        min(h, ymax + 1 + pad),
        max(0, xmin - pad),
        min(w, xmax + 1 + pad),
    )


def _resolve_inpainter(requested: str, device: torch.device) -> str:
    if requested != "auto":
        return requested
    if device.type == "cuda":
        try:
            import diffusers  # noqa: F401

            return "sdxl"
        except ImportError:
            pass
    return "lama"


def inpaint_sdxl_refine(
    image_orig: np.ndarray,
    image_lama: np.ndarray,
    mask_bool: np.ndarray,
    device: torch.device,
    *,
    model_id: str = SDXL_INPAINT_MODEL_ID,
    steps: int = 24,
    strength: float = 0.78,
    guidance_scale: float = 7.0,
    target_size: int = 1024,
    seed: int = 42,
) -> np.ndarray:
    """Refine a LaMa coarse fill with SDXL-Inpaint on a padded context crop."""
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLInpaintPipeline

    h, w = image_orig.shape[:2]
    mask_u8 = mask_bool.astype(np.uint8) * 255
    mask_full = np.asarray(Image.fromarray(mask_u8).resize((w, h), Image.NEAREST)) > 127
    if not mask_full.any():
        return image_orig.copy()

    y0, y1, x0, x1 = compute_context_crop(mask_full, h, w)
    crop_img = image_lama[y0:y1, x0:x1]
    crop_mask = mask_full[y0:y1, x0:x1]
    ch, cw = crop_img.shape[:2]

    scale = float(target_size) / float(max(ch, cw))
    work_w = max(8, min(target_size, int(round((cw * scale) / 8.0)) * 8))
    work_h = max(8, min(target_size, int(round((ch * scale) / 8.0)) * 8))

    init_pil = Image.fromarray(crop_img).resize((work_w, work_h), Image.BICUBIC)
    mask_pil = Image.fromarray(crop_mask.astype(np.uint8) * 255).resize(
        (work_w, work_h), Image.NEAREST
    )

    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        model_id,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
        variant="fp16" if device.type == "cuda" else None,
        use_safetensors=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True
    )
    if device.type == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()

    prompt = (
        "clean empty background, natural continuation of the surrounding scene, "
        "sharp focus, realistic photograph, natural lighting, high detail"
    )
    negative_prompt = (
        "person, people, human, figure, silhouette, shadow, ghost, "
        "bag, luggage, bicycle, bollard, post, bench, object, clutter, "
        "blurry, smear, mush, out of focus, distorted, artifacts, low quality"
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    try:
        result = pipe(
            prompt=prompt,
            prompt_2=prompt,
            negative_prompt=negative_prompt,
            image=init_pil,
            mask_image=mask_pil,
            width=work_w,
            height=work_h,
            num_inference_steps=steps,
            strength=strength,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
    finally:
        del pipe
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_crop = np.asarray(result.resize((cw, ch), Image.BICUBIC))
    full_out = image_orig.copy()
    full_out[y0:y1, x0:x1] = out_crop
    return _feather_composite(image_orig, full_out, mask_full, sigma=2.0, erode_iters=3)


def _fit_robust_affine(src: np.ndarray, dst: np.ndarray) -> tuple[float, float]:
    """Huber-IRLS affine fit `dst ~ a * src + b` with median-ratio fallback."""
    if len(src) < 8 or float(np.std(src)) < 1e-7:
        ratio = float(np.median(dst / np.maximum(src, 1e-6))) if len(src) else 1.0
        return float(np.clip(ratio, 0.1, 10.0)), 0.0

    w = np.ones_like(src, dtype=np.float64)
    a, b = 1.0, 0.0
    for _ in range(5):
        sw = w.sum()
        if sw <= 1e-9:
            break
        mx = float((w * src).sum() / sw)
        my = float((w * dst).sum() / sw)
        dx = src - mx
        dy = dst - my
        denom = float((w * dx * dx).sum())
        if denom <= 1e-12:
            break
        a = float((w * dx * dy).sum() / denom)
        b = my - a * mx
        res = dst - (a * src + b)
        med = float(np.median(res))
        mad = float(np.median(np.abs(res - med)))
        delta = max(1e-4, 1.4826 * mad * 1.345)
        abs_r = np.abs(res)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))

    if not np.isfinite(a) or not np.isfinite(b) or a <= 0.1 or a > 10.0:
        ratio = float(np.median(dst / np.maximum(src, 1e-6)))
        return float(np.clip(ratio, 0.1, 10.0)), 0.0
    return a, b


def _solve_laplace_dirichlet(mask: np.ndarray, boundary_vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Solve 2D discrete Laplace equation on `mask` cells using `valid` pixels as Dirichlet values."""
    h, w = mask.shape
    unknown_ys, unknown_xs = np.nonzero(mask)
    n = len(unknown_ys)
    if n == 0:
        return np.zeros((h, w), dtype=np.float64)

    idx_map = np.full((h, w), -1, dtype=np.int32)
    idx_map[unknown_ys, unknown_xs] = np.arange(n, dtype=np.int32)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    rhs = np.zeros(n, dtype=np.float64)
    diag = np.zeros(n, dtype=np.float64)

    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny = unknown_ys + dy
        nx = unknown_xs + dx
        inb = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        u_idx = np.flatnonzero(inb)
        ny_b = ny[inb]
        nx_b = nx[inb]

        nbr_unk = idx_map[ny_b, nx_b]
        is_unk = nbr_unk >= 0
        if is_unk.any():
            ui = u_idx[is_unk]
            vi = nbr_unk[is_unk]
            diag[ui] += 1.0
            rows.append(ui)
            cols.append(vi)
            vals.append(np.full(len(ui), -1.0))

        is_val = (~is_unk) & valid[ny_b, nx_b]
        if is_val.any():
            vi_u = u_idx[is_val]
            diag[vi_u] += 1.0
            rhs[vi_u] += boundary_vals[ny_b[is_val], nx_b[is_val]]

    # Anchor isolated pixels with zero Dirichlet neighbors so matrix stays nonsingular.
    isolated = diag == 0.0
    if isolated.any():
        diag[isolated] = 1.0

    rows.append(np.arange(n, dtype=np.int32))
    cols.append(np.arange(n, dtype=np.int32))
    vals.append(diag)

    mat = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsc()
    sol = spsolve(mat, rhs)
    out = np.where(valid, boundary_vals, 0.0)
    out[unknown_ys, unknown_xs] = sol
    return out


def align_background_depth(
    z_orig: np.ndarray,
    z_bg: np.ndarray,
    inpaint_mask: np.ndarray,
    *,
    solve_grid: int = 192,
) -> np.ndarray:
    """Align pass-2 depth `z_bg` to pass-1 depth `z_orig` in disparity space with zero seam."""
    z_o = np.asarray(z_orig, dtype=np.float64)
    z_b = np.asarray(z_bg, dtype=np.float64)
    mask = np.asarray(inpaint_mask, dtype=bool)
    h, w = z_o.shape

    d_orig = 1.0 / np.clip(z_o, 1e-3, 1e4)
    d_bg = 1.0 / np.clip(z_b, 1e-3, 1e4)

    valid = (
        (~mask)
        & np.isfinite(z_o)
        & np.isfinite(z_b)
        & (z_o > 0.3)
        & (z_o < 200.0)
        & (z_b > 0.3)
        & (z_b < 200.0)
    )
    if int(valid.sum()) < 16 or not mask.any():
        return z_b.copy()

    vy, vx = np.nonzero(valid)
    stride = max(1, len(vy) // 50000)
    a_glob, b_glob = _fit_robust_affine(
        d_bg[vy[::stride], vx[::stride]],
        d_orig[vy[::stride], vx[::stride]],
    )

    d_aligned = np.where(valid, d_orig, np.maximum(a_glob * d_bg + b_glob, 1e-4))
    labels, count = ndimage.label(mask)
    pad = 48

    for cid in range(1, count + 1):
        comp = labels == cid
        ys, xs = np.nonzero(comp)
        y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
        x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

        comp_p = comp[y0:y1, x0:x1]
        valid_p = valid[y0:y1, x0:x1]
        d_orig_p = d_orig[y0:y1, x0:x1]
        d_bg_p = d_bg[y0:y1, x0:x1]

        ring_p = ndimage.binary_dilation(comp_p, iterations=pad) & valid_p
        if int(ring_p.sum()) >= 500:
            a_c, b_c = _fit_robust_affine(d_bg_p[ring_p], d_orig_p[ring_p])
        else:
            a_c, b_c = a_glob, b_glob

        d_aff_p = a_c * d_bg_p + b_c
        err_p = np.where(valid_p, d_orig_p - d_aff_p, 0.0)

        ph, pw = comp_p.shape
        max_side = max(ph, pw)
        if max_side > solve_grid:
            factor = float(solve_grid) / float(max_side)
            sh = max(8, int(round(ph * factor)))
            sw = max(8, int(round(pw * factor)))
            comp_s = np.asarray(
                Image.fromarray(comp_p.astype(np.uint8) * 255).resize(
                    (sw, sh), Image.NEAREST
                )
            ) > 127
            valid_s = (
                np.asarray(
                    Image.fromarray(valid_p.astype(np.uint8) * 255).resize(
                        (sw, sh), Image.NEAREST
                    )
                )
                > 127
            ) & (~comp_s)
            # Downsample residuals over valid pixels cleanly via box/bilinear fallback.
            num = ndimage.zoom(err_p * valid_p, (sh / ph, sw / pw), order=1)
            den = ndimage.zoom(valid_p.astype(np.float64), (sh / ph, sw / pw), order=1)
            err_s = np.where(valid_s & (den > 1e-3), num / np.maximum(den, 1e-3), 0.0)
            u_s = _solve_laplace_dirichlet(comp_s, err_s, valid_s)
            u_p = ndimage.zoom(u_s, (ph / sh, pw / sw), order=1)
        else:
            u_p = _solve_laplace_dirichlet(comp_p, err_p, valid_p)

        d_comp = np.maximum(d_aff_p + u_p, 1e-4)
        d_aligned[y0:y1, x0:x1] = np.where(comp_p, d_comp, d_aligned[y0:y1, x0:x1])

    return 1.0 / np.maximum(d_aligned, 1e-4)


def merge_scene_gaussians(
    g_orig: Any,
    g_bg: Any,
    fg_mask: np.ndarray,
    inpaint_mask: np.ndarray,
    z_bg_aligned: np.ndarray,
    *,
    grid_size: int = 768,
    min_alpha: float = 0.03,
    bg_scale_boost: float = 1.45,
) -> Any:
    """Composite depth-aligned background Gaussians behind original foreground Gaussians."""
    n0 = grid_size * grid_size
    if g_orig.mean_vectors.shape[1] < n0 or g_bg.mean_vectors.shape[1] < n0:
        raise ValueError(
            f"expected at least {n0} Layer-0 splats, got "
            f"{g_orig.mean_vectors.shape[1]} and {g_bg.mean_vectors.shape[1]}"
        )

    device = g_orig.mean_vectors.device
    dtype = g_orig.mean_vectors.dtype

    # Layer 0 of pass 1 stays intact except for silhouette depth-cliff floaters.
    m0 = g_orig.mean_vectors[0, :n0]
    s0 = g_orig.singular_values[0, :n0]
    q0 = g_orig.quaternions[0, :n0]
    c0 = g_orig.colors[0, :n0]
    o0 = g_orig.opacities[0, :n0]

    z_orig0 = m0[:, 2].detach().cpu().numpy().reshape(grid_size, grid_size).astype(np.float64)
    z_orig0_safe = np.where(np.isfinite(z_orig0) & (z_orig0 > 0.0), z_orig0, 0.0)
    z0_flat = z_orig0_safe.ravel()

    # Scale-invariant angular thresholds matching 2.7 / 5.0 mrad on a 768x768 grid.
    ang_cliff = 2.07 / float(grid_size)
    ang_bg_max = 3.85 / float(grid_size)

    cliff_zone = (
        ndimage.binary_dilation(fg_mask, structure=_disk_kernel(10))
        & ~ndimage.binary_erosion(fg_mask, structure=_disk_kernel(2))
    ) | (inpaint_mask & (~fg_mask))
    s0_np = s0.detach().cpu().numpy().astype(np.float64)
    z0_pos = np.maximum(z0_flat, 1e-3)
    ang_max0 = s0_np.max(axis=1) / z0_pos

    fg_depths = np.where(fg_mask & (z_orig0_safe > 0.0), z_orig0_safe, np.inf)
    z_fg_local = ndimage.minimum_filter(fg_depths, size=13)
    z_fg_flat = z_fg_local.ravel()
    has_fg_nbr = np.isfinite(z_fg_flat)
    is_floating_mid = (
        has_fg_nbr
        & (z0_flat > z_fg_flat * 1.20)
        & (z0_flat < np.asarray(z_bg_aligned, dtype=np.float64).ravel() * 0.80)
    )
    cliff_bad = is_floating_mid | (
        has_fg_nbr & (ang_max0 > ang_cliff) & (z0_flat > z_fg_flat * 1.12)
    )
    keep0_np = ~(cliff_zone.ravel() & cliff_bad)
    if keep0_np.all():
        orig_parts_m = [m0]
        orig_parts_s = [s0]
        orig_parts_q = [q0]
        orig_parts_c = [c0]
        orig_parts_o = [o0]
    else:
        keep0 = torch.from_numpy(keep0_np).to(device=device)
        orig_parts_m = [m0[keep0]]
        orig_parts_s = [s0[keep0]]
        orig_parts_q = [q0[keep0]]
        orig_parts_c = [c0[keep0]]
        orig_parts_o = [o0[keep0]]

    # Preserve all solid surface Layer 1 splats on both the person and the visible scene
    # (including large backing splats); drop only invisible noise, blurry rear Layer 1 behind
    # the masked occluder, and silhouette-cliff edge floaters.
    total_orig = g_orig.mean_vectors.shape[1]
    if total_orig > n0:
        end1 = min(total_orig, 2 * n0)
        m1 = g_orig.mean_vectors[0, n0:end1]
        s1 = g_orig.singular_values[0, n0:end1]
        q1 = g_orig.quaternions[0, n0:end1]
        c1 = g_orig.colors[0, n0:end1]
        o1 = g_orig.opacities[0, n0:end1]

        z1 = m1[:, 2].detach().cpu().numpy().astype(np.float64)
        o1_np = o1.detach().cpu().numpy().astype(np.float64)
        s1_np = s1.detach().cpu().numpy().astype(np.float64)
        ang_max1 = s1_np.max(axis=1) / np.maximum(z1, 1e-3)
        l1_clear = ndimage.binary_dilation(inpaint_mask, structure=_disk_kernel(10))
        l1_clear_flat = l1_clear.ravel()[: len(z1)]
        z0_l1_flat = z0_flat[: len(z1)]
        cliff_zone_l1 = cliff_zone.ravel()[: len(z1)]
        has_fg_l1 = has_fg_nbr[: len(z1)]
        z_fg_l1 = z_fg_flat[: len(z1)]
        cliff_bad1 = (
            cliff_zone_l1 & has_fg_l1 & (ang_max1 > ang_cliff) & (z1 > z_fg_l1 * 1.12)
        )
        drop1_np = (
            (o1_np < min_alpha)
            | (l1_clear_flat & (z1 > z0_l1_flat * 1.08))
            | cliff_bad1
        )
        keep1 = torch.from_numpy(~drop1_np).to(device=device)
        orig_parts_m.append(m1[keep1])
        orig_parts_s.append(s1[keep1])
        orig_parts_q.append(q1[keep1])
        orig_parts_c.append(c1[keep1])
        orig_parts_o.append(o1[keep1])

        if total_orig > 2 * n0:
            orig_parts_m.append(g_orig.mean_vectors[0, 2 * n0 :])
            orig_parts_s.append(g_orig.singular_values[0, 2 * n0 :])
            orig_parts_q.append(g_orig.quaternions[0, 2 * n0 :])
            orig_parts_c.append(g_orig.colors[0, 2 * n0 :])
            orig_parts_o.append(g_orig.opacities[0, 2 * n0 :])

    # Select and ray-rescale full-density Layer 0 and surface Layer 1 of pass 2 behind the
    # masked occluder so Quest thinning leaves dual-layer coverage matching the outer scene.
    m_keep = ndimage.binary_dilation(inpaint_mask, iterations=4)
    dist_outside = ndimage.distance_transform_edt(~inpaint_mask)
    taper = np.where(inpaint_mask, 1.0, np.clip(1.0 - dist_outside / 4.5, 0.0, 1.0))

    z_target = np.asarray(z_bg_aligned, dtype=np.float64).copy()
    z_target = np.where(fg_mask, np.maximum(z_target, z_orig0_safe * 1.08), z_target)
    collar = inpaint_mask & (~fg_mask)
    z_target = np.where(collar, np.maximum(z_target, z_orig0_safe * 1.02), z_target)
    rim = m_keep & (~inpaint_mask)
    z_target = np.where(rim, np.maximum(z_target, z_orig0_safe * 1.015), z_target)

    bg_parts_m: list[torch.Tensor] = []
    bg_parts_s: list[torch.Tensor] = []
    bg_parts_q: list[torch.Tensor] = []
    bg_parts_c: list[torch.Tensor] = []
    bg_parts_o: list[torch.Tensor] = []

    def _append_bg_layer(
        start_idx: int,
        spatial_mask: np.ndarray,
        taper_weights: np.ndarray | None = None,
        z_surface_ref: np.ndarray | None = None,
    ) -> np.ndarray:
        mb = g_bg.mean_vectors[0, start_idx : start_idx + n0].to(device=device, dtype=dtype)
        sb = g_bg.singular_values[0, start_idx : start_idx + n0].to(device=device, dtype=dtype)
        qb = g_bg.quaternions[0, start_idx : start_idx + n0].to(device=device, dtype=dtype)
        cb = g_bg.colors[0, start_idx : start_idx + n0].to(device=device, dtype=dtype)
        ob = g_bg.opacities[0, start_idx : start_idx + n0].to(device=device, dtype=dtype)

        z_bg = mb[:, 2].detach().cpu().numpy().reshape(grid_size, grid_size).astype(np.float64)
        ob_np = ob.detach().cpu().numpy().reshape(grid_size, grid_size).astype(np.float64)
        sb_np = sb.detach().cpu().numpy().astype(np.float64)
        ang_max_bg = (sb_np.max(axis=1) / np.maximum(z_bg.ravel(), 1e-3)).reshape(
            grid_size, grid_size
        )
        finite_bg = (
            torch.isfinite(mb).all(dim=1) & torch.isfinite(sb).all(dim=1)
        ).detach().cpu().numpy().reshape(grid_size, grid_size)
        ray_scale = np.clip(z_target / np.clip(z_bg, 1e-3, 1e4), 0.25, 4.0)

        sel = (
            spatial_mask
            & finite_bg
            & np.isfinite(z_target)
            & (z_target > 0.3)
            & (ob_np >= min_alpha)
            & (ang_max_bg <= ang_bg_max)
        )
        if taper_weights is not None:
            sel &= taper_weights > 0.02
        if z_surface_ref is not None:
            sel &= (z_bg >= z_surface_ref * 0.88) & (z_bg <= z_surface_ref * 1.12)

        if sel.any():
            sel_t = torch.from_numpy(sel.ravel()).to(device=device)
            scale_t = torch.from_numpy(ray_scale.ravel()[sel.ravel()]).to(
                device=device, dtype=dtype
            )
            bg_parts_m.append(mb[sel_t] * scale_t[:, None])
            bg_parts_s.append(sb[sel_t] * (scale_t[:, None] * float(bg_scale_boost)))
            bg_parts_q.append(qb[sel_t])
            bg_parts_c.append(cb[sel_t])
            if taper_weights is not None:
                taper_t = torch.from_numpy(taper_weights.ravel()[sel.ravel()]).to(
                    device=device, dtype=dtype
                )
                bg_parts_o.append(ob[sel_t] * taper_t)
            else:
                bg_parts_o.append(ob[sel_t])
        return z_bg

    z_bg_raw = _append_bg_layer(0, m_keep, taper_weights=taper)
    if g_bg.mean_vectors.shape[1] >= 2 * n0:
        _append_bg_layer(n0, inpaint_mask, z_surface_ref=z_bg_raw)

    n_orig_total = int(g_orig.mean_vectors.shape[1])
    n_orig_kept = sum(int(t.shape[0]) for t in orig_parts_s)
    n_bg_added = sum(int(t.shape[0]) for t in bg_parts_s)
    n_final = n_orig_kept + n_bg_added
    if n_bg_added > 0 and n_final > n_orig_total > 0:
        # Compensate for the lower per-splat survival rate when pdsbuild thins a larger scene
        # down to a fixed budget (e.g. 600k splats).
        dilution = float(n_final) / float(n_orig_total)
        orig_scale_boost = min(1.25, dilution ** 0.78)
        orig_parts_s = [s * float(orig_scale_boost) for s in orig_parts_s]

    return type(g_orig)(
        mean_vectors=torch.cat(orig_parts_m + bg_parts_m, dim=0).unsqueeze(0),
        singular_values=torch.cat(orig_parts_s + bg_parts_s, dim=0).unsqueeze(0),
        quaternions=torch.cat(orig_parts_q + bg_parts_q, dim=0).unsqueeze(0),
        colors=torch.cat(orig_parts_c + bg_parts_c, dim=0).unsqueeze(0),
        opacities=torch.cat(orig_parts_o + bg_parts_o, dim=0).unsqueeze(0),
    )


def _import_sharp(sharp_dir: Path | None) -> None:
    if sharp_dir is not None:
        src_dir = str((sharp_dir / "src").resolve())
        root_dir = str(sharp_dir.resolve())
        for candidate in (src_dir, root_dir):
            if os.path.isdir(candidate) and candidate not in sys.path:
                sys.path.insert(0, candidate)


def _colorize_depth(z_map: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    inv = 1.0 / np.clip(z_map, 0.2, 200.0)
    lo = 1.0 / max(vmax, 0.3)
    hi = 1.0 / max(vmin, 0.2)
    norm = np.clip((inv - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    # Warm-to-cool perceptually readable colormap without matplotlib dependency.
    r = np.clip(1.5 - np.abs(4.0 * norm - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * norm - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * norm - 1.0), 0.0, 1.0)
    return np.rint(np.stack((r, g, b), axis=-1) * 255.0).astype(np.uint8)


def _render_shifted_preview(
    gaussians: Any,
    f_px: float,
    image_shape: tuple[int, int],
    shift_x_m: float = 0.22,
    preview_width: int = 512,
) -> np.ndarray:
    """Fast painter's-algorithm point-splat projection from a shifted camera for debug checks."""
    h, w = image_shape
    scale = preview_width / float(max(w, 1))
    pw = max(64, int(round(w * scale)))
    ph = max(64, int(round(h * scale)))
    f_scaled = f_px * scale

    pos = gaussians.mean_vectors[0].detach().cpu().numpy()
    col = gaussians.colors[0].detach().cpu().numpy()
    opac = gaussians.opacities[0].detach().cpu().numpy()
    # Convert linearRGB -> sRGB roughly for readable preview.
    col = np.clip(np.where(col <= 0.0031308, 12.92 * col, 1.055 * np.power(np.maximum(col, 0.0), 1.0 / 2.4) - 0.055), 0.0, 1.0)

    valid = (pos[:, 2] > 0.3) & (opac > 0.05) & np.isfinite(pos).all(axis=1)
    pos, col, opac = pos[valid], col[valid], opac[valid]

    # Translate camera by +shift_x_m -> points shift by -shift_x_m in X.
    px = np.rint((pos[:, 0] - shift_x_m) / pos[:, 2] * f_scaled + pw * 0.5).astype(np.int32)
    py = np.rint(pos[:, 1] / pos[:, 2] * f_scaled + ph * 0.5).astype(np.int32)
    in_frame = (px >= 0) & (px < pw) & (py >= 0) & (py < ph)
    px, py, z, col, opac = px[in_frame], py[in_frame], pos[in_frame, 2], col[in_frame], opac[in_frame]

    # Sort far-to-near and paint a 3x3 pixel footprint for opaque visibility checks.
    order = np.argsort(-z)
    canvas = np.zeros((ph, pw, 3), dtype=np.float32)
    canvas[:, :] = np.array([0.08, 0.08, 0.10], dtype=np.float32)
    px_s, py_s, col_s, opac_s = px[order], py[order], col[order], opac[order]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy = np.clip(py_s + dy, 0, ph - 1)
            xx = np.clip(px_s + dx, 0, pw - 1)
            w_alpha = opac_s[:, None] * (1.0 if dx == 0 and dy == 0 else 0.5)
            canvas[yy, xx] = canvas[yy, xx] * (1.0 - w_alpha) + col_s * w_alpha
    return np.clip(np.rint(canvas * 255.0), 0, 255).astype(np.uint8)


def _write_debug_artifacts(
    debug_dir: Path,
    image_rgb: np.ndarray,
    fg_mask: np.ndarray,
    inpaint_mask: np.ndarray,
    image_bg: np.ndarray,
    z_orig: np.ndarray,
    z_bg_raw: np.ndarray,
    z_bg_aligned: np.ndarray,
    g_orig: Any,
    g_merged: Any,
    f_px: float,
    image_lama: np.ndarray | None = None,
) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)
    h, w = image_rgb.shape[:2]
    Image.fromarray(image_rgb).save(debug_dir / "01_original.png")

    fg_full = np.asarray(
        Image.fromarray(fg_mask.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
    ) > 127
    inp_full = np.asarray(
        Image.fromarray(inpaint_mask.astype(np.uint8) * 255).resize(
            (w, h), Image.NEAREST
        )
    ) > 127
    overlay = image_rgb.astype(np.float32).copy()
    collar = inp_full & (~fg_full)
    overlay[fg_full] = overlay[fg_full] * 0.45 + np.array([235.0, 60.0, 60.0]) * 0.55
    overlay[collar] = overlay[collar] * 0.55 + np.array([245.0, 195.0, 50.0]) * 0.45
    Image.fromarray(np.clip(np.rint(overlay), 0, 255).astype(np.uint8)).save(
        debug_dir / "02_mask_overlay.png"
    )
    if image_lama is not None:
        Image.fromarray(image_lama).save(debug_dir / "03a_lama_bg.png")
    Image.fromarray(image_bg).save(debug_dir / "03_inpainted_bg.png")

    vmin = float(np.nanpercentile(z_orig, 2))
    vmax = float(np.nanpercentile(z_orig, 98))
    d1 = _colorize_depth(z_orig, vmin, vmax)
    d2 = _colorize_depth(z_bg_raw, vmin, vmax)
    d3 = _colorize_depth(z_bg_aligned, vmin, vmax)
    Image.fromarray(np.concatenate((d1, d2, d3), axis=1)).save(
        debug_dir / "04_depth_compare.png"
    )

    v_orig_r = _render_shifted_preview(g_orig, f_px, (h, w), shift_x_m=0.22)
    v_merg_r = _render_shifted_preview(g_merged, f_px, (h, w), shift_x_m=0.22)
    v_orig_l = _render_shifted_preview(g_orig, f_px, (h, w), shift_x_m=-0.22)
    v_merg_l = _render_shifted_preview(g_merged, f_px, (h, w), shift_x_m=-0.22)
    top = np.concatenate((v_orig_l, v_merg_l), axis=1)
    bot = np.concatenate((v_orig_r, v_merg_r), axis=1)
    Image.fromarray(np.concatenate((top, bot), axis=0)).save(
        debug_dir / "05_novel_view_compare.png"
    )


def save_ply_fast(
    gaussians: Any,
    f_px: float,
    image_shape: tuple[int, int],
    path: Path | str,
) -> None:
    """Write a SHARP-compatible 3DGS .ply without building Python tuple lists per splat."""
    from plyfile import PlyData, PlyElement

    xyz = gaussians.mean_vectors.flatten(0, 1).detach().cpu().numpy().astype(np.float32, copy=False)
    scales = np.maximum(
        gaussians.singular_values.flatten(0, 1).detach().cpu().numpy().astype(np.float32, copy=False),
        1e-8,
    )
    scale_logits = np.log(scales).astype(np.float32, copy=False)
    quats = gaussians.quaternions.flatten(0, 1).detach().cpu().numpy().astype(np.float32, copy=False)

    lin_rgb = gaussians.colors.flatten(0, 1).detach().cpu().numpy().astype(np.float32, copy=False)
    srgb = np.where(
        lin_rgb <= 0.0031308,
        lin_rgb * 12.92,
        1.055 * np.power(np.maximum(lin_rgb, 0.0031308), 1.0 / 2.4) - 0.055,
    )
    coeff_degree0 = float(np.sqrt(1.0 / (4.0 * np.pi)))
    sh_dc = ((srgb - 0.5) / coeff_degree0).astype(np.float32, copy=False)

    opac = np.clip(
        gaussians.opacities.flatten(0, 1).detach().cpu().numpy().astype(np.float32, copy=False),
        1e-6,
        1.0 - 1e-6,
    )
    opacity_logits = np.log(opac / (1.0 - opac)).astype(np.float32, copy=False)

    dtype_full = [
        (attribute, "f4")
        for attribute in ["x", "y", "z"]
        + [f"f_dc_{i}" for i in range(3)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    ]
    num_gaussians = len(xyz)
    elements = np.empty(num_gaussians, dtype=dtype_full)
    elements["x"] = xyz[:, 0]
    elements["y"] = xyz[:, 1]
    elements["z"] = xyz[:, 2]
    elements["f_dc_0"] = sh_dc[:, 0]
    elements["f_dc_1"] = sh_dc[:, 1]
    elements["f_dc_2"] = sh_dc[:, 2]
    elements["opacity"] = opacity_logits
    elements["scale_0"] = scale_logits[:, 0]
    elements["scale_1"] = scale_logits[:, 1]
    elements["scale_2"] = scale_logits[:, 2]
    elements["rot_0"] = quats[:, 0]
    elements["rot_1"] = quats[:, 1]
    elements["rot_2"] = quats[:, 2]
    elements["rot_3"] = quats[:, 3]
    vertex_elements = PlyElement.describe(elements, "vertex")

    image_height, image_width = image_shape

    image_size_array = np.empty(2, dtype=[("image_size", "u4")])
    image_size_array["image_size"] = np.array([image_width, image_height], dtype=np.uint32)
    image_size_element = PlyElement.describe(image_size_array, "image_size")

    intrinsic_array = np.empty(9, dtype=[("intrinsic", "f4")])
    intrinsic_array["intrinsic"] = np.array(
        [
            f_px, 0.0, image_width * 0.5,
            0.0, f_px, image_height * 0.5,
            0.0, 0.0, 1.0,
        ],
        dtype=np.float32,
    )
    intrinsic_element = PlyElement.describe(intrinsic_array, "intrinsic")

    extrinsic_array = np.empty(16, dtype=[("extrinsic", "f4")])
    extrinsic_array["extrinsic"] = np.eye(4, dtype=np.float32).ravel()
    extrinsic_element = PlyElement.describe(extrinsic_array, "extrinsic")

    frame_array = np.empty(2, dtype=[("frame", "i4")])
    frame_array["frame"] = np.array([1, num_gaussians], dtype=np.int32)
    frame_element = PlyElement.describe(frame_array, "frame")

    disparity_array = np.empty(2, dtype=[("disparity", "f4")])
    disp = 1.0 / np.maximum(xyz[:, 2], 1e-6)
    finite_disp = disp[np.isfinite(disp)]
    if len(finite_disp) > 0:
        disparity_array["disparity"] = np.quantile(finite_disp, [0.1, 0.9]).astype(np.float32)
    else:
        disparity_array["disparity"] = np.array([0.0, 1.0], dtype=np.float32)
    disparity_element = PlyElement.describe(disparity_array, "disparity")

    color_space_array = np.empty(1, dtype=[("color_space", "u1")])
    color_space_array["color_space"] = np.array([0], dtype=np.uint8)
    color_space_element = PlyElement.describe(color_space_array, "color_space")

    version_array = np.empty(3, dtype=[("version", "u1")])
    version_array["version"] = np.array([1, 5, 0], dtype=np.uint8)
    version_element = PlyElement.describe(version_array, "version")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        PlyData(
            [
                vertex_elements,
                extrinsic_element,
                intrinsic_element,
                image_size_element,
                frame_element,
                disparity_element,
                color_space_element,
                version_element,
            ]
        ).write(f)


def process_photo(
    photo: Path,
    out_ply: Path,
    *,
    sharp_dir: Path | None = None,
    sharp_checkpoint: Path | None = None,
    lama_checkpoint: Path | None = None,
    device_name: str = "default",
    depth_ratio: float = 1.15,
    score_thresh: float = 0.55,
    dilate_px: int = 9,
    max_inpaint_size: int = 1024,
    inpainter: str = "auto",
    sdxl_model: str = SDXL_INPAINT_MODEL_ID,
    use_semantic: bool = True,
    debug_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full Variant B pipeline from a single photo to an occlusion-filled .ply."""
    _import_sharp(sharp_dir)
    from sharp.cli.predict import predict_image
    from sharp.models import PredictorParams, create_predictor
    from sharp.utils import io as sharp_io

    device = _select_device(device_name)
    active_inpainter = _resolve_inpainter(inpainter, device)
    print(f"[inpaint] device={device.type}, inpainter={active_inpainter}", flush=True)
    image_rgb, _, f_px = sharp_io.load_rgb(photo)
    h, w = image_rgb.shape[:2]

    if sharp_checkpoint is None:
        state_dict = torch.hub.load_state_dict_from_url(SHARP_DEFAULT_URL, progress=True)
    else:
        state_dict = torch.load(sharp_checkpoint, weights_only=True)

    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    del state_dict
    gc.collect()
    predictor.eval()
    predictor.to(device)

    g_orig = predict_image(predictor, image_rgb, f_px, device).to(torch.device("cpu"))
    print("PROGRESS_STAGE: Filling occlusions", flush=True)

    grid_size = int(predictor.output_resolution)
    n0 = grid_size * grid_size
    z_orig = (
        g_orig.mean_vectors[0, :n0, 2]
        .detach()
        .numpy()
        .reshape(grid_size, grid_size)
        .astype(np.float64)
    )

    if device.type == "cuda":
        predictor.to("cpu")
        torch.cuda.empty_cache()

    fg_mask, inpaint_mask = build_occluder_mask(
        image_rgb,
        z_orig,
        device=device,
        depth_ratio=depth_ratio,
        score_thresh=score_thresh,
        dilate_px=dilate_px,
        use_semantic=use_semantic,
    )

    out_ply.parent.mkdir(parents=True, exist_ok=True)
    if not inpaint_mask.any():
        del predictor
        gc.collect()
        save_ply_fast(g_orig, f_px, (h, w), out_ply)
        return {
            "masked_fraction": 0.0,
            "orig_splats": int(g_orig.mean_vectors.shape[1]),
            "final_splats": int(g_orig.mean_vectors.shape[1]),
        }

    lama = load_lama_model(device, lama_checkpoint)
    try:
        image_lama = inpaint_lama(
            image_rgb, inpaint_mask, lama, device, max_size=max_inpaint_size
        )
    finally:
        del lama
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if active_inpainter == "sdxl":
        image_bg = inpaint_sdxl_refine(
            image_rgb,
            image_lama,
            inpaint_mask,
            device,
            model_id=sdxl_model,
        )
    else:
        image_bg = image_lama

    predictor.to(device)
    g_bg = predict_image(predictor, image_bg, f_px, device).to(torch.device("cpu"))
    del predictor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    z_bg_raw = (
        g_bg.mean_vectors[0, :n0, 2]
        .detach()
        .numpy()
        .reshape(grid_size, grid_size)
        .astype(np.float64)
    )
    z_bg_aligned = align_background_depth(z_orig, z_bg_raw, inpaint_mask)
    g_merged = merge_scene_gaussians(
        g_orig, g_bg, fg_mask, inpaint_mask, z_bg_aligned, grid_size=grid_size
    )

    if debug_dir is not None:
        _write_debug_artifacts(
            debug_dir,
            image_rgb,
            fg_mask,
            inpaint_mask,
            image_bg,
            z_orig,
            z_bg_raw,
            z_bg_aligned,
            g_orig,
            g_merged,
            f_px,
            image_lama=image_lama if active_inpainter == "sdxl" else None,
        )

    orig_splats = int(g_orig.mean_vectors.shape[1])
    final_splats = int(g_merged.mean_vectors.shape[1])
    del g_orig, g_bg
    gc.collect()

    save_ply_fast(g_merged, f_px, (h, w), out_ply)
    return {
        "masked_fraction": float(inpaint_mask.mean()),
        "orig_splats": orig_splats,
        "final_splats": final_splats,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("photo", type=Path, help="Input photo path")
    ap.add_argument("-o", "--out", required=True, type=Path, help="Output .ply path")
    ap.add_argument("--sharp-dir", type=Path, default=None, help="Path to ml-sharp checkout")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Optional SHARP .pt path")
    ap.add_argument("--lama-checkpoint", type=Path, default=None, help="Optional big-lama.pt path")
    ap.add_argument("--device", default="default", choices=("default", "cpu", "cuda", "mps"))
    ap.add_argument("--depth-ratio", type=float, default=1.15)
    ap.add_argument("--score-thresh", type=float, default=0.55)
    ap.add_argument("--dilate-px", type=int, default=9)
    ap.add_argument("--max-inpaint-size", type=int, default=1024)
    ap.add_argument("--inpainter", default="auto", choices=("auto", "sdxl", "lama"))
    ap.add_argument("--sdxl-model", default=SDXL_INPAINT_MODEL_ID)
    ap.add_argument("--no-semantic", action="store_true", help="Disable Mask R-CNN")
    ap.add_argument("--debug-dir", type=Path, default=None, help="Write diagnostic PNGs here")
    args = ap.parse_args(argv)

    if not args.photo.is_file():
        ap.error(f"photo not found: {args.photo}")
    stats = process_photo(
        args.photo,
        args.out,
        sharp_dir=args.sharp_dir,
        sharp_checkpoint=args.checkpoint,
        lama_checkpoint=args.lama_checkpoint,
        device_name=args.device,
        depth_ratio=args.depth_ratio,
        score_thresh=args.score_thresh,
        dilate_px=args.dilate_px,
        max_inpaint_size=args.max_inpaint_size,
        inpainter=args.inpainter,
        sdxl_model=args.sdxl_model,
        use_semantic=not args.no_semantic,
        debug_dir=args.debug_dir,
    )
    print(
        f"[inpaint] mask {stats['masked_fraction'] * 100:.1f}%, "
        f"{stats['orig_splats']:,} -> {stats['final_splats']:,} splats -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
