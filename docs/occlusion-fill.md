# Filling hidden areas in single-photo splat scenes

## Overview

When viewing a single-photo 3D Gaussian splat scene in a VR headset, moving your head exposes
background regions that were occluded by foreground people or objects in the original photo.

PinchDrop offers two opt-in fill modes behind `--fill-occlusions`, both running on the library PC
and producing standard `.pds` scenes for the Quest renderer:

1. **`--fill-mode inpaint` (default):** Context-aware 2D background inpainting + 2nd ML-SHARP pass
   + disparity alignment (`tools/inpaint_scene.py`). Reconstructs plausible background texture and
   3D geometry behind foreground objects.
2. **`--fill-mode extend` (legacy):** Fast local splat propagation (`tools/fill_splats.py`). Extends
   neighboring background splats behind depth discontinuities with no additional neural models.

---

## Context-aware completion (`--fill-mode inpaint`)

`tools/inpaint_scene.py` orchestrates the following stages:

1. **Pass 1 (`ML-SHARP`):** Predicts the original 3D Gaussians and Layer 0 metric depth (`768×768`).
2. **Hybrid occluder mask:**
   - **Semantic instances (`Mask R-CNN v2`):** When a foreground person is detected, masks the
     person plus touching carried/held accessories (`attach_person_accessories`), validates both
     depth ratio and minimum VR parallax (`Δ(1/z)`), excludes the bottom 20% of each bounding
     box so standing feet on a floor stay accepted, and snaps upper/side edges to sharp depth
     boundaries. When no person is detected, falls back to non-person semantic occluders with a
     stricter parallax threshold plus bidirectional depth-bridge detection.
   - **Bidirectional depth-bridge scan:** On non-person scenes, detects non-semantic foreground
     occluders (pillars, trees, poles, statues) flanked by sharp bilateral parallax jumps, closes
     interior gaps via depth-consistent region growing, and ignores distant buildings/sky and
     smooth floors/walls.
   - The mask is dilated by 9 px on the `768×768` grid (with bottom-border extension for
     shoe/foot coverage) to cover silhouette halos.
3. **2D background inpainting (`Big-LaMa` → `SDXL-Inpaint`):**
   - **Coarse fill (`Big-LaMa`):** Removes the foreground cleanly with zero trace of the object.
   - **Sharp refinement (`--inpainter auto` on CUDA / `--inpainter sdxl`):** Crops a padded
     context region around the mask and refines the LaMa base using
     `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` (`strength=0.78`) for sharp,
     photorealistic background textures. Pass `--inpainter lama` (or run on CPU) for the fast
     LaMa-only fill. Pixels outside the mask stay 100% original.
4. **Pass 2 (`ML-SHARP`):** Predicts clean background Gaussians from the inpainted RGB image using
   the exact same focal length `f_px`.
5. **Two-stage disparity alignment (`1/z`):**
   - Fits a robust Huber-IRLS affine transform per component (around a dilated ring) to match
     SHARP's global scale shift when foreground objects are removed.
   - Solves a 2D discrete Laplace equation on the boundary residuals (`∇²u = 0`) so pass-2
     disparity meets pass-1 seamlessly along the entire mask border.
6. **Ray-consistent compositing:** Keeps pass-1 Layer 0 and solid surface Layer 1 intact on the
   foreground and visible scene (dropping only silhouette-cliff edge floaters, near-transparent
   noise `< 0.03`, and blurry rear Layer 1 behind the occluder), adds dual-layer surface pass-2
   background splats strictly behind the foreground with a 4 px feathered collar, and applies a
   coverage-preserving dilution scale compensation to pass-1 splats so random budget thinning
   preserves foreground solidity.

### Model weights & licenses

- **Apple ML-SHARP** (`sharp_2572gikvuh.pt`): Apple noncommercial research license.
- **Big-LaMa** (`big-lama.pt`, ~200 MB, Apache 2.0): downloaded on first `--fill-occlusions` run
  from `simple-lama-inpainting` releases into `$TORCH_HOME/checkpoints/big-lama.pt`
  (`library/.cache/torch` when launched via `start.bat` / `start.sh`).
- **Torchvision Mask R-CNN ResNet50-FPN v2** (BSD-3-Clause): cached in `$TORCH_HOME/checkpoints/`.
- **SDXL Inpainting** (`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`, OpenRAIL++): cached in
  `$HF_HOME` (`library/.cache/huggingface`) when running `--inpainter auto`/`sdxl` on CUDA.

### Usage

Enable it for newly uploaded photos; existing scenes and custom `--pipeline` generators are unchanged:

```bash
./start.sh --fill-occlusions
# Windows: start.bat --fill-occlusions

# Legacy lightweight splat extension instead of inpainting:
./start.sh --fill-occlusions --fill-mode extend --fill-radius 16
```

Run standalone with diagnostic previews (`01_original.png` .. `05_novel_view_compare.png`):

```bash
python3 tools/inpaint_scene.py photo.jpg -o scene.ply \
  --sharp-dir vendor/ml-sharp --debug-dir debug_out
python3 tools/ply_to_splat.py scene.ply -o scene.splat --min-depth 0.3
python3 tools/pdsbuild.py build scene.splat -o scene.pds --max-splats 600000 --thinning random
```

---

## Legacy mode: local background extension (`tools/fill_splats.py`)

`tools/fill_splats.py` is a NumPy-only pass between `.splat` conversion and `pdsbuild.py` that
propagates nearby background splats along a `512×512` projection grid in camera space (OpenCV
axes, capture camera at origin looking along `+Z`).

Standalone CLI:

```bash
python3 tools/fill_splats.py scene.splat -o scene.filled.splat \
  --radius 24 --resolution 512 --depth-ratio 1.15 --max-added 100000
python3 tools/pdsbuild.py build scene.filled.splat -o scene.pds --max-splats 600000
```

## Tests

Run all tool tests from the repository root:

```bash
python3 -m unittest discover -s tools -p 'test_*.py'
```
