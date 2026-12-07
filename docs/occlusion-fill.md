# Filling hidden areas in single-photo splat scenes

## Feasibility

There are two distinct goals:

- **Gap cover:** extend nearby background geometry and appearance behind a foreground
  object. This is inexpensive, works with the existing PDS format and Quest renderer,
  and can hide some disocclusion holes during small head movements. It cannot invent
  the missing structure correctly.
- **Plausible scene completion:** generate unseen texture and geometry, align their
  depth with the observed scene, and check consistency from multiple viewpoints.
  This is a separate, substantially heavier generation pipeline. A single photo
  cannot establish what was actually behind a person or object; additional photos
  would provide real reconstruction evidence rather than guesses.

SHARP already predicts two Gaussian layers: one for visible surfaces and another
that may represent occluded regions and view-dependent effects. Its paper describes
perceptual supervision encouraging plausible inpainting, but targets **nearby views**,
not walking around the photographed objects. Preserve this existing rear layer
rather than painting a second copy over it.

Sources: [SHARP paper, sections 3.2, 3.4, A.3 and D.6](https://arxiv.org/html/2512.10685v1),
[SHARP coordinate convention and CLI](https://github.com/apple-aiml-research/ml-sharp).

## Implemented experiment: local background extension

`tools/fill_splats.py` is an opt-in NumPy-only preprocessing pass, between PLY
conversion and PDS building. It uses the capture-camera origin and OpenCV axes
(X right, Y down, Z forward), as produced by SHARP. It is **not appropriate for an
arbitrary world-space PLY** unless that scene is first transformed to camera space.

The pass:

1. Builds a center-sampled angular grid from `x/z, y/z`, ignoring very transparent,
   invalid, behind-camera and extreme outlier samples for analysis only.
2. Finds foreground/background depth discontinuities, requiring a background depth
   greater than the foreground by the configured ratio. Donors need neighboring
   depth support, so an isolated distant splat cannot seed a fill.
3. Propagates original background splats a bounded distance into occupied foreground
   cells, at the background donor's depth. It does not fill empty image borders.
4. Copies donor color, alpha and rotation, and keeps its scale or grows it by at most
   a factor of two to reduce grid gaps. Existing records remain byte-for-byte intact
   in the intermediate `.splat`; cells with an existing deeper layer are not duplicated.
5. Limits the number of additions. The normal PDS splat budget still applies, so
   subsequent random thinning can remove both original and added splats.

This is a heuristic cover, not semantic person detection or 3D reconstruction.
It can stretch texture, propagate the wrong side of an edge, miss sparse backgrounds,
or leave holes behind wide objects. The angular grid is not calibrated image pixels;
its center-only sampling is approximate and does not measure full Gaussian coverage.
Translucent foregrounds may change appearance when more background is added.
Larger radii trade fewer holes for more invented flat background. Leave it off until
the result has been inspected for the intended photo and head-motion range.

### Usage

Enable it for newly uploaded photos; existing scenes and custom `--pipeline`
generators are unchanged:

```bash
./start.sh --fill-occlusions
# Windows: start.bat --fill-occlusions
# Optional extension distance, in angular-grid steps:
./start.sh --fill-occlusions --fill-radius 16
```

Or process an existing camera-space `.splat` without changing the source:

```bash
python3 tools/fill_splats.py scene.splat -o scene.filled.splat \
  --radius 24 --resolution 512 --depth-ratio 1.15 --max-added 100000
python3 tools/pdsbuild.py build scene.filled.splat -o scene.pds --max-splats 600000
```

Run the tool tests with NumPy installed (already required by the photo pipeline):

```bash
python3 -m unittest discover -s tools -p 'test_*.py'
```

Automated tests cover depth separation, preservation of source attributes and native
rear layers, bounded propagation, empty-region safety, malformed files, and pipeline
integration. These are not proof of perceptual quality on a headset.

## Route to more complete reconstruction

The next substantial approach would be masked background RGB inpainting plus
background depth completion, followed by conversion to a separate splat layer.
That layer must be aligned to SHARP's metric depth and composited behind the original
foreground; simply predicting another full scene and concatenating it would duplicate
surfaces and can produce incompatible depth scales. Novel-view renders should guide
refinement so different eye positions do not reveal inconsistent hallucinations.

Keep this work on the library PC, with the completed result sent to Quest as ordinary
PDS splats. Model choice, licensing, download size, inference hardware and visual
evaluation remain open; this experiment does not add a generative model or claim
full reconstruction.
