"""3DGS PLY -> .splat (32-byte records), the bridge pdsbuild already understands.

`pdsbuild build` can read PLY directly, but its reader is deliberately dependency-free (stdlib only)
and a 1.2M-splat regressor export is exactly where hand-rolled binary parsing gets fragile. This
script uses `plyfile` and writes the same 32-byte layout the rest of the toolchain speaks:

    pos    3 x float32   metres, OpenCV frame (x right, y down, z forward)
    scale  3 x float32   metres (linear, exp'd if the PLY stores logs - detected from the values)
    rgba   4 x uint8
    quat   4 x uint8     (w, x, y, z) packed as 0..255, PDS reads the same order

Usage:
    python tools/ply_to_splat.py scene.ply -o scene.splat [--min-depth 0.3] [--max-depth 500]

Requires: numpy, plyfile  (pip install plyfile)
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def _col(vertex, name, default=0.0):
    try:
        return np.asarray(vertex[name], dtype=np.float64)
    except (KeyError, ValueError):
        return np.full(len(vertex), default, dtype=np.float64)


def _rot_wxyz(w, x, y, z):
    """Rotation matrix (active, so v' = R v) from the scalar part w and the vector part x, y, z."""
    R = np.empty((len(w), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z);     R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y);     R[:, 2, 1] = 2 * (y * z + w * x);     R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _face_on_share(order_wxyz, pos, scale):
    """Fraction of splats whose flattened axis points (within ~25 degrees) along the capture ray.

    A monocular regressor only sees surfaces that face its camera, and a 3DGS splat is a disc lying on
    its surface, so the thin axis has to lie along the ray. Correct reading: ~70%. A scrambled
    quaternion order lands at ~28%, the random-orientation floor is ~10%.
    """
    w, x, y, z = order_wxyz
    thin = np.argmin(scale, axis=1)
    i = np.arange(len(w))
    R = _rot_wxyz(w, x, y, z)
    axis = np.stack([R[i, 0, thin], R[i, 1, thin], R[i, 2, thin]], 1)
    axis /= np.maximum(1e-9, np.linalg.norm(axis, axis=1, keepdims=True))
    ray = -pos / np.maximum(1e-9, np.linalg.norm(pos, axis=1, keepdims=True))
    return float((np.abs((axis * ray).sum(1)) > 0.9).mean())


def _as_wxyz(q, mode):
    """Return the quaternions as (w, x, y, z)."""
    if mode == "wxyz":
        return q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return q[:, 3], q[:, 0], q[:, 1], q[:, 2]


def _resolve_quat_order(q, pos, scale, mode):
    """Return (w, x, y, z) arrays for the file's component order.

    No guessing by default: SHARP documents (w, x, y, z) - see `quaternions_from_rotation_origin`
    in sharp/utils/linalg.py, which reorders scipy's (x, y, z, w) to put w first - and INRIA 3DGS
    writes w first as well. `auto` exists for exports of unknown provenance and decides between the
    two orders on how many splat discs end up facing the capture camera.
    """
    if mode != "auto":
        return _as_wxyz(q, mode)
    n = len(q)
    sample = np.random.default_rng(3).choice(n, size=min(n, 50000), replace=False)
    share_w = _face_on_share(_as_wxyz(q[sample], "wxyz"), pos[sample], scale[sample])
    share_x = _face_on_share(_as_wxyz(q[sample], "xyzw"), pos[sample], scale[sample])
    pick = "wxyz" if share_w >= share_x else "xyzw"
    print(f"[ply2splat] quaternion order: as (w,x,y,z) {100 * share_w:.0f}% of discs face the camera, "
          f"as (x,y,z,w) {100 * share_x:.0f}% -> {pick}")
    if abs(share_w - share_x) < 0.10:
        print("[ply2splat] warning: the two readings are close, check --quat-order by hand")
    return _as_wxyz(q, pick)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def main(argv=None):
    ap = argparse.ArgumentParser(description="convert a 3DGS PLY into a 32-byte .splat")
    ap.add_argument("source")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--min-depth", type=float, default=0.0,
                    help="drop splats with z below this (regressors emit a shell behind the camera)")
    ap.add_argument("--max-depth", type=float, default=0.0, help="drop splats beyond this (0 = keep)")
    ap.add_argument("--alpha-cut", type=float, default=0.0, help="drop splats with alpha below this")
    ap.add_argument("--quat-order", choices=("wxyz", "xyzw", "auto"), default="wxyz",
                    help="component order of rot_0..3 in the source file (default wxyz, which is what "
                         "SHARP and INRIA 3DGS write); auto compares how many splat discs end up facing "
                         "the capture camera")
    a = ap.parse_args(argv)

    try:
        from plyfile import PlyData
    except ImportError:
        sys.exit("ply_to_splat: needs plyfile (pip install plyfile)")

    ply = PlyData.read(a.source)
    v = ply["vertex"]
    n = len(v.data)
    pos = np.stack([_col(v, "x"), _col(v, "y"), _col(v, "z")], 1)

    # 3DGS PLYs store log scales; a few exporters write them linearly (positive, metre-ish values).
    scale = np.stack([_col(v, "scale_0", -6.0), _col(v, "scale_1", -6.0), _col(v, "scale_2", -6.0)], 1)
    # Decide log vs linear on the median, not the max: a log-scale export legitimately contains a few
    # positive values (splats metres across), while its median sits around -5. A linear export has a
    # small positive median.
    if float(np.nanmedian(scale)) < 0.0:
        scale = np.exp(np.clip(scale, -20.0, 2.0))
    else:
        print("[ply2splat] scales look linear, keeping them as metres")
        scale = np.clip(scale, 1e-6, 7.0)

    alpha = _sig(np.stack([_col(v, "opacity", 0.0)], 1)[:, 0])
    if _col(v, "f_dc_0", np.nan).any() and not np.isnan(_col(v, "f_dc_0", np.nan)).all():
        sh = 0.28209479177387814  # Y_0^0
        rgb = np.stack([_col(v, "f_dc_0"), _col(v, "f_dc_1"), _col(v, "f_dc_2")], 1) * sh + 0.5
    else:
        rgb = np.stack([_col(v, "red", 0.5), _col(v, "green", 0.5), _col(v, "blue", 0.5)], 1)
    rgb = np.clip(rgb, 0.0, 1.0)

    q = np.stack([_col(v, "rot_0", 1.0), _col(v, "rot_1"), _col(v, "rot_2"), _col(v, "rot_3")], 1)
    q /= np.maximum(1e-9, np.linalg.norm(q, axis=1, keepdims=True))
    # rot_0..3 is (w, x, y, z) for both SHARP and INRIA 3DGS, which is also what the PDS container and
    # the shader read. Getting this wrong rotates every ellipsoid to a wrong orientation: the cloud
    # then reads as thin slivers edge-on that swell into blobs from the side.
    qw, qx, qy, qz = _resolve_quat_order(q, pos, scale, a.quat_order)
    q = np.stack([qw, qx, qy, qz], 1)

    good = np.isfinite(pos).all(1) & np.isfinite(scale).all(1)
    if a.min_depth > 0:
        good &= pos[:, 2] > a.min_depth
    if a.max_depth > 0:
        good &= pos[:, 2] < a.max_depth
    if a.alpha_cut > 0:
        good &= alpha >= a.alpha_cut
    dropped = n - int(good.sum())
    if dropped:
        print(f"[ply2splat] dropped {dropped:,} splats (finite/depth/alpha filters)")

    rec = np.zeros((int(good.sum()), 32), dtype=np.uint8)
    rec[:, 0:12] = pos[good].astype("<f4").view(np.uint8).reshape(-1, 12)
    rec[:, 12:24] = scale[good].astype("<f4").view(np.uint8).reshape(-1, 12)
    rec[:, 24:27] = np.rint(rgb[good] * 255.0).astype(np.uint8)
    rec[:, 27] = np.rint(alpha[good] * 255.0).astype(np.uint8)
    rec[:, 28:32] = np.rint((q[good] + 1.0) * 127.5).astype(np.uint8)
    rec.tofile(a.out)

    z = pos[good][:, 2]
    print(f"[ply2splat] wrote {a.out}: {len(rec):,} splats, z {z.min():.2f}..{z.max():.2f} m, "
          f"sigma median {np.median(scale[good].max(1)) * 1000:.1f} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
