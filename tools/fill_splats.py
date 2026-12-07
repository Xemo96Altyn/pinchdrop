#!/usr/bin/env python3
"""Experimental background extension for camera-origin, OpenCV-frame .splat scenes."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _fields(records, start, count):
    return records[:, start:start + count * 4].copy().view("<f4").reshape(-1, count)


def _footprint_scale(records, positions, pitch):
    """Grow by at most 2x to reduce gaps introduced by the projection grid."""
    scales = _fields(records, 12, 3)
    q = (records[:, 28:32].astype(np.float64) - 128.0) / 128.0
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    w, x, y, z = q.T
    rx = np.stack((1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)), 1)
    ry = np.stack((2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)), 1)
    rz = np.stack((2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)), 1)
    uv = positions[:, :2] / positions[:, 2:3]
    sigma_u = np.linalg.norm((rx - uv[:, :1] * rz) * scales, axis=1) / positions[:, 2]
    sigma_v = np.linalg.norm((ry - uv[:, 1:] * rz) * scales, axis=1) / positions[:, 2]
    growth = np.clip(pitch / (2 * np.maximum(np.minimum(sigma_u, sigma_v), 1e-12)), 1, 2)
    growth = np.minimum(growth, np.finfo(np.float32).max / scales.max(axis=1).astype(np.float64))
    return scales * growth[:, None]


def fill_splats(records, *, resolution=512, radius=24, depth_ratio=1.15, max_added=100000):
    """Append cloned background splats behind depth edges; never modify input records.

    The capture camera must be at the origin looking along +Z. Radius is measured
    in 8-connected projection-grid steps, not metres or source-photo pixels.
    """
    if not 8 <= resolution <= 2048:
        raise ValueError("resolution must be between 8 and 2048")
    if not 1 <= radius <= 128:
        raise ValueError("radius must be between 1 and 128")
    if not np.isfinite(depth_ratio) or depth_ratio <= 1:
        raise ValueError("depth ratio must be finite and greater than 1")
    if max_added < 0:
        raise ValueError("max-added must be nonnegative")
    if records.dtype != np.uint8 or records.ndim != 2 or records.shape[1] != 32:
        raise ValueError("expected an N x 32 uint8 array")
    if len(records) == 0 or max_added == 0:
        return records.copy()

    pos = _fields(records, 0, 3)
    scales = _fields(records, 12, 3)
    valid = (np.isfinite(pos).all(1) & np.isfinite(scales).all(1)
             & (pos[:, 2] > 1e-5) & (scales > 0).all(1) & (records[:, 27] >= 32)
             & (records[:, 28:32] != 128).any(1))
    indices = np.flatnonzero(valid)
    if len(indices) < 4:
        return records.copy()
    uv = pos[indices, :2].astype(np.float64) / pos[indices, 2:3]
    # Outlier splats must not consume almost the entire grid resolution.
    lo, hi = np.quantile(uv, [0.005, 0.995], axis=0)
    span = hi - lo
    if (span <= 1e-9).any():
        return records.copy()
    inside = ((uv >= lo) & (uv <= hi)).all(1)
    indices, uv = indices[inside], uv[inside]
    pitch = float(span.max() / (resolution - 1))
    width, height = np.minimum(resolution, np.ceil(span / pitch).astype(int) + 1)
    xy = np.rint((uv - lo) / pitch).astype(int)
    cells = xy[:, 1] * width + xy[:, 0]
    order = np.lexsort((indices, pos[indices, 2], cells))
    unique, first, counts = np.unique(cells[order], return_index=True, return_counts=True)
    front = np.full(width * height, -1, dtype=np.int64)
    back = np.full(width * height, -1, dtype=np.int64)
    front[unique] = indices[order[first]]
    back[unique] = indices[order[first + counts - 1]]
    front, back = front.reshape(height, width), back.reshape(height, width)
    depths = np.append(pos[:, 2].astype(np.float64), np.inf)
    front_depth = depths[front]
    occupied = front >= 0
    neighbors = []
    support = np.zeros(front.shape, dtype=np.uint8)
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                   (0, 1), (1, -1), (1, 0), (1, 1)):
        target = (slice(max(0, dy), min(height, height + dy)),
                  slice(max(0, dx), min(width, width + dx)))
        source = (slice(max(0, -dy), min(height, height - dy)),
                  slice(max(0, -dx), min(width, width - dx)))
        neighbors.append((target, source))
        support[target] += (occupied[target] & occupied[source]
                            & (front_depth[source] <= front_depth[target] * 1.1)
                            & (front_depth[source] >= front_depth[target] / 1.1))
    owners = np.full_like(front, -1)
    frontier = np.where(support >= 2, front, -1)

    for _ in range(radius):
        proposed = np.full_like(front, -1)
        best_depth = np.full(front.shape, np.inf)
        for target, source in neighbors:
            candidate = frontier[source]
            z = depths[candidate]
            take = (occupied[target] & (owners[target] < 0) & (candidate >= 0)
                    & (z > front_depth[target] * depth_ratio) & (z < best_depth[target]))
            proposed[target][take] = candidate[take]
            best_depth[target][take] = z[take]
        new = proposed >= 0
        if not new.any():
            break
        owners[new] = proposed[new]
        frontier = proposed

    # SHARP can already predict a rear layer: preserve it instead of doubling it.
    native_rear = occupied & (depths[back] > front_depth * depth_ratio)
    ys, xs = np.nonzero((owners >= 0) & ~native_rear)
    if len(xs) > max_added:
        selection = np.linspace(0, len(xs) - 1, max_added, dtype=int)
        ys, xs = ys[selection], xs[selection]
    if not len(xs):
        return records.copy()
    donor = owners[ys, xs]
    added = records[donor].copy()
    positions = pos[donor].copy()
    positions[:, :2] = (lo + np.stack((xs, ys), 1) * pitch) * positions[:, 2:3]
    added[:, :12] = positions.astype("<f4").view(np.uint8).reshape(-1, 12)
    new_scales = _footprint_scale(added, positions, pitch)
    added[:, 12:24] = new_scales.astype("<f4").view(np.uint8).reshape(-1, 12)
    return np.concatenate((records, added))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--out", required=True, type=Path)
    parser.add_argument("--resolution", type=int, default=512, help="longest projection-grid side (8..2048)")
    parser.add_argument("--radius", type=int, default=24, help="extension in grid steps (1..128)")
    parser.add_argument("--depth-ratio", type=float, default=1.15, help="minimum background/foreground depth ratio")
    parser.add_argument("--max-added", type=int, default=100000, help="additional splat budget (0 disables fill)")
    args = parser.parse_args(argv)
    try:
        if (args.source.resolve() == args.out.resolve()
                or (args.out.exists() and args.source.samefile(args.out))):
            raise ValueError("output must differ from source")
        raw = args.source.read_bytes()
        if len(raw) % 32:
            raise ValueError("input size must be a multiple of the 32-byte .splat record")
        records = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 32)
        filled = fill_splats(records, resolution=args.resolution, radius=args.radius,
                             depth_ratio=args.depth_ratio, max_added=args.max_added)
        filled.tofile(args.out)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"[fill] {len(records):,} original + {len(filled) - len(records):,} background splats -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
