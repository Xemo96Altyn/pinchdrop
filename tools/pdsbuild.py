#!/usr/bin/env python3
"""pdsbuild - convert Gaussian-splat scenes into the portable PDS v1 container.

PDS v1 is the on-disk format of the PinchDrop port: a chunked, quantised, GPU-friendly
container that any engine can read with a few hundred lines.

    pdsbuild build scene.ply -o out/scene.pds --max-splats 600000 --title "Waterfall"
    pdsbuild info  out/scene.pds
    pdsbuild verify out/scene.pds --source scene.ply

Inputs:  .splat (32 B/point), .ply (3DGS ascii or binary little-endian).
         .sog/.spz must be converted first (see --help of the `build` command).

No third-party dependencies; pure Python 3.8+.
"""
import argparse
import json
import math
import os
import random
import struct
import sys

MAGIC = b"PDS1"
VERSION = 1
HEADER = struct.Struct("<4sHIIII fff I fffff 4f I")
# magic, version, header_size, flags, chunk_count, splat_count,
# scale_log_min, scale_log_max, alpha_cut, chunk_size,
# yaw_deg, scale, translation xyz, reserved[4], lod_levels
CHUNK = struct.Struct("<I I 3f 3f 6s")  # offset, count, aabb min, aabb max, reserved
SPLAT = 20  # bytes: u16x3 pos, u16x3 scale, u8x4 quat, u8x4 rgba
SPLAT_STRUCT = struct.Struct("<3H3H4B4B")


# ---------------------------------------------------------------- model

class Splat:
    __slots__ = ("x", "y", "z", "sx", "sy", "sz", "qx", "qy", "qz", "qw", "r", "g", "b", "a")

    def __init__(self, x, y, z, sx, sy, sz, qx, qy, qz, qw, r, g, b, a):
        self.x, self.y, self.z = x, y, z
        self.sx, self.sy, self.sz = sx, sy, sz
        self.qx, self.qy, self.qz, self.qw = qx, qy, qz, qw
        self.r, self.g, self.b, self.a = r, g, b, a

    @property
    def score(self):
        """Importance proxy: how much screen area x opacity a splat contributes."""
        s = max(abs(self.sx), abs(self.sy), abs(self.sz))
        return s * s * (self.a / 255.0)


def read_splat(path):
    """PinchDrop/MetalSplatter .splat: float3 pos, float3 scale, rgba u8, quat u8."""
    data = open(path, "rb").read()
    n = len(data) // 32
    out = []
    unpack = struct.Struct("<3f3f4B4B").unpack_from
    for i in range(n):
        x, y, z, sx, sy, sz, r, g, b, a, q0, q1, q2, q3 = unpack(data, i * 32)
        out.append(Splat(x, y, z, sx, sy, sz, (q1 - 128) / 128.0, (q2 - 128) / 128.0,
                         (q3 - 128) / 128.0, (q0 - 128) / 128.0, r, g, b, a))
    return out


def _sh_c0_to_rgb(v):
    # 3DGS stores colour as SH DC: rgb = 0.5 + C0 * c, C0 = 0.28209479177387814
    return max(0.0, min(1.0, 0.5 + 0.28209479177387814 * v))


def read_ply(path):
    """3DGS PLY: x y z, f_dc_0..2, opacity (logit), scale_0..2 (log), rot_0..3 (wxyz)."""
    f = open(path, "rb")
    if f.readline().strip() != b"ply":
        raise ValueError("not a PLY file")
    fmt = None
    props = []
    count = 0
    while True:
        line = f.readline()
        if not line:
            raise ValueError("unexpected end of PLY header")
        line = line.strip()
        if line.startswith(b"format"):
            fmt = line.split()[1].decode()
        elif line.startswith(b"element vertex"):
            count = int(line.split()[2])
        elif line.startswith(b"property"):
            parts = line.split()
            props.append((parts[-1].decode(), parts[1].decode()))
        elif line == b"end_header":
            break
    names = [p[0] for p in props]
    need = ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    missing = [n for n in need if n not in names]
    if missing:
        raise ValueError("PLY lacks 3DGS properties: " + ", ".join(missing))
    idx = {n: i for i, n in enumerate(names)}
    out = []
    if fmt == "ascii":
        for _ in range(count):
            line = f.readline().split()
            if not line:
                break
            v = [float(t) for t in line]
            out.append(_ply_splat(v, idx))
    elif fmt in ("binary_little_endian", "binary_big_endian"):
        endian = "<" if fmt == "binary_little_endian" else ">"
        types = {"float": "f", "float32": "f", "double": "d", "uchar": "B", "uint8": "B",
                 "int": "i", "uint": "I", "short": "h", "ushort": "H", "char": "b"}
        layout = endian + "".join(types[t] for _, t in props)
        st = struct.Struct(layout)
        for _ in range(count):
            buf = f.read(st.size)
            if len(buf) < st.size:
                break
            v = list(st.unpack(buf))
            out.append(_ply_splat(v, idx))
    else:
        raise ValueError(f"unsupported PLY format {fmt}")
    return out


# A regressor can emit a stray log-scale far outside anything renderable (one SHARP splat hit
# log-scale 100, i.e. exp() overflow). Clamp the exponent instead of letting the import die: 2 -> 7 m
# is already a wall-covering quad, and anything under 2 um is sub-pixel at any sane distance.
LOG_SCALE_CLAMP = (-20.0, 2.0)


def _ply_splat(v, idx):
    def g(n, d=0.0):
        i = idx.get(n)
        if i is None:
            return d
        x = v[i]
        return x if math.isfinite(x) else d
    lo, hi = LOG_SCALE_CLAMP
    sx = math.exp(min(hi, max(lo, g("scale_0", -6.0))))
    sy = math.exp(min(hi, max(lo, g("scale_1", -6.0))))
    sz = math.exp(min(hi, max(lo, g("scale_2", -6.0))))
    a = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, g("opacity", -6.0)))))
    qw, qx, qy, qz = g("rot_0", 1.0), g("rot_1"), g("rot_2"), g("rot_3")
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
    return Splat(g("x"), g("y"), g("z"), sx, sy, sz, qx / n, qy / n, qz / n, qw / n,
                 int(_sh_c0_to_rgb(g("f_dc_0")) * 255),
                 int(_sh_c0_to_rgb(g("f_dc_1")) * 255),
                 int(_sh_c0_to_rgb(g("f_dc_2")) * 255),
                 int(a * 255))


def read_any(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".splat":
        return read_splat(path)
    if ext == ".ply":
        return read_ply(path)
    if ext in (".sog", ".spz"):
        raise ValueError(
            f"{ext} input: convert first, e.g. `npx @playcanvas/splat-transform {path} out.ply` "
            "(MIT) or `python3 -m splat-transform`. pdsbuild only reads formats whose decode "
            "is unambiguous from the file header (.splat, .ply).")
    raise ValueError(f"unsupported input {ext}: expected .splat or .ply")


# ---------------------------------------------------------------- spatial order

def morton_chunks(splats, chunk_size):
    """Group splats into spatially compact chunks via a coarse Morton code of the bbox."""
    xs = [s.x for s in splats]
    ys = [s.y for s in splats]
    zs = [s.z for s in splats]
    lo = (min(xs), min(ys), min(zs))
    span = (max(max(xs) - lo[0], 1e-6), max(max(ys) - lo[1], 1e-6), max(max(zs) - lo[2], 1e-6))

    def cell(s, bits=6):
        cx = int((s.x - lo[0]) / span[0] * ((1 << bits) - 1))
        cy = int((s.y - lo[1]) / span[1] * ((1 << bits) - 1))
        cz = int((s.z - lo[2]) / span[2] * ((1 << bits) - 1))
        code = 0
        for b in range(bits):
            code |= ((cx >> b) & 1) << (3 * b)
            code |= ((cy >> b) & 1) << (3 * b + 1)
            code |= ((cz >> b) & 1) << (3 * b + 2)
        return code

    order = sorted(range(len(splats)), key=lambda i: (cell(splats[i]), splats[i].z))
    chunks = [order[i:i + chunk_size] for i in range(0, len(order), chunk_size)]
    return [[splats[i] for i in c] for c in chunks]


def decimate(chunks, budget, mode="score"):
    """Thin to the budget evenly across chunks.

    mode="score" keeps the most opaque/largest splats first (good for multi-view captures, whose faint
    splats are usually floaters). mode="random" keeps a uniform sample: a monocular regressor output is
    already dense and evenly detailed, and ranking by size there just throws away the sharp detail while
    keeping the big blurry splats.
    """
    total = sum(len(c) for c in chunks)
    if budget >= total or budget <= 0:
        return chunks
    out = []
    remaining = total
    left = budget
    for c in chunks:
        n = len(c)
        keep = max(1, int(round(n * left / remaining)))
        keep = min(keep, n)
        if keep < n:
            if mode == "random":
                idx = random.Random(1000 + len(out)).sample(range(n), keep)
                c = [c[i] for i in sorted(idx)]
            else:
                c = sorted(c, key=lambda s: -s.score)[:keep]
            c.sort(key=lambda s: s.z)
        out.append(c)
        left -= keep
        remaining -= n
    return out


# ---------------------------------------------------------------- writer

def write_pds(path, chunks, meta):
    scale_logs = []
    for c in chunks:
        for s in c:
            for v in (s.sx, s.sy, s.sz):
                scale_logs.append(math.log(max(1e-8, abs(v))))
    if not scale_logs:
        raise ValueError("no splats to write")
    smin, smax = min(scale_logs), max(scale_logs)
    if smax - smin < 1e-6:
        smax = smin + 1e-6
    splat_count = sum(len(c) for c in chunks)
    flags = 1  # bit0: chunked, bit1 reserved
    header_size = HEADER.size + CHUNK.size * len(chunks)
    body = bytearray()
    table = bytearray()
    for c in chunks:
        xs = [s.x for s in c]
        ys = [s.y for s in c]
        zs = [s.z for s in c]
        lo = (min(xs), min(ys), min(zs))
        hi = (max(xs), max(ys), max(zs))
        span = tuple(max(hi[i] - lo[i], 1e-6) for i in range(3))
        offset = header_size + len(body)
        table += CHUNK.pack(offset, len(c), *lo, *hi, b"\0" * 6)
        for s in c:
            px = [int((p - lo[i]) / span[i] * 65535 + 0.5) for i, p in enumerate((s.x, s.y, s.z))]
            sc = [int((math.log(max(1e-8, abs(v))) - smin) / (smax - smin) * 65535 + 0.5)
                  for v in (s.sx, s.sy, s.sz)]
            q = [int(max(-1.0, min(1.0, v)) * 127 + 128 + 0.5) for v in (s.qw, s.qx, s.qy, s.qz)]
            body += SPLAT_STRUCT.pack(*px, *sc, *q, s.r, s.g, s.b, s.a)
    header = HEADER.pack(MAGIC, VERSION, header_size, flags, len(chunks), splat_count,
                         smin, smax, meta.get("alpha_cut", 0.0), meta.get("chunk_size", 0),
                         meta.get("yaw_deg", 0.0), meta.get("scale", 1.0),
                         meta.get("tx", 0.0), meta.get("ty", 0.0), meta.get("tz", 0.0),
                         0.0, 0.0, 0.0, 0.0, 1)
    with open(path, "wb") as f:
        f.write(header)
        f.write(table)
        f.write(body)
    return {"chunks": len(chunks), "splats": splat_count, "bytes": os.path.getsize(path),
            "scale_log": [smin, smax]}


def read_pds(path, limit=None, stride=1):
    with open(path, "rb") as f:
        buf = f.read()
    magic, version, header_size, flags, nchunks, nsplats, smin, smax, acut, csize, \
        yaw, scale, tx, ty, tz, _r0, _r1, _r2, _r3, lod = HEADER.unpack_from(buf, 0)
    if magic != MAGIC or version != VERSION:
        raise ValueError("not a PDS v1 file")
    out = []
    for ci in range(nchunks):
        off, count, x0, y0, z0, x1, y1, z1, _ = CHUNK.unpack_from(buf, HEADER.size + ci * CHUNK.size)
        sel = range(count)[::stride]
        for i in sel:
            px, py, pz, sx, sy, sz, qw, qx, qy, qz, r, g, b, a = SPLAT_STRUCT.unpack_from(
                buf, off + i * SPLAT)
            out.append((x0 + (x1 - x0) * px / 65535.0,
                        y0 + (y1 - y0) * py / 65535.0,
                        z0 + (z1 - z0) * pz / 65535.0,
                        math.exp(smin + (smax - smin) * sx / 65535.0),
                        math.exp(smin + (smax - smin) * sy / 65535.0),
                        math.exp(smin + (smax - smin) * sz / 65535.0),
                        r, g, b, a))
            if limit and len(out) >= limit:
                return out, (smin, smax)
    return out, (smin, smax)


# ---------------------------------------------------------------- commands

def cmd_build(a):
    if not a.source.lower().endswith((".splat", ".ply")):
        raise SystemExit("build: input must be .splat or .ply (see module docstring)")
    splats = read_any(a.source)
    if not splats:
        raise SystemExit("build: no splats found")
    before = len(splats)
    if a.min_alpha > 0:
        splats = [s for s in splats if s.a / 255.0 >= a.min_alpha]
    if a.min_depth is not None:
        splats = [s for s in splats if s.z > a.min_depth]
    chunks = morton_chunks(splats, a.chunk_size)
    chunks = decimate(chunks, a.max_splats, a.thinning)
    written = sum(len(c) for c in chunks)
    meta = {"alpha_cut": a.min_alpha, "chunk_size": a.chunk_size, "scale": a.scale,
            "yaw_deg": a.yaw_deg, "tx": a.tx, "ty": a.ty, "tz": a.tz}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    info = write_pds(a.out, chunks, meta)
    side = {
        "format": "pds", "version": VERSION, "id": a.id or os.path.splitext(os.path.basename(a.out))[0],
        "title": a.title or "", "titleEN": a.title_en or a.title or "", "photo": a.photo or "",
        "chunk_size": a.chunk_size, "source_splats": before, "splats": written,
        "transform": {"scale": a.scale, "yawDeg": a.yaw_deg,
                      "translation": [a.tx, a.ty, a.tz]},
        "reveal": {"distance": 0.36, "scale": 0.86, "seconds": 1.95},
        "benchmark": {"defaultBudget": written},
    }
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(side, f, indent=2)
    print(f"{a.source}: {before:,} splats -> {written:,} splats, {info['chunks']} chunks, "
          f"{info['bytes'] / 1e6:.2f} MB -> {a.out}")
    print(f"  budget {a.max_splats:,}, chunk {a.chunk_size}, alpha>={a.min_alpha}, "
          f"depth>{a.min_depth}")
    return 0


def cmd_info(a):
    with open(a.file, "rb") as f:
        head = f.read(HEADER.size)
    magic, version, header_size, flags, nchunks, nsplats, smin, smax, acut, csize, \
        yaw, scale, tx, ty, tz, _r0, _r1, _r2, _r3, lod = HEADER.unpack_from(head, 0)
    if magic != MAGIC:
        raise SystemExit("not a PDS file")
    print(f"{a.file}: PDS v{version}, {nsplats:,} splats, {nchunks} chunks, "
          f"{os.path.getsize(a.file) / 1e6:.2f} MB, {os.path.getsize(a.file) / nsplats:.1f} B/splat")
    print(f"  scale log range [{smin:.3f}, {smax:.3f}], alpha cut {acut}, chunk size {csize}, "
          f"transform scale {scale}, yaw {yaw}, t {tx},{ty},{tz}")
    return 0


def cmd_verify(a):
    """Nearest-neighbour check: decoded positions must land on the source cloud.

    Chunks reorder splats, so an index-wise comparison is meaningless; instead each sampled
    decoded splat is matched against a 1 m hash grid of the source.
    """
    src = read_any(a.source)
    got, _ = read_pds(a.file, stride=max(1, sum(1 for _ in range(1)) * 1))
    if len(got) > 20000:
        got = got[::len(got) // 20000 + 1]
    cell = a.cell
    grid = {}
    for s in src:
        key = (int(math.floor(s.x / cell)), int(math.floor(s.y / cell)), int(math.floor(s.z / cell)))
        grid.setdefault(key, []).append((s.x, s.y, s.z))
    errs = []
    for g in got:
        cx, cy, cz = (int(math.floor(g[0] / cell)), int(math.floor(g[1] / cell)),
                      int(math.floor(g[2] / cell)))
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for p in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        d = (p[0] - g[0]) ** 2 + (p[1] - g[1]) ** 2 + (p[2] - g[2]) ** 2
                        if best is None or d < best:
                            best = d
        if best is not None:
            errs.append(math.sqrt(best) * 1000.0)
    errs.sort()
    if not errs:
        raise SystemExit("verify: no decoded splat matched the source within one cell")
    print(f"verify: {len(errs)} decoded splats matched against {a.source} ({len(src):,} source)")
    print(f"  nearest-neighbour error p50 {errs[len(errs) // 2]:.3f} mm, "
          f"p99 {errs[int(len(errs) * 0.99)]:.3f} mm, max {errs[-1]:.3f} mm")
    print("  error is quantisation + decimation; compare against a build with --max-splats above "
          "the source count to isolate quantisation")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="convert a scene to .pds")
    b.add_argument("source")
    b.add_argument("-o", "--out", required=True)
    b.add_argument("--max-splats", type=int, default=600000)
    b.add_argument("--thinning", choices=("score", "random"), default="score",
                   help="score keeps the most opaque/largest splats, random keeps an even sample")
    b.add_argument("--chunk-size", type=int, default=65536)
    b.add_argument("--min-alpha", type=float, default=0.0)
    b.add_argument("--min-depth", type=float, default=None,
                   help="drop splats with z <= this (source units); PinchDrop uses 0.32")
    b.add_argument("--scale", type=float, default=1.0)
    b.add_argument("--yaw-deg", type=float, default=0.0)
    b.add_argument("--tx", type=float, default=0.0)
    b.add_argument("--ty", type=float, default=0.0)
    b.add_argument("--tz", type=float, default=0.0)
    b.add_argument("--id")
    b.add_argument("--title")
    b.add_argument("--title-en")
    b.add_argument("--photo")
    b.set_defaults(func=cmd_build)

    i = sub.add_parser("info", help="print header of a .pds")
    i.add_argument("file")
    i.set_defaults(func=cmd_info)

    v = sub.add_parser("verify", help="compare a .pds against its source")
    v.add_argument("file")
    v.add_argument("--source", required=True)
    v.add_argument("--cell", type=float, default=1.0)
    v.set_defaults(func=cmd_verify)

    a = p.parse_args()
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
