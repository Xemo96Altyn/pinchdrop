using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace PinchDrop.Core
{
    public struct SplatColor
    {
        public byte R, G, B, A;
        public SplatColor(byte r, byte g, byte b, byte a) { R = r; G = g; B = b; A = a; }
        public float Alpha => A / 255f;
    }

    /// <summary>One decoded Gaussian, in source units (before the scene transform).</summary>
    public struct Splat
    {
        public Vec3 Position;
        public Vec3 Scale;      // principal-axis sigmas, source units
        public Quat Rotation;
        public SplatColor Color;
    }

    public struct PdsChunk
    {
        public int Offset;      // byte offset of the first splat in the body
        public int Count;
        public Vec3 Min, Max;
    }

    /// <summary>
    /// Reader for the PDS v1 container. Zero-copy: the raw body is
    /// kept as-is so a renderer can upload it straight to a GPU buffer and decode in the shader.
    /// </summary>
    public sealed class PdsScene
    {
        public const int SplatStride = 20;
        public const int ChunkStride = 38;

        public int Version { get; private set; }
        public int SplatCount { get; private set; }
        public float ScaleLogMin { get; private set; }
        public float ScaleLogMax { get; private set; }
        public float AlphaCut { get; private set; }
        public int ChunkSizeHint { get; private set; }
        public float YawDegrees { get; private set; }
        public float ObjectScale { get; private set; }
        public Vec3 Translation { get; private set; }
        public PdsChunk[] Chunks { get; private set; }
        /// <summary>Raw body: splats only, in chunk order, 20 bytes each.</summary>
        public byte[] Body { get; private set; }
        public int BodyOffset { get; private set; }

        int[] _chunkStart;   // index of the first splat of each chunk

        /// <summary>Reads only the 22-byte header prefix to get the splat count without reading the body.</summary>
        public static int PeekSplatCount(string path)
        {
            try
            {
                using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read))
                {
                    if (fs.Length < 22) return 0;
                    var hdr = new byte[22];
                    if (!ReadExact(fs, hdr, 0, 22)) return 0;
                    if (hdr[0] != 'P' || hdr[1] != 'D' || hdr[2] != 'S' || hdr[3] != '1') return 0;
                    return (int)BitConverter.ToUInt32(hdr, 18);
                }
            }
            catch (Exception)
            {
                return 0;
            }
        }

        /// <summary>
        /// Streams a PDS v1 file directly into a GPU-uploadable uint[] word buffer (5 words per 20-byte splat),
        /// avoiding intermediate full-file byte[] copies. Populates compact probe/sample positions so the CPU
        /// body buffer can be recycled immediately after GPU upload.
        /// </summary>
        public static PdsScene LoadWords(string path, ref uint[] wordBuffer, out int wordCount,
                                         out Vec3[] probePoints, out Vec3[] samplePoints,
                                         int maxProbeSamples = 4096, int maxVisualSamples = 2048)
        {
            using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 65536))
            {
                long fileLen = fs.Length;
                if (fileLen < 78) throw new InvalidDataException("not a PDS v1 file");

                var fixedHdr = new byte[78];
                if (!ReadExact(fs, fixedHdr, 0, 78))
                    throw new InvalidDataException("truncated PDS v1 header");
                if (fixedHdr[0] != 'P' || fixedHdr[1] != 'D' || fixedHdr[2] != 'S' || fixedHdr[3] != '1')
                    throw new InvalidDataException("not a PDS v1 file");

                var s = new PdsScene
                {
                    Version = BitConverter.ToUInt16(fixedHdr, 4),
                    SplatCount = (int)BitConverter.ToUInt32(fixedHdr, 18),
                };
                int headerSize = (int)BitConverter.ToUInt32(fixedHdr, 6);
                int chunkCount = (int)BitConverter.ToUInt32(fixedHdr, 14);
                if (headerSize < 78 || headerSize > fileLen)
                    throw new InvalidDataException($"invalid headerSize {headerSize} for file length {fileLen}");
                if (chunkCount < 0 || 78L + (long)chunkCount * ChunkStride > headerSize)
                    throw new InvalidDataException($"invalid chunkCount {chunkCount} for headerSize {headerSize}");

                s.ScaleLogMin = BitConverter.ToSingle(fixedHdr, 22);
                s.ScaleLogMax = BitConverter.ToSingle(fixedHdr, 26);
                s.AlphaCut = BitConverter.ToSingle(fixedHdr, 30);
                s.ChunkSizeHint = (int)BitConverter.ToUInt32(fixedHdr, 34);
                s.YawDegrees = BitConverter.ToSingle(fixedHdr, 38);
                s.ObjectScale = BitConverter.ToSingle(fixedHdr, 42);
                s.Translation = new Vec3(BitConverter.ToSingle(fixedHdr, 46), BitConverter.ToSingle(fixedHdr, 50),
                                         BitConverter.ToSingle(fixedHdr, 54));

                int tableBytes = chunkCount * ChunkStride;
                var table = tableBytes > 0 ? new byte[tableBytes] : Array.Empty<byte>();
                if (tableBytes > 0 && !ReadExact(fs, table, 0, tableBytes))
                    throw new InvalidDataException("truncated PDS chunk table");

                s.Chunks = new PdsChunk[chunkCount];
                s._chunkStart = new int[chunkCount + 1];
                for (int i = 0; i < chunkCount; i++)
                {
                    int o = i * ChunkStride;
                    s.Chunks[i] = new PdsChunk
                    {
                        Offset = (int)BitConverter.ToUInt32(table, o),
                        Count = (int)BitConverter.ToUInt32(table, o + 4),
                        Min = new Vec3(BitConverter.ToSingle(table, o + 8), BitConverter.ToSingle(table, o + 12),
                                       BitConverter.ToSingle(table, o + 16)),
                        Max = new Vec3(BitConverter.ToSingle(table, o + 20), BitConverter.ToSingle(table, o + 24),
                                       BitConverter.ToSingle(table, o + 28)),
                    };
                    s._chunkStart[i + 1] = s._chunkStart[i] + s.Chunks[i].Count;
                }
                s.BodyOffset = headerSize;

                for (int i = 0; i < chunkCount; i++)
                {
                    long need = (long)s.Chunks[i].Offset + (long)s.Chunks[i].Count * SplatStride;
                    if (need > fileLen)
                        throw new InvalidDataException(
                            $"truncated: chunk {i} needs {need} bytes, file has {fileLen}");
                }

                wordCount = s.SplatCount * (SplatStride / sizeof(uint));
                long needBodyBytes = (long)wordCount * sizeof(uint);
                if (headerSize + needBodyBytes > fileLen)
                    throw new InvalidDataException(
                        $"truncated body: needs {headerSize + needBodyBytes} bytes, file has {fileLen}");
                for (int i = 0; i < chunkCount; i++)
                {
                    var c = s.Chunks[i];
                    if (c.Offset < headerSize || (long)(c.Offset - headerSize) + (long)c.Count * SplatStride > needBodyBytes)
                        throw new InvalidDataException(
                            $"chunk {i} offset {c.Offset} count {c.Count} exceeds body size {needBodyBytes}");
                }

                if (wordBuffer == null || wordBuffer.Length < wordCount)
                    wordBuffer = new uint[Math.Max(1, wordCount)];

                if (fs.Position != headerSize) fs.Seek(headerSize, SeekOrigin.Begin);
                var ioBuf = new byte[65536];
                long remaining = needBodyBytes;
                int dstByteOffset = 0;
                while (remaining > 0)
                {
                    int want = (int)Math.Min(ioBuf.Length, remaining);
                    if (!ReadExact(fs, ioBuf, 0, want))
                        throw new InvalidDataException("unexpected EOF while reading PDS body");
                    Buffer.BlockCopy(ioBuf, 0, wordBuffer, dstByteOffset, want);
                    dstByteOffset += want;
                    remaining -= want;
                }

                probePoints = s.ExtractPositionsFromWords(wordBuffer, maxProbeSamples);
                samplePoints = s.ExtractPositionsFromWords(wordBuffer, maxVisualSamples);
                return s;
            }
        }

        static bool ReadExact(Stream stream, byte[] buffer, int offset, int count)
        {
            int got = 0;
            while (got < count)
            {
                int n = stream.Read(buffer, offset + got, count - got);
                if (n <= 0) return false;
                got += n;
            }
            return true;
        }

        Vec3[] ExtractPositionsFromWords(uint[] words, int maxSamples)
        {
            if (SplatCount <= 0 || Chunks == null || Chunks.Length == 0) return Array.Empty<Vec3>();
            int stride = Math.Max(1, SplatCount / Math.Max(32, maxSamples));
            int cap = (SplatCount + stride - 1) / stride;
            var pts = new Vec3[cap];
            int k = 0;
            int chunkIdx = 0;
            for (int i = 0; i < SplatCount && k < cap; i += stride)
            {
                while (chunkIdx + 1 < Chunks.Length && _chunkStart[chunkIdx + 1] <= i) chunkIdx++;
                var c = Chunks[chunkIdx];
                int local = i - _chunkStart[chunkIdx];
                int byteOff = c.Offset - BodyOffset + local * SplatStride;
                int wi = byteOff >> 2;
                if (wi < 0 || wi + 1 >= words.Length) break;
                uint u0 = words[wi];
                uint u1 = words[wi + 1];
                float ux = (u0 & 0xffffu) / 65535f;
                float uy = (u0 >> 16) / 65535f;
                float uz = (u1 & 0xffffu) / 65535f;
                pts[k++] = new Vec3(
                    c.Min.X + (c.Max.X - c.Min.X) * ux,
                    c.Min.Y + (c.Max.Y - c.Min.Y) * uy,
                    c.Min.Z + (c.Max.Z - c.Min.Z) * uz);
            }
            if (k == cap) return pts;
            var trimmed = new Vec3[k];
            Array.Copy(pts, trimmed, k);
            return trimmed;
        }

        public static PdsScene Load(string path) => Load(File.ReadAllBytes(path));

        public static PdsScene Load(byte[] data)
        {
            if (data.Length < 78 || data[0] != 'P' || data[1] != 'D' || data[2] != 'S' || data[3] != '1')
                throw new InvalidDataException("not a PDS v1 file");
            var s = new PdsScene
            {
                Version = BitConverter.ToUInt16(data, 4),
                SplatCount = (int)BitConverter.ToUInt32(data, 18),
            };
            int headerSize = (int)BitConverter.ToUInt32(data, 6);
            int chunkCount = (int)BitConverter.ToUInt32(data, 14);
            s.ScaleLogMin = BitConverter.ToSingle(data, 22);
            s.ScaleLogMax = BitConverter.ToSingle(data, 26);
            s.AlphaCut = BitConverter.ToSingle(data, 30);
            s.ChunkSizeHint = (int)BitConverter.ToUInt32(data, 34);
            s.YawDegrees = BitConverter.ToSingle(data, 38);
            s.ObjectScale = BitConverter.ToSingle(data, 42);
            s.Translation = new Vec3(BitConverter.ToSingle(data, 46), BitConverter.ToSingle(data, 50),
                                     BitConverter.ToSingle(data, 54));
            s.Chunks = new PdsChunk[chunkCount];
            s._chunkStart = new int[chunkCount + 1];
            for (int i = 0; i < chunkCount; i++)
            {
                int o = 78 + i * ChunkStride;
                s.Chunks[i] = new PdsChunk
                {
                    Offset = (int)BitConverter.ToUInt32(data, o),
                    Count = (int)BitConverter.ToUInt32(data, o + 4),
                    Min = new Vec3(BitConverter.ToSingle(data, o + 8), BitConverter.ToSingle(data, o + 12),
                                   BitConverter.ToSingle(data, o + 16)),
                    Max = new Vec3(BitConverter.ToSingle(data, o + 20), BitConverter.ToSingle(data, o + 24),
                                   BitConverter.ToSingle(data, o + 28)),
                };
                s._chunkStart[i + 1] = s._chunkStart[i] + s.Chunks[i].Count;
            }
            s.BodyOffset = headerSize;
            // A truncated container must fail here, once, with the numbers: reading past the body throws
            // ArgumentOutOfRangeException from BitConverter inside the per-frame decode loop, which reads
            // as a renderer bug rather than a broken asset.
            for (int i = 0; i < chunkCount; i++)
            {
                long need = (long)s.Chunks[i].Offset + (long)s.Chunks[i].Count * SplatStride;
                if (need > data.Length)
                    throw new InvalidDataException(
                        $"truncated: chunk {i} needs {need} bytes, file has {data.Length}");
            }
            s.Body = new byte[data.Length - headerSize];
            Buffer.BlockCopy(data, headerSize, s.Body, 0, s.Body.Length);
            return s;
        }

        public Vec3 BoundsMin
        {
            get
            {
                if (Chunks.Length == 0) return Vec3.Zero;
                var m = Chunks[0].Min;
                foreach (var c in Chunks) m = new Vec3(Math.Min(m.X, c.Min.X), Math.Min(m.Y, c.Min.Y), Math.Min(m.Z, c.Min.Z));
                return m;
            }
        }

        public Vec3 BoundsMax
        {
            get
            {
                if (Chunks.Length == 0) return Vec3.Zero;
                var m = Chunks[0].Max;
                foreach (var c in Chunks) m = new Vec3(Math.Max(m.X, c.Max.X), Math.Max(m.Y, c.Max.Y), Math.Max(m.Z, c.Max.Z));
                return m;
            }
        }

        /// <summary>Scene transform: yaw about Y, uniform scale, translation (Y-up, metres).</summary>
        public Mat4 SceneMatrix()
        {
            Mat4 m = Quat.AxisAngle(new Vec3(0, 1, 0), YawDegrees * (float)Math.PI / 180f).ToMatrix();
            m.ScaleColumns(ObjectScale);
            m.Translation = Translation;
            return m;
        }

        /// <summary>Decode splat <paramref name="index"/> in global chunk order.</summary>
        public Splat GetSplat(int index)
        {
            int lo = 0, hi = Chunks.Length - 1;
            while (lo < hi)
            {
                int mid = (lo + hi + 1) >> 1;
                if (_chunkStart[mid] <= index) lo = mid; else hi = mid - 1;
            }
            var c = Chunks[lo];
            int local = index - _chunkStart[lo];
            // Chunk offsets in the file are absolute (from byte 0), while Body starts at the first
            // splat: without subtracting BodyOffset every decoded splat was read ~460 bytes too far,
            // i.e. the sample set was the neighbouring splats of the same chunk.
            int o = c.Offset - BodyOffset + local * SplatStride;
            return DecodeSplat(c, o, Body);
        }

        public Splat DecodeSplat(PdsChunk c, int byteOffset, byte[] body)
        {
            float ux = BitConverter.ToUInt16(body, byteOffset) / 65535f;
            float uy = BitConverter.ToUInt16(body, byteOffset + 2) / 65535f;
            float uz = BitConverter.ToUInt16(body, byteOffset + 4) / 65535f;
            float sx = BitConverter.ToUInt16(body, byteOffset + 6) / 65535f;
            float sy = BitConverter.ToUInt16(body, byteOffset + 8) / 65535f;
            float sz = BitConverter.ToUInt16(body, byteOffset + 10) / 65535f;
            var pos = new Vec3(c.Min.X + (c.Max.X - c.Min.X) * ux,
                               c.Min.Y + (c.Max.Y - c.Min.Y) * uy,
                               c.Min.Z + (c.Max.Z - c.Min.Z) * uz);
            float span = Math.Max(1e-6f, ScaleLogMax - ScaleLogMin);
            var scale = new Vec3(
                (float)Math.Exp(ScaleLogMin + span * sx),
                (float)Math.Exp(ScaleLogMin + span * sy),
                (float)Math.Exp(ScaleLogMin + span * sz));
            // The container stores the quaternion (w, x, y, z), in that byte order (pds-v1-format.md,
            // as written by tools/pdsbuild.py from the .splat/PLY source). Reading byte 12 as x
            // permutes every rotation, which misorients every ellipsoid in the cloud.
            var rot = new Quat(
                (body[byteOffset + 13] - 128f) / 127f,
                (body[byteOffset + 14] - 128f) / 127f,
                (body[byteOffset + 15] - 128f) / 127f,
                (body[byteOffset + 12] - 128f) / 127f).Normalized;
            var col = new SplatColor(body[byteOffset + 16], body[byteOffset + 17],
                                     body[byteOffset + 18], body[byteOffset + 19]);
            return new Splat { Position = pos, Scale = scale, Rotation = rot, Color = col };
        }

        public Splat Decode(int chunk, int byteOffsetInBody) =>
            DecodeSplat(Chunks[chunk], Chunks[chunk].Offset - BodyOffset + byteOffsetInBody, Body);

        /// <summary>Where the drawn cloud sits relative to a viewer, in metres, measured on the matrix
        /// the renderer actually uses. Depths are metres along <c>forward</c> from the eye; Y is world.</summary>
        public struct SceneProbe
        {
            public int Samples;
            /// <summary>Where the cloud starts in front of the viewer (percentile of depth, not the
            /// minimum: a handful of stray foreground splats must not push the whole scene back).</summary>
            public float NearDepth;
            public float FarDepth;
            /// <summary>Offset of the cloud's centroid from the view axis, along the right axis.</summary>
            public float Lateral;
            /// <summary>Ground height, from the near corridor only. The global AABB is useless here: a
            /// reconstruction's distant terrain dips 13-24 m below the camera and would launch the
            /// scene into the sky.</summary>
            public float GroundY;
            public int GroundSamples;
            /// <summary>Distance from <c>pivot</c> to the far edge: how far the reveal wave has to travel.</summary>
            public float Radius;
            public Vec3 Centroid;
            /// <summary>True when a coherent floor/ground plane was fitted to the lower envelope of
            /// the near corridor, providing reliable pitch/roll leveling and floor height.</summary>
            public bool HasGroundPlane;
            /// <summary>Upward unit normal of the fitted ground plane in world space.</summary>
            public Vec3 GroundNormal;
            /// <summary>World-space anchor point on the fitted ground plane along the view axis.</summary>
            public Vec3 GroundPivot;
            /// <summary>Pitch slope (degrees, negative = ground sloping down away from viewer).</summary>
            public float GroundPitchDeg;
            /// <summary>Roll slope (degrees) across the lateral axis.</summary>
            public float GroundRollDeg;
            public int GroundPlaneInliers;
            public int GroundPlaneCells;
        }

        /// <summary>
        /// Measure the cloud as drawn: near edge, lateral centroid, ground in the near corridor and the
        /// radius around <paramref name="pivot"/> (the reveal seed). <paramref name="model"/> is the full
        /// source -> world transform the renderer composes, so this works whether the scale lives in the
        /// scene matrix or in the choreography's final matrix.
        /// </summary>
        public SceneProbe Probe(Mat4 model, Vec3 eye, Vec3 forward, Vec3 pivot,
                                float nearPercentile = 0.05f, float groundPercentile = 0.05f,
                                float corridorMeters = 6f, float lateralMeters = 2f,
                                int maxSamples = 4096)
        {
            if (SplatCount == 0 || Body == null) return new SceneProbe { Radius = 1f };
            int stride = Math.Max(1, SplatCount / Math.Max(32, maxSamples));
            int n = Math.Max(1, (SplatCount + stride - 1) / stride);
            var pts = new Vec3[n];
            int k = 0;
            for (int i = 0; i < SplatCount && k < n; i += stride)
                pts[k++] = GetSplat(i).Position;
            return ProbePositions(pts, k, model, eye, forward, pivot,
                                  nearPercentile, groundPercentile, corridorMeters, lateralMeters);
        }

        /// <summary>Same placement measurement as <see cref="Probe"/>, operating on pre-sampled source positions
        /// so callers do not need to keep the multi-megabyte splat body resident in CPU memory.</summary>
        public static SceneProbe ProbePositions(IList<Vec3> positions, int count, Mat4 model, Vec3 eye,
                                                Vec3 forward, Vec3 pivot,
                                                float nearPercentile = 0.05f, float groundPercentile = 0.05f,
                                                float corridorMeters = 6f, float lateralMeters = 2f)
        {
            var result = new SceneProbe { Radius = 1f };
            if (positions == null || count <= 0) return result;
            int n = Math.Min(count, positions.Count);

            Vec3 fwd = new Vec3(forward.X, 0, forward.Z);
            fwd = fwd.LengthSquared > 1e-6f ? Vec3.Normalize(fwd) : new Vec3(0, 0, 1);
            Vec3 right = Vec3.Cross(Up, fwd);

            var depth = new float[n];
            var lateral = new float[n];
            var heights = new float[n];
            var radius = new float[n];
            Vec3 sum = Vec3.Zero;
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                Vec3 q = model.TransformPoint(positions[i]);
                Vec3 rel = q - eye;
                float d = Vec3.Dot(rel, fwd);
                // Behind the eye or inside the near clip: the cloud cannot start there, and letting
                // those samples vote would drag the near percentile to zero or below.
                if (d <= 0.1f) continue;
                float lat = Vec3.Dot(rel, right);
                depth[k] = d;
                lateral[k] = lat;
                heights[k] = q.Y;
                radius[k] = Vec3.Distance(q, pivot);
                sum += q;
                k++;
            }
            if (k == 0) return result;

            var sortedDepth = (float[])depth.Clone();
            float nearDepth = Percentile(sortedDepth, k, nearPercentile);
            float farDepth = sortedDepth[(int)Math.Round(0.95f * (k - 1))];

            // Measure the ground corridor relative to NearDepth rather than raw head distance so
            // outdoor scenes whose splats begin 4-6 m out still get a full foreground corridor.
            float corrMinD = Math.Max(0.1f, nearDepth - 0.15f);
            float corrMaxD = nearDepth + Math.Max(1.5f, corridorMeters);
            float corrLat = Math.Max(1.5f, lateralMeters);
            var inCorridor = new bool[k];
            int corridor = 0;
            for (int i = 0; i < k; i++)
            {
                if (depth[i] >= corrMinD && depth[i] <= corrMaxD && Math.Abs(lateral[i]) <= corrLat)
                {
                    inCorridor[i] = true;
                    corridor++;
                }
            }

            float ground = 0f;
            int groundSamples = corridor;
            if (corridor >= 16)
            {
                var g = new float[corridor];
                int gi = 0;
                for (int i = 0; i < k; i++) if (inCorridor[i]) g[gi++] = heights[i];
                ground = Percentile(g, gi, groundPercentile);
            }
            else
            {
                // No usable near corridor (a capture that starts far away, or a corridor narrower
                // than the cloud): fall back to the whole sample set and say so in the log.
                groundSamples = k;
                ground = Percentile((float[])heights.Clone(), k, groundPercentile);
            }

            result.Samples = k;
            result.Centroid = sum * (1f / k);
            result.NearDepth = nearDepth;
            result.FarDepth = farDepth;
            float latSum = 0f;
            for (int i = 0; i < k; i++) latSum += lateral[i];
            result.Lateral = latSum / k;
            result.GroundY = ground;
            result.GroundSamples = groundSamples;
            result.Radius = Math.Max(0.05f, Percentile(radius, k, 0.98f));
            result.GroundNormal = Up;
            FitGroundPlane(depth, lateral, heights, k, eye, fwd, right, corrMinD, corrMaxD,
                           Math.Max(corrLat, 2.5f), ref result);
            return result;
        }

        /// <summary>
        /// Fits a ground plane y = a + b*d + c*lat to the 2D lower envelope of corridor points using
        /// deterministic RANSAC + least-squares refinement. Recovers camera pitch/roll baked into
        /// single-photo 3DGS captures while ignoring vertical walls above and stray noise splats below.
        /// </summary>
        static void FitGroundPlane(float[] depth, float[] lateral, float[] heights, int k,
                                   Vec3 eye, Vec3 fwd, Vec3 right,
                                   float corrMinD, float corrMaxD, float corrLat, ref SceneProbe result)
        {
            float dMin = float.MaxValue, dMax = float.MinValue;
            float lMin = float.MaxValue, lMax = float.MinValue;
            int corrCount = 0;
            for (int i = 0; i < k; i++)
            {
                float d = depth[i], l = lateral[i];
                if (d < corrMinD || d > corrMaxD || Math.Abs(l) > corrLat) continue;
                if (d < dMin) dMin = d;
                if (d > dMax) dMax = d;
                if (l < lMin) lMin = l;
                if (l > lMax) lMax = l;
                corrCount++;
            }
            float dSpan = dMax - dMin;
            float lSpan = lMax - lMin;
            if (corrCount < 24 || dSpan < 0.6f || lSpan < 0.4f) return;

            const int GX = 8, GZ = 10, Cells = GX * GZ;
            var cellLists = new List<int>[Cells];
            for (int i = 0; i < k; i++)
            {
                float d = depth[i], l = lateral[i];
                if (d < corrMinD || d > corrMaxD || Math.Abs(l) > corrLat) continue;
                int ix = (int)((l - lMin) / Math.Max(1e-5f, lSpan) * GX);
                int iz = (int)((d - dMin) / Math.Max(1e-5f, dSpan) * GZ);
                if (ix >= GX) ix = GX - 1;
                if (iz >= GZ) iz = GZ - 1;
                int ci = ix * GZ + iz;
                if (cellLists[ci] == null) cellLists[ci] = new List<int>(8);
                cellLists[ci].Add(i);
            }

            var envL = new float[Cells];
            var envD = new float[Cells];
            var envY = new float[Cells];
            int nEnv = 0;
            for (int ci = 0; ci < Cells; ci++)
            {
                var list = cellLists[ci];
                if (list == null || list.Count < 2) continue;
                list.Sort((a, b) => heights[a].CompareTo(heights[b]));
                int pick = list[(int)Math.Round(0.15f * (list.Count - 1))];
                envL[nEnv] = lateral[pick];
                envD[nEnv] = depth[pick];
                envY[nEnv] = heights[pick];
                nEnv++;
            }
            if (nEnv < 10) return;

            float maxB = (float)Math.Tan(30.0 * Math.PI / 180.0);
            float maxC = (float)Math.Tan(15.0 * Math.PI / 180.0);
            float tol = Math.Max(0.08f, Math.Min(0.16f, 0.025f * dSpan));
            int step = Math.Max(1, nEnv / 12);

            bool found = false;
            float bestScore = float.MinValue;
            float bestA = 0f, bestB = 0f, bestC = 0f;
            for (int i0 = 0; i0 < nEnv; i0 += step)
            {
                for (int i1 = i0 + step; i1 < nEnv; i1 += step)
                {
                    for (int i2 = i1 + step; i2 < nEnv; i2 += step)
                    {
                        if (!Solve3x3(
                                1f, envD[i0], envL[i0], envY[i0],
                                1f, envD[i1], envL[i1], envY[i1],
                                1f, envD[i2], envL[i2], envY[i2],
                                out float a, out float b, out float c))
                            continue;
                        if (Math.Abs(b) > maxB || Math.Abs(c) > maxC) continue;

                        int inliers = 0, below = 0;
                        float idMin = float.MaxValue, idMax = float.MinValue;
                        float ilMin = float.MaxValue, ilMax = float.MinValue;
                        for (int m = 0; m < nEnv; m++)
                        {
                            float r = envY[m] - (a + b * envD[m] + c * envL[m]);
                            if (Math.Abs(r) <= tol)
                            {
                                inliers++;
                                if (envD[m] < idMin) idMin = envD[m];
                                if (envD[m] > idMax) idMax = envD[m];
                                if (envL[m] < ilMin) ilMin = envL[m];
                                if (envL[m] > ilMax) ilMax = envL[m];
                            }
                            else if (r < -tol * 1.6f)
                            {
                                below++;
                            }
                        }
                        if (inliers < 8 || idMax - idMin < 0.5f || ilMax - ilMin < 0.4f) continue;
                        float score = inliers - 2.5f * below;
                        if (score > bestScore)
                        {
                            bestScore = score;
                            bestA = a; bestB = b; bestC = c;
                            found = true;
                        }
                    }
                }
            }
            if (!found) return;

            // Least-squares refinement over inliers, rejecting planes floating above a lower floor.
            float s00 = 0f, s01 = 0f, s02 = 0f, s11 = 0f, s12 = 0f, s22 = 0f;
            float r0 = 0f, r1 = 0f, r2 = 0f;
            int inlCount = 0, belowCount = 0;
            float inlDMin = float.MaxValue, inlDMax = float.MinValue;
            for (int m = 0; m < nEnv; m++)
            {
                float d = envD[m], l = envL[m], y = envY[m];
                float res = y - (bestA + bestB * d + bestC * l);
                if (Math.Abs(res) <= tol)
                {
                    s00 += 1f; s01 += d; s02 += l;
                    s11 += d * d; s12 += d * l; s22 += l * l;
                    r0 += y; r1 += d * y; r2 += l * y;
                    if (d < inlDMin) inlDMin = d;
                    if (d > inlDMax) inlDMax = d;
                    inlCount++;
                }
                else if (res < -tol * 1.6f)
                {
                    belowCount++;
                }
            }
            if (inlCount < Math.Max(8, (int)(0.45f * nEnv)) || belowCount > 0.15f * nEnv) return;
            if (!Solve3x3(s00, s01, s02, r0, s01, s11, s12, r1, s02, s12, s22, r2,
                          out float fa, out float fb, out float fc))
                return;
            if (Math.Abs(fb) > maxB || Math.Abs(fc) > maxC) return;

            // Plane y - fb*d - fc*lat = fa has upward normal proportional to (-fc*right + Up - fb*fwd).
            Vec3 normal = Vec3.Normalize(Up - right * fc - fwd * fb);
            float dPivot = inlDMin + (inlDMax - inlDMin) * 0.25f;
            float yPivot = fa + fb * dPivot;

            result.HasGroundPlane = true;
            result.GroundNormal = normal;
            result.GroundPivot = new Vec3(eye.X + fwd.X * dPivot, yPivot, eye.Z + fwd.Z * dPivot);
            result.GroundPitchDeg = (float)(Math.Atan(fb) * 180.0 / Math.PI);
            result.GroundRollDeg = (float)(Math.Atan(fc) * 180.0 / Math.PI);
            result.GroundPlaneInliers = inlCount;
            result.GroundPlaneCells = nEnv;
            result.GroundY = yPivot;
        }

        static bool Solve3x3(float a00, float a01, float a02, float b0,
                             float a10, float a11, float a12, float b1,
                             float a20, float a21, float a22, float b2,
                             out float x0, out float x1, out float x2)
        {
            x0 = x1 = x2 = 0f;
            float det = a00 * (a11 * a22 - a12 * a21)
                      - a01 * (a10 * a22 - a12 * a20)
                      + a02 * (a10 * a21 - a11 * a20);
            if (Math.Abs(det) < 1e-8f) return false;
            float inv = 1f / det;
            x0 = (b0 * (a11 * a22 - a12 * a21) - a01 * (b1 * a22 - a12 * b2) + a02 * (b1 * a21 - a11 * b2)) * inv;
            x1 = (a00 * (b1 * a22 - a12 * b2) - b0 * (a10 * a22 - a12 * a20) + a02 * (a10 * b2 - b1 * a20)) * inv;
            x2 = (a00 * (a11 * b2 - b1 * a21) - a01 * (a10 * b2 - b1 * a20) + b0 * (a10 * a21 - a11 * a20)) * inv;
            return !float.IsNaN(x0) && !float.IsNaN(x1) && !float.IsNaN(x2);
        }

        static readonly Vec3 Up = new Vec3(0, 1, 0);

        /// <summary>Value below which <paramref name="q"/> of the first <paramref name="n"/> entries lie.
        /// Sorts in place (the caller passes a private array).</summary>
        static float Percentile(float[] values, int n, float q)
        {
            if (n <= 0) return 0f;
            Array.Sort(values, 0, n);
            int i = (int)Math.Round(Math.Min(1f, Math.Max(0f, q)) * (n - 1));
            return values[i];
        }

        /// <summary>Uniform subsample for previews/benchmarks: keeps chunk order.</summary>
        public List<Splat> Sample(int maxSplats)
        {
            int stride = Math.Max(1, SplatCount / Math.Max(1, maxSplats));
            var list = new List<Splat>(Math.Min(SplatCount, maxSplats));
            for (int i = 0; i < SplatCount; i += stride) list.Add(GetSplat(i));
            return list;
        }

        /// <summary>XML-free one-line summary, used by the CLI and logs.</summary>
        public string Describe()
        {
            var sb = new StringBuilder();
            sb.Append($"{SplatCount} splats, {Chunks.Length} chunks, scale log [{ScaleLogMin:0.###}, {ScaleLogMax:0.###}], ");
            sb.Append($"bounds {BoundsMin} .. {BoundsMax}, transform scale {ObjectScale}, yaw {YawDegrees}");
            return sb.ToString();
        }
    }
}
