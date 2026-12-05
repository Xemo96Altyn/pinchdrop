using System;
using System.Globalization;

namespace PinchDrop.Core
{
    /// <summary>Minimal column-vector math, mirroring the simd types used by the original Swift code.</summary>
    public struct Vec3
    {
        public float X, Y, Z;
        public Vec3(float x, float y, float z) { X = x; Y = y; Z = z; }
        public static readonly Vec3 Zero = new Vec3(0, 0, 0);
        public static readonly Vec3 Up = new Vec3(0, 1, 0);
        public static Vec3 operator +(Vec3 a, Vec3 b) => new Vec3(a.X + b.X, a.Y + b.Y, a.Z + b.Z);
        public static Vec3 operator -(Vec3 a, Vec3 b) => new Vec3(a.X - b.X, a.Y - b.Y, a.Z - b.Z);
        public static Vec3 operator -(Vec3 a) => new Vec3(-a.X, -a.Y, -a.Z);
        public static Vec3 operator *(Vec3 a, float s) => new Vec3(a.X * s, a.Y * s, a.Z * s);
        public static Vec3 operator *(float s, Vec3 a) => a * s;
        public static float Dot(Vec3 a, Vec3 b) => a.X * b.X + a.Y * b.Y + a.Z * b.Z;
        public static Vec3 Cross(Vec3 a, Vec3 b) =>
            new Vec3(a.Y * b.Z - a.Z * b.Y, a.Z * b.X - a.X * b.Z, a.X * b.Y - a.Y * b.X);
        public float LengthSquared => X * X + Y * Y + Z * Z;
        public float Length => (float)Math.Sqrt(LengthSquared);
        public static float Distance(Vec3 a, Vec3 b) => (a - b).Length;
        public static Vec3 Normalize(Vec3 v)
        {
            float l = v.Length;
            return l > 1e-8f ? v * (1f / l) : Zero;
        }
        public static Vec3 Lerp(Vec3 a, Vec3 b, float t) => a + (b - a) * t;
        public override string ToString() =>
            string.Format(CultureInfo.InvariantCulture, "({0:0.###}, {1:0.###}, {2:0.###})", X, Y, Z);
    }

    public struct Quat
    {
        public float X, Y, Z, W;
        public Quat(float x, float y, float z, float w) { X = x; Y = y; Z = z; W = w; }
        public static readonly Quat Identity = new Quat(0, 0, 0, 1);

        public static Quat AxisAngle(Vec3 axis, float radians)
        {
            Vec3 n = Vec3.Normalize(axis);
            float h = radians * 0.5f, s = (float)Math.Sin(h);
            return new Quat(n.X * s, n.Y * s, n.Z * s, (float)Math.Cos(h));
        }

        public Vec3 Rotate(Vec3 v)
        {
            // v' = v + 2w(q x v) + 2 q x (q x v)
            Vec3 q = new Vec3(X, Y, Z);
            Vec3 t = Vec3.Cross(q, v) * 2f;
            return v + t * W + Vec3.Cross(q, t);
        }

        public Quat Normalized
        {
            get
            {
                float n = (float)Math.Sqrt(X * X + Y * Y + Z * Z + W * W);
                return n > 1e-8f ? new Quat(X / n, Y / n, Z / n, W / n) : Identity;
            }
        }

        public static Quat operator *(Quat a, Quat b) => new Quat(
            a.W * b.X + a.X * b.W + a.Y * b.Z - a.Z * b.Y,
            a.W * b.Y - a.X * b.Z + a.Y * b.W + a.Z * b.X,
            a.W * b.Z + a.X * b.Y - a.Y * b.X + a.Z * b.W,
            a.W * b.W - a.X * b.X - a.Y * b.Y - a.Z * b.Z);

        public static float Dot(Quat a, Quat b) => a.X * b.X + a.Y * b.Y + a.Z * b.Z + a.W * b.W;

        public static Quat Slerp(Quat a, Quat b, float t)
        {
            float d = Dot(a, b);
            if (d < 0) { b = new Quat(-b.X, -b.Y, -b.Z, -b.W); d = -d; }
            if (d > 0.9995f) return new Quat(a.X + (b.X - a.X) * t, a.Y + (b.Y - a.Y) * t,
                                             a.Z + (b.Z - a.Z) * t, a.W + (b.W - a.W) * t).Normalized;
            float theta = (float)Math.Acos(d);
            float s = (float)Math.Sin(theta);
            float wa = (float)Math.Sin((1 - t) * theta) / s, wb = (float)Math.Sin(t * theta) / s;
            return new Quat(a.X * wa + b.X * wb, a.Y * wa + b.Y * wb, a.Z * wa + b.Z * wb, a.W * wa + b.W * wb);
        }

        public static Quat FromTo(Vec3 from, Vec3 to)
        {
            Vec3 a = Vec3.Normalize(from), b = Vec3.Normalize(to);
            float d = Vec3.Dot(a, b);
            if (d > 0.9999f) return Identity;
            if (d < -0.9999f)
            {
                Vec3 axis = Vec3.Cross(new Vec3(1, 0, 0), a);
                if (axis.LengthSquared < 1e-6f) axis = Vec3.Cross(new Vec3(0, 1, 0), a);
                return AxisAngle(axis, (float)Math.PI);
            }
            Vec3 c = Vec3.Cross(a, b);
            return new Quat(c.X, c.Y, c.Z, 1f + d).Normalized;
        }

        /// <summary>Rotation matrix from a unit quaternion, column-major 4x4.</summary>
        public Mat4 ToMatrix()
        {
            Quat q = Normalized;
            float xx = q.X * q.X, yy = q.Y * q.Y, zz = q.Z * q.Z;
            float xy = q.X * q.Y, xz = q.X * q.Z, yz = q.Y * q.Z;
            float wx = q.W * q.X, wy = q.W * q.Y, wz = q.W * q.Z;
            var m = Mat4.Identity;
            m.M00 = 1 - 2 * (yy + zz); m.M01 = 2 * (xy - wz); m.M02 = 2 * (xz + wy);
            m.M10 = 2 * (xy + wz); m.M11 = 1 - 2 * (xx + zz); m.M12 = 2 * (yz - wx);
            m.M20 = 2 * (xz - wy); m.M21 = 2 * (yz + wx); m.M22 = 1 - 2 * (xx + yy);
            return m;
        }

        public static Quat FromMatrix(Mat4 m)
        {
            // Shepperd's method on the upper-left 3x3 (columns are the basis vectors).
            float m00 = m.M00, m11 = m.M11, m22 = m.M22;
            float tr = m00 + m11 + m22;
            if (tr > 0)
            {
                float s = (float)Math.Sqrt(tr + 1f) * 2f;
                return new Quat((m.M21 - m.M12) / s, (m.M02 - m.M20) / s, (m.M10 - m.M01) / s, 0.25f * s).Normalized;
            }
            if (m00 > m11 && m00 > m22)
            {
                float s = (float)Math.Sqrt(1f + m00 - m11 - m22) * 2f;
                return new Quat(0.25f * s, (m.M01 + m.M10) / s, (m.M02 + m.M20) / s, (m.M21 - m.M12) / s).Normalized;
            }
            if (m11 > m22)
            {
                float s = (float)Math.Sqrt(1f + m11 - m00 - m22) * 2f;
                return new Quat((m.M01 + m.M10) / s, 0.25f * s, (m.M12 + m.M21) / s, (m.M02 - m.M20) / s).Normalized;
            }
            float s2 = (float)Math.Sqrt(1f + m22 - m00 - m11) * 2f;
            return new Quat((m.M02 + m.M20) / s2, (m.M12 + m.M21) / s2, 0.25f * s2, (m.M10 - m.M01) / s2).Normalized;
        }
    }

    /// <summary>Column-major 4x4 matrix with the bare minimum the choreography needs.</summary>
    public struct Mat4
    {
        public float M00, M01, M02, M03;
        public float M10, M11, M12, M13;
        public float M20, M21, M22, M23;
        public float M30, M31, M32, M33;

        public static Mat4 Identity => new Mat4
        {
            M00 = 1, M11 = 1, M22 = 1, M33 = 1
        };

        public Vec3 Column0 => new Vec3(M00, M10, M20);
        public Vec3 Column1 => new Vec3(M01, M11, M21);
        public Vec3 Column2 => new Vec3(M02, M12, M22);
        public Vec3 Translation
        {
            get => new Vec3(M03, M13, M23);
            set { M03 = value.X; M13 = value.Y; M23 = value.Z; }
        }

        public void ScaleColumns(float s) { M00 *= s; M01 *= s; M02 *= s; M10 *= s; M11 *= s; M12 *= s; M20 *= s; M21 *= s; M22 *= s; }

        public static Mat4 operator *(Mat4 a, Mat4 b) => new Mat4
        {
            M00 = a.M00 * b.M00 + a.M01 * b.M10 + a.M02 * b.M20 + a.M03 * b.M30,
            M01 = a.M00 * b.M01 + a.M01 * b.M11 + a.M02 * b.M21 + a.M03 * b.M31,
            M02 = a.M00 * b.M02 + a.M01 * b.M12 + a.M02 * b.M22 + a.M03 * b.M32,
            M03 = a.M00 * b.M03 + a.M01 * b.M13 + a.M02 * b.M23 + a.M03 * b.M33,
            M10 = a.M10 * b.M00 + a.M11 * b.M10 + a.M12 * b.M20 + a.M13 * b.M30,
            M11 = a.M10 * b.M01 + a.M11 * b.M11 + a.M12 * b.M21 + a.M13 * b.M31,
            M12 = a.M10 * b.M02 + a.M11 * b.M12 + a.M12 * b.M22 + a.M13 * b.M32,
            M13 = a.M10 * b.M03 + a.M11 * b.M13 + a.M12 * b.M23 + a.M13 * b.M33,
            M20 = a.M20 * b.M00 + a.M21 * b.M10 + a.M22 * b.M20 + a.M23 * b.M30,
            M21 = a.M20 * b.M01 + a.M21 * b.M11 + a.M22 * b.M21 + a.M23 * b.M31,
            M22 = a.M20 * b.M02 + a.M21 * b.M12 + a.M22 * b.M22 + a.M23 * b.M32,
            M23 = a.M20 * b.M03 + a.M21 * b.M13 + a.M22 * b.M23 + a.M23 * b.M33,
            M30 = a.M30 * b.M00 + a.M31 * b.M10 + a.M32 * b.M20 + a.M33 * b.M30,
            M31 = a.M30 * b.M01 + a.M31 * b.M11 + a.M32 * b.M21 + a.M33 * b.M31,
            M32 = a.M30 * b.M02 + a.M31 * b.M12 + a.M32 * b.M22 + a.M33 * b.M32,
            M33 = a.M30 * b.M03 + a.M31 * b.M13 + a.M32 * b.M23 + a.M33 * b.M33,
        };

        public Vec3 TransformPoint(Vec3 p) => new Vec3(
            M00 * p.X + M01 * p.Y + M02 * p.Z + M03,
            M10 * p.X + M11 * p.Y + M12 * p.Z + M13,
            M20 * p.X + M21 * p.Y + M22 * p.Z + M23);

        public Vec3 TransformVector(Vec3 p) => new Vec3(
            M00 * p.X + M01 * p.Y + M02 * p.Z,
            M10 * p.X + M11 * p.Y + M12 * p.Z,
            M20 * p.X + M21 * p.Y + M22 * p.Z);

        /// <summary>Inverse for an affine matrix M = R*S with orthonormal R and column scales s.</summary>
        public Mat4 InverseAffine()
        {
            float sx = Math.Max(1e-8f, Column0.Length);
            float sy = Math.Max(1e-8f, Column1.Length);
            float sz = Math.Max(1e-8f, Column2.Length);
            Mat4 r = Quat.FromMatrix(this).ToMatrix();
            var inv = Mat4.Identity;
            // inverse = S^-1 * R^T  ->  inv[i][j] = R[j][i] / s_i
            inv.M00 = r.M00 / sx; inv.M01 = r.M10 / sx; inv.M02 = r.M20 / sx;
            inv.M10 = r.M01 / sy; inv.M11 = r.M11 / sy; inv.M12 = r.M21 / sy;
            inv.M20 = r.M02 / sz; inv.M21 = r.M12 / sz; inv.M22 = r.M22 / sz;
            Vec3 t = Translation;
            inv.Translation = new Vec3(
                -(inv.M00 * t.X + inv.M01 * t.Y + inv.M02 * t.Z),
                -(inv.M10 * t.X + inv.M11 * t.Y + inv.M12 * t.Z),
                -(inv.M20 * t.X + inv.M21 * t.Y + inv.M22 * t.Z));
            return inv;
        }
    }
}
