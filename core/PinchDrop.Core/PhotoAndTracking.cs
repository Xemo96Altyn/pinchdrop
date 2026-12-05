using System;

namespace PinchDrop.Core
{
    /// <summary>128x128 sRGB sampling grid, the same resolution the original uses for tinting.</summary>
    public sealed class PhotoColors
    {
        public const int Side = 128;
        readonly uint[] _pixels;
        public float Aspect { get; }

        /// <param name="rgb">Side*Side*RGB bytes, top-left origin, sRGB.</param>
        /// <param name="aspect">width / height of the source photo.</param>
        public PhotoColors(byte[] rgb, float aspect)
        {
            if (rgb == null || rgb.Length < Side * Side * 3)
                throw new ArgumentException("need 128*128*3 RGB bytes");
            Aspect = aspect > 0 ? aspect : 1f;
            _pixels = new uint[Side * Side];
            for (int i = 0; i < _pixels.Length; i++)
            {
                int j = i * 3;
                _pixels[i] = rgb[j] | ((uint)rgb[j + 1] << 8) | ((uint)rgb[j + 2] << 16);
            }
        }

        public uint Sample(float u, float v)
        {
            int x = Math.Min(Side - 1, Math.Max(0, (int)(u * Side)));
            int y = Math.Min(Side - 1, Math.Max(0, (int)(v * Side)));
            return _pixels[y * Side + x];
        }

        /// <summary>Flat grey grid, for tests and for scenes with no photo.</summary>
        public static PhotoColors Neutral(float aspect = 1f)
        {
            var rgb = new byte[Side * Side * 3];
            for (int i = 0; i < Side * Side; i++)
            {
                byte v = (byte)(90 + (i * 37) % 120);
                rgb[i * 3] = v;
                rgb[i * 3 + 1] = (byte)(v * 0.85f);
                rgb[i * 3 + 2] = (byte)(v * 0.7f);
            }
            return new PhotoColors(rgb, aspect);
        }
    }

    /// <summary>
    /// Port of Vision/App/PhotoTracking.swift: anchor confirmation, light smoothing, and
    /// re-acquisition when the phone is moved or turned far enough.
    /// </summary>
    public sealed class TrackingFilter
    {
        public const double ConfirmationTime = 0.12;
        public Guid? AnchorId { get; private set; }
        double _acquiredAt;
        double _timestamp = double.NegativeInfinity;
        Vec3 _center = Vec3.Zero;
        Quat _rotation = Quat.Identity;
        float _width;

        public void Clear() => AnchorId = null;

        public void Observe(Guid id, Mat4 transform, float measuredWidth, double timestamp, double now)
        {
            Vec3 position = transform.Translation;
            if (!IsFinite(measuredWidth) || measuredWidth <= 0 || !IsFinite(timestamp) || !IsFinite(position))
            {
                Clear();
                return;
            }
            if (AnchorId.HasValue && AnchorId.Value == id && timestamp <= _timestamp) return;
            // Source anchors must be a proper, near-orthonormal basis; otherwise the pose is junk.
            Vec3 c0 = Vec3.Normalize(transform.Column0);
            Vec3 c1 = Vec3.Normalize(transform.Column1);
            Vec3 c2 = Vec3.Normalize(transform.Column2);
            float det = Vec3.Dot(Vec3.Cross(c0, c1), c2);
            if (det < 0.95f)
            {
                Clear();
                return;
            }
            Quat orientation = Quat.FromMatrix(transform).Normalized;
            float dt = (float)Math.Max(0, timestamp - _timestamp);
            float displacement = Vec3.Distance(_center, position);
            float alignment = Math.Abs(Quat.Dot(_rotation, orientation));
            if (!AnchorId.HasValue || AnchorId.Value != id || displacement > 0.08f || alignment < 0.94f)
            {
                _center = position;
                _rotation = orientation;
                _width = measuredWidth;
                _acquiredAt = now;
            }
            else
            {
                float alpha = displacement > 0.012f ? 1f : 1f - (float)Math.Exp(-dt / 0.035f);
                _center += (position - _center) * alpha;
                _rotation = Quat.Slerp(_rotation, orientation, alpha);
                _width += (measuredWidth - _width) * (1 - (float)Math.Exp(-dt / 0.10f));
            }
            AnchorId = id;
            _timestamp = timestamp;
        }

        public PhonePose? Pose(double now, Vec3 head)
        {
            if (!AnchorId.HasValue || now - _acquiredAt < ConfirmationTime) return null;
            Mat4 m = _rotation.ToMatrix();
            m.Translation = _center;
            return PhonePose.Create(m, head, _width, false, AnchorId);
        }

        static bool IsFinite(float v) => !float.IsNaN(v) && !float.IsInfinity(v);
        static bool IsFinite(double v) => !double.IsNaN(v) && !double.IsInfinity(v);
        static bool IsFinite(Vec3 v) => IsFinite(v.X) && IsFinite(v.Y) && IsFinite(v.Z);
    }
}
