using System;
using System.Collections.Generic;

namespace PinchDrop.Core
{
    /// <summary>
    /// Choreography configuration. Defaults are the values from PinchDrop v0.5.1
    /// (Vision/App/Choreography.swift, enum CFG). Everything is overridable from config.json.
    /// </summary>
    public sealed class ChoreographyConfig
    {
        public float ScreenWidthMM = 69f;
        /// <summary>
        /// Thumb-tip to index-tip distance that commits the pinch. The visionOS original used 30 mm
        /// because ARKit's joint positions and its photo-in-the-palm framing tolerated it; on Quest
        /// that reads as "fires while I adjust the headset", since a strap grip closes the fingers to
        /// 2-3 cm. Measured on the device (PinchDrop's own log, 133 samples of the nearest hand): the tightest
        /// thumb-index distance the wearer reaches in a real pinch is 10 mm, which is what the joint
        /// centres read at fingertip contact. 15 mm is therefore contact plus the 5 mm of slack the
        /// owner asked for, not a looser threshold.
        /// </summary>
        public float PinchIn = 0.015f;
        public float PinchOut = 0.050f;
        /// <summary>
        /// Where a pinch may start, in metres of depth in front of the head. The virtual photo sits
        /// ~0.55 m ahead, so a hand closing on the headset strap or on the owner's own face (0.1-0.2 m)
        /// must not commit the gesture. PinchDepthMax &lt;= 0 disables the gate.
        /// </summary>
        public float PinchDepthMin = 0.15f;
        public float PinchDepthMax = 1.20f;
        public float ImageGrace = 0.26f;
        public int PhotoRows = 96;
        public float PhotoLock = 0.24f;
        public float PhotoPeel = 0.57f;
        public float PhotoTransit = 1.83f;
        public int MaxParticles = 20000;
        public float ReceiptPause = 0.14f;
        public float MinimumHold = 0.24f;
        public float RevealSeconds = 1.95f;
        public float FinalDistance = 0.36f;
        public float FinalScale = 0.86f;
        public int WorldPointBudget = 650000;
        public int SeedParticles = 440;
        public int CollectEvery = 22;
        public float SeedScatterSeconds = 0.74f;
        public float SourceLift = 0.0012f;
        /// <summary>
        /// Where the flying dots converge: "fingertips" (the point the pinch closes on - the midpoint
        /// between thumb and index tips) or "palm" (the original visionOS receipt). Only the
        /// destination moves; the flight, peel order and timings are untouched.
        /// </summary>
        public string CollectAt = "fingertips";
        /// <summary>
        /// Receipt-cluster scale relative to the palm version. Between two fingertips the cluster has
        /// to fit in ~1.5 cm instead of spreading across a 9 cm palm.
        /// </summary>
        public float CollectSpread = 0.45f;

        public bool FingertipReceipt =>
            !string.Equals(CollectAt, "palm", StringComparison.OrdinalIgnoreCase);

        public ChoreographyConfig Clone() => (ChoreographyConfig)MemberwiseClone();
    }

    public struct PhonePose
    {
        public Vec3 Center, Right, Up, Normal;
        public float Width;
        public Guid? AnchorId;

        public static PhonePose Create(Mat4 matrix, Vec3 head, float width, bool manual = false,
                                       Guid? anchorId = null)
        {
            var p = new PhonePose
            {
                Center = matrix.Translation,
                Right = Vec3.Normalize(matrix.Column0),
                Up = Vec3.Normalize(manual ? matrix.Column1 : -matrix.Column2),
                Width = width,
                AnchorId = anchorId
            };
            Vec3 outward = Vec3.Normalize(Vec3.Cross(p.Right, p.Up));
            p.Normal = Vec3.Dot(outward, head - p.Center) >= 0 ? outward : -outward;
            return p;
        }
    }

    public struct PalmPose
    {
        public Vec3 Center, Normal;
        public PalmPose(Vec3 c, Vec3 n) { Center = c; Normal = n; }
    }

    public struct PinchSample
    {
        public Vec3 Center, Tip;
        public float? Gap;       // null when the hand reports no fingertip poses (out of the tracking
                                 // volume, fingertips hidden): not a pinch and not a release
        public PalmPose? Palm;
    }

    /// <summary>One instanced soft particle. Colour packs RGB in the low 24 bits, tone weight in the top byte.</summary>
    public struct Glow
    {
        public Vec3 Center;
        public float Opacity;
        public float Radius;
        public uint Color;
        public float Softness;
        public float Lift;
    }

    public struct PhotoSurface
    {
        public Vec3 Center, HalfRight, HalfUp;
        public float PeelPhase, PeelFromRight, Settle, Visibility;
    }

    /// <summary>The world reveal: where the scene materialises and how it grows.</summary>
    public sealed class Reveal
    {
        public Vec3 Seed;
        public Mat4 FinalModel;
        public Vec3 LocalSeed;
        public Vec3 Forward;
        public Vec3 HeadPosition;
        public float Radius;
        public double Time;

        readonly float _seconds;

        /// <summary>Horizontal unit forward vector from a head pose (where -Column2 is gaze forward),
        /// staying stable even when the viewer looks steeply down at their hands.</summary>
        public static Vec3 HorizontalForward(Mat4 head)
        {
            Vec3 forward = new Vec3(-head.Column2.X, 0, -head.Column2.Z);
            if (forward.LengthSquared >= 0.0025f) return Vec3.Normalize(forward);
            Vec3 fromRight = Vec3.Cross(new Vec3(0, 1, 0), head.Column0);
            fromRight = new Vec3(fromRight.X, 0, fromRight.Z);
            if (fromRight.LengthSquared >= 0.0001f) return Vec3.Normalize(fromRight);
            return new Vec3(0, 0, -1);
        }

        public Reveal(Vec3 seed, Mat4 head, IReadOnlyList<Vec3> points, double now,
                      ChoreographyConfig cfg)
        {
            _seconds = cfg.RevealSeconds;
            Seed = seed;
            Time = now;
            HeadPosition = head.Translation;
            Vec3 forward = HorizontalForward(head);
            Forward = forward;
            var yaw = Quat.AxisAngle(new Vec3(0, 1, 0), (float)Math.Atan2(-forward.X, -forward.Z));
            // Source data is RDF (+X right, +Y down, +Z forward): flip about X into Y-up.
            var flipRdf = Quat.AxisAngle(new Vec3(1, 0, 0), (float)Math.PI);
            Mat4 model = (yaw * flipRdf).ToMatrix();
            model.ScaleColumns(cfg.FinalScale);
            model.Translation = head.Translation + forward * cfg.FinalDistance;
            FinalModel = model;
            LocalSeed = model.InverseAffine().TransformPoint(seed);

            float radius = 8f;
            if (points != null && points.Count > 0)
            {
                var d = new float[points.Count];
                for (int i = 0; i < points.Count; i++) d[i] = Vec3.Distance(points[i], LocalSeed);
                Array.Sort(d);
                radius = Math.Max(0.35f, d[(int)((d.Length - 1) * 0.985f)]);
            }
            Radius = radius;
        }

        /// <summary>Shift the whole anchor in world space. The reveal animation interpolates from the
        /// seed to <see cref="FinalModel"/>, so a correction applied here is the pose the scene settles
        /// into and is never re-derived from the head afterwards.</summary>
        public void ShiftWorld(Vec3 delta)
        {
            FinalModel.Translation += delta;
            LocalSeed = FinalModel.InverseAffine().TransformPoint(Seed);
        }

        /// <summary>Rotate the settled scene around a world-space pivot (used to level a tilted photo
        /// camera's floor plane parallel to the real floor without changing viewer yaw).</summary>
        public void RotateWorldAround(Vec3 pivot, Quat rot)
        {
            Mat4 r = rot.ToMatrix();
            Mat4 lin = FinalModel;
            lin.Translation = Vec3.Zero;
            Mat4 rotated = r * lin;
            rotated.Translation = pivot + rot.Rotate(FinalModel.Translation - pivot);
            FinalModel = rotated;
            LocalSeed = FinalModel.InverseAffine().TransformPoint(Seed);
        }

        /// <summary>Put the measured ground height on the world floor (y = 0, which is the real floor
        /// when the XR tracking origin is Floor). Measured from the near-field corridor of the cloud,
        /// never from its global AABB.</summary>
        public void AlignFloorTo(float groundWorldY) => ShiftWorld(new Vec3(0, -groundWorldY, 0));

        /// <summary>Normalised growth of the cloud, 0.027 at the seed and 1 when settled.</summary>
        public float Growth(double now)
        {
            float t = Progress(now);
            float grown = (1f - (1f + 5f * t) * (float)Math.Exp(-5f * t)) / (1f - 6f * (float)Math.Exp(-5f));
            return 0.027f + 0.973f * grown;
        }

        public float Progress(double now) =>
            (float)Math.Max(0, Math.Min(1, (now - Time) / _seconds));

        public Vec3 PlacementOffset(float height, float depth)
        {
            Vec3 axis = Forward.LengthSquared > 1e-4f ? Vec3.Normalize(Forward) : Vec3.Normalize(FinalModel.Column2);
            return axis * depth + new Vec3(0, height, 0);
        }

        /// <summary>Critically damped growth, normalised to 1 at t=1 (same curve as the original).</summary>
        public Mat4 Model(double now, Vec3 offset)
        {
            float scale = Growth(now);
            Mat4 model = FinalModel;
            model.ScaleColumns(scale);
            Vec3 destination = FinalModel.Translation + offset;
            model.Translation = Seed + (destination - Seed) * scale;
            return model;
        }
    }

    /// <summary>
    /// Faithful port of Vision/App/Choreography.swift: pinch state machine, photo-dot flight,
    /// palm receipt and reveal. Time is seconds on the XR frame clock; all animation is
    /// time-driven, distance only gates the gesture.
    /// </summary>
    public sealed class Choreography
    {
        struct PhotoDot
        {
            public float U, V;
            public uint Color;
            public float Grain, Brightness;
            public Vec3 Landing;
            public bool StaysInHand;
        }

        struct Scheduled
        {
            public PhotoDot Dot;
            public double Delay;
        }

        sealed class Flying
        {
            public PhotoDot Dot;
            public PhonePose Phone;
            public double Born, Lifespan;
            public double Arrival => Born + Lifespan;
        }

        public readonly ChoreographyConfig Cfg;
        public readonly PhotoColors Colors;

        readonly List<Scheduled> _leftFirst, _rightFirst;
        List<Scheduled> _waiting = new List<Scheduled>();
        int _nextDot;
        bool _peelFromRight;
        readonly List<Flying> _flying = new List<Flying>();
        readonly List<Flying> _caught = new List<Flying>();
        bool _isArmed;
        double? _start;
        PalmPose? _palm;
        /// <summary>The point the dots converge on. In the original this is the palm centre; here it is
        /// the pinch point between the two fingertips (see ChoreographyConfig.CollectAt).</summary>
        PalmPose? _collect;
        Vec3 _palmOffset = Vec3.Zero;
        PhonePose? _source;
        double _lastPhotoSeen = double.NegativeInfinity;
        double? _receivedAt;

        public Reveal Reveal { get; private set; }
        public bool IsTransferring => _start != null && _receivedAt == null && Reveal == null;
        public bool HasReceived => _receivedAt != null && Reveal == null;

        public Choreography(PhotoColors colors, ChoreographyConfig cfg = null)
        {
            Colors = colors;
            Cfg = cfg ?? new ChoreographyConfig();
            int columns = Math.Min(Cfg.MaxParticles / Cfg.PhotoRows,
                                   Math.Max(1, (int)Math.Round(Cfg.PhotoRows * colors.Aspect)));
            var dims = new[] { (float)columns, (float)Cfg.PhotoRows };
            var photo = new List<PhotoDot>(columns * Cfg.PhotoRows);
            for (int index = 0; index < columns * Cfg.PhotoRows; index++)
            {
                var cell = new[] { (float)(index % columns), (float)(index / columns) };
                var jitter = new[]
                {
                    (Noise(index, 1) - 0.5f) * 0.32f,
                    (Noise(index, 2) - 0.5f) * 0.32f
                };
                float u = (cell[0] + 0.5f + jitter[0]) / dims[0];
                float v = (cell[1] + 0.5f + jitter[1]) / dims[1];
                uint color = colors.Sample(u, v);
                float grain = Noise(index, 6);
                photo.Add(new PhotoDot
                {
                    U = u,
                    V = v,
                    Color = color,
                    Grain = grain,
                    Brightness = (0.25f + 0.63f * (float)Math.Sqrt(Luma(color))) * (0.63f + 0.37f * grain),
                    Landing = GrainDirection(index) * (0.002f + 0.021f * (float)Math.Sqrt(Noise(index, 10))),
                    StaysInHand = Noise(index, 15) < 1f / Cfg.CollectEvery
                });
            }
            _leftFirst = PeelOrder(photo, false);
            _rightFirst = PeelOrder(photo, true);
        }

        List<Scheduled> PeelOrder(List<PhotoDot> photo, bool fromRight)
        {
            var list = new List<Scheduled>(photo.Count);
            foreach (var dot in photo)
            {
                float u = fromRight ? 1 - dot.U : dot.U;
                float wave = 0.89f * u + 0.11f * dot.V + (dot.Grain - 0.5f) * 0.072f;
                list.Add(new Scheduled
                {
                    Dot = dot,
                    Delay = Cfg.PhotoLock + Cfg.PhotoPeel * Math.Min(1, Math.Max(0, wave))
                });
            }
            list.Sort((a, b) => a.Delay.CompareTo(b.Delay));
            return list;
        }

        public void Reset()
        {
            Cancel();
            Reveal = null;
            _isArmed = false;
            _palmOffset = Vec3.Zero;
        }

        public List<Glow> Step(PinchSample? hand, PhonePose? phone, Mat4 head,
                               IReadOnlyList<Vec3> samples, double now)
        {
            if (Reveal != null && _collect.HasValue)
                return Glows(now, _collect.Value, Reveal.Time);

            CollectArrivals(now);

            // Only a sample that actually reports the finger gap may drive the gesture. A hand that
            // leaves the tracking volume comes back with no fingertip poses (HandInput sends
            // Gap = null), and that is neither a pinch nor a release: the latched state is held, so
            // a pinch that was already fixed keeps its transfer, and a hand without a pinch does
            // nothing at all instead of closing one on the way out of the frame.
            if (hand.HasValue && hand.Value.Gap.HasValue)
            {
                var h = hand.Value;
                float gap = h.Gap.Value;
                if (h.Palm.HasValue)
                {
                    _palmOffset = h.Palm.Value.Center - h.Center;
                    _palm = h.Palm.Value;
                }
                else
                {
                    _palm = new PalmPose(h.Center + _palmOffset, _palm?.Normal ?? Vec3.Up);
                }
                // Receipt target. Fingertips: the pinch point itself, which is where the wearer sees
                // the fingers close, so the dots appear to arrive in the pinch rather than in the palm.
                _collect = Cfg.FingertipReceipt
                    ? new PalmPose(h.Center, _palm?.Normal ?? Vec3.Up)
                    : _palm;

                if (_start.HasValue)
                {
                    if (gap >= Cfg.PinchOut && now - _start.Value < Cfg.MinimumHold)
                    {
                        Cancel();
                        _isArmed = true;
                    }
                }
                else if (gap >= Cfg.PinchOut)
                {
                    _isArmed = true;
                }
                else if (gap <= Cfg.PinchIn && _isArmed && InPinchReach(h.Center, head))
                {
                    _isArmed = false;
                    if (phone.HasValue)
                    {
                        _start = now;
                        _lastPhotoSeen = now;
                        _source = phone;
                        _peelFromRight = Vec3.Dot(h.Center - phone.Value.Center, phone.Value.Right) >= 0;
                        _waiting = _peelFromRight ? _rightFirst : _leftFirst;
                        _nextDot = 0;
                    }
                }
            }

            if (!_start.HasValue || !_collect.HasValue) { _glowScratch.Clear(); return _glowScratch; }

            double began = _start.Value;
            double age = now - began;

            if (_nextDot < _waiting.Count)
            {
                if (phone.HasValue)
                {
                    if (_source.HasValue)
                    {
                        PhonePose src = _source.Value;
                        PhonePose ph = phone.Value;
                        bool sameAnchor = src.AnchorId == ph.AnchorId;
                        if (!sameAnchor
                            || Vec3.Distance(src.Center, ph.Center) > 0.08f
                            || Vec3.Dot(src.Right, ph.Right) < 0.77f
                            || Vec3.Dot(src.Up, ph.Up) < 0.77f)
                        {
                            Reset();
                            _glowScratch.Clear();
                            return _glowScratch;
                        }
                    }
                    _source = phone;
                    _lastPhotoSeen = now;
                }
                else if (now - _lastPhotoSeen > Cfg.ImageGrace)
                {
                    Reset();
                    _glowScratch.Clear();
                    return _glowScratch;
                }
            }

            if (_nextDot == _waiting.Count && _flying.Count == 0 && _receivedAt == null)
                _receivedAt = now;

            // Reveal == null: without this the palm-open condition stays true and a fresh Reveal is
            // built every frame, re-anchoring the scene to the current head pose (it "rides" the head).
            if (Reveal == null && _receivedAt.HasValue && now - _receivedAt.Value >= Cfg.ReceiptPause
                && hand.HasValue && hand.Value.Gap.HasValue && hand.Value.Gap.Value >= Cfg.PinchOut)
            {
                Reveal = new Reveal(_collect.Value.Center, head, samples, now, Cfg);
                return Glows(now, _collect.Value, now);
            }

            if (_source.HasValue)
            {
                while (_nextDot < _waiting.Count && age >= _waiting[_nextDot].Delay)
                {
                    var cell = _waiting[_nextDot];
                    double transit = Cfg.PhotoTransit + 0.155 * cell.Dot.Grain + 0.045 * cell.Dot.V;
                    _flying.Add(new Flying
                    {
                        Dot = cell.Dot,
                        Phone = _source.Value,
                        Born = began + cell.Delay,
                        Lifespan = transit
                    });
                    _nextDot++;
                }
            }

            var result = Glows(now, _collect.Value);
            if (_source.HasValue && _nextDot < _waiting.Count)
            {
                float opacity = Smooth(0.025f, Cfg.PhotoLock - 0.015f, (float)age) * 0.95f;
                if (opacity > 0)
                {
                    for (int i = _nextDot; i < _waiting.Count; i++)
                    {
                        var cell = _waiting[i];
                        float pickup = 1f - Smooth(0f, 0.19f, (float)(cell.Delay - age));
                        result.Add(new Glow
                        {
                            Center = SourcePoint(_source.Value, cell.Dot.U, cell.Dot.V),
                            Opacity = opacity,
                            Radius = PhotoDotRadius(_source.Value),
                            Color = WithPhotoTone(cell.Dot.Color, 1f),
                            Lift = pickup * cell.Dot.Brightness
                        });
                    }
                }
            }
            return result;
        }

        /// <summary>
        /// Where a pinch is allowed to commit: in front of the viewer, at the depth the floating photo
        /// lives at, and not at their own face. The virtual photo is ~0.55 m ahead, so a strap grip or a
        /// hand closing on the headset (0.1-0.2 m) is out of reach and starts nothing - that is the
        /// "fires randomly while I adjust the headset" report. Setting <see cref="ChoreographyConfig.PinchDepthMax"/>
        /// to 0 restores the ungated behaviour.
        /// </summary>
        bool InPinchReach(Vec3 point, Mat4 head)
        {
            if (Cfg.PinchDepthMax <= 0) return true;
            var forward = new Vec3(-head.Column2.X, 0, -head.Column2.Z);
            if (forward.LengthSquared < 1e-6f) return true;
            float depth = Vec3.Dot(point - head.Translation, Vec3.Normalize(forward));
            return depth >= Cfg.PinchDepthMin && depth <= Cfg.PinchDepthMax;
        }

        public PhotoSurface? Surface(PhonePose? phone, double now)
        {
            if (!phone.HasValue || !_start.HasValue) return null;
            float age = (float)(now - _start.Value);
            float settle = Smooth(0.025f, Cfg.PhotoLock, age);
            float visibility = Reveal != null ? 1f - Smooth(0f, 0.48f, (float)(now - Reveal.Time)) : 1f;
            if (settle * visibility <= 0.001f) return null;
            float phase = (age - Cfg.PhotoLock) / Cfg.PhotoPeel;
            var ph = phone.Value;
            return new PhotoSurface
            {
                Center = ph.Center,
                HalfRight = ph.Right * (ph.Width * 0.5f),
                HalfUp = ph.Up * (ph.Width * 0.5f / Colors.Aspect),
                PeelPhase = phase,
                PeelFromRight = _peelFromRight ? 1f : 0f,
                Settle = settle,
                Visibility = visibility
            };
        }

        Vec3 SourcePoint(PhonePose phone, float u, float v) =>
            phone.Center + phone.Right * ((u - 0.5f) * phone.Width)
            + phone.Up * ((0.5f - v) * phone.Width / Colors.Aspect) + phone.Normal * Cfg.SourceLift;

        void CollectArrivals(double now)
        {
            foreach (var fly in _flying)
                if (fly.Arrival <= now && fly.Dot.StaysInHand && _caught.Count < Cfg.SeedParticles)
                    _caught.Add(fly);
            _flying.RemoveAll(f => f.Arrival <= now);
        }

        void Cancel()
        {
            _start = null;
            _palm = null;
            _collect = null;
            _source = null;
            _receivedAt = null;
            _flying.Clear();
            _caught.Clear();
            _waiting = new List<Scheduled>();
            _nextDot = 0;
        }

        Glow StreamGlow(Flying fly, PalmPose receipt, double now, float photoPhase)
        {
            float p = (float)Math.Min(1, Math.Max(0, (now - fly.Born) / fly.Lifespan));
            var dot = fly.Dot;
            float coherence = 0.96f - 0.62f * Smooth(0.83f, 1f, dot.Grain);
            float sync = Smooth(0.005f, 0.32f, p) * (1 - Smooth(0.63f, 1f, p)) * coherence;
            float phase = p + (photoPhase - p) * sync;
            float t = phase * phase * (3 - 2 * phase);
            float v = 1 - t;
            Vec3 origin = fly.Phone.Center + fly.Phone.Normal * Cfg.SourceLift;
            Vec3 landing = receipt.Center + LandingOffset(dot.Landing, receipt);
            Vec3 toward = receipt.Center - origin;
            Vec3 second = origin + toward * 0.19f + fly.Phone.Normal * 0.008f;
            Vec3 third = landing - toward * 0.21f + receipt.Normal * 0.032f;
            Vec3 center = origin * (v * v * v) + second * (3 * v * v * t)
                + third * (3 * v * t * t) + landing * (t * t * t);

            float carry = 1 - Smooth(0.46f, 0.95f, t);
            float free = Smooth(0.12f, 0.54f, t);
            float scale = carry * (1 + 0.55f * free);
            float fold = (float)Math.Sin(Math.PI * (1.2 * dot.U - 1.1 * dot.V - t));
            Vec3 local = SourcePoint(fly.Phone, dot.U, dot.V) - origin;
            float ripple = (float)Math.Sin(5.4 * dot.V - 4.6 * t + 1.5 * dot.U);
            Vec3 point = center + local * scale + fly.Phone.Right * (0.005f * ripple * free * carry)
                + fly.Phone.Normal * ((0.009f * fold + 0.005f * (dot.Grain - 0.5f)) * free * carry);
            float photoTone = 1 - Smooth(0.68f, 0.97f, t);
            float landFade = 1 - Smooth(0.80f, 1f, p);
            float handFade = dot.StaysInHand ? 0.70f + 0.30f * landFade : landFade;
            float opacity = (0.95f * photoTone + dot.Brightness * 0.72f * (1 - photoTone)) * handFade;
            float cellRadius = PhotoDotRadius(fly.Phone);
            float radius = cellRadius * (1.0f + 0.44f * free) * photoTone
                + PickupRadius(dot) * (1 - photoTone);
            float screenLight = dot.Brightness * (1 - Smooth(0f, 0.15f, p));
            return new Glow
            {
                Center = point,
                Opacity = opacity,
                Radius = radius,
                Color = WithPhotoTone(dot.Color, photoTone),
                Softness = 0.38f,
                Lift = screenLight + 0.20f * (1 - photoTone)
            };
        }

        float PhotoDotRadius(PhonePose phone) =>
            phone.Width / (Cfg.PhotoRows * Colors.Aspect) * 0.84f;

        static float PickupRadius(PhotoDot dot) =>
            0.00018f + (0.00087f - 0.00018f) * (float)Math.Pow(dot.Grain, 3.25);

        static uint WithPhotoTone(uint color, float weight) =>
            color | ((uint)(weight * 255) << 24);

        readonly List<Glow> _glowScratch = new List<Glow>(8192);

        List<Glow> Glows(double now, PalmPose receipt, double? openedAt = null)
        {
            if (openedAt.HasValue && now - openedAt.Value >= Cfg.SeedScatterSeconds)
            {
                _glowScratch.Clear();
                return _glowScratch;
            }
            _glowScratch.Clear();
            var result = _glowScratch;
            double age = now - (_start ?? now);
            float photoPhase = (float)Math.Min(1, Math.Max(0,
                (age - Cfg.PhotoLock - Cfg.PhotoPeel * 0.5) / (Cfg.PhotoTransit + 0.10)));
            foreach (var fly in _flying) result.Add(StreamGlow(fly, receipt, now, photoPhase));

            float contact = _receivedAt.HasValue
                ? Smooth(0f, Cfg.ReceiptPause, (float)(now - _receivedAt.Value)) : 0f;
            foreach (var fly in _caught)
            {
                double releaseAge = openedAt.HasValue ? now - Math.Max(openedAt.Value, fly.Arrival) : 0;
                float progress = (float)(releaseAge / Cfg.SeedScatterSeconds);
                if (progress >= 1) continue;
                float held = (float)Math.Max(0, Math.Min(now, openedAt ?? now) - fly.Arrival);
                float settle = 0.56f + 0.44f * (float)Math.Exp(-7 * held);
                Vec3 offset = LandingOffset(fly.Dot.Landing, receipt) * settle * (1 - 0.28f * contact);
                float spread = Smooth(0f, 0.82f, progress);
                Vec3 direction = Vec3.Normalize(offset);
                Vec3 release = direction * (spread * (0.029f + 0.065f * fly.Dot.Grain));
                float fade = (1 - progress) * (1 - progress);
                float brightness = fly.Dot.Brightness * (0.51f + 0.14f * (1 - (float)Math.Exp(-4 * held))) * fade;
                result.Add(new Glow
                {
                    Center = receipt.Center + offset + release,
                    Opacity = brightness,
                    Radius = PickupRadius(fly.Dot) * (1 + spread * 0.43f),
                    Color = fly.Dot.Color,
                    Softness = 0.44f,
                    Lift = 0.29f + spread * 0.22f
                });
            }
            return result;
        }

        static Vec3 PalmOffset(Vec3 offset, Vec3 normal) =>
            offset - normal * (0.68f * Vec3.Dot(offset, normal));

        /// <summary>
        /// Where one dot comes to rest relative to the receipt point. The palm version folds the offset
        /// onto the palm plane (the original's look: light pooling on the hand); between two fingertips
        /// there is no plane to fold onto, so the cluster stays a small 3D ball that fits the pinch.
        /// </summary>
        Vec3 LandingOffset(Vec3 landing, PalmPose receipt) =>
            Cfg.FingertipReceipt ? landing * Cfg.CollectSpread : PalmOffset(landing, receipt.Normal);

        public static float Smooth(float a, float b, float value)
        {
            float t = Math.Min(1, Math.Max(0, (value - a) / (b - a)));
            return t * t * (3 - 2 * t);
        }

        static float Luma(uint color)
        {
            var rgb = new Vec3(color & 255, (color >> 8) & 255, (color >> 16) & 255);
            return Vec3.Dot(rgb, new Vec3(0.2126f, 0.7152f, 0.0722f)) / 255f;
        }

        static Vec3 GrainDirection(int i)
        {
            float angle = i * 2.39996323f;
            float z = 2 * ((float)(i * 0.61803399f) % 1f) - 1;
            float r = (float)Math.Sqrt(Math.Max(0, 1 - z * z));
            return new Vec3(r * (float)Math.Cos(angle), z, r * (float)Math.Sin(angle));
        }

        static float Noise(int index, uint salt)
        {
            unchecked
            {
                uint a = (uint)index * 2654435761u + salt * 2246822519u;
                a = (a ^ (a >> 16)) * 2246822519u;
                return ((a ^ (a >> 13)) & 0xffff) / 65535f;
            }
        }
    }

    /// <summary>
    /// World-space scene translation state machine. Holding a pinch with the right hand clutches
    /// movement; literal 3D world-space motion of the left hand translates the active scene 1:1
    /// along X/Y/Z without changing rotation or scale.
    /// </summary>
    public sealed class SceneMover
    {
        public float PinchIn = 0.015f;
        public float PinchOut = 0.038f;
        public float Gain = 1.0f;
        public float SmoothSeconds = 0.03f;
        public float LostGraceSeconds = 0.25f;
        public float MinHeadDistance = 0.16f;
        public float MaxStepMeters = 0.35f;

        public Vec3 TargetOffset { get; private set; }
        public Vec3 Offset { get; private set; }
        public bool IsActive { get; private set; }
        public bool IsDriving => IsActive && _hasLeftAnchor;

        bool _armed;
        bool _hasLeftAnchor;
        Vec3 _lastLeft;
        float _rightLostSeconds;

        public void Reset()
        {
            TargetOffset = Vec3.Zero;
            Offset = Vec3.Zero;
            IsActive = false;
            _armed = false;
            _hasLeftAnchor = false;
            _lastLeft = Vec3.Zero;
            _rightLostSeconds = 0f;
        }

        public void ResetOffset()
        {
            TargetOffset = Vec3.Zero;
            Offset = Vec3.Zero;
            _hasLeftAnchor = false;
        }

        public void Nudge(Vec3 delta)
        {
            if (!IsFinite(delta)) return;
            TargetOffset += delta;
            Offset += delta;
        }

        public void Step(bool canMove, PinchSample? rightHand, bool rightBlocked,
                         Vec3? leftAnchor, bool leftBlocked, Vec3 headPos, float dt,
                         out bool engagedEdge, out bool releasedEdge)
        {
            float safeDt = (float.IsNaN(dt) || float.IsInfinity(dt) || dt < 0f) ? 0f : dt;
            float pinchOut = Math.Max(PinchIn + 0.015f, PinchOut);
            bool wasActive = IsActive;

            if (!canMove)
            {
                IsActive = false;
                _armed = false;
                _hasLeftAnchor = false;
                _rightLostSeconds = 0f;
                engagedEdge = false;
                releasedEdge = wasActive;
                AdvanceSmoothing(safeDt);
                return;
            }

            bool hasRightGap = rightHand.HasValue && rightHand.Value.Gap.HasValue;
            float rightGap = hasRightGap ? rightHand.Value.Gap.Value : 0f;

            if (IsActive)
            {
                if (!hasRightGap)
                {
                    _rightLostSeconds += safeDt;
                    if (_rightLostSeconds > LostGraceSeconds)
                    {
                        IsActive = false;
                        _hasLeftAnchor = false;
                        _rightLostSeconds = 0f;
                    }
                }
                else if (rightGap >= pinchOut)
                {
                    IsActive = false;
                    _armed = true;
                    _hasLeftAnchor = false;
                    _rightLostSeconds = 0f;
                }
                else
                {
                    _rightLostSeconds = 0f;
                }
            }
            else
            {
                _rightLostSeconds = 0f;
                if (hasRightGap && rightGap >= pinchOut)
                {
                    _armed = true;
                }
                else if (hasRightGap && rightGap <= PinchIn && _armed && !rightBlocked && !leftBlocked)
                {
                    bool farEnough = MinHeadDistance <= 0f || !IsFinite(headPos) || !IsFinite(rightHand.Value.Center)
                        || Vec3.Distance(rightHand.Value.Center, headPos) >= MinHeadDistance;
                    if (farEnough)
                    {
                        IsActive = true;
                        _armed = false;
                        _hasLeftAnchor = false;
                    }
                }
            }

            engagedEdge = !wasActive && IsActive;
            releasedEdge = wasActive && !IsActive;

            if (IsActive)
            {
                if (leftAnchor.HasValue && IsFinite(leftAnchor.Value))
                {
                    Vec3 curLeft = leftAnchor.Value;
                    if (_hasLeftAnchor)
                    {
                        Vec3 delta = curLeft - _lastLeft;
                        if (MaxStepMeters <= 0f || delta.Length <= MaxStepMeters)
                        {
                            float gain = Gain > 0f ? Gain : 1f;
                            TargetOffset += delta * gain;
                        }
                    }
                    _lastLeft = curLeft;
                    _hasLeftAnchor = true;
                }
                else
                {
                    _hasLeftAnchor = false;
                }
            }

            AdvanceSmoothing(safeDt);
        }

        void AdvanceSmoothing(float dt)
        {
            if (SmoothSeconds <= 1e-4f || dt <= 0f)
            {
                Offset = TargetOffset;
                return;
            }
            float alpha = 1f - (float)Math.Exp(-dt / SmoothSeconds);
            Vec3 next = Vec3.Lerp(Offset, TargetOffset, alpha);
            Offset = Vec3.Distance(next, TargetOffset) < 1e-5f ? TargetOffset : next;
        }

        static bool IsFinite(float v) => !float.IsNaN(v) && !float.IsInfinity(v);
        static bool IsFinite(Vec3 v) => IsFinite(v.X) && IsFinite(v.Y) && IsFinite(v.Z);
    }

    /// <summary>
    /// Adaptive scene LOD helper: compresses distance bands for compact scenes and regulates the
    /// shader keep probability in a smooth closed loop so drawn splats stay near the mobile GPU budget.
    /// </summary>
    public sealed class SplatBudgetController
    {
        public int TargetSplats = 300000;
        public float MinKeep = 0.25f;
        public float TauDown = 0.16f;
        public float TauUp = 0.35f;
        public float DeadbandLow = 0.90f;
        public float DeadbandHigh = 1.05f;

        public float Keep { get; private set; } = 1f;
        public float DesiredKeep { get; private set; } = 1f;

        int _lastGeneration;

        public void Reset()
        {
            Keep = 1f;
            DesiredKeep = 1f;
            _lastGeneration = 0;
        }

        public static void ComputeSceneLodBands(List<float> positiveDepths, float maxNear, float maxMid,
                                                  out float effNear, out float effMid)
        {
            float safeMaxMid = Math.Max(maxNear + 0.1f, maxMid);
            if (positiveDepths == null || positiveDepths.Count < 8)
            {
                effNear = maxNear;
                effMid = safeMaxMid;
                return;
            }

            positiveDepths.Sort();
            int n = positiveDepths.Count;
            float p35 = positiveDepths[(int)((n - 1) * 0.35f)];
            float p80 = positiveDepths[(int)((n - 1) * 0.80f)];

            effNear = Math.Min(maxNear, Math.Max(1.65f, p35));
            effMid = Math.Min(safeMaxMid, Math.Max(effNear + 0.45f, p80));
            if (effMid < effNear + 0.1f) effMid = effNear + 0.1f;
        }

        public float Step(bool active, uint binnedSplats, float submittedKeep, int submittedGpuStride,
                          int readbackGeneration, float dt)
        {
            float minKeep = Math.Max(0.05f, Math.Min(1f, MinKeep));
            float safeDt = (float.IsNaN(dt) || float.IsInfinity(dt) || dt < 0f) ? 0f : dt;

            if (!active || TargetSplats <= 0)
            {
                DesiredKeep = 1f;
                return AdvanceKeep(safeDt, minKeep, TauUp);
            }

            if (readbackGeneration != _lastGeneration)
            {
                _lastGeneration = readbackGeneration;
                if (submittedGpuStride <= 1)
                {
                    if (binnedSplats == 0u)
                    {
                        DesiredKeep = 1f;
                    }
                    else if (binnedSplats > TargetSplats * DeadbandHigh ||
                             (DesiredKeep < 0.999f && binnedSplats < TargetSplats * DeadbandLow))
                    {
                        float prev = Math.Max(minKeep, Math.Min(1f, submittedKeep));
                        float next = prev * ((float)TargetSplats / (float)binnedSplats);
                        DesiredKeep = Math.Max(minKeep, Math.Min(1f, next));
                    }
                }
            }

            float tau = DesiredKeep < Keep ? TauDown : TauUp;
            return AdvanceKeep(safeDt, minKeep, tau);
        }

        float AdvanceKeep(float dt, float minKeep, float tau)
        {
            if (dt <= 0f || tau <= 1e-4f)
            {
                Keep = Math.Max(minKeep, Math.Min(1f, DesiredKeep));
                return Keep;
            }
            float alpha = 1f - (float)Math.Exp(-dt / tau);
            float next = Keep + (DesiredKeep - Keep) * alpha;
            if (Math.Abs(next - DesiredKeep) < 1e-4f) next = DesiredKeep;
            Keep = Math.Max(minKeep, Math.Min(1f, next));
            return Keep;
        }
    }
}
