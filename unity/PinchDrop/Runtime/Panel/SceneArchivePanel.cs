using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;
using UnityEngine.XR;
using UnityEngine.XR.Hands;
using UnityEngine.UI;
using PinchDrop.Core;

namespace PinchDrop.Quest
{
    /// <summary>
    /// The scene archive: a world-locked panel that spawns to the viewer's left at head height,
    /// lists the captured scenes with the photo each one was built from, and turns a pinch on the
    /// preview into the scene itself — the print breaks into splats that travel to the fingertips.
    ///
    /// Geometry is authored in design units (1200 x 780, y down) and drawn into a RenderTexture by a
    /// private orthographic camera, so the quad can carry the glitch shader. Overlapping the panel
    /// with the world canvas directly would make the shader impossible; the extra pass costs ~1 ms
    /// at 30 Hz, which is what the panel is refreshed at.
    /// </summary>
    public sealed class SceneArchivePanel : MonoBehaviour
    {
        public const int PW = 1200;
        public const int PH = 780;
        public const float UnitsPerPx = 0.00065f;    // 0.78 m wide at design size
        const int UiLayer = 5;                        // built-in "UI" layer, excluded from the world camera

        public event Action<string, Vector3> ExtractRequested;
        public event Action ClearRequested;
        public event Action<string> SceneSelected;

        public bool IsDragging => _dragging;
        public bool IsPulling => _pulling;
        public bool IsBusy => _dragging || _pulling;
        public bool ExternalInputLock { get; set; }

        struct Meta
        {
            public string Splats, Size, Date, SizeLabel;
        }

        sealed class Row
        {
            public SceneEntry Entry;
            public RectTransform Root;
            public RawImage Thumb;
            public Image ThumbBg, Hi, Bar;
            public Text Title, En, Meta, Pct, State;
            public RectTransform ProgBar, ProgFill, EmptyMark;
        }

        Transform _head;
        Camera _worldCam;
        HandInput _hands;
        SoundEngine _sound;
        string _libraryRoot = "";
        List<SceneEntry> _scenes = new List<SceneEntry>();

        Camera _uiCam;
        RenderTexture _rt;
        Canvas _canvas;
        RectTransform _content;
        Material _mat;
        GameObject _quad;

        Font _fLatin, _fCyr, _fMono;

        readonly List<Row> _rows = new List<Row>();
        readonly Dictionary<string, Texture2D> _thumbs = new Dictionary<string, Texture2D>();
        readonly Dictionary<string, Meta> _meta = new Dictionary<string, Meta>();
        string _live;                       // the one scene currently standing in the room

        Text _clock, _tabCount, _detailTitle, _detailEn, _detailSplats, _detailSize, _detailDepth, _detailChunks;
        Text _actionLabel;
        Image _actionBox;
        RawImage _preview;
        RectTransform _previewEmpty;
        int _selected;

        // input state
        bool _pinched;
        bool _rightPinched;
        bool _leftPinchHeld;
        float _rightPinchStartTime;
        float _leftPinchStartTime;
        float _rightReleaseCooldown;
        float _leftReleaseCooldown;
        bool _pulling;
        string _pullId;
        Vector3 _pullPoint;
        bool _holdRight;
        bool _holdLeft;
        float _rightHoldLost;
        float _leftHoldLost;
        Vector3 _rightPos, _rightVel, _lastRightPos;
        bool _hasLastRightPos;
        Vector3 _leftPos, _leftVel, _lastLeftPos;
        bool _hasLastLeftPos;
        float _splitAmount, _splitVel;
        bool _ghostActive;
        bool _ghostIsRight;
        Vector3 _ghostPos, _ghostVel;
        float _ghostTimer, _ghostPeakDist, _ghostCenterWeight;
        bool _ghostImpactDone;
        Vector3 _surviveOffset;
        float _mergeImpact;
        bool _dragging;
        float _dragLost;
        Vector3 _grabLocal;
        Vector3 _dragOrigin;
        int _pressedRow = -1;
        bool _pressedAction;
        float _jitterSeed;
        bool _placed;
        float _nextDiag;

        // the plate is a touchscreen: the fingertip is the cursor
        Text _diag;
        Image _purgeBox;
        Text _purgeLabel;
        float _purgeT;
        Vector3 _lastTouch;
        float _touchLost;
        Vector3 _dragPlaneP, _dragPlaneN, _dragGrabDesign;
        Quaternion _dragHandRot0, _dragPanelRot0;

        /// <summary>Yaw and pitch only. A quaternion carried over from an older pose can have roll in
        /// it, and that is what kept tilting the plate after the drag was already limited.</summary>
        public static Quaternion FlattenRoll(Quaternion q) => FlattenRoll(q, 0f);

        public static Quaternion FlattenRoll(Quaternion q, float fallbackYaw)
        {
            Vector3 f = q * Vector3.forward;
            float horizontal = Mathf.Sqrt(f.x * f.x + f.z * f.z);
            float yaw = horizontal > 1e-5f ? Mathf.Atan2(f.x, f.z) * Mathf.Rad2Deg : fallbackYaw;
            float pitch = -Mathf.Atan2(f.y, horizontal) * Mathf.Rad2Deg;
            return Quaternion.Euler(pitch, yaw, 0f);
        }
        Vector3 _grabAnchor;      // panel position minus pinch point at the moment of the grab
        // smart-home style steering: one scalar yaw and one scalar pitch taken from the hand, with the
        // offsets captured at grab. No quaternion multiplication, so no roll and no drift.
        // Exact-pivot drag: the plate turns around the point under the fingers, so it can never
        // slide out of the hand. Angles are scalars and roll is rebuilt as zero every frame.
        Vector3 _grabPoint0, _panelPosition0;
        Quaternion _panelRotation0;
        float _panelYaw0, _panelPitch0;
        float _yaw, _pitch, _yawVel, _pitchVel;
        float _steer0, _pitch0, _lastSteer, _lastPitch;
        string _steerSrc = "none";
        const float SteerDeadZone = 1.5f;
        const float RotationSmoothTime = 0.06f;
        readonly Vector3[] _lpos = new Vector3[HandInput.JointSlots];
        readonly bool[] _lok = new bool[HandInput.JointSlots];

        // glitch
        float _burst, _nextBurst;
        float _dissolve, _dissolveDir = 1f, _dissolveSeed = 1f;
        bool _dissolving;
        Shader _shardShader;
        Mesh _unitQuad;

        // Continuous photo-to-bytes-to-hand-to-scene particle pipeline:
        // 60 x 44 photo-sampled byte particles (2x2 per 30x22 shader block) detach right off
        // the dissolving preview, swirl in the pinch, and fly forward into the emerging 3D scene.
        enum StreamPhase { Idle, Pulling, Integrating }
        struct ByteParticle
        {
            public float u, v;
            public int bx, by;
            public float departTime, flightDur, size;
            public float jitter, orbitPhase, orbitSpeed, holdRadius;
            public Vector3 holdDir;
            public Color baseCol;
            public Vector3 currentPos;
            public Vector3 releasePos, releaseCtrl, sceneTarget;
            public float releaseDelay, releaseDur;
            public bool hadPos;
            public bool fromPanel;
            public byte splitGroup;     // 0 = right cloud, 1 = left cloud, 2 = shuttling bridge byte
            public float bridgePhase;
            public float bridgeDir;
        }

        const int GridCols = 60, GridRows = 44;
        const int MacroCols = 30, MacroRows = 22;
        const int ParticleCount = GridCols * GridRows;
        const float DissolveDuration = 0.54f;
        // Two-hand particle ball pickup & split distances (metres).
        const float BallGrabRadius = 0.16f;
        const float BallCloseGrabRadius = 0.095f;
        const float SplitStartDist = 0.085f;
        const float SplitFullDist = 0.26f;

        // Left-hand panel drag uses a forgiving grip window + wide hysteresis + brief tracking-loss
        // grace so moving and steering the panel never drops mid-gesture, while right-hand extraction
        // keeps the tight 15 mm fingertip-contact threshold.
        const float LeftDragPinchClose = 0.055f;
        const float LeftDragPinchOpen = 0.075f;
        const float LeftDragLostGrace = 0.30f;

        ByteParticle[] _particles;
        StreamPhase _streamPhase = StreamPhase.Idle;
        double _streamT0, _releaseT0;
        // Moment the last byte lands in the hand: the suction loop is cut there instead of running
        // for as long as the pinch is held.
        double _streamEndAt = double.MaxValue;
        Vector3 _releaseOrigin, _releaseFwd = Vector3.forward;
        Vector3 _pullVel;
        bool _pullDissolveDone;
        float _directExtractDur;

        // Shared low-multiplier hash matching PanelGlitch.shader byteHash() across CPU & mobile GPU.
        static float ByteHash(float a, float b)
        {
            float s = Mathf.Sin(a * 1.37f + b * 2.91f) * 19.73f;
            return s - Mathf.Floor(s);
        }

        static float BlockThreshold(int bx, int by, float dir, float seed, out float blkN)
        {
            float sweep = dir > 0f ? (1f - (bx + 0.5f) / MacroCols) : ((bx + 0.5f) / MacroCols);
            float rowN = ByteHash(by, seed);
            blkN = ByteHash(bx + seed * 0.7f, by + 7.13f);
            return Mathf.Clamp01(sweep * 0.54f + rowN * 0.24f + blkN * 0.22f) * 0.82f;
        }

        void Awake()
        {
            _jitterSeed = UnityEngine.Random.value * 100f;
            var rnd = new System.Random(20261010);
            _particles = new ByteParticle[ParticleCount];
            int idx = 0;
            for (int r = 0; r < GridRows; r++)
            {
                for (int c = 0; c < GridCols; c++)
                {
                    float u = (c + 0.5f) / GridCols;
                    float v = (r + 0.5f) / GridRows;
                    // Fibonacci sphere direction for balanced 3D orbital cluster between fingertips.
                    float fi = idx + 0.5f;
                    float z = 1f - 2f * (fi / ParticleCount);
                    float rad = Mathf.Sqrt(Mathf.Max(0f, 1f - z * z));
                    float theta = fi * 2.39996323f;
                    var dir = new Vector3(rad * Mathf.Cos(theta), z, rad * Mathf.Sin(theta));
                    float j = (float)rnd.NextDouble();
                    _particles[idx] = new ByteParticle
                    {
                        u = u,
                        v = v,
                        bx = Mathf.Clamp((int)(u * MacroCols), 0, MacroCols - 1),
                        by = Mathf.Clamp((int)(v * MacroRows), 0, MacroRows - 1),
                        flightDur = 0.34f + j * 0.24f,
                        size = 0.0021f + (float)rnd.NextDouble() * 0.0012f,
                        jitter = j,
                        orbitPhase = (float)rnd.NextDouble() * Mathf.PI * 2f,
                        orbitSpeed = 1.9f + (float)rnd.NextDouble() * 2.4f,
                        holdRadius = 0.014f + Mathf.Pow((float)rnd.NextDouble(), 0.72f) * 0.032f,
                        holdDir = dir,
                        baseCol = j > 0.5f ? PanelWidgets.Yellow : PanelWidgets.Cyan
                    };
                    idx++;
                }
            }
        }

        Vector3 PanelToWorld(float dx, float dy, float z)
        {
            var lp = new Vector3((dx - PW * 0.5f) * UnitsPerPx, (PH * 0.5f - dy) * UnitsPerPx, z);
            return transform.TransformPoint(lp);
        }

        static uint Pack(Color c)
        {
            return (uint)Mathf.Clamp(c.r * 255f, 0f, 255f)
                 | ((uint)Mathf.Clamp(c.g * 255f, 0f, 255f) << 8)
                 | ((uint)Mathf.Clamp(c.b * 255f, 0f, 255f) << 16);
        }

        static Vector3 CubicBezier(Vector3 p0, Vector3 p1, Vector3 p2, Vector3 p3, float t)
        {
            float omt = 1f - t;
            float omt2 = omt * omt;
            float t2 = t * t;
            return p0 * (omt2 * omt) + p1 * (3f * omt2 * t) + p2 * (3f * omt * t2) + p3 * (t2 * t);
        }

        /// <summary>Updates the active integrating photo-bytes so they land on real 3D geometry of the
        /// emerging scene instead of a generic cone.</summary>
        public void SetIntegrationTargets(IList<Vec3> samples, Matrix4x4 settledMatrix,
                                          Vector3 eyePos, Vector3 eyeFwd, Vector3 eyeRight, Vector3 eyeUp)
        {
            if (_particles == null || samples == null || samples.Count == 0) return;
            const int BX = 8, BY = 6;
            const int Buckets = BX * BY;
            var bucketPos = new Vector3[Buckets];
            var bucketCount = new int[Buckets];

            // Map near/mid-field scene points into camera-aligned (u, v) buckets so sky bytes fly up
            // and foreground/ground bytes fly straight into matching surfaces of the emerging scene.
            int step = Mathf.Max(1, samples.Count / 512);
            Vector3 fallbackAvg = Vector3.zero;
            int fallbackN = 0;
            for (int i = 0; i < samples.Count; i += step)
            {
                var sp = samples[i];
                Vector3 w = settledMatrix.MultiplyPoint3x4(new Vector3(sp.X, sp.Y, sp.Z));
                Vector3 d = w - eyePos;
                float fwdD = Vector3.Dot(d, eyeFwd);
                if (fwdD < 0.35f || fwdD > 6.5f) continue;
                float rx = Vector3.Dot(d, eyeRight) / fwdD;
                float ry = Vector3.Dot(d, eyeUp) / fwdD;
                float su = Mathf.Clamp01(rx * 0.55f + 0.5f);
                float sv = Mathf.Clamp01(0.5f - ry * 0.65f);
                int ix = Mathf.Clamp((int)(su * BX), 0, BX - 1);
                int iy = Mathf.Clamp((int)(sv * BY), 0, BY - 1);
                int bi = iy * BX + ix;
                // Pull extreme distant points closer along the ray so particles stay legible in flight.
                if (fwdD > 4.2f) w = eyePos + d * (4.2f / fwdD);
                bucketPos[bi] += w;
                bucketCount[bi]++;
                fallbackAvg += w;
                fallbackN++;
            }
            if (fallbackN == 0) return;
            fallbackAvg /= fallbackN;
            for (int b = 0; b < Buckets; b++)
                if (bucketCount[b] > 0) bucketPos[b] /= bucketCount[b];

            bool inFlight = _streamPhase == StreamPhase.Integrating && (Time.timeAsDouble - _releaseT0) > 0.04;
            for (int i = 0; i < _particles.Length; i++)
            {
                ref var p = ref _particles[i];
                int ix = Mathf.Clamp((int)(p.u * BX), 0, BX - 1);
                int iy = Mathf.Clamp((int)(p.v * BY), 0, BY - 1);
                int bi = iy * BX + ix;
                Vector3 dst;
                if (bucketCount[bi] > 0)
                {
                    dst = bucketPos[bi];
                }
                else
                {
                    // Blend toward nearest populated bucket or scene average with photo-mapped spread.
                    Vector3 spread = eyeRight * ((p.u - 0.5f) * 1.4f) + eyeUp * ((0.5f - p.v) * 1.0f);
                    dst = fallbackAvg + spread;
                }
                // Add fine 3D micro-variation so bytes distribute organically across the scene volume.
                dst += p.holdDir * (0.14f + 0.22f * p.jitter);
                p.sceneTarget = dst;
                if (!inFlight)
                {
                    Vector3 mid = Vector3.Lerp(p.releasePos, dst, 0.36f);
                    Vector3 radial = eyeRight * ((p.u - 0.5f) * 0.38f) + eyeUp * ((0.5f - p.v) * 0.28f);
                    p.releaseCtrl = mid + _releaseFwd * (0.28f + 0.22f * p.jitter) + radial;
                }
            }
        }

        /// <summary>Adds the extraction stream to the app's particle list for this frame.</summary>
        public void AppendGlows(List<Glow> glows, double now)
        {
            if (glows == null || _particles == null || _streamPhase == StreamPhase.Idle) return;

            Vector3 p00 = PanelToWorld(770f, 154f, -0.008f);
            Vector3 p10 = PanelToWorld(1158f, 154f, -0.008f);
            Vector3 p01 = PanelToWorld(770f, 450f, -0.008f);
            Vector3 p11 = PanelToWorld(1158f, 450f, -0.008f);
            Vector3 panelOut = -transform.forward;
            Vector3 panelRight = transform.right;

            if (_streamPhase == StreamPhase.Pulling)
            {
                float age = (float)(now - _streamT0);
                float tick = Mathf.Floor((float)now * 24f);

                bool dualHeld = _holdRight && _holdLeft;
                bool hasTwoClouds = (dualHeld && _splitAmount > 0.005f) || _ghostActive;
                Vector3 centerR, centerL, velR, velL;
                float radiusScaleR = 1f, radiusScaleL = 1f;
                float activeSplit = 0f;

                if (dualHeld)
                {
                    Vector3 mid = (_rightPos + _leftPos) * 0.5f;
                    centerR = Vector3.Lerp(mid, _rightPos, _splitAmount);
                    centerL = Vector3.Lerp(mid, _leftPos, _splitAmount);
                    velR = Vector3.Lerp(_pullVel, _rightVel, _splitAmount);
                    velL = Vector3.Lerp(_pullVel, _leftVel, _splitAmount);
                    float subScale = Mathf.Lerp(1f, 0.80f, _splitAmount);
                    radiusScaleR = subScale;
                    radiusScaleL = subScale;
                    activeSplit = _splitAmount;
                }
                else if (_ghostActive)
                {
                    Vector3 surviveCenter = (_holdRight ? _rightPos : _leftPos) + _surviveOffset;
                    Vector3 surviveVel = _holdRight ? _rightVel : _leftVel;
                    if (_ghostIsRight)
                    {
                        centerR = Vector3.Lerp(surviveCenter, _ghostPos, _ghostCenterWeight);
                        centerL = surviveCenter;
                        velR = _ghostVel;
                        velL = surviveVel;
                    }
                    else
                    {
                        centerL = Vector3.Lerp(surviveCenter, _ghostPos, _ghostCenterWeight);
                        centerR = surviveCenter;
                        velL = _ghostVel;
                        velR = surviveVel;
                    }
                    float sepNow = Vector3.Distance(centerR, centerL);
                    float ghostSplit = Mathf.Clamp01(sepNow / 0.16f) * _ghostCenterWeight;
                    radiusScaleR = Mathf.Lerp(1f, 0.80f, ghostSplit);
                    radiusScaleL = Mathf.Lerp(1f, 0.80f, ghostSplit);
                    activeSplit = ghostSplit;
                }
                else
                {
                    Vector3 singleCenter = (_holdRight ? _rightPos : _leftPos) + _surviveOffset;
                    centerR = singleCenter;
                    centerL = singleCenter;
                    velR = _pullVel;
                    velL = _pullVel;
                }

                Vector3 span = centerL - centerR;
                float spanDist = span.magnitude;
                Vector3 spanDir = spanDist > 1e-4f ? span / spanDist : Vector3.right;
                Vector3 refUp = Mathf.Abs(Vector3.Dot(spanDir, Vector3.up)) > 0.92f ? Vector3.forward : Vector3.up;
                Vector3 spanSideA = Vector3.Cross(spanDir, refUp).normalized;
                Vector3 spanSideB = Vector3.Cross(spanDir, spanSideA).normalized;
                float impactWave = _mergeImpact > 0f
                    ? _mergeImpact * Mathf.Sin((1f - _mergeImpact) * Mathf.PI * 2.5f)
                    : 0f;

                for (int i = 0; i < _particles.Length; i++)
                {
                    ref var d = ref _particles[i];
                    Vector3 panelPos = Vector3.Lerp(Vector3.Lerp(p00, p10, d.u),
                                                    Vector3.Lerp(p01, p11, d.u), d.v);
                    float tRel = age - d.departTime;

                    // Pre-fracture: stay parked at panel coordinates (ready if user releases early).
                    if (tRel < -0.075f)
                    {
                        d.currentPos = panelPos;
                        d.hadPos = true;
                        continue;
                    }

                    // Orbital slot around live pinch point so particles swirl tactilely between fingers.
                    float ang = d.orbitPhase + age * d.orbitSpeed;
                    float ca = Mathf.Cos(ang), sa = Mathf.Sin(ang);
                    Vector3 odir = new Vector3(
                        d.holdDir.x * ca - d.holdDir.z * sa,
                        d.holdDir.y * 0.85f + Mathf.Sin(ang * 0.7f + d.jitter * 6.28f) * 0.15f,
                        d.holdDir.x * sa + d.holdDir.z * ca);
                    float breathe = 0.88f + 0.16f * Mathf.Sin(age * 4.5f + d.orbitPhase) + impactWave * 0.24f;
                    Vector3 holdPos;
                    float bridgeGlow = 0f;
                    if (!hasTwoClouds)
                    {
                        holdPos = centerR + odir * (d.holdRadius * breathe) - velR * (0.025f * d.jitter);
                    }
                    else if (d.splitGroup == 2)
                    {
                        // Boundary bytes shuttle across the magnetic bridge between both clouds.
                        float bridgeBlend = Mathf.SmoothStep(0f, 1f, activeSplit);
                        Vector3 orbPos = Vector3.Lerp(centerR, centerL, 0.5f) + odir * (d.holdRadius * breathe);
                        float dirSign = _ghostActive ? (_ghostIsRight ? 1f : -1f) : d.bridgeDir;
                        float speedMul = _ghostActive ? 1.85f : 1f;
                        float rawT = d.bridgePhase + age * (0.72f + 0.55f * d.jitter) * speedMul * dirSign;
                        float bt = rawT - Mathf.Floor(rawT);
                        float arch = Mathf.Sin(bt * Mathf.PI);
                        float spiralAng = bt * 9.5f + d.orbitPhase + age * 3.8f * dirSign;
                        float tubeR = (0.005f + 0.017f * d.jitter) * arch * Mathf.Clamp01(0.45f + spanDist * 0.65f);
                        Vector3 bridgePos = Vector3.Lerp(centerR, centerL, bt)
                                          + (spanSideA * Mathf.Cos(spiralAng) + spanSideB * Mathf.Sin(spiralAng)) * tubeR;
                        holdPos = Vector3.Lerp(orbPos, bridgePos, bridgeBlend);
                        bridgeGlow = bridgeBlend * (0.35f + 0.40f * arch);
                    }
                    else
                    {
                        bool isRightCloud = d.splitGroup == 0;
                        Vector3 cAnchor = isRightCloud ? centerR : centerL;
                        Vector3 cVel = isRightCloud ? velR : velL;
                        float rScale = isRightCloud ? radiusScaleR : radiusScaleL;
                        bool isGhostCloud = _ghostActive && ((_ghostIsRight && isRightCloud) || (!_ghostIsRight && !isRightCloud));
                        if (isGhostCloud)
                        {
                            float spd = cVel.magnitude;
                            Vector3 stretchedDir = odir;
                            if (spd > 0.15f)
                            {
                                Vector3 vDir = cVel / spd;
                                float stretch = Mathf.Clamp(spd * 0.34f, 0f, 1.15f);
                                float along = Vector3.Dot(odir, vDir);
                                stretchedDir = odir + vDir * (along * stretch) - (odir - vDir * along) * (stretch * 0.22f);
                            }
                            float lag = (0.016f + 0.042f * d.jitter) * _ghostCenterWeight;
                            holdPos = cAnchor + stretchedDir * (d.holdRadius * rScale * breathe) - cVel * lag;
                        }
                        else
                        {
                            Vector3 toOther = isRightCloud ? spanDir : -spanDir;
                            float facing = Mathf.Max(0f, Vector3.Dot(odir, toOther));
                            float magBulge = facing * facing * activeSplit * Mathf.Min(0.028f, spanDist * 0.09f);
                            holdPos = cAnchor + odir * (d.holdRadius * rScale * breathe) + toOther * magBulge - cVel * (0.025f * d.jitter);
                        }
                    }

                    Vector3 pos;
                    float opacity, radius, softness, lift;
                    Color col = d.baseCol;

                    if (tRel < 0f)
                    {
                        // Phase 1a: cracking right on the panel glass into glowing digital bytes.
                        float f = (tRel + 0.075f) / 0.075f;
                        float gStep = (ByteHash(d.by + tick * 0.37f, d.bx) - 0.5f) * 0.010f * f;
                        pos = panelPos + panelOut * (0.002f + 0.012f * f * f) + panelRight * gStep;
                        Color neon = d.jitter > 0.58f ? PanelWidgets.Yellow : PanelWidgets.Cyan;
                        col = Color.Lerp(col, neon, 0.45f * f);
                        opacity = 0.96f * Mathf.Clamp01(f * 1.4f);
                        radius = d.size * (0.95f + 0.25f * f);
                        softness = -0.95f;
                        lift = 0.55f + 0.35f * f;
                    }
                    else if (tRel < d.flightDur)
                    {
                        // Phase 1b: byte-stream flight from the glass straight into the fingertips.
                        float u = tRel / d.flightDur;
                        float e = Mathf.Lerp(u * u, u * u * (3f - 2f * u), 0.65f);
                        Vector3 start = panelPos + panelOut * 0.014f;
                        Vector3 c1 = start + panelOut * (0.065f + 0.055f * d.jitter)
                                   + panelRight * ((d.u - 0.5f) * 0.05f);
                        Vector3 toStart = (start - holdPos);
                        Vector3 c2 = holdPos + toStart.normalized * Mathf.Min(0.08f, toStart.magnitude * 0.35f)
                                   + Vector3.up * ((0.5f - d.v) * 0.055f + 0.025f);
                        pos = CubicBezier(start, c1, c2, holdPos, e);

                        // Subtle mid-flight digital packet glint (keeps 85%+ true photo color).
                        float glint = Mathf.Max(0f, Mathf.Sin((u * 3.5f + d.jitter * 6.28f) * Mathf.PI)) * (d.jitter > 0.72f ? 0.42f : 0.12f);
                        Color neon = d.jitter > 0.55f ? PanelWidgets.Cyan : PanelWidgets.Yellow;
                        col = Color.Lerp(col, neon, glint * (1f - 0.4f * u));
                        opacity = 0.94f;
                        radius = d.size * Mathf.Lerp(1.08f, 0.78f, e);
                        softness = Mathf.Lerp(-0.92f, -0.52f, e);
                        lift = 0.35f + glint * 0.55f;
                    }
                    else
                    {
                        // Phase 1c: held alive in the pinch as a swirling cyber-byte engram.
                        float held = tRel - d.flightDur;
                        float glitchPulse = ByteHash(i * 0.13f, tick) > 0.965f ? 1f : 0f;
                        Vector3 gOff = glitchPulse > 0f ? panelRight * ((d.jitter - 0.5f) * 0.018f) : Vector3.zero;
                        pos = holdPos + gOff;
                        float pulse = 0.5f + 0.5f * Mathf.Sin(held * 7.5f + d.orbitPhase);
                        Color neon = d.jitter > 0.55f ? PanelWidgets.Cyan : PanelWidgets.Yellow;
                        float energyTint = Mathf.Clamp01(glitchPulse * 0.65f + pulse * 0.12f + bridgeGlow * 0.45f + _mergeImpact * 0.35f);
                        col = Color.Lerp(col, neon, energyTint);
                        opacity = 0.90f;
                        radius = d.size * (0.74f + 0.14f * pulse + _mergeImpact * 0.18f);
                        softness = -0.48f;
                        lift = 0.35f + glitchPulse * 0.65f + bridgeGlow * 0.45f + _mergeImpact * 0.45f;
                    }

                    d.currentPos = pos;
                    d.hadPos = true;
                    glows.Add(new Glow
                    {
                        Center = new Vec3(pos.x, pos.y, pos.z),
                        Opacity = opacity,
                        Radius = radius,
                        Color = Pack(col),
                        Softness = softness,
                        Lift = lift
                    });
                }

                if (hasTwoClouds && spanDist > 0.045f)
                {
                    AppendConnectionGlows(glows, centerR, centerL, spanSideA, spanSideB, spanDist, activeSplit, age);
                }
            }
            else if (_streamPhase == StreamPhase.Integrating)
            {
                float age = (float)(now - _releaseT0);
                int alive = 0;
                for (int i = 0; i < _particles.Length; i++)
                {
                    ref var d = ref _particles[i];
                    float tRel = age - d.releaseDelay;
                    if (tRel < 0f)
                    {
                        alive++;
                        if (!d.fromPanel)
                        {
                            // Already held in the hand: stay visibly glowing right at releasePos until launch tick.
                            float charge = 1f - Mathf.Clamp01(-tRel / 0.14f);
                            Color cHold = Color.Lerp(d.baseCol, d.jitter > 0.55f ? PanelWidgets.Yellow : PanelWidgets.Cyan, 0.25f * charge);
                            glows.Add(new Glow
                            {
                                Center = new Vec3(d.releasePos.x, d.releasePos.y, d.releasePos.z),
                                Opacity = 0.92f,
                                Radius = d.size * (0.82f + 0.18f * charge),
                                Color = Pack(cHold),
                                Softness = -0.52f,
                                Lift = 0.45f + 0.30f * charge
                            });
                        }
                        else if (tRel >= -0.06f)
                        {
                            float f = (tRel + 0.06f) / 0.06f;
                            Vector3 pos = d.releasePos + panelOut * (0.012f * f);
                            Color col = Color.Lerp(d.baseCol, PanelWidgets.Cyan, 0.42f * f);
                            glows.Add(new Glow
                            {
                                Center = new Vec3(pos.x, pos.y, pos.z),
                                Opacity = 0.94f * f,
                                Radius = d.size * (0.95f + 0.15f * f),
                                Color = Pack(col),
                                Softness = -0.92f,
                                Lift = 0.55f
                            });
                        }
                        continue;
                    }
                    float u = tRel / d.releaseDur;
                    if (u >= 1f) continue;
                    alive++;

                    // Fast cyber-surge out of the open hand, decelerating as bytes lock into the scene.
                    float e = 1f - Mathf.Pow(1f - u, 2.35f);
                    Vector3 a = Vector3.Lerp(d.releasePos, d.releaseCtrl, e);
                    Vector3 b = Vector3.Lerp(d.releaseCtrl, d.sceneTarget, e);
                    Vector3 pos2 = Vector3.Lerp(a, b, e);

                    // Shift from vivid photo-bytes -> electric cyan/yellow compile flash -> soft splat integration.
                    float compileFlash = Mathf.Sin(Mathf.Clamp01((u - 0.52f) / 0.42f) * Mathf.PI);
                    compileFlash = compileFlash * compileFlash;
                    Color neon = d.jitter > 0.60f ? PanelWidgets.Yellow : PanelWidgets.Cyan;
                    Color col2 = Color.Lerp(d.baseCol, neon, compileFlash * 0.72f);

                    float fadeOut = 1f - Mathf.SmoothStep(0.76f, 1.0f, u);
                    float sizeCurve = Mathf.Lerp(0.88f, 1.45f, Mathf.Sin(u * Mathf.PI * 0.75f)) * (1f + compileFlash * 0.35f);
                    // Morph from crisp digital byte (-0.65) to soft Gaussian splat (+0.38) on integration.
                    float softness2 = Mathf.Lerp(-0.65f, 0.38f, Mathf.SmoothStep(0.35f, 0.88f, u));

                    d.currentPos = pos2;
                    glows.Add(new Glow
                    {
                        Center = new Vec3(pos2.x, pos2.y, pos2.z),
                        Opacity = (0.94f + 0.06f * compileFlash) * fadeOut,
                        Radius = d.size * sizeCurve,
                        Color = Pack(col2),
                        Softness = softness2,
                        Lift = 0.32f + compileFlash * 0.85f
                    });
                }
                if (alive == 0 && age > 0.25f) _streamPhase = StreamPhase.Idle;
            }
        }

        /// <summary>Draws the visible cyber-magnetic tether between the two split clouds (or reeling a
        /// released cloud back into the surviving hand).</summary>
        void AppendConnectionGlows(List<Glow> glows, Vector3 centerR, Vector3 centerL,
                                   Vector3 sideA, Vector3 sideB,
                                   float spanDist, float activeSplit, float age)
        {
            float connStrength = _ghostActive
                ? Mathf.SmoothStep(0.035f, 0.12f, spanDist) * _ghostCenterWeight
                : Mathf.SmoothStep(0.055f, 0.145f, spanDist) * Mathf.Clamp01(activeSplit * 1.35f);
            if (connStrength <= 0.01f) return;

            float tension = Mathf.Clamp01((spanDist - 0.12f) / 0.55f);
            // 1) Continuous luminous core filament with magnetic flares where it enters each cloud.
            int coreNodes = Mathf.Clamp(Mathf.CeilToInt(spanDist / 0.0065f), 28, 120);
            for (int i = 0; i < coreNodes; i++)
            {
                float t = Mathf.Lerp(0.04f, 0.96f, (i + 0.5f) / coreNodes);
                float env = Mathf.Sin(t * Mathf.PI);
                float waveAmp = (0.0032f + 0.0050f * Mathf.Clamp01(spanDist * 1.4f)) * env * (_ghostActive ? 1.55f : 1.0f);
                float waveA = Mathf.Sin(t * 7.5f - age * 9.0f) * waveAmp;
                float waveB = Mathf.Cos(t * 5.2f + age * 7.2f) * waveAmp * 0.7f;
                Vector3 p = Vector3.Lerp(centerR, centerL, t) + sideA * waveA + sideB * waveB;

                float endFlare = 1f + 0.95f * Mathf.Pow(1f - env, 2.5f);
                float pulse = 0.84f + 0.16f * Mathf.Sin(t * 14f - age * 12f);
                Color coreCol = Color.Lerp(PanelWidgets.Cyan, Color.white, (0.32f + 0.38f * env) * connStrength);
                if (_ghostActive) coreCol = Color.Lerp(coreCol, PanelWidgets.Yellow, 0.30f);

                glows.Add(new Glow
                {
                    Center = new Vec3(p.x, p.y, p.z),
                    Opacity = (0.58f + 0.24f * env) * connStrength,
                    Radius = (0.0040f * endFlare + 0.0014f * pulse) * Mathf.Lerp(0.72f, 1.0f, connStrength) * Mathf.Lerp(1.0f, 0.84f, tension),
                    Color = Pack(coreCol),
                    Softness = 0.58f,
                    Lift = 0.75f + 0.25f * pulse
                });
            }

            // 2) Two counter-rotating braided field strands that tighten under elastic tension.
            int strandNodes = Mathf.Clamp(Mathf.CeilToInt(spanDist / 0.011f), 20, 72);
            float turns = Mathf.Clamp(1.8f + spanDist * 5.5f, 2.0f, 5.5f);
            float helixMaxR = Mathf.Clamp(0.010f + spanDist * 0.030f, 0.012f, 0.028f) * Mathf.Lerp(1.0f, 0.62f, tension);
            for (int s = 0; s < 2; s++)
            {
                float dir = s == 0 ? 1f : -1f;
                Color strandCol = s == 0 ? PanelWidgets.Cyan : PanelWidgets.Yellow;
                for (int i = 0; i < strandNodes; i++)
                {
                    float t = Mathf.Lerp(0.03f, 0.97f, (i + 0.5f) / strandNodes);
                    float env = Mathf.Sin(t * Mathf.PI);
                    float ang = t * turns * Mathf.PI * 2f + age * (5.2f + 2.4f * tension) * dir + s * Mathf.PI;
                    float r = helixMaxR * env;
                    Vector3 p = Vector3.Lerp(centerR, centerL, t) + (sideA * Mathf.Cos(ang) + sideB * Mathf.Sin(ang)) * r;
                    glows.Add(new Glow
                    {
                        Center = new Vec3(p.x, p.y, p.z),
                        Opacity = (0.48f + 0.28f * env) * connStrength,
                        Radius = (0.0025f + 0.0012f * env) * connStrength,
                        Color = Pack(strandCol),
                        Softness = 0.36f,
                        Lift = 0.85f
                    });
                }
            }

            // 3) Crisp digital-byte packets streaming along the connection (uni-directional suction during merge).
            const int PacketCount = 20;
            for (int i = 0; i < PacketCount; i++)
            {
                float dir = _ghostActive ? (_ghostIsRight ? 1f : -1f) : ((i & 1) == 0 ? 1f : -1f);
                float spd = (_ghostActive ? 2.6f : 1.35f) + (i % 5) * 0.22f;
                float raw = (i / (float)PacketCount) + age * spd * dir;
                float t = raw - Mathf.Floor(raw);
                float env = Mathf.Sin(t * Mathf.PI);
                float ang = t * turns * Mathf.PI * 2f + i * 1.1f + age * 6.5f * dir;
                float r = helixMaxR * 0.55f * env;
                Vector3 p = Vector3.Lerp(centerR, centerL, t) + (sideA * Mathf.Cos(ang) + sideB * Mathf.Sin(ang)) * r;
                Color pktCol = (i % 3) == 0 ? Color.white : ((i & 1) == 0 ? PanelWidgets.Cyan : PanelWidgets.Yellow);
                glows.Add(new Glow
                {
                    Center = new Vec3(p.x, p.y, p.z),
                    Opacity = (0.88f + 0.12f * env) * connStrength,
                    Radius = (0.0036f + 0.0014f * env) * Mathf.Lerp(0.75f, 1.05f, connStrength),
                    Color = Pack(pktCol),
                    Softness = -0.82f,
                    Lift = 1.0f
                });
            }
        }

        public void Build(Transform head, Camera worldCam, IList<SceneEntry> scenes, string libraryRoot, HandInput hands,
                          Shader panelShader = null, Shader shardShader = null, SoundEngine sound = null)
        {
            _head = head;
            _worldCam = worldCam;
            _hands = hands;
            _libraryRoot = libraryRoot ?? "";
            _shardShader = shardShader;
            _sound = sound;
            _fLatin = LoadFont("Fonts/Rajdhani-SemiBold", "Rajdhani");
            _fCyr = LoadFont("Fonts/PTSansNarrow-Bold", "PT Sans Narrow");
            _fMono = LoadFont("Fonts/ShareTechMono-Regular", "Share Tech Mono");

            BuildSurface(panelShader);
            BuildChrome();
            SetScenes(scenes);
            // The XR camera has no pose inside Awake, so placement waits for a live head pose in
            // Update: restoring a world-space position here put the plate wherever the previous
            // session had been, which can be outside the room entirely.
            _placed = false;
        }

        bool TryRestore(Transform head)
        {
            if (head == null || !PlayerPrefs.HasKey("panel.v3.lx")) return false;
            var local = new Vector3(PlayerPrefs.GetFloat("panel.v3.lx"), PlayerPrefs.GetFloat("panel.v3.ly"),
                                    PlayerPrefs.GetFloat("panel.v3.lz"));
            Vector3 world = head.TransformPoint(local);
            Vector3 off = world - head.position;
            off.y = 0f;
            if (off.magnitude > 1.8f) return false;               // drifted out of reach: spawn fresh
            if (Mathf.Abs(local.y) > 0.9f) return false;
            transform.position = world;
            if (PlayerPrefs.HasKey("panel.v3.qx"))
            {
                var rel = new Quaternion(PlayerPrefs.GetFloat("panel.v3.qx"), PlayerPrefs.GetFloat("panel.v3.qy"),
                                         PlayerPrefs.GetFloat("panel.v3.qz"), PlayerPrefs.GetFloat("panel.v3.qw"));
                transform.rotation = FlattenRoll(head.rotation * rel);
            }
            else
            {
                float yaw = PlayerPrefs.GetFloat("panel.v3.yaw", 0f);
                transform.rotation = Quaternion.Euler(0f, head.eulerAngles.y + yaw, 0f);
            }
            return true;
        }

        // ------------------------------------------------------------------ surface

        void BuildSurface(Shader panelShader)
        {
            _rt = new RenderTexture(PW, PH, 16, RenderTextureFormat.ARGB32);
            _rt.antiAliasing = 1;
            _rt.filterMode = FilterMode.Bilinear;
            _rt.Create();

            var camGo = new GameObject("PanelCamera");
            camGo.transform.SetParent(transform, false);
            camGo.transform.localPosition = new Vector3(0f, 0f, -1f);
            _uiCam = camGo.AddComponent<Camera>();
            _uiCam.orthographic = true;
            _uiCam.orthographicSize = PH * 0.5f;
            _uiCam.nearClipPlane = 0.01f;
            _uiCam.farClipPlane = 8f;
            _uiCam.clearFlags = CameraClearFlags.SolidColor;
            _uiCam.backgroundColor = new Color(0f, 0f, 0f, 0f);
            _uiCam.cullingMask = 1 << UiLayer;
            _uiCam.targetTexture = _rt;
            _uiCam.enabled = false;                 // rendered by hand, 30 Hz
            _uiCam.allowHDR = false;
            _uiCam.allowMSAA = false;

            var canvasGo = new GameObject("PanelCanvas", typeof(Canvas));
            canvasGo.layer = UiLayer;
            canvasGo.transform.SetParent(transform, false);
            _canvas = canvasGo.GetComponent<Canvas>();
            _canvas.renderMode = RenderMode.WorldSpace;
            _canvas.worldCamera = _uiCam;
            _canvas.sortingOrder = 0;
            var crt = (RectTransform)canvasGo.transform;
            crt.sizeDelta = new Vector2(PW, PH);
            crt.localScale = Vector3.one;
            crt.localPosition = Vector3.zero;

            _content = PanelWidgets.Rect(canvasGo.transform, "Plate", 0f, 0f, PW, PH);
            _content.anchorMin = _content.anchorMax = new Vector2(0f, 1f);

            // the quad the shader draws on: front (-Z) faces the viewer, so UVs read left-to-right
            var shader = panelShader != null ? panelShader : Shader.Find("PinchDrop/PanelGlitch");
            if (shader == null) shader = Resources.Load<Shader>("PanelGlitch");
            if (shader == null)
            {
                Debug.LogError("[panel] glitch shader missing: the panel would be invisible");
                return;
            }
            _mat = new Material(shader) { hideFlags = HideFlags.DontSave };
            _mat.SetTexture("_MainTex", _rt);
            _mat.SetFloat("_Burst", 0f);
            _mat.SetVector("_PreviewRect", new Vector4(770f / PW, (PH - 450f) / PH, 1158f / PW, (PH - 154f) / PH));
            _mat.SetFloat("_Dissolve", 0f);
            _unitQuad = QuadMesh(1f, 1f);

            _quad = new GameObject("PanelQuad");
            _quad.transform.SetParent(transform, false);
            _quad.layer = 0;
            var mf = _quad.AddComponent<MeshFilter>();
            mf.sharedMesh = QuadMesh(PW * UnitsPerPx, PH * UnitsPerPx);
            var mr = _quad.AddComponent<MeshRenderer>();
            mr.sharedMaterial = _mat;
            mr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            mr.receiveShadows = false;

            if (_worldCam != null) _worldCam.cullingMask &= ~(1 << UiLayer);
        }

        static Mesh QuadMesh(float w, float h)
        {
            var m = new Mesh { name = "PanelQuad" };
            float x = w * 0.5f, y = h * 0.5f;
            m.vertices = new[]
            {
                new Vector3(-x, -y, 0f), new Vector3(x, -y, 0f),
                new Vector3(-x, y, 0f), new Vector3(x, y, 0f)
            };
            m.uv = new[] { new Vector2(0f, 0f), new Vector2(1f, 0f), new Vector2(0f, 1f), new Vector2(1f, 1f) };
            m.triangles = new[] { 0, 2, 1, 2, 3, 1 };
            m.RecalculateBounds();
            return m;
        }

        static Font LoadFont(string resource, string osName)
        {
            var f = Resources.Load<Font>(resource);
            if (f != null) return f;
            f = Font.CreateDynamicFontFromOSFont(osName, 24);
            if (f != null) return f;
            f = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            if (f == null) f = Resources.GetBuiltinResource<Font>("Arial.ttf");
            Debug.LogWarning($"[panel] font {resource} missing, falling back");
            return f;
        }

        // ------------------------------------------------------------------ chrome

        void BuildChrome()
        {
            var P = _content;

            // plate
            var plate = PanelWidgets.Panel(P, "bg", 0f, 0f, PW, PH, PanelWidgets.Plate);
            plate.color = new Color32(0x07, 0x0A, 0x0C, 0xEE);

            // broken hairline frame
            var yl = PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.75f);
            PanelWidgets.Line(P, 0f, 1f, 300f, 1.5f, yl);
            PanelWidgets.Line(P, 392f, 1f, 468f, 1.5f, yl);
            PanelWidgets.Line(P, 1180f, 1f, 19f, 1.5f, yl);
            PanelWidgets.Line(P, 0f, PH - 1f, 210f, 1.5f, yl);
            PanelWidgets.Line(P, 300f, PH - 1f, 900f, 1.5f, PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.5f));
            PanelWidgets.Line(P, 1f, 0f, 1.5f, 300f, yl);
            PanelWidgets.Line(P, 1f, 380f, 1.5f, PH - 380f, yl);
            PanelWidgets.Line(P, PW - 2f, 34f, 1.5f, 386f, yl);
            PanelWidgets.Line(P, PW - 2f, 500f, 1.5f, 280f, yl);

            // header: solid block, black caps
            PanelWidgets.Panel(P, "header", 0f, 0f, 330f, 66f, PanelWidgets.Yellow);
            for (int i = 0; i < 4; i++)
                PanelWidgets.Line(P, 296f - i * 9f, 0f, 6f, 66f, new Color32(0x07, 0x09, 0x0A, 0xE0));
            PanelWidgets.Label(P, "title", PanelWidgets.Track("SCENE ARCHIVE"), 22, new Color32(0x07, 0x09, 0x0A, 0xFF),
                               _fLatin, TextAnchor.MiddleLeft, 52f, 0f, 250f, 66f);
            PanelWidgets.Label(P, "arc", "ARC-07", 13, PanelWidgets.WithAlpha(PanelWidgets.White, 0.42f),
                               _fMono, TextAnchor.MiddleLeft, 348f, 0f, 90f, 66f);
            PanelWidgets.Panel(P, "dot", 452f, 26f, 6f, 6f, PanelWidgets.Cyan);
            PanelWidgets.Label(P, "link", PanelWidgets.Track("OPTIC LINK"), 11, PanelWidgets.Grey,
                               _fLatin, TextAnchor.MiddleLeft, 462f, 0f, 90f, 66f);
            PanelWidgets.Label(P, "linkv", PanelWidgets.Track("STABLE"), 11, PanelWidgets.Cyan,
                               _fLatin, TextAnchor.MiddleLeft, 528f, 0f, 90f, 66f);
            PanelWidgets.Label(P, "mk", "PINCHDROP MK.IV", 13, PanelWidgets.WithAlpha(PanelWidgets.White, 0.72f),
                               _fLatin, TextAnchor.MiddleLeft, 462f, 14f, 200f, 66f);
            _diag = PanelWidgets.Label(P, "diag", "", 11, PanelWidgets.Grey2, _fMono,
                                       TextAnchor.MiddleLeft, 18f, PH - 30f, 860f, 18f);

            // purge: kill the live scene and take it out of the room. Sits in the detail column
            // directly under the extract box - the footer line and telemetry leave no clean strip.
            PanelWidgets.Line(P, 770f, 676f, 388f, 1.5f, PanelWidgets.WithAlpha(PanelWidgets.Red, 0.55f));
            _purgeBox = PanelWidgets.Panel(P, "purgebg", 770f, 678f, 388f, 32f,
                                           new Color32(0x1A, 0x04, 0x06, 0xD8));
            _purgeLabel = PanelWidgets.Label(P, "purget", PanelWidgets.Track("PURGE SCENE"), 15,
                                             PanelWidgets.Red, _fLatin, TextAnchor.MiddleCenter,
                                             770f, 678f, 388f, 32f);

            _clock = PanelWidgets.Label(P, "clock", "02:14", 20, PanelWidgets.White, _fMono,
                                        TextAnchor.MiddleRight, PW - 200f, 0f, 170f, 52f);
            PanelWidgets.Label(P, "date", DateTime.Now.ToString("dd.MM.yyyy", CultureInfo.InvariantCulture), 11, PanelWidgets.Grey, _fMono,
                               TextAnchor.MiddleRight, PW - 200f, 30f, 170f, 30f);

            // tabs
            PanelWidgets.Panel(P, "tabhi", 18f, 74f, 168f, 30f, PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.10f));
            PanelWidgets.Line(P, 18f, 74f, 3f, 30f, PanelWidgets.Yellow);
            PanelWidgets.Label(P, "tab1", PanelWidgets.Track("ARCHIVE"), 15, PanelWidgets.Yellow, _fLatin,
                               TextAnchor.MiddleLeft, 30f, 74f, 110f, 30f);
            _tabCount = PanelWidgets.Label(P, "tabc", "00", 12, PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.55f),
                                           _fMono, TextAnchor.MiddleLeft, 146f, 74f, 40f, 30f);
            PanelWidgets.Label(P, "tab2", PanelWidgets.Track("BUILDING"), 15, PanelWidgets.Grey2, _fLatin,
                               TextAnchor.MiddleLeft, 216f, 74f, 130f, 30f);
            PanelWidgets.Label(P, "tab3", PanelWidgets.Track("SOURCE"), 15, PanelWidgets.Grey2, _fLatin,
                               TextAnchor.MiddleLeft, 360f, 74f, 110f, 30f);
            PanelWidgets.Label(P, "sort", PanelWidgets.Track("SORT") + "  NEWEST", 12,
                               PanelWidgets.White, _fLatin, TextAnchor.MiddleRight, PW - 210f, 74f, 180f, 30f);
            PanelWidgets.Line(P, 26f, 112f, PW - 52f, 1f, PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.22f));

            // detail column skeleton
            PanelWidgets.Line(P, 754f, 120f, 420f, 1f, PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.18f));
            PanelWidgets.Label(P, "sel", PanelWidgets.Track("SELECTED") + "  / 01", 11, PanelWidgets.Grey2,
                               _fLatin, TextAnchor.MiddleLeft, 770f, 122f, 220f, 24f);
            _preview = PanelWidgets.Photo(P, "preview", 770f, 154f, 388f, 296f);
            _previewEmpty = PanelWidgets.Rect(P, "previewEmpty", 770f, 154f, 388f, 296f);
            PanelWidgets.Line(_previewEmpty, 14f, 14f, 360f, 1f, PanelWidgets.WithAlpha(PanelWidgets.Red, 0.5f));
            PanelWidgets.Line(_previewEmpty, 14f, 309f, 360f, 1f, PanelWidgets.WithAlpha(PanelWidgets.Red, 0.5f));
            PanelWidgets.Label(_previewEmpty, "ex", PanelWidgets.Track("EXTRACTED"), 13, PanelWidgets.Red,
                               _fLatin, TextAnchor.MiddleCenter, 0f, 120f, 388f, 24f);
            PanelWidgets.Label(_previewEmpty, "live", "LIVE IN ROOM · 0.86 m", 11,
                               PanelWidgets.WithAlpha(PanelWidgets.White, 0.45f), _fMono,
                               TextAnchor.MiddleCenter, 0f, 148f, 388f, 20f);
            _previewEmpty.gameObject.SetActive(false);
            PanelWidgets.Brackets(P, 766f, 150f, 396f, 304f, 16f, 1.5f, PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.75f));

            _detailTitle = PanelWidgets.Label(P, "dtitle", "", 25, PanelWidgets.White, _fCyr,
                                              TextAnchor.MiddleLeft, 770f, 462f, 388f, 32f);
            _detailEn = PanelWidgets.Label(P, "den", "", 11, PanelWidgets.WithAlpha(PanelWidgets.White, 0.45f),
                                           _fLatin, TextAnchor.MiddleLeft, 770f, 494f, 388f, 20f);

            _detailSplats = Stat(P, 770f, 528f, "SPLATS", out _);
            _detailSize = Stat(P, 966f, 528f, "SIZE", out _);
            _detailDepth = Stat(P, 770f, 574f, "DEPTH σ", out _);
            _detailChunks = Stat(P, 966f, 574f, "CHUNKS", out _);
            PanelWidgets.Line(P, 770f, 560f, 388f, 1f, PanelWidgets.WithAlpha(PanelWidgets.White, 0.08f));
            PanelWidgets.Line(P, 770f, 606f, 388f, 1f, PanelWidgets.WithAlpha(PanelWidgets.White, 0.08f));

            _actionBox = PanelWidgets.Panel(P, "action", 770f, 622f, 388f, 46f,
                                            PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.10f));
            PanelWidgets.Line(P, 770f, 622f, 388f, 1.5f, PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.85f));
            PanelWidgets.Line(P, 770f, 667f, 388f, 1.5f, PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.85f));
            _actionLabel = PanelWidgets.Label(P, "actionLabel", PanelWidgets.Track("PINCH TO EXTRACT"), 15,
                                              PanelWidgets.Yellow, _fLatin, TextAnchor.MiddleCenter,
                                              770f, 622f, 388f, 46f);

            // footer
            PanelWidgets.Line(P, 26f, 712f, PW - 52f, 1f, PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.22f));
            PanelWidgets.Label(P, "grab", PanelWidgets.Track("GRAB"), 11, PanelWidgets.Yellow, _fLatin,
                               TextAnchor.MiddleLeft, 28f, 730f, 60f, 20f);
            PanelWidgets.Label(P, "drag", PanelWidgets.Track("DRAG TO REPOSITION"), 11, PanelWidgets.Grey,
                               _fLatin, TextAnchor.MiddleLeft, 104f, 730f, 260f, 20f);
            PanelWidgets.Label(P, "tele", "72 FPS  ·  LINK 96%  ·  CORE 41°C", 11,
                               PanelWidgets.WithAlpha(PanelWidgets.White, 0.42f), _fMono,
                               TextAnchor.MiddleRight, PW - 320f, 730f, 294f, 20f);
        }

        Text Stat(Transform P, float x, float y, string label, out Text value)
        {
            PanelWidgets.Label(P, "lbl", PanelWidgets.Track(label), 10, PanelWidgets.Grey2, _fLatin,
                               TextAnchor.MiddleLeft, x, y, 190f, 16f);
            value = PanelWidgets.Label(P, "val", "—", 17, PanelWidgets.White, _fMono,
                                       TextAnchor.MiddleLeft, x, y + 16f, 190f, 24f);
            return value;
        }

        // ------------------------------------------------------------------ rows

        void BuildRows()
        {
            for (int i = 0; i < _rows.Count; i++) Destroy(_rows[i].Root.gameObject);
            _rows.Clear();
            for (int i = 0; i < 7; i++)
            {
                var r = new Row();
                r.Root = PanelWidgets.Rect(_content, "row" + i, 26f, 120f + i * 78f, 700f, 78f);
                r.Hi = PanelWidgets.Panel(r.Root, "hi", 0f, 0f, 700f, 76f,
                                          PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.055f));
                r.Bar = PanelWidgets.Panel(r.Root, "bar", 0f, 0f, 3f, 76f, PanelWidgets.Yellow);
                r.ThumbBg = PanelWidgets.Panel(r.Root, "bg", 14f, 8f, 104f, 60f, new Color32(0x08, 0x0D, 0x0F, 0xFF));
                PanelWidgets.Line(r.Root, 14f, 68f, 104f, 1f, PanelWidgets.WithAlpha(PanelWidgets.Yellow, 0.35f));
                r.Thumb = PanelWidgets.Photo(r.Root, "thumb", 14f, 8f, 104f, 60f);
                r.Title = PanelWidgets.Label(r.Root, "t", "", 19, PanelWidgets.White, _fCyr,
                                             TextAnchor.MiddleLeft, 132f, 8f, 380f, 30f);
                r.En = PanelWidgets.Label(r.Root, "en", "", 11, PanelWidgets.Grey2, _fLatin,
                                          TextAnchor.MiddleLeft, 132f, 34f, 380f, 20f);
                r.Meta = PanelWidgets.Label(r.Root, "m", "", 12, PanelWidgets.WithAlpha(PanelWidgets.White, 0.55f),
                                            _fMono, TextAnchor.MiddleRight, 420f, 8f, 266f, 22f);
                r.State = PanelWidgets.Label(r.Root, "s", "READY", 9, PanelWidgets.WithAlpha(PanelWidgets.Cyan, 0.75f),
                                             _fLatin, TextAnchor.MiddleRight, 520f, 40f, 166f, 18f);
                r.Pct = PanelWidgets.Label(r.Root, "pct", "", 18, PanelWidgets.Cyan, _fMono,
                                           TextAnchor.MiddleRight, 520f, 8f, 166f, 22f);
                r.ProgBar = PanelWidgets.Rect(r.Root, "prog", 132f, 56f, 232f, 6f);
                r.ProgFill = PanelWidgets.Rect(r.ProgBar, "fill", 0f, 0f, 0f, 6f);
                PanelWidgets.Panel(r.ProgFill, "c", 0f, 0f, 10f, 6f, PanelWidgets.Cyan);
                r.Pct.gameObject.SetActive(false);
                r.ProgBar.gameObject.SetActive(false);
                PanelWidgets.Line(r.Root, 14f, 77f, 686f, 1f, PanelWidgets.WithAlpha(PanelWidgets.White, 0.09f));
                _rows.Add(r);
            }
        }

        /// <summary>
        /// Immediate-mode draw for the end of the frame. The splat cloud is submitted through
        /// DrawProceduralIndirectNow after the camera pass, so a normally queued quad ends up behind
        /// it; the plate has to be drawn here to stay in front of the scene.
        /// </summary>
        public void DrawLast()
        {
            if (_quad == null || _mat == null) return;
            var mf = _quad.GetComponent<MeshFilter>();
            if (mf == null || mf.sharedMesh == null) return;
            var mr = _quad.GetComponent<MeshRenderer>();
            if (mr != null && mr.enabled) mr.enabled = false;
            if (!_mat.SetPass(0)) return;
            Graphics.DrawMeshNow(mf.sharedMesh, _quad.transform.localToWorldMatrix);
            DrawShards();
        }

        public void SetScenes(IList<SceneEntry> scenes)
        {
            _scenes = scenes != null ? new List<SceneEntry>(scenes) : new List<SceneEntry>();
            // Release cached thumbnails for scenes removed by LibrarySync.
            if (_thumbs.Count > 0)
            {
                var keep = new HashSet<string>();
                for (int i = 0; i < _scenes.Count; i++) keep.Add(_scenes[i].Id);
                var drop = new List<string>();
                foreach (var kv in _thumbs)
                    if (!keep.Contains(kv.Key)) drop.Add(kv.Key);
                for (int i = 0; i < drop.Count; i++)
                {
                    if (_thumbs[drop[i]] != null) Destroy(_thumbs[drop[i]]);
                    _thumbs.Remove(drop[i]);
                }
            }
            if (_rows.Count == 0) BuildRows();
            for (int i = 0; i < _rows.Count; i++)
            {
                bool on = i < _scenes.Count;
                _rows[i].Root.gameObject.SetActive(on);
                if (!on) continue;
                var e = _scenes[i];
                var m = MetaOf(e);
                _rows[i].Entry = e;
                _rows[i].Title.text = string.IsNullOrEmpty(e.Title) ? e.Id : e.Title;
                _rows[i].En.text = PanelWidgets.Track(string.IsNullOrEmpty(e.TitleEN) ? e.Id.ToUpperInvariant() : e.TitleEN);
                _rows[i].Meta.text = m.Splats + " SPLATS";
                    var tex = PhotoTexture(e);
                _rows[i].Thumb.texture = tex;
                _rows[i].Thumb.color = tex != null ? Color.white : new Color(0.05f, 0.07f, 0.08f, 1f);
                _rows[i].ThumbBg.gameObject.SetActive(tex == null);
                _rows[i].State.text = _live == e.Id ? "LIVE" : "READY";
            }
            if (_tabCount != null) _tabCount.text = _scenes.Count.ToString("00");
            Select(Mathf.Clamp(_selected, 0, Mathf.Max(0, _scenes.Count - 1)));
            RefreshExtracted();
        }

        Meta MetaOf(SceneEntry e)
        {
            if (_meta.TryGetValue(e.Id, out var m)) return m;
            m = new Meta { Splats = "—", Size = "—", Date = "—", SizeLabel = "—" };
            try
            {
                string json = Path.Combine(_libraryRoot, e.Id + ".json");
                if (File.Exists(json))
                {
                    var o = Json.AsObject(Json.Parse(File.ReadAllText(json)));
                    int splats = Mathf.RoundToInt(Json.GetFloat(o, "splats", 0f));
                    if (splats > 0) m.Splats = splats.ToString("N0", CultureInfo.InvariantCulture).Replace(',', ' ');
                }
                string model = Path.Combine(_libraryRoot, e.Model);
                if (File.Exists(model))
                {
                    long len = new FileInfo(model).Length;
                    m.Size = (len / (1024f * 1024f)).ToString("0.0", CultureInfo.InvariantCulture) + " MB";
                    m.Date = File.GetLastWriteTime(model).ToString("dd.MM", CultureInfo.InvariantCulture);
                }
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[panel] meta {e.Id}: {ex.Message}");
            }
            _meta[e.Id] = m;
            return m;
        }

        Texture2D PhotoTexture(SceneEntry e)
        {
            if (_thumbs.TryGetValue(e.Id, out var t)) return t;
            t = null;
            try
            {
                string path = Path.Combine(_libraryRoot, string.IsNullOrEmpty(e.Photo) ? e.Id + ".jpg" : e.Photo);
                if (File.Exists(path))
                {
                    var bytes = File.ReadAllBytes(path);
                    var tex = new Texture2D(2, 2, TextureFormat.RGBA32, false);
                    if (tex.LoadImage(bytes))
                    {
                        tex.wrapMode = TextureWrapMode.Clamp;
                        tex.filterMode = FilterMode.Bilinear;
                        t = tex;
                    }
                    else Destroy(tex);
                }
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[panel] photo {e.Id}: {ex.Message}");
            }
            _thumbs[e.Id] = t;
            return t;
        }

        /// <summary>Returns an already-decoded preview texture so the app can derive PhotoColors without re-reading JPEG bytes.</summary>
        public Texture2D GetCachedPhoto(string id)
        {
            if (string.IsNullOrEmpty(id)) return null;
            return _thumbs.TryGetValue(id, out var t) ? t : null;
        }

        void Select(int i)
        {
            int next = Mathf.Clamp(i, 0, Mathf.Max(0, _scenes.Count - 1));
            if (_pulling) CancelPull(silent: true);
            if (_live != null && next < _scenes.Count && _live != _scenes[next].Id)
            {
                _burst = Mathf.Max(_burst, 0.72f);
                ClearRequested?.Invoke();
                _live = null;
            }
            _selected = next;
            for (int k = 0; k < _rows.Count; k++)
            {
                bool on = k == _selected && k < _scenes.Count;
                _rows[k].Hi.gameObject.SetActive(on);
                _rows[k].Bar.gameObject.SetActive(on);
                _rows[k].Title.color = on ? PanelWidgets.Yellow : PanelWidgets.WithAlpha(PanelWidgets.White, 0.86f);
            }
            if (_scenes.Count == 0) return;
            var e = _scenes[_selected];
            var m = MetaOf(e);
            _detailTitle.text = string.IsNullOrEmpty(e.Title) ? e.Id : e.Title;
            _detailEn.text = PanelWidgets.Track(string.IsNullOrEmpty(e.TitleEN) ? e.Id.ToUpperInvariant() : e.TitleEN);
            _detailSplats.text = m.Splats;
            _detailSize.text = m.Size;
            _detailDepth.text = "0.4 mm";
            _detailChunks.text = "7";
            _preview.texture = PhotoTexture(e);
            var tex = _preview.texture as Texture2D;
            if (tex != null && tex.width > 0 && tex.height > 0)
            {
                float want = 388f / 296f, have = (float)tex.width / tex.height;
                if (have > want) { float u = want / have; _preview.uvRect = new Rect((1f - u) * 0.5f, 0f, u, 1f); }
                else { float v = have / want; _preview.uvRect = new Rect(0f, (1f - v) * 0.5f, 1f, v); }
            }
            RefreshExtracted();
            SceneSelected?.Invoke(e.Id);
        }

        void RefreshExtracted()
        {
            bool done = _scenes.Count > 0 && _live == _scenes[_selected].Id;
            bool pulling = _pulling && _scenes.Count > 0 && _pullId == _scenes[_selected].Id;
            // Keep the preview texture active while the shader dissolves it into bytes on screen;
            // swap to the empty cyberdeck slot only once the photo has actually broken apart.
            bool showEmpty = (done && !_dissolving) || (pulling && _pullDissolveDone);
            _preview.gameObject.SetActive(!showEmpty);
            _previewEmpty.gameObject.SetActive(showEmpty);
            _actionLabel.text = done ? PanelWidgets.Track("LINKED  ▸  LIVE IN ROOM")
                              : pulling ? (_pullDissolveDone
                                           ? PanelWidgets.Track("STREAM LOCKED  ▸  RELEASE")
                                           : PanelWidgets.Track("SPLITTING BYTES  ▸  HOLD"))
                                        : PanelWidgets.Track("PINCH TO EXTRACT");
            _actionLabel.color = done ? PanelWidgets.Red
                               : pulling ? PanelWidgets.Cyan : PanelWidgets.Yellow;
            for (int k = 0; k < _rows.Count && k < _scenes.Count; k++)
            {
                bool ex = _live == _scenes[k].Id;
                _rows[k].Thumb.gameObject.SetActive(!ex);
                _rows[k].ThumbBg.gameObject.SetActive(!ex && _rows[k].Thumb.texture == null);
                _rows[k].State.text = ex ? "EXTRACTED" : "READY";
                _rows[k].State.color = ex ? PanelWidgets.Red : PanelWidgets.WithAlpha(PanelWidgets.Cyan, 0.75f);
            }
        }

        // ------------------------------------------------------------------ placement

        void PlaceBeside(Transform head)
        {
            if (head == null) return;
            // On a headset the archive sits to the viewer's left at eye level, angled so a glance
            // left lands on it. In the desktop preview there is no one to turn the head, so it is
            // parked straight ahead instead.
            Vector3 left = -head.right;
            float ahead = XRSettings.isDeviceActive ? 0.46f : 0.72f;
            float side = XRSettings.isDeviceActive ? 0.40f : 0f;
            Vector3 pos = head.position
                        + left * side
                        + Vector3.up * (XRSettings.isDeviceActive ? -0.06f : 0.02f)
                        + head.forward * ahead;
            transform.position = pos;
            transform.rotation = Quaternion.LookRotation(pos - head.position, Vector3.up);
            transform.localScale = Vector3.one;
            Debug.Log($"[panel] placed at {pos.x:0.00},{pos.y:0.00},{pos.z:0.00} " +
                      $"head={head.position.x:0.00},{head.position.y:0.00},{head.position.z:0.00}");
        }

        // ------------------------------------------------------------------ input

        /// <summary>True while the hand is working the panel, so the scene choreography leaves it alone.</summary>
        public bool CapturesInput(PinchSample? hand)
        {
            if (!hand.HasValue || !hand.Value.Gap.HasValue) return false;
            if (_dragging || _pulling) return true;
            if (!TryLocal(HandInput.ToUnity(hand.Value.Center), out _, out _, out float z)) return false;
            return _pinched || Mathf.Abs(z) < 0.10f;
        }

        bool TryLocal(Vector3 world, out float dx, out float dy, out float z)
        {
            Vector3 lp = transform.InverseTransformPoint(world);
            z = lp.z;
            float u = lp.x / UnitsPerPx, v = lp.y / UnitsPerPx;
            dx = u + PW * 0.5f;
            dy = PH * 0.5f - v;
            const float margin = 60f;      // a hand is not a mouse: allow the pad of a finger
            return dx >= -margin && dx <= PW + margin && dy >= -margin && dy <= PH + margin;
        }

        void Update()
        {
            float dt = Time.deltaTime;

            if (!_placed && _head != null)
            {
                if (Time.timeSinceLevelLoad > 1.0f && _head.position.sqrMagnitude > 0.04f)
                {
                    if (!TryRestore(_head)) PlaceBeside(_head);
                    _placed = true;
                }
            }

            // 30 Hz UI refresh: the panel is mostly still, the shader does the moving
            if (_uiCam != null && Time.frameCount % 2 == 0)
            {
                _uiCam.Render();
            }

            if (Time.time > _nextDiag)
            {
                _nextDiag = Time.time + 1f;
                string where = "-";
                if (_nearest.HasValue && TryLocal(HandInput.ToUnity(_nearest.Value.Center), out float ddx, out float ddy, out float ddz))
                    where = $"{ddx:0},{ddy:0} z={ddz:0.00}";
                Debug.Log($"[panel] hs={(_hands != null ? _hands.Describe() : "-")} hand={_nearestSide} gap={(_nearest.HasValue && _nearest.Value.Gap.HasValue ? _nearest.Value.Gap.Value.ToString("0.000") : "null")} at {where}");
            }

            if (_clock != null && _head != null)
            {
                var now = DateTime.Now;
                _clock.text = now.ToString("HH:mm", CultureInfo.InvariantCulture);
            }

            // glitch bursts
            if (Time.time > _nextBurst)
            {
                _burst = 1f;
                _nextBurst = Time.time + UnityEngine.Random.Range(1.6f, 3.4f);
            }
            _burst = Mathf.Max(0f, _burst - dt * 9f);
            if (_purgeT > 0f)
            {
                _purgeT = Mathf.Max(0f, _purgeT - dt * 2.0f);
                if (_purgeBox != null)
                {
                    var c = _purgeBox.color;
                    c.a = (byte)Mathf.Lerp(0xD8, 0xFF, _purgeT);
                    _purgeBox.color = c;
                    _purgeLabel.color = Color.Lerp(PanelWidgets.Red, PanelWidgets.Yellow, _purgeT);
                    _purgeLabel.text = _purgeT > 0.6f ? "PURGING…" : PanelWidgets.Track("PURGE SCENE");
                }
            }
            if (_mat != null)
            {
                if (_dissolving)
                {
                    float dur = _pulling ? DissolveDuration : Mathf.Max(0.18f, _directExtractDur);
                    _dissolve = Mathf.Clamp01(_dissolve + dt / dur);
                    if (_dissolve >= 1f)
                    {
                        _dissolving = false;
                        _pullDissolveDone = _pulling;
                        _dissolve = 0f;
                        RefreshExtracted();
                        if (_uiCam != null) _uiCam.Render();
                    }
                }
                _mat.SetFloat("_Burst", Mathf.Max(_burst, _purgeT));
                _mat.SetFloat("_Seed", _jitterSeed + Time.time * 3.7f);
                _mat.SetFloat("_Dissolve", _dissolving ? _dissolve : 0f);
                _mat.SetFloat("_DissolveDir", _dissolveDir);
                _mat.SetFloat("_DissolveSeed", _dissolveSeed);
            }

            // never quite still
            float j = 0.0006f;
            var local = new Vector3(
                (Mathf.PerlinNoise(_jitterSeed, Time.time * 9.1f) - 0.5f) * j,
                (Mathf.PerlinNoise(Time.time * 11.7f, _jitterSeed) - 0.5f) * j, 0f);
            if (_quad != null) _quad.transform.localPosition = local;

            HandlePinch();

            if (_sound != null)
            {
                // Suction loop covers the byte flight only. Once the last byte is in the fingers the
                // pinch can be held indefinitely, so the stream must stop on arrival, not on release.
                float pullAge = (float)(Time.timeAsDouble - _streamT0);
                bool streaming = _pulling && Time.timeAsDouble < _streamEndAt;
                if (streaming)
                {
                    float gather = Mathf.Clamp01(pullAge / Mathf.Max(0.1f, DissolveDuration));
                    Vector3 previewCenter = PanelToWorld(770f + 388f * 0.5f, 154f + 296f * 0.5f, -0.01f);
                    Vector3 pos = Vector3.Lerp(previewCenter, _pullPoint, Mathf.SmoothStep(0f, 1f, gather));
                    float dragSpeed = Mathf.Clamp01(_pullVel.magnitude / 1.1f);
                    float splitEnergy = (_holdRight && _holdLeft)
                        ? _splitAmount * Mathf.Clamp01(Vector3.Distance(_rightPos, _leftPos) / 0.55f) * 0.55f
                        : (_ghostActive ? Mathf.Clamp01(_ghostVel.magnitude / 2.6f) * 0.65f : 0f);
                    float peelFlow = _dissolving ? (1f - _dissolve) * 0.55f : 0f;
                    _sound.UpdateParticleStream(true, pos, gather, Mathf.Clamp01(dragSpeed + peelFlow + splitEnergy));
                    _sound.UpdateParticleStream(true, pos, gather, Mathf.Clamp01(dragSpeed + peelFlow));
                    // The ticks ride the suction, then keep ticking in the fingers on their own.
                    _sound.UpdateParticleBytes(true, pos, 0.35f + 0.65f * gather);
                }
                else
                {
                    _sound.UpdateParticleStream(false, _pullPoint, 0f, 0f);
                    _sound.UpdateParticleBytes(_pulling, _pullPoint, 1f);
                }
            }
        }

        PinchSample? _nearest;
        string _nearestSide = "-";

        /// <summary>The hand closest to the panel: either hand may work the UI.</summary>
        PinchSample? NearestHand(out string side)
        {
            side = "-";
            if (_hands == null) return null;
            Vector3 centre = transform.position;
            PinchSample? best = null;
            float bestD = float.MaxValue;
            for (int i = 0; i < 2; i++)
            {
                var handed = i == 0 ? Handedness.Left : Handedness.Right;
                var cand = _hands.Sample(handed);
                if (!cand.HasValue) continue;
                float d = (HandInput.ToUnity(cand.Value.Center) - centre).sqrMagnitude;
                if (d < bestD) { bestD = d; best = cand; side = handed == Handedness.Left ? "L" : "R"; }
            }
            if (!best.HasValue)
            {
                var any = _hands.Sample();          // controller fallback
                if (any.HasValue) { best = any; side = "C"; }
            }
            return best;
        }

        /// <summary>
        /// Steering angles of the left hand: direction wrist -> middle knuckle, reduced to a yaw and a
        /// pitch. This is the smart-home approach - a scalar per axis, never a free quaternion.
        /// </summary>
        bool HandSteer(out float yaw, out float pitch)
        {
            yaw = _lastSteer;
            pitch = _lastPitch;
            if (_hands == null) { _steerSrc = "none"; return false; }

            // 1) wrist -> middle knuckle from the joint cloud
            if (_hands.TryGetJoints(Handedness.Left, _lpos, _lok))
            {
                int w = (int)XRHandJointID.Wrist, m = (int)XRHandJointID.MiddleProximal;
                if (w < _lok.Length && m < _lok.Length && _lok[w] && _lok[m])
                {
                    Vector3 d = _lpos[m] - _lpos[w];
                    if (d.sqrMagnitude > 1e-8f)
                    {
                        SetSteer(d.normalized, out yaw, out pitch);
                        _steerSrc = "joints";
                        return true;
                    }
                }
            }

            // 2) the palm joint's own orientation
            if (_hands.TryGetPalmPose(Handedness.Left, out Vector3 pp, out Quaternion pr))
            {
                SetSteer(pr * Vector3.forward, out yaw, out pitch);
                _steerSrc = "palm";
                return true;
            }

            // 3) palm normal we already build for the pinch sample
            var sample = _hands.Sample(Handedness.Left);
            if (sample.HasValue && sample.Value.Palm.HasValue)
            {
                var n = sample.Value.Palm.Value.Normal;
                SetSteer(new Vector3(n.X, n.Y, n.Z), out yaw, out pitch);
                _steerSrc = "normal";
                return true;
            }

            _steerSrc = "none";
            return false;
        }

        void SetSteer(Vector3 d, out float yaw, out float pitch)
        {
            float horizontal = Mathf.Sqrt(d.x * d.x + d.z * d.z);
            if (horizontal > 1e-5f) { yaw = Mathf.Atan2(d.x, d.z) * Mathf.Rad2Deg; _lastSteer = yaw; }
            else yaw = _lastSteer;
            pitch = -Mathf.Atan2(d.y, horizontal) * Mathf.Rad2Deg;
            _lastPitch = pitch;
        }

        static void SplitEuler(Quaternion q, out float pitch, out float yaw)
        {
            Vector3 e = FlattenRoll(q).eulerAngles;
            pitch = Mathf.DeltaAngle(0f, e.x);
            yaw = Mathf.DeltaAngle(0f, e.y);
        }

        /// <summary>Frame of the hand at the moment it grabbed the plate.</summary>
        static Quaternion HandFrame(PinchSample s)
        {
            Vector3 c = HandInput.ToUnity(s.Center);
            Vector3 palm = s.Palm.HasValue ? HandInput.ToUnity(s.Palm.Value.Center) : c - Vector3.up * 0.05f;
            Vector3 fwd = c - palm;
            if (fwd.sqrMagnitude < 1e-7f) return Quaternion.identity;
            fwd.Normalize();
            Vector3 up = s.Palm.HasValue ? HandInput.ToUnity(s.Palm.Value.Normal) : Vector3.up;
            Vector3 right = Vector3.Cross(up, fwd);
            if (right.sqrMagnitude < 1e-7f) right = Vector3.right;
            right.Normalize();
            up = Vector3.Cross(fwd, right).normalized;
            return Quaternion.LookRotation(fwd, up);
        }

        void DragWith(PinchSample s)
        {
            Vector3 grabPoint = HandInput.ToUnity(s.Center);

            float targetYaw = _yaw, targetPitch = _pitch;
            if (HandSteer(out float handYaw, out float handPitch))
            {
                float dYaw = Mathf.DeltaAngle(_steer0, handYaw);
                float dPitch = handPitch - _pitch0;
                if (Mathf.Abs(dYaw) < SteerDeadZone) dYaw = 0f;
                if (Mathf.Abs(dPitch) < SteerDeadZone) dPitch = 0f;

                // limits are relative to the pose at grab, not to world zero
                targetYaw = Mathf.Clamp(_panelYaw0 + dYaw, _panelYaw0 - 170f, _panelYaw0 + 170f);
                targetPitch = Mathf.Clamp(_panelPitch0 + dPitch, _panelPitch0 - 80f, _panelPitch0 + 80f);
            }

            float dt = Time.deltaTime;
            _yaw = Mathf.SmoothDampAngle(_yaw, targetYaw, ref _yawVel, RotationSmoothTime, Mathf.Infinity, dt);
            _pitch = Mathf.SmoothDampAngle(_pitch, targetPitch, ref _pitchVel, RotationSmoothTime, Mathf.Infinity, dt);

            // The only way the orientation is ever built: z = 0, so roll cannot appear.
            Quaternion rotation = Quaternion.Euler(_pitch, _yaw, 0f);

            // Full relative turn (pitch included) applied to the offset to the grabbed point:
            // the fingers stay glued to the same spot on the plate.
            Quaternion deltaRotation = rotation * Quaternion.Inverse(_panelRotation0);
            Vector3 position = grabPoint + deltaRotation * (_panelPosition0 - _grabPoint0);
            transform.SetPositionAndRotation(position, rotation);

            if (Time.frameCount % 30 == 0)
                Debug.Log($"[panel] drag yaw={_yaw:F1} pitch={_pitch:F1} rot={transform.eulerAngles}");
            _lastTouch = grabPoint;
        }

        void HandlePinch()
        {
            if (_hands == null) return;
            if (ExternalInputLock)
            {
                _pinched = false;
                _touchLost = 0f;
                _rightPinched = false;
                _leftPinchHeld = false;
                return;
            }
            _nearest = NearestHand(out _nearestSide);

            var left = _hands.Sample(Handedness.Left);
            var right = _hands.Sample(Handedness.Right);
            float dt = Time.deltaTime;
            float nowT = Time.time;

            // Fingertips touching: the same contact-level band as the choreography (10 mm of joint-space
            // distance at contact + 5 mm). The open side stays 20 mm above it so a relaxed hand at
            // 3-4 cm counts as released and a held button cannot stick.
            bool rightPinchClose = right.HasValue && right.Value.Gap.HasValue && right.Value.Gap.Value < 0.015f;
            bool rightPinchOpen = right.HasValue && right.Value.Gap.HasValue && right.Value.Gap.Value > 0.035f;
            bool leftPinchClose = left.HasValue && left.Value.Gap.HasValue && left.Value.Gap.Value < 0.015f;
            bool leftPinchOpen = left.HasValue && left.Value.Gap.HasValue && left.Value.Gap.Value > 0.035f;

            bool prevRightPinched = _rightPinched;
            if (rightPinchClose)
            {
                if (!_rightPinched) _rightPinchStartTime = nowT;
                _rightPinched = true;
            }
            else if (rightPinchOpen || (!right.HasValue && !_holdRight))
            {
                _rightPinched = false;
            }

            bool prevLeftPinched = _leftPinchHeld;
            if (leftPinchClose)
            {
                if (!_leftPinchHeld) _leftPinchStartTime = nowT;
                _leftPinchHeld = true;
            }
            else if (leftPinchOpen || (!left.HasValue && !_holdLeft))
            {
                _leftPinchHeld = false;
            }

            bool rightPinchEdge = _rightPinched && !prevRightPinched;
            bool leftPinchEdge = _leftPinchHeld && !prevLeftPinched;

            // Refresh current-frame positions of actively held hand(s) before testing second-hand pickup proximity.
            if (_pulling)
            {
                if (_holdRight && right.HasValue)
                    UpdateHandKinematics(HandInput.ToUnity(right.Value.Center), dt,
                                         ref _rightPos, ref _lastRightPos, ref _hasLastRightPos, ref _rightVel);
                if (_holdLeft && left.HasValue)
                    UpdateHandKinematics(HandInput.ToUnity(left.Value.Center), dt,
                                         ref _leftPos, ref _lastLeftPos, ref _hasLastLeftPos, ref _leftVel);
            }

            // If a particle ball is active, bringing the left hand close to it and pinching picks it up
            // before panel header dragging can claim the left pinch.
            if (_pulling && !_holdLeft && !_dragging && left.HasValue)
            {
                Vector3 lpos = HandInput.ToUnity(left.Value.Center);
                if (CanGrabBall(_leftPinchHeld, leftPinchEdge, _leftPinchStartTime, _leftReleaseCooldown, lpos, nowT))
                    AttachSecondHand(isLeft: true, lpos);
            }

            bool hasLeftGap = left.HasValue && left.Value.Gap.HasValue;
            bool leftDragClose = hasLeftGap && left.Value.Gap.Value <= LeftDragPinchClose;
            bool leftDragOpen = hasLeftGap && left.Value.Gap.Value >= LeftDragPinchOpen;
            if (_dragging)
            {
                if (!hasLeftGap)
                {
                    _dragLost += dt;
                    if (_dragLost > LeftDragLostGrace)
                    {
                        _dragging = false;
                        _dragLost = 0f;
                        _sound?.PlayUiRelease(transform.position);
                        SavePose();
                    }
                }
                else if (leftDragOpen)
                {
                    _dragging = false;
                    _dragLost = 0f;
                    _sound?.PlayUiRelease(transform.position);
                    SavePose();
                }
                else
                {
                    _dragLost = 0f;
                    DragWith(left.Value);
                }
            }
            else if (leftDragClose && !_holdLeft)
            {
                // Grab is a left-hand pinch anywhere along the top header bar. Do not check distance
                // to transform.position (panel center): the top-left header corner sits ~0.465 m away.
                Vector3 pc = HandInput.ToUnity(left.Value.Center);
                if (TryLocal(pc, out float gdx, out float gdy, out float gz) &&
                    gdx >= -60f && gdx <= PW + 60f && gdy >= -60f && gdy <= 96f && Mathf.Abs(gz) < 0.24f)
                {
                    _dragging = true;
                    _dragLost = 0f;
                    _pinched = false;
                    _touchLost = 0f;
                    _dragOrigin = transform.position;
                    _dragPanelRot0 = FlattenRoll(transform.rotation);
                    transform.rotation = _dragPanelRot0;      // snap any inherited tilt out at grab
                    bool steerOk = HandSteer(out float sy, out float sp);
                    if (!steerOk) { sy = _lastSteer; sp = _lastPitch; }

                    _grabPoint0 = pc;
                    _panelPosition0 = transform.position;
                    _panelRotation0 = FlattenRoll(transform.rotation, transform.eulerAngles.y);
                    transform.rotation = _panelRotation0;      // drop any inherited roll at grab

                    Vector3 pe = _panelRotation0.eulerAngles;
                    _panelYaw0 = Mathf.DeltaAngle(0f, pe.y);
                    _panelPitch0 = Mathf.DeltaAngle(0f, pe.x);
                    _steer0 = sy;
                    _pitch0 = sp;
                    _yaw = _panelYaw0;
                    _pitch = _panelPitch0;
                    _yawVel = 0f;
                    _pitchVel = 0f;
                    Debug.Log($"[panel] grab steer ok={steerOk} src={_steerSrc} y={sy:F1} p={sp:F1} panelYaw={_panelYaw0:F1} panelPitch={_panelPitch0:F1}");
                    _lastTouch = pc;
                    _sound?.PlayUiGrab(transform.position);
                }
            }

            // Start a fresh pull with a right-hand pinch when idle, or pick up a left-held ball when
            // bringing the right hand close to it and pinching.
            if (!_pulling)
            {
                if (rightPinchEdge && right.HasValue)
                {
                    BeginPull(HandInput.ToUnity(right.Value.Center));
                }
            }
            else if (!_holdRight && right.HasValue)
            {
                Vector3 rpos = HandInput.ToUnity(right.Value.Center);
                if (CanGrabBall(_rightPinched, rightPinchEdge, _rightPinchStartTime, _rightReleaseCooldown, rpos, nowT))
                    AttachSecondHand(isLeft: false, rpos);
            }

            // Track live positions, velocities, and release transitions for whichever hand(s) hold the ball.
            if (_pulling)
            {
                bool rightReleased = false;
                bool leftReleased = false;

                if (_holdRight)
                {
                    if (right.HasValue)
                    {
                        _rightHoldLost = 0f;
                        if (rightPinchOpen) rightReleased = true;
                    }
                    else
                    {
                        _rightHoldLost += dt;
                        if (_rightHoldLost > 0.35f) rightReleased = true;
                    }
                }

                if (_holdLeft)
                {
                    if (left.HasValue)
                    {
                        _leftHoldLost = 0f;
                        if (leftPinchOpen) leftReleased = true;
                    }
                    else
                    {
                        _leftHoldLost += dt;
                        if (_leftHoldLost > 0.35f) leftReleased = true;
                    }
                }

                bool willHoldRight = _holdRight && !rightReleased;
                bool willHoldLeft = _holdLeft && !leftReleased;

                if (!willHoldRight && !willHoldLeft)
                {
                    Vector3 releasePos = (_holdRight && _holdLeft)
                        ? (_rightPos + _leftPos) * 0.5f
                        : (_holdRight ? _rightPos : _leftPos);
                    _rightPinched = false;
                    _leftPinchHeld = false;
                    CommitPull(releasePos);
                }
                else if (rightReleased && willHoldLeft)
                {
                    _holdRight = false;
                    _rightPinched = false;
                    _rightReleaseCooldown = nowT + 0.18f;
                    _hasLastRightPos = false;
                    BeginSpringMagnetMerge(releasedRight: true);
                }
                else if (leftReleased && willHoldRight)
                {
                    _holdLeft = false;
                    _leftPinchHeld = false;
                    _leftReleaseCooldown = nowT + 0.18f;
                    _hasLastLeftPos = false;
                    BeginSpringMagnetMerge(releasedRight: false);
                }
            }

            if (_pulling)
            {
                StepBallPhysics(dt);
            }
            else
            {
                _pullVel = Vector3.zero;
            }

            Vector3 touch = Vector3.zero;
            bool contact = false;
            bool touchingNow = false;
            string where = "NO TOUCH";

            // Keep hands that are actively carrying the particle ball from accidentally clicking the panel.
            PinchSample? s2 = (!_holdRight && right.HasValue) ? right
                            : (!_holdLeft && left.HasValue) ? left
                            : (PinchSample?)null;
            if (!_dragging && s2.HasValue)
            {
                // A touchscreen: the fingertip has to be ON the glass. Two centimetres in front is
                // still in the air and must not fire - the press happens where the finger meets the plate.
                Vector3 tip = HandInput.ToUnity(s2.Value.Tip);
                Vector3 lp = transform.InverseTransformPoint(tip);
                float dx = lp.x / UnitsPerPx + PW * 0.5f;
                float dy = PH * 0.5f - lp.y / UnitsPerPx;
                bool inside = dx > -40f && dx < PW + 40f && dy > -40f && dy < PH + 40f;
                bool onGlass = inside && lp.z > -0.020f && lp.z < 0.030f;
                bool nearGlass = inside && lp.z > -0.060f && lp.z < 0.060f;   // hold, with hysteresis

                where = $"{(_pinched ? "DOWN" : "UP")} z={lp.z * 100f:0.0}cm {dx:0},{dy:0}";
                touchingNow = onGlass;
                contact = _pinched ? nearGlass : onGlass;
                touch = tip;
            }

            if (contact)
            {
                _touchLost = 0f;
                if (!_pinched)
                {
                    _pinched = true;
                    _lastTouch = touch;
                    OnDown(touch);
                }
                _lastTouch = touch;
            }
            else if (_pinched && !_dragging)
            {
                _touchLost += Time.deltaTime;
                if (_touchLost > 0.14f)
                {
                    _pinched = false;
                    OnUp(_lastTouch);
                }
            }

            if (_diag != null)
                _diag.text = $"HS {_hands.Describe()}   {(_dragging ? "GRIP" : _nearestSide)}   {where}" +
                             (touchingNow ? "   ON GLASS" : "");
        }

        static void UpdateHandKinematics(Vector3 pos, float dt,
                                         ref Vector3 curPos, ref Vector3 lastPos, ref bool hasLast, ref Vector3 vel)
        {
            curPos = pos;
            if (hasLast && dt > 1e-4f)
            {
                Vector3 rawVel = Vector3.ClampMagnitude((curPos - lastPos) / dt, 2.2f);
                vel = Vector3.Lerp(vel, rawVel, Mathf.Clamp01(dt * 12f));
            }
            lastPos = curPos;
            hasLast = true;
        }

        Vector3 GetActiveBallCenter()
        {
            if (_holdRight && _holdLeft) return (_rightPos + _leftPos) * 0.5f;
            if (_holdRight) return _rightPos;
            if (_holdLeft) return _leftPos;
            return _pullPoint;
        }

        bool CanGrabBall(bool isPinched, bool pinchEdge, float pinchStartTime, float cooldownUntil,
                         Vector3 handPos, float nowT)
        {
            if (!_pulling || nowT < cooldownUntil) return false;
            float d = Vector3.Distance(handPos, GetActiveBallCenter());
            if (_ghostActive) d = Mathf.Min(d, Vector3.Distance(handPos, _ghostPos));
            if (pinchEdge && d <= BallGrabRadius) return true;
            if (isPinched && (nowT - pinchStartTime) <= 0.45f && d <= BallCloseGrabRadius) return true;
            return false;
        }

        void AttachSecondHand(bool isLeft, Vector3 handPos)
        {
            bool catchingGhost = _ghostActive;
            if (isLeft)
            {
                _holdLeft = true;
                _leftHoldLost = 0f;
                _leftPos = handPos;
                _lastLeftPos = handPos;
                _hasLastLeftPos = true;
                _leftVel = Vector3.zero;
            }
            else
            {
                _holdRight = true;
                _rightHoldLost = 0f;
                _rightPos = handPos;
                _lastRightPos = handPos;
                _hasLastRightPos = true;
                _rightVel = Vector3.zero;
            }

            if (catchingGhost)
            {
                _ghostActive = false;
                _splitAmount = Mathf.Clamp01(_ghostCenterWeight);
                _splitVel = 0f;
            }
            else
            {
                _splitAmount = 0f;
                _splitVel = 0f;
                _surviveOffset = Vector3.zero;
                PartitionBallForSplit();
            }

            _mergeImpact = Mathf.Max(_mergeImpact, 0.35f);
            _sound?.PlayCloudCatch(handPos);
        }

        /// <summary>Splits particles 50/50 along the current hand-to-hand axis so each hand pulls the
        /// half facing it with zero crossing, and assigns ~10% near the seam to stream across the bridge.</summary>
        void PartitionBallForSplit()
        {
            if (_particles == null) return;
            Vector3 mid = (_rightPos + _leftPos) * 0.5f;
            Vector3 axis = _leftPos - _rightPos;
            if (axis.sqrMagnitude < 1e-5f)
                axis = _head != null ? -_head.right : -transform.right;
            else
                axis.Normalize();

            for (int i = 0; i < _particles.Length; i++)
            {
                ref var d = ref _particles[i];
                Vector3 rel = d.hadPos ? (d.currentPos - mid) : d.holdDir * d.holdRadius;
                float relMag = rel.magnitude;
                float normProj = relMag > 1e-4f
                    ? Vector3.Dot(rel, axis) / Mathf.Max(0.015f, relMag)
                    : Vector3.Dot(d.holdDir, axis);
                float noisy = normProj + (d.jitter - 0.5f) * 0.24f;
                if (Mathf.Abs(normProj) < 0.14f && ByteHash(i * 0.31f, 3.7f) > 0.25f)
                {
                    d.splitGroup = 2;
                    d.bridgePhase = d.jitter;
                    d.bridgeDir = (i & 1) == 0 ? 1f : -1f;
                }
                else
                {
                    d.splitGroup = noisy >= 0f ? (byte)1 : (byte)0;
                }
            }
        }

        void BeginSpringMagnetMerge(bool releasedRight)
        {
            Vector3 mid = (_rightPos + _leftPos) * 0.5f;
            Vector3 curRightCenter = Vector3.Lerp(mid, _rightPos, _splitAmount);
            Vector3 curLeftCenter = Vector3.Lerp(mid, _leftPos, _splitAmount);
            Vector3 releasedCenter = releasedRight ? curRightCenter : curLeftCenter;
            Vector3 surviveHand = releasedRight ? _leftPos : _rightPos;
            Vector3 surviveCenter = releasedRight ? curLeftCenter : curRightCenter;
            Vector3 releasedVel = releasedRight ? _rightVel : _leftVel;

            float sep = Vector3.Distance(releasedCenter, surviveHand);
            _surviveOffset = surviveCenter - surviveHand;

            if (sep > 0.025f)
            {
                _ghostActive = true;
                _ghostIsRight = releasedRight;
                _ghostPos = releasedCenter;
                _ghostVel = Vector3.ClampMagnitude(releasedVel * 0.42f, 2.2f);
                _ghostTimer = 0f;
                _ghostPeakDist = sep;
                _ghostImpactDone = false;
                _ghostCenterWeight = Mathf.Max(_splitAmount, Mathf.Clamp01(sep / 0.14f));
                _sound?.PlayCloudMagnetZip(releasedCenter, Mathf.Clamp01(sep / 0.45f));
            }
            else
            {
                _ghostActive = false;
                _splitAmount = 0f;
                _splitVel = 0f;
                _mergeImpact = Mathf.Max(_mergeImpact, 0.25f);
                _sound?.PlayCloudMagnetLock(surviveHand, 0.25f);
            }
        }

        void StepBallPhysics(float dt)
        {
            _mergeImpact = Mathf.Max(0f, _mergeImpact - dt * 2.8f);

            if (_holdRight && _holdLeft)
            {
                _ghostActive = false;
                _surviveOffset = Vector3.Lerp(_surviveOffset, Vector3.zero, 1f - Mathf.Exp(-dt * 18f));
                float sep = Vector3.Distance(_rightPos, _leftPos);
                float targetSplit = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(SplitStartDist, SplitFullDist, sep));
                _splitAmount = Mathf.SmoothDamp(_splitAmount, targetSplit, ref _splitVel, 0.075f, 12f, dt);
                _pullPoint = (_rightPos + _leftPos) * 0.5f;
                _pullVel = (_rightVel + _leftVel) * 0.5f;
                return;
            }

            Vector3 survivePos = _holdRight ? _rightPos : _leftPos;
            Vector3 surviveVel = _holdRight ? _rightVel : _leftVel;
            _surviveOffset = Vector3.Lerp(_surviveOffset, Vector3.zero, 1f - Mathf.Exp(-dt * 16f));
            _pullPoint = survivePos;
            _pullVel = surviveVel;

            if (_ghostActive)
            {
                _ghostTimer += dt;
                // Sub-stepped underdamped spring + softened magnetic attraction for snappy overshoot & settle.
                int steps = Mathf.Clamp(Mathf.CeilToInt(dt / 0.005f), 1, 8);
                float h = dt / steps;
                const float SpringK = 115f;
                const float MagnetM = 1.85f;
                const float MagnetR2 = 0.0225f;
                const float Damping = 7.4f;
                const float MaxSpeed = 6.5f;
                for (int s = 0; s < steps; s++)
                {
                    Vector3 toTarget = survivePos - _ghostPos;
                    float magK = MagnetM / (toTarget.sqrMagnitude + MagnetR2);
                    Vector3 accel = toTarget * (SpringK + magK) - _ghostVel * Damping;
                    _ghostVel += accel * h;
                    if (_ghostVel.sqrMagnitude > MaxSpeed * MaxSpeed)
                        _ghostVel = _ghostVel.normalized * MaxSpeed;
                    _ghostPos += _ghostVel * h;
                }

                float remDist = Vector3.Distance(_ghostPos, survivePos);
                if (!_ghostImpactDone && _ghostTimer > 0.03f && remDist < 0.065f)
                {
                    _ghostImpactDone = true;
                    float strength = Mathf.Clamp01(_ghostPeakDist / 0.35f);
                    _mergeImpact = Mathf.Max(_mergeImpact, 0.45f + 0.55f * strength);
                    _sound?.PlayCloudMagnetLock(survivePos, strength);
                }

                bool settled = (remDist < 0.012f && _ghostVel.magnitude < 0.08f && _ghostTimer > 0.24f)
                               || _ghostTimer > 1.45f;
                if (settled)
                {
                    _ghostCenterWeight = Mathf.MoveTowards(_ghostCenterWeight, 0f, dt * 6f);
                    if (_ghostCenterWeight <= 0.001f)
                    {
                        _ghostActive = false;
                        _splitAmount = 0f;
                        _splitVel = 0f;
                    }
                }
                _splitAmount = _ghostCenterWeight;
            }
            else
            {
                _splitAmount = Mathf.MoveTowards(_splitAmount, 0f, dt * 6f);
                _splitVel = 0f;
            }
        }

        void ResetBallHoldState()
        {
            _holdRight = false;
            _holdLeft = false;
            _rightHoldLost = 0f;
            _leftHoldLost = 0f;
            _hasLastRightPos = false;
            _hasLastLeftPos = false;
            _rightVel = Vector3.zero;
            _leftVel = Vector3.zero;
            _splitAmount = 0f;
            _splitVel = 0f;
            _ghostActive = false;
            _ghostCenterWeight = 0f;
            _surviveOffset = Vector3.zero;
            _mergeImpact = 0f;
        }

        void OnDown(Vector3 world)
        {
            if (!TryLocal(world, out float dx, out float dy, out float z)) return;
            float dist = Mathf.Abs(z);
            if (dist > 0.35f) return;
            Debug.Log($"[panel] pinch {dx:0},{dy:0} z={z:0.000}");

            // The header is a handle for the LEFT-hand pinch only. A touch there must do nothing:
            // otherwise the right hand drags the plate while it is busy with scenes.
            if (dy < 74f) return;

            // purge button
            if (dx >= 768f && dx <= 1160f && dy >= 674f && dy <= 714f)
            {
                if (_pulling) CancelPull(silent: true);
                _sound?.PlayUiPurge(world);
                _purgeT = 1f;
                _burst = 1f;
                _live = null;
                ClearRequested?.Invoke();
                RefreshExtracted();
                return;
            }

            // detail action / preview = extract immediately: the print must start coming apart
            // under the finger, not after it lifts
            if (dx >= 754f && dy >= 120f)
            {
                TryExtract(world);
                return;
            }

            // a row selects on contact
            int idx = Mathf.FloorToInt((dy - 120f) / 78f);
            if (idx >= 0 && idx < Mathf.Min(7, _scenes.Count) && dx < 740f)
            {
                _sound?.PlayUiSelect(world);
                Select(idx);
                return;
            }

            // tab & sort strip gives light tactile feedback on touch
            if (dy >= 74f && dy <= 112f && dx >= 26f && dx <= PW - 26f)
            {
                _burst = Mathf.Max(_burst, 0.35f);
                _sound?.PlayUiSoft(world);
            }
        }

        void OnUp(Vector3 world)
        {
            if (_dragging)
            {
                _dragging = false;
                _dragLost = 0f;
                _sound?.PlayUiRelease(transform.position);
                SavePose();
                return;
            }
            // Selection and extraction already happened on contact; the lift only ends a drag.
        }

        /// <summary>Pinch: the print comes apart and streams into the fingers. Nothing is placed yet.</summary>
        void BeginPull(Vector3 world)
        {
            if (_scenes.Count == 0) return;
            var e = _scenes[_selected];
            if (_live == e.Id) return;
            _pulling = true;
            _pullId = e.Id;
            ResetBallHoldState();
            _holdRight = true;
            _rightPos = world;
            _lastRightPos = world;
            _hasLastRightPos = true;
            _leftPos = world;
            _pullPoint = world;
            _pullVel = Vector3.zero;
            _pullDissolveDone = false;
            _dissolving = true;
            _dissolve = 0.001f;
            _dissolveSeed = UnityEngine.Random.Range(1f, 45f);
            _burst = Mathf.Max(_burst, 0.85f);

            // Peel starting from the side of the preview nearest the pinching hand.
            Vector3 lp = transform.InverseTransformPoint(world);
            float pinchDx = lp.x / UnitsPerPx + PW * 0.5f;
            _dissolveDir = pinchDx >= 964f ? 1f : -1f;

            _streamPhase = StreamPhase.Pulling;
            _streamT0 = Time.timeAsDouble;
            _streamEndAt = _streamT0 + DissolveDuration;
            SamplePrintColors();
            ScheduleParticleDepartures(DissolveDuration);
            BuildShards(_preview != null ? _preview.texture : null, DissolveDuration);
            RefreshExtracted();
            _sound?.PlayByteTear(PanelToWorld(770f + 388f * 0.5f, 154f + 296f * 0.5f, -0.01f));
            // Guarantee the intact photo is in _rt before the glitch dissolve sweeps across it.
            if (_uiCam != null) _uiCam.Render();
        }

        void CancelPull(bool silent = false)
        {
            bool wasPulling = _pulling;
            _pulling = false;
            _pullId = null;
            ResetBallHoldState();
            _pullDissolveDone = false;
            _dissolving = false;
            _dissolve = 0f;
            _streamPhase = StreamPhase.Idle;
            _shards.Clear();
            if (wasPulling && !silent) _sound?.PlayPullCancel(_pullPoint);
            RefreshExtracted();
        }

        void ScheduleParticleDepartures(float dissolveDur)
        {
            if (_particles == null) return;
            Vector3 p00 = PanelToWorld(770f, 154f, -0.008f);
            Vector3 p10 = PanelToWorld(1158f, 154f, -0.008f);
            Vector3 p01 = PanelToWorld(770f, 450f, -0.008f);
            Vector3 p11 = PanelToWorld(1158f, 450f, -0.008f);
            for (int i = 0; i < _particles.Length; i++)
            {
                ref var d = ref _particles[i];
                float thresh = BlockThreshold(d.bx, d.by, _dissolveDir, _dissolveSeed, out _);
                d.departTime = thresh * dissolveDur + d.jitter * 0.035f;
                d.currentPos = Vector3.Lerp(Vector3.Lerp(p00, p10, d.u),
                                            Vector3.Lerp(p01, p11, d.u), d.v);
                d.hadPos = true;
                d.splitGroup = 0;
                // The stream sound belongs to the flight only: remember when the final byte lands.
                _streamEndAt = Math.Max(_streamEndAt, _streamT0 + d.departTime + d.flightDur);
            }
        }

        // ---- shards: photo-textured byte tiles that crack off the glass at the dissolve front ----
        struct Shard
        {
            public float u, v;
            public Vector2 uvOff, uvScale;
            public float delay, jitter;
        }
        readonly List<Shard> _shards = new List<Shard>();
        Material _shardMat;
        Texture _shardTex;
        float _shardT0;
        const int ShardCols = 10, ShardRows = 7;

        void BuildShards(Texture tex, float dissolveDur)
        {
            _shards.Clear();
            _shardTex = tex;
            if (tex == null) return;
            if (_shardMat == null)
            {
                Shader sh = _shardShader != null ? _shardShader : Shader.Find("PinchDrop/Shard");
                if (sh == null) return;
                _shardMat = new Material(sh) { hideFlags = HideFlags.DontSave };
            }
            _shardMat.mainTexture = tex;
            _shardT0 = (float)Time.timeAsDouble;
            Rect uv = _preview != null ? _preview.uvRect : new Rect(0f, 0f, 1f, 1f);
            for (int j = 0; j < ShardRows; j++)
                for (int i = 0; i < ShardCols; i++)
                {
                    float u0 = (float)i / ShardCols, u1 = (float)(i + 1) / ShardCols;
                    float v0 = (float)j / ShardRows, v1 = (float)(j + 1) / ShardRows;
                    float cu = (u0 + u1) * 0.5f, cv = (v0 + v1) * 0.5f;
                    int bx = Mathf.Clamp((int)(cu * MacroCols), 0, MacroCols - 1);
                    int by = Mathf.Clamp((int)(cv * MacroRows), 0, MacroRows - 1);
                    float thresh = BlockThreshold(bx, by, _dissolveDir, _dissolveSeed, out float blkN);
                    // Map top-down preview (v0..v1) to bottom-up Unity texture UV inside _preview.uvRect.
                    float texU = uv.x + u0 * uv.width;
                    float texW = (u1 - u0) * uv.width;
                    float texV = uv.y + (1f - v1) * uv.height;
                    float texH = (v1 - v0) * uv.height;
                    _shards.Add(new Shard
                    {
                        u = cu,
                        v = cv,
                        uvOff = new Vector2(texU, texV),
                        uvScale = new Vector2(texW, texH),
                        delay = thresh * dissolveDur,
                        jitter = blkN
                    });
                }
        }

        void DrawShards()
        {
            if (_shards.Count == 0 || _shardMat == null || _shardTex == null || _unitQuad == null) return;
            float age = (float)Time.timeAsDouble - _shardT0;
            if (age > 1.25f) { _shards.Clear(); return; }

            Vector3 p00 = PanelToWorld(770f, 154f, -0.012f);
            Vector3 p10 = PanelToWorld(1158f, 154f, -0.012f);
            Vector3 p01 = PanelToWorld(770f, 450f, -0.012f);
            Vector3 p11 = PanelToWorld(1158f, 450f, -0.012f);
            Vector3 panelOut = -transform.forward;
            Vector3 panelRight = transform.right;
            Quaternion rot = transform.rotation;
            const float shardLife = 0.20f;

            for (int i = 0; i < _shards.Count; i++)
            {
                var sh = _shards[i];
                float u = (age - sh.delay) / shardLife;
                if (u <= 0f || u >= 1f) continue;
                float e = u * u * (3f - 2f * u);
                Vector3 origin = Vector3.Lerp(Vector3.Lerp(p00, p10, sh.u),
                                              Vector3.Lerp(p01, p11, sh.u), sh.v);
                Vector3 toHand = (_pullPoint - origin);
                Vector3 pullDir = toHand.sqrMagnitude > 1e-4f ? toHand.normalized : panelOut;
                Vector3 p = origin + panelOut * (0.010f + 0.036f * e)
                          + pullDir * (0.045f * e * e)
                          + panelRight * ((sh.jitter - 0.5f) * 0.016f * e);
                float sc = Mathf.Lerp(1.04f, 0.42f, e);
                float a = (1f - e * e) * 0.92f;
                Quaternion sRot = rot * Quaternion.Euler((sh.jitter - 0.5f) * 26f * e, (sh.u - 0.5f) * 22f * e, 0f);
                _shardMat.SetVector("_MainTex_ST", new Vector4(sh.uvScale.x, sh.uvScale.y, sh.uvOff.x, sh.uvOff.y));
                _shardMat.SetColor("_Color", new Color(1f, 1f, 1f, a));
                _shardMat.SetFloat("_Glitch", e);
                if (!_shardMat.SetPass(0)) return;
                var m = Matrix4x4.TRS(p, sRot, new Vector3(RectW * sc, RectH * sc, 1f));
                Graphics.DrawMeshNow(_unitQuad, m);
            }
        }

        float RectW => UnitsPerPx * 388f / ShardCols;
        float RectH => UnitsPerPx * 296f / ShardRows;

        /// <summary>
        /// Reads the print that is about to dissolve and gives every dot the colour of the pixel it
        /// comes from, so the photo itself breaks apart instead of a cloud of white sparks.
        /// </summary>
        void SamplePrintColors()
        {
            Texture tex = _preview != null ? _preview.texture : null;
            if (tex == null || _particles == null) return;

            Rect uv = _preview.uvRect;
            float gain = 1.28f;

            // Fast path: PhotoTexture loads CPU-readable Texture2D instances, so sampling directly
            // avoids RenderTexture + Graphics.Blit + Texture2D.ReadPixels (which forces a full GPU
            // pipeline flush on Quest's tile-based Adreno right as the dissolve animation starts).
            var tex2d = tex as Texture2D;
            if (tex2d != null && tex2d.isReadable)
            {
                for (int i = 0; i < _particles.Length; i++)
                {
                    float tu = Mathf.Clamp01(uv.x + _particles[i].u * uv.width);
                    // Grid v=0 is top of the preview, whereas texture v=0 is bottom.
                    float tv = Mathf.Clamp01(uv.y + (1f - _particles[i].v) * uv.height);
                    var c = tex2d.GetPixelBilinear(tu, tv);
                    c.a = 1f;
                    c = new Color(Mathf.Clamp01(c.r * gain), Mathf.Clamp01(c.g * gain), Mathf.Clamp01(c.b * gain), 1f);
                    _particles[i].baseCol = Color.Lerp(c, Color.white, 0.05f);
                }
                return;
            }

            const int N = 96;
            RenderTexture rt = RenderTexture.GetTemporary(N, N, 0, RenderTextureFormat.ARGB32);
            RenderTexture prev = RenderTexture.active;
            Graphics.Blit(tex, rt);
            RenderTexture.active = rt;
            var t = new Texture2D(N, N, TextureFormat.RGBA32, false);
            t.ReadPixels(new Rect(0f, 0f, N, N), 0, 0);
            RenderTexture.active = prev;
            RenderTexture.ReleaseTemporary(rt);
            for (int i = 0; i < _particles.Length; i++)
            {
                float tu = uv.x + _particles[i].u * uv.width;
                float tv = uv.y + (1f - _particles[i].v) * uv.height;
                var c = t.GetPixel(Mathf.Clamp((int)(tu * (N - 1)), 0, N - 1),
                                   Mathf.Clamp((int)(tv * (N - 1)), 0, N - 1));
                c.a = 1f;
                c = new Color(Mathf.Clamp01(c.r * gain), Mathf.Clamp01(c.g * gain), Mathf.Clamp01(c.b * gain), 1f);
                _particles[i].baseCol = Color.Lerp(c, Color.white, 0.05f);
            }
            Destroy(t);
        }

        /// <summary>Fingers open: the scene is placed where the hand let go.</summary>
        void CommitPull(Vector3 world)
        {
            if (!_pulling) return;
            _pulling = false;
            ResetBallHoldState();
            _pullDissolveDone = true;
            // If released while the screen is still finishing its dissolve, snap the remainder fast.
            if (_dissolving) _directExtractDur = 0.14f;
            string id = _pullId;
            _pullId = null;
            if (string.IsNullOrEmpty(id)) return;
            _live = id;
            _burst = Mathf.Max(_burst, 0.78f);

            // Fingers open: the exact same held & in-flight photo particles launch forward out of the
            // hand and integrate into the emerging 3D scene.
            Vector3 fwd = HeadHorizontalForward();
            Vector3 right = Vector3.Cross(Vector3.up, fwd).normalized;

            double now = Time.timeAsDouble;
            float pullAge = (float)(now - _streamT0);
            _streamPhase = StreamPhase.Integrating;
            _releaseT0 = now;
            _releaseOrigin = world;
            _releaseFwd = fwd;

            Vector3 p00 = PanelToWorld(770f, 154f, -0.008f);
            Vector3 p10 = PanelToWorld(1158f, 154f, -0.008f);
            Vector3 p01 = PanelToWorld(770f, 450f, -0.008f);
            Vector3 p11 = PanelToWorld(1158f, 450f, -0.008f);

            for (int i = 0; i < _particles.Length; i++)
            {
                ref var d = ref _particles[i];
                Vector3 start = d.hadPos
                    ? d.currentPos
                    : Vector3.Lerp(Vector3.Lerp(p00, p10, d.u), Vector3.Lerp(p01, p11, d.u), d.v);
                d.releasePos = start;
                bool reachedHand = pullAge >= d.departTime + d.flightDur * 0.65f;
                d.fromPanel = pullAge < d.departTime;
                d.releaseDelay = reachedHand ? d.jitter * 0.14f : 0.04f + d.jitter * 0.18f;
                d.releaseDur = 0.68f + d.jitter * 0.42f;
                // Fallback forward 3D scene fan (overridden immediately with real scene geometry
                // when PinchDropApp calls SetIntegrationTargets).
                float depth = 0.85f + d.jitter * 1.45f;
                Vector3 fan = right * ((d.u - 0.5f) * 1.55f) + Vector3.up * ((0.5f - d.v) * 1.05f + 0.06f);
                d.sceneTarget = world + fwd * depth + fan + d.holdDir * 0.18f;
                d.releaseCtrl = Vector3.Lerp(start, d.sceneTarget, 0.35f)
                              + fwd * (0.28f + 0.22f * d.jitter)
                              + right * ((d.u - 0.5f) * 0.32f)
                              + Vector3.up * ((0.5f - d.v) * 0.22f);
            }

            RefreshExtracted();
            _sound?.PlayParticleLaunch(world);
            ExtractRequested?.Invoke(id, world);
        }

        void TryExtract(Vector3 world)
        {
            if (_scenes.Count == 0) return;
            var e = _scenes[_selected];
            if (_live == e.Id)
            {
                _sound?.PlayUiSoft(world);
                return;
            }
            if (_pulling) CancelPull(silent: true);
            if (_live != null) ClearRequested?.Invoke();   // only one scene can stand in the room
            _live = e.Id;
            _directExtractDur = 0.42f;
            _dissolving = true;
            _dissolve = 0.001f;
            _dissolveSeed = UnityEngine.Random.Range(1f, 45f);
            _dissolveDir = 1f;
            _burst = Mathf.Max(_burst, 0.90f);

            SamplePrintColors();
            BuildShards(_preview != null ? _preview.texture : null, _directExtractDur);
            if (_uiCam != null) _uiCam.Render();

            Vector3 fwd = HeadHorizontalForward();
            Vector3 right = Vector3.Cross(Vector3.up, fwd).normalized;

            _streamPhase = StreamPhase.Integrating;
            _releaseT0 = Time.timeAsDouble;
            _releaseOrigin = world;
            _releaseFwd = fwd;

            Vector3 p00 = PanelToWorld(770f, 154f, -0.008f);
            Vector3 p10 = PanelToWorld(1158f, 154f, -0.008f);
            Vector3 p01 = PanelToWorld(770f, 450f, -0.008f);
            Vector3 p11 = PanelToWorld(1158f, 450f, -0.008f);
            for (int i = 0; i < _particles.Length; i++)
            {
                ref var d = ref _particles[i];
                float thresh = BlockThreshold(d.bx, d.by, _dissolveDir, _dissolveSeed, out _);
                Vector3 start = Vector3.Lerp(Vector3.Lerp(p00, p10, d.u), Vector3.Lerp(p01, p11, d.u), d.v);
                d.currentPos = start;
                d.releasePos = start;
                d.hadPos = true;
                d.fromPanel = true;
                d.releaseDelay = thresh * _directExtractDur;
                d.releaseDur = 0.72f + d.jitter * 0.36f;
                float depth = 0.95f + d.jitter * 1.40f;
                Vector3 fan = right * ((d.u - 0.5f) * 1.50f) + Vector3.up * ((0.5f - d.v) * 1.00f + 0.05f);
                d.sceneTarget = world + fwd * depth + fan + d.holdDir * 0.16f;
                d.releaseCtrl = Vector3.Lerp(world, d.sceneTarget, 0.25f) + fwd * 0.24f;
            }

            RefreshExtracted();
            _sound?.PlayUiExtract(world);
            _sound?.PlayByteTear(PanelToWorld(770f + 388f * 0.5f, 154f + 296f * 0.5f, -0.01f), 0.72f);
            _sound?.PlayParticleLaunch(world, 0.075f);
            ExtractRequested?.Invoke(e.Id, world);
        }

        public void MarkExtracted(string id)
        {
            if (string.IsNullOrEmpty(id)) return;
            _live = id;
            RefreshExtracted();
        }

        Vector3 HeadHorizontalForward()
        {
            if (_head != null)
            {
                Vector3 f = _head.forward;
                f.y = 0f;
                if (f.sqrMagnitude >= 0.0025f) return f.normalized;
                Vector3 fromRight = Vector3.Cross(_head.right, Vector3.up);
                fromRight.y = 0f;
                if (fromRight.sqrMagnitude >= 1e-4f) return fromRight.normalized;
            }
            Vector3 pf = transform.forward;
            pf.y = 0f;
            return pf.sqrMagnitude >= 1e-4f ? pf.normalized : Vector3.forward;
        }

        /// <summary>Keeps the panel's live-scene badge aligned when scenes are cleared or switched
        /// from controllers or keyboard shortcuts.</summary>
        public void SetLiveScene(string id)
        {
            string next = string.IsNullOrEmpty(id) ? null : id;
            if (_live == next) return;
            _live = next;
            if (!string.IsNullOrEmpty(_live))
            {
                for (int i = 0; i < _scenes.Count; i++)
                {
                    if (_scenes[i].Id == _live) { _selected = i; break; }
                }
            }
            RefreshExtracted();
        }

        void SavePose()
        {
            if (_head == null) return;
            // Stored relative to the head, not to the world: the room origin moves between sessions.
            Vector3 local = _head.InverseTransformPoint(transform.position);
            float yaw = Mathf.DeltaAngle(_head.eulerAngles.y, transform.eulerAngles.y);
            Quaternion rel = Quaternion.Inverse(_head.rotation) * transform.rotation;
            PlayerPrefs.SetFloat("panel.v3.lx", local.x);
            PlayerPrefs.SetFloat("panel.v3.ly", local.y);
            PlayerPrefs.SetFloat("panel.v3.lz", local.z);
            PlayerPrefs.SetFloat("panel.v3.yaw", yaw);
            PlayerPrefs.SetFloat("panel.v3.qx", rel.x);
            PlayerPrefs.SetFloat("panel.v3.qy", rel.y);
            PlayerPrefs.SetFloat("panel.v3.qz", rel.z);
            PlayerPrefs.SetFloat("panel.v3.qw", rel.w);
            PlayerPrefs.Save();
        }

        void OnDestroy()
        {
            _sound?.UpdateParticleStream(false, _pullPoint, 0f, 0f);
            _sound?.UpdateParticleBytes(false, _pullPoint, 0f);
            if (_rt != null) { _rt.Release(); Destroy(_rt); }
            if (_mat != null) Destroy(_mat);
            if (_shardMat != null) Destroy(_shardMat);
            if (_unitQuad != null) Destroy(_unitQuad);
        }
    }
}
