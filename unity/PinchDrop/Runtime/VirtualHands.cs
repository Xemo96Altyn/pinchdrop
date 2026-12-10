using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR.Hands;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Stylized holographic cyber-hands in PinchDrop's archive palette (obsidian glass, electric cyan,
    /// cyber yellow, and micro red telemetry). Builds a faceted 3D self-occluding cyber-shell plus
    /// anti-aliased dorsal circuit traces, floating joint collars, an elliptical wrist telemetry cuff,
    /// a palm core reticle, and a live thumb-index pinch convergence field.
    /// </summary>
    public sealed class VirtualHands : MonoBehaviour
    {
        const int Hands = 2;
        const int HexSides = 6;

        static readonly Color Cyan   = new Color32(0x28, 0xE8, 0xFF, 0xFF);
        static readonly Color Yellow = new Color32(0xFC, 0xEE, 0x0A, 0xFF);
        static readonly Color Red    = new Color32(0xFF, 0x27, 0x40, 0xFF);
        static readonly Color White  = new Color32(0xE9, 0xE7, 0xDC, 0xFF);

        struct PhalanxSpec
        {
            public XRHandJointID A;
            public XRHandJointID B;
            public float R0;
            public float R1;
            public float InsetA;
            public float InsetB;
            public float AxisT0;
            public float AxisT1;
            public bool IsTip;
            public bool IsPinchFinger;
            public int SegId;
        }

        struct JointSpec
        {
            public XRHandJointID Id;
            public XRHandJointID AxisFrom;
            public XRHandJointID AxisTo;
            public float Radius;
            public float AxisT;
            public bool IsKnuckle;
            public bool IsPinchFinger;
            public int SegId;
        }

        // Articulated cyber-phalanx segments (16 per hand) with intentional mechanical joint gaps.
        static readonly PhalanxSpec[] Phalanges =
        {
            new PhalanxSpec { A = XRHandJointID.Wrist,              B = XRHandJointID.ThumbMetacarpal,    R0 = 0.0086f, R1 = 0.0094f, InsetA = 0.14f, InsetB = 0.10f, AxisT0 = 0.12f, AxisT1 = 0.34f, IsPinchFinger = true, SegId = 1 },
            new PhalanxSpec { A = XRHandJointID.ThumbMetacarpal,    B = XRHandJointID.ThumbProximal,      R0 = 0.0092f, R1 = 0.0080f, InsetA = 0.10f, InsetB = 0.11f, AxisT0 = 0.36f, AxisT1 = 0.60f, IsPinchFinger = true, SegId = 2 },
            new PhalanxSpec { A = XRHandJointID.ThumbProximal,      B = XRHandJointID.ThumbDistal,        R0 = 0.0078f, R1 = 0.0068f, InsetA = 0.11f, InsetB = 0.11f, AxisT0 = 0.62f, AxisT1 = 0.82f, IsPinchFinger = true, SegId = 3 },
            new PhalanxSpec { A = XRHandJointID.ThumbDistal,        B = XRHandJointID.ThumbTip,           R0 = 0.0066f, R1 = 0.0044f, InsetA = 0.11f, InsetB = 0.00f, AxisT0 = 0.84f, AxisT1 = 1.00f, IsTip = true, IsPinchFinger = true, SegId = 4 },

            new PhalanxSpec { A = XRHandJointID.IndexProximal,      B = XRHandJointID.IndexIntermediate,  R0 = 0.0082f, R1 = 0.0068f, InsetA = 0.11f, InsetB = 0.11f, AxisT0 = 0.46f, AxisT1 = 0.66f, IsPinchFinger = true, SegId = 5 },
            new PhalanxSpec { A = XRHandJointID.IndexIntermediate,  B = XRHandJointID.IndexDistal,        R0 = 0.0066f, R1 = 0.0056f, InsetA = 0.11f, InsetB = 0.11f, AxisT0 = 0.68f, AxisT1 = 0.84f, IsPinchFinger = true, SegId = 6 },
            new PhalanxSpec { A = XRHandJointID.IndexDistal,        B = XRHandJointID.IndexTip,           R0 = 0.0054f, R1 = 0.0036f, InsetA = 0.11f, InsetB = 0.00f, AxisT0 = 0.86f, AxisT1 = 1.00f, IsTip = true, IsPinchFinger = true, SegId = 7 },

            new PhalanxSpec { A = XRHandJointID.MiddleProximal,     B = XRHandJointID.MiddleIntermediate, R0 = 0.0086f, R1 = 0.0071f, InsetA = 0.11f, InsetB = 0.11f, AxisT0 = 0.47f, AxisT1 = 0.67f, SegId = 8 },
            new PhalanxSpec { A = XRHandJointID.MiddleIntermediate, B = XRHandJointID.MiddleDistal,       R0 = 0.0069f, R1 = 0.0058f, InsetA = 0.11f, InsetB = 0.11f, AxisT0 = 0.69f, AxisT1 = 0.85f, SegId = 9 },
            new PhalanxSpec { A = XRHandJointID.MiddleDistal,       B = XRHandJointID.MiddleTip,          R0 = 0.0056f, R1 = 0.0038f, InsetA = 0.11f, InsetB = 0.00f, AxisT0 = 0.87f, AxisT1 = 1.00f, IsTip = true, SegId = 10 },

            new PhalanxSpec { A = XRHandJointID.RingProximal,       B = XRHandJointID.RingIntermediate,   R0 = 0.0079f, R1 = 0.0065f, InsetA = 0.11f, InsetB = 0.11f, AxisT0 = 0.46f, AxisT1 = 0.66f, SegId = 11 },
            new PhalanxSpec { A = XRHandJointID.RingIntermediate,   B = XRHandJointID.RingDistal,         R0 = 0.0063f, R1 = 0.0053f, InsetA = 0.11f, InsetB = 0.11f, AxisT0 = 0.68f, AxisT1 = 0.84f, SegId = 12 },
            new PhalanxSpec { A = XRHandJointID.RingDistal,         B = XRHandJointID.RingTip,            R0 = 0.0051f, R1 = 0.0035f, InsetA = 0.11f, InsetB = 0.00f, AxisT0 = 0.86f, AxisT1 = 1.00f, IsTip = true, SegId = 13 },

            new PhalanxSpec { A = XRHandJointID.LittleProximal,     B = XRHandJointID.LittleIntermediate, R0 = 0.0070f, R1 = 0.0058f, InsetA = 0.11f, InsetB = 0.11f, AxisT0 = 0.44f, AxisT1 = 0.65f, SegId = 14 },
            new PhalanxSpec { A = XRHandJointID.LittleIntermediate, B = XRHandJointID.LittleDistal,       R0 = 0.0056f, R1 = 0.0047f, InsetA = 0.11f, InsetB = 0.11f, AxisT0 = 0.67f, AxisT1 = 0.83f, SegId = 15 },
            new PhalanxSpec { A = XRHandJointID.LittleDistal,       B = XRHandJointID.LittleTip,          R0 = 0.0045f, R1 = 0.0031f, InsetA = 0.11f, InsetB = 0.00f, AxisT0 = 0.85f, AxisT1 = 1.00f, IsTip = true, SegId = 16 },
        };

        // Articulated joint cores + floating holographic collars.
        static readonly JointSpec[] Joints =
        {
            new JointSpec { Id = XRHandJointID.ThumbMetacarpal,    AxisFrom = XRHandJointID.Wrist,              AxisTo = XRHandJointID.ThumbProximal,      Radius = 0.0084f, AxisT = 0.35f, IsKnuckle = true,  IsPinchFinger = true, SegId = 20 },
            new JointSpec { Id = XRHandJointID.ThumbProximal,      AxisFrom = XRHandJointID.ThumbMetacarpal,    AxisTo = XRHandJointID.ThumbDistal,        Radius = 0.0074f, AxisT = 0.61f, IsPinchFinger = true, SegId = 21 },
            new JointSpec { Id = XRHandJointID.ThumbDistal,        AxisFrom = XRHandJointID.ThumbProximal,      AxisTo = XRHandJointID.ThumbTip,           Radius = 0.0062f, AxisT = 0.83f, IsPinchFinger = true, SegId = 22 },

            new JointSpec { Id = XRHandJointID.IndexProximal,      AxisFrom = XRHandJointID.Wrist,              AxisTo = XRHandJointID.IndexIntermediate,  Radius = 0.0080f, AxisT = 0.45f, IsKnuckle = true,  IsPinchFinger = true, SegId = 23 },
            new JointSpec { Id = XRHandJointID.IndexIntermediate,  AxisFrom = XRHandJointID.IndexProximal,      AxisTo = XRHandJointID.IndexDistal,        Radius = 0.0063f, AxisT = 0.67f, IsPinchFinger = true, SegId = 24 },
            new JointSpec { Id = XRHandJointID.IndexDistal,        AxisFrom = XRHandJointID.IndexIntermediate,  AxisTo = XRHandJointID.IndexTip,           Radius = 0.0052f, AxisT = 0.85f, IsPinchFinger = true, SegId = 25 },

            new JointSpec { Id = XRHandJointID.MiddleProximal,     AxisFrom = XRHandJointID.Wrist,              AxisTo = XRHandJointID.MiddleIntermediate, Radius = 0.0084f, AxisT = 0.46f, IsKnuckle = true,  SegId = 26 },
            new JointSpec { Id = XRHandJointID.MiddleIntermediate, AxisFrom = XRHandJointID.MiddleProximal,     AxisTo = XRHandJointID.MiddleDistal,       Radius = 0.0066f, AxisT = 0.68f, SegId = 27 },
            new JointSpec { Id = XRHandJointID.MiddleDistal,       AxisFrom = XRHandJointID.MiddleIntermediate, AxisTo = XRHandJointID.MiddleTip,          Radius = 0.0054f, AxisT = 0.86f, SegId = 28 },

            new JointSpec { Id = XRHandJointID.RingProximal,       AxisFrom = XRHandJointID.Wrist,              AxisTo = XRHandJointID.RingIntermediate,   Radius = 0.0077f, AxisT = 0.45f, IsKnuckle = true,  SegId = 29 },
            new JointSpec { Id = XRHandJointID.RingIntermediate,   AxisFrom = XRHandJointID.RingProximal,       AxisTo = XRHandJointID.RingDistal,         Radius = 0.0060f, AxisT = 0.67f, SegId = 30 },
            new JointSpec { Id = XRHandJointID.RingDistal,         AxisFrom = XRHandJointID.RingIntermediate,   AxisTo = XRHandJointID.RingTip,            Radius = 0.0049f, AxisT = 0.85f, SegId = 31 },

            new JointSpec { Id = XRHandJointID.LittleProximal,     AxisFrom = XRHandJointID.Wrist,              AxisTo = XRHandJointID.LittleIntermediate, Radius = 0.0069f, AxisT = 0.43f, IsKnuckle = true,  SegId = 32 },
            new JointSpec { Id = XRHandJointID.LittleIntermediate, AxisFrom = XRHandJointID.LittleProximal,     AxisTo = XRHandJointID.LittleDistal,       Radius = 0.0054f, AxisT = 0.66f, SegId = 33 },
            new JointSpec { Id = XRHandJointID.LittleDistal,       AxisFrom = XRHandJointID.LittleIntermediate, AxisTo = XRHandJointID.LittleTip,          Radius = 0.0044f, AxisT = 0.84f, SegId = 34 },
        };

        static readonly XRHandJointID[] Tips =
        {
            XRHandJointID.ThumbTip,
            XRHandJointID.IndexTip,
            XRHandJointID.MiddleTip,
            XRHandJointID.RingTip,
            XRHandJointID.LittleTip,
        };

        static readonly XRHandJointID[] TipBases =
        {
            XRHandJointID.ThumbDistal,
            XRHandJointID.IndexDistal,
            XRHandJointID.MiddleDistal,
            XRHandJointID.RingDistal,
            XRHandJointID.LittleDistal,
        };

        static readonly XRHandJointID[] PalmTraceTargets =
        {
            XRHandJointID.IndexProximal,
            XRHandJointID.MiddleProximal,
            XRHandJointID.RingProximal,
            XRHandJointID.LittleProximal,
        };

        // Precomputed flat-topped architectural hexagon basis: flat dorsal/palmar armor plates,
        // chamfered lateral ridges (wider laterally, sleeker dorso-palmar).
        static readonly float[] HexLat   = new float[HexSides];
        static readonly float[] HexThick = new float[HexSides];

        static VirtualHands()
        {
            for (int k = 0; k < HexSides; k++)
            {
                float a = k * (Mathf.PI * 2f / HexSides);
                HexLat[k]   = Mathf.Cos(a) * 1.12f;
                HexThick[k] = Mathf.Sin(a) * 0.88f;
            }
        }

        HandInput _hands;
        Camera _cam;
        Material _mat;
        Mesh _shellMesh;
        Mesh _wireMesh;

        readonly Vector3[][] _pos = new Vector3[Hands][];
        readonly bool[][] _ok = new bool[Hands][];
        readonly float[] _pinchSmooth = new float[Hands];
        readonly float[] _openSmooth = new float[Hands];

        readonly List<Vector3> _shellVerts = new List<Vector3>(2560);
        readonly List<Vector3> _shellNorms = new List<Vector3>(2560);
        readonly List<Color>   _shellCols  = new List<Color>(2560);
        readonly List<Vector4> _shellUvs   = new List<Vector4>(2560);
        readonly List<int>     _shellTris  = new List<int>(3072);

        readonly List<Vector3> _wireVerts = new List<Vector3>(2560);
        readonly List<Color>   _wireCols  = new List<Color>(2560);
        readonly List<Vector4> _wireUvs   = new List<Vector4>(2560);
        readonly List<int>     _wireTris  = new List<int>(3072);

        public bool SceneMoveActive { get; set; }

        // Per-frame scratch arrays to avoid GC allocations.
        readonly Vector3[] _ringA = new Vector3[HexSides];
        readonly Vector3[] _ringB = new Vector3[HexSides];
        readonly Vector3[] _ringCapA = new Vector3[HexSides];
        readonly Vector3[] _ringCapB = new Vector3[HexSides];
        readonly Vector3[] _palmPerim = new Vector3[8];
        readonly float[]   _palmAxisT = new float[8];
        readonly Vector3[] _arcPts = new Vector3[5];

        public void Build(HandInput hands, Camera cam, Shader shader)
        {
            _hands = hands;
            _cam = cam;
            for (int h = 0; h < Hands; h++)
            {
                _pos[h] = new Vector3[HandInput.JointSlots];
                _ok[h] = new bool[HandInput.JointSlots];
            }

            _shellMesh = new Mesh { name = "virtual-hands-shell", hideFlags = HideFlags.DontSave };
            _shellMesh.MarkDynamic();
            _wireMesh = new Mesh { name = "virtual-hands-wire", hideFlags = HideFlags.DontSave };
            _wireMesh.MarkDynamic();

            var sh = shader != null ? shader : Shader.Find("PinchDrop/Hands");
            if (sh != null)
            {
                _mat = new Material(sh) { hideFlags = HideFlags.DontSave };
                _mat.renderQueue = 4000;
            }
        }

        void OnDestroy()
        {
            if (_shellMesh != null) { Destroy(_shellMesh); _shellMesh = null; }
            if (_wireMesh != null)  { Destroy(_wireMesh);  _wireMesh = null; }
            if (_mat != null)       { Destroy(_mat);       _mat = null; }
        }

        public void DrawLast()
        {
            if (_mat == null || _hands == null) return;

            _shellVerts.Clear(); _shellNorms.Clear(); _shellCols.Clear(); _shellUvs.Clear(); _shellTris.Clear();
            _wireVerts.Clear();  _wireCols.Clear();   _wireUvs.Clear();   _wireTris.Clear();

            Vector3 eyePos = _cam != null ? _cam.transform.position : Vector3.zero;
            Vector3 eyeR   = _cam != null ? _cam.transform.right    : Vector3.right;
            Vector3 eyeU   = _cam != null ? _cam.transform.up       : Vector3.up;
            Vector3 eyeF   = _cam != null ? _cam.transform.forward  : Vector3.forward;
            float dt = Mathf.Min(Time.unscaledDeltaTime, 0.05f);
            float now = Time.time;

            bool any = false;
            for (int h = 0; h < Hands; h++)
            {
                var side = h == 0 ? Handedness.Left : Handedness.Right;
                if (!_hands.TryGetJoints(side, _pos[h], _ok[h]))
                {
                    _pinchSmooth[h] = 0f;
                    _openSmooth[h] = 0f;
                    continue;
                }
                any = true;
                BuildHand(h, side, _pos[h], _ok[h], eyePos, eyeR, eyeU, eyeF, dt, now);
            }

            if (!any) return;

            if (_shellTris.Count > 0)
            {
                _shellMesh.Clear(false);
                _shellMesh.SetVertices(_shellVerts);
                _shellMesh.SetNormals(_shellNorms);
                _shellMesh.SetColors(_shellCols);
                _shellMesh.SetUVs(0, _shellUvs);
                _shellMesh.SetTriangles(_shellTris, 0, false);

                if (_mat.SetPass(0))
                    Graphics.DrawMeshNow(_shellMesh, Matrix4x4.identity);
                if (_mat.SetPass(1))
                    Graphics.DrawMeshNow(_shellMesh, Matrix4x4.identity);
            }

            if (_wireTris.Count > 0)
            {
                _wireMesh.Clear(false);
                _wireMesh.SetVertices(_wireVerts);
                _wireMesh.SetColors(_wireCols);
                _wireMesh.SetUVs(0, _wireUvs);
                _wireMesh.SetTriangles(_wireTris, 0, false);

                if (_mat.SetPass(2))
                    Graphics.DrawMeshNow(_wireMesh, Matrix4x4.identity);
            }
        }

        void BuildHand(int h, Handedness side, Vector3[] p, bool[] ok,
                       Vector3 eyePos, Vector3 eyeR, Vector3 eyeU, Vector3 eyeF, float dt, float now)
        {
            int idBase = h * 64;
            bool hasWrist  = ok[(int)XRHandJointID.Wrist];
            bool hasIdxP   = ok[(int)XRHandJointID.IndexProximal];
            bool hasMidP   = ok[(int)XRHandJointID.MiddleProximal];
            bool hasRingP  = ok[(int)XRHandJointID.RingProximal];
            bool hasLitP   = ok[(int)XRHandJointID.LittleProximal];

            // Derive anatomical hand scale from knuckle span so geometry fits every user cleanly.
            float handScale = 1f;
            if (hasIdxP && hasLitP)
                handScale = Mathf.Clamp(Vector3.Distance(p[(int)XRHandJointID.IndexProximal], p[(int)XRHandJointID.LittleProximal]) / 0.068f, 0.72f, 1.32f);

            // Stable palm frame: palmFwd (wrist->middle), palmOut (out of inner palm), palmSide (little->index).
            Vector3 wrist = hasWrist ? p[(int)XRHandJointID.Wrist] : Vector3.zero;
            Vector3 palmFwd = hasWrist && hasMidP ? (p[(int)XRHandJointID.MiddleProximal] - wrist) : Vector3.forward;
            if (palmFwd.sqrMagnitude < 1e-6f) palmFwd = Vector3.forward;
            palmFwd.Normalize();

            Vector3 rawAcross = hasIdxP && hasLitP ? (p[(int)XRHandJointID.IndexProximal] - p[(int)XRHandJointID.LittleProximal]) : Vector3.right;
            Vector3 palmOut = Vector3.Cross(rawAcross, palmFwd);
            if (side == Handedness.Left) palmOut = -palmOut;
            if (palmOut.sqrMagnitude < 1e-6f) palmOut = Vector3.up;
            palmOut.Normalize();

            // Keep palmSide consistently pointing ulnar -> radial (little -> index) for both hands.
            Vector3 palmSide = rawAcross - palmFwd * Vector3.Dot(rawAcross, palmFwd);
            palmSide -= palmOut * Vector3.Dot(palmSide, palmOut);
            if (palmSide.sqrMagnitude < 1e-6f) palmSide = Vector3.Cross(palmFwd, palmOut);
            if (palmSide.sqrMagnitude < 1e-6f) palmSide = Vector3.right;
            palmSide.Normalize();
            Vector3 dorsalOut = -palmOut;

            // Palm center (prefer tracked Palm joint; fall back to anatomical wrist->knuckle centroid).
            Vector3 palmCenter;
            bool hasPalm = ok[(int)XRHandJointID.Palm];
            if (hasPalm)
            {
                palmCenter = p[(int)XRHandJointID.Palm];
            }
            else if (hasWrist && hasMidP)
            {
                palmCenter = Vector3.Lerp(wrist, p[(int)XRHandJointID.MiddleProximal], 0.54f);
                hasPalm = true;
            }
            else
            {
                palmCenter = wrist;
            }

            // Live pinch charge (thumb tip <-> index tip proximity) & open-palm extension factor.
            bool hasPinchPair = ok[(int)XRHandJointID.ThumbTip] && ok[(int)XRHandJointID.IndexTip];
            float pinchGap = hasPinchPair ? Vector3.Distance(p[(int)XRHandJointID.ThumbTip], p[(int)XRHandJointID.IndexTip]) : 1f;
            float pinchTarget = hasPinchPair ? Mathf.Clamp01((0.088f - pinchGap) / (0.088f - 0.020f)) : 0f;
            _pinchSmooth[h] = Mathf.Lerp(_pinchSmooth[h], pinchTarget, 1f - Mathf.Exp(-dt * 20f));
            float pinch = _pinchSmooth[h];

            float openTarget = 0f;
            if (hasWrist)
            {
                int extCount = 0;
                float extSum = 0f;
                for (int tIdx = 1; tIdx < Tips.Length; tIdx++)
                {
                    int tid = (int)Tips[tIdx];
                    if (!ok[tid]) continue;
                    extSum += Vector3.Distance(p[tid], wrist);
                    extCount++;
                }
                if (extCount > 0)
                {
                    float avgDist = (extSum / extCount) / handScale;
                    openTarget = Mathf.Clamp01((avgDist - 0.105f) / 0.065f);
                }
            }
            _openSmooth[h] = Mathf.Lerp(_openSmooth[h], openTarget, 1f - Mathf.Exp(-dt * 12f));

            // 1) Sculpted beveled palm chassis + dorsal circuit conduits.
            if (hasWrist && hasPalm)
                BuildPalmChassis(p, ok, wrist, palmCenter, palmFwd, palmSide, palmOut, dorsalOut, handScale, pinch, idBase);

            // 2) Articulated tapered hexagonal phalanx prisms + dorsal spine traces.
            for (int i = 0; i < Phalanges.Length; i++)
            {
                var ph = Phalanges[i];
                int aId = (int)ph.A, bId = (int)ph.B;
                if (!ok[aId] || !ok[bId]) continue;
                float pCharge = ph.IsPinchFinger ? pinch * (ph.IsTip ? 1.0f : ph.AxisT1 > 0.7f ? 0.72f : 0.35f) : 0f;
                BuildPhalanx(p[aId], p[bId], ph, palmOut, palmSide, handScale, pCharge, idBase + ph.SegId, eyePos);
            }

            // 3) Illuminated octahedral joint cores + floating 3D hexagonal joint collars.
            for (int i = 0; i < Joints.Length; i++)
            {
                var js = Joints[i];
                int jId = (int)js.Id;
                if (!ok[jId]) continue;
                Vector3 axis = palmFwd;
                if (ok[(int)js.AxisFrom] && ok[(int)js.AxisTo])
                {
                    Vector3 d = p[(int)js.AxisTo] - p[(int)js.AxisFrom];
                    if (d.sqrMagnitude > 1e-6f) axis = d.normalized;
                }
                float pCharge = js.IsPinchFinger ? pinch * (js.AxisT > 0.75f ? 0.85f : 0.38f) : 0f;
                BuildJointNodeAndCollar(p[jId], axis, palmOut, palmSide, js, handScale, pCharge, idBase + js.SegId, eyePos);
            }

            // 4) Fingertip cyber-yellow micro-rings.
            for (int i = 0; i < Tips.Length; i++)
            {
                int tid = (int)Tips[i];
                int bid = (int)TipBases[i];
                if (!ok[tid] || !ok[bid]) continue;
                Vector3 dir = p[tid] - p[bid];
                if (dir.sqrMagnitude < 1e-7f) continue;
                Vector3 axis = dir.normalized;
                OrthonormalBasis(axis, palmOut, palmSide, out Vector3 u, out Vector3 v);
                bool isPinchTip = i <= 1;
                float tipPinch = isPinchTip ? pinch : 0f;
                float r = (i == 0 ? 0.0056f : 0.0046f) * handScale * (1f + tipPinch * 0.18f);
                Color c = Color.Lerp(Yellow, White, tipPinch * 0.45f);
                c.a = 0.86f + tipPinch * 0.14f;
                AddRing3D(p[tid] - axis * (0.0022f * handScale), u, v, r, r, HexSides, 0f, Mathf.PI * 2f,
                          0.00105f * handScale, c, 0.96f, 0.55f + tipPinch * 0.45f, idBase + 40 + i, eyePos);
            }

            // 5) Dorsal knuckle bridge bar connecting index -> middle -> ring -> little proximals.
            if (hasIdxP && hasMidP && hasRingP && hasLitP)
            {
                Vector3 dOff = dorsalOut * (0.0092f * handScale);
                Color kBar = WithAlpha(Cyan, 0.78f);
                float w = 0.00115f * handScale;
                AddWireSegment(p[(int)XRHandJointID.IndexProximal] + dOff,  p[(int)XRHandJointID.MiddleProximal] + dOff, w, kBar, 0.46f, 0.35f, idBase + 46, eyePos);
                AddWireSegment(p[(int)XRHandJointID.MiddleProximal] + dOff, p[(int)XRHandJointID.RingProximal] + dOff,   w, kBar, 0.46f, 0.35f, idBase + 47, eyePos);
                AddWireSegment(p[(int)XRHandJointID.RingProximal] + dOff,   p[(int)XRHandJointID.LittleProximal] + dOff, w, kBar, 0.46f, 0.35f, idBase + 48, eyePos);
            }

            // 6) Elliptical segmented wrist telemetry cuff.
            if (hasWrist)
                BuildWristCuff(wrist, palmFwd, palmSide, palmOut, dorsalOut, handScale, now, side, idBase + 50, eyePos);

            // 7) Inner palm floating hexagonal reticle (responds gently to open hand).
            if (hasPalm)
            {
                bool moveHighlight = SceneMoveActive && side == Handedness.Left;
                BuildPalmReticle(palmCenter, palmFwd, palmSide, palmOut, handScale, _openSmooth[h], now, idBase + 55, eyePos, moveHighlight);
            }

            // 8) Live thumb-index pinch convergence reticle & quantized micro-arc.
            if (hasPinchPair && pinch > 0.03f)
                BuildPinchField(p[(int)XRHandJointID.ThumbTip], p[(int)XRHandJointID.IndexTip], pinch, handScale, now, eyePos, eyeR, eyeU, eyeF, idBase + 60);
        }

        void BuildPalmChassis(Vector3[] p, bool[] ok, Vector3 wrist, Vector3 palmCenter,
                              Vector3 palmFwd, Vector3 palmSide, Vector3 palmOut, Vector3 dorsalOut,
                              float s, float pinch, int idBase)
        {
            // Construct closed anatomical palm perimeter polygon.
            int n = 0;
            Vector3 wristUlnar  = wrist - palmSide * (0.023f * s) + palmFwd * (0.006f * s);
            Vector3 wristRadial = wrist + palmSide * (0.022f * s) + palmFwd * (0.006f * s);
            _palmPerim[n] = wristUlnar;  _palmAxisT[n++] = 0.08f;
            _palmPerim[n] = wristRadial; _palmAxisT[n++] = 0.08f;
            if (ok[(int)XRHandJointID.ThumbMetacarpal]) { _palmPerim[n] = p[(int)XRHandJointID.ThumbMetacarpal]; _palmAxisT[n++] = 0.22f; }
            if (ok[(int)XRHandJointID.ThumbProximal])   { _palmPerim[n] = Vector3.Lerp(p[(int)XRHandJointID.ThumbProximal], palmCenter, 0.24f); _palmAxisT[n++] = 0.38f; }
            if (ok[(int)XRHandJointID.IndexProximal])   { _palmPerim[n] = p[(int)XRHandJointID.IndexProximal]  - palmFwd * (0.006f * s); _palmAxisT[n++] = 0.44f; }
            if (ok[(int)XRHandJointID.MiddleProximal])  { _palmPerim[n] = p[(int)XRHandJointID.MiddleProximal] - palmFwd * (0.006f * s); _palmAxisT[n++] = 0.45f; }
            if (ok[(int)XRHandJointID.RingProximal])    { _palmPerim[n] = p[(int)XRHandJointID.RingProximal]   - palmFwd * (0.006f * s); _palmAxisT[n++] = 0.44f; }
            if (ok[(int)XRHandJointID.LittleProximal])  { _palmPerim[n] = p[(int)XRHandJointID.LittleProximal] - palmFwd * (0.006f * s); _palmAxisT[n++] = 0.42f; }
            if (n < 4) return;

            Vector3 dorsalHub = palmCenter + dorsalOut * (0.0125f * s) + palmFwd * (0.005f * s);
            Vector3 palmarHub = palmCenter + palmOut   * (0.0092f * s) - palmFwd * (0.002f * s);
            Vector3 rimDorsal = dorsalOut * (0.0052f * s);
            Vector3 rimPalmar = palmOut   * (0.0046f * s);

            Color plateCol = Cyan;
            Vector4 uvHub = new Vector4(0.28f, 0f, pinch * 0.15f, idBase);

            for (int i = 0; i < n; i++)
            {
                int j = (i + 1) % n;
                Vector3 aD = _palmPerim[i] + rimDorsal;
                Vector3 bD = _palmPerim[j] + rimDorsal;
                Vector3 aP = _palmPerim[i] + rimPalmar;
                Vector3 bP = _palmPerim[j] + rimPalmar;
                Vector4 uvA = new Vector4(_palmAxisT[i], 0f, pinch * 0.12f, idBase);
                Vector4 uvB = new Vector4(_palmAxisT[j], 0f, pinch * 0.12f, idBase);

                // Dorsal beveled face
                AddShellTri(dorsalHub, aD, bD, dorsalOut, plateCol, uvHub, uvA, uvB);
                // Palmar recessed face
                AddShellTri(palmarHub, bP, aP, palmOut, plateCol, uvHub, uvB, uvA);
                // Chamfered perimeter wall
                Vector3 mid = (_palmPerim[i] + _palmPerim[j]) * 0.5f;
                Vector3 outSide = mid - palmCenter;
                if (outSide.sqrMagnitude < 1e-6f) outSide = palmSide;
                AddShellQuad(aD, bD, bP, aP, outSide, plateCol, uvA, uvB, uvB, uvA);
            }

            // Dorsal circuit conduit lines fanning from wrist -> dorsal hub -> knuckles.
            Vector3 eyePos = _cam != null ? _cam.transform.position : Vector3.zero;
            Vector3 dOffset = dorsalOut * (0.0018f * s);
            Vector3 wDorsal = wrist + dorsalOut * (0.0085f * s);
            Color traceCol = WithAlpha(Cyan, 0.72f);
            float tw = 0.00105f * s;
            AddWireSegment(wDorsal, dorsalHub + dOffset, tw * 1.15f, WithAlpha(Cyan, 0.85f), 0.18f, 0.35f, idBase + 1, eyePos);

            for (int k = 0; k < PalmTraceTargets.Length; k++)
            {
                int tid = (int)PalmTraceTargets[k];
                if (!ok[tid]) continue;
                Vector3 dst = p[tid] + dorsalOut * (0.0092f * s);
                AddWireSegment(dorsalHub + dOffset, dst, tw, traceCol, 0.36f, 0.25f, idBase + 2 + k, eyePos);
            }
        }

        void BuildPhalanx(Vector3 a, Vector3 b, PhalanxSpec ph, Vector3 palmOut, Vector3 palmSide,
                          float s, float pinchCharge, int segId, Vector3 eyePos)
        {
            Vector3 delta = b - a;
            float len = delta.magnitude;
            if (len < 0.003f) return;
            Vector3 axis = delta / len;

            Vector3 p0 = a + axis * (len * ph.InsetA);
            Vector3 p1 = b - axis * (len * ph.InsetB);
            float segLen = Vector3.Distance(p0, p1);
            if (segLen < 0.002f) return;

            OrthonormalBasis(axis, palmOut, palmSide, out Vector3 u, out Vector3 v);

            float r0 = ph.R0 * s;
            float r1 = ph.R1 * s;
            float bevelLen = Mathf.Min(segLen * 0.18f, 0.0028f * s);
            Vector3 p0In = p0 + axis * bevelLen;
            Vector3 p1In = p1 - axis * (ph.IsTip ? bevelLen * 1.45f : bevelLen);
            float rCap0 = r0 * 0.72f;
            float rCap1 = ph.IsTip ? r1 * 0.42f : r1 * 0.72f;

            for (int k = 0; k < HexSides; k++)
            {
                Vector3 radial = u * HexThick[k] + v * HexLat[k];
                _ringA[k]    = p0In + radial * r0;
                _ringB[k]    = p1In + radial * r1;
                _ringCapA[k] = p0   + radial * rCap0;
                _ringCapB[k] = p1   + radial * rCap1;
            }

            Color bodyCol = Cyan;
            Color tipCol  = ph.IsTip ? Yellow : Cyan;
            float tipKind = ph.IsTip ? 1.0f : 0.0f;

            Vector4 uvA    = new Vector4(ph.AxisT0, 0f, pinchCharge * 0.75f, segId);
            Vector4 uvB    = new Vector4(ph.AxisT1, ph.IsTip ? 0.35f : 0f, pinchCharge, segId);
            Vector4 uvCapA = new Vector4(ph.AxisT0, 0f, pinchCharge * 0.65f, segId);
            Vector4 uvCapB = new Vector4(ph.AxisT1, tipKind, pinchCharge, segId);

            for (int k = 0; k < HexSides; k++)
            {
                int kn = (k + 1) % HexSides;
                Vector3 outDir = u * (HexThick[k] + HexThick[kn]) + v * (HexLat[k] + HexLat[kn]);

                // Main tapered body facet
                AddShellQuad(_ringA[k], _ringA[kn], _ringB[kn], _ringB[k], outDir, bodyCol, uvA, uvA, uvB, uvB);
                // Proximal chamfer bevel + cap
                AddShellQuad(_ringCapA[k], _ringCapA[kn], _ringA[kn], _ringA[k], outDir - axis * 0.7f, bodyCol, uvCapA, uvCapA, uvA, uvA);
                AddShellTri(p0, _ringCapA[kn], _ringCapA[k], -axis, bodyCol, uvCapA, uvCapA, uvCapA);
                // Distal chamfer bevel + cap (glowing cyber-yellow stylus tip for distal fingertip phalanges)
                AddShellQuad(_ringB[k], _ringB[kn], _ringCapB[kn], _ringCapB[k], outDir + axis * 0.7f, tipCol, uvB, uvB, uvCapB, uvCapB);
                AddShellTri(p1, _ringCapB[k], _ringCapB[kn], axis, tipCol, uvCapB, uvCapB, uvCapB);
            }

            // Sleek dorsal circuit spine running just outside the flat dorsal armor plate (sin 60° * 0.88 ≈ 0.76).
            Vector3 dorsalLift = -u * (0.0014f * s);
            Vector3 s0 = p0In - u * (r0 * 0.77f) + dorsalLift;
            Vector3 s1 = p1In - u * (r1 * 0.77f) + dorsalLift;
            Color spineCol = Color.Lerp(WithAlpha(Cyan, 0.82f), WithAlpha(Yellow, 0.96f), pinchCharge * 0.85f);
            AddWireSegment(s0, s1, 0.00105f * s, spineCol, (ph.AxisT0 + ph.AxisT1) * 0.5f, 0.32f + pinchCharge * 0.55f, segId, eyePos);
        }

        void BuildJointNodeAndCollar(Vector3 center, Vector3 axis, Vector3 palmOut, Vector3 palmSide,
                                     JointSpec js, float s, float pinchCharge, int segId, Vector3 eyePos)
        {
            OrthonormalBasis(axis, palmOut, palmSide, out Vector3 u, out Vector3 v);

            // Faceted octahedral cyber-joint core sitting inside the mechanical phalanx gap.
            float r = js.Radius * 0.74f * s;
            float h = r * 0.92f;
            Vector3 top = center + axis * h;
            Vector3 bot = center - axis * h;
            Vector3 e0 = center + u * r;
            Vector3 e1 = center + v * r;
            Vector3 e2 = center - u * r;
            Vector3 e3 = center - v * r;

            Color jCol = js.IsKnuckle ? Color.Lerp(Cyan, Yellow, 0.25f + pinchCharge * 0.65f) : Cyan;
            Vector4 uv = new Vector4(js.AxisT, 0.5f, pinchCharge, segId);

            AddShellTri(top, e0, e1, u + v + axis, jCol, uv, uv, uv);
            AddShellTri(top, e1, e2, -u + v + axis, jCol, uv, uv, uv);
            AddShellTri(top, e2, e3, -u - v + axis, jCol, uv, uv, uv);
            AddShellTri(top, e3, e0, u - v + axis, jCol, uv, uv, uv);
            AddShellTri(bot, e1, e0, u + v - axis, jCol, uv, uv, uv);
            AddShellTri(bot, e2, e1, -u + v - axis, jCol, uv, uv, uv);
            AddShellTri(bot, e3, e2, -u - v - axis, jCol, uv, uv, uv);
            AddShellTri(bot, e0, e3, u - v - axis, jCol, uv, uv, uv);

            // Floating 3D hexagonal holographic collar wrapping around the joint.
            float collarR = (js.Radius + 0.0021f) * s;
            Color collarCol = Color.Lerp(WithAlpha(Cyan, js.IsKnuckle ? 0.88f : 0.72f), WithAlpha(Yellow, 0.98f),
                                         js.IsKnuckle ? 0.35f + pinchCharge * 0.55f : pinchCharge * 0.85f);
            float lineW = (js.IsKnuckle ? 0.00115f : 0.00095f) * s;
            float hexAlign = Mathf.PI / 6f;
            AddRing3D(center, u, v, collarR * 0.92f, collarR * 1.12f, HexSides, hexAlign, hexAlign + Mathf.PI * 2f,
                      lineW, collarCol, js.AxisT, 0.38f + pinchCharge * 0.55f, segId, eyePos);
        }

        void BuildWristCuff(Vector3 wrist, Vector3 palmFwd, Vector3 palmSide, Vector3 palmOut, Vector3 dorsalOut,
                            float s, float now, Handedness side, int segId, Vector3 eyePos)
        {
            Vector3 cuffCenter = wrist - palmFwd * (0.013f * s);
            float rx = 0.036f * s; // lateral width
            float ry = 0.025f * s; // dorso-palmar thickness

            // Outer segmented rotating cyan telemetry ring (4 crisp arcs with tech gaps).
            float rot = now * (side == Handedness.Left ? 0.24f : -0.24f);
            Color arcCol = WithAlpha(Cyan, 0.84f);
            float wOuter = 0.00125f * s;
            for (int a = 0; a < 4; a++)
            {
                float a0 = rot + a * (Mathf.PI * 0.5f) + 0.14f;
                float a1 = rot + (a + 1) * (Mathf.PI * 0.5f) - 0.14f;
                AddRing3D(cuffCenter, palmSide, palmOut, rx, ry, 5, a0, a1, wOuter, arcCol, 0.06f, 0.45f, segId + a, eyePos);

                // Precision radial HUD tick at the start of each arc.
                float ca = Mathf.Cos(a0), sa = Mathf.Sin(a0);
                Vector3 pIn  = cuffCenter + palmSide * (ca * rx * 0.96f) + palmOut * (sa * ry * 0.96f);
                Vector3 pOut = cuffCenter + palmSide * (ca * rx * 1.13f) + palmOut * (sa * ry * 1.13f);
                AddWireSegment(pIn, pOut, 0.0010f * s, WithAlpha(Yellow, 0.88f), 0.05f, 0.55f, segId + 10 + a, eyePos);
            }

            // Secondary dorsal cyber-yellow status arc slightly forward on the cuff.
            Vector3 frontCenter = cuffCenter + palmFwd * (0.0075f * s);
            float dorsalCenterAngle = -Mathf.PI * 0.5f; // -palmOut == dorsalOut
            AddRing3D(frontCenter, palmSide, palmOut, rx * 0.94f, ry * 0.94f, 6,
                      dorsalCenterAngle - 0.65f, dorsalCenterAngle + 0.65f,
                      0.00115f * s, WithAlpha(Yellow, 0.90f), 0.10f, 0.60f, segId + 20, eyePos);

            // Tiny breathing Signal Red telemetry pip on the dorsal-ulnar edge (echoes archive panel status).
            float pipPulse = 0.65f + 0.35f * Mathf.Sin(now * 2.8f);
            Vector3 pipCenter = frontCenter + dorsalOut * (ry * 0.98f) - palmSide * (rx * 0.46f);
            Vector3 pipHalf = palmSide * (0.0032f * s);
            AddWireSegment(pipCenter - pipHalf, pipCenter + pipHalf, 0.00155f * s, WithAlpha(Red, 0.92f * pipPulse), 0.09f, 0.80f, segId + 21, eyePos);
        }

        void BuildPalmReticle(Vector3 palmCenter, Vector3 palmFwd, Vector3 palmSide, Vector3 palmOut,
                              float s, float openAmt, float now, int segId, Vector3 eyePos, bool moveHighlight = false)
        {
            Vector3 c = palmCenter + palmOut * (0.0115f * s);
            float vis = moveHighlight ? 1f : 0.48f + 0.52f * openAmt;
            float rScale = moveHighlight ? 1.25f : 1f;
            float rOuter = (0.0145f + 0.0030f * openAmt) * s * rScale;
            float rInner = (0.0068f + 0.0018f * openAmt) * s * rScale;

            // Outer slowly rotating cyan hexagon (bright cyber-yellow while coupled to scene move).
            float aOuter = now * (moveHighlight ? 1.4f : 0.30f);
            Color outerCol = moveHighlight ? WithAlpha(Yellow, 0.98f) : WithAlpha(Cyan, 0.74f * vis);
            AddRing3D(c, palmSide, palmFwd, rOuter, rOuter, 6, aOuter, aOuter + Mathf.PI * 2f,
                      0.00105f * s, outerCol, 0.30f, moveHighlight ? 0.85f : 0.45f, segId, eyePos);

            // Inner counter-rotating cyber-yellow diamond.
            float aInner = -now * (moveHighlight ? 2.1f : 0.45f);
            Color innerCol = moveHighlight ? WithAlpha(Color.Lerp(Yellow, White, 0.5f), 0.98f) : WithAlpha(Yellow, 0.88f * vis);
            AddRing3D(c + palmOut * (0.0012f * s), palmSide, palmFwd, rInner, rInner, 4, aInner, aInner + Mathf.PI * 2f,
                      0.00105f * s, innerCol, 0.32f, moveHighlight ? 0.95f : 0.65f, segId + 1, eyePos);

            // 4 tiny corner ticks echoing PanelWidgets corner brackets.
            Color tickCol = moveHighlight ? WithAlpha(Yellow, 0.92f) : WithAlpha(Cyan, 0.68f * vis);
            for (int k = 0; k < 4; k++)
            {
                float a = Mathf.PI * 0.25f + k * (Mathf.PI * 0.5f);
                Vector3 dir = palmSide * Mathf.Cos(a) + palmFwd * Mathf.Sin(a);
                AddWireSegment(c + dir * (rOuter * 1.10f), c + dir * (rOuter * 1.32f),
                               0.0009f * s, tickCol, 0.31f, moveHighlight ? 0.75f : 0.40f, segId + 2 + k, eyePos);
            }
        }

        void BuildPinchField(Vector3 thumbTip, Vector3 indexTip, float pinch, float s, float now,
                             Vector3 eyePos, Vector3 eyeR, Vector3 eyeU, Vector3 eyeF, int segId)
        {
            Vector3 mid = (thumbTip + indexTip) * 0.5f;
            Vector3 span = indexTip - thumbTip;
            float dist = span.magnitude;

            // 1) Quantized holographic micro-arc bridging thumb and index tips while approaching pinch.
            if (dist > 0.006f)
            {
                Vector3 dir = span / dist;
                Vector3 perp = Vector3.Cross(dir, eyeF);
                if (perp.sqrMagnitude < 1e-5f) perp = eyeU;
                perp.Normalize();
                Vector3 perp2 = Vector3.Cross(dir, perp).normalized;

                float stepT = Mathf.Floor(now * 14f);
                float jitterAmp = dist * 0.095f * (1f - pinch * 0.55f);
                _arcPts[0] = thumbTip;
                _arcPts[4] = indexTip;
                for (int k = 1; k <= 3; k++)
                {
                    float f = k * 0.25f;
                    float j1 = Hash01(k * 13.7f + stepT * 1.9f + segId) - 0.5f;
                    float j2 = Hash01(k * 29.3f + stepT * 2.7f + segId) - 0.5f;
                    _arcPts[k] = Vector3.Lerp(thumbTip, indexTip, f)
                               + perp * (j1 * jitterAmp * 2f)
                               + perp2 * (j2 * jitterAmp * 1.4f);
                }
                Color arcCol = Color.Lerp(WithAlpha(Cyan, 0.72f * pinch), WithAlpha(Yellow, 0.96f), pinch);
                float arcW = (0.00095f + 0.00065f * pinch) * s;
                for (int k = 0; k < 4; k++)
                    AddWireSegment(_arcPts[k], _arcPts[k + 1], arcW, arcCol, 0.95f, 0.55f + pinch * 0.45f, segId + k, eyePos);
            }

            // 2) Converging billboard reticle at the pinch midpoint that shrinks and heats to cyber-yellow.
            float retR = Mathf.Lerp(0.0155f, 0.0046f, pinch) * s;
            Color retCol = Color.Lerp(WithAlpha(Cyan, 0.85f * pinch), WithAlpha(Yellow, 0.98f), pinch);
            float spin = now * (1.2f + pinch * 2.4f);
            AddRing3D(mid, eyeR, eyeU, retR, retR, 6, spin, spin + Mathf.PI * 2f,
                      (0.00105f + 0.00045f * pinch) * s, retCol, 0.98f, 0.60f + pinch * 0.40f, segId + 6, eyePos);

            // 3) Crisp pinch-lock inner diamond when the fingers close into contact.
            if (pinch > 0.72f)
            {
                float lockAmt = Mathf.InverseLerp(0.72f, 1.0f, pinch);
                float lockR = (0.0028f + 0.0016f * lockAmt) * s;
                Color lockCol = Color.Lerp(Yellow, White, lockAmt * 0.65f);
                lockCol.a = lockAmt;
                AddRing3D(mid, eyeR, eyeU, lockR, lockR, 4, -spin * 0.7f, -spin * 0.7f + Mathf.PI * 2f,
                          0.00135f * s, lockCol, 1.0f, 1.0f, segId + 7, eyePos);
            }
        }

        void AddRing3D(Vector3 center, Vector3 u, Vector3 v, float rx, float ry, int segs,
                       float a0, float a1, float halfWidth, Color col, float alongT, float glowBoost, int segId, Vector3 eyePos)
        {
            float step = (a1 - a0) / segs;
            Vector3 prev = center + u * (Mathf.Cos(a0) * rx) + v * (Mathf.Sin(a0) * ry);
            for (int k = 1; k <= segs; k++)
            {
                float a = a0 + step * k;
                Vector3 next = center + u * (Mathf.Cos(a) * rx) + v * (Mathf.Sin(a) * ry);
                AddWireSegment(prev, next, halfWidth, col, alongT, glowBoost, segId, eyePos);
                prev = next;
            }
        }

        void AddWireSegment(Vector3 a, Vector3 b, float halfWidth, Color col,
                            float alongT, float glowBoost, int segId, Vector3 eyePos)
        {
            Vector3 dir = b - a;
            if (dir.sqrMagnitude < 1e-10f) return;
            Vector3 mid = (a + b) * 0.5f;
            Vector3 view = mid - eyePos;
            if (view.sqrMagnitude < 1e-6f) view = Vector3.forward;
            Vector3 side = Vector3.Cross(dir, view);
            if (side.sqrMagnitude < 1e-10f) side = Vector3.Cross(dir, Vector3.up);
            if (side.sqrMagnitude < 1e-10f) side = Vector3.right;
            side = side.normalized * halfWidth;

            int i = _wireVerts.Count;
            _wireVerts.Add(a - side);
            _wireVerts.Add(a + side);
            _wireVerts.Add(b + side);
            _wireVerts.Add(b - side);

            _wireCols.Add(col);
            _wireCols.Add(col);
            _wireCols.Add(col);
            _wireCols.Add(col);

            _wireUvs.Add(new Vector4(-1f, alongT, glowBoost, segId));
            _wireUvs.Add(new Vector4( 1f, alongT, glowBoost, segId));
            _wireUvs.Add(new Vector4( 1f, alongT, glowBoost, segId));
            _wireUvs.Add(new Vector4(-1f, alongT, glowBoost, segId));

            _wireTris.Add(i); _wireTris.Add(i + 1); _wireTris.Add(i + 2);
            _wireTris.Add(i); _wireTris.Add(i + 2); _wireTris.Add(i + 3);
        }

        // Adds a flat-faceted shell triangle guaranteed to face outward for both left and right hands.
        void AddShellTri(Vector3 a, Vector3 b, Vector3 c, Vector3 outwardHint, Color col,
                         Vector4 uvA, Vector4 uvB, Vector4 uvC)
        {
            Vector3 n = Vector3.Cross(b - a, c - a);
            if (n.sqrMagnitude < 1e-12f) return;
            if (Vector3.Dot(n, outwardHint) < 0f)
            {
                Vector3 tmp = b; b = c; c = tmp;
                Vector4 uvTmp = uvB; uvB = uvC; uvC = uvTmp;
                n = -n;
            }
            n.Normalize();

            int i = _shellVerts.Count;
            _shellVerts.Add(a); _shellVerts.Add(b); _shellVerts.Add(c);
            _shellNorms.Add(n); _shellNorms.Add(n); _shellNorms.Add(n);
            _shellCols.Add(col); _shellCols.Add(col); _shellCols.Add(col);
            _shellUvs.Add(uvA); _shellUvs.Add(uvB); _shellUvs.Add(uvC);
            _shellTris.Add(i); _shellTris.Add(i + 1); _shellTris.Add(i + 2);
        }

        void AddShellQuad(Vector3 a, Vector3 b, Vector3 c, Vector3 d, Vector3 outwardHint, Color col,
                          Vector4 uvA, Vector4 uvB, Vector4 uvC, Vector4 uvD)
        {
            Vector3 n = Vector3.Cross(b - a, c - a);
            if (n.sqrMagnitude < 1e-12f) n = Vector3.Cross(c - a, d - a);
            if (n.sqrMagnitude < 1e-12f) return;
            bool flip = Vector3.Dot(n, outwardHint) < 0f;
            if (flip) n = -n;
            n.Normalize();

            int i = _shellVerts.Count;
            _shellVerts.Add(a); _shellVerts.Add(b); _shellVerts.Add(c); _shellVerts.Add(d);
            _shellNorms.Add(n); _shellNorms.Add(n); _shellNorms.Add(n); _shellNorms.Add(n);
            _shellCols.Add(col); _shellCols.Add(col); _shellCols.Add(col); _shellCols.Add(col);
            _shellUvs.Add(uvA); _shellUvs.Add(uvB); _shellUvs.Add(uvC); _shellUvs.Add(uvD);

            if (!flip)
            {
                _shellTris.Add(i); _shellTris.Add(i + 1); _shellTris.Add(i + 2);
                _shellTris.Add(i); _shellTris.Add(i + 2); _shellTris.Add(i + 3);
            }
            else
            {
                _shellTris.Add(i); _shellTris.Add(i + 2); _shellTris.Add(i + 1);
                _shellTris.Add(i); _shellTris.Add(i + 3); _shellTris.Add(i + 2);
            }
        }

        static void OrthonormalBasis(Vector3 axis, Vector3 prefUp, Vector3 fallbackUp, out Vector3 u, out Vector3 v)
        {
            u = prefUp - axis * Vector3.Dot(prefUp, axis);
            if (u.sqrMagnitude < 1e-5f) u = fallbackUp - axis * Vector3.Dot(fallbackUp, axis);
            if (u.sqrMagnitude < 1e-5f) u = Vector3.Cross(axis, Mathf.Abs(axis.y) < 0.9f ? Vector3.up : Vector3.right);
            u.Normalize();
            v = Vector3.Cross(axis, u);
            if (v.sqrMagnitude < 1e-6f) v = Vector3.right;
            else v.Normalize();
        }

        static Color WithAlpha(Color c, float a) => new Color(c.r, c.g, c.b, a);

        static float Hash01(float x)
        {
            float s = Mathf.Sin(x * 12.9898f) * 43758.5453f;
            return s - Mathf.Floor(s);
        }
    }
}
