using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR;
using UnityEngine.XR.Hands;
using PinchDrop.Core;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Hand input for OpenXR. Ports StageRenderer.pinch(): thumb-tip to index-tip distance is the
    /// pinch gap, and the palm frame is rebuilt from the wrist, middle knuckle and the two outer
    /// knuckles exactly as the visionOS build does, so Choreography sees the same numbers.
    ///
    /// Falls back to controllers (grip = pinch) when hand tracking is absent or denied, which is the
    /// documented behaviour for Virtual Desktop sessions without hand tracking.
    /// </summary>
    public sealed class HandInput
    {
        readonly Transform _origin;
        readonly bool _allowControllers;
        XRHandSubsystem _subsystem;
        InputDevice _controller;
        InputDevice _leftController;
        readonly List<XRHandSubsystem> _found = new List<XRHandSubsystem>();

        public bool HandTrackingAvailable { get { EnsureSubsystem(); return _subsystem != null && _subsystem.running; } }

        float _nextRefresh;

        /// <summary>
        /// The subsystem does not exist yet when the app is constructed (Awake runs before the XR
        /// session), so a one-shot Refresh() in the constructor left hand tracking permanently dead.
        /// Retry until a running subsystem shows up, then stop.
        /// </summary>
        void EnsureSubsystem()
        {
            if (_subsystem != null && _subsystem.running) return;
            if (Time.unscaledTime < _nextRefresh) return;
            _nextRefresh = Time.unscaledTime + 2f;
            Refresh();
        }
        public bool UsingControllers { get; private set; }

        /// <summary>Hands the provider currently reports as tracked; 0 means gesture input is dead
        /// and the caller should offer a non-gesture path.</summary>
        public int TrackedHands
        {
            get
            {
                if (!HandTrackingAvailable) return 0;
                int n = 0;
                if (_subsystem.leftHand.isTracked) n++;
                if (_subsystem.rightHand.isTracked) n++;
                return n;
            }
        }

        /// <summary>One-line state for the periodic diagnostic log.</summary>
        public string Describe()
        {
            if (!HandTrackingAvailable) return UsingControllers ? "none/controllers" : "none";
            return $"{TrackedHands}/2";
        }

        public HandInput(Transform xrOrigin, bool allowControllers)
        {
            _origin = xrOrigin;
            _allowControllers = allowControllers;
            Refresh();
        }

        public void Refresh()
        {
            _found.Clear();
            SubsystemManager.GetSubsystems(_found);
            _subsystem = null;
            foreach (var s in _found)
            {
                if (!s.running)
                {
                    try { s.Start(); } catch { /* provider not ready; keep looking */ }
                }
                if (s.running) { _subsystem = s; break; }
            }
            UsingControllers = !HandTrackingAvailable;
        }

        /// <summary>World-space pinch sample, or null when neither hands nor controllers report.</summary>
        public PinchSample? Sample()
        {
            if (HandTrackingAvailable)
            {
                XRHand right;
                // A hand the provider reports as tracked owns the input even when its fingertips are
                // unknown this frame: falling through to the controller there is what turned "hand
                // out of the tracking volume" into a phantom pinch.
                if (_subsystem.TryGetHand(Handedness.Right, out right) && right.isTracked)
                    return SampleHand(right);
            }
            if (_allowControllers) return SampleController();
            return null;
        }

        /// <summary>
        /// One hand, chosen by the caller. The archive panel sits to the viewer's left, so the hand
        /// that reaches it is usually the left one: Sample() has always been right-hand-or-controller.
        /// </summary>
        public PinchSample? Sample(Handedness side)
        {
            if (HandTrackingAvailable)
            {
                XRHand hand;
                if (_subsystem.TryGetHand(side, out hand) && hand.isTracked)
                    return SampleHand(hand);
            }
            if (side == Handedness.Right && _allowControllers) return SampleController();
            if (side == Handedness.Left && !HandTrackingAvailable && _allowControllers) return SampleController(XRNode.LeftHand, ref _leftController);
            return null;
        }

        public const int JointSlots = 32;

        /// <summary>World-space joint positions, indexed by (int)XRHandJointID. Used by the hands.</summary>
        public bool TryGetJoints(Handedness side, Vector3[] world, bool[] valid)
        {
            EnsureSubsystem();
            for (int i = 0; i < JointSlots; i++) valid[i] = false;
            if (_subsystem == null || !_subsystem.running) return false;
            XRHand hand;
            if (!_subsystem.TryGetHand(side, out hand) || !hand.isTracked) return false;

            int first = (int)XRHandJointID.BeginMarker + 1;
            int last = (int)XRHandJointID.EndMarker;
            for (int id = first; id < last && id < JointSlots; id++)
            {
                var joint = hand.GetJoint((XRHandJointID)id);
                if (!joint.TryGetPose(out Pose pose)) continue;
                world[id] = _origin.TransformPoint(pose.position);
                valid[id] = true;
            }
            return true;
        }

        /// <summary>Palm joint pose: the hand's own orientation, which is stable enough to drive a drag.</summary>
        public bool TryGetPalmPose(Handedness side, out Vector3 position, out Quaternion rotation)
        {
            position = Vector3.zero;
            rotation = Quaternion.identity;
            EnsureSubsystem();
            if (_subsystem == null || !_subsystem.running) return false;
            XRHand hand;
            if (!_subsystem.TryGetHand(side, out hand) || !hand.isTracked) return false;
            var joint = hand.GetJoint(XRHandJointID.Palm);
            if (!joint.TryGetPose(out Pose pose)) return false;
            position = _origin.TransformPoint(pose.position);
            rotation = _origin.rotation * pose.rotation;
            return true;
        }

        /// <summary>Stable world-space anchor for translating the scene (palm joint, wrist/knuckle midpoint, or controller).</summary>
        public bool TryGetMoveAnchor(Handedness side, out Vec3 worldPos)
        {
            worldPos = Vec3.Zero;
            if (HandTrackingAvailable)
            {
                XRHand hand;
                if (_subsystem.TryGetHand(side, out hand) && hand.isTracked)
                {
                    if (TryPose(hand, XRHandJointID.Palm, out Vector3 palm))
                    {
                        worldPos = ToCore(palm);
                        return true;
                    }
                    if (TryPose(hand, XRHandJointID.Wrist, out Vector3 wrist) &&
                        TryPose(hand, XRHandJointID.MiddleProximal, out Vector3 middle))
                    {
                        worldPos = ToCore(Vector3.Lerp(wrist, middle, 0.54f));
                        return true;
                    }
                    return false;
                }
            }
            if (_allowControllers)
            {
                PinchSample? sample = side == Handedness.Left
                    ? SampleController(XRNode.LeftHand, ref _leftController)
                    : SampleController(XRNode.RightHand, ref _controller);
                if (sample.HasValue)
                {
                    worldPos = sample.Value.Center;
                    return true;
                }
            }
            return false;
        }

        PinchSample? SampleHand(XRHand hand)
        {
            if (!hand.isTracked) return null;

            // Fingertips first: they are what the pinch is measured from, and they are the first
            // joints the provider stops reporting when the hand leaves the tracking volume.
            bool gapKnown = TryPose(hand, XRHandJointID.ThumbTip, out Vector3 thumb);
            gapKnown &= TryPose(hand, XRHandJointID.IndexTip, out Vector3 index);
            float gap = gapKnown ? Vector3.Distance(thumb, index) : 0f;

            PalmPose? palm = null;
            if (TryPose(hand, XRHandJointID.Wrist, out Vector3 wrist) &&
                TryPose(hand, XRHandJointID.MiddleProximal, out Vector3 middle) &&
                TryPose(hand, XRHandJointID.IndexProximal, out Vector3 radial) &&
                TryPose(hand, XRHandJointID.LittleProximal, out Vector3 ulnar))
            {
                Vector3 along = middle - wrist;
                Vector3 normal = Vector3.Cross(radial - ulnar, along);
                if (normal.sqrMagnitude > 1e-8f)
                {
                    Vector3 outward = normal.normalized;
                    Vector3 center = wrist + along * 0.57f + outward * 0.021f;
                    palm = new PalmPose(ToCore(center), ToCore(outward));
                }
            }

            if (!gapKnown)
            {
                // No fingertip pose: the hand is at the edge of the tracking volume or the tips are
                // hidden. Report it with Gap = null rather than inventing a closed pinch - the
                // choreography holds its latched state on a sample like this and does nothing else.
                if (!palm.HasValue) return null;
                return new PinchSample
                {
                    Center = palm.Value.Center,
                    Tip = palm.Value.Center,
                    Gap = null,
                    Palm = palm
                };
            }

            return new PinchSample
            {
                Center = ToCore((thumb + index) * 0.5f),
                Tip = ToCore(index),
                Gap = gap,
                Palm = palm
            };
        }

        PinchSample? SampleController() => SampleController(XRNode.RightHand, ref _controller);

        PinchSample? SampleController(XRNode node, ref InputDevice dev)
        {
            if (!dev.isValid)
                dev = InputDevices.GetDeviceAtXRNode(node);
            if (!dev.isValid) return null;
            if (dev.TryGetFeatureValue(CommonUsages.isTracked, out bool tracked) && !tracked)
                return null;
            // Grip is the whole pinch on the controller path. A hand-tracking runtime also claims
            // XRNode.RightHand with an aim device that has no grip at all; the old code ignored the
            // return value and read 0, which is "fully squeezed" in the lerp below - a phantom pinch
            // exactly when the hand went out of view and the sample fell back to this device.
            if (!dev.TryGetFeatureValue(CommonUsages.grip, out float grip)) return null;
            if (!dev.TryGetFeatureValue(CommonUsages.devicePosition, out Vector3 pos) ||
                !dev.TryGetFeatureValue(CommonUsages.deviceRotation, out Quaternion rot))
                return null;
            Vector3 world = _origin.TransformPoint(pos);
            Vector3 forward = _origin.rotation * (rot * Vector3.forward);
            Vector3 up = _origin.rotation * (rot * Vector3.up);
            return new PinchSample
            {
                Center = ToCore(world),
                Tip = ToCore(world + forward * 0.02f),
                Gap = Mathf.Lerp(0.09f, 0.01f, Mathf.Clamp01(grip)),
                Palm = new PalmPose(ToCore(world + forward * 0.05f), ToCore(up))
            };
        }

        bool TryPose(XRHand hand, XRHandJointID id, out Vector3 world)
        {
            world = Vector3.zero;
            var joint = hand.GetJoint(id);
            if (!joint.TryGetPose(out Pose pose)) return false;
            world = _origin.TransformPoint(pose.position);
            return true;
        }

        public static Vec3 ToCore(Vector3 v) => new Vec3(v.x, v.y, v.z);
        public static Vector3 ToUnity(Vec3 v) => new Vector3(v.X, v.Y, v.Z);
        public static Mat4 ToCore(Matrix4x4 m) => new Mat4
        {
            M00 = m.m00, M01 = m.m01, M02 = m.m02, M03 = m.m03,
            M10 = m.m10, M11 = m.m11, M12 = m.m12, M13 = m.m13,
            M20 = m.m20, M21 = m.m21, M22 = m.m22, M23 = m.m23,
            M30 = m.m30, M31 = m.m31, M32 = m.m32, M33 = m.m33,
        };
        public static Matrix4x4 ToUnity(Mat4 m) => new Matrix4x4(
            new Vector4(m.M00, m.M10, m.M20, m.M30),
            new Vector4(m.M01, m.M11, m.M21, m.M31),
            new Vector4(m.M02, m.M12, m.M22, m.M32),
            new Vector4(m.M03, m.M13, m.M23, m.M33));
    }
}
