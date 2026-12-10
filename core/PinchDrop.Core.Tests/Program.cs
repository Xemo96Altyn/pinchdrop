using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;

namespace PinchDrop.Core.Tests
{
    /// <summary>
    /// Self-contained test runner (no NuGet, so it builds offline):
    ///   dotnet run --project core/PinchDrop.Core.Tests -- unity/Project/Assets/StreamingAssets/scenes/autumn.pds
    /// Covers the reveal curve, the pinch state machine (mirroring the original Swift
    /// PhotoPickupChecks regression) and the PDS reader against golden values.
    /// </summary>
    internal static class Program
    {
        static int _failed;

        static int Main(string[] args)
        {
            TestRevealCurve();
            TestRevealPlacement();
            TestPinchRegression();
            TestSceneMover();
            TestSplatBudgetController();
            TestConfigParsing();
            TestTrackingFilter();
            TestPdsLayout();
            TestProbe();
            if (args.Length > 0) TestPds(args[0]);
            Console.WriteLine(_failed == 0 ? "ALL TESTS PASSED" : $"{_failed} TEST(S) FAILED");
            return _failed == 0 ? 0 : 1;
        }

        static void Check(bool cond, string what)
        {
            if (!cond) { _failed++; Console.WriteLine("FAIL  " + what); }
            else Console.WriteLine("ok    " + what);
        }

        static void Near(float a, float b, float eps, string what) =>
            Check(Math.Abs(a - b) <= eps, $"{what} ({a:0.#####} vs {b:0.#####})");

        // ---------------------------------------------------------------- reveal

        static void TestRevealCurve()
        {
            var cfg = new ChoreographyConfig();
            var head = Mat4.Identity;
            head.Translation = new Vec3(0, 1.6f, 0);
            var points = new List<Vec3> { new Vec3(0.1f, 0.2f, -0.5f), new Vec3(-0.3f, 0, -1f) };
            var r = new Reveal(new Vec3(0.2f, 1.0f, -0.4f), head, points, 10.0, cfg);

            Near(r.Progress(10.0), 0f, 1e-6f, "progress at seed time is 0");
            Near(r.Progress(10.0 + 1.95), 1f, 1e-6f, "progress after revealSeconds is 1");
            Near(r.Progress(20), 1f, 1e-6f, "progress clamps at 1");

            // scale(0) = 0.027, scale(1) = 1 by construction of the normalised curve
            var m0 = r.Model(10.0, Vec3.Zero);
            Near(m0.Column0.Length, cfg.FinalScale * 0.027f, 1e-5f, "start scale factor");
            var m1 = r.Model(10.0 + cfg.RevealSeconds, Vec3.Zero);
            Near(m1.Column0.Length, cfg.FinalScale, 1e-4f, "final scale factor");

            // monotonic growth
            float last = -1f;
            bool mono = true;
            for (int i = 0; i <= 40; i++)
            {
                float s = r.Model(10.0 + i * 0.05, Vec3.Zero).Column0.Length;
                if (s < last - 1e-6f) mono = false;
                last = s;
            }
            Check(mono, "growth is monotonic");

            // position at t=1 lands on the destination: seed + (dest - seed) * 1
            var pos1 = m1.Translation;
            Near(Vec3.Distance(pos1, r.FinalModel.Translation), 0f, 1e-4f, "settles at final slot");
            Near(Vec3.Distance(r.FinalModel.Translation, new Vec3(0, 1.6f, -0.36f)), 0f, 1e-4f,
                 "final slot is 0.36 m in front of the head");
        }

        static void TestRevealPlacement()
        {
            var cfg = new ChoreographyConfig();
            var head = Quat.AxisAngle(new Vec3(0, 1, 0), 0.7f).ToMatrix();
            head.Translation = new Vec3(0.3f, 1.7f, 0.2f);
            var r = new Reveal(Vec3.Zero, head, new List<Vec3>(), 0, cfg);
            Vec3 fwd = Vec3.Normalize(new Vec3(-head.Column2.X, 0, -head.Column2.Z));
            Vec3 expect = head.Translation + fwd * cfg.FinalDistance;
            Near(Vec3.Distance(expect, r.FinalModel.Translation), 0f, 1e-4f, "placement follows head yaw");
            Vec3 off = r.PlacementOffset(0.5f, -0.25f);
            Near(off.Y, 0.5f, 1e-6f, "height offset is world-up");
            Check(Math.Abs(off.Length) > 0.5f, "depth offset applies along the release forward axis");

            // Steep downward pitch (looking down at pinching hands) must still face the viewer's yaw
            // rather than collapsing to world -Z.
            var pitched = (Quat.AxisAngle(new Vec3(0, 1, 0), 1.1f) *
                           Quat.AxisAngle(new Vec3(1, 0, 0), -(float)(Math.PI * 0.495))).ToMatrix();
            var rp = new Reveal(Vec3.Zero, pitched, new List<Vec3>(), 0, cfg);
            Vec3 expectYawFwd = Quat.AxisAngle(new Vec3(0, 1, 0), 1.1f).Rotate(new Vec3(0, 0, -1));
            Near(Vec3.Dot(rp.Forward, expectYawFwd), 1f, 1e-3f, "steep pitch preserves horizontal yaw");
        }

        // ---------------------------------------------------------------- state machine

        static void TestPinchRegression()
        {
            var cfg = new ChoreographyConfig();
            var colors = PhotoColors.Neutral(0.75f);
            var dance = new Choreography(colors, cfg);
            var head = Mat4.Identity;
            head.Translation = new Vec3(0, 1, 0);
            Guid anchor = Guid.Parse("11111111-1111-1111-1111-111111111111");
            var phone = PhonePose.Create(Mat4.Identity, new Vec3(0, 1, 0), 0.069f, false, anchor);
            var samples = new List<Vec3> { new Vec3(0, 0, -1) };
            // In front of the wearer's head (head at 0,1,0 looking down -Z): the pinch gate rejects
            // anything that is not out in front where the floating photo lives.
            var handPos = new Vec3(0.12f, 0.92f, -0.45f);

            void Step(double t, float gap, PhonePose? ph)
            {
                var hand = new PinchSample { Center = handPos, Tip = handPos, Gap = gap, Palm = null };
                dance.Step(hand, ph, head, samples, t);
            }
            // Hand tracked, no fingertip poses: at the edge of the tracking volume, or tips hidden.
            void StepOccluded(double t, PhonePose? ph)
            {
                var hand = new PinchSample { Center = handPos, Tip = handPos, Gap = null, Palm = null };
                dance.Step(hand, ph, head, samples, t);
            }
            void StepNoHand(double t, PhonePose? ph) => dance.Step(null, ph, head, samples, t);

            const float open = 0.065f, pinch = 0.01f;

            Step(0, open, phone);
            Step(0.02, pinch, null);
            Check(!dance.IsTransferring, "pinch without a phone in view does not start a transfer");

            Step(0.04, open, phone);
            Step(0.06, pinch, phone);
            Check(dance.IsTransferring, "open then pinch with the photo tracked starts the transfer");

            // The hand leaves the tracking volume mid-transfer. That is neither a pinch nor a release:
            // the pinch that was already fixed stays latched and the dots keep flying to the point it
            // was last seen at. There is no handGrace any more - losing the hand cancelled this after
            // 0.16 s before.
            Step(0.10, pinch, phone);
            for (int i = 1; i <= 25; i++) StepNoHand(0.10 + i * 0.04, phone);
            Check(dance.IsTransferring, "the hand leaving the tracking volume keeps a latched pinch");
            for (int i = 1; i <= 5; i++) StepOccluded(1.10 + i * 0.04, phone);
            Check(dance.IsTransferring, "a hand with no fingertip poses is neither a pinch nor a release");

            // A hand that was never pinching and leaves the frame does nothing at all: no pinch, no
            // dots, and a gap-less sample cannot close one either.
            dance.Reset();
            Step(2.0, open, phone);
            StepOccluded(2.04, phone);
            Check(!dance.IsTransferring, "a gap-less hand on its own does not close a pinch");
            StepNoHand(2.10, phone);
            Check(!dance.IsTransferring && dance.Reveal == null,
                  "losing a hand that is not pinching does nothing");
            Check(dance.Step(null, phone, head, samples, 2.2).Count == 0, "no hand, no dots");

            // Sensitivity: 20 mm of thumb-index gap is no longer a pinch, 14 mm is. The threshold is
            // contact (10 mm of joint-space distance on this runtime) plus the 5 mm of slack asked for.
            dance.Reset();
            Step(3.0, open, phone);
            Step(3.04, 0.020f, phone);
            Check(!dance.IsTransferring, "a 20 mm gap does not commit the pinch");
            Step(3.08, 0.014f, phone);
            Check(dance.IsTransferring, "a 14 mm gap (touch + 5 mm) commits the pinch");

            // A pinch at the wearer's own face must start nothing: that is the headset-strap report.
            dance.Reset();
            Step(3.5, open, phone);
            var atFace = new PinchSample
            {
                Center = new Vec3(0.03f, 0.96f, 0.11f), Tip = new Vec3(0.03f, 0.96f, 0.11f),
                Gap = 0.008f, Palm = null
            };
            dance.Step(atFace, phone, head, samples, 3.54);
            Check(!dance.IsTransferring, "a pinch at the headset strap starts no transfer");

            // A pinch alone, without an open hand before it, never arms the gesture.
            dance.Reset();
            Step(2.4, pinch, phone);
            Check(!dance.IsTransferring, "a pinch alone does not re-arm the gesture");

            Step(2.46, open, phone);
            Step(2.50, pinch, phone);
            Step(2.54, pinch, null);
            Step(2.58, pinch, phone);
            Check(dance.IsTransferring, "photo dropped for less than imageGrace keeps the transfer");

            // rotate the phone a quarter turn: the source pose guard must cancel
            var quarter = Quat.AxisAngle(new Vec3(0, 1, 0), (float)Math.PI / 2).ToMatrix();
            var rotated = PhonePose.Create(quarter, new Vec3(0, 1, 0), 0.069f, false, anchor);
            Step(2.62, pinch, rotated);
            Check(!dance.IsTransferring, "photo rotating away cancels the transfer");

            Step(2.66, open, phone);
            Step(2.70, pinch, phone);
            Step(2.74, open, phone);
            Check(!dance.IsTransferring && dance.Reveal == null,
                  "releasing within minimumHold only re-arms");

            // full happy path: the original keeps transferring to the palm even if the hand opens
            // early; the reveal waits for the receipt plus the pause. Opening early must not reveal
            // at the moment of opening.
            Step(2.78, pinch, phone);
            bool revealedOnOpen = false;
            for (int i = 1; i <= 100; i++)
            {
                double t = 2.78 + i * 0.04;
                bool wasOpen = t - 2.78 > 0.5;
                Step(t, wasOpen ? open : pinch, t - 2.78 > 1 ? (PhonePose?)null : phone);
                if (wasOpen && dance.Reveal != null && i == 13) revealedOnOpen = true;
            }
            Check(!revealedOnOpen, "opening before the palm has received does not reveal immediately");
            Check(dance.Reveal != null, "the transfer completes into the palm even if the hand opened early");
            Check(!dance.IsTransferring && !dance.HasReceived, "state settles into the reveal");

            // re-run cleanly and hold the pinch long enough
            dance.Reset();
            Step(10.0, open, phone);
            Step(10.04, pinch, phone);
            for (int i = 1; i <= 90; i++) Step(10.04 + i * 0.04, pinch, phone);
            Check(dance.HasReceived || dance.Reveal != null, "dots reach the palm while pinching");
            for (int i = 1; i <= 12; i++) Step(13.64 + i * 0.04, open, phone);
            Check(dance.Reveal != null, "opening the hand after receipt reveals the scene");
            double opened = 13.64 + 12 * 0.04;
            if (dance.Reveal != null)
                Check(dance.Reveal.Progress(opened + 1.0) > 0 && dance.Reveal.Progress(opened + 1.0) <= 1,
                      "reveal progress advances after opening");

            // A frozen pinch still finishes: the dots land on the point the fingers were last seen
            // at, and the receipt reveals as soon as the hand comes back open.
            dance.Reset();
            Step(20.0, open, phone);
            Step(20.04, pinch, phone);
            for (int i = 1; i <= 40; i++) StepNoHand(20.04 + i * 0.04, phone);
            Check(dance.IsTransferring, "1.6 s without a hand keeps the transfer");
            for (int i = 1; i <= 60; i++) StepOccluded(21.64 + i * 0.04, phone);
            Check(dance.HasReceived || dance.Reveal != null,
                  "the dots arrive even though the hand never came back");
            Step(24.1, open, phone);
            Check(dance.Reveal != null, "the latched pinch reveals when the hand reports again");
        }

        static void TestSceneMover()
        {
            var mover = new SceneMover
            {
                PinchIn = 0.015f,
                PinchOut = 0.038f,
                Gain = 1.0f,
                SmoothSeconds = 0f,
                LostGraceSeconds = 0.25f,
                MinHeadDistance = 0.16f,
                MaxStepMeters = 0.35f
            };
            var headPos = new Vec3(0f, 1.6f, 0f);
            var rightFar = new Vec3(0.25f, 1.35f, -0.40f);
            var rightNearHead = new Vec3(0.05f, 1.60f, -0.05f);
            PinchSample MakeRight(float? gap, Vec3 pos) => new PinchSample { Center = pos, Tip = pos, Gap = gap };

            bool eng, rel;

            // 1. Inactive when canMove == false; cannot engage without arming (open hand first).
            mover.Step(false, MakeRight(0.010f, rightFar), false, new Vec3(-0.2f, 1.2f, -0.4f), false, headPos, 0.014f, out eng, out rel);
            Check(!mover.IsActive && !eng && !rel, "scene mover stays inactive when canMove is false");

            mover.Step(true, MakeRight(0.010f, rightFar), false, new Vec3(-0.2f, 1.2f, -0.4f), false, headPos, 0.014f, out eng, out rel);
            Check(!mover.IsActive && !eng, "scene mover does not engage before right hand was seen open");

            // Arm with open right hand.
            mover.Step(true, MakeRight(0.060f, rightFar), false, new Vec3(-0.2f, 1.2f, -0.4f), false, headPos, 0.014f, out eng, out rel);
            Check(!mover.IsActive, "open hand arms without engaging");

            // 2. Blocked when rightBlocked, leftBlocked, or too close to head.
            mover.Step(true, MakeRight(0.010f, rightFar), true, new Vec3(-0.2f, 1.2f, -0.4f), false, headPos, 0.014f, out eng, out rel);
            Check(!mover.IsActive && !eng, "rightBlocked prevents engagement");

            mover.Step(true, MakeRight(0.010f, rightFar), false, new Vec3(-0.2f, 1.2f, -0.4f), true, headPos, 0.014f, out eng, out rel);
            Check(!mover.IsActive && !eng, "leftBlocked prevents engagement");

            mover.Step(true, MakeRight(0.010f, rightNearHead), false, new Vec3(-0.2f, 1.2f, -0.4f), false, headPos, 0.014f, out eng, out rel);
            Check(!mover.IsActive && !eng, "pinching near head does not engage scene move");

            // 3. Engage on right pinch and move 1:1 with left hand X/Y/Z.
            var left0 = new Vec3(-0.20f, 1.20f, -0.40f);
            mover.Step(true, MakeRight(0.010f, rightFar), false, left0, false, headPos, 0.014f, out eng, out rel);
            Check(mover.IsActive && eng && !rel && mover.IsDriving, "right pinch engages scene move");
            Near(mover.Offset.Length, 0f, 1e-6f, "engaging establishes anchor with zero initial jump");

            var left1 = new Vec3(-0.05f, 1.45f, -0.60f); // delta = (+0.15, +0.25, -0.20)
            mover.Step(true, MakeRight(0.012f, rightFar), false, left1, false, headPos, 0.014f, out eng, out rel);
            Near(mover.TargetOffset.X, 0.15f, 1e-5f, "left +X translates scene +X 1:1");
            Near(mover.TargetOffset.Y, 0.25f, 1e-5f, "left +Y translates scene +Y 1:1");
            Near(mover.TargetOffset.Z, -0.20f, 1e-5f, "left -Z translates scene -Z 1:1");
            Near(Vec3.Distance(mover.Offset, mover.TargetOffset), 0f, 1e-5f, "zero smoothing applies instantly");

            // 4. Hysteresis band + brief right tracking loss (< LostGraceSeconds) keep move active.
            var left2 = new Vec3(-0.05f, 1.55f, -0.60f); // +0.10 Y
            mover.Step(true, MakeRight(0.028f, rightFar), false, left2, false, headPos, 0.014f, out eng, out rel);
            Check(mover.IsActive && !rel, "hysteresis band holds movement active");
            Near(mover.TargetOffset.Y, 0.35f, 1e-5f, "movement continues inside hysteresis band");

            mover.Step(true, MakeRight(null, rightFar), false, left2, false, headPos, 0.10f, out eng, out rel);
            Check(mover.IsActive && !rel, "brief right-hand gap loss keeps movement active");

            // Tracking loss > LostGraceSeconds releases cleanly.
            mover.Step(true, MakeRight(null, rightFar), false, left2, false, headPos, 0.20f, out eng, out rel);
            Check(!mover.IsActive && rel, "prolonged right-hand tracking loss releases movement");

            // Re-arm, re-engage, and verify open release edge.
            mover.Step(true, MakeRight(0.055f, rightFar), false, left2, false, headPos, 0.014f, out eng, out rel);
            mover.Step(true, MakeRight(0.010f, rightFar), false, left2, false, headPos, 0.014f, out eng, out rel);
            Check(mover.IsActive && eng, "re-engages after opening");
            mover.Step(true, MakeRight(0.045f, rightFar), false, left2, false, headPos, 0.014f, out eng, out rel);
            Check(!mover.IsActive && rel, "right gap >= PinchOut releases cleanly");

            // 5. Ratcheting: moving left hand while unpinched does nothing; re-pinching accumulates from new spot.
            var left3 = new Vec3(0.30f, 1.00f, -0.20f);
            mover.Step(true, MakeRight(0.060f, rightFar), false, left3, false, headPos, 0.014f, out eng, out rel);
            Near(mover.TargetOffset.Y, 0.35f, 1e-5f, "left hand motion while unpinched does not move scene");

            mover.Step(true, MakeRight(0.010f, rightFar), false, left3, false, headPos, 0.014f, out eng, out rel);
            Near(mover.TargetOffset.Y, 0.35f, 1e-5f, "re-pinch ratchets without jumping");

            var left4 = new Vec3(0.40f, 1.10f, -0.20f); // (+0.10, +0.10, 0)
            mover.Step(true, MakeRight(0.010f, rightFar), false, left4, false, headPos, 0.014f, out eng, out rel);
            Near(mover.TargetOffset.X, 0.25f, 1e-5f, "ratcheted X accumulates cleanly");
            Near(mover.TargetOffset.Y, 0.45f, 1e-5f, "ratcheted Y accumulates cleanly");

            // 6. Left-hand tracking drop/re-entry and > MaxStepMeters teleport re-anchor without jump.
            mover.Step(true, MakeRight(0.010f, rightFar), false, null, false, headPos, 0.014f, out eng, out rel);
            Check(mover.IsActive && !mover.IsDriving, "left tracking loss suspends driving while clutch stays active");
            var leftJump = new Vec3(-0.60f, 0.20f, -1.20f);
            mover.Step(true, MakeRight(0.010f, rightFar), false, leftJump, false, headPos, 0.014f, out eng, out rel);
            Near(mover.TargetOffset.X, 0.25f, 1e-5f, "left tracking re-entry re-anchors with no jump");

            mover.Step(true, MakeRight(0.010f, rightFar), false, leftJump + new Vec3(0.60f, 0f, 0f), false, headPos, 0.014f, out eng, out rel);
            Near(mover.TargetOffset.X, 0.25f, 1e-5f, "single-frame teleport > MaxStepMeters re-anchors with no jump");

            // 7. Smoothing convergence, Nudge, ResetOffset, Reset.
            mover.SmoothSeconds = 0.03f;
            mover.Step(true, MakeRight(0.010f, rightFar), false, leftJump + new Vec3(0.70f, 0f, 0f), false, headPos, 0.014f, out eng, out rel);
            Check(mover.Offset.X > 0.25f && mover.Offset.X < 0.35f, "smoothing lags smoothly on first step");
            for (int i = 0; i < 30; i++)
                mover.Step(true, MakeRight(0.010f, rightFar), false, leftJump + new Vec3(0.70f, 0f, 0f), false, headPos, 0.014f, out eng, out rel);
            Near(mover.Offset.X, 0.35f, 1e-4f, "smoothing converges to TargetOffset");

            mover.Nudge(new Vec3(0.05f, -0.05f, 0.10f));
            Near(mover.Offset.X, 0.40f, 1e-4f, "Nudge shifts offset directly");

            mover.ResetOffset();
            Near(mover.Offset.Length, 0f, 1e-6f, "ResetOffset zeroes offset");
            Check(mover.IsActive, "ResetOffset keeps active clutch");

            mover.Reset();
            Check(!mover.IsActive && mover.Offset.Length == 0f, "Reset clears active state and offset");
        }

        static void TestSplatBudgetController()
        {
            // 1. Outdoor depth distribution (1.8..150 m) preserves maxNear=3.0m, maxMid=10.0m.
            var outdoor = new List<float>();
            for (int i = 0; i < 100; i++)
                outdoor.Add(1.8f + (i / 99f) * (i / 99f) * 148.2f);
            SplatBudgetController.ComputeSceneLodBands(outdoor, 3.0f, 10.0f, out float outNear, out float outMid);
            Near(outNear, 3.0f, 1e-4f, "outdoor scenes preserve maxNear=3.0m");
            Near(outMid, 10.0f, 1e-4f, "outdoor scenes preserve maxMid=10.0m");

            // 2. Compact portrait depth distribution (1.5..2.3 m) compresses bands proportionally.
            var portrait = new List<float>();
            for (int i = 0; i < 101; i++)
                portrait.Add(1.5f + i * 0.008f);
            SplatBudgetController.ComputeSceneLodBands(portrait, 3.0f, 10.0f, out float portNear, out float portMid);
            Near(portNear, 1.78f, 0.02f, "compact portrait compresses effNear near p35 (~1.78m)");
            Near(portMid, 2.23f, 0.03f, "compact portrait compresses effMid near effNear+0.45 (~2.23m)");

            // 3. Closed-loop convergence on a 590k visible cloud (pow(keep, 0.9) response).
            var ctrl = new SplatBudgetController { TargetSplats = 300000, MinKeep = 0.25f };
            int gen = 0;
            uint binned = 590000;
            float submitted = 1f;
            float minSeen = 1f;
            for (int frame = 1; frame <= 180; frame++)
            {
                if (frame % 6 == 0)
                {
                    gen++;
                    binned = (uint)Math.Round(590000.0 * Math.Pow(submitted, 0.9));
                    submitted = ctrl.Keep;
                }
                float k = ctrl.Step(true, binned, submitted, 1, gen, 1f / 72f);
                if (frame > 90) minSeen = Math.Min(minSeen, k);
            }
            uint steadyBinned = (uint)Math.Round(590000.0 * Math.Pow(ctrl.Keep, 0.9));
            Check(steadyBinned >= 270000 && steadyBinned <= 325000,
                  $"closed-loop budget converges near 300k (got {steadyBinned})");
            Check(Math.Abs(ctrl.Keep - ctrl.DesiredKeep) < 0.02f && ctrl.Keep >= minSeen - 0.01f,
                  "closed-loop budget settles smoothly without oscillation");

            // 4. Readbacks from GPU-strided frames (submittedGpuStride > 1) must be ignored.
            float beforeIgnore = ctrl.DesiredKeep;
            ctrl.Step(true, 100000u, 1f, 2, gen + 1, 0.014f);
            Near(ctrl.DesiredKeep, beforeIgnore, 1e-6f, "readbacks with submittedGpuStride > 1 are ignored");

            // 5. binnedSplats == 0 and active == false both relax Keep back toward 1.0.
            ctrl.Step(true, 0u, ctrl.Keep, 1, gen + 2, 0.014f);
            Near(ctrl.DesiredKeep, 1f, 1e-6f, "binnedSplats == 0 resets DesiredKeep to 1.0");
            for (int i = 0; i < 120; i++)
                ctrl.Step(false, 590000u, 0.5f, 1, gen + 3 + i, 0.02f);
            Near(ctrl.Keep, 1f, 0.02f, "inactive budget controller smoothly relaxes Keep back to 1.0");
        }

        // ---------------------------------------------------------------- config / tracking

        static void TestConfigParsing()
        {
            var cfg = AppConfig.Parse(AppConfig.ExampleJson());
            Check(cfg.SceneId == "autumn", "config scene id");
            Check(cfg.LibraryUrl == "", "config libraryUrl defaults to empty");
            Check(!cfg.LibraryAutoSync, "config libraryAutoSync defaults to off");
            Check(cfg.Render.TargetHz == 72, "config targetHz");
            Check(cfg.Benchmark.Budgets.Length == 4 && cfg.Benchmark.Budgets[3] == 2000000,
                  "config benchmark budgets");
            Near(cfg.Choreography.FinalScale, 0.86f, 1e-6f, "config choreography finalScale");
            // Assert the two preloaded test scenes (autumn and snow).
            Check(cfg.Scenes.Count == 2 && cfg.Scenes[0].TitleEN == "Beijing · Ginkgo",
                  "config lists the 2 preloaded test scenes, autumn first");
            foreach (var want in new[] { "autumn", "snow" })
                Check(cfg.Scenes.Exists(x => x.Id == want && x.Model == want + ".pds"),
                      "scene entry " + want + " points at its own .pds");
            Check(cfg.SelectedScene != null && cfg.SelectedScene.Model == "autumn.pds",
                  "selected scene resolves");
            Check(cfg.SchemaVersion == AppConfig.CurrentSchemaVersion &&
                  AppConfig.PeekSchemaVersion(AppConfig.ExampleJson()) == cfg.SchemaVersion,
                  "config carries the schema version the app compares against");
            Near(cfg.Render.TargetDistance, 1.5f, 1e-6f, "config target distance to the near edge");
            Near(cfg.Render.SceneMoveGain, 1.0f, 1e-6f, "config sceneMoveGain default");
            Near(cfg.Render.SceneMoveSmoothSeconds, 0.03f, 1e-6f, "config sceneMoveSmoothSeconds default");
            Check(cfg.Render.TargetDrawnSplats == 300000, "config targetDrawnSplats default");
            Near(cfg.Render.LodMinBudgetKeep, 0.25f, 1e-6f, "config lodMinBudgetKeep default");
            Check(cfg.Render.LodSceneAdaptive, "config lodSceneAdaptive default");
            Near(cfg.Render.LodSmallRadiusPx, 2.2f, 1e-6f, "config lodSmallRadiusPx default");
            Near(cfg.Render.LodSmallMinKeep, 0.50f, 1e-6f, "config lodSmallMinKeep default");
            Near(cfg.Render.LodFoveatedStart, 0.55f, 1e-6f, "config lodFoveatedStart default");
            Near(cfg.Render.LodFoveatedMinKeep, 0.50f, 1e-6f, "config lodFoveatedMinKeep default");
            Check(!cfg.Render.StabiliseHeadBob, "bob stabilisation ships off (it swims on deliberate motion)");
            var overrideCfg = AppConfig.Parse(@"{ ""render"": { ""sceneMoveGain"": 1.5, ""sceneMoveSmoothSeconds"": 0.05, ""targetDrawnSplats"": 240000, ""lodMinBudgetKeep"": 0.30, ""lodSceneAdaptive"": false, ""lodSmallRadiusPx"": 2.8, ""lodSmallMinKeep"": 0.40, ""lodFoveatedStart"": 0.65, ""lodFoveatedMinKeep"": 0.45 } }");
            Near(overrideCfg.Render.SceneMoveGain, 1.5f, 1e-6f, "config sceneMoveGain override");
            Near(overrideCfg.Render.SceneMoveSmoothSeconds, 0.05f, 1e-6f, "config sceneMoveSmoothSeconds override");
            Check(overrideCfg.Render.TargetDrawnSplats == 240000, "config targetDrawnSplats override");
            Near(overrideCfg.Render.LodMinBudgetKeep, 0.30f, 1e-6f, "config lodMinBudgetKeep override");
            Check(!overrideCfg.Render.LodSceneAdaptive, "config lodSceneAdaptive override");
            Near(overrideCfg.Render.LodSmallRadiusPx, 2.8f, 1e-6f, "config lodSmallRadiusPx override");
            Near(overrideCfg.Render.LodSmallMinKeep, 0.40f, 1e-6f, "config lodSmallMinKeep override");
            Near(overrideCfg.Render.LodFoveatedStart, 0.65f, 1e-6f, "config lodFoveatedStart override");
            Near(overrideCfg.Render.LodFoveatedMinKeep, 0.45f, 1e-6f, "config lodFoveatedMinKeep override");
            // A config written by the previous build has no schemaVersion at all: it must read as 0
            // so the app replaces it instead of running on defaults whose meaning has changed.
            Check(AppConfig.PeekSchemaVersion("{}") == 0, "unversioned config reads as version 0");
        }

        static void TestTrackingFilter()
        {
            var f = new TrackingFilter();
            Guid id = Guid.NewGuid();
            var m = Mat4.Identity;
            f.Observe(id, m, 0.069f, 1.0, 1.0);
            Check(f.Pose(1.05, new Vec3(0, 1, 0)) == null, "pose needs confirmation time");
            var p = f.Pose(1.13, new Vec3(0, 1, 0));
            Check(p.HasValue && p.Value.AnchorId == id, "pose available after confirmation");
            Check(f.Pose(4.0, new Vec3(0, 1, 0)).HasValue, "pose survives without new samples");

            var moved = Mat4.Identity;
            moved.Translation = new Vec3(0.14f, 0, 0);
            f.Observe(id, moved, 0.069f, 4.0, 4.0);
            Check(f.Pose(4.03, new Vec3(0, 1, 0)) == null, "large jump re-acquires (needs confirmation)");
            var p2 = f.Pose(4.15, new Vec3(0, 1, 0));
            Check(p2.HasValue && Math.Abs(p2.Value.Center.X - 0.14f) < 1e-4f, "re-acquired at the new place");

            f.Clear();
            Check(f.Pose(5, new Vec3(0, 1, 0)) == null, "clear drops the pose");
        }

        // ---------------------------------------------------------------- PDS layout / placement

        static Vec3 Min(Vec3 a, Vec3 b) => new Vec3(Math.Min(a.X, b.X), Math.Min(a.Y, b.Y), Math.Min(a.Z, b.Z));
        static Vec3 Max(Vec3 a, Vec3 b) => new Vec3(Math.Max(a.X, b.X), Math.Max(a.Y, b.Y), Math.Max(a.Z, b.Z));

        static void WriteVec(byte[] bytes, int offset, Vec3 v)
        {
            BitConverter.GetBytes(v.X).CopyTo(bytes, offset);
            BitConverter.GetBytes(v.Y).CopyTo(bytes, offset + 4);
            BitConverter.GetBytes(v.Z).CopyTo(bytes, offset + 8);
        }

        /// <summary>Builds a one-chunk PDS blob in memory. The byte layout is the assertion: the
        /// quaternion component order and the chunk-offset base are what regressed.</summary>
        static byte[] BuildPds(Vec3[] points, byte qw, byte qx, byte qy, byte qz)
        {
            const int header = 78, chunkTable = 38;
            int headerSize = header + chunkTable;
            var bytes = new byte[headerSize + points.Length * PdsScene.SplatStride];
            System.Text.Encoding.ASCII.GetBytes("PDS1").CopyTo(bytes, 0);
            BitConverter.GetBytes((ushort)1).CopyTo(bytes, 4);
            BitConverter.GetBytes((uint)headerSize).CopyTo(bytes, 6);
            BitConverter.GetBytes((uint)1).CopyTo(bytes, 10);
            BitConverter.GetBytes((uint)1).CopyTo(bytes, 14);
            BitConverter.GetBytes((uint)points.Length).CopyTo(bytes, 18);
            BitConverter.GetBytes(-7f).CopyTo(bytes, 22);
            BitConverter.GetBytes(-4f).CopyTo(bytes, 26);
            BitConverter.GetBytes(1f).CopyTo(bytes, 42);

            var min = points[0];
            var max = points[0];
            foreach (var p in points) { min = Min(min, p); max = Max(max, p); }
            BitConverter.GetBytes((uint)headerSize).CopyTo(bytes, header);     // absolute file offset
            BitConverter.GetBytes((uint)points.Length).CopyTo(bytes, header + 4);
            WriteVec(bytes, header + 8, min);
            WriteVec(bytes, header + 20, max);

            for (int i = 0; i < points.Length; i++)
            {
                int o = headerSize + i * PdsScene.SplatStride;
                var u = new ushort[3];
                for (int a = 0; a < 3; a++)
                {
                    float lo = a == 0 ? min.X : a == 1 ? min.Y : min.Z;
                    float hi = a == 0 ? max.X : a == 1 ? max.Y : max.Z;
                    float v = a == 0 ? points[i].X : a == 1 ? points[i].Y : points[i].Z;
                    float span = Math.Max(1e-6f, hi - lo);
                    u[a] = (ushort)Math.Round((v - lo) / span * 65535f);
                }
                BitConverter.GetBytes(u[0]).CopyTo(bytes, o);
                BitConverter.GetBytes(u[1]).CopyTo(bytes, o + 2);
                BitConverter.GetBytes(u[2]).CopyTo(bytes, o + 4);
                BitConverter.GetBytes((ushort)30000).CopyTo(bytes, o + 6);
                BitConverter.GetBytes((ushort)30000).CopyTo(bytes, o + 8);
                BitConverter.GetBytes((ushort)30000).CopyTo(bytes, o + 10);
                bytes[o + 12] = qw; bytes[o + 13] = qx; bytes[o + 14] = qy; bytes[o + 15] = qz;
                bytes[o + 16] = 200; bytes[o + 17] = 200; bytes[o + 18] = 200; bytes[o + 19] = 255;
            }
            return bytes;
        }

        static void TestPdsLayout()
        {
            var scene = PdsScene.Load(BuildPds(new[] { new Vec3(0, 0, 0), new Vec3(1, 1, 1) },
                                              255, 128, 128, 128));   // w = +1: identity
            var a = scene.GetSplat(0);
            var b = scene.GetSplat(1);
            Near(a.Rotation.W, 1f, 0.02f, "quaternion is stored w-first (identity decodes as identity)");
            Near(a.Rotation.X, 0f, 0.02f, "identity has no x component");
            Near(b.Position.X, 1f, 1e-3f, "second splat decodes at its own position (absolute chunk offsets)");
            Near(b.Position.Z, 1f, 1e-3f, "second splat keeps its z");

            var turned = PdsScene.Load(BuildPds(new[] { new Vec3(0, 0, 0) }, 128, 255, 128, 128)); // 180 deg about X
            var t = turned.GetSplat(0);
            Near(t.Rotation.X, 1f, 0.02f, "a 180-degree X rotation decodes into x, not w");
            var r = t.Rotation.Rotate(new Vec3(0, 1, 0));
            Near(r.Y, -1f, 0.02f, "the decoded rotation is applied about the right axis");
        }

        static void TestProbe()
        {
            var pts = new List<Vec3>();
            for (int ix = -4; ix <= 4; ix++)
                for (int iz = 0; iz <= 4; iz++)
                    pts.Add(new Vec3(ix * 0.5f, -1.4f, 2f + iz * 0.75f));
            // Distant terrain 18 m below the cloud: the old global-AABB floor alignment used it and
            // launched the scene into the sky.
            pts.Add(new Vec3(0f, -20f, 100f));
            var scene = PdsScene.Load(BuildPds(pts.ToArray(), 255, 128, 128, 128));
            var probe = scene.Probe(Mat4.Identity, new Vec3(0, 1.7f, 0), new Vec3(0, 0, 1),
                                    new Vec3(0, 0, 2));
            Check(probe.Samples > 40, "probe samples the cloud");
            Near(probe.NearDepth, 2f, 0.3f, "near edge is measured on the cloud, not at its origin");
            Near(probe.GroundY, -1.4f, 0.05f, "ground comes from the near corridor, not the global AABB");
            Near(probe.Lateral, 0f, 0.05f, "a symmetric cloud has no lateral offset");
            Check(probe.Radius > 1f && probe.Radius < 30f, "reveal radius follows the near cloud");

            // Tilted scene floor (-18 deg pitch facing down, +9 deg roll) + vertical wall + under-floor outliers:
            // ground plane fit recovers pitch/roll and Reveal.RotateWorldAround levels it with zero yaw drift.
            var tilted = new List<Vec3>();
            float bTrue = (float)Math.Tan(-18.0 * Math.PI / 180.0);
            float cTrue = (float)Math.Tan(9.0 * Math.PI / 180.0);
            for (int ix = -8; ix <= 8; ix++)
                for (int iz = 0; iz <= 14; iz++)
                {
                    float lx = ix * 0.28f;
                    float dz = 2.0f + iz * 0.42f;
                    float gy = 0.3f + bTrue * dz + cTrue * lx;
                    tilted.Add(new Vec3(lx, gy, dz));
                    tilted.Add(new Vec3(lx + 0.05f, gy + 0.01f, dz + 0.05f));
                }
            for (int ix = -6; ix <= 6; ix++)
                for (int iy = 1; iy <= 6; iy++)
                    tilted.Add(new Vec3(ix * 0.3f, 0.3f + bTrue * 5.5f + iy * 0.5f, 5.5f));
            for (int i = 0; i < 6; i++)
                tilted.Add(new Vec3(i * 0.2f - 0.5f, -2.5f, 3.0f + i * 0.4f));

            var tProbe = PdsScene.ProbePositions(tilted, tilted.Count, Mat4.Identity,
                                                 new Vec3(0, 1.6f, 0), new Vec3(0, 0, 1), new Vec3(0, 0, 2));
            Check(tProbe.HasGroundPlane, "tilted floor plane is detected");
            Near(tProbe.GroundPitchDeg, -18f, 1.0f, "ground pitch slope recovered");
            Near(tProbe.GroundRollDeg, 9f, 1.0f, "ground roll slope recovered");

            var rev = new Reveal(Vec3.Zero, Mat4.Identity, tilted, 0, new ChoreographyConfig());
            Quat qLevel = Quat.FromTo(tProbe.GroundNormal, Vec3.Up);
            Vec3 turned = qLevel.Rotate(new Vec3(0, 0, 1));
            Vec3 turnedHz = Vec3.Normalize(new Vec3(turned.X, 0f, turned.Z));
            qLevel = (Quat.FromTo(turnedHz, new Vec3(0, 0, 1)) * qLevel).Normalized;
            Vec3 leveledNormal = qLevel.Rotate(tProbe.GroundNormal);
            Near(leveledNormal.Y, 1f, 1e-4f, "leveling quaternion aligns floor normal to world up");
            Vec3 leveledFwd = qLevel.Rotate(new Vec3(0, 0, 1));
            Near(Vec3.Dot(Vec3.Normalize(new Vec3(leveledFwd.X, 0f, leveledFwd.Z)), new Vec3(0, 0, 1)), 1f, 1e-4f,
                 "leveling introduces zero yaw drift");
            rev.RotateWorldAround(tProbe.GroundPivot, qLevel);
            Check(rev.FinalModel.Column0.Length > 0.5f, "RotateWorldAround preserves model scale");

            // Vertical wall with no floor must not trigger false ground leveling.
            var wall = new List<Vec3>();
            for (int ix = -6; ix <= 6; ix++)
                for (int iy = -4; iy <= 6; iy++)
                    wall.Add(new Vec3(ix * 0.35f, iy * 0.35f, 2.5f));
            var wProbe = PdsScene.ProbePositions(wall, wall.Count, Mat4.Identity,
                                                 new Vec3(0, 1.6f, 0), new Vec3(0, 0, 1), new Vec3(0, 0, 2));
            Check(!wProbe.HasGroundPlane, "vertical wall without a floor skips plane leveling");
        }

        // ---------------------------------------------------------------- PDS

        static void TestPds(string path)
        {
            var scene = PdsScene.Load(path);
            Console.WriteLine($"pds: {scene.Describe()}");
            Check(scene.SplatCount > 0, "pds loads a splat count");
            Check(scene.Chunks.Length > 0, "pds has chunks");
            var min = scene.BoundsMin;
            var max = scene.BoundsMax;
            Check(max.Z > min.Z, "pds bounds are sane");
            var s0 = scene.GetSplat(0);
            Check(!float.IsNaN(s0.Position.X) && s0.Scale.X > 0, "decoded splat has finite position and scale");
            var mid = scene.GetSplat(scene.SplatCount / 2);
            Check(mid.Position.LengthSquared > 0, "random access decodes");
            // chunk-local points must stay inside the chunk AABB
            bool inside = true;
            for (int c = 0; c < scene.Chunks.Length; c++)
            {
                var ch = scene.Chunks[c];
                for (int k = 0; k < Math.Min(4, ch.Count); k++)
                {
                    var s = scene.Decode(c, k * PdsScene.SplatStride);
                    if (s.Position.X < ch.Min.X - 1e-3f || s.Position.X > ch.Max.X + 1e-3f) inside = false;
                }
            }
            Check(inside, "decoded positions respect chunk bounds");
        }
    }
}
