using System;
using System.Collections.Generic;
using System.IO;

namespace PinchDrop.Core
{
    public sealed class RenderSettings
    {
        public int MaxSplats = 600000;
        /// <summary>"gpu" (radix sort in compute), "cpu" (ported MetalSplatter sorter), "none".</summary>
        public string SortMode = "gpu";
        public int TargetHz = 72;
        public float Foveation = 0.7f;          // 0 = off, 1 = max fixed foveation
        // Measured on a Quest 3S: 600 k at viewport 1.00 runs 70.5 fps (0.3 ms/frame short of 72 Hz),
        // at 0.90 it holds the cap. This is the whole-frame stand-in for foveation, which the port
        // does not implement.
        public float ViewportScale = 0.9f;

        // ---- placement -------------------------------------------------------------------------
        /// <summary>Distance from the eyes to the nearest splats of the revealed scene, metres. Measured
        /// on the cloud as drawn, so the capture's own empty near field (its source camera clips 1.8-3.5 m
        /// of nothing in front of itself) is absorbed instead of being added on top: the visionOS
        /// finalDistance of 0.36 m plus that gap is what put the first splats 3.4 m away.</summary>
        public float TargetDistance = 1.5f;
        /// <summary>Percentile of depth treated as the near edge. 0.05 ignores the few stray splats
        /// that float in front of a reconstruction.</summary>
        public float NearPercentile = 0.05f;
        /// <summary>Put the measured ground on the world floor (y = 0). Only meaningful when the XR
        /// tracking origin is Floor; the app forces that at startup.</summary>
        public bool AlignFloor = true;
        /// <summary>Refuse a floor correction larger than this, metres. A capture whose near corridor
        /// holds a wall or a rock would otherwise lift the scene out of view.</summary>
        public float AlignFloorMax = 8.0f;
        /// <summary>Percentile of height taken as the ground, in the near corridor.</summary>
        public float GroundPercentile = 0.05f;
        /// <summary>Near corridor used to measure the ground: depth from the eye, metres.</summary>
        public float GroundCorridorMeters = 6f;
        /// <summary>Near corridor half-width, metres.</summary>
        public float GroundLateralMeters = 2f;

        // ---- stabilisation --------------------------------------------------------------------
        /// <summary>Cancel the walking head-bob from the scene's pose. The head oscillates ~1-2 cm at
        /// 1.5-2.5 Hz per step; the scene stays world-locked, so that oscillation reads as the whole
        /// cloud shaking. This counter-moves only the oscillating part, leaving real locomotion alone.
        /// OFF by default: the fast part of a deliberate head turn or lean is centimetres, so the
        /// filter fires on purpose-motion and makes the scene swim with the head - a worse defect than
        /// the bob it hides. Enable it only for a wearer who walks with the scene in view.</summary>
        public bool StabiliseHeadBob = false;
        /// <summary>Low-pass time constant of the bob estimator, seconds. Larger = only slower bobs are
        /// treated as bob; 0.15 passes ~88 % of a 2 Hz step bob.</summary>
        public float StabiliseSeconds = 0.15f;
        /// <summary>0 = off, 1 = full cancellation, above 1 over-corrects (visible as a floaty scene).</summary>
        public float StabiliseGain = 1.0f;
        /// <summary>Safety clamp on the applied offset, metres.</summary>
        public float StabiliseMax = 0.08f;

        // ---- reveal ---------------------------------------------------------------------------
        /// <summary>Condensation front during the reveal: splats materialise as a sphere expands from
        /// the palm instead of the whole cloud scaling up as one blob (the original's RevealEffect,
        /// style 5).</summary>
        public bool RevealEffect = true;
        /// <summary>Width of the wave's soft edge, metres.</summary>
        public float RevealBandMeters = 0.35f;

        /// <summary>Hard ceiling on a splat's projected radius, in pixels. It must sit far above anything
        /// the scene actually produces: with 128 a near-field capture lost half its splats to the
        /// clamp at arm's length (measured: 12 423 over the cap, largest 344 px), which reads as the
        /// picture distorting and the quality dropping exactly when the wearer leans in. 1024 is a guard
        /// against a degenerate quad, not a size limiter.</summary>
        public float MaxScreenRadiusPx = 1024f;
        /// <summary>Splats closer than this to the eye are dropped rather than drawn: that is the case the
        /// radius cap used to mangle.</summary>
        public float DropNearMeters = 0.08f;
        public bool CullBackfacing = true;
        public float AlphaCutoff = 1f / 255f;
        /// <summary>Fallback for a headset where no gesture arrives: reveal the current scene after
        /// this many seconds so the viewer never stares at an empty frame. 0 disables it.</summary>
        public float AutoRevealSeconds = 0f;   // 0 = off: a scene appears only on the pinch, never on a timer
        /// <summary>Largest horizontal size the revealed scene is scaled to, metres. 0 (default) keeps
        /// the capture's natural size: these reconstructions are already life-size, and shrinking them
        /// into a diorama reads as a toy. A 160 m outdoor capture will still want a value here.</summary>
        public float SceneSizeMeters = 0f;
        /// <summary>Draw every Nth splat once the scene has settled. 1 = all 600k, which costs ~40 fps on
        /// a Quest 3S when the cloud fills the view; 2 = 300k, uniform thinning rather than removing chunks.</summary>
        public int DrawStrideSettled = 1;
        /// <summary>Distance LOD: keep every splat inside lodNearMeters, one in lodMidStride out to
        /// lodMidMeters, one in lodFarStride beyond. Density where it is seen - the fill budget goes to
        /// the near field instead of to splats that cover one or two pixels.</summary>
        public float LodNearMeters = 3f;
        public float LodMidMeters = 10f;
        public int LodMidStride = 2;
        public int LodFarStride = 4;
        /// <summary>Adaptive LOD: when a frame misses the budget, thin the mid/far bands further, and
        /// back off when it fits. This is the part that has to be measured rather than guessed - the
        /// frame is half fixed cost, half splat cost, and only the device knows the split.</summary>
        /// <summary>Adaptive LOD trades density for frame time. Off by default: it ratchets up as soon as the
        /// frame passes the budget and only relaxes below it, so leaning in to inspect a surface (which is
        /// exactly when fill rises) permanently thinned the cloud - reported as "quality drops about half a
        /// metre from my face". If enabled, LodHoldNearMeters protects close inspection.</summary>
        public bool LodAdaptive;
        public float LodBudgetMs = 13.0f;
        public int LodAdaptMax = 2;
        /// <summary>While the nearest surface of the scene is closer than this, adaptive LOD holds at 0.</summary>
        public float LodHoldNearMeters = 2.0f;
        /// <summary>Diagnostic: skip the splat compute and draw entirely, so the frame can be measured
        /// without the splat path. A/B knob for "is the floor even in the splats?"</summary>
        public bool DebugSkipSplats;
        /// <summary>Offscreen capture sweep: renders the current scene at a list of standoff distances with
        /// the distance LOD at 0 and forced to +2, so a close-up quality step can be measured as an image
        /// pair instead of described by a wearer. Writes captures/cap_lod{0|2}_d{cm}.png.</summary>
        public bool DebugCapture;
        public string DebugCaptureStandoffs = "1.5,1.0,0.5,0.3";         // extra steps above lodMidStride / 2x above lodFarStride
        /// <summary>Hard bound for the stick-driven floor calibration, in metres either way.</summary>
        public float FloorNudgeMax = 0.5f;
        /// <summary>World-space scene translation gain when moving the scene with the left hand (1.0 = 1:1).</summary>
        public float SceneMoveGain = 1.0f;
        /// <summary>Low-pass smoothing time constant for left-hand scene movement, seconds (0 = instant).</summary>
        public float SceneMoveSmoothSeconds = 0.03f;
        /// <summary>Closed-loop target for binned/drawn splats (0 disables budget cap).</summary>
        public int TargetDrawnSplats = 300000;
        /// <summary>Minimum keep probability applied by the closed-loop splat budget controller.</summary>
        public float LodMinBudgetKeep = 0.25f;
        /// <summary>Compress distance LOD bands on compact indoor/portrait scenes based on settled depths.</summary>
        public bool LodSceneAdaptive = true;
        /// <summary>3-sigma radius threshold (px) below which sub-pixel splats are smoothly thinned (0 disables).</summary>
        public float LodSmallRadiusPx = 2.2f;
        /// <summary>Minimum keep probability for tiny sub-pixel splats.</summary>
        public float LodSmallMinKeep = 0.50f;
        /// <summary>Normalized NDC radius where peripheral foveated thinning begins (>= 1.8 disables).</summary>
        public float LodFoveatedStart = 0.55f;
        /// <summary>Minimum keep probability at the far periphery.</summary>
        public float LodFoveatedMinKeep = 0.50f;
    }

    public sealed class HandSettings
    {
        /// <summary>"handtracking", "controllers", "auto".</summary>
        public string Mode = "auto";
        public bool ControllerFallback = true;
    }

    public sealed class PassthroughSettings
    {
        public bool Enabled = true;
        public bool NeutralRoomFallback = true;
    }

    public sealed class PhotoSettings
    {
        public float WidthMM = 69f;
        public bool UseImageTracking = false;   // not available on Quest; document only
    }

    public sealed class BenchmarkSettings
    {
        public bool Enabled = false;
        public int[] Budgets = { 100000, 300000, 1000000, 2000000 };
        public int SecondsPerStep = 600;
        public string OutputFile = "bench.csv";
        public bool LogBatteryAndThermals = true;
    }

    public sealed class SceneEntry
    {
        public string Id = "";
        public string Title = "";
        public string TitleEN = "";
        public string Photo = "";       // relative to the library root
        public string Model = "";       // .pds, relative to the library root
        public string Prop = "";        // optional extra .pds
        public float RevealDistance = 0.36f;
        public float RevealScale = 0.86f;
        public float HeightCM, DepthCM;
        /// <summary>Mirror the scene left-to-right. The renderer's model chain (yaw * a 180 degree
        /// turn out of RDF, plus the NDC vertical flip) is tuned to the shipped PhotoSplat assets; a
        /// scene built from a true OpenCV source (SHARP, the relief pipeline) lands mirrored about the
        /// view axis, so those entries carry mirrorX and the originals do not.</summary>
        public bool MirrorX;
        /// <summary>Per-scene cap on the projected splat radius, in pixels (0 = use render.maxScreenRadiusPx).
        /// For a shallow scene the eye sits inside the cloud, so a handful of splats project to 20+ px and
        /// dominate the fill: measured on a shallow interior scene, capping at 8 px takes the overdraw from 32.7 screens
        /// per eye to 7.6 while the wall behind them is uniform anyway.</summary>
        public float MaxScreenRadiusPx;

        public string Label(string language) =>
            language == "zh" && !string.IsNullOrEmpty(Photo) ? Title : string.IsNullOrEmpty(TitleEN) ? Title : TitleEN;
    }

    /// <summary>
    /// config.json + library.json. No constants in code: everything tunable here.
    /// </summary>
    public sealed class AppConfig
    {
        /// <summary>Bumped whenever a default changes meaning. A user config older than the bundled
        /// one is replaced (and backed up): on Android the first run seeds persistentDataPath, and
        /// without this the app keeps reading values whose semantics the code has moved past.</summary>
        public const int CurrentSchemaVersion = 25;

        public int SchemaVersion = CurrentSchemaVersion;
        public string Language = "en";
        public string SceneId = "";
        public string LibraryRoot = "scenes";
        /// <summary>Library server on the LAN (tools/library_server.py). "auto" finds it by UDP
        /// broadcast; a real http:// URL skips discovery; empty disables syncing. The app pulls scenes
        /// from it, so nothing has to be pushed into the APK's data directory - files there would be
        /// owned by the pusher and unreadable by the app.</summary>
        public string LibraryUrl = "auto";
        /// <summary>How often to ask the server for its manifest, in seconds.</summary>
        public float LibrarySyncSeconds = 5f;
        /// <summary>Delete locally downloaded scenes that were removed on the server. Shipped scenes are
        /// never touched: the app remembers which ids it downloaded.</summary>
        public bool LibraryAutoSync = true;
        public RenderSettings Render = new RenderSettings();
        public HandSettings Hands = new HandSettings();
        public PassthroughSettings Passthrough = new PassthroughSettings();
        public PhotoSettings Photo = new PhotoSettings();
        public BenchmarkSettings Benchmark = new BenchmarkSettings();
        public ChoreographyConfig Choreography = new ChoreographyConfig();
        public List<SceneEntry> Scenes = new List<SceneEntry>();

        public SceneEntry SelectedScene
        {
            get
            {
                if (Scenes.Count == 0) return null;
                foreach (var s in Scenes) if (s.Id == SceneId) return s;
                return Scenes[0];
            }
        }

        public static AppConfig Parse(string json)
        {
            var cfg = new AppConfig();
            var root = Json.AsObject(Json.Parse(json));
            cfg.SchemaVersion = Json.GetInt(root, "schemaVersion", 0);
            cfg.Language = Json.GetString(root, "language", cfg.Language);
            cfg.LibraryRoot = Json.GetString(root, "libraryRoot", cfg.LibraryRoot);
            cfg.LibraryUrl = Json.GetString(root, "libraryUrl", cfg.LibraryUrl);
            cfg.LibrarySyncSeconds = Json.GetFloat(root, "librarySyncSeconds", cfg.LibrarySyncSeconds);
            cfg.LibraryAutoSync = Json.GetBool(root, "libraryAutoSync", cfg.LibraryAutoSync);

            var render = root.TryGetValue("render", out var rv) ? rv as Dictionary<string, object> : null;
            if (render != null)
            {
                cfg.Render.MaxSplats = Json.GetInt(render, "maxSplats", cfg.Render.MaxSplats);
                cfg.Render.SortMode = Json.GetString(render, "sortMode", cfg.Render.SortMode);
                cfg.Render.TargetHz = Json.GetInt(render, "targetHz", cfg.Render.TargetHz);
                cfg.Render.Foveation = Json.GetFloat(render, "foveation", cfg.Render.Foveation);
                cfg.Render.ViewportScale = Json.GetFloat(render, "viewportScale", cfg.Render.ViewportScale);
                cfg.Render.AlignFloor = Json.GetBool(render, "alignFloor", cfg.Render.AlignFloor);
                cfg.Render.AlignFloorMax = Json.GetFloat(render, "alignFloorMax", cfg.Render.AlignFloorMax);
                cfg.Render.TargetDistance = Json.GetFloat(render, "targetDistance", cfg.Render.TargetDistance);
                cfg.Render.NearPercentile = Json.GetFloat(render, "nearPercentile", cfg.Render.NearPercentile);
                cfg.Render.GroundPercentile = Json.GetFloat(render, "groundPercentile", cfg.Render.GroundPercentile);
                cfg.Render.GroundCorridorMeters = Json.GetFloat(render, "groundCorridorMeters", cfg.Render.GroundCorridorMeters);
                cfg.Render.GroundLateralMeters = Json.GetFloat(render, "groundLateralMeters", cfg.Render.GroundLateralMeters);
                cfg.Render.RevealEffect = Json.GetBool(render, "revealEffect", cfg.Render.RevealEffect);
                cfg.Render.RevealBandMeters = Json.GetFloat(render, "revealBandMeters", cfg.Render.RevealBandMeters);
                cfg.Render.StabiliseHeadBob = Json.GetBool(render, "stabiliseHeadBob", cfg.Render.StabiliseHeadBob);
                cfg.Render.StabiliseSeconds = Json.GetFloat(render, "stabiliseSeconds", cfg.Render.StabiliseSeconds);
                cfg.Render.StabiliseGain = Json.GetFloat(render, "stabiliseGain", cfg.Render.StabiliseGain);
                cfg.Render.StabiliseMax = Json.GetFloat(render, "stabiliseMax", cfg.Render.StabiliseMax);
                cfg.Render.AutoRevealSeconds = Json.GetFloat(render, "autoRevealSeconds", cfg.Render.AutoRevealSeconds);
                cfg.Render.SceneSizeMeters = Json.GetFloat(render, "sceneSizeMeters", cfg.Render.SceneSizeMeters);
                cfg.Render.DrawStrideSettled = Json.GetInt(render, "drawStrideSettled", cfg.Render.DrawStrideSettled);
                cfg.Render.FloorNudgeMax = Json.GetFloat(render, "floorNudgeMax", cfg.Render.FloorNudgeMax);
                cfg.Render.LodNearMeters = Json.GetFloat(render, "lodNearMeters", cfg.Render.LodNearMeters);
                cfg.Render.LodMidMeters = Json.GetFloat(render, "lodMidMeters", cfg.Render.LodMidMeters);
                cfg.Render.LodMidStride = Json.GetInt(render, "lodMidStride", cfg.Render.LodMidStride);
                cfg.Render.LodFarStride = Json.GetInt(render, "lodFarStride", cfg.Render.LodFarStride);
                cfg.Render.LodAdaptive = Json.GetBool(render, "lodAdaptive", cfg.Render.LodAdaptive);
                cfg.Render.LodBudgetMs = Json.GetFloat(render, "lodBudgetMs", cfg.Render.LodBudgetMs);
                cfg.Render.LodAdaptMax = Json.GetInt(render, "lodAdaptMax", cfg.Render.LodAdaptMax);
                cfg.Render.LodHoldNearMeters = Json.GetFloat(render, "lodHoldNearMeters", cfg.Render.LodHoldNearMeters);
                cfg.Render.DebugSkipSplats = Json.GetBool(render, "debugSkipSplats", cfg.Render.DebugSkipSplats);
                cfg.Render.DebugCapture = Json.GetBool(render, "debugCapture", cfg.Render.DebugCapture);
                cfg.Render.DebugCaptureStandoffs = Json.GetString(render, "debugCaptureStandoffs", cfg.Render.DebugCaptureStandoffs);
                cfg.Render.MaxScreenRadiusPx = Json.GetFloat(render, "maxScreenRadiusPx", cfg.Render.MaxScreenRadiusPx);
                cfg.Render.DropNearMeters = Json.GetFloat(render, "dropNearMeters", cfg.Render.DropNearMeters);
                cfg.Render.CullBackfacing = Json.GetBool(render, "cullBackfacing", cfg.Render.CullBackfacing);
                cfg.Render.AlphaCutoff = Json.GetFloat(render, "alphaCutoff", cfg.Render.AlphaCutoff);
                cfg.Render.SceneMoveGain = Json.GetFloat(render, "sceneMoveGain", cfg.Render.SceneMoveGain);
                cfg.Render.SceneMoveSmoothSeconds = Json.GetFloat(render, "sceneMoveSmoothSeconds", cfg.Render.SceneMoveSmoothSeconds);
                cfg.Render.TargetDrawnSplats = Json.GetInt(render, "targetDrawnSplats", cfg.Render.TargetDrawnSplats);
                cfg.Render.LodMinBudgetKeep = Json.GetFloat(render, "lodMinBudgetKeep", cfg.Render.LodMinBudgetKeep);
                cfg.Render.LodSceneAdaptive = Json.GetBool(render, "lodSceneAdaptive", cfg.Render.LodSceneAdaptive);
                cfg.Render.LodSmallRadiusPx = Json.GetFloat(render, "lodSmallRadiusPx", cfg.Render.LodSmallRadiusPx);
                cfg.Render.LodSmallMinKeep = Json.GetFloat(render, "lodSmallMinKeep", cfg.Render.LodSmallMinKeep);
                cfg.Render.LodFoveatedStart = Json.GetFloat(render, "lodFoveatedStart", cfg.Render.LodFoveatedStart);
                cfg.Render.LodFoveatedMinKeep = Json.GetFloat(render, "lodFoveatedMinKeep", cfg.Render.LodFoveatedMinKeep);
            }

            var hands = root.TryGetValue("hands", out var hv) ? hv as Dictionary<string, object> : null;
            if (hands != null)
            {
                cfg.Hands.Mode = Json.GetString(hands, "mode", cfg.Hands.Mode);
                cfg.Hands.ControllerFallback = Json.GetBool(hands, "controllerFallback", cfg.Hands.ControllerFallback);
            }

            var pass = root.TryGetValue("passthrough", out var pv) ? pv as Dictionary<string, object> : null;
            if (pass != null)
            {
                cfg.Passthrough.Enabled = Json.GetBool(pass, "enabled", cfg.Passthrough.Enabled);
                cfg.Passthrough.NeutralRoomFallback = Json.GetBool(pass, "neutralRoomFallback", cfg.Passthrough.NeutralRoomFallback);
            }

            var photo = root.TryGetValue("photo", out var phv) ? phv as Dictionary<string, object> : null;
            if (photo != null)
            {
                cfg.Photo.WidthMM = Json.GetFloat(photo, "widthMM", cfg.Photo.WidthMM);
                cfg.Photo.UseImageTracking = Json.GetBool(photo, "useImageTracking", cfg.Photo.UseImageTracking);
            }

            var bench = root.TryGetValue("benchmark", out var bv) ? bv as Dictionary<string, object> : null;
            if (bench != null)
            {
                cfg.Benchmark.Enabled = Json.GetBool(bench, "enabled", cfg.Benchmark.Enabled);
                cfg.Benchmark.SecondsPerStep = Json.GetInt(bench, "secondsPerStep", cfg.Benchmark.SecondsPerStep);
                cfg.Benchmark.OutputFile = Json.GetString(bench, "outputFile", cfg.Benchmark.OutputFile);
                cfg.Benchmark.LogBatteryAndThermals =
                    Json.GetBool(bench, "logBatteryAndThermals", cfg.Benchmark.LogBatteryAndThermals);
                var budgets = Json.GetArray(bench, "budgets");
                if (budgets.Count > 0)
                {
                    var list = new int[budgets.Count];
                    for (int i = 0; i < budgets.Count; i++) list[i] = (int)(double)budgets[i];
                    cfg.Benchmark.Budgets = list;
                }
            }

            var ch = root.TryGetValue("choreography", out var cv) ? cv as Dictionary<string, object> : null;
            if (ch != null)
            {
                var c = cfg.Choreography;
                c.PinchIn = Json.GetFloat(ch, "pinchIn", c.PinchIn);
                c.PinchOut = Json.GetFloat(ch, "pinchOut", c.PinchOut);
                c.PinchDepthMin = Json.GetFloat(ch, "pinchDepthMin", c.PinchDepthMin);
                c.PinchDepthMax = Json.GetFloat(ch, "pinchDepthMax", c.PinchDepthMax);
                c.ImageGrace = Json.GetFloat(ch, "imageGrace", c.ImageGrace);
                c.PhotoRows = Json.GetInt(ch, "photoRows", c.PhotoRows);
                c.PhotoLock = Json.GetFloat(ch, "photoLock", c.PhotoLock);
                c.PhotoPeel = Json.GetFloat(ch, "photoPeel", c.PhotoPeel);
                c.PhotoTransit = Json.GetFloat(ch, "photoTransit", c.PhotoTransit);
                c.MaxParticles = Json.GetInt(ch, "maxParticles", c.MaxParticles);
                c.ReceiptPause = Json.GetFloat(ch, "receiptPause", c.ReceiptPause);
                c.MinimumHold = Json.GetFloat(ch, "minimumHold", c.MinimumHold);
                c.RevealSeconds = Json.GetFloat(ch, "revealSeconds", c.RevealSeconds);
                c.FinalDistance = Json.GetFloat(ch, "finalDistance", c.FinalDistance);
                c.FinalScale = Json.GetFloat(ch, "finalScale", c.FinalScale);
                c.WorldPointBudget = Json.GetInt(ch, "worldPointBudget", c.WorldPointBudget);
                c.SeedParticles = Json.GetInt(ch, "seedParticles", c.SeedParticles);
                c.CollectEvery = Json.GetInt(ch, "collectEvery", c.CollectEvery);
                c.SeedScatterSeconds = Json.GetFloat(ch, "seedScatterSeconds", c.SeedScatterSeconds);
                c.SourceLift = Json.GetFloat(ch, "sourceLift", c.SourceLift);
                c.ScreenWidthMM = Json.GetFloat(ch, "screenWidthMM", c.ScreenWidthMM);
            }

            var scenes = Json.GetArray(root, "scenes");
            foreach (var item in scenes)
            {
                var o = item as Dictionary<string, object>;
                if (o == null) continue;
                cfg.Scenes.Add(new SceneEntry
                {
                    Id = Json.GetString(o, "id", ""),
                    Title = Json.GetString(o, "title", ""),
                    TitleEN = Json.GetString(o, "titleEN", ""),
                    Photo = Json.GetString(o, "photo", ""),
                    Model = Json.GetString(o, "model", ""),
                    Prop = Json.GetString(o, "prop", ""),
                    RevealDistance = Json.GetFloat(o, "revealDistance", 0.36f),
                    RevealScale = Json.GetFloat(o, "revealScale", 0.86f),
                    HeightCM = Json.GetFloat(o, "heightCM", 0f),
                    DepthCM = Json.GetFloat(o, "depthCM", 0f),
                    MirrorX = Json.GetBool(o, "mirrorX", false),
                    MaxScreenRadiusPx = Json.GetFloat(o, "maxScreenRadiusPx", 0f),
                });
            }
            cfg.SceneId = Json.GetString(root, "scene", cfg.Scenes.Count > 0 ? cfg.Scenes[0].Id : "");
            return cfg;
        }

        public static AppConfig Load(string path) => Parse(File.ReadAllText(path));

        /// <summary>Schema version of a config document without building the whole object: the app
        /// needs it to decide whether a config written by an older build is still meaningful.</summary>
        public static int PeekSchemaVersion(string json)
        {
            try
            {
                var root = Json.AsObject(Json.Parse(json));
                return Json.GetInt(root, "schemaVersion", 0);
            }
            catch (Exception) { return 0; }
        }

        /// <summary>Writes a commented example config next to the app on first run.</summary>
        public static string ExampleJson() => @"{
  ""schemaVersion"": CURRENT_SCHEMA_VERSION,
  ""language"": ""en"",
  ""scene"": ""autumn"",
  ""libraryRoot"": ""scenes"", ""libraryUrl"": ""auto"", ""librarySyncSeconds"": 5, ""libraryAutoSync"": true,
  ""render"": { ""maxSplats"": 600000, ""sortMode"": ""gpu"", ""targetHz"": 72,
               ""foveation"": 0.7, ""maxScreenRadiusPx"": 1024, ""dropNearMeters"": 0.08, ""alphaCutoff"": 0.0039,
               ""autoRevealSeconds"": 0, ""viewportScale"": 0.9, ""drawStrideSettled"": 1, ""floorNudgeMax"": 0.5,
               ""lodNearMeters"": 3.0, ""lodMidMeters"": 10.0, ""lodMidStride"": 2, ""lodFarStride"": 4,
               ""lodAdaptive"": false, ""lodBudgetMs"": 13.0, ""lodAdaptMax"": 2, ""lodHoldNearMeters"": 2.0,
               ""debugSkipSplats"": false, ""debugCapture"": false, ""debugCaptureStandoffs"": ""1.5,1.0,0.5,0.3"",
               ""targetDistance"": 1.5, ""nearPercentile"": 0.05,
               ""alignFloor"": true, ""alignFloorMax"": 8.0,
               ""groundPercentile"": 0.05, ""groundCorridorMeters"": 6.0, ""groundLateralMeters"": 2.0,
               ""sceneSizeMeters"": 0,
               ""stabiliseHeadBob"": false, ""stabiliseSeconds"": 0.15, ""stabiliseGain"": 1.0,
               ""stabiliseMax"": 0.08,
               ""sceneMoveGain"": 1.0, ""sceneMoveSmoothSeconds"": 0.03,
               ""targetDrawnSplats"": 300000, ""lodMinBudgetKeep"": 0.25, ""lodSceneAdaptive"": true,
               ""lodSmallRadiusPx"": 2.2, ""lodSmallMinKeep"": 0.50,
               ""lodFoveatedStart"": 0.55, ""lodFoveatedMinKeep"": 0.50,
               ""revealEffect"": true, ""revealBandMeters"": 0.35 },
  ""hands"": { ""mode"": ""auto"", ""controllerFallback"": true },
  ""passthrough"": { ""enabled"": true, ""neutralRoomFallback"": true },
  ""photo"": { ""widthMM"": 69, ""useImageTracking"": false },
  ""benchmark"": { ""enabled"": false, ""budgets"": [100000, 300000, 1000000, 2000000],
                  ""secondsPerStep"": 600, ""outputFile"": ""bench.csv"" },
  ""choreography"": { ""pinchIn"": 0.015, ""pinchOut"": 0.05, ""pinchDepthMin"": 0.15, ""pinchDepthMax"": 1.2,
                     ""revealSeconds"": 1.95,
                     ""finalDistance"": 0.36, ""finalScale"": 0.86, ""photoRows"": 96 },
  ""scenes"": [
    { ""id"": ""autumn"", ""title"": ""北京 · 银杏"", ""titleEN"": ""Beijing · Ginkgo"",
      ""photo"": ""autumn.jpg"", ""model"": ""autumn.pds"", ""revealDistance"": 0.24,
      ""revealScale"": 1.0, ""heightCM"": 0, ""depthCM"": 0 },
    { ""id"": ""snow"", ""title"": ""伊尔库茨克 · 粉色雪夜"", ""titleEN"": ""Irkutsk · Pink Snow at Night"",
      ""photo"": ""snow.jpg"", ""model"": ""snow.pds"", ""revealDistance"": 0.36,
      ""revealScale"": 0.86, ""heightCM"": 0, ""depthCM"": 0 }
  ]
}
".Replace("CURRENT_SCHEMA_VERSION", CurrentSchemaVersion.ToString());
    }
}
