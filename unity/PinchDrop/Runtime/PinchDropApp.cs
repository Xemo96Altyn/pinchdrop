using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.XR;
using UnityEngine.XR.Hands;
using PinchDrop.Core;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Runtime bootstrap. There is no scene file to open in the editor: this component builds the rig,
    /// loads config.json from StreamingAssets, and runs the ported choreography against the renderer.
    ///
    /// Attach to any GameObject in an empty scene (or rely on the RuntimeInitializeOnLoadMethod below,
    /// which does it for you).
    /// </summary>
    public sealed class PinchDropApp : MonoBehaviour
    {
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void Bootstrap()
        {
            if (UnityEngine.Object.FindFirstObjectByType<PinchDropApp>() != null) return;
            var go = new GameObject("PinchDrop");
            DontDestroyOnLoad(go);
            go.AddComponent<PinchDropApp>();
        }

        public ComputeShader SplatCompute;
        public Shader SplatShader;
        public Shader ParticleShader;
        public Shader CardShader;
        public Shader PhotoShader;
        public Shader PanelShader;
        public Shader HandsShader;
        public Shader ShardShader;

        AppConfig _cfg;
        SplatAsset _activeAsset;
        SplatAsset _benchAsset;
        Vec3[] _probePoints;
        SplatRenderer _splats;
        ParticleRenderer _particles;
        ScenePreloader _preloader;
        HandInput _hands;
        Choreography _dance;
        SceneMover _sceneMover;
        SplatBudgetController _budgetCtrl;
        float _sceneLodNear = 3f, _sceneLodMid = 10f;
        bool _hasSceneLodBands;
        readonly List<float> _depthScratch = new List<float>(2048);
        float _baseBinFar = 1000f;
        Transform _origin;
        Camera _cam;
        Transform _head;
        SceneEntry _entry;
        Matrix4x4 _sceneMatrix = Matrix4x4.identity;
        readonly List<Vec3> _samples = new List<Vec3>();

        Reveal _manualReveal;      // desktop preview: show the scene without a gesture
        double _resetAt = -1;
        bool _previewPinch;
        int _sceneIndex;
        string _hint = "";
        float _fpsAccum;
        int _fpsFrames;
        float _fps;
        float _frameMax;
        int _frameOver, _frameCount;
        FrameTiming[] _frameTimings;
        float _frameMsEma = 16f;
        int _lodExtra;
        LibrarySync _librarySync;
        Thread _discovery;
        volatile string _discoveredUrl;
        float _nextDiscoveryAt;
        SceneArchivePanel _archive;
        SoundEngine _sound;
        readonly HashSet<string> _badScenes = new HashSet<string>();
        readonly Dictionary<string, PhotoColors> _photoColorsCache = new Dictionary<string, PhotoColors>();
        string _selectedSceneId;
        bool _pipelineWarmed;
        static bool _shadersWarmed;
        bool _hasWaitingScene;
        string _waitingSceneId;
        bool _waitingStartReveal;
        Vector3 _waitingRevealWorld;
        Mat4 _waitingRevealHead;
        bool _hasWaitingRevealHead;
        bool _waitingAutoReveal;
        Vector3 _sceneCentre;
        float _sceneRadius = 1f;
        float _lodChangeAt;
        GameObject _startCard;
        TextMesh _startText;
        Transform _photoCard;
        Vector3 _phonePos;
        int _auditCount;
        bool _btnTrigger;
        PhonePose _frozenPhone;
        bool _hasFrozenPhone;
        // Off-device check: `PinchDrop.exe -shot C:\path.png` grabs the frame once the panel is up,
        // which is how the panel layout is verified without a headset.
        string _shotPath;
        bool _shotDone;
        float _warmupUntil;

        // ---- head-bob stabilisation -------------------------------------------------------------
        // Walking makes the head oscillate at ~1.5-2.5 Hz by a centimetre or two. The scene is
        // world-locked, which is correct, but that oscillation then shows up as the whole cloud
        // shaking in view with every step. The fix is a band-pass on the head position: subtract the
        // fast oscillation from the scene's model matrix so the cloud counter-moves against the bob
        // while its slow motion (actually walking towards the scene) is untouched.
        // Two stages are needed: a plain high-pass keeps a constant offset proportional to walking
        // speed (T * v, ~0.45 m at 1 m/s), so a second, very slow low-pass removes that DC term.
        Vector3 _bobLpFast;
        bool _bobInit;
        float _bobLastLog;
        object _lastReveal;
        int _revealSerial;
        readonly List<InputDevice> _controllers = new List<InputDevice>();
        double _xrStartAt = -1;
        bool _autoRevealed;
        float _diagAt;
        /// <summary>Live thumb-index gap and the tightest one since the last [diag] print: the numbers
        /// that say whether a pinch threshold actually matches this wearer's hands.</summary>
        float _gapNow = -1f;
        float _gapMin = 1f;

        // benchmark
        int _benchStep = -1;
        double _benchStepStart;
        string _benchPath;

        /// <summary>Visible build stamp: proves which apk is actually running.</summary>
        public static string BuildStamp => "v" + Application.version;

        void Awake()
        {
            DeviceLog.Install();
            _bench = ReadBenchFlag();
            var argv = Environment.GetCommandLineArgs();
            for (int i = 0; i < argv.Length - 1; i++)
                if (argv[i] == "-shot") _shotPath = argv[i + 1];
            Debug.Log($"[build] version={Application.version} stamp={BuildStamp}");
            // Frame pacing is set once the XR display reports its refresh rate (see ApplyFramePacing):
            // asking for 90 on a 72 Hz panel makes Unity submit frames the compositor cannot show at a
            // steady cadence, which reads as a small periodic judder on an otherwise healthy frame.
            Application.targetFrameRate = 72;
            QualitySettings.vSyncCount = 0;

            // Shaders are wired on the scene's PinchDrop object; if the bootstrap created this component
            // instead, fall back to name lookup and fail loudly rather than throwing a NullReference.
            if (SplatShader == null) SplatShader = Shader.Find("PinchDrop/Splat");
            if (ParticleShader == null) ParticleShader = Shader.Find("PinchDrop/Particle");
            if (ShardShader == null) ShardShader = Shader.Find("PinchDrop/Shard");
            if (SplatShader == null || ParticleShader == null || SplatCompute == null)
            {
                Debug.LogError($"PinchDrop: missing assets (compute={SplatCompute != null}, " +
                               $"splat={SplatShader != null}, particle={ParticleShader != null}). " +
                               "Wire them on the PinchDropApp component in the scene.");
                enabled = false;
                return;
            }

            _cfg = LoadConfig();
            // Ship the measured setting: 600 k at viewport 1.00 sits just under 72 Hz, at 0.90 it holds.
            if (!_bench && _cfg.Render.ViewportScale > 0.05f && _cfg.Render.ViewportScale < 1.0f)
            {
                XRSettings.renderViewportScale = _cfg.Render.ViewportScale;
                XRSettings.eyeTextureResolutionScale = _cfg.Render.ViewportScale;
                Debug.Log($"[render] viewportScale={XRSettings.renderViewportScale:0.00} " +
                          $"eyeScale={XRSettings.eyeTextureResolutionScale:0.00}");
            }
            ApplyFoveation();
            if (_bench)
            {
                // Bench: open immediately, sweep the splat budget over the loaded scene instead of
                // loading per-budget .pds files (those are not shipped, and subsampling the buffer
                // measures the same thing without a second build).
                _cfg.Render.AutoRevealSeconds = 0.5f;
                _cfg.Benchmark.Enabled = true;
                _cfg.Benchmark.SecondsPerStep = 20;
                // Same splat count, rising eye-buffer resolution: this is the headroom probe. If 600 k
                // holds 72 Hz at >1.0 scale, the shipped setting has slack; if it already misses at 1.0,
                // the answer is foveated rendering or a lighter scene, not tuning.
                // Viewport-scale sweep is the honest "how much quality buys 72 Hz" probe: FFR is not
                // available without the vendor plugin, and renderViewportScale reduces the same pixels
                // globally, so it bounds what foveation could win. The last row is a thermal soak.
                _cfg.Benchmark.Budgets = new[] { 600000, 600000, 600000, 600000, 222000, 600000 };
                _benchScales = new[] { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
                _benchViewports = new[] { 1.0f, 1.0f, 0.9f, 0.8f, 1.0f, 1.0f };
                // soak=0 from the intent extra runs only the short sweep, which is what a low battery
                // or a quick check needs; the full thermal run passes its own duration.
                _benchSoak = ReadBenchInt("soak", 600);
                if (_benchSoak > 0)
                    _benchSeconds = new[] { 20f, 20f, 20f, 20f, 20f, (float)_benchSoak };
                else
                {
                    _benchSeconds = new[] { 20f, 20f, 20f, 20f, 20f };
                    _cfg.Benchmark.Budgets = new[] { 600000, 600000, 600000, 600000, 222000 };
                    _benchViewports = new[] { 1.0f, 1.0f, 0.9f, 0.8f, 1.0f };
                }
            }
            // The library has to exist before any scene path is resolved: on Android the bundle cannot
            // be read in place and adb-pushed files are not readable by the app uid.
            // Tombstones first: a scene deleted through the server must not be re-extracted from the APK.
            string root = System.IO.Path.Combine(Application.persistentDataPath, _cfg.LibraryRoot.Trim('/'));
            var deleted = LibrarySync.LoadDeleted(root);
            _preloader = ScenePreloader.Shared;
            string library = _preloader.WaitForStaging(_cfg.LibraryRoot, deleted);
            if (!string.IsNullOrEmpty(library)) _cfg.LibraryRoot = library;
            SyncSceneList(false);   // prune scenes whose files are gone before anything tries to load them
            if (_cfg.LibraryAutoSync && !string.IsNullOrEmpty(_cfg.LibraryUrl))
            {
                if (string.Equals(_cfg.LibraryUrl, "auto", StringComparison.OrdinalIgnoreCase))
                {
                    _nextDiscoveryAt = Time.unscaledTime;
                    Debug.Log("[lib] searching for a library server on the LAN");
                }
                else
                {
                    _librarySync = new LibrarySync(_cfg.LibraryUrl, _cfg.LibraryRoot, _cfg.LibrarySyncSeconds);
                    Debug.Log($"[lib] syncing from {_cfg.LibraryUrl} every {_cfg.LibrarySyncSeconds:0.#}s into {_cfg.LibraryRoot}");
                }
            }
            Debug.Log($"[cfg] targetDistance={_cfg.Render.TargetDistance:0.00} " +
                      $"sceneSize={_cfg.Render.SceneSizeMeters:0.0} alignFloor={_cfg.Render.AlignFloor} " +
                      $"revealEffect={_cfg.Render.RevealEffect} highPass={_cfg.Render.NearPercentile:0.00} " +
                      $"bob={_cfg.Render.StabiliseHeadBob} gain={_cfg.Render.StabiliseGain:0.00} " +
                      $"viewport={_cfg.Render.ViewportScale:0.00} passthrough={_cfg.Passthrough.Enabled} " +
                      $"schema={_cfg.SchemaVersion}");
            Debug.Log($"[paths] persistentDataPath={Application.persistentDataPath} " +
                      $"exists={Directory.Exists(Application.persistentDataPath)} " +
                      $"scenesDir={Directory.Exists(Path.Combine(Application.persistentDataPath, "scenes"))}");
            BuildRig();
            // The floor is the one reference a captured scene cannot supply for itself: everything
            // below measures heights against y = 0, so y = 0 has to be the real floor of the room
            // (Floor tracking origin) and not wherever the head happened to be at launch.
            ForceFloorOrigin();
            _floorOriginNextAt = Time.timeSinceLevelLoad + 1f;
            // Passthrough after the rig exists: the camera manager needs the XR camera, and the AR
            // session must start before the first frame is submitted.
            // EXPERIMENT 3.9.1: passthrough off to see whether it is what costs the frame budget.
            bool passOn = _cfg.Passthrough.Enabled && !ReadBenchFlag2("nopassthrough");
            Debug.Log($"[passthrough] enabled={passOn} (config={_cfg.Passthrough.Enabled})");
            PassthroughMode.Setup(_cam, passOn);
            _hands = new HandInput(_origin, _cfg.Hands.ControllerFallback);
            BuildSound();
            BuildArchivePanel();
            BuildHands();

            int initialIdx = Mathf.Max(0, IndexOf(_cfg.SceneId));
            string initialId = _cfg.Scenes.Count > 0 ? _cfg.Scenes[Mathf.Clamp(initialIdx, 0, _cfg.Scenes.Count - 1)].Id : null;
            _preloader.Configure(_cfg.Scenes, _cfg.LibraryRoot, initialId, null);

            // Create persistent renderers once so scene switches only rebind GPU buffer handles
            // instead of destroying/allocating ~50 MB of projection & sort scratch buffers.
            int initialScratch = _preloader.MaxLibrarySplats > 0 ? _preloader.MaxLibrarySplats : 0;
            _splats = new SplatRenderer(SplatCompute, SplatShader, _cfg.Render, initialScratch);
            _splats.Visible = false;
            _particles = new ParticleRenderer(ParticleShader, _origin);
            _dance = new Choreography(PhotoColors.Neutral(0.75f), _cfg.Choreography);
            _sceneMover = new SceneMover
            {
                PinchIn = _cfg.Choreography.PinchIn,
                PinchOut = Mathf.Max(_cfg.Choreography.PinchIn + 0.015f, Mathf.Min(_cfg.Choreography.PinchOut, 0.038f)),
                Gain = Mathf.Max(0.05f, _cfg.Render.SceneMoveGain),
                SmoothSeconds = Mathf.Max(0f, _cfg.Render.SceneMoveSmoothSeconds),
            };
            _budgetCtrl = new SplatBudgetController
            {
                TargetSplats = Mathf.Max(0, _cfg.Render.TargetDrawnSplats),
                MinKeep = Mathf.Clamp(_cfg.Render.LodMinBudgetKeep, 0.05f, 1f),
            };

            // Compile shader variants once at startup, never again on scene switch.
            if (!_shadersWarmed)
            {
                _shadersWarmed = true;
                try { Shader.WarmupAllShaders(); }
                catch (Exception e) { Debug.LogWarning($"[warmup] {e.Message}"); }
            }

            LoadScene(initialIdx);

            if (_cfg.Benchmark.Enabled) StartBenchmark();
        }

        // ---------------------------------------------------------------- setup

        /// <summary>
        /// Config lives in persistentDataPath so it can be edited on device without rebuilding
        /// (StreamingAssets is read-only inside an APK). The bundled copy is used as a seed.
        ///
        /// The user copy wins only while it is at least as new as the bundled schema: a config seeded
        /// by an earlier build keeps defaults whose meaning has since changed (the reveal distance was
        /// read as "anchor offset" and is now "distance to the nearest splats"), and those values then
        /// silently override the fix. On a version bump the old file is backed up, never lost.
        /// </summary>
        AppConfig LoadConfig()
        {
            string userPath = PickConfigPath();
            string bundled = Path.Combine(Application.streamingAssetsPath, "config.json");
            string bundledJson = File.Exists(bundled) ? File.ReadAllText(bundled) : AppConfig.ExampleJson();
            int bundledVersion = AppConfig.PeekSchemaVersion(bundledJson);

            if (userPath != null && File.Exists(userPath))
            {
                try
                {
                    string userJson = File.ReadAllText(userPath);
                    int userVersion = AppConfig.PeekSchemaVersion(userJson);
                    if (userVersion < bundledVersion)
                    {
                        string backup = userPath + $".v{userVersion}.bak";
                        try { File.Copy(userPath, backup, true); } catch (Exception e) { Debug.LogWarning(e.Message); }
                        File.WriteAllText(userPath, bundledJson);
                        Debug.LogWarning($"[cfg] config v{userVersion} -> v{bundledVersion}: replaced " +
                                         $"(previous copy at {backup})");
                        return AppConfig.Parse(bundledJson);
                    }
                    return AppConfig.Parse(userJson);
                }
                catch (Exception e)
                {
                    Debug.LogError($"[cfg] {userPath} is unreadable ({e.GetType().Name}: {e.Message}); " +
                                   "falling back to the bundled config");
                    return AppConfig.Parse(bundledJson);
                }
            }

            if (userPath != null)
            {
                try { File.WriteAllText(userPath, bundledJson); }
                catch (Exception e) { Debug.LogWarning(e.Message); }
                Debug.LogWarning($"PinchDrop: seeded config v{bundledVersion} at {userPath}");
            }
            return AppConfig.Parse(bundledJson);
        }

        /// <summary>
        /// Where the config can actually be read and written. A config.json left in this directory by an
        /// adb push belongs to uid shell, so the app can neither read nor replace it; the first version of
        /// this loader treated that as "unreadable, use the bundled defaults", which silently pinned the
        /// app to the defaults of whatever build shipped them - including a stale scene list. The fallback
        /// name is a different file, so the untouched one stays for inspection.
        /// </summary>
        static string PickConfigPath()
        {
            string primary = Path.Combine(Application.persistentDataPath, "config.json");
            if (Usable(primary)) return primary;
            string alternate = Path.Combine(Application.persistentDataPath, "config-app.json");
            if (Usable(alternate))
            {
                Debug.LogWarning($"[cfg] {primary} is not usable by the app, using {alternate}");
                return alternate;
            }
            Debug.LogError("[cfg] no usable config path; running on the bundled defaults");
            return null;
        }

        static bool Usable(string path)
        {
            try
            {
                if (File.Exists(path))
                {
                    using (File.Open(path, FileMode.Open, FileAccess.ReadWrite)) { }
                    return true;
                }
                string probe = Path.Combine(Path.GetDirectoryName(path) ?? ".", ".cfgprobe");
                File.WriteAllText(probe, "1");
                File.Delete(probe);
                return true;
            }
            catch (Exception)
            {
                return false;
            }
        }

        /// <summary>Scenes live next to the config on device; the bundled folder is the fallback.</summary>
        static string ResolvePath(string relative)
        {
            string user = Path.Combine(Application.persistentDataPath, relative);
            if (File.Exists(user)) return user;
            Debug.LogWarning($"[paths] not found: {user} (persistentDataPath={Application.persistentDataPath}, " +
                             $"streaming={Application.streamingAssetsPath})");
            return Path.Combine(Application.streamingAssetsPath, relative);
        }

        void BuildRig()
        {
            // Our splat pass projects BOTH eyes itself and selects the eye from the instance id, which
            // only works in single-pass instanced. In Multi Pass Unity renders the camera twice and the
            // instance id carries no eye, so every pass would show the left eye's projection: a flat,
            // disparity-free image that reads as "the scene is stuck to my face".
            // The mode is baked at build time (PlayerSettings.stereoRenderingPath); the player cannot
            // change it, so only report what we actually got.
            Debug.Log($"[xr] stereo={XRSettings.stereoRenderingMode} eyes={XRSettings.eyeTextureWidth}x{XRSettings.eyeTextureHeight}");
            Debug.Log($"[gfx] api={SystemInfo.graphicsDeviceType} aa={QualitySettings.antiAliasing} " +
                      $"refresh={Screen.currentResolution.refreshRateRatio.value:0}Hz " +
                      $"foveation={UnityEngine.XR.XRSettings.eyeTextureResolutionScale:0.00} " +
                      $"vulkan={SystemInfo.graphicsDeviceVersion}");

            var rig = new GameObject("XR Rig");
            rig.transform.SetParent(transform, false);
            _origin = rig.transform;

            // rig -> Head -> camera. The head pose is written to Head, never to the camera itself:
            // on this stack a pose written straight onto the camera transform does not survive to
            // render (the image stays welded to the view), while writing a parent transform does.
            var headGo = new GameObject("Head");
            headGo.transform.SetParent(_origin, false);
            _head = headGo.transform;

            var camGo = new GameObject("XRCamera");
            camGo.transform.SetParent(_head, false);
            _cam = camGo.AddComponent<Camera>();
            _cam.nearClipPlane = 0.05f;
            _cam.farClipPlane = 400f;
            _cam.clearFlags = CameraClearFlags.SolidColor;
            _cam.backgroundColor = _cfg.Passthrough.Enabled
                ? new Color(0, 0, 0, 0)          // passthrough shows through the clear
                : new Color(0.032f, 0.035f, 0.04f, 1f);
            _cam.stereoTargetEye = StereoTargetEyeMask.Both;
            // HDR must be off for passthrough: an RGBA16F eye buffer loses the alpha the compositor
            // blends on, and the result is a black background no matter how the camera clears.
            _cam.allowHDR = false;
            _cam.allowMSAA = false;
            camGo.AddComponent<AudioListener>();

            // Manual tracking: avoids a dependency on XR Interaction Toolkit / TrackedPoseDriver.
            // The updater must live on the rig, because it writes that transform.
            var updater = rig.AddComponent<TrackingUpdater>();
            updater.Camera = _cam;
            updater.Head = _head;
            camGo.AddComponent<RenderHook>().App = this;
            try
            {
                BuildStartCard(camGo.transform);
            }
            catch (Exception e)
            {
                // The card is cosmetic. If it fails the app must still load a scene and run.
                Debug.LogWarning("PinchDrop: start card skipped: " + e);
            }
        }

        /// <summary>
        /// A small card floating in front of the viewer until the scene is open. Without it an XR
        /// session that has no gesture yet is an empty black frame, which is indistinguishable from
        /// a broken build.
        /// </summary>
        void BuildStartCard(Transform parent)
        {
            var shader = CardShader != null ? CardShader : Shader.Find("PinchDrop/StartCard");
            if (shader == null) shader = Resources.Load<Shader>("StartCard");
            if (shader == null)
            {
                Debug.LogWarning("PinchDrop: start card shader missing, keeping the frame empty");
                return;
            }

            _startCard = new GameObject("StartCard");
            _startCard.transform.SetParent(parent, false);
            _startCard.transform.localPosition = new Vector3(0f, 0.10f, 1.05f);
            _startCard.transform.localScale = new Vector3(0.50f, 0.22f, 1f);

            var quad = GameObject.CreatePrimitive(PrimitiveType.Quad);
            quad.name = "Card";
            quad.transform.SetParent(_startCard.transform, false);
            var collider = quad.GetComponent<Collider>();
            if (collider != null) Destroy(collider);
            var mat = new Material(shader);
            mat.SetColor("_Color", new Color(0.085f, 0.095f, 0.12f, 1f));
            mat.SetColor("_Tint", new Color(0.55f, 0.72f, 0.95f, 1f));
            quad.GetComponent<MeshRenderer>().sharedMaterial = mat;

            // Built-in font: TextMesh has no font by default and renders nothing.
            var font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            if (font == null) font = Resources.GetBuiltinResource<Font>("Arial.ttf");
            if (font == null)
            {
                Debug.LogWarning("PinchDrop: no built-in font, start card has no text");
                return;
            }

            var textGo = new GameObject("Text");
            textGo.transform.SetParent(_startCard.transform, false);
            textGo.transform.localPosition = new Vector3(0f, 0f, -0.004f);
            _startText = textGo.AddComponent<TextMesh>();
            _startText.font = font;
            _startText.GetComponent<MeshRenderer>().sharedMaterial = font.material;
            _startText.anchor = TextAnchor.MiddleCenter;
            _startText.alignment = TextAlignment.Center;
            _startText.fontSize = 64;
            // TextMesh line height is ~characterSize * fontSize / 10 units; 0.05 gave 0.36 m lines at
            // 1.05 m, wider than the card and outside comfortable view.
            _startText.characterSize = 0.0125f;
            _startText.color = new Color(0.93f, 0.94f, 0.97f, 1f);
            _startText.text = "PinchDrop";
        }

        /// <summary>True while the headset is on a head; false when the app runs on a desk.</summary>
        static bool WearingHeadset()
        {
            var hmd = InputDevices.GetDeviceAtXRNode(XRNode.Head);
            bool tracked;
            return hmd.isValid && hmd.TryGetFeatureValue(CommonUsages.isTracked, out tracked) && tracked;
        }

        /// <summary>Effective OpenXR tracking origin, for the diagnostic line.</summary>
        string _trackingOrigin = "unknown";
        float _floorOriginNextAt;
        int _floorOriginTries;

        /// <summary>
        /// Force the XR tracking origin to Floor, so y = 0 is the real floor of the room.
        ///
        /// In Device mode y = 0 is wherever the head was when the session started: the whole placement
        /// model measures the ground against y = 0, so in Device mode the scene's floor would sit at
        /// the wearer's eye height instead of at their feet. A runtime that refuses the request is
        /// logged with the mode it kept, rather than silently producing a floating scene.
        /// </summary>
        void ForceFloorOrigin()
        {
            var subsystems = new List<XRInputSubsystem>();
            SubsystemManager.GetSubsystems(subsystems);
            if (subsystems.Count == 0)
            {
                _trackingOrigin = "no-subsystem";
                Debug.LogWarning("[xr] no XRInputSubsystem: the tracking origin stays at Device");
                return;
            }
            foreach (var s in subsystems)
            {
                try
                {
                    if (!s.running) s.Start();
                    if (!s.TrySetTrackingOriginMode(TrackingOriginModeFlags.Floor))
                        Debug.LogWarning("[xr] Floor origin rejected by the runtime");
                    _trackingOrigin = s.GetTrackingOriginMode().ToString();
                    Debug.Log($"[xr] tracking origin={_trackingOrigin}");
                }
                catch (Exception e)
                {
                    Debug.LogWarning($"[xr] tracking origin: {e.GetType().Name}: {e.Message}");
                }
            }
            if (_trackingOrigin != TrackingOriginModeFlags.Floor.ToString())
                Debug.LogWarning($"[xr] origin is {_trackingOrigin}, not Floor: scene height is measured " +
                                 "against the session start height, and the floor correction is a guess");
        }

        bool _paced;
        int _paceTries;

        /// <summary>Match Unity's frame rate to the panel's refresh rate, once, when the display
        /// subsystem is up. 72 Hz Quest + `targetFrameRate = 90` = uneven submissions.</summary>
        /// <summary>Fixed foveated rendering. render.foveation has been in the config since 5.0.0 and was
        /// never applied, so it did nothing: measured on 5.14.0 with the splat path skipped, the app makes
        /// 72 Hz with room to spare, which means every millisecond over budget is splat shading - and
        /// shading the periphery at full rate is the part a wearer cannot see through the lenses.</summary>
        void ApplyFoveation()
        {
            var displays = new List<XRDisplaySubsystem>();
            SubsystemManager.GetSubsystems(displays);
            int level = Mathf.Clamp(Mathf.RoundToInt(Mathf.Clamp01(_cfg.Render.Foveation) * 4f), 0, 4);
            int applied = 0;
            foreach (var d in displays)
            {
                if (!d.running) continue;
                d.foveatedRenderingLevel = level;
                d.foveatedRenderingFlags = XRDisplaySubsystem.FoveatedRenderingFlags.None; // fixed, not eye-tracked
                applied++;
            }
            Debug.Log($"[render] foveation level={level} (config {_cfg.Render.Foveation:0.00}) on {applied} display(s)");
        }

        void ApplyFramePacing()
        {
            var displays = new List<XRDisplaySubsystem>();
            SubsystemManager.GetSubsystems(displays);
            float hz = 0f;
            foreach (var d in displays)
                if (d.running && d.TryGetDisplayRefreshRate(out float r) && r > 1f) hz = r;
            if (hz < 30f) return;      // not up yet; the caller retries
            _paced = true;
            int target = Mathf.RoundToInt(hz);
            Application.targetFrameRate = target;
            Debug.Log($"[render] display={hz:0.##}Hz targetFrameRate={target}");
        }

        int IndexOf(string id)
        {
            for (int i = 0; i < _cfg.Scenes.Count; i++)
                if (_cfg.Scenes[i].Id == id) return i;
            return -1;
        }

        bool _bench;
        int _benchSoak = 600;
        float[] _benchScales;
        float[] _benchViewports;
        float[] _benchSeconds;

        // Frame timings for the bench row: mean/p10 fps from real frame deltas, CPU/GPU from
        // FrameTimingManager (the previous row wrote 1000/fps into cpu_ms and left gpu_ms at -1).
        readonly List<float> _frameMs = new List<float>(4096);
        readonly FrameTiming[] _ft = new FrameTiming[1];
        double _ftCpuSum, _ftGpuSum;
        int _ftCount;

        bool ReadBenchFlag()
        {
            try
            {
                using (var unity = new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
                using (var activity = unity.GetStatic<AndroidJavaObject>("currentActivity"))
                using (var intent = activity.Call<AndroidJavaObject>("getIntent"))
                    return intent.Call<bool>("getBooleanExtra", "bench", false);
            }
            catch (Exception) { return false; }
        }

        bool ReadBenchFlag2(string key)
        {
            try
            {
                using (var unity = new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
                using (var activity = unity.GetStatic<AndroidJavaObject>("currentActivity"))
                using (var intent = activity.Call<AndroidJavaObject>("getIntent"))
                    return intent.Call<bool>("getBooleanExtra", key, false);
            }
            catch (Exception) { return false; }
        }

        int ReadBenchInt(string key, int fallback)
        {
            try
            {
                using (var unity = new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
                using (var activity = unity.GetStatic<AndroidJavaObject>("currentActivity"))
                using (var intent = activity.Call<AndroidJavaObject>("getIntent"))
                    return intent.Call<int>("getIntExtra", key, fallback);
            }
            catch (Exception) { return fallback; }
        }

        /// <summary>Offset, in metres, that cancels the walking bob while leaving deliberate motion alone.
        ///
        /// Single-stage high-pass, and the time constant is the whole trick. `p - lowpass(p)` leaves a
        /// constant error of T * v, so T = 0.45 s meant 45 cm of drift while walking, and an extra
        /// velocity term (the previous attempt) turned it into a second high-pass that cancelled the
        /// bob itself - which is why it made no difference on the headset. At T = 0.15 s the walking
        /// error is 15 cm (imperceptible) and ~88 % of a 2 Hz step bob survives the filter.</summary>
        Vector3 BobOffset(Vector3 headPos, float dt)
        {
            if (!_cfg.Render.StabiliseHeadBob || dt <= 0f) return Vector3.zero;
            if (!_bobInit) { _bobLpFast = headPos; _bobInit = true; return Vector3.zero; }

            float tf = Mathf.Max(0.03f, _cfg.Render.StabiliseSeconds);
            _bobLpFast = Vector3.Lerp(_bobLpFast, headPos, 1f - Mathf.Exp(-dt / tf));

            // Follow the head's fast component (positive sign): moving the cloud with the head keeps it
            // visually still. The opposite sign doubles the shake.
            Vector3 bob = (headPos - _bobLpFast) * _cfg.Render.StabiliseGain;
            float max = Mathf.Max(0f, _cfg.Render.StabiliseMax);
            if (max > 0f) bob = Vector3.ClampMagnitude(bob, max);

            if (Time.timeSinceLevelLoad - _bobLastLog > 3f)
            {
                _bobLastLog = Time.timeSinceLevelLoad;
                Debug.Log($"[stab] pos={bob.magnitude * 1000f:0.0}mm gain={_cfg.Render.StabiliseGain:0.00} " +
                          $"tf={tf:0.00}s");
            }
            return bob;
        }

        /// <summary>
        /// Where the revealed cloud is anchored, and how large the reveal wave is.
        ///
        /// The correction is measured on the composite matrix the renderer draws (reveal model *
        /// scene matrix), not on the capture's source coordinates: a 3DGS capture carries its own
        /// empty near field (1.8-3.5 m of nothing in front of its source camera), so anchoring the
        /// origin at a "comfortable" 1.2 m put the first splats 3.4 m away. Measuring the near edge
        /// and the ground of the cloud as drawn absorbs that gap exactly, once, on the settled pose -
        /// nothing here is re-derived from the head afterwards.
        /// </summary>
        void PlaceReveal(Reveal r)
        {
            if (_probePoints == null || _probePoints.Length == 0 || r == null) return;

            // Measure along the exact head position & horizontal forward axis that Reveal oriented
            // the scene to, so Reveal and PlaceReveal never disagree even under steep pitch or frame order.
            Vector3 eye = HandInput.ToUnity(r.HeadPosition);
            Vector3 fwd = HandInput.ToUnity(r.Forward);
            fwd.y = 0f;
            fwd = fwd.sqrMagnitude > 1e-4f ? fwd.normalized : LevelForward(_cam.transform);

            var cfg = _cfg.Render;
            var settled = HandInput.ToUnity(r.FinalModel) * _sceneMatrix;
            var probe = PdsScene.ProbePositions(_probePoints, _probePoints.Length,
                                                HandInput.ToCore(settled), HandInput.ToCore(eye), HandInput.ToCore(fwd),
                                                r.Seed, cfg.NearPercentile, cfg.GroundPercentile,
                                                cfg.GroundCorridorMeters, cfg.GroundLateralMeters);
            if (probe.Samples < 8)
            {
                Debug.LogWarning($"[place] only {probe.Samples} splats in front of the viewer: keeping the " +
                                 "stock anchor");
                return;
            }

            // Level pitch & roll from the photo's tilted camera frame so the scene floor sits flat and
            // parallel to the real floor, while preserving exact horizontal yaw toward the viewer.
            float leveledPitch = 0f, leveledRoll = 0f;
            if (cfg.AlignFloor && probe.HasGroundPlane &&
                (Mathf.Abs(probe.GroundPitchDeg) >= 1.5f || Mathf.Abs(probe.GroundRollDeg) >= 1.5f))
            {
                Quat qTilt = Quat.FromTo(probe.GroundNormal, Vec3.Up);
                // Strip any small second-order yaw introduced by combined pitch+roll so the photo's
                // optical axis stays strictly locked to the viewer's horizontal forward direction.
                Vec3 fwdCore = HandInput.ToCore(fwd);
                Vec3 turned = qTilt.Rotate(fwdCore);
                Vec3 turnedHz = new Vec3(turned.X, 0f, turned.Z);
                if (turnedHz.LengthSquared > 1e-4f)
                {
                    turnedHz = Vec3.Normalize(turnedHz);
                    Quat qUnYaw = Quat.FromTo(turnedHz, fwdCore);
                    qTilt = (qUnYaw * qTilt).Normalized;
                }
                r.RotateWorldAround(probe.GroundPivot, qTilt);
                leveledPitch = probe.GroundPitchDeg;
                leveledRoll = probe.GroundRollDeg;

                // Re-probe on the leveled cloud so NearDepth and GroundY reflect the flat floor.
                settled = HandInput.ToUnity(r.FinalModel) * _sceneMatrix;
                var leveledProbe = PdsScene.ProbePositions(_probePoints, _probePoints.Length,
                                                           HandInput.ToCore(settled), HandInput.ToCore(eye),
                                                           HandInput.ToCore(fwd), r.Seed,
                                                           cfg.NearPercentile, cfg.GroundPercentile,
                                                           cfg.GroundCorridorMeters, cfg.GroundLateralMeters);
                if (leveledProbe.Samples >= 8) probe = leveledProbe;
            }

            // Per-scene distance only counts when the global standoff is switched off (0): the scene
            // entries carry the original's anchor offsets, not standoff distances.
            float target = cfg.TargetDistance > 0.05f
                ? cfg.TargetDistance
                : (_entry != null && _entry.RevealDistance > 0.05f ? _entry.RevealDistance : 1.1f);

            // Slide only along the original photo's optical axis (depth) and world up (floor):
            // shifting laterally by -probe.Lateral pulls asymmetric scenes metres off-axis so the
            // viewer looks at the foreground from a sideways angle instead of the photo's viewpoint.
            Vector3 delta = fwd * (target - probe.NearDepth);

            float ground = probe.GroundY;
            // With Floor tracking origin, y = 0 is the real room floor. If the runtime fell back to
            // Device/Eye origin (eye.y near 0), place the floor one standing eye-height below the camera
            // rather than pulling the scene's floor up to eye level.
            float targetFloorY = (_trackingOrigin == TrackingOriginModeFlags.Floor.ToString() || eye.y > 0.65f)
                ? 0f
                : eye.y - 1.55f;
            if (cfg.AlignFloor)
            {
                float floorShift = targetFloorY - ground;
                if (Mathf.Abs(floorShift) > cfg.AlignFloorMax)
                {
                    Debug.LogWarning($"[place] ground={ground:0.00}m exceeds alignFloorMax=" +
                                     $"{cfg.AlignFloorMax:0.0}m ({probe.GroundSamples} corridor splats); " +
                                     "floor correction skipped");
                }
                else delta.y += floorShift;
            }
            r.ShiftWorld(HandInput.ToCore(delta));

            // Radius of the condensation wave, measured after the shift so the last splat is inside it.
            var moved = HandInput.ToUnity(r.FinalModel) * _sceneMatrix;
            Vector3 seedWorld = HandInput.ToUnity(r.Seed);
            float radius = 0.5f;
            _distScratch.Clear();
            for (int i = 0; i < _samples.Count; i++)
            {
                var q = moved.MultiplyPoint3x4(HandInput.ToUnity(_samples[i]));
                float d = Vector3.Distance(q, seedWorld);
                radius = Mathf.Max(radius, d);
                _distScratch.Add(d);
            }
            _revealRadius = radius;
            _revealNearRadius = radius;
            if (_distScratch.Count > 4)
            {
                _distScratch.Sort();
                _revealNearRadius = Mathf.Clamp(_distScratch[(int)((_distScratch.Count - 1) * 0.72f)], 0.8f, radius);
            }
            _revealSeedWorld = seedWorld;
            BuildScanBytes(moved, seedWorld);

            Debug.Log($"[place] near={probe.NearDepth:0.00}m (target {target:0.00}) ground={ground:0.00}m->floorY={targetFloorY:0.00}m " +
                      $"level=({leveledPitch:+0.0;-0.0;0.0},{leveledRoll:+0.0;-0.0;0.0})deg " +
                      $"plane={probe.GroundPlaneInliers}/{probe.GroundPlaneCells} " +
                      $"({probe.GroundSamples} corridor) lateral={probe.Lateral:0.00}m far={probe.FarDepth:0.0}m " +
                      $"radius={radius:0.0}m nearR={_revealNearRadius:0.0}m delta=({delta.x:0.00},{delta.y:0.00},{delta.z:0.00}) origin={_trackingOrigin}");
        }

        Reveal NewReveal(Vec3 seed, Mat4 head, double now)
        {
            var r = new Reveal(seed, head, _samples, now, _cfg.Choreography);
            PlaceReveal(r);
            return r;
        }

        /// <summary>
        /// A sync changed the library: fold scene files the app has not seen into the scene list and drop
        /// entries whose .pds is gone, without reloading the running scene or restarting the app.
        /// </summary>
        void OnLibraryChanged() => SyncSceneList(true);

        /// <summary>Runs the configured sync, or keeps looking for a server when libraryUrl is "auto".</summary>
        void StepLibrary()
        {
            if (_librarySync != null)
            {
                _librarySync.Tick(OnLibraryChanged);
                return;
            }
            if (_cfg == null || !_cfg.LibraryAutoSync ||
                !string.Equals(_cfg.LibraryUrl, "auto", StringComparison.OrdinalIgnoreCase))
                return;

            string found = _discoveredUrl;
            if (!string.IsNullOrEmpty(found))
            {
                _discoveredUrl = null;
                _librarySync = new LibrarySync(found, _cfg.LibraryRoot, _cfg.LibrarySyncSeconds);
                Debug.Log($"[lib] discovered {found}");
                return;
            }
            if (Time.unscaledTime < _nextDiscoveryAt || (_discovery != null && _discovery.IsAlive)) return;
            _nextDiscoveryAt = Time.unscaledTime + 10f;
            _discovery = new Thread(() => { _discoveredUrl = LibraryDiscovery.Find(1500); })
                { IsBackground = true, Name = "LibraryDiscovery" };
            _discovery.Start();
        }

        /// <summary>
        /// Rebuilds the scene list from the library directory: entries whose .pds is gone are dropped and
        /// files the list has never seen are added. A static config list goes stale the moment a scene is
        /// deleted through the server - the app then offers a scene whose file no longer exists and every
        /// attempt to switch to it fails with "missing scene".
        /// </summary>
        void SyncSceneList(bool reloadIfCurrentMissing)
        {
            int before = _cfg.Scenes.Count;
            int added = 0;
            string dir = _cfg.LibraryRoot;
            try
            {
                var known = new HashSet<string>();
                foreach (var e in _cfg.Scenes) known.Add(e.Id);
                foreach (var path in Directory.GetFiles(dir, "*.pds"))
                {
                    string id = Path.GetFileNameWithoutExtension(path);
                    if (!known.Add(id)) continue;
                    var entry = new SceneEntry
                    {
                        Id = id, Title = id, TitleEN = id,
                        Model = Path.GetFileName(path),
                        RevealDistance = 0.36f, RevealScale = 0.86f, MirrorX = true,
                    };
                    string side = Path.Combine(dir, id + ".json");
                    if (File.Exists(side))
                    {
                        try
                        {
                            var o = Json.AsObject(Json.Parse(File.ReadAllText(side)));
                            entry.Title = Json.GetString(o, "title", id);
                            entry.TitleEN = Json.GetString(o, "titleEN", entry.Title);
                            entry.Photo = Json.GetString(o, "photo", "");
                            entry.RevealScale = Json.GetFloat(o, "revealScale", entry.RevealScale);
                            entry.MirrorX = Json.GetBool(o, "mirrorX", entry.MirrorX);
                        }
                        catch (Exception e)
                        {
                            Debug.LogWarning($"[lib] sidecar {id}: {e.Message}");
                        }
                    }
                    if (string.IsNullOrEmpty(entry.Photo) && File.Exists(Path.Combine(dir, id + ".jpg")))
                        entry.Photo = id + ".jpg";
                    _cfg.Scenes.Add(entry);
                    added++;
                }

                // A scene deleted on the server must leave the list too.
                for (int i = _cfg.Scenes.Count - 1; i >= 0; i--)
                    if (!File.Exists(Path.Combine(dir, _cfg.Scenes[i].Model))) _cfg.Scenes.RemoveAt(i);
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[lib] rescan: {e.Message}");
            }

            Debug.Log($"[lib] scenes {before} -> {_cfg.Scenes.Count} (+{added})");
            if (_archive != null) _archive.SetScenes(_cfg.Scenes);
            _preloader?.Configure(_cfg.Scenes, _cfg.LibraryRoot,
                                  !string.IsNullOrEmpty(_selectedSceneId) ? _selectedSceneId : _entry?.Id,
                                  _entry?.Id);
            if (_cfg.Scenes.Count == 0) return;
            if (!reloadIfCurrentMissing) return;
            if (_entry == null || IndexOf(_entry.Id) < 0)
            {
                _hint = "scene list changed";
                LoadScene(0);
            }
        }

        void BuildSound()
        {
            if (_sound != null) return;
            var go = new GameObject("SoundEngine");
            go.transform.SetParent(transform, false);
            _sound = go.AddComponent<SoundEngine>();
            _sound.Build();
        }

        /// <summary>
        /// The archive replaces the start card: it is the way scenes are chosen from here on.
        /// </summary>
        void BuildArchivePanel()
        {
            if (_archive != null) return;
            var go = new GameObject("SceneArchivePanel");
            go.transform.SetParent(transform, false);
            _archive = go.AddComponent<SceneArchivePanel>();
            _archive.ExtractRequested += ExtractSceneAt;
            _archive.ClearRequested += BeginPurge;
            _archive.SceneSelected += OnArchiveSceneSelected;
            _archive.Build(_cam != null ? _cam.transform : _head, _cam, _cfg.Scenes, _cfg.LibraryRoot, _hands,
                           PanelShader, ShardShader, _sound);
            HideLegacyPhoto();
            if (_startCard != null) _startCard.SetActive(false);
            Debug.Log($"[panel] archive built with {_cfg.Scenes.Count} scenes");
        }

        void OnArchiveSceneSelected(string id)
        {
            _selectedSceneId = id;
            _preloader?.Prioritize(id);
        }

        /// <summary>
        /// Called by the panel when the print is pinched and released: if another scene is still
        /// live, de-rez it cleanly first, then boot the new scene in and bind the incoming particles.
        /// </summary>
        public void ExtractSceneAt(string id, Vector3 world)
        {
            ExtractSceneAt(id, world, HeadMatrix());
        }

        void ExtractSceneAt(string id, Vector3 world, Mat4 extractHead)
        {
            int idx = IndexOf(id);
            if (idx < 0)
            {
                Debug.LogWarning($"[panel] extract {id}: not in the scene list");
                return;
            }
            _selectedSceneId = id;
            _preloader?.Prioritize(id);
            bool hasLive = _manualReveal != null || (_dance != null && _dance.Reveal != null);
            if ((hasLive && idx != _sceneIndex) || (_purge > 0f && idx != _sceneIndex))
            {
                _pendingExtractId = id;
                _pendingExtractWorld = world;
                _pendingExtractHead = extractHead;
                _hasPendingExtractHead = true;
                _hasPendingExtract = true;
                _pendingSceneIndex = -1;
                _pendingAutoReveal = false;
                _hasWaitingScene = false;
                BeginPurge(0.38f, false);
                Debug.Log($"[panel] queued extract {id} after purge");
                return;
            }

            _purge = 0f;
            _hasPendingExtract = false;
            _hasPendingExtractHead = false;
            _pendingSceneIndex = -1;
            _pendingAutoReveal = false;
            _hasWaitingScene = false;

            bool needBind = idx != _sceneIndex || _activeAsset == null || _activeAsset.IsDisposed || _splats.Count == 0;
            if (needBind)
            {
                if (_preloader != null && _preloader.TryGetReady(id, out var readyAsset))
                {
                    ApplyLoadedAsset(idx, readyAsset);
                }
                else
                {
                    // Rare case (e.g. cold first launch or fresh LibrarySync): never block the
                    // dissolve/particle animation on the main thread; finish uploading slices across
                    // frames and start the 3D scene the instant GPU upload completes.
                    _hasWaitingScene = true;
                    _waitingSceneId = id;
                    _waitingStartReveal = true;
                    _waitingRevealWorld = world;
                    _waitingRevealHead = extractHead;
                    _hasWaitingRevealHead = true;
                    _waitingAutoReveal = false;
                    _preloader?.Prioritize(id);
                    Debug.Log($"[panel] streaming {id} asynchronously while particles launch");
                    return;
                }
            }

            double now = Time.timeAsDouble;
            _manualReveal = NewReveal(HandInput.ToCore(world), extractHead, now);
            PushIntegrationTargets(_manualReveal);
            Debug.Log($"[panel] extracting {id} at {world.x:0.00},{world.y:0.00},{world.z:0.00}");
        }

        float _purge;
        float _purgeDuration = 0.65f;
        bool _purgeResetIdle;
        string _pendingExtractId;
        Vector3 _pendingExtractWorld;
        Mat4 _pendingExtractHead;
        bool _hasPendingExtractHead;
        bool _hasPendingExtract;
        int _pendingSceneIndex = -1;
        bool _pendingAutoReveal;
        Matrix4x4 _lastDrawnModel = Matrix4x4.identity;
        Vector3 _purgeOrigin;
        Vector3 _revealSeedWorld;
        float _revealNearRadius = 1f;
        Reveal _audioRevealRef;
        bool _audioRevealLocked;
        bool _hasLastDanceHand;
        Vector3 _lastDanceHand;
        float _danceHandSpeed;
        readonly List<float> _distScratch = new List<float>(2048);

        struct PurgeSpark
        {
            public Vector3 origin, drift;
            public float delay, dur, size, variant;
        }
        const int PurgeSparkCount = 320;
        readonly PurgeSpark[] _purgeSparks = new PurgeSpark[PurgeSparkCount];
        int _purgeSparkActive;
        double _purgeSparkT0 = -99.0;

        const int ScanByteCount = 140;
        readonly Vector3[] _scanPos = new Vector3[ScanByteCount];
        readonly float[] _scanDist = new float[ScanByteCount];
        readonly float[] _scanRand = new float[ScanByteCount];
        int _scanByteCount;

        // Subtle standing-scene lag bursts & micro-glitch byte sparks.
        struct IdleGlitchSpark
        {
            public Vector3 origin, drift;
            public float dur, size, variant;
        }
        const int IdleGlitchSparkMax = 16;
        readonly IdleGlitchSpark[] _idleGlitchSparks = new IdleGlitchSpark[IdleGlitchSparkMax];
        int _idleGlitchSparkActive;
        double _idleGlitchSparkT0 = -99.0;
        int _idleGlitchCursor;
        float _standingGlitchFade;
        float _standingBurst;
        float _standingBurstDecay = 6.5f;
        float _nextStandingBurst;
        bool _standingEchoPending;

        void ResetStandingGlitch()
        {
            _standingGlitchFade = 0f;
            _standingBurst = 0f;
            _nextStandingBurst = 0f;
            _standingEchoPending = false;
            _idleGlitchSparkActive = 0;
        }

        void StepStandingGlitch(float dt, Vector3 sceneCenterWorld)
        {
            _standingGlitchFade = Mathf.MoveTowards(_standingGlitchFade, 1f, dt * 1.1f);
            _standingBurst = Mathf.Max(0f, _standingBurst - dt * _standingBurstDecay);

            float nowT = Time.time;
            if (_nextStandingBurst <= 0f)
            {
                _nextStandingBurst = nowT + UnityEngine.Random.Range(2.2f, 3.8f);
                return;
            }
            if (nowT < _nextStandingBurst) return;

            if (_standingEchoPending)
            {
                // Soft secondary echo hiccup for an organic double-frame lag feel.
                _standingEchoPending = false;
                _standingBurst = Mathf.Max(_standingBurst, UnityEngine.Random.Range(0.20f, 0.36f));
                _standingBurstDecay = UnityEngine.Random.Range(4.2f, 6.4f);
                _nextStandingBurst = nowT + UnityEngine.Random.Range(4.0f, 7.8f);
            }
            else
            {
                _standingBurst = UnityEngine.Random.Range(0.28f, 0.60f);
                _standingBurstDecay = UnityEngine.Random.Range(3.2f, 5.2f);
                SpawnIdleGlitchSparks(sceneCenterWorld.y + UnityEngine.Random.Range(-0.75f, 0.75f));
                if (UnityEngine.Random.value < 0.20f)
                {
                    _standingEchoPending = true;
                    _nextStandingBurst = nowT + UnityEngine.Random.Range(0.16f, 0.28f);
                }
                else
                {
                    _nextStandingBurst = nowT + UnityEngine.Random.Range(3.8f, 7.5f);
                }
            }
        }

        void SpawnIdleGlitchSparks(float focusY)
        {
            _idleGlitchSparkActive = 0;
            if (_samples.Count == 0) return;
            _idleGlitchSparkT0 = Time.timeAsDouble;
            Vector3 eye = _cam != null ? _cam.transform.position : Vector3.zero;
            Vector3 right = _cam != null ? _cam.transform.right : Vector3.right;
            int targetCount = UnityEngine.Random.Range(3, 7);
            int count = _samples.Count;
            int step = Mathf.Max(1, count / 48);
            _idleGlitchCursor = (_idleGlitchCursor + 17) % count;

            for (int n = 0; n < count && _idleGlitchSparkActive < targetCount; n += step)
            {
                int i = (_idleGlitchCursor + n) % count;
                Vector3 w = _lastDrawnModel.MultiplyPoint3x4(HandInput.ToUnity(_samples[i]));
                if (_cam != null && Vector3.Distance(w, eye) > 5.5f) continue;
                if (Mathf.Abs(w.y - focusY) > 0.42f && n < count / 2) continue;

                float h1 = Mathf.Sin((i + _idleGlitchCursor + 5) * 12.9898f) * 43758.5453f; h1 -= Mathf.Floor(h1);
                float h2 = Mathf.Sin((i + _idleGlitchCursor + 23) * 78.233f) * 19453.17f;  h2 -= Mathf.Floor(h2);
                _idleGlitchSparks[_idleGlitchSparkActive++] = new IdleGlitchSpark
                {
                    origin = w,
                    drift = right * ((h1 - 0.5f) * 0.036f) + Vector3.up * ((h2 - 0.5f) * 0.012f),
                    dur = 0.16f + h2 * 0.14f,
                    size = 0.0022f + h1 * 0.0020f,
                    variant = h1
                };
            }
        }

        void PushIntegrationTargets(Reveal r)
        {
            if (_archive == null || r == null || _cam == null || _samples.Count == 0) return;
            var settled = HandInput.ToUnity(r.FinalModel) * _sceneMatrix;
            Vector3 eye = HandInput.ToUnity(r.HeadPosition);
            Vector3 fwd = HandInput.ToUnity(r.Forward);
            fwd.y = 0f;
            fwd = fwd.sqrMagnitude > 1e-4f ? fwd.normalized : LevelForward(_cam.transform);
            Vector3 right = Vector3.Cross(Vector3.up, fwd).normalized;
            _archive.SetIntegrationTargets(_samples, settled, eye, fwd, right, Vector3.up);
        }

        void BuildScanBytes(Matrix4x4 settledMatrix, Vector3 seedWorld)
        {
            _scanByteCount = 0;
            if (_samples.Count == 0) return;
            int step = Mathf.Max(1, _samples.Count / ScanByteCount);
            for (int i = 0; i < _samples.Count && _scanByteCount < ScanByteCount; i += step)
            {
                Vector3 q = settledMatrix.MultiplyPoint3x4(HandInput.ToUnity(_samples[i]));
                float d = Vector3.Distance(q, seedWorld);
                if (d < 0.15f || d > Mathf.Max(4.5f, _revealNearRadius * 1.4f)) continue;
                _scanPos[_scanByteCount] = q;
                _scanDist[_scanByteCount] = d;
                float h = Mathf.Sin((_scanByteCount + 1) * 12.9898f) * 43758.5453f;
                _scanRand[_scanByteCount] = h - Mathf.Floor(h);
                _scanByteCount++;
            }
        }

        void SpawnPurgeSparks(Matrix4x4 drawnModel)
        {
            _purgeSparkActive = 0;
            if (_samples.Count == 0) return;
            _purgeSparkT0 = Time.timeAsDouble;
            Vector3 eye = _cam != null ? _cam.transform.position : Vector3.zero;
            Vector3 right = _cam != null ? _cam.transform.right : Vector3.right;
            int step = Mathf.Max(1, _samples.Count / PurgeSparkCount);
            for (int i = 0; i < _samples.Count && _purgeSparkActive < PurgeSparkCount; i += step)
            {
                Vector3 w = drawnModel.MultiplyPoint3x4(HandInput.ToUnity(_samples[i]));
                if (_cam != null && Vector3.Distance(w, eye) > 9f) continue;
                float h1 = Mathf.Sin((i + 3) * 12.9898f) * 43758.5453f; h1 -= Mathf.Floor(h1);
                float h2 = Mathf.Sin((i + 17) * 78.233f) * 19453.17f;  h2 -= Mathf.Floor(h2);
                _purgeSparks[_purgeSparkActive++] = new PurgeSpark
                {
                    origin = w,
                    drift = right * ((h1 - 0.5f) * 0.42f) + Vector3.up * (0.28f + 0.48f * h2),
                    delay = h1 * (_purgeDuration * 0.45f),
                    dur = 0.28f + h2 * 0.34f,
                    size = 0.0055f + h2 * 0.0085f,
                    variant = h1
                };
            }
        }

        static uint PackColor(Color c)
        {
            return (uint)Mathf.Clamp(c.r * 255f, 0f, 255f)
                 | ((uint)Mathf.Clamp(c.g * 255f, 0f, 255f) << 8)
                 | ((uint)Mathf.Clamp(c.b * 255f, 0f, 255f) << 16);
        }

        static float AppearGlitchCurve(float prog)
        {
            float boot = Mathf.Exp(-prog * 10.5f);
            float pulse1 = Mathf.Exp(-Mathf.Pow((prog - 0.30f) / 0.055f, 2f)) * 0.52f;
            float pulse2 = Mathf.Exp(-Mathf.Pow((prog - 0.64f) / 0.045f, 2f)) * 0.32f;
            return Mathf.Clamp01((boot + pulse1 + pulse2) * (1f - Mathf.SmoothStep(0.80f, 0.96f, prog)));
        }

        static float PurgeGlitchCurve(float k)
        {
            float breach = Mathf.Exp(-k * 5.5f) * 0.95f;
            float surge = Mathf.Exp(-Mathf.Pow((k - 0.48f) / 0.14f, 2f)) * 0.78f;
            float tail = Mathf.Sin(k * Mathf.PI) * 0.45f;
            return Mathf.Clamp01(breach + surge + tail);
        }

        void AppendTransitionGlows(List<Glow> glows, Reveal activeReveal, double now)
        {
            if (glows == null) return;

            // De-rez data sparks lifting off the disappearing scene.
            if (_purgeSparkActive > 0)
            {
                float age = (float)(now - _purgeSparkT0);
                if (age > 1.35f)
                {
                    _purgeSparkActive = 0;
                }
                else
                {
                    for (int i = 0; i < _purgeSparkActive; i++)
                    {
                        var sp = _purgeSparks[i];
                        float u = (age - sp.delay) / sp.dur;
                        if (u <= 0f || u >= 1f) continue;
                        // Quantized digital lift steps + smooth horizontal shear.
                        float qStep = Mathf.Floor(u * 7f) / 7f;
                        Vector3 p = sp.origin + new Vector3(sp.drift.x * u, sp.drift.y * Mathf.Lerp(qStep, u, 0.45f), sp.drift.z * u);
                        Color col = sp.variant > 0.72f ? PanelWidgets.Cyan
                                  : sp.variant > 0.40f ? PanelWidgets.Yellow : PanelWidgets.Red;
                        float env = Mathf.Sin(u * Mathf.PI);
                        glows.Add(new Glow
                        {
                            Center = new Vec3(p.x, p.y, p.z),
                            Opacity = 0.92f * env,
                            Radius = sp.size * (1.15f - 0.55f * u),
                            Color = PackColor(col),
                            Softness = -0.88f,
                            Lift = 0.75f
                        });
                    }
                }
            }

            // Scan-frontier lock-in bytes riding the expanding materialization shell.
            if (_purge <= 0f && activeReveal != null && _splats != null && _splats.FxMode == 1 && _scanByteCount > 0)
            {
                float growth = activeReveal.Growth(now);
                float prog = activeReveal.Progress(now);
                float band = Mathf.Max(0.24f, _splats.RevealBand * 1.25f);
                float env = 1f - Mathf.SmoothStep(0.84f, 0.99f, prog);
                Vector3 seed = HandInput.ToUnity(activeReveal.Seed);
                Vector3 moveOffset = _sceneMover != null ? HandInput.ToUnity(_sceneMover.Offset) : Vector3.zero;
                for (int i = 0; i < _scanByteCount; i++)
                {
                    float curD = _scanDist[i] * growth;
                    float diff = Mathf.Abs(curD - _splats.RevealFront);
                    if (diff > band) continue;
                    float k = 1f - diff / band;
                    Vector3 p = Vector3.Lerp(seed, _scanPos[i], growth) + moveOffset;
                    Color col = _scanRand[i] > 0.55f ? PanelWidgets.Yellow : PanelWidgets.Cyan;
                    glows.Add(new Glow
                    {
                        Center = new Vec3(p.x, p.y, p.z),
                        Opacity = 0.85f * k * env,
                        Radius = (0.006f + 0.007f * _scanRand[i]) * (0.65f + 0.55f * k),
                        Color = PackColor(col),
                        Softness = -0.85f,
                        Lift = 0.80f
                    });
                }
            }

            // Sparse crisp byte-glitch motes flickering off the standing scene during lag bursts.
            if (_purge <= 0f && activeReveal != null && _splats != null && _splats.FxMode == 3 && _idleGlitchSparkActive > 0)
            {
                float age = (float)(now - _idleGlitchSparkT0);
                if (age > 0.34f)
                {
                    _idleGlitchSparkActive = 0;
                }
                else
                {
                    for (int i = 0; i < _idleGlitchSparkActive; i++)
                    {
                        var sp = _idleGlitchSparks[i];
                        float u = age / sp.dur;
                        if (u <= 0f || u >= 1f) continue;
                        // Quantized horizontal stutter steps so motes read as signal lag, not smooth float.
                        float qStep = Mathf.Floor(u * 5f) / 5f;
                        Vector3 p = sp.origin + sp.drift * qStep;
                        Color col = sp.variant > 0.68f ? PanelWidgets.Yellow : PanelWidgets.Cyan;
                        float env = Mathf.Sin(u * Mathf.PI);
                        glows.Add(new Glow
                        {
                            Center = new Vec3(p.x, p.y, p.z),
                            Opacity = 0.38f * env,
                            Radius = sp.size * (0.85f + 0.25f * env),
                            Color = PackColor(col),
                            Softness = -0.88f,
                            Lift = 0.42f
                        });
                    }
                }
            }
        }

        /// <summary>Takes the live scene back out of the room with a de-rez glitch-out.</summary>
        void BeginPurge()
        {
            _hasWaitingScene = false;
            BeginPurge(0.65f, false);
        }

        void BeginPurge(float duration, bool resetIdle)
        {
            if (_manualReveal == null && (_dance == null || _dance.Reveal == null)) return;
            if (_purge > 0f)
            {
                _purgeDuration = Mathf.Min(_purgeDuration, Mathf.Max(0.18f, duration));
                _purgeResetIdle |= resetIdle;
                return;
            }
            _purge = 0.0001f;
            _purgeDuration = Mathf.Max(0.18f, duration);
            _purgeResetIdle = resetIdle;
            _autoRevealed = !resetIdle; // do not let the idle path put a scene straight back on manual purge
            _purgeOrigin = _cam != null ? _cam.transform.position + _cam.transform.forward * 1.1f : _revealSeedWorld;
            SpawnPurgeSparks(_lastDrawnModel);
            _sound?.UpdateSceneBuild(false, _purgeOrigin, 0f, 0f);
            _sound?.PlayScenePurge(_purgeOrigin, _purgeDuration);
            Debug.Log($"[panel] purge requested ({_purgeDuration:0.00}s)");
        }

        void StepPurge(float dt)
        {
            if (_purge <= 0f) return;
            _purge += dt / Mathf.Max(0.18f, _purgeDuration);
            float k = Mathf.Clamp01(_purge);
            if (_splats != null)
            {
                _splats.FxMode = 2;
                _splats.FxProgress = k;
                _splats.FxTime = Time.time;
                _splats.FxGlitch = PurgeGlitchCurve(k);
                _splats.RevealOrigin = _purgeOrigin;
                _splats.RevealFront = Mathf.Max(1.2f, _revealNearRadius);
                _splats.RevealFrontOn = false;
                _splats.GlobalAlpha = 1f;
            }
            if (k >= 1f)
            {
                _purge = 0f;
                _manualReveal = null;
                _dance?.Reset();
                _sceneMover?.Reset();
                _budgetCtrl?.Reset();
                _hasSceneLodBands = false;
                _baseBinFar = 1000f;
                if (_archive != null) _archive.ExternalInputLock = false;
                if (_virtualHands != null) _virtualHands.SceneMoveActive = false;
                if (_purgeResetIdle)
                {
                    _autoRevealed = false;
                    _xrStartAt = -1;
                    _hasFrozenPhone = false;
                    _placeLogged = false;
                    _purgeResetIdle = false;
                }
                if (_splats != null)
                {
                    _splats.FxMode = 0;
                    _splats.FxGlitch = 0f;
                    _splats.GlobalAlpha = 1f;
                    _splats.Visible = false;
                }
                if (_hasPendingExtract)
                {
                    string id = _pendingExtractId;
                    Vector3 w = _pendingExtractWorld;
                    Mat4 h = _hasPendingExtractHead ? _pendingExtractHead : HeadMatrix();
                    _hasPendingExtract = false;
                    _hasPendingExtractHead = false;
                    _pendingExtractId = null;
                    ExtractSceneAt(id, w, h);
                }
                else if (_pendingSceneIndex >= 0)
                {
                    int nextIdx = _pendingSceneIndex;
                    bool autoRev = _pendingAutoReveal;
                    _pendingSceneIndex = -1;
                    _pendingAutoReveal = false;
                    LoadScene(nextIdx, autoRev);
                }
            }
        }

        VirtualHands _virtualHands;

        void BuildHands()
        {
            if (_cam == null || _hands == null) return;
            var go = new GameObject("VirtualHands");
            go.transform.SetParent(transform, false);
            _virtualHands = go.AddComponent<VirtualHands>();
            _virtualHands.Build(_hands, _cam, HandsShader);
        }

        void GameLog_Shot()
        {
            try
            {
                Debug.Log($"[shot] writing {_shotPath}");
                ScreenCapture.CaptureScreenshot(_shotPath);
            }
            catch (Exception e) { Debug.LogWarning($"[shot] {e.Message}"); }
        }

        void LoadScene(int index, bool autoRevealWhenReady = false)
        {
            if (_cfg.Scenes.Count == 0)
            {
                _hint = "config.json lists no scenes";
                return;
            }
            _sceneIndex = Mathf.Clamp(index, 0, _cfg.Scenes.Count - 1);
            _entry = _cfg.Scenes[_sceneIndex];
            string modelPath = ResolvePath(Path.Combine(_cfg.LibraryRoot, _entry.Model));

            if (!File.Exists(modelPath))
            {
                _hint = $"missing scene: {modelPath}";
                Debug.LogError(_hint);
                return;
            }

            _hasWaitingScene = false;
            _selectedSceneId = _entry.Id;

            try
            {
                SplatAsset ready = null;
                if (_preloader != null)
                {
                    if (_bench)
                    {
                        ready = _preloader.LoadSyncForBench(_entry.Id, modelPath, _entry.Id);
                    }
                    else
                    {
                        if (!_preloader.TryGetReady(_entry.Id, out ready) && _activeAsset == null)
                        {
                            // If the splash-screen worker already read the initial scene into RAM,
                            // finish its GPU upload now (~5 ms) so it is ready on frame 1.
                            if (_preloader.TryFinishInitialFromRam(_entry.Id, _entry.Id))
                                _preloader.TryGetReady(_entry.Id, out ready);
                        }
                    }
                }

                if (ready != null)
                {
                    ApplyLoadedAsset(_sceneIndex, ready);
                    if (autoRevealWhenReady && _splats != null && _splats.Count > 0 && _cam != null)
                    {
                        var p = _cam.transform.position + _cam.transform.forward * 0.45f - _cam.transform.up * 0.16f;
                        _manualReveal = NewReveal(HandInput.ToCore(p), HeadMatrix(), Time.timeAsDouble);
                        _autoRevealed = true;
                        _archive?.SetLiveScene(_entry.Id);
                    }
                }
                else
                {
                    // Scene is still being streamed on the background thread: return immediately
                    // without freezing the frame; StepWaitingScene completes binding once uploaded.
                    _manualReveal = null;
                    _autoRevealed = false;
                    _xrStartAt = -1;
                    _hasWaitingScene = true;
                    _waitingSceneId = _entry.Id;
                    _waitingStartReveal = autoRevealWhenReady;
                    _hasWaitingRevealHead = false;
                    _waitingAutoReveal = autoRevealWhenReady;
                    _preloader?.Prioritize(_entry.Id);
                }
            }
            catch (Exception e)
            {
                HandleSceneFailure(_entry.Id, $"{e.GetType().Name}: {e.Message}");
            }
        }

        void HandleSceneFailure(string id, string error)
        {
            _hint = $"scene failed: {error}";
            Debug.LogError($"PinchDrop: {_hint}");
            _hasWaitingScene = false;
            // One unusable file must not leave the app stuck forever: skip it and load the next scene,
            // at most once per entry per session.
            if (!string.IsNullOrEmpty(id) && _badScenes.Add(id) && _badScenes.Count < _cfg.Scenes.Count)
            {
                Debug.Log($"[scene] {id} unusable, trying the next one");
                LoadScene((_sceneIndex + 1) % _cfg.Scenes.Count);
            }
        }

        void StepWaitingScene()
        {
            if (!_hasWaitingScene || _preloader == null) return;
            if (_preloader.TryGetError(_waitingSceneId, out string err))
            {
                HandleSceneFailure(_waitingSceneId, err);
                return;
            }
            if (!_preloader.TryGetReady(_waitingSceneId, out var asset)) return;

            string id = _waitingSceneId;
            bool startReveal = _waitingStartReveal;
            bool autoRev = _waitingAutoReveal;
            Vector3 world = _waitingRevealWorld;
            Mat4 waitHead = _hasWaitingRevealHead ? _waitingRevealHead : HeadMatrix();
            _hasWaitingScene = false;
            _hasWaitingRevealHead = false;

            int idx = IndexOf(id);
            if (idx < 0) return;
            ApplyLoadedAsset(idx, asset);

            if (startReveal && _cam != null)
            {
                Vector3 seed = autoRev
                    ? _cam.transform.position + _cam.transform.forward * 0.45f - _cam.transform.up * 0.16f
                    : world;
                _manualReveal = NewReveal(HandInput.ToCore(seed), autoRev ? HeadMatrix() : waitHead, Time.timeAsDouble);
                if (autoRev) _autoRevealed = true;
                PushIntegrationTargets(_manualReveal);
                _archive?.SetLiveScene(_entry != null ? _entry.Id : null);
                Debug.Log($"[panel] async extract ready for {id}");
            }
        }

        void ApplyLoadedAsset(int index, SplatAsset asset)
        {
            // A new scene starts unrevealed: otherwise the previous reveal (anchored in world space)
            // stays on screen and the new scene appears already open in the old spot.
            _sceneIndex = index;
            _entry = _cfg.Scenes[index];
            _activeAsset = asset;
            _probePoints = asset.ProbePoints;
            _manualReveal = null;
            _autoRevealed = false;
            _xrStartAt = -1;
            _sceneMover?.Reset();
            _budgetCtrl?.Reset();
            _hasSceneLodBands = false;
            _baseBinFar = 1000f;
            if (_archive != null) _archive.ExternalInputLock = false;
            if (_virtualHands != null) _virtualHands.SceneMoveActive = false;
            _sceneMatrix = HandInput.ToUnity(asset.BaseSceneMatrix);
            if (_entry.MirrorX)
            {
                // Applied in the file's own space, so it is a plain -X: the source frame is right-handed
                // OpenCV (x right, y down, z forward) while the model chain expects the shipped assets'
                // handedness, and without this the scene reads as a mirror image. Cull is Off in the
                // splat shader, and the covariance goes through the model matrix (5.7.0), so a mirror
                // here is consistent for the quad, its ellipsoid and the placement probe alike.
                _sceneMatrix = _sceneMatrix * Matrix4x4.Scale(new Vector3(-1f, 1f, 1f));
                Debug.Log($"[scene] {_entry.Id}: mirrored left-to-right");
            }
            _revealRadius = 1f;
            _placeLogged = false;
            if (_cfg.Render.SceneSizeMeters > 0.05f)
            {
                // Optional: shrink the cloud in its own space by folding the factor into the scene
                // matrix once at load. Off by default (sceneSizeMeters = 0) - these captures are
                // already life-size, and a shrunk one reads as a diorama. A per-frame placement
                // correction computed from the ANIMATED reveal matrix was the earlier mistake here:
                // on the first frame that matrix is a 10 cm blob in the palm, so the settle-time
                // offset landed the blob centimetres from the eyes.
                var bmin = HandInput.ToUnity(asset.BoundsMin);
                var bmax = HandInput.ToUnity(asset.BoundsMax);
                var bsize = bmax - bmin;
                float ext = Mathf.Max(bsize.x, bsize.z);
                if (ext > 0.01f)
                {
                    float k = _cfg.Render.SceneSizeMeters / ext;
                    var piv = (bmin + bmax) * 0.5f;
                    _sceneMatrix = Matrix4x4.Translate(piv) * Matrix4x4.Scale(Vector3.one * k) *
                                   Matrix4x4.Translate(-piv) * _sceneMatrix;
                    // Put the cloud's centroid on the model origin so the reveal's own coordinates are
                    // measured from the cloud, not from wherever the capture happened to sit.
                    var acc = Vector3.zero;
                    float n2 = 0f;
                    var pts = asset.SamplePoints;
                    int step = Mathf.Max(1, pts.Length / 512);
                    for (int i = 0; i < pts.Length; i += step)
                    {
                        acc += _sceneMatrix.MultiplyPoint3x4(HandInput.ToUnity(pts[i]));
                        n2 += 1f;
                    }
                    if (n2 > 0f) _sceneMatrix = Matrix4x4.Translate(-(acc / n2)) * _sceneMatrix;
                    Debug.Log($"[place] scene scale k={k:0.000} extent={ext:0.0}m -> " +
                              $"{_cfg.Render.SceneSizeMeters:0.0}m, centroid at origin");
                }
            }
            {
                Vector3 bmin = HandInput.ToUnity(asset.BoundsMin);
                Vector3 bmax = HandInput.ToUnity(asset.BoundsMax);
                _sceneCentre = (bmin + bmax) * 0.5f;
                Vector3 ext = (bmax - bmin) * 0.5f;
                _sceneRadius = Mathf.Max(0.2f, ext.magnitude * Mathf.Abs(_sceneMatrix.lossyScale.x));
            }
            _samples.Clear();
            if (asset.SamplePoints != null)
            {
                for (int i = 0; i < asset.SamplePoints.Length; i++)
                    _samples.Add(asset.SamplePoints[i]);
            }

            _splats.MaxScreenRadiusPx = _entry.MaxScreenRadiusPx > 0f
                ? _entry.MaxScreenRadiusPx
                : _cfg.Render.MaxScreenRadiusPx;
            _splats.BinNear = 0.05f;
            _splats.BinFar = 1000f;
            _splats.BindAsset(asset);
            if (_entry.MaxScreenRadiusPx > 0f)
                Debug.Log($"[scene] {_entry.Id}: splat radius capped at {_entry.MaxScreenRadiusPx:0} px");
            if (_particles == null) _particles = new ParticleRenderer(ParticleShader, _origin);

            PhotoColors colors = GetOrLoadPhotoColors(_entry);
            // Skip building the legacy floating photo quad when the archive panel is active
            // (it was immediately hidden anyway, wasting a full JPEG decode on every scene switch).
            if (_archive == null)
            {
                var photoPath = ResolvePath(Path.Combine(_cfg.LibraryRoot, _entry.Photo));
                BuildPhotoCard(photoPath, colors.Aspect);
            }
            var choreoCfg = _cfg.Choreography;
            // The reveal's own anchor offset (the original's 0.36 m) is only the starting pose of the
            // animation: PlaceReveal then measures the drawn cloud and puts its first splats at
            // render.targetDistance, so this value can stay at the original's.
            choreoCfg.FinalDistance = _entry.RevealDistance > 0 ? _entry.RevealDistance : choreoCfg.FinalDistance;
            choreoCfg.FinalScale = _entry.RevealScale > 0 ? _entry.RevealScale : choreoCfg.FinalScale;
            _dance = new Choreography(colors, choreoCfg);
            _hint = "";
            // Compile the splat compute + indirect-draw pipelines ONCE on the first loaded scene.
            // Subsequent switches reuse the exact same persistent SplatRenderer and shader pipelines,
            // so no repeat warmup or stall is needed.
            if (!_pipelineWarmed)
            {
                _pipelineWarmed = true;
                _warmupUntil = Time.timeSinceLevelLoad + 0.5f;
            }
            Debug.Log($"PinchDrop: bound {_entry.Id}, {asset.Description}");
        }

        PhotoColors GetOrLoadPhotoColors(SceneEntry entry)
        {
            if (entry == null) return PhotoColors.Neutral(0.75f);
            if (_photoColorsCache.TryGetValue(entry.Id, out var cached)) return cached;

            PhotoColors colors = null;
            var cachedTex = _archive != null ? _archive.GetCachedPhoto(entry.Id) : null;
            if (cachedTex != null && cachedTex.isReadable)
            {
                colors = PhotoColorsFromTexture(cachedTex);
            }
            else if (!string.IsNullOrEmpty(entry.Photo))
            {
                string photoPath = ResolvePath(Path.Combine(_cfg.LibraryRoot, entry.Photo));
                colors = LoadPhoto(photoPath);
            }
            colors = colors ?? PhotoColors.Neutral(0.75f);
            _photoColorsCache[entry.Id] = colors;
            return colors;
        }

        static PhotoColors PhotoColorsFromTexture(Texture2D tex)
        {
            var src = tex.GetPixels32();
            int w = tex.width, h = tex.height;
            var grid = new byte[PhotoColors.Side * PhotoColors.Side * 3];
            for (int y = 0; y < PhotoColors.Side; y++)
            {
                for (int x = 0; x < PhotoColors.Side; x++)
                {
                    int sx = Mathf.Clamp(x * w / PhotoColors.Side, 0, w - 1);
                    int sy = Mathf.Clamp((PhotoColors.Side - 1 - y) * h / PhotoColors.Side, 0, h - 1);
                    var c = src[sy * w + sx];
                    int o = (y * PhotoColors.Side + x) * 3;
                    grid[o] = c.r;
                    grid[o + 1] = c.g;
                    grid[o + 2] = c.b;
                }
            }
            return new PhotoColors(grid, (float)w / Mathf.Max(1, h));
        }

        void HideLegacyPhoto()
        {
            if (_photoCard == null) return;
            if (_photoCard.gameObject.activeSelf) _photoCard.gameObject.SetActive(false);
        }

        void BuildPhotoCard(string path, float aspect)
        {
            if (_photoCard != null)
            {
                var mr = _photoCard.GetComponent<MeshRenderer>();
                if (mr != null && mr.sharedMaterial != null)
                {
                    if (mr.sharedMaterial.mainTexture != null) Destroy(mr.sharedMaterial.mainTexture);
                    Destroy(mr.sharedMaterial);
                }
                Destroy(_photoCard.gameObject);
            }
            var shader = PhotoShader != null ? PhotoShader : Shader.Find("PinchDrop/Photo");
            if (shader == null) shader = Resources.Load<Shader>("Photo");
            if (shader == null)
            {
                Debug.LogWarning("PinchDrop: photo shader missing, no print to pinch");
                return;
            }

            var go = GameObject.CreatePrimitive(PrimitiveType.Quad);
            go.name = "Photo";
            var col = go.GetComponent<Collider>();
            if (col != null) Destroy(col);
            _photoCard = go.transform;

            var mat = new Material(shader) { hideFlags = HideFlags.DontSave };
            if (!string.IsNullOrEmpty(path) && File.Exists(path))
            {
                var tex = new Texture2D(2, 2, TextureFormat.RGBA32, false);
                if (tex.LoadImage(File.ReadAllBytes(path)))
                {
                    tex.wrapMode = TextureWrapMode.Clamp;
                    mat.mainTexture = tex;
                }
                else
                {
                    Destroy(tex);
                }
            }

            go.GetComponent<MeshRenderer>().sharedMaterial = mat;

            // A 69 mm phone screen is too small to pinch at 55 cm; a print of ~13 cm reads as a photo
            // and keeps the same gesture geometry (the dance only uses the phone pose, not its size).
            float width = PhotoCardWidth();
            _photoCard.localScale = new Vector3(width, width / Mathf.Max(0.2f, aspect), 1f);
            HideLegacyPhoto();
        }

        PhotoColors LoadPhoto(string path)
        {
            try
            {
                if (!File.Exists(path)) return null;
                var tex = new Texture2D(2, 2, TextureFormat.RGBA32, false);
                if (!tex.LoadImage(File.ReadAllBytes(path))) return null;
                var result = PhotoColorsFromTexture(tex);
                Destroy(tex);
                return result;
            }
            catch (Exception e)
            {
                Debug.LogWarning($"PinchDrop: could not read photo {path}: {e.Message}");
                return null;
            }
        }

        // ---------------------------------------------------------------- frame

        void OnApplicationFocus(bool has)
        {
            // Hand tracking dies silently across a session pause: re-acquire the subsystem when the
            // viewer puts the headset back on instead of staying on the controller fallback forever.
            if (has) _hands?.Refresh();
        }

        void Update()
        {
            _preloader?.PumpGpuUploads(_hasWaitingScene, _entry != null ? _entry.Id : null, _selectedSceneId);
            StepWaitingScene();
            StepPurge(Time.deltaTime);
            TrackFps();
            StepLibrary();
            if (_shotPath != null && !_shotDone && Time.timeSinceLevelLoad > 6f)
            {
                _shotDone = true;
                GameLog_Shot();
            }
            // The XR input subsystem may not exist yet in Awake: retry the floor request for a few
            // seconds instead of settling for Device mode on the first frame of the session.
            if ((_trackingOrigin != TrackingOriginModeFlags.Floor.ToString() && _floorOriginTries < 5
                 || !_paced && _paceTries < 6) && Time.timeSinceLevelLoad >= _floorOriginNextAt)
            {
                _floorOriginNextAt = Time.timeSinceLevelLoad + 1f;
                if (_trackingOrigin != TrackingOriginModeFlags.Floor.ToString() && _floorOriginTries < 5)
                {
                    _floorOriginTries++;
                    ForceFloorOrigin();
                }
                if (!_paced && _paceTries < 6) { _paceTries++; ApplyFramePacing(); }
            }
            if (_splats == null || _dance == null || _particles == null)
            {
                RefreshCard(false);
                if (_diagAt <= Time.time)
                {
                    _diagAt = Time.time + 2f;
                    Debug.LogWarning($"[diag] not ready: splats={_splats != null} dance={_dance != null} " +
                                     $"hint='{_hint}' xr={XRSettings.isDeviceActive}");
                }
                return;
            }

            double now = Time.timeAsDouble;
            Mat4 head = HeadMatrix();

            PinchSample? hand = _hands.Sample();
            if (hand.HasValue && hand.Value.Gap.HasValue)
            {
                _gapNow = hand.Value.Gap.Value;
                if (_gapNow < _gapMin) _gapMin = _gapNow;
            }
            else _gapNow = -1f;
            // With the archive in place the old photo-in-the-palm choreography is retired: it kept a
            // floating print on screen and a pinch pulled the photo out of that instead of the panel.
            PinchSample? handForDance = _archive != null ? (PinchSample?)null : hand;
            // Losing the hand no longer cancels a latched pinch, so the dance needs an explicit reset
            // when the panel takes the gesture over: otherwise a transfer would keep flying behind it.
            if (_archive != null && _dance.IsTransferring) _dance.Reset();
            if (_archive != null && _archive.CapturesInput(hand)) hand = null;
            if (!XRSettings.isDeviceActive || _previewPinch)
                hand = PreviewHand(head, now);

            // Without image tracking the photo lives on a virtual plane in front of the viewer; the
            // gesture and the peel are unchanged.
            PhonePose phone = VirtualPhone(head);

            if (_resetAt > 0 && now >= _resetAt)
            {
                _resetAt = -1;
                _dance.Reset();
            }

            List<Glow> glows = null;
            Timed("choreo.Step", () => glows = _dance.Step(handForDance, phone, head, _samples, now));

            var nowReveal = _manualReveal ?? _dance.Reveal;
            if (!ReferenceEquals(nowReveal, _lastReveal))
            {
                _lastReveal = nowReveal;
                _sceneMover?.Reset();
                _budgetCtrl?.Reset();
                _hasSceneLodBands = false;
                _baseBinFar = 1000f;
                if (nowReveal != null)
                {
                    // The pinch gesture builds its reveal INSIDE the choreography, so this is the first
                    // place the app sees it; NewReveal only covers the preview/auto/trigger paths.
                    // Without this call the gesture reveal kept the stock head-relative anchor: the
                    // cloud started 2.5 m away, 0.5 m above the floor, and its reveal wave radius was
                    // never measured, so the wave hid the whole cloud until it switched off.
                    if (!ReferenceEquals(nowReveal, _manualReveal)) PlaceReveal(nowReveal);
                    if (_entry != null) _archive?.SetLiveScene(_entry.Id);
                    _revealSerial++;
                    var m = nowReveal.Model(now, Vec3.Zero);
                    Debug.Log($"[reveal] new #{_revealSerial} anchor={m.Translation.X:0.00},{m.Translation.Y:0.00},{m.Translation.Z:0.00}");
                }
                else _revealSerial = 0;
            }
            PhotoSurface? surface = _archive != null ? (PhotoSurface?)null : _dance.Surface(phone, now);

            // Fallback particle-drag audio when running legacy choreography without the archive panel.
            if (_archive == null && _sound != null)
            {
                bool dancePulling = _dance.IsTransferring || _dance.HasReceived;
                if (dancePulling && handForDance.HasValue)
                {
                    Vector3 hp = HandInput.ToUnity(handForDance.Value.Center);
                    if (_hasLastDanceHand && Time.deltaTime > 1e-4f)
                    {
                        float spd = Mathf.Min(1.8f, Vector3.Distance(hp, _lastDanceHand) / Time.deltaTime);
                        _danceHandSpeed = Mathf.Lerp(_danceHandSpeed, spd, Mathf.Clamp01(Time.deltaTime * 10f));
                    }
                    _lastDanceHand = hp;
                    _hasLastDanceHand = true;
                    _sound.UpdateParticleStream(true, hp, _dance.HasReceived ? 1f : 0.65f,
                                                Mathf.Clamp01(_danceHandSpeed / 1.1f));
                }
                else
                {
                    _hasLastDanceHand = false;
                    _danceHandSpeed = 0f;
                    _sound.UpdateParticleStream(false, _lastDanceHand, 0f, 0f);
                }
            }

            // Desktop preview has no headset and no hands: put the scene in front of the camera so the
            // renderer can be checked without a gesture. Press P to re-seed it.
            if (!XRSettings.isDeviceActive && !_autoRevealed && _manualReveal == null &&
                _activeAsset != null && _splats.Count > 0 && Time.timeSinceLevelLoad > 1.0f)
            {
                var seed = new Vec3(_cam.transform.position.x, _cam.transform.position.y - 0.25f,
                                    _cam.transform.position.z + 0.5f);
                _manualReveal = NewReveal(seed, head, now);
                _autoRevealed = true;
            }

            var activeReveal = _dance.Reveal ?? _manualReveal;
            if (_sceneMover != null)
            {
                bool canMove = activeReveal != null && _purge <= 0f && (_archive == null || !_archive.IsBusy);
                PinchSample? rightMove = canMove ? _hands.Sample(Handedness.Right) : (PinchSample?)null;
                PinchSample? leftSample = canMove ? _hands.Sample(Handedness.Left) : (PinchSample?)null;
                bool rightBlocked = _archive != null && _archive.CapturesInput(rightMove);
                bool leftBlocked = _archive != null && _archive.CapturesInput(leftSample);
                Vec3? leftAnchor = (canMove && _hands.TryGetMoveAnchor(Handedness.Left, out Vec3 la)) ? la : (Vec3?)null;
                _sceneMover.Step(canMove, rightMove, rightBlocked, leftAnchor, leftBlocked,
                                 HandInput.ToCore(_cam.transform.position), Time.unscaledDeltaTime,
                                 out bool moveEngaged, out bool moveReleased);
                if (_archive != null) _archive.ExternalInputLock = _sceneMover.IsActive;
                if (_virtualHands != null) _virtualHands.SceneMoveActive = _sceneMover.IsActive;
                if (moveEngaged)
                {
                    Vector3 sfxPos = leftAnchor.HasValue ? HandInput.ToUnity(leftAnchor.Value)
                        : (rightMove.HasValue ? HandInput.ToUnity(rightMove.Value.Center) : _cam.transform.position);
                    _sound?.PlayUiGrab(sfxPos);
                    Debug.Log("[move] engaged");
                }
                else if (moveReleased)
                {
                    Vector3 sfxPos = leftAnchor.HasValue ? HandInput.ToUnity(leftAnchor.Value) : _cam.transform.position;
                    _sound?.PlayUiRelease(sfxPos);
                    Debug.Log($"[move] released offset={_sceneMover.TargetOffset}");
                }
            }
            Mat4 model = Mat4.Identity;
            if (activeReveal != null)
            {
                var offset = activeReveal.PlacementOffset(
                    (float)_entry.HeightCM / 100f, (float)_entry.DepthCM / 100f);
                model = activeReveal.Model(now, offset);
                // Reveal LOD: while the scene is still growing it sits at arm's length and covers the
                // whole view, so every splat is a huge blended quad. 150 k of them look identical
                // during a 2 s growth and cost a quarter of the fill.
                float prog = activeReveal.Progress(now);
                // 4 while the cloud grows, 1 when it is settled: evenly thinned, so the whole scene is
                // visible from the first frame instead of chunks appearing one after another.
                // Drawing all 600k with the cloud a metre away puts every splat on screen and costs ~40 fps
                // on this GPU; thinning by stride is uniform, so halving the count is a density change,
                // not a hole in the scene. render.drawStrideSettled controls it.
                int settled = Mathf.Max(1, _cfg.Render.DrawStrideSettled);
                // Thin by hash inside Project (Splat.compute), not by index at draw time: an index
                // stride walks Morton order, so "every second splat" is a coherent half of the cloud.
                _splats.DrawStride = 1;
                _splats.GpuStride = prog < 0.999f ? Mathf.Max(2, settled) : settled;
                // Density by distance rather than by index: the fill budget goes to the near field,
                // where the extra splats are actually visible.
                float lodNear = _hasSceneLodBands ? _sceneLodNear : _cfg.Render.LodNearMeters;
                float lodMid = _hasSceneLodBands ? _sceneLodMid : _cfg.Render.LodMidMeters;
                _splats.LodNearMeters = lodNear;
                _splats.LodMidMeters = Mathf.Max(lodNear + 0.1f, lodMid);
                bool benchMode = _bench || _cfg.Benchmark.Enabled;
                _splats.SmallSplatPx = benchMode ? 0f : _cfg.Render.LodSmallRadiusPx;
                _splats.SmallSplatMinKeep = _cfg.Render.LodSmallMinKeep;
                _splats.FoveatedStart = benchMode ? 2.0f : _cfg.Render.LodFoveatedStart;
                _splats.FoveatedMinKeep = _cfg.Render.LodFoveatedMinKeep;
                bool budgetActive = !benchMode && prog >= 0.999f && _purge <= 0f && _cfg.Render.TargetDrawnSplats > 0;
                _splats.BudgetKeep = _budgetCtrl != null
                    ? _budgetCtrl.Step(budgetActive, _splats.BinnedSplats,
                                       _splats.LastReadbackBudgetKeep, _splats.LastReadbackGpuStride,
                                       _splats.ReadbackGeneration, Time.unscaledDeltaTime)
                    : 1f;
                // The frame is roughly half fixed cost and half cost per splat, and only the device knows
                // the split. So the mid/far thinning follows the measured frame time instead of a guess:
                // over budget climbs one step (at most one every 0.4 s, so it cannot oscillate), well
                // under budget gives a step back.
                _frameMsEma = Mathf.Lerp(_frameMsEma, Time.unscaledDeltaTime * 1000f, 0.1f);
                // Inspection guard: inside arm's reach the wearer is looking at a surface, not crossing a
                // field, and adaptive thinning there changes the shape of what they are examining.
                float camToScene = Vector3.Distance(_cam.transform.position,
                                                    _lastDrawnModel.MultiplyPoint3x4(_sceneCentre))
                                   - _sceneRadius;
                bool inspectMode = camToScene < _cfg.Render.LodHoldNearMeters;
                if (inspectMode && _lodExtra != 0)
                {
                    _lodExtra = 0;
                    _lodChangeAt = Time.time;
                    Debug.Log($"[lod] extra=0 frame={_frameMsEma:0.0}ms (inspection, near={camToScene:0.00}m)");
                }
                if (_cfg.Render.LodAdaptive && !inspectMode && Time.time - _lodChangeAt > 0.4f)
                {
                    float budget = Mathf.Max(6f, _cfg.Render.LodBudgetMs);
                    int maxExtra = Mathf.Max(0, _cfg.Render.LodAdaptMax);
                    int before = _lodExtra;
                    if (_frameMsEma > budget * 1.12f && _lodExtra < maxExtra) _lodExtra++;
                    else if (_frameMsEma < budget * 0.85f && _lodExtra > 0) _lodExtra--;
                    if (_lodExtra != before)
                    {
                        _lodChangeAt = Time.time;
                        Debug.Log($"[lod] extra={_lodExtra} frame={_frameMsEma:0.0}ms " +
                                  $"mid={_cfg.Render.LodMidStride + _lodExtra} far={_cfg.Render.LodFarStride + 2 * _lodExtra}");
                    }
                }
                int midStride = Mathf.Max(1, _cfg.Render.LodMidStride + _lodExtra);
                int farStride = Mathf.Max(1, _cfg.Render.LodFarStride + 2 * _lodExtra);
                _splats.LodMidStride = midStride;
                _splats.LodFarStride = farStride;
                var bob = BobOffset(_cam.transform.position, Time.deltaTime);
                var m = HandInput.ToUnity(model) * _sceneMatrix;
                // Measure only once the cloud has SETTLED. The old probe ran on the first frame of the
                // reveal, when the cloud is a few centimetres wide in the palm, so it reported the blob and
                // not the scene - every "the scene is 0.1 m deep / behind the head" reading came from that.
                if (!_placeLogged && prog >= 0.999f && _samples != null && _samples.Count > 32)
                {
                    // The same composition the renderer gets, so the log reports what is actually drawn:
                    // the reveal model and the scene's own matrix are both source->world, and if they do
                    // not compose to what the placement math assumed, the cloud lands somewhere else.
                    _placeLogged = true;
                    var eye0 = _cam.transform.position;
                    var fwd0 = _cam.transform.forward;
                    float near = float.MaxValue, far = float.MinValue;
                    _depthScratch.Clear();
                    foreach (var sp in _samples)
                    {
                        var q = m.MultiplyPoint3x4(HandInput.ToUnity(sp));
                        float d = Vector3.Dot(q - eye0, fwd0);
                        near = Mathf.Min(near, d); far = Mathf.Max(far, d);
                        if (d > 0.05f) _depthScratch.Add(d);
                    }
                    if (_cfg.Render.LodSceneAdaptive && _depthScratch.Count >= 8)
                    {
                        SplatBudgetController.ComputeSceneLodBands(_depthScratch, _cfg.Render.LodNearMeters,
                                                                   _cfg.Render.LodMidMeters,
                                                                   out _sceneLodNear, out _sceneLodMid);
                        _hasSceneLodBands = true;
                        _splats.LodNearMeters = _sceneLodNear;
                        _splats.LodMidMeters = Mathf.Max(_sceneLodNear + 0.1f, _sceneLodMid);
                        Debug.Log($"[lod] sceneBands near={_sceneLodNear:0.00}m mid={_sceneLodMid:0.00}m " +
                                  $"(cfg {_cfg.Render.LodNearMeters:0.00}..{_cfg.Render.LodMidMeters:0.00}m)");
                    }
                    Debug.Log($"[place] rendered near={near:0.00}m far={far:0.00}m " +
                              $"modelT={m.GetColumn(3)} sceneMatrixT={_sceneMatrix.GetColumn(3)} origin={_trackingOrigin}");
                    // Spread the sort bins over what is actually in front of the wearer. A room lives
                    // between 0.6 and 2.5 m; binned against the camera's 0.05..1000 m that put 600k
                    // splats into 83 addresses and serialised the scatter's atomics.
                    // The bin range must cover everything that can be VISIBLE, not just the placement: a
                    // splat closer than BinNear is clamped to the last bin, so leaning in collapsed the
                    // nearest - largest, most overlapping - splats into one unordered bin and their alpha
                    // blending order became arbitrary. That is the "distorts and loses quality at half a
                    // metre" report, and it appeared when this range was narrowed to the placement in
                    // 5.17.0. Log-space precision is still fine: 1024 bins over 0.1..291 m is 1.1% of depth
                    // per bin, i.e. 6 mm at 0.5 m.
                    _splats.BinNear = Mathf.Max(0.10f, _cfg.Render.DropNearMeters);
                    _baseBinFar = Mathf.Max(_splats.BinNear * 8f, far * 1.3f);
                    _splats.BinFar = _baseBinFar;
                    Debug.Log($"[sort] binRange {_splats.BinNear:0.00}..{_splats.BinFar:0.00} m");
                }
                Vector3 moveOffset = _sceneMover != null ? HandInput.ToUnity(_sceneMover.Offset) : Vector3.zero;
                if (_placeLogged)
                    _splats.BinFar = Mathf.Max(_baseBinFar, _baseBinFar + moveOffset.magnitude * 1.3f);
                if (moveOffset != Vector3.zero) m = Matrix4x4.Translate(moveOffset) * m;
                if (bob != Vector3.zero) m = Matrix4x4.Translate(bob) * m;
                _lastDrawnModel = m;
                _splats.SetModel(m);

                if (_purge <= 0f)
                {
                    // Boot-in materialisation wave: sweeps visibly across the foreground
                    // first (_revealNearRadius) and then accelerates to the distant backdrop so the
                    // glowing cyan/yellow scan frontier always reads clearly in front of the wearer.
                    float growth = activeReveal.Growth(now);
                    Vector3 seedWorld = HandInput.ToUnity(activeReveal.Seed);
                    if (!ReferenceEquals(activeReveal, _audioRevealRef))
                    {
                        _audioRevealRef = activeReveal;
                        _audioRevealLocked = false;
                        if (prog < 0.95f) _sound?.PlaySceneBoot(seedWorld);
                    }
                    if (prog < 0.999f)
                    {
                        float band = Mathf.Max(0.18f, _cfg.Render.RevealBandMeters);
                        float nearR = Mathf.Max(0.8f, _revealNearRadius) * growth;
                        float fullR = Mathf.Max(nearR, _revealRadius * growth);
                        float front;
                        if (prog <= 0.68f)
                        {
                            float t = prog / 0.68f;
                            float e = t * t * (3f - 2f * t);
                            front = Mathf.Lerp(0.04f, nearR * 1.06f, e);
                        }
                        else
                        {
                            float t = (prog - 0.68f) / 0.32f;
                            float e = t * t * (3f - 2f * t);
                            front = Mathf.Lerp(nearR * 1.06f, fullR * 1.12f + band, e);
                        }
                        float appearGlitch = AppearGlitchCurve(prog);
                        _splats.FxMode = 1;
                        _splats.FxProgress = prog;
                        _splats.FxTime = Time.time;
                        _splats.FxGlitch = appearGlitch;
                        _splats.GlobalAlpha = 1f;
                        ResetStandingGlitch();
                        _splats.RevealFrontOn = _cfg.Render.RevealEffect && _revealRadius > 0.4f;
                        _splats.RevealOrigin = seedWorld + moveOffset;
                        _splats.RevealBand = band;
                        _splats.RevealFront = Mathf.Max(0.04f, front);
                        Vector3 focusWorld = _cam != null
                            ? _cam.transform.position + _cam.transform.forward * 1.1f
                            : seedWorld;
                        _sound?.UpdateSceneBuild(true, Vector3.Lerp(seedWorld, focusWorld, prog * 0.65f),
                                                 prog, appearGlitch);
                    }
                    else
                    {
                        if (_cfg.Benchmark.Enabled)
                        {
                            _splats.FxMode = 0;
                            _splats.FxGlitch = 0f;
                        }
                        else
                        {
                            Vector3 standingCenter = _lastDrawnModel.MultiplyPoint3x4(_sceneCentre);
                            StepStandingGlitch(Time.deltaTime, standingCenter);
                            _splats.FxMode = 3;
                            _splats.FxProgress = _standingGlitchFade;
                            _splats.FxTime = Time.time;
                            _splats.FxGlitch = _standingBurst;
                            _splats.RevealOrigin = standingCenter;
                        }
                        _splats.RevealFrontOn = false;
                        _splats.GlobalAlpha = 1f;
                        _sound?.UpdateSceneBuild(false, seedWorld, 1f, 0f);
                        if (!_audioRevealLocked)
                        {
                            _audioRevealLocked = true;
                            Vector3 lockPos = _cam != null
                                ? _cam.transform.position + _cam.transform.forward * 1.2f
                                : seedWorld;
                            _sound?.PlaySceneLock(lockPos);
                        }
                    }
                }
                else _sound?.UpdateSceneBuild(false, _purgeOrigin, 0f, 0f);
            }
            else if (Time.timeSinceLevelLoad < _warmupUntil)
            {
                // Real geometry, real count, in front of the camera, but fully transparent: the compute
                // pass projects every splat, the scatter/sort fills the bins and the indirect draw runs,
                // so all the pipelines exist before the first pinch. Translating the cloud 500 m away
                // (the previous attempt) let the compute cull everything, so the sort and draw pipelines
                // were still cold - which is why the reveal kept freezing.
                _splats.SetModel(_sceneMatrix);
                _splats.BudgetKeep = 1f;
                _splats.GlobalAlpha = 0f;
                _splats.RevealFrontOn = false;
                _splats.FxMode = 0;
                _splats.FxGlitch = 0f;
                _splats.Visible = true;
                ResetStandingGlitch();
                _audioRevealRef = null;
                _audioRevealLocked = false;
                _sound?.UpdateSceneBuild(false, _revealSeedWorld, 0f, 0f);
            }
            else
            {
                _splats.SetModel(_sceneMatrix);
                _splats.BudgetKeep = 1f;
                _splats.GlobalAlpha = 1f;
                _splats.RevealFrontOn = false;
                _splats.FxMode = 0;
                _splats.FxGlitch = 0f;
                _splats.Visible = false;
                ResetStandingGlitch();
                _audioRevealRef = null;
                _audioRevealLocked = false;
                _sound?.UpdateSceneBuild(false, _revealSeedWorld, 0f, 0f);
            }
            if (activeReveal != null) _splats.Visible = true;
            // Diagnostic A/B: with the splat compute and draw skipped, whatever frame time is left is
            // Unity/XR/compositor and cannot be fixed by touching splats.
            if (_cfg.Render.DebugSkipSplats) _splats.Visible = false;

            if (_archive != null) _archive.AppendGlows(glows, now);
            AppendTransitionGlows(glows, activeReveal, now);
            Timed("particles.Submit", () => _particles.Submit(glows, _cam, surface));
            PlacePhotoCard();

            RefreshCard(activeReveal != null);

            if (_diagAt <= (float)now)
            {
                _diagAt = (float)now + 1f;
                var timings = _frameTimings ?? (_frameTimings = new FrameTiming[3]);
                uint got = FrameTimingManager.GetLatestTimings(3, timings);
                float cpuMs = got > 0 ? (float)timings[0].cpuFrameTime : -1f;
                float gpuMs = got > 0 ? (float)timings[0].gpuFrameTime : -1f;
                Debug.Log($"[diag] fps={_fps:0} cpu={cpuMs:0.0} gpu={gpuMs:0.0} ft_max={_frameMax * 1000f:0.0}ms over72={_frameOver}/{_frameCount} " +
                          $"xr={XRSettings.isDeviceActive} hmd={XRSettings.loadedDeviceName} " +
                          $"origin={_trackingOrigin} " +
                          $"hands={_hands.Describe()} reveal={(_dance.Reveal != null || _manualReveal != null)} " +
                          $"auto={_autoRevealed} progress={(activeReveal?.Progress(now) ?? -1f):0.00} " +
                          $"front={(_splats.RevealFrontOn ? _splats.RevealFront : -1f):0.0} " +
                          $"visible={_splats.Visible} modelScale={model.Column0.Length:0.000} anchor={model.Translation.X:0.00},{model.Translation.Y:0.00},{model.Translation.Z:0.00} head={_cam.transform.position.x:0.00},{_cam.transform.position.y:0.00},{_cam.transform.position.z:0.00} trk={InputTracking.GetLocalPosition(XRNode.CenterEye).y:0.00} rev={_revealSerial} vpos={_splats.LastView0.inverse.GetColumn(3).x:0.00},{_splats.LastView0.inverse.GetColumn(3).y:0.00},{_splats.LastView0.inverse.GetColumn(3).z:0.00} ndcA={ProjectAnchor(activeReveal):0.00} dev={XrHead.Pose(out _, out _)} " +
                          $"bins={_splats.BinsFilled} binned={_splats.BinnedSplats} bkeep={_splats.BudgetKeep:0.00} pass={_splats.LastPassOk} " +
                          $"glows={_particles.LastCount} surf={(surface.HasValue ? 1 : 0)} " +
                          $"gap={_gapNow:0.000} gmin={_gapMin:0.000} " +
                          $"radius={_revealRadius:0.0} " +
                          $"cam={_cam.transform.position} fwd={_cam.transform.forward} hint='{_hint}'");
                _frameMax = 0f; _frameOver = 0; _frameCount = 0; _gapMin = 1f;
            }

            if (_dance.HasReceived) _hint = "Palm received. Open your hand to reveal.";
            else if (_dance.IsTransferring) _hint = "Moving into your palm…";
            else if (_dance.Reveal != null) _hint = "Look around.";
            // Auto-reveal is off by default, so with nothing revealed the screen would sit empty with no
            // explanation: say what the app is waiting for.
            else if (_cfg.Render.AutoRevealSeconds <= 0f) _hint = "Pinch to unfold a scene.";

            AutoRevealIfIdle(now, head);

            // Two stills per run, pulled over adb: one before the reveal completes and one after.
            if (_auditCount < 2 && Time.timeSinceLevelLoad > 3f + _auditCount * 7f)
            {
                if (_splats != null) FrameAudit.Capture(_cam, _auditCount == 0 ? "a" : "b");
                _auditCount++;
            }

            PollController();
            HandleKeys();
        }

        /// <summary>Hands may be unavailable (permission denied, controllers only, tracking lost).
        /// Rather than leave the viewer in an empty frame, open the scene after a grace period.</summary>
        void AutoRevealIfIdle(double now, Mat4 head)
        {
            if (_cfg.Render.AutoRevealSeconds <= 0f) return;
            if (!XRSettings.isDeviceActive) return;
            if (_activeAsset == null || _splats == null || _splats.Count == 0) return;
            if (_xrStartAt < 0) { _xrStartAt = now; return; }
            if (_autoRevealed || _dance.Reveal != null || _manualReveal != null) return;
            if (now - _xrStartAt < _cfg.Render.AutoRevealSeconds) return;

            var p = _cam.transform.position + _cam.transform.forward * 0.45f
                    - _cam.transform.up * 0.16f;
            _manualReveal = NewReveal(HandInput.ToCore(p), head, now);
            _autoRevealed = true;
            Debug.Log($"[diag] auto-reveal after {_cfg.Render.AutoRevealSeconds:0.#}s: no gesture arrived " +
                      $"(hands={_hands.Describe()})");
        }

        void RefreshCard(bool open)
        {
            if (_startCard == null) return;
            // The archive is the interface now: the legacy hint card must not come back when the
            // scene closes, or the viewer gets two competing panels.
            if (_archive != null)
            {
                if (_startCard.activeSelf) _startCard.SetActive(false);
                return;
            }
            bool wantVisible = !open;
            if (_startCard.activeSelf != wantVisible) _startCard.SetActive(wantVisible);
            if (wantVisible && _startText != null) _startText.text = StartCardText();
        }

        string StartCardText()
        {
            string line = _autoRevealed
                ? "Opening the scene..."
                : "Pinch the photo to open";
            if (_hands.TrackedHands == 0)
                line += "\nno hands tracked";
            if (!string.IsNullOrEmpty(_hint)) line += "\n" + _hint;
            // The stamp sits on the card so "is this the new build?" is read off the headset itself.
            line += "\n" + BuildStamp + (WearingHeadset() ? "" : " - headset not worn");
            return line;
        }

        /// <summary>
        /// Controller fallback: the trigger stands in for the palm pinch when hand tracking is unavailable.
        /// </summary>
        void PollController()
        {
            // Enumerate every controller instead of asking for XRNode.RightHand: a hand-tracking
            // subsystem also claims that node on Quest, so the single-device lookup returns an object
            // with no buttons and controller input silently does nothing.
            if (_controllers.Count == 0 || Time.frameCount % 30 == 0)
            {
                _controllers.Clear();
                // No HeldInHand: OpenXR reports the hands' aim device and the Touch controller with
                // overlapping characteristics, and the flag is only set once the controller is actually
                // tracked - filtering on it yields an empty list for the first seconds after launch.
                InputDevices.GetDevicesWithCharacteristics(
                    InputDeviceCharacteristics.Controller, _controllers);
            }

            bool trigger = false;
            foreach (var dev in _controllers)
                if (dev.TryGetFeatureValue(CommonUsages.triggerButton, out bool v) && v) trigger = true;

            // Legacy Input Manager fallback: Quest Touch reports the trigger through the old input
            // backend even when the XR device list is empty.
            if (!trigger) trigger = Input.GetAxisRaw("Fire1") > 0.5f;

            if (trigger && !_btnTrigger)
            {
                // Trigger = "open it now", the controller stand-in for the palm gesture.
                if (_splats != null && _dance != null && _dance.Reveal == null && _manualReveal == null)
                {
                    var head = HeadMatrix();
                    var p = _cam.transform.position + _cam.transform.forward * 0.45f
                            - _cam.transform.up * 0.16f;
                    _manualReveal = NewReveal(HandInput.ToCore(p), head, Time.timeSinceLevelLoad);
                    _autoRevealed = true;
                }
            }
            _btnTrigger = trigger;
        }

        void RequestSceneSwitch(int index)
        {
            if (index >= 0 && index < _cfg.Scenes.Count)
            {
                _selectedSceneId = _cfg.Scenes[index].Id;
                _preloader?.Prioritize(_selectedSceneId);
            }
            bool hasLive = _manualReveal != null || (_dance != null && _dance.Reveal != null);
            if (hasLive)
            {
                _hasPendingExtract = false;
                _pendingSceneIndex = index;
                _pendingAutoReveal = true;
                _archive?.SetLiveScene(null);
                BeginPurge(0.42f, false);
            }
            else
            {
                LoadScene(index);
            }
        }

        void HandleKeys()
        {
            // R returns to the unrevealed state. It has to clear the preview reveal too, or the
            // desktop build keeps the old anchor on screen and R looks dead.
            if (Input.GetKeyDown(KeyCode.R))
            {
                _hasWaitingScene = false;
                if (_manualReveal != null || (_dance != null && _dance.Reveal != null))
                {
                    _hasPendingExtract = false;
                    _pendingSceneIndex = -1;
                    BeginPurge(0.65f, true);
                    _archive?.SetLiveScene(null);
                }
                else
                {
                    _dance.Reset();
                    _manualReveal = null;
                    _autoRevealed = false;
                    _xrStartAt = -1;
                    _hasFrozenPhone = false;
                    _placeLogged = false;
                }
            }
            if (Input.GetKeyDown(KeyCode.Space)) _previewPinch = !_previewPinch;
            if (Input.GetKeyDown(KeyCode.P)) { _manualReveal = null; _autoRevealed = false; } // re-seed preview reveal
            for (int i = 0; i < Mathf.Min(9, _cfg.Scenes.Count); i++)
                if (Input.GetKeyDown(KeyCode.Alpha1 + i))
                {
                    if (_cam != null) _sound?.PlayUiSelect(_cam.transform.position + _cam.transform.forward * 0.7f);
                    RequestSceneSwitch(i);
                }
            if (Input.GetKeyDown(KeyCode.B)) StartBenchmark();

            bool hasLiveScene = (_dance != null && _dance.Reveal != null) || _manualReveal != null;
            if (hasLiveScene && _purge <= 0f)
            {
                if (Input.GetKeyDown(KeyCode.Backspace) || Input.GetKeyDown(KeyCode.Alpha0) || Input.GetKeyDown(KeyCode.Keypad0))
                {
                    _sceneMover?.ResetOffset();
                    if (_cam != null) _sound?.PlayUiSoft(_cam.transform.position + _cam.transform.forward * 0.7f);
                }

                Vector3 nudge = Vector3.zero;
                Vector3 fwd = _cam != null ? LevelForward(_cam.transform) : Vector3.forward;
                Vector3 right = Vector3.Cross(Vector3.up, fwd).normalized;
                if (Input.GetKey(KeyCode.RightArrow)) nudge += right;
                if (Input.GetKey(KeyCode.LeftArrow)) nudge -= right;
                if (Input.GetKey(KeyCode.UpArrow)) nudge += fwd;
                if (Input.GetKey(KeyCode.DownArrow)) nudge -= fwd;
                if (Input.GetKey(KeyCode.PageUp)) nudge += Vector3.up;
                if (Input.GetKey(KeyCode.PageDown)) nudge -= Vector3.up;
                if (nudge.sqrMagnitude > 0f)
                {
                    float speed = Input.GetKey(KeyCode.LeftShift) ? 4.0f : 1.5f;
                    _sceneMover?.Nudge(HandInput.ToCore(nudge.normalized * (speed * Time.deltaTime)));
                }
            }
        }

        /// <summary>
        /// The choreography comes from visionOS, where the head looks down -Z. A Unity camera looks down
        /// +Z, so flip the basis here: otherwise the reveal lands behind the viewer and the screen stays
        /// black. Everything downstream then behaves exactly like the original.
        /// </summary>
        Mat4 HeadMatrix()
        {
            var t = _cam.transform;
            Vector3 pos = t.position;
            Quaternion rot = t.rotation;
            // Sample the live XR head pose directly so reveals triggered from SceneArchivePanel.Update
            // cannot inherit a stale frame pose if TrackingUpdater runs later in the frame.
            if (XRSettings.isDeviceActive && XrHead.Pose(out Vector3 xrPos, out Quaternion xrRot))
            {
                pos = _origin != null ? _origin.TransformPoint(xrPos) : xrPos;
                rot = _origin != null ? _origin.rotation * xrRot : xrRot;
            }
            rot = rot * Quaternion.Euler(0f, 180f, 0f);
            return HandInput.ToCore(Matrix4x4.TRS(pos, rot, Vector3.one));
        }

        static Vector3 LevelForward(Transform t)
        {
            if (t == null) return Vector3.forward;
            Vector3 fwd = t.forward;
            fwd.y = 0f;
            if (fwd.sqrMagnitude >= 0.0025f) return fwd.normalized;
            Vector3 fromRight = Vector3.Cross(t.right, Vector3.up);
            fromRight.y = 0f;
            return fromRight.sqrMagnitude >= 1e-4f ? fromRight.normalized : Vector3.forward;
        }

        /// <summary>One width for the visible card AND the dot surface. They used to differ (the card
        /// clamped to 13 cm, the dots used the raw 69 mm phone width), so the pinch scattered only the
        /// middle square of the picture and the edges simply disappeared.</summary>
        float PhotoCardWidth() => Mathf.Max(0.13f, _cfg.Photo.WidthMM / 1000f);

        PhonePose VirtualPhone(Mat4 head)
        {
            // Once the photo has been pinched it must stop being a head-locked plane: it is the origin
            // of the particle stream, and a phone that re-derives itself from the camera every frame
            // cancels the transfer as soon as the viewer turns their head (>8 cm drift in Choreography).
            if (_hasFrozenPhone) return _frozenPhone;

            var pos = _cam.transform.position + _cam.transform.forward * 0.55f
                      - _cam.transform.up * 0.12f;
            var rot = _cam.transform.rotation;
            _phonePos = pos;
            return PhonePose.Create(HandInput.ToCore(Matrix4x4.TRS(pos, rot, Vector3.one)),
                                     head.Translation, PhotoCardWidth(), true);
        }

        /// <summary>
        /// visionOS tracks a real phone with ARKit. There is no equivalent on Quest, so the photo is a
        /// print floating where the phone would be: the gesture keeps its target and the viewer can see
        /// what is about to open. Without it the frame is empty and nothing looks actionable.
        /// </summary>
        void PlacePhotoCard()
        {
            if (_photoCard == null) return;
            if (_archive != null) { HideLegacyPhoto(); return; }
            bool open = _dance?.Reveal != null || _manualReveal != null;
            _photoCard.gameObject.SetActive(!open);
            if (open) return;
            var toCam = (_cam.transform.position - _phonePos).normalized;
            _photoCard.position = _phonePos;
            _photoCard.rotation = Quaternion.LookRotation(-toCam, _cam.transform.up);
        }

        /// <summary>NDC x of the reveal anchor under the very matrices the splat pass uses.</summary>
        /// <summary>NDC of the rendered model origin under the very matrices the splat pass uses.</summary>
        float ProjectAnchor(Reveal reveal)
        {
            if (reveal == null || _splats == null) return -9f;
            var world = _splats.ModelMatrix.MultiplyPoint3x4(Vector3.zero);
            var vp = _splats.LastProj0 * _splats.LastView0;
            var clip = vp * new Vector4(world.x, world.y, world.z, 1f);
            if (Mathf.Abs(clip.w) < 1e-5f) return -9f;
            return clip.x / clip.w;
        }

        PinchSample PreviewHand(Mat4 head, double now)
        {
            var pos = _cam.transform.position + _cam.transform.forward * 0.35f
                      - _cam.transform.up * 0.18f + _cam.transform.right * 0.18f;
            float gap = _previewPinch ? 0.01f : 0.065f;
            return new PinchSample
            {
                Center = HandInput.ToCore(pos),
                Tip = HandInput.ToCore(pos),
                Gap = gap,
                Palm = new PalmPose(HandInput.ToCore(pos), HandInput.ToCore(-_cam.transform.forward))
            };
        }

        /// <summary>Called by RenderHook, which must sit on the camera GameObject (built-in RP).</summary>
        /// <summary>Compute work for this frame; runs before the camera opens its render pass.</summary>
        public void PrepareFrame()
        {
            if (_splats == null) return;
            if (_splats.Visible) Timed("splats.Prepare", () => _splats.Prepare(_cam));
        }

        /// <summary>Draw call for this frame; runs after the camera cleared and rendered.</summary>
        public void RenderFrame()
        {
            if (_splats != null && _splats.Visible) _splats.Draw(_cam);
            // Draw the archive plate before particles so photo bytes breaking off the glass sit in
            // front of the panel instead of being occluded by it, with virtual hands on top.
            _archive?.DrawLast();
            _particles?.Draw(_cam);
            _virtualHands?.DrawLast();
        }

        void OnDestroy()
        {
            _splats?.Dispose();
            _particles?.Dispose();
            _benchAsset?.Dispose();
            _preloader?.Dispose();
            _splats = null;
            _particles = null;
            _benchAsset = null;
            _activeAsset = null;
            _preloader = null;
        }

        void TrackFps()
        {
            float dt = Time.unscaledDeltaTime;
            _fpsAccum += dt;
            _fpsFrames++;
            // Frame-time tail for the "it stutters when the dense core is on screen" question: fps
            // alone hides compositor reprojection, because a frame that lands 2 ms late still counts
            // in a 1/fps average. These three numbers are reset by every [diag] print, so they
            // describe the last second.
            _frameMax = Mathf.Max(_frameMax, dt);
            _frameCount++;
            if (dt > 1f / 71.5f) _frameOver++;
            if (_fpsAccum >= 0.5f)
            {
                _fps = _fpsFrames / _fpsAccum;
                _fpsAccum = 0;
                _fpsFrames = 0;
            }
        }

        void OnGUI()
        {
            if (XRSettings.isDeviceActive) return;   // HUD is for the desktop preview / editor
            var style = new GUIStyle(GUI.skin.label) { fontSize = 16 };
            GUI.Label(new Rect(16, 16, 1200, 24), $"PinchDrop · {_entry?.Id} · {_fps:0} fps", style);
            GUI.Label(new Rect(16, 40, 1200, 24), _hint, style);
            GUI.Label(new Rect(16, 64, 1200, 24),
                      $"WASD move · Q/E down/up · Shift fast · right mouse look · Arrows/PgUp/PgDn = move scene · Backspace/0 = reset pos · space = pinch · P = re-seed · R = reset · 1-{Mathf.Min(9, _cfg.Scenes.Count)} = scene · B = benchmark",
                      style);
        }

        // ---------------------------------------------------------------- benchmark

        void StartBenchmark()
        {
            _benchPath = Path.Combine(Application.persistentDataPath, _cfg.Benchmark.OutputFile);
            _benchStep = -1;
            File.WriteAllText(_benchPath,
                "budget,seconds,fps_mean,fps_p10,gpu_ms_mean,cpu_ms_mean,drawn_splats," +
                "battery_pct,battery_temp_c,thermal_status,refresh_hz,resolution_scale," +
                "viewport_scale,ft_samples,hitches,frame_samples\n");
            AdvanceBenchmark();
        }

        void AdvanceBenchmark()
        {
            _benchStep++;
            if (_benchStep >= _cfg.Benchmark.Budgets.Length)
            {
                // Never disable the component: it owns the render loop, and switching it off leaves a
                // black window with no HUD.
                Debug.Log($"PinchDrop benchmark finished: {_benchPath}");
                _benchStep = -1;
                _manualReveal = null;
                return;
            }
            int budget = _cfg.Benchmark.Budgets[_benchStep];
            string file = $"{_entry.Id}_{budget / 1000}k.pds";
            string path = ResolvePath(Path.Combine(_cfg.LibraryRoot, file));
            if (!File.Exists(path))
            {
                // No per-budget file: draw a subset of the loaded scene instead. Same buffer, smaller
                // dispatch and instance range, so the sweep still measures splat cost.
                if (_splats == null)
                {
                    Debug.LogWarning($"PinchDrop benchmark: {file} missing and no scene loaded, stopping");
                    _benchStep = -1;
                    return;
                }
                _splats.Limit = budget;
                if (_benchScales != null && _benchStep < _benchScales.Length)
                    XRSettings.eyeTextureResolutionScale = _benchScales[_benchStep];
                if (_benchViewports != null && _benchStep < _benchViewports.Length)
                    XRSettings.renderViewportScale = _benchViewports[_benchStep];
                if (_benchSeconds != null && _benchStep < _benchSeconds.Length)
                    _cfg.Benchmark.SecondsPerStep = (int)_benchSeconds[_benchStep];
                _frameMs.Clear();
                _ftCpuSum = _ftGpuSum = 0;
                _ftCount = 0;
                _benchStepStart = Time.timeAsDouble;
                Debug.Log($"[bench] step {_benchStep}: {file} missing, drawing {budget} of {_splats.Count} " +
                          $"scale={XRSettings.eyeTextureResolutionScale:0.00} " +
                          $"viewport={XRSettings.renderViewportScale:0.00} secs={_cfg.Benchmark.SecondsPerStep:0}");
                return;
            }
            var scene = PdsScene.Load(path);
            _benchAsset?.Dispose();
            _benchAsset = SplatAsset.FromPdsScene(scene);
            _activeAsset = _benchAsset;
            _probePoints = _benchAsset.ProbePoints;
            _splats.BindAsset(_benchAsset);
            _benchStepStart = Time.timeAsDouble;
            Debug.Log($"PinchDrop benchmark step {_benchStep}: {file}, {_cfg.Benchmark.SecondsPerStep}s");
        }

        void BenchTick()
        {
            if (_benchStep < 0) return;
            double elapsed = Time.timeAsDouble - _benchStepStart;
            if (elapsed < _cfg.Benchmark.SecondsPerStep) return;
            WriteBenchRow(elapsed);
            AdvanceBenchmark();
        }

        void WriteBenchRow(double seconds)
        {
            int battery = SystemInfo.batteryLevel >= 0 ? Mathf.RoundToInt(SystemInfo.batteryLevel * 100) : -1;
            var sorted = new List<float>(_frameMs);
            sorted.Sort();
            double sumMs = 0;
            foreach (var v in sorted) sumMs += v;
            double avgMs = sorted.Count > 0 ? sumMs / sorted.Count : 0;
            float fpsMean = avgMs > 0 ? (float)(1000.0 / avgMs) : 0f;
            // p10 in fps is the 90th percentile of frame time: the slow tail, not the average.
            float tail = sorted.Count > 0 ? sorted[Mathf.Min(sorted.Count - 1, Mathf.RoundToInt(sorted.Count * 0.9f))] : 0f;
            float fpsP10 = tail > 0 ? 1000f / tail : 0f;
            int hitches = 0;
            foreach (var v in sorted) if (v > 33.3f) hitches++;
            float gpuMs = _ftCount > 0 ? (float)(_ftGpuSum / _ftCount) : -1f;
            float cpuMs = _ftCount > 0 ? (float)(_ftCpuSum / _ftCount) : (float)avgMs;
            var sb = new StringBuilder();
            sb.Append(_cfg.Benchmark.Budgets[Mathf.Max(0, _benchStep)]).Append(',')
              .Append(seconds.ToString("0", CultureInfo.InvariantCulture)).Append(',')
              .Append(fpsMean.ToString("0.0", CultureInfo.InvariantCulture)).Append(',')
              .Append(fpsP10.ToString("0.0", CultureInfo.InvariantCulture)).Append(',')
              .Append(gpuMs.ToString("0.00", CultureInfo.InvariantCulture)).Append(',')
              .Append(cpuMs.ToString("0.00", CultureInfo.InvariantCulture)).Append(',')
              .Append(_splats != null ? _splats.Drawn : 0).Append(',')
              .Append(battery).Append(',')
              .Append(ReadBatteryTemp()).Append(',')
              .Append(ReadThermalStatus()).Append(',')
              .Append(CurrentRefreshHz().ToString("0", CultureInfo.InvariantCulture)).Append(',')
              .Append(XRSettings.eyeTextureResolutionScale.ToString("0.00", CultureInfo.InvariantCulture)).Append(',')
              .Append(XRSettings.renderViewportScale.ToString("0.00", CultureInfo.InvariantCulture)).Append(',')
              .Append(_ftCount.ToString()).Append(',')
              .Append(hitches.ToString()).Append(',')
              .Append(sorted.Count.ToString())
              .Append('\n');
            File.AppendAllText(_benchPath, sb.ToString());
            Debug.Log("PinchDrop bench row: " + sb);
        }

        static float CurrentRefreshHz()
        {
            var display = new List<XRDisplaySubsystem>();
            SubsystemManager.GetSubsystems(display);
            foreach (var d in display)
                if (d.running && d.TryGetDisplayRefreshRate(out float hz)) return hz;
            return 0f;
        }

        static string ReadBatteryTemp()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            try
            {
                using (var intent = new AndroidJavaClass("android.content.IntentFilter"))
                using (var unity = new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
                using (var activity = unity.GetStatic<AndroidJavaObject>("currentActivity"))
                using (var intentObj = new AndroidJavaObject("android.content.Intent",
                           intent.GetStatic<string>("ACTION_BATTERY_CHANGED")))
                using (var battery = activity.Call<AndroidJavaObject>("registerReceiver", null, intentObj))
                {
                    if (battery == null) return "";
                    int t = battery.Call<int>("getIntExtra", "temperature", -1);
                    return (t / 10f).ToString("0.0", CultureInfo.InvariantCulture);
                }
            }
            catch (Exception) { return ""; }
#else
            return "";
#endif
        }

        static string ReadThermalStatus()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            try
            {
                using (var pc = new AndroidJavaClass("android.os.PowerManager"))
                using (var unity = new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
                using (var activity = unity.GetStatic<AndroidJavaObject>("currentActivity"))
                using (var pm = activity.Call<AndroidJavaObject>("getSystemService",
                           new AndroidJavaObject("java.lang.String", "power")))
                {
                    return pm.Call<int>("getCurrentThermalStatus").ToString();
                }
            }
            catch (Exception) { return ""; }
#else
            return "";
#endif
        }

        void Timed(string label, Action a)
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            a();
            double ms = (System.Diagnostics.Stopwatch.GetTimestamp() - t0) * 1000.0 /
                        System.Diagnostics.Stopwatch.Frequency;
            if (ms > 40.0) Debug.Log($"[slow] {label}: {ms:0}ms");
        }

        const int RevealSplatBudget = 150000;
        readonly FrameTiming[] _lastFt = new FrameTiming[1];
        float _lastGpuMs, _lastCpuMs;
        bool _passReported, _placeLogged;
        /// <summary>Radius of the settled cloud around the reveal seed, metres: how far the reveal
        /// condensation front has to travel.</summary>
        float _revealRadius = 1f;
        int _gc0, _gc2;
        long _mem;

        void LogHitch()
        {
            float dt = Time.unscaledDeltaTime;
            int g0 = GC.CollectionCount(0), g2 = GC.CollectionCount(2);
            long mem = GC.GetTotalMemory(false);
            bool stall = dt >= 0.2f;
            if (stall || g0 != _gc0 || g2 != _gc2)
            {
                if (dt >= 0.2f)
                    Debug.Log($"[hitch] dt={dt:0.000}s t={Time.timeSinceLevelLoad:0.00} " +
                              $"reveal={(_manualReveal != null)} visible={(_splats != null && _splats.Visible)} " +
                              $"splats={(_splats != null ? _splats.Drawn : 0)} gc0+={g0 - _gc0} gc2+={g2 - _gc2} " +
                              $"gpu={_lastGpuMs:0}ms cpu={_lastCpuMs:0}ms mem={mem / (1024 * 1024)}MB");
                else if (g2 != _gc2)
                    Debug.Log($"[gc] gen2 at t={Time.timeSinceLevelLoad:0.00} dt={dt * 1000f:0}ms " +
                              $"mem={mem / (1024 * 1024)}MB");
            }
            _gc0 = g0;
            _gc2 = g2;
            _mem = mem;
        }

        void LateUpdate()
        {
            LogHitch();
            FrameTimingManager.CaptureFrameTimings();
            if (FrameTimingManager.GetLatestTimings(1, _lastFt) > 0)
            {
                _lastGpuMs = (float)_lastFt[0].gpuFrameTime;
                _lastCpuMs = (float)_lastFt[0].cpuFrameTime;
            }
            if (!_passReported && Time.timeSinceLevelLoad > 3f)
            {
                _passReported = true;
                PassthroughMode.ReportFormat();
            }
            BenchTick();
            if (_benchStep < 0) return;
            _frameMs.Add(Time.unscaledDeltaTime * 1000f);
            FrameTimingManager.CaptureFrameTimings();
            if (FrameTimingManager.GetLatestTimings(1, _ft) > 0)
            {
                _ftCpuSum += _ft[0].cpuFrameTime;
                _ftGpuSum += _ft[0].gpuFrameTime;
                _ftCount++;
            }
        }
    }

    /// <summary>Built-in RP hook: OnPreRender only fires on components attached to the camera.</summary>
    public sealed class RenderHook : MonoBehaviour
    {
        public PinchDropApp App;
        // OnPreRender fires before the camera's clear, which erases anything drawn there; the compute
        // dispatch belongs there, the draw itself after the camera has rendered.
        void OnPreRender() { if (App != null) App.PrepareFrame(); }
        void OnPostRender() { if (App != null) App.RenderFrame(); }
    }

    /// <summary>Head pose from the head DEVICE: on this stack the legacy InputTracking bridge reports zero.</summary>
    public static class XrHead
    {
        public static bool Pose(out Vector3 pos, out Quaternion rot)
        {
            pos = Vector3.zero;
            rot = Quaternion.identity;
            var dev = InputDevices.GetDeviceAtXRNode(XRNode.Head);
            if (!dev.isValid) return false;
            if (!dev.TryGetFeatureValue(CommonUsages.devicePosition, out pos)) return false;
            if (!dev.TryGetFeatureValue(CommonUsages.deviceRotation, out rot)) return false;
            return true;
        }
    }

    /// <summary>Applies the XR head pose to the rig without XR Interaction Toolkit.</summary>
    public sealed class TrackingUpdater : MonoBehaviour
    {
        public Camera Camera;
        public Transform Head;

        // The pose is applied again in Application.onBeforeRender, right before the frame is built -
        // the same hook TrackedPoseDriver uses. Updating only in Update() leaves the transform one
        // frame stale by the time OnPreRender runs the splat compute, and a stale camera pose is
        // exactly what makes a world-locked cloud swim under micro-movements.
        void OnEnable() { Application.onBeforeRender += ApplyXrPose; }
        void OnDisable() { Application.onBeforeRender -= ApplyXrPose; }


        void Update()
        {
            if (Camera == null) return;
            if (XRSettings.isDeviceActive) ApplyXrPose();
            else ApplyDesktopPose();
        }

        void ApplyXrPose()
        {
            if (Camera == null || !XRSettings.isDeviceActive) return;
            var head = Camera.transform;
            // The rig is the world origin, the camera carries the head pose. Moving the rig instead
            // (the previous behaviour) put the origin on the head, so every joint reported in
            // tracking space was transformed a second time by the head pose - hands ended up about
            // one head-height too high.
            transform.localPosition = Vector3.zero;
            transform.localRotation = Quaternion.identity;
            // InputTracking.GetLocalPosition(CenterEye) returns (0,0,0) on this stack: the legacy
            // XR input bridge is not running, only the head device is exposed (see [xr-dev]).
            if (!XrHead.Pose(out Vector3 pos, out Quaternion rot))
            {
                pos = InputTracking.GetLocalPosition(XRNode.CenterEye);
                rot = InputTracking.GetLocalRotation(XRNode.CenterEye);
            }
            // Write the pose to Head (parent of the camera); see BuildRig for why not the camera.
            var target = Head != null ? Head : head;
            target.localPosition = pos;
            target.localRotation = rot;
            head.localPosition = Vector3.zero;
            head.localRotation = Quaternion.identity;
        }

        void ApplyDesktopPose()
        {
            var head = Camera.transform;
            {
                // Desktop preview: eye height, right-mouse look, WASD/QE to walk around the scene.
                if (transform.localPosition == Vector3.zero) transform.localPosition = new Vector3(0, 1.6f, 0);
                if (Input.GetMouseButton(1))
                {
                    float yaw = Input.GetAxis("Mouse X") * 3f;
                    float pitch = -Input.GetAxis("Mouse Y") * 3f;
                    transform.localRotation = Quaternion.Euler(pitch, yaw, 0) * transform.localRotation;
                }

                float speed = Input.GetKey(KeyCode.LeftShift) ? 6f : 2f;
                Vector3 local = Vector3.zero;
                if (Input.GetKey(KeyCode.W)) local += Vector3.forward;
                if (Input.GetKey(KeyCode.S)) local += Vector3.back;
                if (Input.GetKey(KeyCode.A)) local += Vector3.left;
                if (Input.GetKey(KeyCode.D)) local += Vector3.right;
                if (Input.GetKey(KeyCode.E)) local += Vector3.up;
                if (Input.GetKey(KeyCode.Q)) local += Vector3.down;
                if (local.sqrMagnitude > 0f)
                {
                    // Walk along the view direction but keep vertical on Q/E, so looking down does not
                    // sink you into the floor.
                    Vector3 flat = Vector3.ProjectOnPlane(transform.rotation * local, Vector3.up);
                    Vector3 vertical = Vector3.up * local.y;
                    Vector3 delta = (flat.sqrMagnitude > 0f ? flat.normalized : Vector3.zero) + vertical.normalized * Mathf.Abs(local.y);
                    transform.localPosition += delta * (speed * Time.deltaTime);
                }
            }
            head.localPosition = Vector3.zero;
            head.localRotation = Quaternion.identity;
        }
    }
}
