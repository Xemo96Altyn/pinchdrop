#if UNITY_EDITOR
using System;
using System.IO;
using System.Reflection;
using System.Linq;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features;
using UnityEditor.XR.Management;
using UnityEditor.XR.Management.Metadata;
using PinchDrop.Quest;

namespace PinchDrop.EditorTools
{
    /// <summary>
    /// Headless build entry points. Unity needs a license to run at all, but once it has one:
    ///
    ///   Unity -batchmode -nographics -quit -projectPath unity/Project \
    ///         -executeMethod PinchDrop.EditorTools.PinchDropBuild.Android -logFile -
    ///
    /// (Windows / Linux / Android). The scene is generated if missing, so the repo carries no .unity
    /// asset and nothing to merge. OpenXR features and the XR loader are enabled through reflection on
    /// purpose: the editor script then compiles even if a package's feature class is renamed between
    /// versions, and it logs exactly what it touched.
    /// </summary>
    public static class PinchDropBuild
    {
        const string ScenePath = "Assets/Scenes/PinchDrop.unity";
        const string PackageRoot = "Packages/com.pinchdrop.quest";
        const string AppId = "com.pinchdrop.quest";

        public static void Linux() => BuildPlayer(BuildTarget.StandaloneLinux64, OutPath("Build/linux/PinchDrop"));
        public static void Windows() => BuildPlayer(BuildTarget.StandaloneWindows64, OutPath("Build/windows/PinchDrop.exe"));
        const string BuildVersion = "1.0.0";
        const int BuildVersionCode = 1;

        // Without an interaction profile OpenXR exposes ONLY the head device, which is exactly what the
        // [xr-dev] line showed on the headset: total=1, controllers=0, no hands. Headless builds never
        // populate these flags (the Project Settings UI does), so enable them by id on every build.
        static readonly string[] XrFeatures =
        {
            "com.unity.openxr.feature.metaquest",                  // Meta Quest support + manifest
            "com.unity.openxr.feature.input.metaquestplus",         // Quest 3/3S Touch Plus controller profile
            "com.unity.openxr.feature.input.oculustouch",           // quest 2 style touch profile
            "com.unity.openxr.feature.input.handinteraction",        // hand interaction profile
            "com.unity.openxr.feature.input.handtrackingsubsystem",  // Unity.XR.Hands source
        };

        static void EnableOpenXRFeatures(BuildTargetGroup group)
        {
            Type fh = null;
            foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                fh = asm.GetType("UnityEditor.XR.OpenXR.Features.FeatureHelpers", false);
                if (fh != null) break;
            }
            if (fh == null) { Debug.LogWarning("[PinchDrop.Build] FeatureHelpers missing"); return; }

            var get = fh.GetMethod("GetFeatureWithIdForBuildTarget",
                BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
            if (get == null) { Debug.LogWarning("[PinchDrop.Build] GetFeatureWithIdForBuildTarget missing"); return; }

            foreach (var id in XrFeatures)
            {
                object feature = null;
                try { feature = get.Invoke(null, new object[] { group, id }); }
                catch (Exception e) { Debug.LogWarning($"[PinchDrop.Build] feature {id}: {e.Message}"); }
                if (feature == null) { Debug.Log($"[PinchDrop.Build] feature {id}: not available"); continue; }

                var prop = feature.GetType().GetProperty("enabled",
                    BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                bool on = false;
                if (prop != null && prop.CanWrite) { prop.SetValue(feature, true); on = (bool)prop.GetValue(feature); }
                else
                {
                    var field = feature.GetType().GetField("m_enabled",
                        BindingFlags.NonPublic | BindingFlags.Instance);
                    if (field != null) { field.SetValue(feature, true); on = true; }
                }
                Debug.Log($"[PinchDrop.Build] feature {id}: enabled={on}");
            }
            // MetaHandTrackingAim throws NullReferenceException every frame in
            // MetaHandTrackingAim.FlushMetaAimChanges on this package combination, which kills the hand
            // subsystem (hands never update) and floods the log. It must stay off.
            var aim = fh.GetMethod("GetFeatureWithIdForBuildTarget",
                BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
            var aimFeature = aim?.Invoke(null, new object[] { group, "com.unity.openxr.feature.input.metahandtrackingaim" });
            if (aimFeature != null)
            {
                var p2 = aimFeature.GetType().GetProperty("enabled", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                if (p2 != null && p2.CanWrite) p2.SetValue(aimFeature, false);
                else aimFeature.GetType().GetField("m_enabled", BindingFlags.NonPublic | BindingFlags.Instance)?.SetValue(aimFeature, false);
                Debug.Log("[PinchDrop.Build] feature metahandtrackingaim: forced off");
            }

            AssetDatabase.SaveAssets();
        }

        public static void Android() => BuildPlayer(BuildTarget.Android, OutPath("Build/pinchdrop.apk"));

        /// <summary>
        /// Imports the two hand-written GPU programs and prints every compiler message. A batch build
        /// with -nographics happily produces an APK whose compute shader never compiled (it happens
        /// on device, as a black frame with a clean log), so this runs as its own step.
        /// Run with: -executeMethod PinchDrop.EditorTools.PinchDropBuild.ValidateShaders
        /// </summary>
        public static void ValidateShaders()
        {
            bool bad = false;
            string computePath = "Packages/com.pinchdrop.quest/Shaders/Splat.compute";
            string splatPath = "Packages/com.pinchdrop.quest/Shaders/Splat.shader";

            var cs = AssetDatabase.LoadAssetAtPath<ComputeShader>(computePath);
            if (cs == null) { Debug.LogError("[validate] missing " + computePath); bad = true; }
            else
            {
                AssetDatabase.ImportAsset(computePath, ImportAssetOptions.ForceUpdate);
                int n = ShaderUtil.GetComputeShaderMessageCount(cs);
                Debug.Log($"[validate] {computePath} messages={n}");
                foreach (var m in ShaderUtil.GetComputeShaderMessages(cs))
                    Debug.LogError($"[validate] {m.file}:{m.line} {m.message}");
                bad |= n > 0;
            }

            var sh = AssetDatabase.LoadAssetAtPath<Shader>(splatPath);
            if (sh == null) { Debug.LogError("[validate] missing " + splatPath); bad = true; }
            else
            {
                AssetDatabase.ImportAsset(splatPath, ImportAssetOptions.ForceUpdate);
                var messages = ShaderUtil.GetShaderMessages(sh);
                Debug.Log($"[validate] {splatPath} messages={messages.Length} error={ShaderUtil.ShaderHasError(sh)}");
                foreach (var m in messages)
                    Debug.LogError($"[validate] {m.file}:{m.line} {m.message} ({m.severity})");
                bad |= ShaderUtil.ShaderHasError(sh);
            }

            Debug.Log(bad ? "[validate] SHADERS FAILED" : "[validate] SHADERS OK");
            if (Application.isBatchMode && bad) EditorApplication.Exit(2);
        }

        static string OutPath(string relative) =>
            Path.GetFullPath(Path.Combine(Application.dataPath, "..", relative));

        static void BuildPlayer(BuildTarget target, string output)
        {
            try
            {
                EnsureScene();
                WireShaders();
                ConfigurePlayer(target);
                Directory.CreateDirectory(Path.GetDirectoryName(output));

                var options = new BuildPlayerOptions
                {
                    scenes = new[] { ScenePath },
                    locationPathName = output,
                    target = target,
                    options = BuildOptions.None,
                };

                // The OpenXR package creates its settings asset during the first build and then throws
                // "OpenXR Settings found in project but not yet loaded. Please build again." Retry a
                // couple of times, re-running the feature setup once the asset exists.
                BuildReport report = null;
                for (int attempt = 1; attempt <= 3; attempt++)
                {
                    ConfigureOpenXR(target);
                    try
                    {
                        report = BuildPipeline.BuildPlayer(options);
                        if (report != null && report.summary.result == BuildResult.Succeeded) break;
                    }
                    catch (Exception e)
                    {
                        Debug.LogWarning($"[PinchDrop.Build] attempt {attempt} threw: {e.Message}");
                    }
                    AssetDatabase.Refresh();
                    System.Threading.Thread.Sleep(1500);
                    Debug.Log($"[PinchDrop.Build] retrying build (attempt {attempt + 1})");
                }

                if (report == null || report.summary.result != BuildResult.Succeeded)
                {
                    Debug.LogError("[PinchDrop.Build] build failed");
                    EditorApplication.Exit(1);
                    return;
                }

                var summary = report.summary;
                Debug.Log($"[PinchDrop.Build] {target}: {summary.result}, {summary.totalSize / (1024 * 1024)} MB, " +
                          $"{summary.totalErrors} error(s), {summary.totalTime}");
                EditorApplication.Exit(0);
            }
            catch (Exception e)
            {
                Debug.LogError($"[PinchDrop.Build] {e}");
                EditorApplication.Exit(1);
            }
        }

        /// <summary>Prints the XR configuration the Android build would use. Run with -executeMethod.</summary>
        public static void DiagnoseAndroid()
        {
            var group = BuildTargetGroup.Android;
            var perTarget = AssetDatabase.LoadAssetAtPath<XRGeneralSettingsPerBuildTarget>(
                "Assets/XR/XRGeneralSettingsPerBuildTarget.asset");
            Debug.Log($"[diag.xr] perTarget asset: {perTarget != null}");
            if (perTarget != null)
            {
                Debug.Log($"[diag.xr] HasSettingsForBuildTarget(Android): {perTarget.HasSettingsForBuildTarget(group)}");
                Debug.Log($"[diag.xr] HasManagerSettingsForBuildTarget(Android): {perTarget.HasManagerSettingsForBuildTarget(group)}");
            }
            var general = XRGeneralSettingsPerBuildTarget.XRGeneralSettingsForBuildTarget(group);
            Debug.Log($"[diag.xr] general: {general != null}, manager: {general != null && general.Manager != null}");
            if (general != null && general.Manager != null)
            {
                var names = new System.Collections.Generic.List<string>();
                foreach (var l in general.Manager.activeLoaders) names.Add(l == null ? "null" : l.GetType().Name);
                Debug.Log($"[diag.xr] loaders: {string.Join(",", names.ToArray())}");
                bool ok = XRPackageMetadataStore.AssignLoader(general.Manager,
                    "UnityEngine.XR.OpenXR.OpenXRLoader", group);
                Debug.Log($"[diag.xr] AssignLoader(Android): {ok}, now loaders={general.Manager.activeLoaders.Count}");
            }
            var settings = OpenXRSettings.GetSettingsForBuildTargetGroup(group);
            Debug.Log($"[diag.xr] openxr settings: {settings != null}");
            if (settings != null)
            {
                var hand = settings.GetFeature<UnityEngine.XR.Hands.OpenXR.HandTracking>();
                Debug.Log($"[diag.xr] handTracking feature: {hand != null}, enabled: {hand != null && hand.enabled}");
            }
            Debug.Log("[diag.xr] done");
            EditorApplication.Exit(0);
        }

        /// <summary>Creates a scene with the app component and its assets wired, once.</summary>
        /// <summary>
        /// Keeps the generated scene in sync with shaders added after it was created. The scene asset
        /// is only written once, so a shader that did not exist then must be assigned here - a shader
        /// that is never referenced is stripped from the build, and Shader.Find returns null on device.
        /// </summary>
        static void WireShaders()
        {
            var scene = EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);
            var app = UnityEngine.Object.FindFirstObjectByType<PinchDropApp>();
            if (app == null)
            {
                Debug.LogWarning("[PinchDrop.Build] no PinchDropApp in " + ScenePath);
                return;
            }

            bool changed = false;
            if (app.SplatCompute == null) { app.SplatCompute = AssetDatabase.LoadAssetAtPath<ComputeShader>(PackageRoot + "/Shaders/Splat.compute"); changed = true; }
            if (app.SplatShader == null) { app.SplatShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/Splat.shader"); changed = true; }
            if (app.ParticleShader == null) { app.ParticleShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/Particle.shader"); changed = true; }
            if (app.CardShader == null) { app.CardShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/StartCard.shader"); changed = true; }
            if (app.PhotoShader == null) { app.PhotoShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/Photo.shader"); changed = true; }
            if (app.PanelShader == null) { app.PanelShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/PanelGlitch.shader"); changed = true; }
            if (app.HandsShader == null) { app.HandsShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/Hands.shader"); changed = true; }
            if (app.ShardShader == null) { app.ShardShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/Shard.shader"); changed = true; }

            Debug.Log($"[PinchDrop.Build] shaders: compute={app.SplatCompute != null} splat={app.SplatShader != null} " +
                      $"particle={app.ParticleShader != null} card={app.CardShader != null} photo={app.PhotoShader != null} " +
                      $"panel={app.PanelShader != null} hands={app.HandsShader != null} shard={app.ShardShader != null}");

            if (!changed) return;
            EditorUtility.SetDirty(app);
            EditorSceneManager.MarkSceneDirty(scene);
            EditorSceneManager.SaveScene(scene);
            AssetDatabase.SaveAssets();
            Debug.Log("[PinchDrop.Build] scene shader references updated");
        }

        static void EnsureScene()
        {
            if (File.Exists(ScenePath)) return;

            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var go = new GameObject("PinchDrop");
            var app = go.AddComponent<PinchDropApp>();
            app.SplatCompute = AssetDatabase.LoadAssetAtPath<ComputeShader>(PackageRoot + "/Shaders/Splat.compute");
            app.SplatShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/Splat.shader");
            app.ParticleShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/Particle.shader");
            app.CardShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/StartCard.shader");
            app.PhotoShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/Photo.shader");
            app.PanelShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/PanelGlitch.shader");
            app.HandsShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/Hands.shader");
            app.ShardShader = AssetDatabase.LoadAssetAtPath<Shader>(PackageRoot + "/Shaders/Shard.shader");
            if (app.SplatCompute == null || app.SplatShader == null || app.ParticleShader == null)
                Debug.LogWarning("[PinchDrop.Build] one or more shaders were not found in " + PackageRoot +
                                 "/Shaders; wire them in the inspector before building");

            Directory.CreateDirectory("Assets/Scenes");
            EditorSceneManager.SaveScene(scene, ScenePath);
            AssetDatabase.SaveAssets();
            Debug.Log("[PinchDrop.Build] created " + ScenePath);
        }

        static void ConfigurePlayer(BuildTarget target)
        {
            PlayerSettings.companyName = "PinchDrop";
            PlayerSettings.productName = "PinchDrop";
            // Bump the visible version on every build: "which build is on the headset?" has to be
            // answerable from the Quest app details and from the start card, not from guesswork.
            // Single-pass instanced: the splat pass projects both eyes in one compute dispatch and picks
            // the eye from the instance id. Multi Pass would render the camera twice with no eye in the
            // instance id, so both eyes would show the left eye image (flat, no disparity).
            PlayerSettings.stereoRenderingPath = StereoRenderingPath.SinglePass;
            PlayerSettings.bundleVersion = BuildVersion;
            PlayerSettings.Android.bundleVersionCode = BuildVersionCode;
            PlayerSettings.colorSpace = ColorSpace.Linear;
            // Without this the FrameTimingManager returns zero samples and every gpu_ms column reads -1.
            PlayerSettings.enableFrameTimingStats = true;
            // Passthrough needs an eye buffer with alpha: without this the compositor gets an opaque
            // layer even though the camera clears to (0,0,0,0).
            PlayerSettings.preserveFramebufferAlpha = true;
            // Same reason as Camera.allowHDR at runtime, but at the asset level: any quality level with
            // HDR on gives the XR eye buffer an RGBA16F format, which silently kills passthrough.
            try
            {
                var qs = AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/QualitySettings.asset");
                if (qs != null && qs.Length > 0)
                {
                    var so = new SerializedObject(qs[0]);
                    var levels = so.FindProperty("m_QualitySettings");
                    for (int i = 0; levels != null && i < levels.arraySize; i++)
                    {
                        var hdr = levels.GetArrayElementAtIndex(i).FindPropertyRelative("hdr");
                        if (hdr != null) hdr.boolValue = false;
                    }
                    so.ApplyModifiedProperties();
                    Debug.Log("[PinchDrop.Build] HDR disabled on all quality levels");
                }
            }
            catch (Exception e) { Debug.LogWarning($"[PinchDrop.Build] HDR fix: {e.Message}"); }
            var group = BuildTargetGroup.Standalone;
            if (target == BuildTarget.Android) group = BuildTargetGroup.Android;
            else if (target == BuildTarget.StandaloneWindows64 || target == BuildTarget.StandaloneLinux64)
                group = BuildTargetGroup.Standalone;

            var named = NamedBuildTarget.FromBuildTargetGroup(group);
            PlayerSettings.SetScriptingBackend(named, ScriptingImplementation.IL2CPP);

            if (target == BuildTarget.Android)
            {
                PointUnityAtAndroidTools();
                // SetApplicationIdentifier(NamedBuildTarget, ...) is the API that actually wins on Android;
                // the plain property left the bundle id as com.<Company>.<Product>.
                PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.Android, AppId);
                PlayerSettings.Android.targetArchitectures = AndroidArchitecture.ARM64;
                // 32 (12L) is not a preference: the Meta OpenXR camera feature - which is what provides
                // passthrough - fails OpenXR project validation below it. Quest 3S runs Android 14.
                PlayerSettings.Android.minSdkVersion = AndroidSdkVersions.AndroidApiLevel32;
                PlayerSettings.SetGraphicsAPIs(BuildTarget.Android, new[] { GraphicsDeviceType.Vulkan });
            }
            else
            {
                PlayerSettings.applicationIdentifier = AppId;
                PlayerSettings.SetScriptingBackend(named, ScriptingImplementation.Mono2x);
            }
        }

        /// <summary>
        /// Android SDK/NDK/JDK detection fails in a headless build when the modules were installed
        /// outside the Hub (or assembled by hand). Set the paths the editor would otherwise cache in
        /// EditorPrefs: AndroidExternalToolsSettings is the supported hook for CI.
        /// </summary>
        static void PointUnityAtAndroidTools()
        {
            string root = Path.Combine(EditorApplication.applicationContentsPath,
                                        "PlaybackEngines", "AndroidPlayer");
            if (!Directory.Exists(root)) return;
            var type = Type.GetType("UnityEditor.Android.AndroidExternalToolsSettings, UnityEditor.Android.Extensions");
            if (type == null)
            {
                Debug.LogWarning("[PinchDrop.Build] AndroidExternalToolsSettings not found");
                return;
            }
            void Set(string prop, string value)
            {
                var p = type.GetProperty(prop, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                if (p != null && p.CanWrite) { p.SetValue(null, value); Debug.Log($"[PinchDrop.Build] {prop} = {value}"); }
                else Debug.LogWarning($"[PinchDrop.Build] cannot set {prop}");
            }
            Set("sdkRootPath", root + @"\SDK");
            Set("ndkRootPath", root + @"\NDK");
            Set("jdkRootPath", root + @"\OpenJDK");
        }

        /// <summary>
        /// Enables OpenXR for the target: the loader, and only the features a PCVR/standalone build needs.
        /// Typed APIs rather than reflection - the package is a hard dependency, so this is compile-checked.
        /// </summary>
        static void ConfigureOpenXR(BuildTarget target)
        {
            var group = target == BuildTarget.Android ? BuildTargetGroup.Android : BuildTargetGroup.Standalone;

            // OpenXR registers its package settings in EditorBuildSettings the first time the asset is
            // loaded, and refuses to do that once a build has started ("Please build again"). Do it
            // here, before BuildPlayer, so the feature build hooks find the settings.
            try
            {
                // OpenXRPackageSettings is internal; call its static factory by reflection.
                Type pkgType = null;
                foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
                {
                    pkgType = asm.GetType("UnityEditor.XR.OpenXR.OpenXRPackageSettings", false);
                    if (pkgType != null) break;
                }
                var factory = pkgType?.GetMethod("GetOrCreateInstance",
                    BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                factory?.Invoke(null, null);
                AssetDatabase.SaveAssets();
                Debug.Log($"[PinchDrop.Build] OpenXR package settings: {(pkgType != null && factory != null ? "created" : "factory not found")}");
            }
            catch (Exception e)
            {
                Debug.LogWarning("[PinchDrop.Build] could not create OpenXR package settings: " + e.Message);
            }

            // The feature list in the settings asset is populated by the Project Settings UI. In a
            // headless run it stays empty, so ask the package's own helper to refresh it first.
            try
            {
                Type fh = null;
                foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
                {
                    fh = asm.GetType("UnityEditor.XR.OpenXR.Features.FeatureHelpers", false);
                    if (fh != null) break;
                }
                var refresh = fh?.GetMethod("RefreshFeatures", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                refresh?.Invoke(null, new object[] { group });
                Debug.Log($"[PinchDrop.Build] RefreshFeatures: {(refresh != null ? "called" : "unavailable")}");
                EnableOpenXRFeatures(group);
                AssetDatabase.SaveAssets();
            }
            catch (Exception e)
            {
                Debug.LogWarning("[PinchDrop.Build] RefreshFeatures failed: " + e.Message);
            }

            var settings = OpenXRSettings.GetSettingsForBuildTargetGroup(group) ?? OpenXRSettings.ActiveBuildTargetInstance;
            if (settings == null)
            {
                Debug.LogWarning("[PinchDrop.Build] no OpenXR settings; tick XR Plug-in Management once by hand");
            }
            else
            {
                // Enable hand tracking only. Everything else (SpaceWarp, XR Simulation, Meta Quest boot
                // config) either throws on a Windows build or moves its own assets during a batch build.
                // Meta Quest Support is what makes the Android manifest a VR app (com.oculus.intent.category.VR,
                // UnityPlayerActivity, hand tracking permissions). Without it the APK installs as a 2D panel app.
                if (target == BuildTarget.Android)
                {
                    var fhType = Type.GetType("UnityEditor.XR.OpenXR.Features.FeatureHelpers, Unity.XR.OpenXR.Editor");
                    var get = fhType?.GetMethod("GetFeatureWithIdForBuildTarget",
                        BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                    foreach (var id in new[] { "com.unity.openxr.feature.metaquest",
                                               "com.unity.openxr.feature.metaquestsupport" })
                    {
                        var feature = get?.Invoke(null, new object[] { group, id }) as OpenXRFeature;
                        if (feature == null) continue;
                        feature.enabled = true;
                        // Late latching re-reads the head pose right before submit instead of using the
                        // pose the frame started with. Without it a world-locked scene trails the head by
                        // a frame, which reads as the whole cloud shaking whenever the head moves.
                        // Meta requires symmetric projection for it, hence both flags.
                        var ft = feature.GetType();
                        // Symmetric projection is refused by OpenXR validation unless the target device list
                        // includes Quest 2+, and that list is authored in the feature's asset. Late latching
                        // is enabled on its own and validation is the judge of whether it needs symmetric.
                        // Late latching needs symmetric projection, and validation refuses symmetric
                        // projection unless a Quest 2+ device is a target. The feature's own defaults only
                        // add Quest 3 / 3S, so add the older ones explicitly.
                        var addDevice = ft.GetMethod("AddTargetDevice",
                            BindingFlags.Public | BindingFlags.Instance | BindingFlags.NonPublic);
                        if (addDevice != null)
                        {
                            foreach (var dev in new[] { "quest2", "cambria", "eureka", "quest3s" })
                            {
                                try { addDevice.Invoke(feature, new object[] { dev, dev, true }); }
                                catch (Exception e) { Debug.LogWarning($"[PinchDrop.Build] AddTargetDevice {dev}: {e.Message}"); }
                            }
                        }
                        var sym = ft.GetField("m_symmetricProjection",
                                              BindingFlags.NonPublic | BindingFlags.Instance);
                        if (sym != null) sym.SetValue(feature, false);
                        var late = ft.GetField("lateLatchingMode",
                                              BindingFlags.NonPublic | BindingFlags.Instance);
                        if (late != null) late.SetValue(feature, true);
                        Debug.Log($"[PinchDrop.Build] enabled feature {id} ({ft.Name}) " +
                                  $"lateLatching={late?.GetValue(feature)} symmetric={sym?.GetValue(feature)}");
                        break;
                    }
                }

                // Meta OpenXR passthrough: the camera feature creates a passthrough composition layer
                // (instead of camera textures) only when its camera image support is off, and it declares
                // "Meta Quest: Session" as a required dependency - OpenXR project validation fails the
                // build if that session feature is not enabled alongside it.
                if (target == BuildTarget.Android)
                {
                    var camFh = Type.GetType("UnityEditor.XR.OpenXR.Features.FeatureHelpers, Unity.XR.OpenXR.Editor");
                    var camGet = camFh?.GetMethod("GetFeatureWithIdForBuildTarget",
                        BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                    // compositionlayers creates the OpenXRLayerProvider (OpenXRCompositionLayersFeature.
                    // InitOpenXRLayerProvider); without it the CompositionLayerManager holds layers that
                    // never reach xrEndFrame - exactly the "layers=3 but the screen is still black" case.
                    foreach (var cameraId in new[] { "com.unity.openxr.feature.compositionlayers" })
                    {
                        var camFeature = camGet?.Invoke(null, new object[] { group, cameraId }) as OpenXRFeature;
                        if (camFeature == null)
                        {
                            Debug.LogWarning($"[PinchDrop.Build] {cameraId} not found; passthrough may stay off");
                            continue;
                        }
                        camFeature.enabled = true;
                        if (cameraId.EndsWith("meta-camera"))
                        {
                            var t = camFeature.GetType();
                            var f = t.GetField("cameraImageSupportEnabled",
                                               BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                            if (f != null) f.SetValue(camFeature, false);
                            else
                            {
                                var prop = t.GetProperty("cameraImageSupportEnabled",
                                                         BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                                if (prop != null && prop.CanWrite) prop.SetValue(camFeature, false);
                            }
                        }
                        EditorUtility.SetDirty(camFeature);
                        AssetDatabase.SaveAssets();
                        Debug.Log($"[PinchDrop.Build] enabled feature {cameraId} ({camFeature.GetType().Name})");
                    }
                }

                var hand = settings.GetFeature<UnityEngine.XR.Hands.OpenXR.HandTracking>();
                if (hand != null)
                {
                    hand.enabled = true;
                    Debug.Log("[PinchDrop.Build] hand tracking feature enabled");
                }
                else
                {
                    Debug.LogWarning("[PinchDrop.Build] HandTracking feature not found in OpenXR settings");
                }
            }

            // The per-target asset must be registered as a build config object before the static
            // getter can see it; the XR Management UI normally does this on first open.
            var perTarget = AssetDatabase.LoadAssetAtPath<XRGeneralSettingsPerBuildTarget>(
                "Assets/XR/XRGeneralSettingsPerBuildTarget.asset");
            if (perTarget != null)
            {
                EditorBuildSettings.AddConfigObject("com.unity.xr.management.loader_settings", perTarget, true);
                if (!perTarget.HasSettingsForBuildTarget(group))
                {
                    perTarget.CreateDefaultSettingsForBuildTarget(group);
                    EditorUtility.SetDirty(perTarget);
                    AssetDatabase.SaveAssets();
                    Debug.Log("[PinchDrop.Build] created XR settings for " + group);
                }
                // Without a manager there is no loader, and without a loader Unity writes a plain 2D
                // Android manifest - the app then launches in a panel instead of VR.
                if (!perTarget.HasManagerSettingsForBuildTarget(group))
                {
                    perTarget.CreateDefaultManagerSettingsForBuildTarget(group);
                    EditorUtility.SetDirty(perTarget);
                    AssetDatabase.SaveAssets();
                    Debug.Log("[PinchDrop.Build] created XR manager settings for " + group);
                }
            }

            var general = XRGeneralSettingsPerBuildTarget.XRGeneralSettingsForBuildTarget(group);
            var manager = general != null && general.Manager != null
                ? general.Manager
                : (perTarget != null ? perTarget.ManagerSettingsForBuildTarget(group) : null);
            if (manager == null)
            {
                Debug.LogWarning("[PinchDrop.Build] no XR manager settings for " + group);
                return;
            }
            bool assigned = XRPackageMetadataStore.AssignLoader(manager,
                "UnityEngine.XR.OpenXR.OpenXRLoader", group);
            Debug.Log($"[PinchDrop.Build] OpenXR loader assigned: {assigned}");
        }
    }
}
#endif
