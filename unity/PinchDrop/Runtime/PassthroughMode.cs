using System;
using System.Collections.Generic;
using Unity.XR.CompositionLayers;
using Unity.XR.CompositionLayers.Layers;
using Unity.XR.CompositionLayers.Services;
using UnityEngine;
using UnityEngine.XR.OpenXR.Features.Meta;

namespace PinchDrop.Quest
{
    /// <summary>Colour passthrough for the standalone build.
    ///
    /// Meta passthrough on this stack is an OpenXR composition underlay (XrCompositionLayerPassthroughFB),
    /// not a shader blit: the OS compositor draws the room underneath the eye buffer, and the eye buffer's
    /// own alpha decides where the room shows through.
    ///
    /// The defect was proven on the device, not guessed: while the app ran, the OS logged
    /// "PassthroughApiManager: PT is: ON numLayers: 0" - passthrough was enabled on the headset and the app
    /// submitted no passthrough layer at all. Neither ARCameraBackground nor the camera background
    /// rendering mode changes that, which is why the two previous attempts changed nothing.
    ///
    /// So the two composition layers are created here directly: DefaultLayerData (the eye buffer, order 0,
    /// premultiplied so its alpha is honoured) and PassthroughLayerData (the underlay, order -1). No
    /// ARCameraManager: it exists to drive AR Foundation's camera subsystem, we do not use camera images,
    /// and its TryGetFrame path only spams "camera not ready".</summary>
    public static class PassthroughMode
    {
        public static bool Enabled { get; private set; }
        public static string Status { get; private set; } = "not started";

        static GameObject _defaultGo, _passthroughGo;

        public static void Setup(Camera cam, bool enable)
        {
            if (!enable) { Status = "off by config"; Debug.Log("[passthrough] disabled by config"); return; }
            if (cam == null) { Status = "no camera"; return; }

            try
            {
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = new Color(0f, 0f, 0f, 0f);

                EnsureDefaultLayer();
                EnsurePassthroughLayer();

                Enabled = true;
                Status = "layers created";
                Debug.Log($"[passthrough] layers default={_defaultGo != null} passthrough={_passthroughGo != null} " +
                          $"clearFlags={cam.clearFlags} clear={cam.backgroundColor}");
            }
            catch (Exception e)
            {
                Status = e.GetType().Name;
                Debug.LogWarning($"[passthrough] unavailable: {e.GetType().Name}: {e.Message}\n{e.StackTrace}");
            }
        }

        static void EnsureDefaultLayer()
        {
            var manager = CompositionLayerManager.Instance;
            if (manager != null && manager.CompositionLayers != null)
            {
                foreach (var layer in manager.CompositionLayers)
                {
                    if (layer == null) continue;
                    if (layer.LayerData is DefaultLayerData dld)
                    {
                        dld.BlendType = BlendType.Premultiply;
                        _defaultGo = layer.gameObject;
                        return;
                    }
                }
            }

            _defaultGo = new GameObject("PinchDrop Default Layer");
            UnityEngine.Object.DontDestroyOnLoad(_defaultGo);
            var comp = _defaultGo.AddComponent<CompositionLayer>();
            comp.Order = 0;
            comp.ChangeLayerDataType(new DefaultLayerData { BlendType = BlendType.Premultiply });
        }

        static void EnsurePassthroughLayer()
        {
            var manager = CompositionLayerManager.Instance;
            if (manager != null && manager.CompositionLayers != null)
            {
                foreach (var layer in manager.CompositionLayers)
                {
                    if (layer != null && layer.LayerData is PassthroughLayerData)
                    {
                        _passthroughGo = layer.gameObject;
                        return;
                    }
                }
            }

            _passthroughGo = new GameObject("PinchDrop Passthrough Layer");
            UnityEngine.Object.DontDestroyOnLoad(_passthroughGo);
            var comp = _passthroughGo.AddComponent<CompositionLayer>();
            comp.Order = -1;
            comp.ChangeLayerDataType(new PassthroughLayerData());
            Debug.Log("[passthrough] created PassthroughLayerData underlay at order -1");
        }

        /// <summary>Logs what the layer stack actually contains, so "layer created" is never mistaken for
        /// "layer submitted".</summary>
        public static void ReportFormat()
        {
            try
            {
                var desc = UnityEngine.XR.XRSettings.eyeTextureDesc;
                string fmt = desc.width > 0 ? desc.colorFormat.ToString() : "none";
                var manager = CompositionLayerManager.Instance;
                int count = manager != null && manager.CompositionLayers != null ? manager.CompositionLayers.Count : -1;
                Status = $"layers={count} eyeTex={desc.width}x{desc.height} fmt={fmt}";
                Debug.Log($"[passthrough] {Status}");
                if (manager != null && manager.CompositionLayers != null)
                {
                    foreach (var l in manager.CompositionLayers)
                        if (l != null)
                            Debug.Log($"[passthrough] layer '{l.name}' data={l.LayerData?.GetType().Name} order={l.Order}");
                }
            }
            catch (Exception e) { Debug.LogWarning($"[passthrough] format: {e.Message}"); }
        }
    }
}
