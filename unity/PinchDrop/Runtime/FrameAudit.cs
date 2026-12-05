using System;
using System.IO;
using UnityEngine;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Renders the camera once into a texture and writes it to the library folder. On a headset the
    /// screen is often unavailable to the person running the test (not worn, prox sensor, focus loss),
    /// and a mirror capture through adb shows nothing; this produces an image the pipeline itself drew,
    /// so "black screen" can be told apart from "nothing was submitted".
    /// </summary>
    public static class FrameAudit
    {
        public static string Capture(Camera cam, string tag)
        {
            if (cam == null) return null;
            RenderTexture rt = null;
            try
            {
                var dir = Path.Combine(Application.persistentDataPath, "captures");
                Directory.CreateDirectory(dir);
                string path = Path.Combine(dir, $"frame_{tag}.png");

                rt = new RenderTexture(1280, 720, 24, RenderTextureFormat.ARGB32);
                rt.Create();
                var prev = cam.targetTexture;
                cam.targetTexture = rt;
                cam.Render();
                cam.targetTexture = prev;

                RenderTexture.active = rt;
                var tex = new Texture2D(rt.width, rt.height, TextureFormat.RGB24, false);
                tex.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0);
                tex.Apply();
                RenderTexture.active = null;

                File.WriteAllBytes(path, tex.EncodeToPNG());
                UnityEngine.Object.Destroy(tex);
                Debug.Log($"[audit] frame saved: {path} ({new FileInfo(path).Length} B)");
                return path;
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[audit] capture failed: {e.GetType().Name}: {e.Message}");
                return null;
            }
            finally
            {
                if (rt != null) { rt.Release(); UnityEngine.Object.Destroy(rt); }
            }
        }
    }
}
