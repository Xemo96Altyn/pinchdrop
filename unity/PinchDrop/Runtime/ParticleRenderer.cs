using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using PinchDrop.Core;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Draws the choreography's Glow list as instanced billboards and drives the peeling photo quad.
    /// The original sorts these back-to-front on the CPU each frame (Choreography + StageRenderer);
    /// the same is done here - the list is at most ~7k entries during a transfer.
    /// </summary>
    public sealed class ParticleRenderer : IDisposable
    {
        struct GlowGpu
        {
            public Vector3 center;
            public float radius;
            public Vector4 color;
            public float softness;
            public float lift;
        }

        const int MaxGlows = 20000;

        readonly Material _material;
        readonly GraphicsBuffer _buffer;
        readonly GlowGpu[] _staging = new GlowGpu[MaxGlows];
        readonly float[] _depth = new float[MaxGlows];
        // Preallocated scratch: Submit used to allocate `new int[n]`, `new GlowGpu[n]` and sort every
        // frame with up to 20 000 live particles. That is tens of KB of garbage per frame and a sizable
        // managed sort, which shows up as a stall exactly when the particle count jumps - at pinch
        // release, when the burst starts.
        readonly int[] _idx = new int[MaxGlows];
        readonly GlowGpu[] _sorted = new GlowGpu[MaxGlows];
        readonly Mesh _surfaceMesh;
        readonly Material _surfaceMaterial;
        readonly GameObject _surfaceObject;
        int _count;

        public ParticleRenderer(Shader particleShader, Transform parent)
        {
            _material = new Material(particleShader) { hideFlags = HideFlags.DontSave };
            _material.SetPass(0);
            _buffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, MaxGlows,
                                         System.Runtime.InteropServices.Marshal.SizeOf<GlowGpu>());
            _material.SetBuffer("_Glows", _buffer);
            _material.SetInt("_GlowCount", MaxGlows);

            _surfaceMaterial = new Material(particleShader) { hideFlags = HideFlags.DontSave };
            _surfaceMesh = new Mesh { name = "PinchDropPhotoSurface" };
            _surfaceMesh.SetVertices(new List<Vector3>
            {
                new Vector3(-0.5f, -0.5f, 0), new Vector3(0.5f, -0.5f, 0),
                new Vector3(-0.5f, 0.5f, 0), new Vector3(0.5f, 0.5f, 0)
            });
            _surfaceMesh.SetUVs(0, new List<Vector2>
            {
                new Vector2(0, 0), new Vector2(1, 0), new Vector2(0, 1), new Vector2(1, 1)
            });
            _surfaceMesh.SetTriangles(new[] { 0, 1, 2, 2, 1, 3 }, 0);
            _surfaceMesh.RecalculateBounds();
            _surfaceObject = new GameObject("PhotoSurface");
            _surfaceObject.transform.SetParent(parent, false);
            _surfaceObject.AddComponent<MeshFilter>().sharedMesh = _surfaceMesh;
            var mr = _surfaceObject.AddComponent<MeshRenderer>();
            mr.sharedMaterial = _surfaceMaterial;
            mr.shadowCastingMode = ShadowCastingMode.Off;
            mr.receiveShadows = false;
            _surfaceObject.SetActive(false);
        }

        /// <summary>How many glows were submitted last frame (for the HUD/benchmark).</summary>
        public int LastCount => _count;

        public void Submit(IReadOnlyList<Glow> glows, Camera cam, PhotoSurface? surface)
        {
            if (glows == null || glows.Count == 0)
            {
                _count = 0;
            }
            else
            {
                int n = Mathf.Min(glows.Count, MaxGlows);
                Vector3 eye = cam.transform.position;
                for (int i = 0; i < n; i++)
                {
                    var g = glows[i];
                    _staging[i] = new GlowGpu
                    {
                        center = ToUnity(g.Center),
                        radius = g.Radius,
                        color = new Vector4((g.Color & 0xff) / 255f, ((g.Color >> 8) & 0xff) / 255f,
                                            ((g.Color >> 16) & 0xff) / 255f, g.Opacity),
                        softness = g.Softness,
                        lift = g.Lift
                    };
                    _depth[i] = (ToUnity(g.Center) - eye).sqrMagnitude;
                }
                // Back to front: the original sorts ascending by dot(center, backward), i.e. far first.
                for (int i = 0; i < n; i++) _idx[i] = i;
                Array.Sort(_depth, _idx, 0, n);
                // Far first: walk the ascending depth order backwards into the staging array.
                for (int i = 0; i < n; i++) _sorted[i] = _staging[_idx[n - 1 - i]];
                _buffer.SetData(_sorted, 0, 0, n);
                _count = n;
            }

            if (surface.HasValue)
            {
                var s = surface.Value;
                _surfaceObject.SetActive(true);
                var t = _surfaceObject.transform;
                // Quad lies on the photo plane: +X = HalfRight, +Y = -HalfUp (image V grows downward).
                Vector3 right = ToUnity(s.HalfRight) * 2f;
                Vector3 up = ToUnity(s.HalfUp) * -2f;
                Vector3 normal = Vector3.Cross(up, right).normalized;
                t.SetPositionAndRotation(ToUnity(s.Center), Quaternion.LookRotation(-normal, up.normalized));
                t.localScale = new Vector3(right.magnitude, up.magnitude, 1f);
                _surfaceMaterial.SetVector("_Peel", new Vector4(s.PeelPhase, s.PeelFromRight, s.Settle, s.Visibility));
            }
            else
            {
                _surfaceObject.SetActive(false);
            }
        }

        public void Draw(Camera cam)
        {
            if (_count > 0)
            {
                _material.SetPass(0);
                Graphics.DrawProceduralNow(MeshTopology.Triangles, 6, _count);
            }
        }

        static Vector3 ToUnity(Vec3 v) => new Vector3(v.X, v.Y, v.Z);

        public void Dispose()
        {
            _buffer?.Dispose();
            if (_material != null) UnityEngine.Object.DestroyImmediate(_material);
            if (_surfaceMaterial != null) UnityEngine.Object.DestroyImmediate(_surfaceMaterial);
            if (_surfaceMesh != null) UnityEngine.Object.DestroyImmediate(_surfaceMesh);
            if (_surfaceObject != null) UnityEngine.Object.Destroy(_surfaceObject);
        }
    }

}
