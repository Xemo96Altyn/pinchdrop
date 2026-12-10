using System;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR;
using PinchDrop.Core;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Immutable per-scene GPU data (splat byte buffer + chunk AABBs) plus lightweight CPU metadata
    /// for placement probes and particle integration. Separated from <see cref="SplatRenderer"/>'s
    /// ~50 MB scratch buffers so multiple scenes stay resident in VRAM at ~12 MB each and switching
    /// scenes is a zero-allocation buffer rebind.
    /// </summary>
    public sealed class SplatAsset : IDisposable
    {
        public int Count { get; }
        public int ChunkCount { get; }
        public float ScaleLogMin { get; }
        public float ScaleLogSpan { get; }
        public long GpuBytes { get; }
        public Mat4 BaseSceneMatrix { get; }
        public Vec3 BoundsMin { get; }
        public Vec3 BoundsMax { get; }
        public Vec3[] ProbePoints { get; }
        public Vec3[] SamplePoints { get; }
        public string Description { get; }
        public long FileLength { get; }
        public long FileWriteUtcTicks { get; }

        public GraphicsBuffer Splats { get; private set; }
        public GraphicsBuffer ChunkStarts { get; private set; }
        public GraphicsBuffer ChunkMin { get; private set; }
        public GraphicsBuffer ChunkMax { get; private set; }

        public bool IsReady { get; private set; }
        public bool IsDisposed { get; private set; }

        uint[] _pendingWords;
        int _totalWords;
        int _uploadedWords;

        public SplatAsset(PdsScene meta, uint[] words, int wordCount,
                          Vec3[] probePoints, Vec3[] samplePoints,
                          long fileLength = 0, long fileWriteUtcTicks = 0)
        {
            Count = meta.SplatCount;
            ChunkCount = meta.Chunks.Length;
            ScaleLogMin = meta.ScaleLogMin;
            ScaleLogSpan = Mathf.Max(1e-6f, meta.ScaleLogMax - meta.ScaleLogMin);
            BaseSceneMatrix = meta.SceneMatrix();
            BoundsMin = meta.BoundsMin;
            BoundsMax = meta.BoundsMax;
            ProbePoints = probePoints ?? Array.Empty<Vec3>();
            SamplePoints = samplePoints ?? Array.Empty<Vec3>();
            Description = meta.Describe();
            FileLength = fileLength;
            FileWriteUtcTicks = fileWriteUtcTicks;

            int wordsNeeded = Mathf.Max(1, wordCount);
            Splats = new GraphicsBuffer(GraphicsBuffer.Target.Raw, wordsNeeded, sizeof(uint));

            var starts = new uint[ChunkCount + 1];
            var mins = new Vector4[Mathf.Max(1, ChunkCount)];
            var maxs = new Vector4[Mathf.Max(1, ChunkCount)];
            int running = 0;
            for (int i = 0; i < ChunkCount; i++)
            {
                starts[i] = (uint)running;
                var c = meta.Chunks[i];
                mins[i] = new Vector4(c.Min.X, c.Min.Y, c.Min.Z, 0f);
                maxs[i] = new Vector4(c.Max.X, c.Max.Y, c.Max.Z, 0f);
                running += c.Count;
            }
            starts[ChunkCount] = (uint)running;

            ChunkStarts = new GraphicsBuffer(GraphicsBuffer.Target.Structured, ChunkCount + 1, sizeof(uint));
            ChunkStarts.SetData(starts);
            ChunkMin = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(1, ChunkCount), 16);
            ChunkMax = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(1, ChunkCount), 16);
            if (ChunkCount > 0)
            {
                ChunkMin.SetData(mins);
                ChunkMax.SetData(maxs);
            }

            GpuBytes = (long)wordsNeeded * sizeof(uint)
                     + (long)(ChunkCount + 1) * sizeof(uint)
                     + (long)Mathf.Max(1, ChunkCount) * 32L;

            _pendingWords = words;
            _totalWords = wordCount;
            _uploadedWords = 0;
            IsReady = _totalWords <= 0 || _pendingWords == null;
        }

        /// <summary>Uploads up to <paramref name="maxWords"/> uints to the GPU buffer. When the final
        /// slice completes, returns the staging word buffer so the preloader can recycle it.</summary>
        public uint[] PumpUpload(int maxWords)
        {
            if (IsReady || IsDisposed || _pendingWords == null) return null;
            int slice = Mathf.Min(Mathf.Max(1, maxWords), _totalWords - _uploadedWords);
            if (slice > 0)
            {
                Splats.SetData(_pendingWords, _uploadedWords, _uploadedWords, slice);
                _uploadedWords += slice;
            }
            if (_uploadedWords >= _totalWords)
            {
                IsReady = true;
                var recycled = _pendingWords;
                _pendingWords = null;
                return recycled;
            }
            return null;
        }

        public uint[] UploadAllNow() => PumpUpload(Mathf.Max(1, _totalWords));

        public static SplatAsset FromPdsScene(PdsScene scene)
        {
            int count = scene.SplatCount;
            int wordCount = count * (PdsScene.SplatStride / sizeof(uint));
            var words = new uint[Mathf.Max(1, wordCount)];
            if (wordCount > 0 && scene.Body != null)
                Buffer.BlockCopy(scene.Body, 0, words, 0, wordCount * 4);

            int probeStride = Mathf.Max(1, count / 4096);
            var probe = new Vec3[(count + probeStride - 1) / probeStride];
            int pk = 0;
            for (int i = 0; i < count && pk < probe.Length; i += probeStride)
                probe[pk++] = scene.GetSplat(i).Position;

            int sampleStride = Mathf.Max(1, count / 2048);
            var samples = new Vec3[(count + sampleStride - 1) / sampleStride];
            int sk = 0;
            for (int i = 0; i < count && sk < samples.Length; i += sampleStride)
                samples[sk++] = scene.GetSplat(i).Position;

            var asset = new SplatAsset(scene, words, wordCount, probe, samples);
            asset.UploadAllNow();
            return asset;
        }

        public void Dispose()
        {
            if (IsDisposed) return;
            IsDisposed = true;
            IsReady = false;
            _pendingWords = null;
            Splats?.Dispose();
            ChunkStarts?.Dispose();
            ChunkMin?.Dispose();
            ChunkMax?.Dispose();
            Splats = ChunkStarts = ChunkMin = ChunkMax = null;
        }
    }

    /// <summary>
    /// GPU Gaussian splat renderer for PDS v1 scenes.
    ///
    /// Per frame: one compute dispatch resolves each splat's world centre, culls it against the eye-0
    /// frustum and writes it for a 1024-bin counting sort; a single indirect procedural draw then
    /// expands 6 vertices per splat and builds the Gaussian in the vertex shader from the matrices
    /// Unity late-latches for the eye being rendered. The CPU never touches splat data after load:
    /// 12 MB per 600k scene stays resident.
    ///
    /// Stereo requires single-pass (instanced or multiview). Multi-pass would draw the left eye's
    /// projection in both eyes.
    /// </summary>
    public sealed class SplatRenderer : IDisposable
    {
        const int Bins = 1024;

        public int Count { get; private set; }

        /// <summary>Draw only the first Limit splats (0 = all). Used by the benchmark to sweep counts
        /// without rebuilding the scene: the same buffer, a smaller dispatch and instance range.</summary>
        public int Limit;
        int Active => Limit > 0 ? Mathf.Min(Limit, Count) : Count;

        /// <summary>Splats actually dispatched and drawn this frame (bench column).</summary>
        public int Drawn => Active;
        public int BinsFilled { get; private set; }
        public uint BinnedSplats { get; private set; }
        public float LastReadbackBudgetKeep { get; private set; } = 1f;
        public int LastReadbackGpuStride { get; private set; } = 1;
        public int ReadbackGeneration { get; private set; }
        public bool LastPassOk { get; private set; }
        public Bounds Bounds { get; private set; }

        GraphicsBuffer _projected, _binCount, _binOffset, _sorted, _args;
        SplatAsset _boundAsset;
        SplatAsset _ownedLegacyAsset;
        int _scratchCapacity;
        readonly ComputeShader _cs;
        /// <summary>The eye-0 view matrix used by the compute this frame (for diagnostics).</summary>
        public Matrix4x4 LastView0 = Matrix4x4.identity;
        public Matrix4x4 ModelMatrix => _model;
        public Matrix4x4 LastProj0 = Matrix4x4.identity;

        /// <summary>1 = the shader projects with UNITY_MATRIX_VP, which already carries the API's clip
        /// convention, so no extra mirror is needed. X on the left controller toggles it at runtime.</summary>
        public float NdcFlip
        {
            get => _ndcFlip;
            set
            {
                _ndcFlip = value;
                if (_material != null) _material.SetFloat("_FlipY", value);
            }
        }
        float _ndcFlip = 1f;

        /// <summary>Warm-up handle: 0 draws the cloud invisibly. A translated-away warm-up was not
        /// enough - splats outside the frustum are culled in the compute pass, so the scatter/sort and
        /// indirect-draw pipelines were never compiled and the first real frame stalled for ~0.6 s.</summary>
        public float GlobalAlpha = 1f;

        /// <summary>Draw every Nth splat (1 = all). Thinning by stride keeps the whole scene visible while
        /// it grows; thinning by count draws only the first chunks, which are spatially local, so the
        /// centre of the cloud popped in later.</summary>
        public int DrawStride = 1;

        /// <summary>Process every Nth splat in the compute pass (project, bin, sort, draw). Thinning the
        /// draw alone does not help: the per-splat GPU work is what limits the frame once the cloud covers
        /// the view.</summary>
        public int GpuStride = 1;
        public float LodNearMeters = 3f;
        public float LodMidMeters = 10f;
        public int LodMidStride = 2;
        public int LodFarStride = 3;
        public float BudgetKeep = 1f;
        public float SmallSplatPx = 2.2f;
        public float SmallSplatMinKeep = 0.50f;
        public float FoveatedStart = 0.55f;
        public float FoveatedMinKeep = 0.50f;
        /// <summary>Depth range the sort bins are spread over. Unity's camera near/far (0.05..1000) squeezes
        /// an interior scene - everything within 0.6..2.5 m - into a handful of bins, so hundreds of
        /// thousands of atomic increments land on the same addresses. The app sets this from the measured
        /// placement instead, which spreads the same splats over the whole table.</summary>
        public float BinNear = 0.05f;
        public float BinFar = 1000f;

        // ---- reveal condensation front ----------------------------------------------------------
        /// <summary>Hide every splat further than <see cref="RevealFront"/> from <see cref="RevealOrigin"/>.</summary>
        public bool RevealFrontOn;
        public Vector3 RevealOrigin = Vector3.zero;
        /// <summary>Radius of the wave, metres.</summary>
        public float RevealFront = 1000f;
        /// <summary>Width of the wave's soft edge, metres.</summary>
        public float RevealBand = 0.35f;
        // ---- Scene transitions (0 = off, 1 = boot-in, 2 = de-rez, 3 = standing lag) --
        public int FxMode;
        public float FxProgress;
        public float FxTime;
        public float FxGlitch;

        readonly Material _material;
        readonly int _kProject, _kClear, _kCount, _kScan, _kScatter;

        /// <summary>False until the reveal starts: keeps the cloud out of the frame.</summary>
        public bool Visible = true;
        public float MaxScreenRadiusPx = 1024f;
        public float DropNearMeters = 0.08f;
        public float AlphaCutoff = 1f / 255f;
        public int CappedSplats;      // last readback: splats whose radius the cap bound
        public float LargestRawRadiusPx;
        public int ShrunkSplats;   // splats whose 3-sigma depth extent reached the eye and was clamped
        float _scaleLogMin, _scaleLogSpan;
        float _near, _far;
        Matrix4x4 _model = Matrix4x4.identity;
        bool _readbackPending;
        ComputeBuffer _diag;
        readonly uint[] _diagZero = new uint[4];
        bool _diagPending;
        int _packedCount;

        public SplatRenderer(PdsScene scene, ComputeShader shader, Shader drawShader, PinchDrop.Core.RenderSettings cfg,
                             Bounds? cullBounds = null)
            : this(shader, drawShader, cfg, scene != null ? scene.SplatCount : 0, cullBounds)
        {
            if (scene != null)
            {
                _ownedLegacyAsset = SplatAsset.FromPdsScene(scene);
                BindAsset(_ownedLegacyAsset);
            }
        }

        /// <summary>
        /// Persistent renderer that keeps the ~50 MB projection/sort scratch buffers alive across scene
        /// switches. Call <see cref="BindAsset"/> to swap scenes in O(1) with zero allocations.
        /// </summary>
        public SplatRenderer(ComputeShader shader, Shader drawShader, PinchDrop.Core.RenderSettings cfg,
                             int initialCapacity = 0, Bounds? cullBounds = null)
        {
            _cs = shader;
            _material = new Material(drawShader) { hideFlags = HideFlags.DontSave };
            try
            {
                _kProject = shader.FindKernel("Project");
                _kClear = shader.FindKernel("ClearBins");
                _kCount = shader.FindKernel("CountBins");
                _kScan = shader.FindKernel("ScanBins");
                _kScatter = shader.FindKernel("Scatter");
            }
            catch (Exception e)
            {
                throw new InvalidOperationException(
                    $"compute shader '{shader.name}' is missing a kernel (Project/ClearBins/CountBins/ScanBins/Scatter); " +
                    "on device this usually means the .compute failed to compile for the current graphics API", e);
            }

            MaxScreenRadiusPx = cfg.MaxScreenRadiusPx;
            DropNearMeters = cfg.DropNearMeters;
            AlphaCutoff = cfg.AlphaCutoff;
            SmallSplatPx = cfg.LodSmallRadiusPx;
            SmallSplatMinKeep = cfg.LodSmallMinKeep;
            FoveatedStart = cfg.LodFoveatedStart;
            FoveatedMinKeep = cfg.LodFoveatedMinKeep;
            Bounds = cullBounds ?? new Bounds(Vector3.zero, Vector3.one * 10000f);

            InitFixedBuffers();
            if (initialCapacity > 0) EnsureScratchCapacity(initialCapacity);
        }

        void InitFixedBuffers()
        {
            _binCount = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Bins, sizeof(uint));
            _binOffset = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Bins, sizeof(uint));
            // ScanBins writes the instance count into this buffer as an RWStructuredBuffer<uint>, so it
            // must also carry the Structured target: a pure IndirectArguments buffer is not bindable as
            // a UAV on Vulkan and the write is dropped (or the dispatch fails).
            _args = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments | GraphicsBuffer.Target.Structured,
                                       4, sizeof(uint));
            _args.SetData(new uint[] { 6, 0, 0, 0 });

            _diag = new ComputeBuffer(4, 4, ComputeBufferType.Structured);
            _diag.SetData(_diagZero);

            _material.SetFloat("_AlphaCutoff", AlphaCutoff);
            _material.SetFloat("_FlipY", NdcFlip);
            _material.SetFloat("_AlphaMul", GlobalAlpha);
            _material.SetFloat("_DrawStride", Mathf.Max(1, DrawStride));
            _material.SetFloat("_RevealOn", 0f);
            _material.SetFloat("_RevealBand", RevealBand);

            _cs.SetBuffer(_kProject, "_Diag", _diag);
            // ClearBins writes both arrays; without these bindings the kernel gets null buffers and the
            // dispatch silently does nothing (Unity logs "Property (_BinCount) ... is not set").
            _cs.SetBuffer(_kClear, "_BinCount", _binCount);
            _cs.SetBuffer(_kClear, "_BinOffset", _binOffset);
            _cs.SetBuffer(_kCount, "_BinCount", _binCount);
            _cs.SetBuffer(_kScan, "_BinCount", _binCount);
            _cs.SetBuffer(_kScan, "_BinOffset", _binOffset);
            _cs.SetBuffer(_kScan, "_DrawArgs", _args);
            _cs.SetBuffer(_kScatter, "_BinOffset", _binOffset);
        }

        void EnsureScratchCapacity(int needed)
        {
            int cap = Mathf.Max(1, needed);
            if (_projected != null && _scratchCapacity >= cap) return;

            _projected?.Dispose();
            _sorted?.Dispose();
            _scratchCapacity = cap;
            _projected = new GraphicsBuffer(GraphicsBuffer.Target.Structured, _scratchCapacity,
                                            Marshal.SizeOf<ProjectedGpu>());
            _sorted = new GraphicsBuffer(GraphicsBuffer.Target.Structured, _scratchCapacity, sizeof(uint));

            _material.SetBuffer("_Projected", _projected);
            _material.SetBuffer("_Sorted", _sorted);
            _cs.SetBuffer(_kProject, "_Projected", _projected);
            _cs.SetBuffer(_kCount, "_Projected", _projected);
            _cs.SetBuffer(_kScatter, "_Projected", _projected);
            _cs.SetBuffer(_kScatter, "_Sorted", _sorted);
        }

        /// <summary>Binds a GPU-resident <see cref="SplatAsset"/> without allocating or disposing scratch buffers.</summary>
        public void BindAsset(SplatAsset asset)
        {
            if (asset == null || !asset.IsReady || asset.IsDisposed)
                throw new InvalidOperationException("SplatRenderer.BindAsset requires a ready SplatAsset");

            _boundAsset = asset;
            Count = asset.Count;
            Limit = 0;
            _scaleLogMin = asset.ScaleLogMin;
            _scaleLogSpan = asset.ScaleLogSpan;
            BinsFilled = 0;
            BinnedSplats = 0;
            BudgetKeep = 1f;
            LastReadbackBudgetKeep = 1f;
            LastReadbackGpuStride = 1;
            ReadbackGeneration = 0;
            CappedSplats = 0;
            LargestRawRadiusPx = 0f;
            ShrunkSplats = 0;

            EnsureScratchCapacity(Count);
            _args.SetData(new uint[] { 6, (uint)Count, 0, 0 });
            _diag.SetData(_diagZero);

            _material.SetInt("_Count", Count);
            _cs.SetBuffer(_kProject, "_Splats", asset.Splats);
            _cs.SetBuffer(_kProject, "_ChunkStarts", asset.ChunkStarts);
            _cs.SetBuffer(_kProject, "_ChunkMin", asset.ChunkMin);
            _cs.SetBuffer(_kProject, "_ChunkMax", asset.ChunkMax);
            _cs.SetInt("_ChunkCount", asset.ChunkCount);
            _cs.SetFloat("_ScaleLogMin", _scaleLogMin);
            _cs.SetFloat("_ScaleLogSpan", _scaleLogSpan);
            _cs.SetInt("_Count", Active);
            _cs.SetFloat("_MaxScreenRadius", MaxScreenRadiusPx);
            _cs.SetFloat("_DropNear", DropNearMeters);
            _cs.SetFloat("_LodNear", LodNearMeters);
            _cs.SetFloat("_LodMid", LodMidMeters);
            _cs.SetInt("_LodStrideMid", Mathf.Max(1, LodMidStride));
            _cs.SetInt("_LodStrideFar", Mathf.Max(1, LodFarStride));
        }

        /// <summary>Scene transform (source units to metres, Y-up) applied before projection.</summary>
        public void SetModel(Matrix4x4 model) { _model = model; _cs.SetMatrix("_Model", model); }

        /// <summary>Project and sort. Safe to call from OnPreRender, before the camera opens its
        /// render pass: dispatching compute inside an active Vulkan multiview pass breaks the pass.</summary>
        public void Prepare(Camera cam)
        {
            if (Count == 0 || cam == null || _boundAsset == null || _boundAsset.IsDisposed) return;

            // Single-pass only; multi-pass would show the left eye's projection in both.
            bool stereo = cam.stereoEnabled;

            Matrix4x4 view0, proj0;
            float width, height;
            if (stereo)
            {
                view0 = cam.GetStereoViewMatrix(Camera.StereoscopicEye.Left);
                // GPUProjectionMatrix, not the raw GL matrix: Unity's projectionMatrix is GL-convention
                // (NDC +Y up), while the eye texture the rasterizer writes into is Y-down on Vulkan.
                proj0 = GL.GetGPUProjectionMatrix(cam.GetStereoProjectionMatrix(Camera.StereoscopicEye.Left), true);
                width = XRSettings.eyeTextureWidth > 0 ? XRSettings.eyeTextureWidth : cam.pixelWidth;
                height = XRSettings.eyeTextureHeight > 0 ? XRSettings.eyeTextureHeight : cam.pixelHeight;
            }
            else
            {
                view0 = cam.worldToCameraMatrix;
                proj0 = GL.GetGPUProjectionMatrix(cam.projectionMatrix, cam.targetTexture != null);
                width = cam.pixelWidth;
                height = cam.pixelHeight;
            }

            _near = Mathf.Max(0.01f, cam.nearClipPlane);
            _far = Mathf.Max(_near + 1f, cam.farClipPlane);
            LastView0 = view0;
            LastProj0 = proj0;

            // The compute only needs one eye: it resolves the world centre, culls and sorts. The shape
            // of each ellipse is built per eye in the vertex shader, from the matrices of the frame
            // that is actually submitted.
            _cs.SetMatrix("_EyeView0", view0);
            _cs.SetMatrix("_EyeProj0", proj0);
            _cs.SetVector("_ScreenSize", new Vector4(width, height, 0, 0));
            // Only the matrix: the shader takes the linear part of _Model for the covariance, so the
            // model's scale and its rotation (yaw * flipRdf) reach the ellipsoids, not just the centres.
            _cs.SetMatrix("_Model", _model);
            _cs.SetFloat("_NearClip", _near);
            _cs.SetFloat("_FarClip", _far);
            _cs.SetFloat("_BinNear", Mathf.Max(0.05f, BinNear));
            _cs.SetFloat("_BinFar", Mathf.Max(BinNear * 1.5f, BinFar));
            _cs.SetFloat("_MaxScreenRadius", MaxScreenRadiusPx);
            _cs.SetFloat("_DropNear", DropNearMeters);
            _cs.SetFloat("_LodNear", LodNearMeters);
            _cs.SetFloat("_LodMid", LodMidMeters);
            _cs.SetInt("_LodStrideMid", Mathf.Max(1, LodMidStride));
            _cs.SetInt("_LodStrideFar", Mathf.Max(1, LodFarStride));
            float modelScale = Mathf.Max(1e-4f, ((Vector3)_model.GetColumn(0)).magnitude);
            float clampedBudget = Mathf.Clamp(BudgetKeep, 0.12f, 1f);
            _cs.SetFloat("_BudgetKeep", clampedBudget);
            _cs.SetFloat("_SmallSplatPx", SmallSplatPx);
            _cs.SetFloat("_SmallSplatMinKeep", SmallSplatMinKeep);
            _cs.SetFloat("_FoveatedStart", FoveatedStart);
            _cs.SetFloat("_FoveatedMinKeep", FoveatedMinKeep);
            _cs.SetFloat("_ModelScale", modelScale);
            _cs.SetFloat("_FxMode", FxMode);
            _cs.SetFloat("_FxProgress", FxProgress);
            _cs.SetFloat("_FxTime", FxTime);
            _cs.SetFloat("_FxGlitch", FxGlitch);
            _cs.SetVector("_RevealOrigin", RevealOrigin);

            // Stereo instancing doubles the instance range per eye; multiview (what Quest actually uses)
            // renders each instance in both views from one draw, so the range stays as-is.
            bool instancedStereo = stereo && XRSettings.stereoRenderingMode == XRSettings.StereoRenderingMode.SinglePassInstanced;
            _cs.SetInt("_EyeDrawFactor", instancedStereo ? 2 : 1);

            // The stride no longer shrinks the instance range: Project hash-culls inside the full
            // range, so every splat keeps its own slot and the count/scatter passes stay dense.
            int stride = Mathf.Max(1, GpuStride);
            int active = Mathf.Max(1, Active);
            _cs.SetInt("_Total", Count);
            _cs.SetInt("_GpuStride", stride);
            // Packed count: every later kernel (count/scatter) and the draw must agree with what Project
            // actually wrote this frame.
            _packedCount = active;
            _cs.SetInt("_Count", active);
            _cs.Dispatch(_kProject, (active + 63) / 64, 1, 1);
            _cs.Dispatch(_kClear, Bins / 256, 1, 1);
            _cs.Dispatch(_kCount, (active + 255) / 256, 1, 1);
            _cs.Dispatch(_kScan, 1, 1, 1);
            _cs.Dispatch(_kScatter, (active + 255) / 256, 1, 1);

            if (Time.frameCount % 90 == 0 && !_diagPending && _diag != null)
            {
                _diagPending = true;
                AsyncGPUReadback.Request(_diag, req =>
                {
                    _diagPending = false;
                    if (req.hasError) return;
                    var d = req.GetData<uint>();
                    CappedSplats = (int)d[0];
                    LargestRawRadiusPx = d[1] * 0.25f;
                    ShrunkSplats = (int)d[2];
                    if (Count > 0)
                        Debug.Log($"[clamp] capped={CappedSplats}/{Count} ({100f * CappedSplats / Count:0.0}%) " +
                                  $"largestRawRadius={LargestRawRadiusPx:0}px cap={MaxScreenRadiusPx:0}px " +
                                  $"supportClamped={ShrunkSplats}");
                });
            }
            int readbackInterval = (Visible && GlobalAlpha > 0.01f) ? 6 : 30;
            if (Time.frameCount % readbackInterval == 0 && !_readbackPending)
            {
                _readbackPending = true;
                float snapBudget = clampedBudget;
                int snapStride = stride;
                AsyncGPUReadback.Request(_binCount, req =>
                {
                    _readbackPending = false;
                    if (req.hasError) return;
                    var data = req.GetData<uint>();
                    int filled = 0;
                    uint sum = 0;
                    for (int i = 0; i < data.Length; i++)
                        if (data[i] > 0) { filled++; sum += data[i]; }
                    BinsFilled = filled;
                    BinnedSplats = sum;
                    LastReadbackBudgetKeep = snapBudget;
                    LastReadbackGpuStride = snapStride;
                    ReadbackGeneration++;
                });
            }
        }

        /// <summary>Draw with the arguments the last Prepare produced. Call from OnPostRender.</summary>
        public void Draw(Camera cam)
        {
            if (Count == 0 || cam == null || _material == null || _boundAsset == null || _boundAsset.IsDisposed) return;

            // Per-frame scalars live on the material, not only in the constructor: the reveal thins
            // the draw and the warm-up runs at alpha 0, and a uniform uploaded once silently ignored
            // both (the cloud drew at full density and full opacity during the warm-up).
            _material.SetInt("_Count", _packedCount);
            _material.SetFloat("_DrawStride", Mathf.Max(1, DrawStride));
            _material.SetFloat("_AlphaMul", GlobalAlpha);
            _material.SetFloat("_FlipY", NdcFlip);
            _material.SetFloat("_RevealOn", RevealFrontOn ? 1f : 0f);
            _material.SetVector("_RevealOrigin", RevealOrigin);
            _material.SetFloat("_RevealFront", RevealFront);
            _material.SetFloat("_RevealBand", Mathf.Max(0.01f, RevealBand));
            _material.SetFloat("_FxMode", FxMode);
            _material.SetFloat("_FxProgress", FxProgress);
            _material.SetFloat("_FxTime", FxTime);
            _material.SetFloat("_FxGlitch", FxGlitch);

            LastPassOk = _material.SetPass(0);
            if (!LastPassOk) return;
            // Immediate draw: OnPostRender runs after the camera cleared and rendered, so a queued
            // DrawProceduralIndirect would land in the wrong place (or be wiped by the clear).
            Graphics.DrawProceduralIndirectNow(MeshTopology.Triangles, _args, 0);
        }

        public void Dispose()
        {
            _boundAsset = null;
            _ownedLegacyAsset?.Dispose();
            _ownedLegacyAsset = null;
            _projected?.Dispose();
            _sorted?.Dispose();
            _binCount?.Dispose();
            _binOffset?.Dispose();
            _args?.Dispose();
            _diag?.Dispose();
            _diag = null;
            _projected = _sorted = _binCount = _binOffset = _args = null;
            _scratchCapacity = 0;
            Count = 0;
            if (_material != null)
            {
                if (Application.isPlaying) UnityEngine.Object.Destroy(_material);
                else UnityEngine.Object.DestroyImmediate(_material);
            }
        }

        // Mirrors struct Proj in Splat.compute / Splat.shader: 80 bytes, all explicit.
        [StructLayout(LayoutKind.Sequential)]
        struct ProjectedGpu
        {
            public Vector4 centerWS;    // xyz = world centre
            public Vector4 axes;        // xy = 3-sigma axis 1 in NDC, zw = axis 2
            public Vector4 misc;        // x = clip z/w (>= 1 = culled), y = view depth
            public Vector4 spare;
            public uint color;
            public uint pad0, pad1, pad2;
        }
    }
}
