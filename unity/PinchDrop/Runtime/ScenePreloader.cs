using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using UnityEngine;
using PinchDrop.Core;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Seamless scene preloader and VRAM cache.
    ///
    /// Kickoff runs at <see cref="RuntimeInitializeLoadType.BeforeSplashScreen"/>: paths are captured
    /// on the main thread in &lt;0.2 ms and a background worker immediately runs APK staging (when needed)
    /// and begins streaming .pds files into reusable uint[] buffers while the Unity splash logo is on
    /// screen. Once the app loop starts, the main thread uploads scenes onto the GPU in small slices
    /// (2 MB/frame normally, 4 MB/frame when urgently awaited) so scene switches take &lt;0.1 ms with
    /// zero frame drops.
    /// </summary>
    public sealed class ScenePreloader : IDisposable
    {
        // 256 MB GPU splat budget holds ~20 full 600k scenes simultaneously on Quest 3S while
        // bounding VRAM via LRU eviction if a large library is synced over LAN.
        const long MaxGpuCacheBytes = 256L * 1024L * 1024L;
        // Keep up to 3 parsed scenes (~36 MB) buffered ahead of GPU upload so splash-screen I/O
        // does not stall waiting for Awake/Update.
        const int MaxBufferedPayloads = 3;
        const int NormalWordsPerFrame = 512 * 1024;   // 2 MB / frame (~1 ms on Quest)
        const int UrgentWordsPerFrame = 1024 * 1024;  // 4 MB / frame (~2 ms when user already extracted)

        static ScenePreloader _shared;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        static void ResetStatics()
        {
            _shared?.Dispose();
            _shared = null;
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSplashScreen)]
        static void KickoffBeforeSplash()
        {
            if (_shared != null) return;
            // Capture Unity paths on the main thread (takes <0.2 ms) before spawning the worker.
            _shared = new ScenePreloader(
                Application.persistentDataPath,
                Application.streamingAssetsPath,
                Application.dataPath);
            _shared.StartEarlyWorker();
        }

        public static ScenePreloader Shared
        {
            get
            {
                if (_shared == null)
                {
                    _shared = new ScenePreloader(
                        Application.persistentDataPath,
                        Application.streamingAssetsPath,
                        Application.dataPath);
                    _shared.StartEarlyWorker();
                }
                return _shared;
            }
        }

        struct QueueItem
        {
            public string Id;
            public string Path;
            public long FileLength;
            public long WriteUtcTicks;
        }

        sealed class ParsedPayload
        {
            public string Id;
            public string Path;
            public long FileLength;
            public long WriteUtcTicks;
            public PdsScene Meta;
            public uint[] Words;
            public int WordCount;
            public Vec3[] ProbePoints;
            public Vec3[] SamplePoints;
            public string Error;
        }

        sealed class CacheEntry
        {
            public string Id;
            public string Path;
            public SplatAsset Asset;
            public long LastUsedSeq;
        }

        readonly string _persistentDataPath;
        readonly string _streamingAssetsPath;
        readonly string _apkPath;

        readonly object _sync = new object();
        readonly List<QueueItem> _pendingIo = new List<QueueItem>();
        readonly List<ParsedPayload> _readyForGpu = new List<ParsedPayload>();
        readonly Stack<uint[]> _wordPool = new Stack<uint[]>();
        readonly ManualResetEventSlim _stagingDone = new ManualResetEventSlim(false);

        // Main-thread only state.
        readonly Dictionary<string, CacheEntry> _gpuCache = new Dictionary<string, CacheEntry>();
        readonly Dictionary<string, QueueItem> _knownScenes = new Dictionary<string, QueueItem>();
        readonly Dictionary<string, string> _errors = new Dictionary<string, string>();
        SplatAsset _uploadingAsset;
        string _uploadingId;
        string _uploadingPath;
        long _gpuBytesUsed;
        long _lruSeq;
        bool _disposed;

        // Shared worker state (guarded by _sync).
        Thread _worker;
        bool _shutdown;
        string _stagedLibraryDir;
        volatile int _maxLibrarySplats;
        string _activeIoId;

        public int MaxLibrarySplats => _maxLibrarySplats;
        public int CachedSceneCount => _gpuCache.Count;
        public long CachedGpuBytes => _gpuBytesUsed;

        ScenePreloader(string persistentDataPath, string streamingAssetsPath, string apkPath)
        {
            _persistentDataPath = persistentDataPath;
            _streamingAssetsPath = streamingAssetsPath;
            _apkPath = apkPath;
        }

        void StartEarlyWorker()
        {
            lock (_sync)
            {
                if (_worker != null || _shutdown) return;
                _worker = new Thread(WorkerMain)
                {
                    IsBackground = true,
                    Name = "PinchDrop.Preload",
                };
                _worker.Start();
            }
        }

        /// <summary>
        /// Waits for the splash-screen staging step to finish and returns the staged library folder.
        /// On subsequent launches (files already extracted) this completes in ~10 ms during the logo.
        /// </summary>
        public string WaitForStaging(string libraryRoot, ISet<string> deleted)
        {
            _stagingDone.Wait();
            if (!string.IsNullOrEmpty(_stagedLibraryDir) && Directory.Exists(_stagedLibraryDir))
                return _stagedLibraryDir;
            string dir = Staging.EnsureLibrary(_persistentDataPath, _apkPath, libraryRoot, deleted);
            _stagedLibraryDir = dir;
            return dir;
        }

        /// <summary>
        /// Aligns the preloader with the authoritative scene list (at startup and after LibrarySync).
        /// Evicts deleted or modified files from VRAM and enqueues any missing scenes for background load.
        /// </summary>
        public void Configure(IList<SceneEntry> scenes, string libraryRoot,
                              string prioritySceneId, string activeSceneId)
        {
            if (_disposed || scenes == null) return;

            var desired = new Dictionary<string, QueueItem>(scenes.Count);
            var ordered = new List<QueueItem>(scenes.Count);
            int maxSplats = _maxLibrarySplats;

            for (int i = 0; i < scenes.Count; i++)
            {
                var e = scenes[i];
                if (e == null || string.IsNullOrEmpty(e.Id) || string.IsNullOrEmpty(e.Model)) continue;
                string path = ResolveScenePath(libraryRoot, e.Model);
                if (!File.Exists(path)) continue;
                try
                {
                    var fi = new FileInfo(path);
                    var item = new QueueItem
                    {
                        Id = e.Id,
                        Path = path,
                        FileLength = fi.Length,
                        WriteUtcTicks = fi.LastWriteTimeUtc.Ticks,
                    };
                    desired[e.Id] = item;
                    ordered.Add(item);
                    if (!_gpuCache.ContainsKey(e.Id))
                    {
                        int sc = PdsScene.PeekSplatCount(path);
                        if (sc > maxSplats) maxSplats = sc;
                    }
                }
                catch (Exception) { }
            }
            _maxLibrarySplats = maxSplats;

            // Evict cached scenes that were deleted or replaced on disk.
            var toRemove = new List<string>();
            foreach (var kv in _gpuCache)
            {
                if (!desired.TryGetValue(kv.Key, out var want) ||
                    kv.Value.Asset.FileLength != want.FileLength ||
                    kv.Value.Asset.FileWriteUtcTicks != want.WriteUtcTicks)
                {
                    if (kv.Key != activeSceneId) toRemove.Add(kv.Key);
                }
            }
            for (int i = 0; i < toRemove.Count; i++) EvictKey(toRemove[i]);

            // Cancel an in-progress GPU upload if its file was deleted or modified.
            if (_uploadingAsset != null &&
                (!desired.TryGetValue(_uploadingId, out var upWant) ||
                 _uploadingAsset.FileLength != upWant.FileLength ||
                 _uploadingAsset.FileWriteUtcTicks != upWant.WriteUtcTicks))
            {
                _uploadingAsset.Dispose();
                _uploadingAsset = null;
                _uploadingId = null;
                _uploadingPath = null;
            }

            _knownScenes.Clear();
            foreach (var kv in desired) _knownScenes[kv.Key] = kv.Value;
            _errors.Clear();

            lock (_sync)
            {
                _pendingIo.Clear();
                if (!string.IsNullOrEmpty(prioritySceneId) && desired.TryGetValue(prioritySceneId, out var prio))
                {
                    if (!IsGpuOrUploadingOrBufferedLocked(prio))
                        _pendingIo.Add(prio);
                }
                for (int i = 0; i < ordered.Count; i++)
                {
                    var item = ordered[i];
                    if (item.Id == prioritySceneId) continue;
                    if (!IsGpuOrUploadingOrBufferedLocked(item))
                        _pendingIo.Add(item);
                }
                Monitor.PulseAll(_sync);
            }
        }

        /// <summary>Moves <paramref name="sceneId"/> to the front of the preload/upload queue (or refreshes LRU).</summary>
        public void Prioritize(string sceneId)
        {
            if (_disposed || string.IsNullOrEmpty(sceneId)) return;
            if (_gpuCache.TryGetValue(sceneId, out var hit))
            {
                hit.LastUsedSeq = ++_lruSeq;
                return;
            }
            if (_uploadingId == sceneId) return;
            if (!_knownScenes.TryGetValue(sceneId, out var item)) return;

            _errors.Remove(sceneId);
            lock (_sync)
            {
                // If already parsed in RAM, promote it to the front so the next frame uploads it first.
                for (int i = 0; i < _readyForGpu.Count; i++)
                {
                    if (_readyForGpu[i].Id == sceneId)
                    {
                        if (i > 0)
                        {
                            var p = _readyForGpu[i];
                            _readyForGpu.RemoveAt(i);
                            _readyForGpu.Insert(0, p);
                        }
                        return;
                    }
                }
                if (_activeIoId == sceneId) return;
                for (int i = _pendingIo.Count - 1; i >= 0; i--)
                    if (_pendingIo[i].Id == sceneId) _pendingIo.RemoveAt(i);
                _pendingIo.Insert(0, item);
                Monitor.PulseAll(_sync);
            }
        }

        public bool TryGetReady(string sceneId, out SplatAsset asset)
        {
            if (!string.IsNullOrEmpty(sceneId) && _gpuCache.TryGetValue(sceneId, out var entry) &&
                entry.Asset != null && entry.Asset.IsReady && !entry.Asset.IsDisposed)
            {
                entry.LastUsedSeq = ++_lruSeq;
                asset = entry.Asset;
                return true;
            }
            asset = null;
            return false;
        }

        public bool TryGetError(string sceneId, out string error)
        {
            if (!string.IsNullOrEmpty(sceneId) && _errors.TryGetValue(sceneId, out error))
                return true;
            error = null;
            return false;
        }

        /// <summary>
        /// Advances incremental GPU uploads on the main thread. Must be called once per frame from Update().
        /// Uploads small slices so background preloading never drops frames on Quest 3S.
        /// </summary>
        public void PumpGpuUploads(bool urgent, string activeSceneId, string protectedSceneId)
        {
            if (_disposed) return;

            if (_uploadingAsset == null)
            {
                ParsedPayload payload = null;
                lock (_sync)
                {
                    if (_readyForGpu.Count > 0)
                    {
                        payload = _readyForGpu[0];
                        _readyForGpu.RemoveAt(0);
                        Monitor.PulseAll(_sync);
                    }
                }
                if (payload != null) StartGpuUpload(payload, activeSceneId, protectedSceneId);
            }

            if (_uploadingAsset != null)
            {
                int budget = urgent ? UrgentWordsPerFrame : NormalWordsPerFrame;
                var recycled = _uploadingAsset.PumpUpload(budget);
                if (_uploadingAsset.IsReady)
                {
                    FinishGpuUpload(recycled, activeSceneId, protectedSceneId);
                }
            }
        }

        /// <summary>
        /// Completes upload immediately if the scene is already parsed in RAM (e.g. finished during the
        /// Unity splash screen), avoiding any multi-frame delay for the initial startup scene.
        /// </summary>
        public bool TryFinishInitialFromRam(string sceneId, string activeSceneId)
        {
            if (_disposed || string.IsNullOrEmpty(sceneId)) return false;
            if (TryGetReady(sceneId, out _)) return true;

            if (_uploadingAsset != null && _uploadingId == sceneId)
            {
                var rec = _uploadingAsset.UploadAllNow();
                FinishGpuUpload(rec, activeSceneId, sceneId);
                return TryGetReady(sceneId, out _);
            }

            ParsedPayload match = null;
            lock (_sync)
            {
                for (int i = 0; i < _readyForGpu.Count; i++)
                {
                    if (_readyForGpu[i].Id == sceneId)
                    {
                        match = _readyForGpu[i];
                        _readyForGpu.RemoveAt(i);
                        Monitor.PulseAll(_sync);
                        break;
                    }
                }
            }
            if (match == null) return false;
            if (!string.IsNullOrEmpty(match.Error))
            {
                _errors[match.Id] = match.Error;
                ReturnWordBuffer(match.Words);
                return false;
            }
            var asset = new SplatAsset(match.Meta, match.Words, match.WordCount,
                                       match.ProbePoints, match.SamplePoints,
                                       match.FileLength, match.WriteUtcTicks);
            var recycled = asset.UploadAllNow();
            ReturnWordBuffer(recycled);
            StoreInGpuCache(match.Id, match.Path, asset, activeSceneId, sceneId);
            Debug.Log($"[preload] initial scene '{match.Id}' ready from splash-screen cache ({asset.Count} splats)");
            return true;
        }

        /// <summary>Synchronous fallback used only when benchmark mode starts immediately in Awake.</summary>
        public SplatAsset LoadSyncForBench(string sceneId, string modelPath, string activeSceneId)
        {
            if (TryGetReady(sceneId, out var cached)) return cached;
            if (TryFinishInitialFromRam(sceneId, activeSceneId) && TryGetReady(sceneId, out cached))
                return cached;

            uint[] words = null;
            var fi = new FileInfo(modelPath);
            var meta = PdsScene.LoadWords(modelPath, ref words, out int wordCount,
                                          out var probe, out var samples);
            var asset = new SplatAsset(meta, words, wordCount, probe, samples,
                                       fi.Length, fi.LastWriteTimeUtc.Ticks);
            asset.UploadAllNow();
            StoreInGpuCache(sceneId, modelPath, asset, activeSceneId, sceneId);
            return asset;
        }

        void StartGpuUpload(ParsedPayload payload, string activeSceneId, string protectedSceneId)
        {
            if (!string.IsNullOrEmpty(payload.Error))
            {
                _errors[payload.Id] = payload.Error;
                ReturnWordBuffer(payload.Words);
                Debug.LogError($"[preload] failed '{payload.Id}': {payload.Error}");
                return;
            }
            // Skip stale payloads if the scene was already uploaded or removed.
            if (_gpuCache.TryGetValue(payload.Id, out var existing) &&
                existing.Asset.FileLength == payload.FileLength &&
                existing.Asset.FileWriteUtcTicks == payload.WriteUtcTicks)
            {
                ReturnWordBuffer(payload.Words);
                return;
            }

            _uploadingId = payload.Id;
            _uploadingPath = payload.Path;
            _uploadingAsset = new SplatAsset(payload.Meta, payload.Words, payload.WordCount,
                                             payload.ProbePoints, payload.SamplePoints,
                                             payload.FileLength, payload.WriteUtcTicks);
            if (_uploadingAsset.IsReady)
            {
                FinishGpuUpload(null, activeSceneId, protectedSceneId);
            }
        }

        void FinishGpuUpload(uint[] recycledWords, string activeSceneId, string protectedSceneId)
        {
            var asset = _uploadingAsset;
            string id = _uploadingId;
            string path = _uploadingPath;
            _uploadingAsset = null;
            _uploadingId = null;
            _uploadingPath = null;

            ReturnWordBuffer(recycledWords);
            if (asset == null) return;

            StoreInGpuCache(id, path, asset, activeSceneId, protectedSceneId);
            Debug.Log($"[preload] gpu ready '{id}' ({asset.Count} splats, " +
                      $"{asset.GpuBytes / (1024f * 1024f):0.1} MB; cache {_gpuCache.Count} scenes, " +
                      $"{_gpuBytesUsed / (1024f * 1024f):0.1} MB)");
        }

        void StoreInGpuCache(string id, string path, SplatAsset asset,
                             string activeSceneId, string protectedSceneId)
        {
            if (_gpuCache.TryGetValue(id, out var old))
            {
                _gpuBytesUsed -= old.Asset.GpuBytes;
                old.Asset.Dispose();
                _gpuCache.Remove(id);
            }
            _gpuCache[id] = new CacheEntry
            {
                Id = id,
                Path = path,
                Asset = asset,
                LastUsedSeq = ++_lruSeq,
            };
            _gpuBytesUsed += asset.GpuBytes;
            EnforceGpuBudget(activeSceneId, protectedSceneId, id);
        }

        void EnforceGpuBudget(string activeSceneId, string protectedSceneId, string justAddedId)
        {
            while (_gpuBytesUsed > MaxGpuCacheBytes && _gpuCache.Count > 1)
            {
                string victim = null;
                long oldest = long.MaxValue;
                foreach (var kv in _gpuCache)
                {
                    if (kv.Key == activeSceneId || kv.Key == protectedSceneId || kv.Key == justAddedId)
                        continue;
                    if (kv.Value.LastUsedSeq < oldest)
                    {
                        oldest = kv.Value.LastUsedSeq;
                        victim = kv.Key;
                    }
                }
                if (victim == null) break;
                Debug.Log($"[preload] evicting LRU scene '{victim}' to stay within " +
                          $"{MaxGpuCacheBytes / (1024 * 1024)} MB VRAM cap");
                EvictKey(victim);
            }
        }

        void EvictKey(string id)
        {
            if (!_gpuCache.TryGetValue(id, out var entry)) return;
            _gpuBytesUsed -= entry.Asset.GpuBytes;
            entry.Asset.Dispose();
            _gpuCache.Remove(id);
        }

        void ReturnWordBuffer(uint[] buf)
        {
            if (buf == null) return;
            lock (_sync)
            {
                // Only retain reusable staging buffers while more scenes remain to be read;
                // once the queue is empty, drop the pool so idle CPU staging RAM returns to 0 MB.
                if (!_shutdown && (_pendingIo.Count > 0 || _activeIoId != null) && _wordPool.Count < 2)
                    _wordPool.Push(buf);
                else if (_pendingIo.Count == 0 && _activeIoId == null)
                    _wordPool.Clear();
                Monitor.PulseAll(_sync);
            }
        }

        bool IsGpuOrUploadingOrBufferedLocked(QueueItem item)
        {
            if (_gpuCache.TryGetValue(item.Id, out var c) &&
                c.Asset.FileLength == item.FileLength &&
                c.Asset.FileWriteUtcTicks == item.WriteUtcTicks)
                return true;
            if (_uploadingAsset != null && _uploadingId == item.Id &&
                _uploadingAsset.FileLength == item.FileLength &&
                _uploadingAsset.FileWriteUtcTicks == item.WriteUtcTicks)
                return true;
            if (_activeIoId == item.Id) return true;
            return IsBufferedLocked(item);
        }

        bool IsBufferedLocked(QueueItem item)
        {
            for (int i = 0; i < _readyForGpu.Count; i++)
            {
                var p = _readyForGpu[i];
                if (p.Id == item.Id && p.FileLength == item.FileLength &&
                    p.WriteUtcTicks == item.WriteUtcTicks)
                    return true;
            }
            return false;
        }

        string ResolveScenePath(string libraryRoot, string model)
        {
            string direct = Path.Combine(libraryRoot, model);
            if (File.Exists(direct)) return direct;
            string user = Path.Combine(_persistentDataPath, direct);
            if (File.Exists(user)) return user;
            return Path.Combine(_streamingAssetsPath, direct);
        }

        // ---- background worker (runs during Unity splash screen and afterwards) -----------------

        void WorkerMain()
        {
            try
            {
                BootstrapEarlyDiscovery();
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[preload] early discovery: {e.Message}");
            }
            finally
            {
                _stagingDone.Set();
            }

            while (true)
            {
                QueueItem job;
                uint[] scratch = null;
                lock (_sync)
                {
                    while (!_shutdown && (_pendingIo.Count == 0 || _readyForGpu.Count >= MaxBufferedPayloads))
                    {
                        if (_pendingIo.Count == 0 && _readyForGpu.Count == 0) _wordPool.Clear();
                        Monitor.Wait(_sync);
                    }
                    if (_shutdown) return;
                    job = _pendingIo[0];
                    _pendingIo.RemoveAt(0);
                    _activeIoId = job.Id;
                    if (_wordPool.Count > 0) scratch = _wordPool.Pop();
                }

                var payload = new ParsedPayload
                {
                    Id = job.Id,
                    Path = job.Path,
                    FileLength = job.FileLength,
                    WriteUtcTicks = job.WriteUtcTicks,
                };
                try
                {
                    var meta = PdsScene.LoadWords(job.Path, ref scratch, out int wordCount,
                                                  out var probe, out var samples);
                    payload.Meta = meta;
                    payload.Words = scratch;
                    payload.WordCount = wordCount;
                    payload.ProbePoints = probe;
                    payload.SamplePoints = samples;
                    if (meta.SplatCount > _maxLibrarySplats) _maxLibrarySplats = meta.SplatCount;
                }
                catch (Exception e)
                {
                    payload.Words = scratch;
                    payload.Error = $"{e.GetType().Name}: {e.Message}";
                }

                lock (_sync)
                {
                    _activeIoId = null;
                    if (_shutdown) return;
                    _readyForGpu.Add(payload);
                    Monitor.PulseAll(_sync);
                }
            }
        }

        void BootstrapEarlyDiscovery()
        {
            // Read-only config peek so we know libraryRoot and initial SceneId while the Unity logo is shown.
            AppConfig cfg = ReadConfigReadOnly();
            string root = Path.Combine(_persistentDataPath, cfg.LibraryRoot.Trim('/'));
            var deleted = LibrarySync.LoadDeleted(root);
            string staged = Staging.EnsureLibrary(_persistentDataPath, _apkPath, cfg.LibraryRoot, deleted);
            _stagedLibraryDir = staged;
            if (string.IsNullOrEmpty(staged) || !Directory.Exists(staged)) return;

            var seen = new HashSet<string>(StringComparer.Ordinal);
            var seenPaths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var queue = new List<QueueItem>();
            int maxSplats = 0;

            // Initial scene first so it is already parsed in RAM when Awake() runs.
            void TryAdd(string id, string modelFile)
            {
                if (string.IsNullOrEmpty(id) || seen.Contains(id)) return;
                string path = ResolveScenePath(staged, modelFile);
                if (!File.Exists(path)) return;
                string fullPath;
                try { fullPath = Path.GetFullPath(path); } catch (Exception) { fullPath = path; }
                if (!seenPaths.Add(fullPath)) return;
                seen.Add(id);
                try
                {
                    var fi = new FileInfo(path);
                    int sc = PdsScene.PeekSplatCount(path);
                    if (sc > maxSplats) maxSplats = sc;
                    queue.Add(new QueueItem
                    {
                        Id = id,
                        Path = path,
                        FileLength = fi.Length,
                        WriteUtcTicks = fi.LastWriteTimeUtc.Ticks,
                    });
                }
                catch (Exception) { }
            }

            for (int i = 0; i < cfg.Scenes.Count; i++)
                if (cfg.Scenes[i].Id == cfg.SceneId)
                    TryAdd(cfg.Scenes[i].Id, cfg.Scenes[i].Model);
            for (int i = 0; i < cfg.Scenes.Count; i++)
                TryAdd(cfg.Scenes[i].Id, cfg.Scenes[i].Model);
            foreach (var pds in Directory.GetFiles(staged, "*.pds"))
                TryAdd(Path.GetFileNameWithoutExtension(pds), Path.GetFileName(pds));

            _maxLibrarySplats = maxSplats;
            if (queue.Count == 0) return;

            lock (_sync)
            {
                if (_pendingIo.Count == 0)
                {
                    _pendingIo.AddRange(queue);
                    Monitor.PulseAll(_sync);
                }
            }
            Debug.Log($"[preload] splash-screen discovery queued {queue.Count} scene(s), maxSplats={maxSplats}");
        }

        AppConfig ReadConfigReadOnly()
        {
            try
            {
                string primary = Path.Combine(_persistentDataPath, "config.json");
                if (File.Exists(primary)) return AppConfig.Parse(File.ReadAllText(primary));
                string alt = Path.Combine(_persistentDataPath, "config-app.json");
                if (File.Exists(alt)) return AppConfig.Parse(File.ReadAllText(alt));
                string bundled = Path.Combine(_streamingAssetsPath, "config.json");
                if (File.Exists(bundled)) return AppConfig.Parse(File.ReadAllText(bundled));
            }
            catch (Exception) { }
            return AppConfig.Parse(AppConfig.ExampleJson());
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            Thread workerToJoin;
            lock (_sync)
            {
                _shutdown = true;
                _pendingIo.Clear();
                _readyForGpu.Clear();
                _wordPool.Clear();
                workerToJoin = _worker;
                _worker = null;
                Monitor.PulseAll(_sync);
            }
            if (workerToJoin != null && workerToJoin.IsAlive)
            {
                try { workerToJoin.Join(500); } catch (Exception) { }
            }
            _uploadingAsset?.Dispose();
            _uploadingAsset = null;
            foreach (var kv in _gpuCache) kv.Value.Asset?.Dispose();
            _gpuCache.Clear();
            _gpuBytesUsed = 0;
            _stagingDone.Dispose();
            if (ReferenceEquals(_shared, this)) _shared = null;
        }
    }
}
