using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using PinchDrop.Core;
using UnityEngine;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Keeps the headset's scene library in step with a library server on the LAN.
    ///
    /// The channel matters: files pushed into /sdcard/Android/data/&lt;pkg&gt;/files/ belong to uid shell
    /// and the app cannot read them, so the app has to pull. Each poll asks the server for its manifest,
    /// downloads scenes it does not have (or whose size changed), deletes scenes that were downloaded here
    /// and have since been removed on the server, and reports whether anything changed so the app can
    /// rebuild its scene list without a restart or a new APK.
    ///
    /// Transfers run on a worker thread over SimpleHttp (a raw socket): UnityWebRequest is blocked by
    /// Android's cleartext policy for a plain http:// LAN server, and lifting that would need a manifest
    /// attribute this project's build refuses to merge. The callback is raised on the main thread.
    ///
    /// Local files are named &lt;id&gt;.pds / &lt;id&gt;.jpg / &lt;id&gt;.json, exactly what the scene loader
    /// already uses, so a downloaded scene is indistinguishable from a shipped one. The ids this app
    /// downloaded are recorded in library.remote.json: only those may be deleted here, so removing a
    /// scene on the server can never wipe a built-in one.
    /// </summary>
    public sealed class LibrarySync
    {
        const string RemoteBook = "library.remote.json";
        /// <summary>Ids the wearer deleted through the server. The APK still contains them, so without this
        /// tombstone staging would extract them again on the next launch and they would reappear.</summary>
        const string DeletedBook = "library.deleted.json";

        readonly string _baseUrl;
        readonly string _dir;
        readonly float _interval;
        readonly object _lock = new object();

        float _nextAt;
        Thread _worker;
        volatile bool _changed;
        volatile bool _done;
        string _lastError;

        public int Downloaded { get; private set; }
        public int Removed { get; private set; }

        public LibrarySync(string baseUrl, string dir, float intervalSeconds)
        {
            _baseUrl = (baseUrl ?? "").TrimEnd('/');
            _dir = dir;
            _interval = Mathf.Max(1f, intervalSeconds);
        }

        /// <summary>Ids deleted through the server, readable before the first poll (staging needs it).</summary>
        public static HashSet<string> LoadDeleted(string dir)
        {
            var set = new HashSet<string>();
            var path = Path.Combine(dir, DeletedBook);
            if (!File.Exists(path)) return set;
            try
            {
                foreach (var raw in Json.AsArray(Json.Parse(File.ReadAllText(path))))
                    if (raw is string s) set.Add(s);
            }
            catch (Exception)
            {
            }
            return set;
        }

        static void SaveDeleted(string dir, HashSet<string> ids)
        {
            try
            {
                var items = new List<object>();
                foreach (var id in ids) items.Add(id);
                File.WriteAllText(Path.Combine(dir, DeletedBook), Serialize(items));
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[lib] deleted book: {e.Message}");
            }
        }

        public bool Enabled => !string.IsNullOrEmpty(_baseUrl) && Directory.Exists(_dir);

        /// <summary>Starts a poll when due and raises <paramref name="onChanged"/> on the main thread
        /// when the library differs. Never blocks: the work happens on a background thread.</summary>
        public void Tick(Action onChanged)
        {
            bool finished = _done;
            if (finished)
            {
                bool changed = _changed;
                _done = false;
                _changed = false;
                if (changed)
                {
                    Debug.Log($"[lib] sync done: downloaded={Downloaded} removed={Removed}");
                    onChanged?.Invoke();
                }
            }

            if (!Enabled || Time.unscaledTime < _nextAt) return;
            if (_worker != null && _worker.IsAlive) return;
            _nextAt = Time.unscaledTime + _interval;
            _worker = new Thread(PollWork) { IsBackground = true, Name = "LibrarySync" };
            _worker.Start();
        }

        void PollWork()
        {
            try
            {
                string manifest = SimpleHttp.GetText(_baseUrl + "/api/scenes", 10000);
                _lastError = null;
                var root = Json.AsObject(Json.Parse(manifest));
                var items = Json.GetArray(root, "scenes");

                var remote = new Dictionary<string, Dictionary<string, object>>();
                foreach (var raw in items)
                {
                    var o = Json.AsObject(raw);
                    string id = Json.GetString(o, "id", "");
                    if (!string.IsNullOrEmpty(id)) remote[id] = o;
                }

                bool changed = false;

                foreach (var kv in remote)
                {
                    string id = kv.Key;
                    var o = kv.Value;
                    string local = Path.Combine(_dir, id + ".pds");
                    long size = (long)Json.GetFloat(o, "size", 0f);
                    bool missing = !File.Exists(local);
                    bool stale = !missing && Math.Abs(new FileInfo(local).Length - size) > 64;
                    if (!missing && !stale) continue;

                    Debug.Log($"[lib] fetching {id} ({(missing ? "new" : "changed")}, {size / 1048576f:0.0} MB)");
                    if (!SimpleHttp.DownloadTo(_baseUrl + "/files/" + id + ".pds", local)) continue;
                    string photo = Json.GetString(o, "photo", "");
                    if (!string.IsNullOrEmpty(photo))
                        SimpleHttp.DownloadTo(_baseUrl + "/files/" + photo, Path.Combine(_dir, id + ".jpg"));
                    WriteSidecar(id, o);
                    Downloaded++;
                    changed = true;
                }

                // Deletion eligibility comes from the sidecar marker the download writes
                // ("origin": "library"), not from a book of ids: a shipped scene's sidecar has no such
                // marker, so deleting it on the server can never remove it from the headset. An id list
                // was the first attempt and it silently recorded every remote id, which would have made
                // a server-side delete wipe bundled scenes.
                foreach (var side in Directory.GetFiles(_dir, "*.json"))
                {
                    var name = Path.GetFileNameWithoutExtension(side);
                    if (name == "library.remote" || remote.ContainsKey(name)) continue;
                    if (!IsLibraryScene(side)) continue;
                    bool any = false;
                    foreach (var ext in new[] { ".pds", ".jpg", ".json" })
                    {
                        string p = Path.Combine(_dir, name + ext);
                        if (File.Exists(p)) { File.Delete(p); any = true; }
                    }
                    if (any)
                    {
                        Debug.Log($"[lib] removed {name} (deleted on the server)");
                        Removed++;
                        changed = true;
                    }
                }

                // Anything the server no longer lists is gone for this headset too - including a bundled
                // scene the wearer deleted in the web UI. Guarded by a non-empty manifest: an empty or
                // unreachable library must never wipe the local set.
                if (remote.Count > 0)
                {
                    var deleted = LoadDeleted(_dir);
                    // Scan the payloads, not the sidecars: a scene extracted from the APK has no sidecar,
                    // so a sidecar-anchored scan left exactly those files behind forever.
                    foreach (var pds in Directory.GetFiles(_dir, "*.pds"))
                    {
                        string name = Path.GetFileNameWithoutExtension(pds);
                        if (remote.ContainsKey(name)) continue;
                        bool any = false;
                        foreach (var ext in new[] { ".pds", ".jpg", ".json" })
                        {
                            string p = Path.Combine(_dir, name + ext);
                            if (File.Exists(p)) { File.Delete(p); any = true; }
                        }
                        if (any)
                        {
                            deleted.Add(name);
                            Debug.Log($"[lib] removed {name} (no longer in the library)");
                            Removed++;
                            changed = true;
                        }
                    }
                    // A scene that is back in the library is no longer deleted: drop its tombstone.
                    int before = deleted.Count;
                    deleted.RemoveWhere(id => remote.ContainsKey(id));
                    if (deleted.Count != before || changed) SaveDeleted(_dir, deleted);
                }

                if (changed)
                {
                    lock (_lock) { }
                    _changed = true;
                }
            }
            catch (Exception e)
            {
                // A server that is off must not spam: log the same failure once.
                string msg = e.Message;
                if (msg != _lastError)
                {
                    _lastError = msg;
                    Debug.LogWarning($"[lib] {_baseUrl}: {msg}");
                }
            }
            finally
            {
                _done = true;
            }
        }

        /// <summary>The server's per-scene metadata, in the shape the loader reads from a sidecar.</summary>
        void WriteSidecar(string id, Dictionary<string, object> o)
        {
            var meta = new Dictionary<string, object>();
            if (o.TryGetValue("meta", out var raw) && raw is Dictionary<string, object> m) meta = m;
            meta["id"] = id;
            meta["origin"] = "library";    // marks a downloaded scene: only these may be deleted here
            if (!meta.ContainsKey("title")) meta["title"] = Json.GetString(o, "title", id);
            if (!meta.ContainsKey("photo")) meta["photo"] = id + ".jpg";
            try
            {
                File.WriteAllText(Path.Combine(_dir, id + ".json"), Serialize(meta));
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[lib] sidecar {id}: {e.Message}");
            }
        }

        /// <summary>Minimal JSON writer for the book and sidecars: objects, arrays, strings, numbers,
        /// bools - everything this metadata contains.</summary>
        static string Serialize(object o)
        {
            switch (o)
            {
                case null: return "null";
                case string s: return "\"" + s.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";
                case bool b: return b ? "true" : "false";
                case IDictionary<string, object> d:
                {
                    var sb = new System.Text.StringBuilder("{");
                    bool first = true;
                    foreach (var kv in d)
                    {
                        if (!first) sb.Append(',');
                        first = false;
                        sb.Append(Serialize(kv.Key)).Append(':').Append(Serialize(kv.Value));
                    }
                    return sb.Append('}').ToString();
                }
                case System.Collections.IEnumerable e:
                {
                    var sb = new System.Text.StringBuilder("[");
                    bool first = true;
                    foreach (var item in e)
                    {
                        if (!first) sb.Append(',');
                        first = false;
                        sb.Append(Serialize(item));
                    }
                    return sb.Append(']').ToString();
                }
                case float f: return f.ToString("0.####", System.Globalization.CultureInfo.InvariantCulture);
                case double dbl: return dbl.ToString("0.####", System.Globalization.CultureInfo.InvariantCulture);
                default: return Convert.ToString(o, System.Globalization.CultureInfo.InvariantCulture);
            }
        }

        /// <summary>
        /// True when this scene was downloaded from the library server rather than extracted from the APK.
        /// Two shapes have to be recognised: the current sidecar (origin=library) and the one 5.38 wrote
        /// before the marker existed. The shipped sidecars are generated by pdsbuild and carry
        /// "format"/"version"; the server writes title/photo/revealScale and no format key, so
        /// "revealScale present, format absent" separates them without a bookkeeping file that a restart
        /// or an older build could corrupt.
        /// </summary>
        static bool IsLibraryScene(string sidecar)
        {
            try
            {
                var o = Json.AsObject(Json.Parse(File.ReadAllText(sidecar)));
                if (Json.GetString(o, "origin", "") == "library") return true;
                return o.ContainsKey("revealScale") && !o.ContainsKey("format");
            }
            catch (Exception)
            {
                return false;
            }
        }

        List<string> LoadBook()
        {
            var path = Path.Combine(_dir, RemoteBook);
            var list = new List<string>();
            if (!File.Exists(path)) return list;
            try
            {
                foreach (var raw in Json.AsArray(Json.Parse(File.ReadAllText(path))))
                    if (raw is string s) list.Add(s);
            }
            catch (Exception)
            {
                // A corrupt book only means "we forget which scenes we may delete".
            }
            return list;
        }

        void SaveBook(List<string> ids)
        {
            try
            {
                var items = new List<object>();
                foreach (var id in ids) items.Add(id);
                File.WriteAllText(Path.Combine(_dir, RemoteBook), Serialize(items));
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[lib] book: {e.Message}");
            }
        }
    }
}
