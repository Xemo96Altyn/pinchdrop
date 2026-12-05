using System;
using System.IO;
using System.IO.Compression;
using UnityEngine;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Copies the bundled scene library out of the APK on first run.
    ///
    /// StreamingAssets cannot be read with File APIs on Android - they live inside the APK - and pushing
    /// files into /sdcard/Android/data/... from adb does not work either: those files end up owned by
    /// uid "shell" and the app's File.Exists/ReadAllBytes on them fail, which looks exactly like a
    /// missing scene. Extracting from the APK means the app writes the files itself, so ownership and
    /// permissions are always correct.
    /// </summary>
    public static class Staging
    {
        /// <summary>
        /// Returns the directory the library was actually written to. A directory created by another
        /// uid (adb push) cannot be written into on Android: FUSE checks ownership even when the posix
        /// mode says otherwise. In that case the library is written to a fresh sibling instead of
        /// failing silently.
        /// </summary>
        public static string EnsureLibrary(string libraryRoot) => EnsureLibrary(libraryRoot, null);

        /// <summary>Same, skipping ids the wearer deleted through the library server: those files must not
        /// be restored from the APK, or a deleted scene comes back on the next launch.</summary>
        public static string EnsureLibrary(string libraryRoot, System.Collections.Generic.ISet<string> skipIds)
            => EnsureLibrary(Application.persistentDataPath, Application.dataPath, libraryRoot, skipIds);

        /// <summary>
        /// Thread-safe overload that accepts paths captured on the main thread so APK extraction can
        /// run on a background worker during the Unity splash screen without touching Unity APIs.
        /// </summary>
        public static string EnsureLibrary(string persistentDataPath, string apkPath,
                                           string libraryRoot, System.Collections.Generic.ISet<string> skipIds)
        {
            string dir = Writable(Path.Combine(persistentDataPath, libraryRoot));
            if (dir == null)
            {
                string fallback = libraryRoot.Trim('/') + "-app";
                Debug.LogWarning($"Staging: '{libraryRoot}' is not writable by the app, using '{fallback}'");
                dir = Writable(Path.Combine(persistentDataPath, fallback));
            }
            if (dir == null)
            {
                Debug.LogError("Staging: no writable library directory");
                return null;
            }

            string dest = dir;

            if (string.IsNullOrEmpty(apkPath) || !File.Exists(apkPath))
            {
                Debug.LogWarning($"Staging: no APK at {apkPath}, skipping extraction");
                return dest;
            }

            int copied = 0, skipped = 0;
            try
            {
                using (var zip = ZipFile.OpenRead(apkPath))
                {
                    string prefix = "assets/" + libraryRoot.Trim('/') + "/";
                    foreach (var entry in zip.Entries)
                    {
                        if (!entry.FullName.StartsWith(prefix, StringComparison.Ordinal)) continue;
                        if (entry.FullName.EndsWith("/", StringComparison.Ordinal)) continue;

                        string name = Path.GetFileName(entry.FullName);
                        string target = Path.Combine(dest, name);

                        if (skipIds != null && skipIds.Contains(Path.GetFileNameWithoutExtension(name)))
                        {
                            if (File.Exists(target)) { try { File.Delete(target); } catch (Exception) { } }
                            skipped++;
                            continue;
                        }

                        if (File.Exists(target) && new FileInfo(target).Length == entry.Length)
                        {
                            skipped++;
                            continue;
                        }

                        // Extract to a temp file first so a killed startup or background preloader never
                        // observes a half-written .pds container.
                        string tmp = target + ".staging";
                        try { if (File.Exists(tmp)) File.Delete(tmp); } catch (Exception) { }
                        entry.ExtractToFile(tmp, true);

                        // A file pushed by adb is owned by another uid and cannot be overwritten; the
                        // directory is group-writable, so unlink it and let the app create its own.
                        if (File.Exists(target))
                        {
                            try { File.Delete(target); }
                            catch (Exception e) { Debug.LogWarning($"Staging: cannot replace {name}: {e.Message}"); }
                        }

                        File.Move(tmp, target);
                        copied++;
                        Debug.Log($"[staging] extracted {name} ({entry.Length} B)");
                    }
                }
            }
            catch (Exception e)
            {
                Debug.LogError($"Staging: extraction failed: {e}");
            }

            Debug.Log($"[staging] library ready: copied={copied} kept={skipped} dir={dest}");
            return dest;
        }

        static string Writable(string dir)
        {
            try
            {
                Directory.CreateDirectory(dir);
                string probe = Path.Combine(dir, ".writable");
                File.WriteAllText(probe, "1");
                File.Delete(probe);
                return dir;
            }
            catch (Exception e)
            {
                Debug.LogWarning($"Staging: '{dir}' not writable: {e.GetType().Name}: {e.Message}");
                return null;
            }
        }
    }
}
