using System;
using System.IO;
using System.Text;
using UnityEngine;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Mirrors Unity's log into a file inside the app's own data folder. On Quest the logcat ring
    /// buffer rolls over within seconds while the headset is busy with system chatter, so a crash
    /// or an exception on device leaves nothing to read afterwards. The file survives that and can be
    /// pulled with `adb pull /sdcard/Android/data/&lt;bundle&gt;/files/pinchdrop.log`.
    /// </summary>
    public static class DeviceLog
    {
        const int MaxBytes = 512 * 1024;

        static bool _installed;

        public static string Path => System.IO.Path.Combine(Application.persistentDataPath, "pinchdrop.log");

        public static void Install()
        {
            if (_installed) return;
            _installed = true;

            try
            {
                var info = new StringBuilder();
                info.AppendLine("--- PinchDrop session " + DateTime.UtcNow.ToString("yyyy-MM-dd HH:mm:ss") + "Z ---");
                info.AppendLine($"device={SystemInfo.deviceModel} os={SystemInfo.operatingSystem} " +
                                $"gfx={SystemInfo.graphicsDeviceName} api={SystemInfo.graphicsDeviceType} " +
                                $"apiVersion={SystemInfo.graphicsDeviceVersion}");
                info.AppendLine($"app={Application.version} unity={Application.unityVersion} " +
                                $"persistent={Application.persistentDataPath} " +
                                $"streaming={Application.streamingAssetsPath}");
                File.WriteAllText(Path, info.ToString());
            }
            catch (Exception e)
            {
                Debug.LogWarning("DeviceLog: cannot create " + Path + ": " + e.Message);
                return;
            }

            Application.logMessageReceived += OnLog;
        }

        static void OnLog(string condition, string stackTrace, LogType type)
        {
            try
            {
                var file = new FileInfo(Path);
                if (file.Exists && file.Length > MaxBytes)
                {
                    // .NET Standard 2.1 has no File.Move(src, dst, overwrite)
                    if (File.Exists(Path + ".1")) File.Delete(Path + ".1");
                    File.Move(Path, Path + ".1");
                }

                var line = new StringBuilder();
                line.Append(DateTime.UtcNow.ToString("HH:mm:ss.fff")).Append(' ')
                    .Append(type.ToString().ToUpperInvariant()).Append(' ')
                    .Append(condition).Append('\n');
                if (type == LogType.Exception || type == LogType.Error)
                    line.Append(stackTrace).Append('\n');

                File.AppendAllText(Path, line.ToString());
            }
            catch
            {
                // never let logging break the app
            }
        }
    }
}
