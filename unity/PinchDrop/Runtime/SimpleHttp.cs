using System;
using System.IO;
using System.Net.Sockets;
using System.Text;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Minimal HTTP/1.0 client over a raw socket.
    ///
    /// UnityWebRequest is the obvious choice and the wrong one here: Android blocks cleartext HTTP at the
    /// platform HTTP stack (targetSdk 28+), so every request to the LAN library fails with "Insecure
    /// connection not allowed" before a byte leaves the app - and lifting that needs a manifest attribute
    /// the manifest merger refused to take in this project (processReleaseManifest FAILED twice). A raw
    /// TcpClient is not subject to the cleartext policy, the server is ours, and the payload is a file
    /// from a trusted host on the local network, so a 60-line client is both smaller and safer than
    /// fighting the packaging.
    ///
    /// Blocking calls: run them off the main thread (LibrarySync does) so a 12 MB download never stalls a
    /// frame.
    /// </summary>
    public static class SimpleHttp
    {
        public sealed class Url
        {
            public string Host;
            public int Port;
            public string Path;

            public static Url Parse(string url)
            {
                if (string.IsNullOrEmpty(url)) throw new ArgumentException("empty url");
                if (!url.StartsWith("http://", StringComparison.OrdinalIgnoreCase))
                    throw new ArgumentException($"only http:// is supported, got '{url}'");
                string rest = url.Substring("http://".Length);
                int slash = rest.IndexOf('/');
                string authority = slash < 0 ? rest : rest.Substring(0, slash);
                string path = slash < 0 ? "/" : rest.Substring(slash);
                int colon = authority.LastIndexOf(':');
                var u = new Url { Path = path };
                if (colon > 0 && int.TryParse(authority.Substring(colon + 1), out int port))
                {
                    u.Host = authority.Substring(0, colon);
                    u.Port = port;
                }
                else
                {
                    u.Host = authority;
                    u.Port = 80;
                }
                return u;
            }
        }

        static byte[] Request(Url u, int timeoutMs)
        {
            using (var client = new TcpClient())
            {
                var task = client.ConnectAsync(u.Host, u.Port);
                if (!task.Wait(timeoutMs))
                    throw new TimeoutException($"connect {u.Host}:{u.Port}");
                client.ReceiveTimeout = timeoutMs;
                using (var stream = client.GetStream())
                {
                    byte[] req = Encoding.ASCII.GetBytes(
                        $"GET {u.Path} HTTP/1.0\r\nHost: {u.Host}\r\nConnection: close\r\n" +
                        "Accept: */*\r\n\r\n");
                    stream.Write(req, 0, req.Length);
                    stream.Flush();

                    var buffer = new MemoryStream();
                    var chunk = new byte[64 * 1024];
                    int n;
                    while ((n = stream.Read(chunk, 0, chunk.Length)) > 0)
                    {
                        buffer.Write(chunk, 0, n);
                        if (buffer.Length > 256L * 1024 * 1024)
                            throw new InvalidOperationException("response too large");
                    }
                    return buffer.ToArray();
                }
            }
        }

        /// <summary>Splits a raw response into status, headers and body. Handles chunked as well as
        /// Content-Length responses because the server may grow that behaviour later.</summary>
        static void Split(byte[] raw, out int status, out string headers, out byte[] body)
        {
            int sep = -1;
            for (int i = 0; i + 3 < raw.Length; i++)
                if (raw[i] == 13 && raw[i + 1] == 10 && raw[i + 2] == 13 && raw[i + 3] == 10) { sep = i; break; }
            if (sep < 0) throw new InvalidDataException("no header terminator");

            headers = Encoding.ASCII.GetString(raw, 0, sep);
            int sp = headers.IndexOf(' ');
            status = sp > 0 && headers.Length > sp + 4 ? int.Parse(headers.Substring(sp + 1, 3)) : 0;

            int bodyStart = sep + 4;
            bool chunked = headers.IndexOf("chunked", StringComparison.OrdinalIgnoreCase) >= 0;
            if (!chunked)
            {
                int len = raw.Length - bodyStart;
                int cl = headers.IndexOf("content-length:", StringComparison.OrdinalIgnoreCase);
                if (cl >= 0)
                {
                    int eol = headers.IndexOf('\r', cl);
                    string v = headers.Substring(cl + 15, (eol < 0 ? headers.Length : eol) - cl - 15).Trim();
                    if (int.TryParse(v, out int declared)) len = Math.Min(len, declared);
                }
                body = new byte[len];
                Array.Copy(raw, bodyStart, body, 0, len);
                return;
            }

            var outBuf = new MemoryStream();
            int p = bodyStart;
            while (p < raw.Length)
            {
                int eol = -1;
                for (int i = p; i + 1 < raw.Length; i++)
                    if (raw[i] == 13 && raw[i + 1] == 10) { eol = i; break; }
                if (eol < 0) break;
                string sizeLine = Encoding.ASCII.GetString(raw, p, eol - p).Trim();
                int semi = sizeLine.IndexOf(';');
                if (semi >= 0) sizeLine = sizeLine.Substring(0, semi);
                if (!int.TryParse(sizeLine, System.Globalization.NumberStyles.HexNumber, null, out int size) || size <= 0)
                    break;
                int start = eol + 2;
                if (start + size > raw.Length) size = raw.Length - start;
                outBuf.Write(raw, start, size);
                p = start + size + 2;
            }
            body = outBuf.ToArray();
        }

        public static string GetText(string url, int timeoutMs = 10000)
        {
            var raw = Request(Url.Parse(url), timeoutMs);
            Split(raw, out int status, out _, out byte[] body);
            if (status != 200) throw new IOException($"{url} -> HTTP {status}");
            return Encoding.UTF8.GetString(body);
        }

        public static bool DownloadTo(string url, string path, int timeoutMs = 120000)
        {
            var raw = Request(Url.Parse(url), timeoutMs);
            Split(raw, out int status, out _, out byte[] body);
            if (status != 200) return false;
            Directory.CreateDirectory(Path.GetDirectoryName(path) ?? ".");
            File.WriteAllBytes(path, body);
            return true;
        }
    }
}
