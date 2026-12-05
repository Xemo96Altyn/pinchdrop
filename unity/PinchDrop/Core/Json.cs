using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace PinchDrop.Core
{
    /// <summary>
    /// Tiny dependency-free JSON reader. Unity has no System.Text.Json and the core must also
    /// compile as a plain .NET library for tests, so this avoids package dependencies entirely.
    /// Objects become Dictionary&lt;string, object&gt;, arrays List&lt;object&gt;, numbers double.
    /// </summary>
    public static class Json
    {
        public static object Parse(string text)
        {
            int i = 0;
            object v = ParseValue(text, ref i);
            SkipWs(text, ref i);
            if (i != text.Length) throw new FormatException($"trailing data at {i}");
            return v;
        }

        static void SkipWs(string s, ref int i)
        {
            while (i < s.Length && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) i++;
        }

        static object ParseValue(string s, ref int i)
        {
            SkipWs(s, ref i);
            if (i >= s.Length) throw new FormatException("unexpected end of JSON");
            char c = s[i];
            if (c == '{') return ParseObject(s, ref i);
            if (c == '[') return ParseArray(s, ref i);
            if (c == '"') return ParseString(s, ref i);
            if (c == 't' && string.CompareOrdinal(s, i, "true", 0, 4) == 0) { i += 4; return true; }
            if (c == 'f' && string.CompareOrdinal(s, i, "false", 0, 5) == 0) { i += 5; return false; }
            if (c == 'n' && string.CompareOrdinal(s, i, "null", 0, 4) == 0) { i += 4; return null; }
            return ParseNumber(s, ref i);
        }

        static Dictionary<string, object> ParseObject(string s, ref int i)
        {
            var d = new Dictionary<string, object>(StringComparer.Ordinal);
            i++; // {
            SkipWs(s, ref i);
            if (i < s.Length && s[i] == '}') { i++; return d; }
            while (true)
            {
                SkipWs(s, ref i);
                string k = ParseString(s, ref i);
                SkipWs(s, ref i);
                if (i >= s.Length || s[i] != ':') throw new FormatException($"expected ':' at {i}");
                i++;
                d[k] = ParseValue(s, ref i);
                SkipWs(s, ref i);
                if (i < s.Length && s[i] == ',') { i++; continue; }
                if (i < s.Length && s[i] == '}') { i++; return d; }
                throw new FormatException($"expected ',' or '}}' at {i}");
            }
        }

        static List<object> ParseArray(string s, ref int i)
        {
            var a = new List<object>();
            i++; // [
            SkipWs(s, ref i);
            if (i < s.Length && s[i] == ']') { i++; return a; }
            while (true)
            {
                a.Add(ParseValue(s, ref i));
                SkipWs(s, ref i);
                if (i < s.Length && s[i] == ',') { i++; continue; }
                if (i < s.Length && s[i] == ']') { i++; return a; }
                throw new FormatException($"expected ',' or ']' at {i}");
            }
        }

        static string ParseString(string s, ref int i)
        {
            if (s[i] != '"') throw new FormatException($"expected string at {i}");
            i++;
            var sb = new StringBuilder();
            while (i < s.Length)
            {
                char c = s[i++];
                if (c == '"') return sb.ToString();
                if (c != '\\') { sb.Append(c); continue; }
                if (i >= s.Length) break;
                char e = s[i++];
                switch (e)
                {
                    case 'n': sb.Append('\n'); break;
                    case 't': sb.Append('\t'); break;
                    case 'r': sb.Append('\r'); break;
                    case 'b': sb.Append('\b'); break;
                    case 'f': sb.Append('\f'); break;
                    case '/': sb.Append('/'); break;
                    case '\\': sb.Append('\\'); break;
                    case '"': sb.Append('"'); break;
                    case 'u':
                        sb.Append((char)int.Parse(s.Substring(i, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture));
                        i += 4;
                        break;
                    default: sb.Append(e); break;
                }
            }
            throw new FormatException("unterminated string");
        }

        static double ParseNumber(string s, ref int i)
        {
            int start = i;
            while (i < s.Length && "+-0123456789.eE".IndexOf(s[i]) >= 0) i++;
            if (i == start) throw new FormatException($"expected value at {start}");
            return double.Parse(s.Substring(start, i - start), CultureInfo.InvariantCulture);
        }

        // ---- typed access helpers -------------------------------------------------

        public static Dictionary<string, object> AsObject(object o) =>
            o as Dictionary<string, object> ?? throw new FormatException("expected object");

        public static List<object> AsArray(object o) =>
            o as List<object> ?? throw new FormatException("expected array");

        public static float GetFloat(Dictionary<string, object> o, string key, float fallback)
        {
            if (o == null || !o.TryGetValue(key, out var v) || v == null) return fallback;
            return v is double d ? (float)d : v is string s && float.TryParse(s, NumberStyles.Float,
                CultureInfo.InvariantCulture, out var f) ? f : fallback;
        }

        public static int GetInt(Dictionary<string, object> o, string key, int fallback) =>
            (int)GetFloat(o, key, fallback);

        public static bool GetBool(Dictionary<string, object> o, string key, bool fallback)
        {
            if (o == null || !o.TryGetValue(key, out var v) || v == null) return fallback;
            return v is bool b ? b : fallback;
        }

        public static string GetString(Dictionary<string, object> o, string key, string fallback)
        {
            if (o == null || !o.TryGetValue(key, out var v) || v == null) return fallback;
            return v as string ?? fallback;
        }

        public static List<object> GetArray(Dictionary<string, object> o, string key)
        {
            if (o != null && o.TryGetValue(key, out var v) && v is List<object> a) return a;
            return new List<object>();
        }

        public static Vec3 GetVec3(Dictionary<string, object> o, string key, Vec3 fallback)
        {
            var a = GetArray(o, key);
            if (a.Count < 3) return fallback;
            return new Vec3((float)(double)a[0], (float)(double)a[1], (float)(double)a[2]);
        }
    }
}
