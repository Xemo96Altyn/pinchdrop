using UnityEngine;
using UnityEngine.UI;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Small construction kit for the archive panel: the app builds every object in code, so the
    /// layout is expressed as plain rectangles in "design units" (1200 x 780), y growing downwards.
    /// </summary>
    internal static class PanelWidgets
    {
        public static readonly Color Yellow = new Color32(0xFC, 0xEE, 0x0A, 0xFF);
        public static readonly Color Cyan   = new Color32(0x28, 0xE8, 0xFF, 0xFF);
        public static readonly Color Red    = new Color32(0xFF, 0x27, 0x40, 0xFF);
        public static readonly Color White  = new Color32(0xE9, 0xE7, 0xDC, 0xFF);
        public static readonly Color Grey   = new Color32(0x93, 0xA0, 0x9A, 0xFF);
        public static readonly Color Grey2  = new Color32(0x6D, 0x7A, 0x75, 0xFF);
        public static readonly Color Plate  = new Color32(0x07, 0x0A, 0x0C, 0xEC);

        /// <summary>Wide tracking without a custom shader: thin spaces between the characters.</summary>
        public static string Track(string s)
        {
            if (string.IsNullOrEmpty(s)) return s;
            var sb = new System.Text.StringBuilder(s.Length * 2);
            for (int i = 0; i < s.Length; i++)
            {
                sb.Append(s[i]);
                if (i < s.Length - 1) sb.Append('\u200A');
            }
            return sb.ToString();
        }

        public static RectTransform Rect(Transform parent, string name, float x, float y, float w, float h)
        {
            var go = new GameObject(name, typeof(RectTransform));
            go.layer = parent.gameObject.layer;
            var rt = (RectTransform)go.transform;
            rt.SetParent(parent, false);
            rt.anchorMin = rt.anchorMax = new Vector2(0f, 1f);
            rt.pivot = new Vector2(0f, 1f);
            rt.sizeDelta = new Vector2(w, h);
            rt.anchoredPosition = new Vector2(x, -y);
            return rt;
        }

        public static Image Panel(Transform parent, string name, float x, float y, float w, float h, Color color)
        {
            var rt = Rect(parent, name, x, y, w, h);
            var im = rt.gameObject.AddComponent<Image>();
            im.color = color;
            im.raycastTarget = false;
            return im;
        }

        /// <summary>One hairline: a thin slab of an accent colour, exact at design resolution.</summary>
        public static Image Line(Transform parent, float x, float y, float w, float h, Color color)
        {
            return Panel(parent, "line", x, y, w, h, color);
        }

        public static Text Label(Transform parent, string name, string text, int size, Color color, Font font,
                                 TextAnchor anchor, float x, float y, float w, float h)
        {
            var rt = Rect(parent, name, x, y, w, h);
            var t = rt.gameObject.AddComponent<Text>();
            t.font = font;
            t.text = text;
            t.fontSize = size;
            t.color = color;
            t.alignment = anchor;
            t.raycastTarget = false;
            t.horizontalOverflow = HorizontalWrapMode.Overflow;
            t.verticalOverflow = VerticalWrapMode.Overflow;
            t.supportRichText = false;
            return t;
        }

        public static RawImage Photo(Transform parent, string name, float x, float y, float w, float h)
        {
            var rt = Rect(parent, name, x, y, w, h);
            var ri = rt.gameObject.AddComponent<RawImage>();
            ri.raycastTarget = false;
            ri.color = Color.white;
            return ri;
        }

        /// <summary>Corner brackets: four L-shaped hairlines, the game's way of framing a tile.</summary>
        public static void Brackets(Transform parent, float x, float y, float w, float h, float len, float thick, Color c)
        {
            Line(parent, x, y, len, thick, c);
            Line(parent, x, y, thick, len, c);
            Line(parent, x + w - len, y, len, thick, c);
            Line(parent, x + w - thick, y, thick, len, c);
            Line(parent, x, y + h - thick, len, thick, c);
            Line(parent, x, y + h - len, thick, len, c);
            Line(parent, x + w - len, y + h - thick, len, thick, c);
            Line(parent, x + w - thick, y + h - len, thick, len, c);
        }

        public static Color WithAlpha(Color c, float a)
        {
            c.a = a;
            return c;
        }
    }
}
