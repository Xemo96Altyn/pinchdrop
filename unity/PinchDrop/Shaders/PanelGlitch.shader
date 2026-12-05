// PinchDrop for Quest - the archive panel as a flat quad in space.
// The panel is drawn into a RenderTexture by its own orthographic camera; this shader puts it on the
// quad and does the part the UI cannot: torn horizontal bands, chromatic fringing, scanlines, a soft
// dissolved border and a permanent flicker, all driven by _Time and one burst parameter.
Shader "PinchDrop/PanelGlitch"
{
    Properties
    {
        _MainTex ("Panel", 2D) = "white" {}
        _Burst ("Burst", Float) = 0
        _Seed ("Seed", Float) = 0
        _Intensity ("Intensity", Float) = 1
        _PreviewRect ("Preview Rect", Vector) = (0.641667, 0.423077, 0.965, 0.802564)
        _Dissolve ("Preview Dissolve", Float) = 0
        _DissolveDir ("Dissolve Dir", Float) = 1
        _DissolveSeed ("Dissolve Seed", Float) = 0
    }
    SubShader
    {
        Tags { "Queue" = "Transparent+10" "RenderType" = "Transparent" "IgnoreProjector" = "True" }
        Blend SrcAlpha OneMinusSrcAlpha
        ZWrite Off
        ZTest Always
        Cull Off

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            struct appdata { float4 vertex : POSITION; float2 uv : TEXCOORD0; };
            struct v2f { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };

            sampler2D _MainTex;
            float4 _MainTex_TexelSize;
            float _Burst, _Seed, _Intensity;
            float4 _PreviewRect;
            float _Dissolve, _DissolveDir, _DissolveSeed;

            v2f vert (appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.uv;
                return o;
            }

            float hash(float2 p)
            {
                return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453);
            }

            // Low-multiplier hash shared with SceneArchivePanel.cs so shader byte blocks and
            // 3D particles detach in exact lockstep across CPU and mobile GPU float precision.
            float byteHash(float a, float b)
            {
                return frac(sin(a * 1.37 + b * 2.91) * 19.73);
            }

            fixed4 frag (v2f i) : SV_Target
            {
                float t = _Time.y;
                float2 uv = i.uv;

                // 64 rows: a row is either still or torn sideways for a few frames
                float band = floor(uv.y * 64.0);
                float frame = floor(t * 12.0);
                float n = hash(float2(band, frame + _Seed));

                // the quiet tear (about one row in forty) and the loud one on a burst
                float quiet = step(0.975, hash(float2(band, frame * 1.7 + _Seed)));
                float torn = max(quiet * 0.6, step(0.72, n) * _Burst);
                float shift = (n - 0.5) * (0.004 * quiet + 0.030 * _Burst) * torn;

                // a slow vertical wobble so the plate is never perfectly still
                shift += sin(t * 0.9 + band * 0.4) * 0.0004 * _Intensity;

                float2 suv = uv;
                suv.x += shift;

                // chromatic split grows with the tear
                float ca = (0.0007 + 0.0022 * torn) * _Intensity;

                // On-screen photo byte-disintegration inside the preview frame when pinching.
                bool inPreview = _Dissolve > 0.001 &&
                                 uv.x >= _PreviewRect.x && uv.x <= _PreviewRect.z &&
                                 uv.y >= _PreviewRect.y && uv.y <= _PreviewRect.w;
                float pDelta = -1.0;
                float pBlkN = 0.0;
                float pFx = 0.0;
                float pFy = 0.0;
                float pPu = 0.0;
                float pPv = 0.0;
                if (inPreview)
                {
                    pPu = saturate((uv.x - _PreviewRect.x) / max(1e-4, _PreviewRect.z - _PreviewRect.x));
                    pPv = saturate((_PreviewRect.w - uv.y) / max(1e-4, _PreviewRect.w - _PreviewRect.y));
                    float bx = floor(min(pPu, 0.9999) * 30.0);
                    float by = floor(min(pPv, 0.9999) * 22.0);
                    pFx = frac(pPu * 30.0);
                    pFy = frac(pPv * 22.0);
                    float sweep = _DissolveDir > 0.0 ? (1.0 - (bx + 0.5) / 30.0) : ((bx + 0.5) / 30.0);
                    float rowN = byteHash(by, _DissolveSeed);
                    pBlkN = byteHash(bx + _DissolveSeed * 0.7, by + 7.13);
                    float thresh = saturate(sweep * 0.54 + rowN * 0.24 + pBlkN * 0.22) * 0.82;
                    pDelta = _Dissolve - thresh;

                    if (pDelta > -0.16 && pDelta < 0.09)
                    {
                        float crack = saturate((pDelta + 0.16) / 0.16);
                        float glitchTick = floor(t * 24.0);
                        float jitter = (byteHash(by + glitchTick * 0.31, bx + _DissolveSeed) - 0.5) * 2.0;
                        float byteShift = ((pBlkN - 0.5) * 0.014 + jitter * 0.006) * crack * crack;
                        suv.x = clamp(suv.x + byteShift, _PreviewRect.x, _PreviewRect.z);
                        ca += 0.0045 * crack;
                    }
                }

                fixed4 c;
                c.r = tex2D(_MainTex, suv + float2(ca, 0)).r;
                c.g = tex2D(_MainTex, suv).g;
                c.b = tex2D(_MainTex, suv - float2(ca, 0)).b;
                c.a = tex2D(_MainTex, suv).a;

                if (inPreview)
                {
                    float bEdge = saturate(max(step(0.84, pFx), step(0.84, pFy)) +
                                           max(step(pFx, 0.10), step(pFy, 0.10)));
                    float subGrid = saturate(step(0.86, frac(pPu * 60.0)) + step(0.86, frac(pPv * 44.0)));
                    fixed3 cyan = fixed3(0.157, 0.910, 1.0);
                    fixed3 yellow = fixed3(0.988, 0.933, 0.039);
                    fixed3 red = fixed3(1.0, 0.153, 0.251);
                    fixed3 neon = pBlkN > 0.62 ? yellow : (pBlkN < 0.12 ? red : cyan);

                    if (pDelta >= 0.08)
                    {
                        // Byte block has detached: dark cyberdeck buffer slot with faint matrix ticks.
                        float dotGrid = step(0.82, frac(pPu * 15.0)) * step(0.82, frac(pPv * 11.0));
                        float scanLine = step(0.90, frac(pPv * 22.0 + t * 0.45));
                        c.rgb = fixed3(0.024, 0.036, 0.046)
                              + cyan * dotGrid * 0.22
                              + fixed3(0.06, 0.18, 0.22) * scanLine * 0.18;
                        c.a = max(c.a, 0.92);
                    }
                    else if (pDelta > 0.0)
                    {
                        // Active detachment flash handing off straight into 3D byte particles.
                        float u = saturate(pDelta / 0.08);
                        fixed3 slot = fixed3(0.024, 0.036, 0.046) + cyan * bEdge * 0.22;
                        fixed3 flash = neon * (1.25 - 0.9 * u);
                        c.rgb = lerp(saturate(c.rgb + flash), slot, smoothstep(0.0, 1.0, u));
                        c.a = max(c.a, 0.94);
                    }
                    else if (pDelta > -0.16)
                    {
                        // Fracturing right on the screen into glowing digital pixel-bytes.
                        float crack = saturate((pDelta + 0.16) / 0.16);
                        c.rgb = lerp(c.rgb, neon, saturate(bEdge * 0.65 + subGrid * 0.35) * crack);
                        c.rgb += neon * crack * crack * 0.38;
                    }
                    else
                    {
                        // Faint cyber-scan shimmer ahead of the breakdown front.
                        float pre = saturate((pDelta + 0.30) / 0.14);
                        c.rgb += cyan * subGrid * pre * 0.14;
                    }
                }

                // scanlines, faint
                float scan = 0.93 + 0.07 * sin(uv.y * 1300.0);
                c.rgb *= scan;

                // the seam of a torn row: a short dim dash, never a lit bar across the copy
                float seam = step(0.9975, frac(uv.y * 64.0)) * torn;
                float dash = step(0.35, hash(float2(floor(uv.x * 3.0), frame)));
                c.rgb += fixed3(0.98, 0.93, 0.04) * seam * dash * 0.20;

                // slow scan sweep across the plate
                float sweep = saturate(1.0 - abs(frac(uv.y + t * 0.11) - 0.5) * 8.0);
                c.rgb += fixed3(0.20, 0.55, 0.65) * sweep * 0.05;

                // vignette + a border that dissolves instead of ending in a rectangle
                float2 d = abs(uv - 0.5);
                float vig = smoothstep(0.54, 0.33, max(d.x, d.y));
                c.rgb *= lerp(1.0, vig, 0.45);
                float edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
                c.a *= smoothstep(0.0, 0.012, edge);

                // flicker
                c.rgb *= 0.95 + 0.05 * sin(t * 21.0 + _Seed);

                return c * _Intensity;
            }
            ENDCG
        }
    }
    Fallback Off
}
