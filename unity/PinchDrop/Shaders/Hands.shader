// PinchDrop holographic cyber-hands:
//   Pass 0: Depth prepass so 3D finger/palm facets cleanly self-occlude and floating rings wrap around joints.
//   Pass 1: Faceted obsidian-glass cyber-shell with Fresnel neon rim, hand-axis micro-scanlines, bio-signal wave,
//           pinch charge warming, and restrained ambient micro-glitch shimmer.
//   Pass 2: Analytically anti-aliased neon vector traces, joint collars, wrist telemetry cuff, palm reticle,
//           and live thumb-index pinch bridge.
Shader "PinchDrop/Hands"
{
    SubShader
    {
        Tags { "Queue" = "Overlay" "RenderType" = "Transparent" "IgnoreProjector" = "True" }

        // ---------------------------------------------------------------- 0: depth prepass for 3D hull
        Pass
        {
            Name "DepthOnly"
            ColorMask 0
            ZWrite On
            ZTest LEqual
            Cull Back

            CGPROGRAM
            #pragma vertex vertDepth
            #pragma fragment fragDepth
            #include "UnityCG.cginc"

            struct appdata
            {
                float4 vertex : POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            v2f vertDepth(appdata v)
            {
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex);
                return o;
            }

            fixed4 fragDepth(v2f i) : SV_Target
            {
                return 0;
            }
            ENDCG
        }

        // ---------------------------------------------------------------- 1: faceted holographic cyber-shell
        Pass
        {
            Name "HoloShell"
            Blend One OneMinusSrcAlpha, One OneMinusSrcAlpha
            ZWrite Off
            ZTest LEqual
            Cull Back

            CGPROGRAM
            #pragma vertex vertShell
            #pragma fragment fragShell
            #include "UnityCG.cginc"

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                float4 color  : COLOR;
                float4 uv     : TEXCOORD0; // x=wrist->tip, y=partKind(0 plate,0.5 joint,1 tip), z=pinchCharge, w=segId
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float4 pos         : SV_POSITION;
                float3 worldPos    : TEXCOORD0;
                float3 worldNormal : TEXCOORD1;
                float4 col         : COLOR;
                float4 uv          : TEXCOORD2;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            float handHash(float2 p)
            {
                return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453);
            }

            v2f vertShell(appdata v)
            {
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);

                o.pos = UnityObjectToClipPos(v.vertex);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                o.worldNormal = UnityObjectToWorldNormal(v.normal);
                o.col = v.color;
                o.uv = v.uv;
                return o;
            }

            fixed4 fragShell(v2f i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);

                float3 N = normalize(i.worldNormal + float3(0, 1e-5, 0));
                float3 viewVec = UnityWorldSpaceViewDir(i.worldPos);
                float3 V = viewVec * rsqrt(max(1e-8, dot(viewVec, viewVec)));
                float ndv = saturate(abs(dot(N, V)));

                float axisT = i.uv.x;
                float kind  = i.uv.y;
                float pinch = saturate(i.uv.z);
                float segId = i.uv.w;

                float t = fmod(_Time.y, 4096.0);

                // Crisp Fresnel hologram rim around every beveled facet and silhouette.
                float fresnel  = pow(1.0 - ndv, 2.05);
                float rimTight = pow(1.0 - ndv, 4.4);

                // Architectural facet catch-light so planar bevels read crisply in 3D stereo.
                float3 lightDir = normalize(float3(0.32, 0.86, 0.39));
                float facet = 0.50 + 0.50 * saturate(dot(N, lightDir) * 0.65 + 0.35);

                // Hand-local CRT micro-scanlines + calm periodic wrist-to-tip telemetry sweep.
                float scan = 0.87 + 0.13 * sin(axisT * 185.0 - t * 5.2);
                float waveCycle = frac(t * 0.27);
                float waveDy = (axisT - waveCycle * 1.15) / 0.085;
                float wave = exp(-(waveDy * waveDy)) * step(waveCycle, 0.86);

                // Restrained ambient single-segment phase shimmer matching the archive aesthetic.
                float gTick = fmod(floor(t * 6.5), 1024.0);
                float gRand = handHash(float2(segId, gTick));
                float glitch = step(0.985, gRand) * 0.32;

                float3 yellow = float3(0.988, 0.933, 0.039);
                float3 hot    = float3(0.92, 0.98, 1.0);

                // Part accent shifts smoothly from cyan toward cyber-yellow when pinch energizes.
                float3 accent = lerp(i.col.rgb, yellow, pinch * 0.82);

                // Smoked obsidian-glass inner plate matching PanelWidgets.Plate (#070A0C).
                float3 obsidian = float3(0.018, 0.052, 0.072) * facet;
                float isJoint = smoothstep(0.25, 0.55, kind) * (1.0 - smoothstep(0.65, 0.90, kind));
                float isTip   = smoothstep(0.75, 0.98, kind);

                float3 coreCol = lerp(obsidian, accent * (0.28 + 0.22 * facet), isJoint * 0.55 + isTip * 0.72);
                coreCol *= scan;

                float baseAlpha = lerp(0.36, 0.54, isJoint * 0.5 + isTip * 0.85) * i.col.a;
                baseAlpha = saturate(baseAlpha + fresnel * 0.34);

                // Luminous holographic edge, bio-wave sheen, and tip/pinch energy.
                float glowAmt = fresnel * 0.68
                              + rimTight * 0.58
                              + wave * (0.22 + 0.26 * fresnel)
                              + isJoint * (0.24 + 0.25 * fresnel)
                              + isTip * (0.48 + 0.38 * pinch)
                              + pinch * (0.22 + 0.32 * fresnel)
                              + glitch;

                float3 glowCol = lerp(accent, hot, saturate(rimTight * 0.55 + isTip * 0.25 + glitch));
                if (glitch > 0.01 && gRand > 0.993)
                    glowCol = yellow;

                float3 outRgb = coreCol * baseAlpha + glowCol * glowAmt * scan * 0.72;
                float outAlpha = saturate(baseAlpha + glowAmt * 0.36);
                return float4(outRgb, outAlpha);
            }
            ENDCG
        }

        // ---------------------------------------------------------------- 2: anti-aliased neon vectors & telemetry
        Pass
        {
            Name "HoloWire"
            Blend One OneMinusSrcAlpha, One OneMinusSrcAlpha
            ZWrite Off
            ZTest LEqual
            Offset -2, -2
            Cull Off

            CGPROGRAM
            #pragma vertex vertWire
            #pragma fragment fragWire
            #include "UnityCG.cginc"

            struct appdata
            {
                float4 vertex : POSITION;
                float4 color  : COLOR;
                float4 uv     : TEXCOORD0; // x=-1..1 across ribbon, y=along, z=glowBoost, w=segId
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float4 col : COLOR;
                float4 uv  : TEXCOORD0;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            v2f vertWire(appdata v)
            {
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex);
                o.col = v.color;
                o.uv = v.uv;
                return o;
            }

            fixed4 fragWire(v2f i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);

                // Analytical anti-aliased filament core + soft neon halo (crisp even with MSAA off).
                float d = abs(i.uv.x);
                float halo = smoothstep(1.0, 0.16, d);
                if (halo <= 0.002) discard;
                float core = smoothstep(0.56, 0.04, d);

                float t = fmod(_Time.y, 4096.0);
                float pulse = 0.90 + 0.10 * sin(i.uv.y * 22.0 - t * 4.5 + i.uv.w * 1.7);
                float boost = saturate(i.uv.z);

                float3 rgb = lerp(i.col.rgb, float3(0.95, 0.99, 1.0), core * (0.28 + 0.34 * boost));
                float intensity = halo * i.col.a * pulse * (0.72 + 0.58 * core + 0.28 * boost);
                float alpha = saturate(halo * i.col.a * (0.68 + 0.28 * core));
                return float4(rgb * intensity, alpha);
            }
            ENDCG
        }
    }
    Fallback Off
}
