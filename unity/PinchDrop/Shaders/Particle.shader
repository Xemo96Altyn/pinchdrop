// PinchDrop for Quest - photo-dot particles (pass 0) and the peeling photo quad (pass 1).
// Simplified from Vision/App/Glow.metal: the soft 2D falloff and premultiplied blending are kept,
// the per-dot "photo fidelity" branch is dropped.
Shader "PinchDrop/Particle"
{
    SubShader
    {
        Tags { "Queue" = "Transparent+5" "RenderType" = "Transparent" "IgnoreProjector" = "True" }
        Blend One OneMinusSrcAlpha, One OneMinusSrcAlpha
        ZWrite Off
        ZTest Always
        Cull Off

        // ---------------------------------------------------------------- 0: glow dots
        Pass
        {
            HLSLPROGRAM
            #pragma vertex vertGlow
            #pragma fragment fragGlow
            #pragma target 4.5
            #include "UnityCG.cginc"

            struct Glow
            {
                float3 center;
                float radius;     // metres
                float4 color;     // rgb 0..1, a = opacity
                float softness;
                float lift;
            };

            StructuredBuffer<Glow> _Glows;
            uint _GlowCount;

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 local : TEXCOORD0;
                float4 color : TEXCOORD1;
                float2 params : TEXCOORD2;   // x = softness, y = lift
                UNITY_VERTEX_OUTPUT_STEREO
            };

            v2f vertGlow(uint vid : SV_VertexID, uint iid : SV_InstanceID)
            {
                static const float2 corners[6] = {
                    float2(-1, -1), float2(1, -1), float2(-1, 1),
                    float2(-1, 1), float2(1, -1), float2(1, 1)
                };
                v2f o;
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);

                Glow g = _Glows[min(iid, _GlowCount - 1)];
                float2 c = corners[vid];
                // Billboard in world space using the eye's right/up, so both eyes agree.
                float3 right = UNITY_MATRIX_V[0].xyz;
                float3 up = UNITY_MATRIX_V[1].xyz;
                float3 world = g.center + right * (c.x * g.radius * 1.6) + up * (c.y * g.radius * 1.6);
                o.pos = UnityWorldToClipPos(world);
                o.local = c;
                o.color = g.color;
                o.params = float2(g.softness, g.lift);
                return o;
            }

            float4 fragGlow(v2f i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                // Negative softness selects the crisp digital byte/voxel shape used for photo
                // disintegration and cyberdeck purge sparks; positive values stay soft Gaussian dots.
                float byteMode = saturate(-i.params.x);
                float a;
                float3 rgb = i.color.rgb;
                if (byteMode > 0.001)
                {
                    float2 p = abs(i.local);
                    float box = max(p.x, p.y);
                    if (box > 1.0) discard;
                    float tile = 1.0 - smoothstep(0.54, 0.72, box);
                    float rim = smoothstep(0.42, 0.58, box) * (1.0 - smoothstep(0.58, 0.80, box));
                    float halo = exp(-2.4 * dot(p, p)) * 0.30;
                    float squareA = saturate(tile + rim * 0.45 + halo);

                    float r2 = dot(i.local, i.local);
                    float softA = min(1.0, exp(-1.87 * r2 * 4.0) + exp(-0.61 * r2 * 4.0) * 0.14);
                    a = i.color.a * lerp(softA, squareA, byteMode);
                    if (a < 0.002) discard;

                    float3 rimGlow = rim * byteMode * saturate(i.params.y) * float3(0.16, 0.55, 0.65);
                    rgb = saturate(rgb * (1.0 + 0.35 * i.params.y) + rimGlow);
                }
                else
                {
                    float r2 = dot(i.local, i.local);
                    if (r2 > 1.0) discard;
                    float core = exp(-1.87 * r2 * 4.0);
                    float mist = exp(-0.61 * r2 * 4.0) * (0.28 * i.params.x);
                    a = i.color.a * min(1.0, core + mist);
                    if (a < 0.002) discard;
                    rgb = saturate(rgb * (1.0 + 0.35 * i.params.y));
                }
                return float4(rgb * a, a);
            }
            ENDHLSL
        }

        // ---------------------------------------------------------------- 1: photo surface
        Pass
        {
            HLSLPROGRAM
            #pragma vertex vertSurface
            #pragma fragment fragSurface
            #pragma target 4.5
            #include "UnityCG.cginc"

            float4 _Peel;   // x phase, y fromRight, z settle, w visibility

            struct appdata
            {
                float4 vertex : POSITION;
                float2 uv : TEXCOORD0;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                float4 peel : TEXCOORD1;
            };

            v2f vertSurface(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.uv;
                o.peel = _Peel;
                return o;
            }

            float4 fragSurface(v2f i) : SV_Target
            {
                float u = lerp(i.uv.x, 1.0 - i.uv.x, i.peel.y);
                float wave = 0.89 * u + 0.11 * i.uv.y;
                float leftScreen = smoothstep(-0.035, 0.095, i.peel.x - wave);
                float2 margin = min(i.uv, 1.0 - i.uv);
                float edge = smoothstep(0.0, 0.018, min(margin.x, margin.y));
                float alpha = (0.48 + 0.50 * leftScreen) * edge * i.peel.z * i.peel.w;
                if (alpha < 0.002) discard;
                return float4(0.10 * alpha, 0.10 * alpha, 0.11 * alpha, alpha);
            }
            ENDHLSL
        }
    }
    Fallback Off
}
