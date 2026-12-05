Shader "PinchDrop/Shard"
{
    // A single tile of the print that is breaking apart: the panel's own texture with a UV window.
    Properties
    {
        _MainTex ("Print", 2D) = "white" {}
        _Color ("Tint", Color) = (1,1,1,1)
        _Glitch ("Glitch", Float) = 0
    }

    SubShader
    {
        Tags { "Queue"="Overlay" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Cull Off
        ZWrite Off
        ZTest Always
        Blend SrcAlpha OneMinusSrcAlpha

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            sampler2D _MainTex;
            float4 _MainTex_ST;
            fixed4 _Color;
            float _Glitch;

            struct appdata
            {
                float4 vertex : POSITION;
                float2 uv : TEXCOORD0;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                float2 localUv : TEXCOORD1;
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.localUv = v.uv;
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float ca = 0.008 * _Glitch;
                fixed4 c;
                c.r = tex2D(_MainTex, i.uv + float2(ca, 0)).r;
                c.g = tex2D(_MainTex, i.uv).g;
                c.b = tex2D(_MainTex, i.uv - float2(ca, 0)).b;
                c.a = tex2D(_MainTex, i.uv).a;
                c *= _Color;

                // Highlight the tile's own perimeter in cyberdeck cyan/yellow as it lifts off the glass.
                float2 e = abs(i.localUv - 0.5) * 2.0;
                float edge = smoothstep(0.76, 0.98, max(e.x, e.y));
                fixed3 rim = lerp(fixed3(0.157, 0.910, 1.0), fixed3(0.988, 0.933, 0.039), saturate(_Glitch));
                c.rgb = saturate(c.rgb + edge * rim * (0.45 + 0.55 * _Glitch));
                return c;
            }
            ENDCG
        }
    }
}
