Shader "PinchDrop/StartCard"
{
    Properties
    {
        _Color ("Color", Color) = (0.085, 0.095, 0.12, 1)
        _Tint ("Tint", Color) = (1, 1, 1, 1)
    }
    SubShader
    {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Cull Off
        ZWrite Off
        ZTest LEqual
        Blend SrcAlpha OneMinusSrcAlpha

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            struct appdata { float4 vertex : POSITION; float2 uv : TEXCOORD0; };
            struct v2f { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };

            fixed4 _Color;
            fixed4 _Tint;

            v2f vert (appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.uv;
                return o;
            }

            // A soft rounded card: a 1px border plus a gentle top-to-bottom ramp, so the panel reads
            // as UI rather than a flat rectangle floating in the room.
            fixed4 frag (v2f i) : SV_Target
            {
                float2 p = abs(i.uv - 0.5) * 2.0;         // 0 in the middle, 1 at the edge
                float edge = max(p.x, p.y);
                float border = smoothstep(0.94, 0.99, edge);
                float ramp = 1.0 - i.uv.y * 0.25;
                fixed3 col = _Color.rgb * ramp;
                col = lerp(col, _Tint.rgb, border * 0.55);
                float alpha = _Color.a * (1.0 - smoothstep(0.985, 1.0, edge));
                return fixed4(col, alpha);
            }
            ENDCG
        }
    }
    Fallback Off
}
