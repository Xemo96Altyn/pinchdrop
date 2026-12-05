Shader "PinchDrop/Photo"
{
    Properties
    {
        _MainTex ("Photo", 2D) = "white" {}
        _Tint ("Tint", Color) = (1, 1, 1, 1)
        _Border ("Border", Color) = (0.9, 0.92, 0.95, 1)
    }
    SubShader
    {
        Tags { "Queue"="Geometry" "RenderType"="Opaque" }
        Cull Off
        ZWrite On
        ZTest LEqual
        Blend Off

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            struct appdata { float4 vertex : POSITION; float2 uv : TEXCOORD0; };
            struct v2f { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };

            sampler2D _MainTex;
            fixed4 _Tint;
            fixed4 _Border;

            v2f vert (appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.uv;
                return o;
            }

            // Photo print: a bright paper edge and the image inside. The image is unlit on purpose -
            // a physical print in a dim room should not turn black just because no light hits it.
            fixed4 frag (v2f i) : SV_Target
            {
                fixed3 img = tex2D(_MainTex, i.uv).rgb * _Tint.rgb * 1.15;
                float2 p = abs(i.uv - 0.5) * 2.0;
                float edge = smoothstep(0.93, 0.96, max(p.x, p.y));
                return fixed4(lerp(img, _Border.rgb, edge), 1);
            }
            ENDCG
        }
    }
    Fallback Off
}
