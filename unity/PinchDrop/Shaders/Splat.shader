// PinchDrop for Quest - splat draw pass.
// Each instance is one splat: the quad is built in NDC from the world-space centre and the Gaussian's
// own 3D covariance, both projected with the matrices of the eye being rendered.
//
// Why the shape is built here and not in the compute pass: the centre is projected with
// UNITY_MATRIX_VP, which Unity late-latches to the pose it submits. A 2D covariance computed from
// camera matrices sampled before rendering (OnPreRender) is one head-pose sample behind, and the
// mismatch shows up as the whole cloud shimmering under micro-movements; computing it per eye here
// also stops the right eye from reusing the left eye's ellipse.
//
// Blending is premultiplied back-to-front (the compute pass sorted far -> near).
// ZTest is Always on purpose: the splat cloud is the only opaque content, and the app avoids
// reversed-Z pitfalls on GLES/Vulkan by not depth-testing against it. Depth is still written off.
Shader "PinchDrop/Splat"
{
    SubShader
    {
        Tags { "Queue" = "Transparent+0" "RenderType" = "Transparent" "IgnoreProjector" = "True" }
        Blend One OneMinusSrcAlpha
        ZWrite Off
        ZTest Always
        Cull Off

        Pass
        {
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 4.5
            #pragma multi_compile_instancing

            #include "UnityCG.cginc"

            // Must match Splat.compute byte for byte.
            struct Proj
            {
                float4 centerWS;   // xyz = world centre
                float4 axes;       // xy = 3-sigma principal axis in NDC, zw = second axis
                float4 misc;       // x = clip z/w (>= 1 = culled), y = view depth
                float4 spare;
                uint   color;      // packed rgba
                uint   pad0;
                uint   pad1;
                uint   pad2;
            };

            StructuredBuffer<Proj> _Projected;
            StructuredBuffer<uint> _Sorted;
            uint _Count;
            float _AlphaCutoff;
            float _FlipY;
            // Warm-up handle: 0 makes every splat fully transparent while the full pipeline
            // (project -> bin -> sort -> indirect draw) still executes with real geometry.
            float _AlphaMul;
            float _DrawStride;

            // Reveal condensation front (the original's RevealEffect, style 5): splats only become
            // opaque once the sphere expanding from the palm has passed them.
            float  _RevealOn;
            float3 _RevealOrigin;
            float  _RevealFront;
            float  _RevealBand;
            // Scene transitions: 0 = settled, 1 = boot-in appear, 2 = de-rez disappear.
            // 3 = standing scene ambient micro-glitch / signal lag.
            float  _FxMode;
            float  _FxProgress;
            float  _FxTime;
            float  _FxGlitch;

            float splatHash(float2 p)
            {
                return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453);
            }


            struct appdata
            {
                uint vertexID : SV_VertexID;
                // not "instanceID": UNITY_VERTEX_INPUT_INSTANCE_ID already declares that name
                uint drawInstance : SV_InstanceID;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 local : TEXCOORD0;   // Gaussian coordinates in sigma units
                float4 color : TEXCOORD1;
                float3 world : TEXCOORD2;   // world centre, for the reveal front
                float4 fx    : TEXCOORD3;   // x = alpha, y = edgeGlow, z = colorVariant, w = scanMod
                UNITY_VERTEX_OUTPUT_STEREO
            };

            v2f vert(appdata v)
            {
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);

                static const float2 corners[6] = {
                    float2(-1, -1), float2(1, -1), float2(-1, 1),
                    float2(-1, 1), float2(1, -1), float2(1, 1)
                };

                // Single-pass instanced: instance ids alternate left/right, so two consecutive
                // instances belong to the same splat. Indexing _Sorted with the raw instance id would
                // read past the sorted range and draw nothing (or garbage).
                // Quest renders multiview, not instanced stereo: without the MULTIVIEW branch every
                // fragment sampled the LEFT eye's projection and the right eye got a left-eye image,
                // which reads as a flat, unstable picture while the head moves.
                uint splatInstance = v.drawInstance;
                #ifdef UNITY_STEREO_INSTANCING_ENABLED
                splatInstance = v.drawInstance >> 1;   // instanced stereo draws each splat twice
                #endif

                if (splatInstance >= _Count) { o.pos = float4(2.0, 2.0, 2.0, 1.0); return o; }
                // Uniform thinning: every Nth splat of the depth-sorted list, so the whole cloud is
                // present from the first frame of the reveal instead of appearing chunk by chunk.
                if (_DrawStride > 1.0 && fmod((float)splatInstance, _DrawStride) > 0.5)
                {
                    o.pos = float4(2.0, 2.0, 2.0, 1.0);
                    return o;
                }
                uint idx = _Sorted[splatInstance];
                Proj p = _Projected[idx];

                float3 wpos = p.centerWS.xyz;
                float2 axis1 = p.axes.xy;
                float2 axis2 = p.axes.zw;
                float ndcTear = 0.0;
                float4 fxOut = float4(1.0, 0.0, 0.0, 1.0);

                if (_FxMode > 0.5 && _FxMode < 1.5)
                {
                    // ---- Boot-in / netspace materialization ----
                    float dist = distance(wpos, _RevealOrigin);
                    float3 cell = floor(wpos * 4.5);
                    float cellN = splatHash(cell.xz + cell.y * 13.7);
                    float sliceId = floor(wpos.y * 14.0);
                    float tick = floor(_FxTime * 18.0);
                    float sliceN = splatHash(float2(sliceId, tick));
                    float band = max(_RevealBand, 0.14);
                    float noisyDist = dist + (cellN - 0.5) * band * 0.90;

                    float wave = 1.0;
                    if (_RevealOn > 0.5)
                    {
                        wave = saturate((_RevealFront - noisyDist) / band);
                        if (wave <= 0.002) { o.pos = float4(2.0, 2.0, 2.0, 1.0); return o; }
                    }

                    float fxEnv = 1.0 - smoothstep(0.84, 1.0, _FxProgress);
                    float edge = sin(wave * 3.14159265);
                    edge = edge * edge * fxEnv;

                    // Digital snap-in right behind the expanding cyber-scan shell.
                    float snap = (1.0 - wave) * fxEnv;
                    wpos.y -= floor(snap * 5.0) * 0.018;
                    float tornBand = step(0.76 - 0.22 * _FxGlitch, sliceN) * (_FxGlitch + edge * 0.45);
                    ndcTear = (sliceN - 0.5) * (0.075 * _FxGlitch + 0.045 * snap) * tornBand;

                    // Subtle horizontal scan-beam stretch right on the materializing frontier.
                    float stretchX = 1.0 + edge * 0.45 + tornBand * 0.35;
                    float squashY = 1.0 - edge * 0.22;
                    axis1.x *= stretchX; axis2.x *= stretchX;
                    axis1.y *= squashY;  axis2.y *= squashY;

                    float scan = 0.5 + 0.5 * sin(wpos.y * 68.0 - _FxTime * 15.0);
                    float scanMod = lerp(1.0, 0.72 + 0.45 * scan, saturate(edge * 0.85 + _FxGlitch * 0.30));
                    float edgeGlow = saturate(edge * 1.15 + tornBand * 0.55);
                    // 0..0.55 cyan, 0.55..0.85 yellow, >0.85 relic red on torn bands
                    float variant = tornBand > 0.55 ? 0.95 : cellN * 0.82;
                    float alpha = saturate(smoothstep(0.0, 0.35, wave) * (0.65 + 0.35 * wave));
                    fxOut = float4(alpha, edgeGlow, variant, scanMod);
                }
                else if (_FxMode > 1.5 && _FxMode < 2.5)
                {
                    // ---- Purge / de-rez disappearance ----
                    float k = saturate(_FxProgress);
                    float dist = distance(wpos, _RevealOrigin);
                    float relD = saturate(dist / max(_RevealFront, 0.5));
                    float3 cell = floor(wpos * 4.5);
                    float cellN = splatHash(cell.xz + cell.y * 19.3);
                    float sliceId = floor(wpos.y * 12.0);
                    float tick = floor(_FxTime * 22.0);
                    float sliceN = splatHash(float2(sliceId, tick));

                    // Outside-in + voxel-block + vertical stagger de-rez wave.
                    float derezThresh = saturate((1.0 - relD) * 0.38 + cellN * 0.44 + frac(wpos.y * 0.35 + 0.5) * 0.18) * 0.78;
                    float u = (k - derezThresh) / 0.22;
                    if (u >= 1.0) { o.pos = float4(2.0, 2.0, 2.0, 1.0); return o; }

                    float su = saturate(u);
                    // Quantized upward data-flush + violent horizontal shear.
                    wpos.y += floor(su * 6.0) * 0.032;
                    float tornBand = step(0.64 - 0.34 * k, sliceN);
                    ndcTear = (sliceN - 0.5) * (0.095 * _FxGlitch + 0.14 * su) * max(tornBand, su * 0.65);

                    // Compress vertically into glowing horizontal scan-dashes before evaporating.
                    float stretchX = 1.0 + su * 1.15 + _FxGlitch * tornBand * 0.45;
                    float squashY = max(0.18, 1.0 - su * 0.78);
                    axis1.x *= stretchX; axis2.x *= stretchX;
                    axis1.y *= squashY;  axis2.y *= squashY;

                    float burn = sin(su * 3.14159265);
                    float glitchFlash = tornBand * _FxGlitch * 0.65;
                    float edgeGlow = saturate(burn * 1.25 + glitchFlash);
                    float scan = 0.5 + 0.5 * sin(wpos.y * 78.0 + _FxTime * 24.0);
                    float scanMod = lerp(1.0, 0.62 + 0.60 * scan, saturate(su + _FxGlitch * 0.5));
                    // Disappearance palette biases red + yellow with cyan chromatic sparks.
                    float variant = cellN;
                    float alpha = (1.0 - su * su) * (1.0 - smoothstep(0.92, 1.0, k));
                    if (alpha <= 0.002) { o.pos = float4(2.0, 2.0, 2.0, 1.0); return o; }
                    fxOut = float4(alpha, edgeGlow, variant, scanMod);
                }
                else if (_FxMode > 2.5)
                {
                    // ---- Standing scene ambient micro-glitch / subtle signal lag ----
                    // Tuned to stay peripheral and eye-friendly: quiet living motion without visual overload.
                    float amp = saturate(_FxProgress);
                    float burst = saturate(_FxGlitch) * amp;

                    // Calmer quantized clocks (wrapped to preserve mobile GPU trig precision over long sessions).
                    float lagTick = fmod(floor(_FxTime * 5.5), 2048.0);
                    float fastTick = fmod(floor(_FxTime * 9.5), 2048.0);
                    float burstTick = fmod(floor(_FxTime * 2.4), 2048.0);

                    // 1) Small localized 3D "lagged frame" cells (~18 cm) that occasionally micro-hitch.
                    float3 cell = floor(wpos * 5.5);
                    float cellId = fmod(abs(cell.x * 17.3 + cell.y * 31.7 + cell.z * 53.1), 1024.0);
                    float cellN = splatHash(float2(cellId, lagTick));
                    float cellLag = step(lerp(0.992, 0.955, burst), cellN);
                    float cellDirX = splatHash(float2(cellId + 3.1, lagTick)) - 0.5;
                    float cellDirZ = splatHash(float2(cellId + 9.7, lagTick)) - 0.5;
                    float cellDirY = splatHash(float2(cellId + 15.3, lagTick)) - 0.5;

                    // 2) Fine horizontal scan-slice slips clustered around a narrow drifting ribbon during bursts.
                    float ribbonY = _RevealOrigin.y + (splatHash(float2(burstTick, 4.13)) - 0.5) * 1.65;
                    float ribbonMask = (1.0 - smoothstep(0.02, 0.11, abs(wpos.y - ribbonY))) * burst;
                    float sliceId = floor(wpos.y * 26.0 + splatHash(float2(fastTick, 2.3)) * 0.35);
                    float sliceN = splatHash(float2(sliceId, fastTick));
                    float sliceThresh = lerp(0.995, 0.955, burst) - ribbonMask * 0.24;
                    float tornBand = step(sliceThresh, sliceN);
                    float sliceDir = splatHash(float2(sliceId + 11.7, fastTick)) - 0.5;

                    // 3) Slow, whisper-quiet holo-refresh line drifting vertically through the scene.
                    float sweepCycle = frac(_FxTime * 0.09);
                    float sweepY = _RevealOrigin.y - 1.1 + sweepCycle * 4.0;
                    float sweepDy = (wpos.y - sweepY) / 0.065;
                    float sweepBand = exp(-(sweepDy * sweepDy)) * step(sweepCycle, 0.58) * amp;

                    // Deterministic per-splat hash (identical across all 6 quad vertices via idx).
                    float spN = splatHash(float2((float)(idx & 4095u) * 0.137, fastTick));

                    // Subtle millimetre-scale world hitch keeps VR stereo completely comfortable.
                    float cellAmp = lerp(0.0035, 0.011, burst) * amp;
                    wpos.x += cellLag * cellDirX * cellAmp;
                    wpos.z += cellLag * cellDirZ * cellAmp;
                    wpos.y += cellLag * floor(cellDirY * 3.0) * (cellAmp * 0.25);

                    float tearWeight = tornBand * max(lerp(0.22, 0.68, burst), ribbonMask) * amp;
                    ndcTear = sliceDir * lerp(0.004, 0.014, burst) * tearWeight
                            + (spN - 0.5) * 0.0012 * sweepBand * step(0.88, spN);

                    // Gentle horizontal scan-streak on slipping slices / lagging cells.
                    float stretchX = 1.0 + tearWeight * lerp(0.06, 0.16, burst) + cellLag * lerp(0.03, 0.08, burst) * amp;
                    float squashY  = 1.0 - tearWeight * lerp(0.02, 0.06, burst);
                    axis1.x *= stretchX; axis2.x *= stretchX;
                    axis1.y *= squashY;  axis2.y *= squashY;

                    // Soft opacity shimmer rather than harsh dark gaps.
                    float dropFlicker = saturate(cellLag + tornBand * max(burst, ribbonMask)) * step(0.72, spN);
                    float alpha = 1.0 - dropFlicker * lerp(0.06, 0.14, burst) * amp;

                    // Soft ambient signal tint only on affected splats; untouched splats leave glow = 0.
                    float glitchEnergy = saturate(tearWeight * 0.26 + cellLag * lerp(0.08, 0.20, burst) * amp + sweepBand * 0.05);
                    float scan = 0.5 + 0.5 * sin(wpos.y * 78.0 - _FxTime * 11.0);
                    float scanMod = lerp(1.0, 0.93 + 0.14 * scan, saturate(tearWeight * 0.65 + sweepBand * 0.35));
                    float variant = cellN > 0.97 ? 0.68 : 0.25;

                    fxOut = float4(alpha, glitchEnergy, variant, scanMod);
                }

                // Project with the engine's own matrix: UNITY_MATRIX_VP is the pair Unity late-latches
                // to the submitted pose, and the head pose is refreshed from Application.onBeforeRender,
                // so the centre and the ellipse (built in the compute pass from the same matrices) move
                // together instead of the centre leading the shape by a frame.
                float4 clip = mul(UNITY_MATRIX_VP, float4(wpos, 1.0));
                if (clip.w <= 1e-4) { o.pos = float4(2.0, 2.0, 2.0, 1.0); return o; }

                float2 corner = corners[v.vertexID];
                float2 ndc = clip.xy / clip.w + corner.x * axis1 + corner.y * axis2;
                ndc.x += ndcTear;

                // ZTest is Always and ZWrite is Off, so the quad never needs the real clip depth.
                // Writing 0.5 keeps us inside the [0,1] clip volume of D3D/Vulkan and [-1,1] of GL,
                // whereas the OpenGL-convention projection matrix yields z<0 on D3D and everything
                // gets clipped by the hardware.
                o.pos = float4(ndc, 0.5, 1.0);
                // _FlipY is -1 when the projection in use needs the API's clip space mirrored; with
                // UNITY_MATRIX_VP the convention is already applied, so the default is 1 and the
                // runtime toggle is only an escape hatch.
                o.pos.y *= _FlipY;
                o.local = corner * 3.0;   // axes are 3 sigma, so the quad corner is at 3 sigma
                o.world = wpos;
                o.fx = fxOut;
                o.color = float4((p.color & 0xff) / 255.0,
                                 ((p.color >> 8) & 0xff) / 255.0,
                                 ((p.color >> 16) & 0xff) / 255.0,
                                 ((p.color >> 24) & 0xff) / 255.0);
                return o;
            }

            float4 frag(v2f i) : SV_Target
            {
                float r2 = dot(i.local, i.local);
                if (r2 > 9.0) discard;
                float gauss = exp(-0.5 * r2);
                float a = gauss * i.color.a * _AlphaMul;
                float3 rgb = i.color.rgb;

                if (_FxMode > 2.5)
                {
                    a *= i.fx.x;
                    if (a < _AlphaCutoff) discard;
                    float glow = i.fx.y;
                    if (glow > 0.002)
                    {
                        float3 cyan = float3(0.157, 0.910, 1.0);
                        float3 yellow = float3(0.988, 0.933, 0.039);
                        float3 fxCol = i.fx.z > 0.55 ? yellow : cyan;
                        rgb = saturate(lerp(rgb * i.fx.w, fxCol, glow * 0.24) + fxCol * glow * 0.07);
                        a = saturate(a + glow * 0.05 * gauss * i.fx.x);
                    }
                    return float4(rgb * a, a);
                }

                if (_FxMode > 0.5)
                {
                    a *= i.fx.x;
                    if (a < _AlphaCutoff) discard;
                    float3 cyan = float3(0.157, 0.910, 1.0);
                    float3 yellow = float3(0.988, 0.933, 0.039);
                    float3 red = float3(1.0, 0.153, 0.251);
                    float3 fxCol = _FxMode < 1.5
                        ? (i.fx.z > 0.85 ? red : (i.fx.z > 0.55 ? yellow : cyan))
                        : (i.fx.z > 0.72 ? cyan : (i.fx.z > 0.42 ? yellow : red));
                    float glow = saturate(i.fx.y);
                    rgb = saturate(lerp(rgb * i.fx.w, fxCol, glow * 0.78) + fxCol * glow * 0.42);
                    a = saturate(a + glow * 0.24 * gauss * i.fx.x);
                    return float4(rgb * a, a);
                }

                if (_RevealOn > 0.5)
                {
                    float d = distance(i.world, _RevealOrigin);
                    a *= saturate((_RevealFront - d) / max(_RevealBand, 1e-3));
                }
                if (a < _AlphaCutoff) discard;
                return float4(rgb * a, a);
            }
            ENDHLSL
        }
    }
    Fallback Off
}
