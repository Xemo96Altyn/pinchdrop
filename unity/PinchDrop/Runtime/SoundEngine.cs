using System;
using System.Collections.Generic;
using UnityEngine;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Synthesizes and mixes PinchDrop's optic/cyberdeck audio palette at runtime with zero
    /// per-frame allocations. Any clip can optionally be overridden by placing an AudioClip at
    /// Resources/Audio/&lt;name&gt;.
    /// </summary>
    public sealed class SoundEngine : MonoBehaviour
    {
        const int AmbienceRate = 24000;
        const int SfxRate = 44100;
        const int PoolSize = 8;
        const double TwoPi = Math.PI * 2.0;

        // Mix levels tuned so ambience stays unobtrusive while panel touches and scene transitions
        // read clearly on Quest 3S speakers and headphones without fatigue.
        const float AmbienceBaseVolume = 0.13f;
        const float AmbienceDuckScale = 0.72f;
        const float StreamMaxVolume = 0.30f;
        // Same 0.30 as the bed: both layers were normalised with one scale, so at equal source volume
        // the ticks sit exactly where they used to sit inside the unsplit suction clip.
        const float BytesMaxVolume = 0.30f;
        const float DragAirMaxVolume = 0.34f;
        const float BuildMaxVolume = 0.36f;

        AudioClip _ambience;
        AudioClip _uiSelect;
        AudioClip _uiExtract;
        AudioClip _uiPurge;
        AudioClip _uiSoft;
        AudioClip _uiGrab;
        AudioClip _uiRelease;
        AudioClip _byteTear;
        AudioClip _particleStream;
        AudioClip _particleBytes;
        AudioClip _particleDrag;
        AudioClip _particleLaunch;
        AudioClip _sceneBoot;
        AudioClip _sceneBuildLoop;
        AudioClip _sceneLock;
        AudioClip _scenePurge;
        AudioClip _pullCancel;
        AudioClip _cloudCatch;
        AudioClip _cloudMagnetZip;
        AudioClip _cloudMagnetLock;

        readonly List<AudioClip> _ownedClips = new List<AudioClip>(24);

        AudioSource _ambienceSrc;
        AudioSource _streamSrc;
        AudioSource _bytesSrc;
        AudioSource _dragAirSrc;
        AudioSource _buildSrc;
        readonly AudioSource[] _sfxPool = new AudioSource[PoolSize];
        int _poolCursor;

        // Runtime modulation targets for continuous loops.
        float _ambienceFade;
        float _duckLevel;
        float _purgeDuckTimer;

        bool _streamActive;
        Vector3 _streamPos;
        float _streamGather;
        float _streamDrag;
        float _streamVolCur;
        float _dragVolCur;
        float _streamPitchCur = 1f;
        float _dragPitchCur = 1f;

        // Byte ticks: they ride the stream during the flight and stay in the fingers until release.
        bool _bytesActive;
        Vector3 _bytesPos;
        float _bytesLevel = 1f;
        float _bytesVolCur;
        float _bytesPitchCur = 1f;

        bool _buildActive;
        Vector3 _buildPos;
        float _buildProgress;
        float _buildGlitch;
        float _buildVolCur;
        float _buildPitchCur = 0.85f;

        uint _jitterState = 0x51A7F3C9u;
        bool _ready;

        public void Build()
        {
            if (_ready) return;
            _ready = true;

            _ambience       = LoadOrSynth("ambience",        SynthAmbience);
            _uiSelect       = LoadOrSynth("ui_select",       SynthUiSelect);
            _uiExtract      = LoadOrSynth("ui_extract",      SynthUiExtract);
            _uiPurge        = LoadOrSynth("ui_purge",        SynthUiPurge);
            _uiSoft         = LoadOrSynth("ui_soft",         SynthUiSoft);
            _uiGrab         = LoadOrSynth("ui_grab",         SynthUiGrab);
            _uiRelease      = LoadOrSynth("ui_release",      SynthUiRelease);
            _byteTear       = LoadOrSynth("byte_tear",       SynthByteTear);
            BuildParticleLayers();
            _particleDrag   = LoadOrSynth("particle_drag",   SynthParticleDrag);
            _particleLaunch = LoadOrSynth("particle_launch", SynthParticleLaunch);
            _sceneBoot      = LoadOrSynth("scene_boot",      SynthSceneBoot);
            _sceneBuildLoop = LoadOrSynth("scene_build",     SynthSceneBuildLoop);
            _sceneLock      = LoadOrSynth("scene_lock",      SynthSceneLock);
            _scenePurge     = LoadOrSynth("scene_purge",     SynthScenePurge);
            _pullCancel     = LoadOrSynth("pull_cancel",     SynthPullCancel);
            _cloudCatch     = LoadOrSynth("cloud_catch",     SynthCloudCatch);
            _cloudMagnetZip = LoadOrSynth("cloud_magnet_zip", SynthCloudMagnetZip);
            _cloudMagnetLock = LoadOrSynth("cloud_magnet_lock", SynthCloudMagnetLock);

            _ambienceSrc = CreateSource("Ambience", spatialBlend: 0f, loop: true, priority: 32);
            _ambienceSrc.clip = _ambience;
            _ambienceSrc.volume = 0f;
            _ambienceSrc.Play();

            _streamSrc = CreateSource("ParticleStream", spatialBlend: 0.60f, loop: true, priority: 64);
            _streamSrc.clip = _particleStream;
            _streamSrc.volume = 0f;

            _bytesSrc = CreateSource("ParticleBytes", spatialBlend: 0.60f, loop: true, priority: 68);
            _bytesSrc.clip = _particleBytes;
            _bytesSrc.volume = 0f;

            _dragAirSrc = CreateSource("ParticleDrag", spatialBlend: 0.65f, loop: true, priority: 72);
            _dragAirSrc.clip = _particleDrag;
            _dragAirSrc.volume = 0f;

            _buildSrc = CreateSource("SceneBuild", spatialBlend: 0.48f, loop: true, priority: 56);
            _buildSrc.clip = _sceneBuildLoop;
            _buildSrc.volume = 0f;

            for (int i = 0; i < PoolSize; i++)
                _sfxPool[i] = CreateSource($"Sfx_{i}", spatialBlend: 0.55f, loop: false, priority: 96);

            Debug.Log("[audio] SoundEngine ready (19 clips)");
            Debug.Log("[audio] SoundEngine ready (17 clips)");
        }

        AudioSource CreateSource(string label, float spatialBlend, bool loop, int priority)
        {
            var go = new GameObject(label);
            go.transform.SetParent(transform, false);
            var src = go.AddComponent<AudioSource>();
            src.playOnAwake = false;
            src.loop = loop;
            src.spatialBlend = spatialBlend;
            src.dopplerLevel = 0f;
            src.rolloffMode = AudioRolloffMode.Logarithmic;
            src.minDistance = 0.65f;
            src.maxDistance = 12f;
            src.priority = priority;
            return src;
        }

        AudioClip LoadOrSynth(string name, Func<AudioClip> synth)
        {
            var custom = Resources.Load<AudioClip>("Audio/" + name);
            if (custom != null) return custom;
            var clip = synth();
            if (clip != null) _ownedClips.Add(clip);
            return clip;
        }

        /// <summary>
        /// The suction bed and the byte ticks are one master mix, split so the suction can stop on
        /// arrival while the ticks keep going. An authored clip dropped into Resources/Audio cannot be
        /// split, in which case the ticks simply do not exist and the stream behaves as before.
        /// </summary>
        void BuildParticleLayers()
        {
            var custom = Resources.Load<AudioClip>("Audio/particle_stream");
            if (custom != null) { _particleStream = custom; return; }
            SynthParticleLayers(out _particleStream, out _particleBytes);
            if (_particleStream != null) _ownedClips.Add(_particleStream);
            if (_particleBytes != null) _ownedClips.Add(_particleBytes);
        }

        // ------------------------------------------------------------------ public triggers

        public void PlayUiSelect(Vector3 worldPos) =>
            PlaySpatial(_uiSelect, worldPos, 0.40f, 1f + NextSigned() * 0.035f, 0.55f);

        public void PlayUiExtract(Vector3 worldPos) =>
            PlaySpatial(_uiExtract, worldPos, 0.46f, 1f + NextSigned() * 0.02f, 0.55f);

        public void PlayUiPurge(Vector3 worldPos) =>
            PlaySpatial(_uiPurge, worldPos, 0.46f, 1f + NextSigned() * 0.02f, 0.55f);

        public void PlayUiSoft(Vector3 worldPos) =>
            PlaySpatial(_uiSoft, worldPos, 0.28f, 1f + NextSigned() * 0.04f, 0.55f);

        public void PlayUiGrab(Vector3 worldPos) =>
            PlaySpatial(_uiGrab, worldPos, 0.34f, 1f, 0.60f);

        public void PlayUiRelease(Vector3 worldPos) =>
            PlaySpatial(_uiRelease, worldPos, 0.32f, 1f, 0.60f);

        public void PlayByteTear(Vector3 worldPos, float volumeScale = 1f) =>
            PlaySpatial(_byteTear, worldPos, 0.44f * Mathf.Clamp01(volumeScale),
                        1f + NextSigned() * 0.03f, 0.62f);

        public void PlayPullCancel(Vector3 worldPos) =>
            PlaySpatial(_pullCancel, worldPos, 0.34f, 1f, 0.58f);

        public void PlayCloudCatch(Vector3 worldPos) =>
            PlaySpatial(_cloudCatch, worldPos, 0.38f, 1f + NextSigned() * 0.025f, 0.60f);

        public void PlayCloudMagnetZip(Vector3 worldPos, float intensity)
        {
            float t = Mathf.Clamp01(intensity);
            PlaySpatial(_cloudMagnetZip, worldPos, Mathf.Lerp(0.24f, 0.44f, t),
                        Mathf.Lerp(0.92f, 1.18f, t) + NextSigned() * 0.02f, 0.62f);
        }

        public void PlayCloudMagnetLock(Vector3 worldPos, float intensity)
        {
            float t = Mathf.Clamp01(intensity);
            PlaySpatial(_cloudMagnetLock, worldPos, Mathf.Lerp(0.24f, 0.46f, t),
                        Mathf.Lerp(0.96f, 1.10f, t) + NextSigned() * 0.02f, 0.60f);
        }

        public void PlayParticleLaunch(Vector3 worldPos, float delaySeconds = 0f) =>
            PlaySpatial(_particleLaunch, worldPos, 0.48f, 1f + NextSigned() * 0.025f, 0.58f, delaySeconds);

        public void PlaySceneBoot(Vector3 worldPos) =>
            PlaySpatial(_sceneBoot, worldPos, 0.46f, 1f, 0.45f);

        public void PlaySceneLock(Vector3 worldPos) =>
            PlaySpatial(_sceneLock, worldPos, 0.38f, 1f, 0.42f);

        public void PlayScenePurge(Vector3 worldPos, float durationSeconds)
        {
            float pitch = Mathf.Clamp(0.65f / Mathf.Max(0.28f, durationSeconds), 0.85f, 1.32f);
            _purgeDuckTimer = Mathf.Max(_purgeDuckTimer, Mathf.Clamp(durationSeconds, 0.25f, 1.0f));
            PlaySpatial(_scenePurge, worldPos, 0.50f, pitch, 0.48f);
        }

        /// <summary>
        /// Drives the continuous particle hold &amp; drag layers while bytes peel off the photo and
        /// swirl around the pinching hand.
        /// </summary>
        public void UpdateParticleStream(bool active, Vector3 worldPos, float gatherIntensity, float dragIntensity)
        {
            _streamActive = active;
            if (active)
            {
                _streamPos = worldPos;
                _streamGather = Mathf.Clamp01(gatherIntensity);
                _streamDrag = Mathf.Clamp01(dragIntensity);
            }
            else
            {
                _streamGather = 0f;
                _streamDrag = 0f;
            }
        }

        /// <summary>
        /// The digital byte ticks that live in the fingers. They start with the suction, survive it, and
        /// stop when the hand opens — that is the whole point of the split.
        /// </summary>
        public void UpdateParticleBytes(bool active, Vector3 worldPos, float level = 1f)
        {
            _bytesActive = active;
            if (active)
            {
                _bytesPos = worldPos;
                _bytesLevel = Mathf.Clamp01(level);
            }
        }

        /// <summary>
        /// Drives the continuous 3D scene materialization wave while splats boot into the room.
        /// </summary>
        public void UpdateSceneBuild(bool active, Vector3 worldPos, float progress, float glitch)
        {
            _buildActive = active;
            if (active)
            {
                _buildPos = worldPos;
                _buildProgress = Mathf.Clamp01(progress);
                _buildGlitch = Mathf.Clamp01(glitch);
            }
            else
            {
                _buildGlitch = 0f;
            }
        }

        void PlaySpatial(AudioClip clip, Vector3 worldPos, float volume, float pitch, float spatialBlend,
                         float delaySeconds = 0f)
        {
            if (!_ready || clip == null) return;
            AudioSource src = AcquirePoolSource();
            if (src == null) return;
            src.Stop();
            src.transform.position = worldPos;
            src.clip = clip;
            src.volume = volume;
            src.pitch = pitch;
            src.spatialBlend = spatialBlend;
            if (delaySeconds > 0.001f) src.PlayDelayed(delaySeconds);
            else src.Play();
        }

        AudioSource AcquirePoolSource()
        {
            for (int i = 0; i < PoolSize; i++)
            {
                int idx = (_poolCursor + i) % PoolSize;
                if (_sfxPool[idx] != null && !_sfxPool[idx].isPlaying)
                {
                    _poolCursor = (idx + 1) % PoolSize;
                    return _sfxPool[idx];
                }
            }
            AudioSource fallback = _sfxPool[_poolCursor];
            _poolCursor = (_poolCursor + 1) % PoolSize;
            return fallback;
        }

        void Update()
        {
            if (!_ready) return;
            float dt = Mathf.Min(Time.unscaledDeltaTime, 0.1f);

            // Fade ambience gently in over 2 seconds on launch, and dip slightly during heavy transitions.
            _ambienceFade = Mathf.MoveTowards(_ambienceFade, 1f, dt * 0.5f);
            if (_purgeDuckTimer > 0f) _purgeDuckTimer = Mathf.Max(0f, _purgeDuckTimer - dt);
            float wantDuck = (_buildActive || _purgeDuckTimer > 0f) ? 1f : 0f;
            _duckLevel = Mathf.Lerp(_duckLevel, wantDuck, 1f - Mathf.Exp(-dt * 4.5f));
            if (_ambienceSrc != null)
            {
                float smoothIn = _ambienceFade * _ambienceFade * (3f - 2f * _ambienceFade);
                float duckMult = Mathf.Lerp(1f, AmbienceDuckScale, _duckLevel);
                _ambienceSrc.volume = AmbienceBaseVolume * smoothIn * duckMult;
            }

            // Particle hold + drag-motion loops.
            float targetStreamVol = _streamActive ? StreamMaxVolume * (0.45f + 0.55f * _streamGather) : 0f;
            float targetDragVol = _streamActive ? DragAirMaxVolume * (0.12f + 0.88f * _streamDrag) : 0f;
            float targetStreamPitch = 0.92f + 0.14f * _streamGather + 0.16f * _streamDrag;
            float targetDragPitch = 0.88f + 0.38f * _streamDrag;

            float streamRate = _streamActive ? 11f : 9f;
            float dragRate = _streamActive ? 14f : 10f;
            _streamVolCur = Mathf.Lerp(_streamVolCur, targetStreamVol, 1f - Mathf.Exp(-dt * streamRate));
            _dragVolCur = Mathf.Lerp(_dragVolCur, targetDragVol, 1f - Mathf.Exp(-dt * dragRate));
            _streamPitchCur = Mathf.Lerp(_streamPitchCur, targetStreamPitch, 1f - Mathf.Exp(-dt * 12f));
            _dragPitchCur = Mathf.Lerp(_dragPitchCur, targetDragPitch, 1f - Mathf.Exp(-dt * 14f));

            DriveLoop(_streamSrc, _streamActive, _streamPos, _streamVolCur, _streamPitchCur);
            DriveLoop(_dragAirSrc, _streamActive, _streamPos, _dragVolCur, _dragPitchCur);

            // Byte ticks: in with the suction, out over ~0.4 s once the hand opens.
            float targetBytesVol = _bytesActive ? BytesMaxVolume * (0.55f + 0.45f * _bytesLevel) : 0f;
            float targetBytesPitch = 0.94f + 0.10f * _bytesLevel;
            _bytesVolCur = Mathf.Lerp(_bytesVolCur, targetBytesVol, 1f - Mathf.Exp(-dt * (_bytesActive ? 10f : 9f)));
            _bytesPitchCur = Mathf.Lerp(_bytesPitchCur, targetBytesPitch, 1f - Mathf.Exp(-dt * 10f));
            DriveLoop(_bytesSrc, _bytesActive, _bytesPos, _bytesVolCur, _bytesPitchCur);

            // 3D scene materialization scan loop.
            float arch = Mathf.Sin(Mathf.Clamp01(_buildProgress) * Mathf.PI);
            float targetBuildVol = _buildActive
                ? BuildMaxVolume * Mathf.Clamp01(0.28f + 0.58f * arch + 0.24f * _buildGlitch)
                : 0f;
            float targetBuildPitch = 0.78f + 0.48f * _buildProgress + 0.08f * _buildGlitch;
            float buildRate = _buildActive ? 10f : 12f;
            _buildVolCur = Mathf.Lerp(_buildVolCur, targetBuildVol, 1f - Mathf.Exp(-dt * buildRate));
            _buildPitchCur = Mathf.Lerp(_buildPitchCur, targetBuildPitch, 1f - Mathf.Exp(-dt * 10f));

            DriveLoop(_buildSrc, _buildActive, _buildPos, _buildVolCur, _buildPitchCur);
        }

        static void DriveLoop(AudioSource src, bool active, Vector3 pos, float vol, float pitch)
        {
            if (src == null) return;
            if (active) src.transform.position = pos;
            src.volume = vol;
            src.pitch = pitch;
            if (active && !src.isPlaying && vol > 0.001f) src.Play();
            else if (!active && src.isPlaying && vol < 0.0015f)
            {
                src.volume = 0f;
                src.Stop();
            }
        }

        void OnDestroy()
        {
            if (_ambienceSrc != null) { _ambienceSrc.Stop(); _ambienceSrc.clip = null; }
            if (_streamSrc != null) { _streamSrc.Stop(); _streamSrc.clip = null; }
            if (_bytesSrc != null) { _bytesSrc.Stop(); _bytesSrc.clip = null; }
            if (_dragAirSrc != null) { _dragAirSrc.Stop(); _dragAirSrc.clip = null; }
            if (_buildSrc != null) { _buildSrc.Stop(); _buildSrc.clip = null; }
            for (int i = 0; i < PoolSize; i++)
                if (_sfxPool[i] != null) { _sfxPool[i].Stop(); _sfxPool[i].clip = null; }
            for (int i = 0; i < _ownedClips.Count; i++)
                if (_ownedClips[i] != null) Destroy(_ownedClips[i]);
            _ownedClips.Clear();
        }

        // ------------------------------------------------------------------ DSP helpers

        float NextSigned()
        {
            uint x = _jitterState;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            _jitterState = x;
            return ((x & 0xFFFFu) / 32767.5f) - 1f;
        }

        struct Rng
        {
            uint _s;
            public Rng(uint seed) { _s = seed == 0 ? 0x13579BDFu : seed; }
            public float Next01()
            {
                uint x = _s;
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                _s = x;
                return (x & 0x00FFFFFFu) / 16777216f;
            }
            public float NextSigned() => Next01() * 2f - 1f;
        }

        struct SvFilter
        {
            float _low, _band;
            public void Process(float input, float f, float q, out float lp, out float bp, out float hp)
            {
                _low += f * _band;
                hp = input - _low - q * _band;
                _band += f * hp;
                lp = _low;
                bp = _band;
            }
        }

        static float SvCoeff(float cutoffHz, float sampleRate) =>
            Mathf.Clamp(2f * Mathf.Sin((float)(Math.PI * Math.Min(cutoffHz, sampleRate * 0.42f) / sampleRate)), 0.0005f, 1.45f);

        static float SoftClip(float x) => (float)Math.Tanh(x);

        static AudioClip FinalizeMono(string name, float[] buf, int sampleRate, float targetPeak,
                                      bool seamlessLoop = false)
        {
            RemoveDcAndNormalize(buf, 1, targetPeak, seamlessLoop);
            var clip = AudioClip.Create(name, buf.Length, 1, sampleRate, false);
            clip.SetData(buf, 0);
            return clip;
        }

        static AudioClip FinalizeStereo(string name, float[] interleaved, int frames, int sampleRate,
                                        float targetPeak, bool seamlessLoop = false)
        {
            RemoveDcAndNormalize(interleaved, 2, targetPeak, seamlessLoop);
            var clip = AudioClip.Create(name, frames, 2, sampleRate, false);
            clip.SetData(interleaved, 0);
            return clip;
        }

        static void RemoveDcAndNormalize(float[] buf, int channels, float targetPeak, bool seamlessLoop)
        {
            int frames = buf.Length / channels;
            if (frames <= 0) return;

            for (int c = 0; c < channels; c++)
            {
                double sum = 0.0;
                for (int i = c; i < buf.Length; i += channels) sum += buf[i];
                float mean = (float)(sum / frames);
                for (int i = c; i < buf.Length; i += channels) buf[i] -= mean;
            }

            if (!seamlessLoop)
            {
                int fadeIn = Math.Min(frames / 8, 64);
                int fadeOut = Math.Min(frames / 4, 480);
                for (int i = 0; i < fadeIn; i++)
                {
                    float g = (float)i / fadeIn;
                    for (int c = 0; c < channels; c++) buf[i * channels + c] *= g;
                }
                for (int i = 0; i < fadeOut; i++)
                {
                    float g = (float)i / fadeOut;
                    int idx = (frames - 1 - i) * channels;
                    for (int c = 0; c < channels; c++) buf[idx + c] *= g;
                }
            }

            float peak = 0f;
            for (int i = 0; i < buf.Length; i++)
            {
                float a = Mathf.Abs(buf[i]);
                if (a > peak) peak = a;
            }
            if (peak > 1e-6f)
            {
                float scale = targetPeak / peak;
                for (int i = 0; i < buf.Length; i++) buf[i] *= scale;
            }
        }

        /// <summary>
        /// Generates a pre-warmed filtered noise bed longer than <paramref name="frames"/> and
        /// equal-power crossfades the tail over the head so loops wrap without a click or dip.
        /// </summary>
        static float[] SeamlessFilteredNoise(int frames, int xfadeFrames, int sampleRate,
                                             float cutoffHz, float q, bool bandpass, uint seed)
        {
            var rng = new Rng(seed);
            var flt = new SvFilter();
            float f = SvCoeff(cutoffHz, sampleRate);
            int warmup = sampleRate / 4;
            for (int i = 0; i < warmup; i++)
                flt.Process(rng.NextSigned(), f, q, out _, out _, out _);

            int total = frames + xfadeFrames;
            var raw = new float[total];
            for (int i = 0; i < total; i++)
            {
                flt.Process(rng.NextSigned(), f, q, out float lp, out float bp, out _);
                raw[i] = bandpass ? bp : lp;
            }

            var looped = new float[frames];
            Array.Copy(raw, 0, looped, 0, frames);
            for (int i = 0; i < xfadeFrames; i++)
            {
                float t = (float)i / xfadeFrames;
                float a = Mathf.Sin(t * Mathf.PI * 0.5f);
                float b = Mathf.Cos(t * Mathf.PI * 0.5f);
                looped[i] = raw[i] * a + raw[frames + i] * b;
            }
            return looped;
        }

        // ------------------------------------------------------------------ clip synthesizers

        /// <summary>
        /// 16 s seamless stereo dark-cybernetic room tone: warm phase-locked A1/E2/A2 harmonic bed
        /// with subtle binaural detune and softly filtered holographic air.
        /// </summary>
        static AudioClip SynthAmbience()
        {
            const float dur = 16f;
            int frames = (int)(AmbienceRate * dur);
            int xfade = AmbienceRate * 2;

            float[] airLowL = SeamlessFilteredNoise(frames, xfade, AmbienceRate, 260f, 1.05f, false, 0xA11CE01u);
            float[] airLowR = SeamlessFilteredNoise(frames, xfade, AmbienceRate, 275f, 1.05f, false, 0xA11CE02u);
            float[] airMidL = SeamlessFilteredNoise(frames, xfade, AmbienceRate, 1380f, 0.55f, true, 0xA11CE03u);
            float[] airMidR = SeamlessFilteredNoise(frames, xfade, AmbienceRate, 1460f, 0.55f, true, 0xA11CE04u);

            var data = new float[frames * 2];
            double invFrames = 1.0 / frames;

            // Exact integer cycle counts over 16 s guarantee sample-accurate phase wrap at loop end.
            const double cSub = 880.0;        // 55.0 Hz (A1)
            const double cDetL = 882.0;       // 55.125 Hz
            const double cDetR = 878.0;       // 54.875 Hz
            const double cFifth = 1320.0;     // 82.5 Hz (E2)
            const double cOct = 1760.0;       // 110.0 Hz (A2)
            const double cHigh5 = 2640.0;     // 165.0 Hz (E3)
            const double cNinth = 3960.0;     // 247.5 Hz (B3)

            for (int i = 0; i < frames; i++)
            {
                double u = i * invFrames;
                double w1 = TwoPi * u;

                float breath1 = 0.78f + 0.22f * (float)Math.Sin(w1 * 1.0);
                float breath2L = 0.72f + 0.28f * (float)Math.Sin(w1 * 2.0);
                float breath2R = 0.72f + 0.28f * (float)Math.Sin(w1 * 2.0 + 1.15);
                float shimmerL = 0.55f + 0.45f * (float)Math.Sin(w1 * 3.0 + 0.4);
                float shimmerR = 0.55f + 0.45f * (float)Math.Sin(w1 * 3.0 + 2.2);

                float sub = (float)Math.Sin(w1 * cSub) * 0.22f * breath1;
                float fifth = (float)Math.Sin(w1 * cFifth + 0.3) * 0.095f;
                float oct = (float)Math.Sin(w1 * cOct + 0.7) * 0.048f;
                float high5 = (float)Math.Sin(w1 * cHigh5) * 0.022f;
                float ninth = (float)Math.Sin(w1 * cNinth + 1.2) * 0.011f;

                float padL = sub + (float)Math.Sin(w1 * cDetL) * 0.065f
                           + fifth * breath2L + oct * shimmerL + high5 * breath2R + ninth * shimmerR;
                float padR = sub + (float)Math.Sin(w1 * cDetR) * 0.065f
                           + fifth * breath2R + oct * shimmerR + high5 * breath2L + ninth * shimmerL;

                float airL = airLowL[i] * 0.16f + airMidL[i] * 0.022f * shimmerL;
                float airR = airLowR[i] * 0.16f + airMidR[i] * 0.022f * shimmerR;

                data[i * 2]     = SoftClip((padL + airL) * 1.15f);
                data[i * 2 + 1] = SoftClip((padR + airR) * 1.15f);
            }

            return FinalizeStereo("pd_ambience", data, frames, AmbienceRate, 0.58f, seamlessLoop: true);
        }

        /// <summary>Crisp holographic glass tap + clean dual-step cyberdeck select chirp.</summary>
        static AudioClip SynthUiSelect()
        {
            int n = (int)(SfxRate * 0.095f);
            var buf = new float[n];
            var rng = new Rng(0x207701u);
            var flt = new SvFilter();
            float fGlass = SvCoeff(3200f, SfxRate);
            double ph = 0.0;

            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                flt.Process(rng.NextSigned(), fGlass, 0.45f, out _, out float bp, out _);
                float glassEnv = Mathf.Exp(-t * 210f);

                float freq = t < 0.022f ? 1180f : 1680f;
                ph += TwoPi * freq / SfxRate;
                float toneEnv = Mathf.Exp(-t * 44f) * Mathf.Clamp01(t / 0.002f);
                float tone = ((float)Math.Sin(ph) + 0.16f * (float)Math.Sin(ph * 2.0)) * toneEnv;

                buf[i] = SoftClip(bp * glassEnv * 0.75f + tone * 0.62f);
            }
            return FinalizeMono("pd_ui_select", buf, SfxRate, 0.78f);
        }

        /// <summary>Rising three-step optic-lock confirm triad for direct extract taps.</summary>
        static AudioClip SynthUiExtract()
        {
            int n = (int)(SfxRate * 0.175f);
            var buf = new float[n];
            var rng = new Rng(0x207702u);
            var flt = new SvFilter();
            float fGlass = SvCoeff(3600f, SfxRate);
            double ph1 = 0.0, ph2 = 0.0;

            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                flt.Process(rng.NextSigned(), fGlass, 0.42f, out _, out float bp, out _);
                float snap = bp * Mathf.Exp(-t * 190f) * 0.65f;

                float freq = t < 0.036f ? 587.33f : (t < 0.078f ? 880f : 1174.66f);
                ph1 += TwoPi * freq / SfxRate;
                ph2 += TwoPi * (freq * 1.5f) / SfxRate;
                float stepT = t < 0.036f ? t : (t < 0.078f ? t - 0.036f : t - 0.078f);
                float stepEnv = Mathf.Clamp01(stepT / 0.0025f) * Mathf.Exp(-t * 19f);
                float tone = ((float)Math.Sin(ph1) * 0.68f + (float)Math.Sin(ph2) * 0.18f) * stepEnv;

                buf[i] = SoftClip(snap + tone);
            }
            return FinalizeMono("pd_ui_extract", buf, SfxRate, 0.82f);
        }

        /// <summary>Crimson descending double-pulse button confirm for PURGE SCENE.</summary>
        static AudioClip SynthUiPurge()
        {
            int n = (int)(SfxRate * 0.185f);
            var buf = new float[n];
            var rng = new Rng(0x207703u);
            var flt = new SvFilter();
            float fSnap = SvCoeff(2200f, SfxRate);
            double ph = 0.0;

            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                flt.Process(rng.NextSigned(), fSnap, 0.5f, out _, out float bp, out _);
                float snap = bp * Mathf.Exp(-t * 170f) * 0.55f;

                float freq = t < 0.060f ? 720f : 440f;
                ph += TwoPi * freq / SfxRate;
                float p1 = t < 0.056f ? Mathf.Exp(-t * 36f) : 0f;
                float p2 = t >= 0.060f ? Mathf.Clamp01((t - 0.060f) / 0.003f) * Mathf.Exp(-(t - 0.060f) * 24f) : 0f;
                float wave = SoftClip(((float)Math.Sin(ph) + 0.28f * (float)Math.Sin(ph * 2.0)) * 1.35f);

                buf[i] = SoftClip(snap + wave * (p1 * 0.55f + p2 * 0.72f));
            }
            return FinalizeMono("pd_ui_purge", buf, SfxRate, 0.80f);
        }

        /// <summary>Subtle frosted-glass tick for secondary panel regions and locked previews.</summary>
        static AudioClip SynthUiSoft()
        {
            int n = (int)(SfxRate * 0.065f);
            var buf = new float[n];
            var rng = new Rng(0x207704u);
            var flt = new SvFilter();
            float fGlass = SvCoeff(2500f, SfxRate);
            double ph = 0.0;

            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                flt.Process(rng.NextSigned(), fGlass, 0.55f, out _, out float bp, out _);
                ph += TwoPi * 910f / SfxRate;
                float env = Mathf.Exp(-t * 68f) * Mathf.Clamp01(t / 0.002f);
                buf[i] = SoftClip(bp * Mathf.Exp(-t * 250f) * 0.5f + (float)Math.Sin(ph) * env * 0.52f);
            }
            return FinalizeMono("pd_ui_soft", buf, SfxRate, 0.68f);
        }

        /// <summary>Low magnetic latch for grabbing the panel header.</summary>
        static AudioClip SynthUiGrab() => SynthLatch("pd_ui_grab", 0.090f, 210f, 360f, 0x207705u);

        /// <summary>Soft magnetic unlatch for releasing the panel header.</summary>
        static AudioClip SynthUiRelease() => SynthLatch("pd_ui_release", 0.080f, 330f, 185f, 0x207706u);

        static AudioClip SynthLatch(string name, float dur, float f0, float f1, uint seed)
        {
            int n = (int)(SfxRate * dur);
            var buf = new float[n];
            var rng = new Rng(seed);
            var flt = new SvFilter();
            float fClick = SvCoeff(1600f, SfxRate);
            double ph = 0.0;

            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                float k = Mathf.Clamp01(t / dur);
                float freq = Mathf.Lerp(f0, f1, k * k);
                ph += TwoPi * freq / SfxRate;
                flt.Process(rng.NextSigned(), fClick, 0.6f, out _, out float bp, out _);
                float env = Mathf.Clamp01(t / 0.003f) * Mathf.Exp(-t * 38f);
                buf[i] = SoftClip((float)Math.Sin(ph) * env * 0.72f + bp * Mathf.Exp(-t * 180f) * 0.35f);
            }
            return FinalizeMono(name, buf, SfxRate, 0.74f);
        }

        /// <summary>
        /// Digital fracture as the preview photo splits into shards and bytes on screen.
        /// </summary>
        static AudioClip SynthByteTear()
        {
            const float dur = 0.52f;
            int n = (int)(SfxRate * dur);
            var buf = new float[n];
            var rng = new Rng(0xB7E7EA1u);
            var flt = new SvFilter();
            double subPh = 0.0, carrierPh = 0.0;

            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                float k = t / dur;

                // Tight low thump at pinch contact.
                float subFreq = Mathf.Lerp(145f, 56f, Mathf.Clamp01(t / 0.09f));
                subPh += TwoPi * subFreq / SfxRate;
                float sub = (float)Math.Sin(subPh) * Mathf.Exp(-t * 28f) * 0.55f;

                // Rising filtered optical sweep.
                float sweepHz = Mathf.Lerp(480f, 2200f, Mathf.Pow(k, 0.75f));
                flt.Process(rng.NextSigned(), SvCoeff(sweepHz, SfxRate), 0.38f, out _, out float bp, out _);
                float sweepEnv = Mathf.Clamp01(t / 0.02f) * Mathf.Exp(-k * 3.1f);

                // Subtle FM crystalline tear.
                float fmFreq = Mathf.Lerp(640f, 1480f, k);
                carrierPh += TwoPi * fmFreq / SfxRate;
                float fm = (float)Math.Sin(carrierPh + 0.9 * Math.Sin(carrierPh * 2.71)) * sweepEnv * 0.22f;

                buf[i] = sub + bp * sweepEnv * 0.65f + fm;
            }

            // Staggered micro-byte fracture grains mimicking tiles peeling off the panel.
            for (int g = 0; g < 20; g++)
            {
                float gt = 0.012f + (g / 20f) * 0.38f + rng.Next01() * 0.018f;
                float gDur = 0.008f + rng.Next01() * 0.016f;
                float gFreq = Mathf.Lerp(1150f, 4100f, (g / 20f) * 0.7f + rng.Next01() * 0.3f);
                float gAmp = 0.14f + rng.Next01() * 0.16f;
                int start = (int)(gt * SfxRate);
                int len = (int)(gDur * SfxRate);
                double ph = 0.0;
                for (int k = 0; k < len && start + k < n; k++)
                {
                    float u = (float)k / len;
                    float win = 0.5f - 0.5f * Mathf.Cos(u * Mathf.PI * 2f);
                    ph += TwoPi * gFreq / SfxRate;
                    buf[start + k] += (float)Math.Sin(ph) * win * gAmp;
                }
            }

            for (int i = 0; i < n; i++) buf[i] = SoftClip(buf[i] * 1.1f);
            return FinalizeMono("pd_byte_tear", buf, SfxRate, 0.84f);
        }

        /// <summary>
        /// 4 s seamless loop for the swirling photo-byte stream in the pinching hand, generated as ONE
        /// master mix and split in two: the suction bed (air + holographic hum) and the digital byte
        /// ticks. The two layers add back up to exactly the old single clip, so removing the suction
        /// leaves the ticks at the level they always had inside it.
        /// </summary>
        static void SynthParticleLayers(out AudioClip bed, out AudioClip ticks)
        {
            const float dur = 4f;
            int frames = (int)(SfxRate * dur);
            int xfade = SfxRate / 2;
            float[] air = SeamlessFilteredNoise(frames, xfade, SfxRate, 1350f, 0.45f, true, 0x57EA101u);
            var suction = new float[frames];
            var grains = new float[frames];
            double invFrames = 1.0 / frames;

            // Phase-locked holographic hum (A3/E4/A4/E5).
            for (int i = 0; i < frames; i++)
            {
                double u = i * invFrames;
                double w = TwoPi * u;
                float pulse = 0.78f + 0.22f * (float)Math.Sin(w * 6.0);
                float hum = (float)Math.Sin(w * 880.0) * 0.22f * pulse       // 220 Hz
                          + (float)Math.Sin(w * 1320.0 + 0.5) * 0.14f        // 330 Hz
                          + (float)Math.Sin(w * 1760.0 + 1.1) * 0.09f        // 440 Hz
                          + (float)Math.Sin(w * 2640.0 + 2.0) * 0.045f       // 660 Hz
                          + (float)Math.Sin(w * 884.0) * 0.06f;              // 221 Hz warm shimmer
                suction[i] = hum + air[i] * 0.22f;
            }

            // Delicate sparkling byte grains wrapped seamlessly across the loop boundary.
            var rng = new Rng(0x57EA102u);
            for (int g = 0; g < 96; g++)
            {
                int start = (int)(rng.Next01() * frames);
                int len = (int)((0.010f + rng.Next01() * 0.022f) * SfxRate);
                float freq = 1700f + rng.Next01() * 3400f;
                float amp = 0.045f + rng.Next01() * 0.065f;
                double ph = 0.0;
                for (int k = 0; k < len; k++)
                {
                    float win = 0.5f - 0.5f * Mathf.Cos((float)k / len * Mathf.PI * 2f);
                    ph += TwoPi * freq / SfxRate;
                    grains[(start + k) % frames] += (float)Math.Sin(ph) * win * amp;
                }
            }

            // The old clip was the soft-clipped sum. Attribute the ticks first and let the bed take the
            // difference, so bed + ticks == the old master sample for sample (no re-normalisation).
            for (int i = 0; i < frames; i++) grains[i] *= 1.15f;
            for (int i = 0; i < frames; i++)
                suction[i] = SoftClip((suction[i] + grains[i] / 1.15f) * 1.15f) - grains[i];

            // DC removal and peak normalisation of the master, applied to both layers with one scale.
            // The peak is measured after DC removal, exactly as the old single clip did it.
            double sum = 0.0;
            for (int i = 0; i < frames; i++) sum += suction[i] + grains[i];
            float mean = (float)(sum / frames);
            float peak = 0f;
            for (int i = 0; i < frames; i++)
            {
                float a = Mathf.Abs(suction[i] + grains[i] - mean);
                if (a > peak) peak = a;
            }
            float scale = peak > 1e-6f ? 0.76f / peak : 1f;
            for (int i = 0; i < frames; i++)
            {
                suction[i] = (suction[i] - mean) * scale;
                grains[i] *= scale;
            }

            bed = WrapMono("pd_particle_stream", suction);
            ticks = WrapMono("pd_particle_bytes", grains);
        }

        /// <summary>Builds a clip from a buffer that is already mixed and normalised.</summary>
        static AudioClip WrapMono(string name, float[] buf)
        {
            var clip = AudioClip.Create(name, buf.Length, 1, SfxRate, false);
            clip.SetData(buf, 0);
            return clip;
        }

        /// <summary>
        /// 3 s seamless motion-reactive layer that swells as the user drags particles through the air.
        /// </summary>
        static AudioClip SynthParticleDrag()
        {
            const float dur = 3f;
            int frames = (int)(SfxRate * dur);
            int xfade = (int)(SfxRate * 0.45f);
            float[] swoosh = SeamlessFilteredNoise(frames, xfade, SfxRate, 880f, 0.42f, true, 0xD2A9001u);
            float[] sparkle = SeamlessFilteredNoise(frames, xfade, SfxRate, 3200f, 0.35f, true, 0xD2A9002u);
            var buf = new float[frames];
            double invFrames = 1.0 / frames;

            for (int i = 0; i < frames; i++)
            {
                double u = i * invFrames;
                double w = TwoPi * u;
                float flutter = 0.72f + 0.28f * (float)Math.Sin(w * 9.0) * (float)Math.Cos(w * 4.0);
                float airTone = (float)Math.Sin(w * 1500.0) * 0.055f; // 500 Hz whisper resonance
                buf[i] = (swoosh[i] * 0.55f + sparkle[i] * 0.28f) * flutter + airTone;
            }

            // Crisp micro-crystalline dust grains wrapped cleanly across loop end.
            var rng = new Rng(0xD2A9003u);
            for (int g = 0; g < 110; g++)
            {
                int start = (int)(rng.Next01() * frames);
                int len = (int)((0.006f + rng.Next01() * 0.014f) * SfxRate);
                float freq = 2400f + rng.Next01() * 3800f;
                float amp = 0.05f + rng.Next01() * 0.08f;
                double ph = 0.0;
                for (int k = 0; k < len; k++)
                {
                    float win = 0.5f - 0.5f * Mathf.Cos((float)k / len * Mathf.PI * 2f);
                    ph += TwoPi * freq / SfxRate;
                    buf[(start + k) % frames] += (float)Math.Sin(ph) * win * amp;
                }
            }

            for (int i = 0; i < frames; i++) buf[i] = SoftClip(buf[i] * 1.2f);
            return FinalizeMono("pd_particle_drag", buf, SfxRate, 0.78f, seamlessLoop: true);
        }

        /// <summary>
        /// Forward kinetic whoosh + ascending harmonic byte cascade on pinch release / extract launch.
        /// </summary>
        static AudioClip SynthParticleLaunch()
        {
            const float dur = 0.95f;
            int n = (int)(SfxRate * dur);
            var buf = new float[n];
            var rng = new Rng(0x1A01C4u);
            var flt = new SvFilter();
            double pulsePh = 0.0;

            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                float k = t / dur;

                // Clean punchy release pulse.
                float pFreq = Mathf.Lerp(175f, 68f, Mathf.Clamp01(t / 0.14f));
                pulsePh += TwoPi * pFreq / SfxRate;
                float pulse = (float)Math.Sin(pulsePh) * Mathf.Exp(-t * 18f) * 0.48f;

                // Sweeping forward air surge.
                float arch = Mathf.Sin(Mathf.Pow(k, 0.65f) * Mathf.PI);
                float cutoff = Mathf.Lerp(360f, 2450f, arch);
                flt.Process(rng.NextSigned(), SvCoeff(cutoff, SfxRate), 0.36f, out _, out float bp, out _);
                float whooshEnv = Mathf.Clamp01(t / 0.045f) * Mathf.Exp(-k * 2.6f);

                buf[i] = pulse + bp * whooshEnv * 0.78f;
            }

            // Ascending cyber-pentatonic byte sparkle cascade.
            float[] scale = { 587.33f, 880f, 1174.66f, 1318.51f, 1760f, 2349.32f, 2637.02f };
            for (int g = 0; g < 28; g++)
            {
                float frac = g / 28f;
                float gt = 0.015f + frac * 0.62f + rng.Next01() * 0.025f;
                float gDur = 0.028f + rng.Next01() * 0.042f;
                int noteIdx = Mathf.Clamp((int)(frac * scale.Length) + (rng.Next01() > 0.7f ? 1 : 0),
                                          0, scale.Length - 1);
                float gFreq = scale[noteIdx] * (1f + rng.NextSigned() * 0.012f);
                float gAmp = 0.10f + 0.12f * (1f - frac * 0.45f);
                int start = (int)(gt * SfxRate);
                int len = (int)(gDur * SfxRate);
                double ph = 0.0;
                for (int k = 0; k < len && start + k < n; k++)
                {
                    float u = (float)k / len;
                    float win = Mathf.Sin(u * Mathf.PI) * Mathf.Exp(-u * 1.4f);
                    ph += TwoPi * gFreq / SfxRate;
                    buf[start + k] += (float)Math.Sin(ph) * win * gAmp;
                }
            }

            for (int i = 0; i < n; i++) buf[i] = SoftClip(buf[i] * 1.1f);
            return FinalizeMono("pd_particle_launch", buf, SfxRate, 0.84f);
        }

        /// <summary>Deep optic-link world ignition when a 3D splat reveal begins.</summary>
        static AudioClip SynthSceneBoot()
        {
            const float dur = 0.82f;
            int n = (int)(SfxRate * dur);
            var buf = new float[n];
            var rng = new Rng(0xB007001u);
            var flt = new SvFilter();
            double subPh = 0.0, tonePh = 0.0;

            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                float k = t / dur;

                // Warm low ignition bloom.
                float subFreq = t < 0.18f
                    ? Mathf.Lerp(46f, 82f, t / 0.18f)
                    : Mathf.Lerp(82f, 55f, (t - 0.18f) / (dur - 0.18f));
                subPh += TwoPi * subFreq / SfxRate;
                float subEnv = Mathf.Clamp01(t / 0.035f) * Mathf.Exp(-k * 2.5f);
                float sub = (float)Math.Sin(subPh) * subEnv * 0.70f;

                // Rising resonant holographic chord sweep.
                float toneFreq = Mathf.Lerp(165f, 330f, Mathf.Pow(k, 0.7f));
                tonePh += TwoPi * toneFreq / SfxRate;
                float harm = ((float)Math.Sin(tonePh) + 0.45f * (float)Math.Sin(tonePh * 1.5)) * subEnv * 0.28f;

                // Brief digital optic-sync shimmer burst.
                float cutoff = Mathf.Lerp(600f, 3000f, k);
                flt.Process(rng.NextSigned(), SvCoeff(cutoff, SfxRate), 0.35f, out _, out float bp, out _);
                float glitchGate = t < 0.22f ? (0.4f + 0.6f * Mathf.Abs(Mathf.Sin(t * 95f))) : 0.45f;
                float air = bp * glitchGate * Mathf.Clamp01(t / 0.02f) * Mathf.Exp(-k * 2.8f) * 0.45f;

                buf[i] = SoftClip((sub + harm + air) * 1.15f);
            }
            return FinalizeMono("pd_scene_boot", buf, SfxRate, 0.84f);
        }

        /// <summary>
        /// 4 s seamless loop for active 3D splat rendering: harmonic volumetric scanline wave +
        /// telemetry sparkle, modulated in real time by reveal progress and glitch curve.
        /// </summary>
        static AudioClip SynthSceneBuildLoop()
        {
            const float dur = 4f;
            int frames = (int)(SfxRate * dur);
            int xfade = SfxRate / 2;
            float[] scanAir = SeamlessFilteredNoise(frames, xfade, SfxRate, 1750f, 0.34f, true, 0x5CA1001u);
            var buf = new float[frames];
            double invFrames = 1.0 / frames;

            for (int i = 0; i < frames; i++)
            {
                double u = i * invFrames;
                double w = TwoPi * u;
                // 14 Hz volumetric scanline pulse (56 cycles / 4 s = exact integer wrap).
                float scanMod = 0.72f + 0.28f * (float)Math.Sin(w * 56.0);
                float slowMod = 0.80f + 0.20f * (float)Math.Sin(w * 4.0);

                float pad = (float)Math.Sin(w * 440.0) * 0.24f * slowMod        // 110 Hz
                          + (float)Math.Sin(w * 880.0 + 0.4) * 0.16f            // 220 Hz
                          + (float)Math.Sin(w * 1320.0 + 0.9) * 0.12f * scanMod // 330 Hz
                          + (float)Math.Sin(w * 2200.0 + 1.5) * 0.065f * scanMod // 550 Hz
                          + (float)Math.Sin(w * 3520.0) * 0.035f * scanMod;     // 880 Hz

                buf[i] = pad + scanAir[i] * (0.28f * scanMod);
            }

            // Telemetry scan micro-pings wrapped cleanly across loop boundary.
            var rng = new Rng(0x5CA1002u);
            for (int g = 0; g < 64; g++)
            {
                int start = (int)(rng.Next01() * frames);
                int len = (int)((0.008f + rng.Next01() * 0.014f) * SfxRate);
                float freq = 1400f + rng.Next01() * 2800f;
                float amp = 0.04f + rng.Next01() * 0.055f;
                double ph = 0.0;
                for (int k = 0; k < len; k++)
                {
                    float win = 0.5f - 0.5f * Mathf.Cos((float)k / len * Mathf.PI * 2f);
                    ph += TwoPi * freq / SfxRate;
                    buf[(start + k) % frames] += (float)Math.Sin(ph) * win * amp;
                }
            }

            for (int i = 0; i < frames; i++) buf[i] = SoftClip(buf[i] * 1.15f);
            return FinalizeMono("pd_scene_build", buf, SfxRate, 0.78f, seamlessLoop: true);
        }

        /// <summary>Warm suspended resolution chord + soft optic-lock ping when a 3D scene settles.</summary>
        static AudioClip SynthSceneLock()
        {
            const float dur = 0.68f;
            int n = (int)(SfxRate * dur);
            var buf = new float[n];
            // Open Dsus2/5 voicing (D4, A4, E5, A5) + crisp high lock ping (A6).
            float[] freqs = { 293.66f, 440f, 659.25f, 880f };
            float[] amps  = { 0.34f,   0.30f, 0.22f,  0.14f };
            double[] ph = new double[freqs.Length];
            double pingPh = 0.0;

            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                float atk = Mathf.Clamp01(t / 0.012f);
                float dec = Mathf.Exp(-t * 5.2f);
                float sum = 0f;
                for (int c = 0; c < freqs.Length; c++)
                {
                    ph[c] += TwoPi * freqs[c] / SfxRate;
                    sum += (float)Math.Sin(ph[c]) * amps[c];
                }
                pingPh += TwoPi * 1760f / SfxRate;
                float ping = (float)Math.Sin(pingPh) * Mathf.Exp(-t * 42f) * Mathf.Clamp01(t / 0.002f) * 0.24f;
                buf[i] = SoftClip((sum * atk * dec + ping) * 1.15f);
            }
            return FinalizeMono("pd_scene_lock", buf, SfxRate, 0.76f);
        }

        /// <summary>De-rez collapse for purging or switching out a live 3D scene.</summary>
        static AudioClip SynthScenePurge()
        {
            const float dur = 0.72f;
            int n = (int)(SfxRate * dur);
            var buf = new float[n];
            var rng = new Rng(0xDE2E201u);
            var flt = new SvFilter();
            double subPh = 0.0, gritPh = 0.0;

            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                float k = t / dur;

                // Descending vacuum sub-drop.
                float subFreq = Mathf.Lerp(118f, 36f, Mathf.Pow(k, 0.75f));
                subPh += TwoPi * subFreq / SfxRate;
                float sub = (float)Math.Sin(subPh) * Mathf.Clamp01(t / 0.015f) * Mathf.Exp(-k * 2.8f) * 0.62f;

                // Disintegrating downward static sweep with glitch chop.
                float cutoff = Mathf.Lerp(2700f, 190f, Mathf.Pow(k, 0.65f));
                flt.Process(rng.NextSigned(), SvCoeff(cutoff, SfxRate), 0.36f, out _, out float bp, out _);
                float chop = 0.55f + 0.45f * Mathf.Sign(Mathf.Sin(t * (115f - 70f * k)));
                float dust = bp * chop * Mathf.Exp(-k * 2.4f) * 0.68f;

                // Descending bit-crushed cyber tone.
                float gFreq = Mathf.Lerp(620f, 125f, k * k);
                gritPh += TwoPi * gFreq / SfxRate;
                float rawTone = (float)Math.Sin(gritPh);
                float stepped = Mathf.Round(rawTone * 4f) * 0.25f;
                float grit = stepped * Mathf.Exp(-k * 3.6f) * 0.24f;

                buf[i] = SoftClip((sub + dust + grit) * 1.15f);
            }
            return FinalizeMono("pd_scene_purge", buf, SfxRate, 0.84f);
        }

        /// <summary>Soft descending chirp when a pinch pull is cancelled before release.</summary>
        static AudioClip SynthPullCancel()
        {
            const float dur = 0.22f;
            int n = (int)(SfxRate * dur);
            var buf = new float[n];
            double ph = 0.0;
            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                float k = t / dur;
                float freq = Mathf.Lerp(660f, 260f, k);
                ph += TwoPi * freq / SfxRate;
                float env = Mathf.Clamp01(t / 0.005f) * Mathf.Exp(-k * 4.2f);
                buf[i] = (float)Math.Sin(ph) * env;
            }
            return FinalizeMono("pd_pull_cancel", buf, SfxRate, 0.70f);
        }

        /// <summary>Harmonic magnetic catch chime when a second hand pinches into the particle ball.</summary>
        static AudioClip SynthCloudCatch()
        {
            const float dur = 0.19f;
            int n = (int)(SfxRate * dur);
            var buf = new float[n];
            double ph1 = 0.0, ph2 = 0.0, subPh = 0.0;
            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                float k = t / dur;
                float atk = Mathf.Clamp01(t / 0.005f);
                float f1 = Mathf.Lerp(520f, 780f, Mathf.Pow(k, 0.55f));
                float f2 = f1 * 1.5f;
                ph1 += TwoPi * f1 / SfxRate;
                ph2 += TwoPi * f2 / SfxRate;
                subPh += TwoPi * 195f / SfxRate;
                float chime = ((float)Math.Sin(ph1) * 0.55f + (float)Math.Sin(ph2) * 0.30f) * Mathf.Exp(-t * 16f);
                float hum = (float)Math.Sin(subPh) * Mathf.Exp(-t * 24f) * 0.32f;
                buf[i] = SoftClip((chime + hum) * atk * 1.15f);
            }
            return FinalizeMono("pd_cloud_catch", buf, SfxRate, 0.74f);
        }

        /// <summary>Elastic rising magnetic zip when a released split cloud slingshots back.</summary>
        static AudioClip SynthCloudMagnetZip()
        {
            const float dur = 0.25f;
            int n = (int)(SfxRate * dur);
            var buf = new float[n];
            var rng = new Rng(0x5B29A14Du);
            var flt = new SvFilter();
            double ph = 0.0, ph2 = 0.0;
            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                float k = t / dur;
                float atk = Mathf.Clamp01(t / 0.008f);
                float env = atk * Mathf.Exp(-k * 2.5f);
                float freq = Mathf.Lerp(210f, 920f, k * k);
                ph += TwoPi * freq / SfxRate;
                ph2 += TwoPi * (freq * 1.498f) / SfxRate;
                float cutoff = Mathf.Lerp(450f, 3400f, k);
                flt.Process(rng.NextSigned(), SvCoeff(cutoff, SfxRate), 0.26f, out _, out float bp, out _);
                float tone = ((float)Math.Sin(ph) * 0.52f + (float)Math.Sin(ph2) * 0.24f);
                buf[i] = SoftClip((tone + bp * 0.42f) * env * 1.2f);
            }
            return FinalizeMono("pd_cloud_magnet_zip", buf, SfxRate, 0.78f);
        }

        /// <summary>Resonant magnetic snap-lock when the returning cloud merges into the surviving hand.</summary>
        static AudioClip SynthCloudMagnetLock()
        {
            const float dur = 0.23f;
            int n = (int)(SfxRate * dur);
            var buf = new float[n];
            double thumpPh = 0.0, ring1 = 0.0, ring2 = 0.0;
            for (int i = 0; i < n; i++)
            {
                float t = (float)i / SfxRate;
                float atk = Mathf.Clamp01(t / 0.003f);
                float thumpF = Mathf.Lerp(175f, 68f, Mathf.Clamp01(t / 0.09f));
                thumpPh += TwoPi * thumpF / SfxRate;
                float thump = (float)Math.Sin(thumpPh) * Mathf.Exp(-t * 28f) * 0.65f;
                ring1 += TwoPi * 660f / SfxRate;
                ring2 += TwoPi * 990f / SfxRate;
                float chime = ((float)Math.Sin(ring1) * 0.42f + (float)Math.Sin(ring2) * 0.28f)
                              * Mathf.Exp(-t * 14f) * (1f + 0.18f * Mathf.Sin(t * 70f));
                buf[i] = SoftClip((thump + chime) * atk * 1.15f);
            }
            return FinalizeMono("pd_cloud_magnet_lock", buf, SfxRate, 0.78f);
        }
    }
}
