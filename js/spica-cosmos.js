/*! Spica theme · © 2026 Cedric / 织星 · https://github.com/misterrabbit0w0/misterrabbit0w0.github.io · MIT */
/**
 * Spica Cosmos v4.2 — High-Performance 3D Volumetric Binary Sculpture + Natural Two-Body Gravity
 *
 * Rendering Pipeline Architecture (Optimized for silky 60-120fps on Retina & Mobile GPUs):
 *  - Packed 32-bit HDR FBOs (R11F_G11F_B10F with automatic RGBA16F -> RGBA8 fallback, 50% less bandwidth)
 *  - Pass 1 (Half-Res Volumetric FBO: 0.5w x 0.5h, 4x fewer fragments!):
 *      6-step Beer-Lambert ellipsoid raymarch, 2-tap tileable spiral advection, frame-constant mat3 uniforms,
 *      and bounding-sphere early reject on the 3D tidal veil (~10x faster volumetric pass!)
 *  - Pass 2A (Full-Res Crisp Retina Starfield: ~195k desktop / ~64k mobile stars):
 *      Hardware TBDR gl.clear(0), single 36-byte interleaved VBO (Uint8 normalized RGB), hoisted mat3/bridge
 *      uniforms, fast sphere-cull before dust textureLod, Nyquist flicker-free pixel-space Gaussian sprites
 *  - Pass 2B (Live Stardust & Click Comets — Single Interleaved Dynamic VBO):
 *      Pure central two-body Newtonian gravity (Velocity Verlet, zero artificial tornado swirl or heavy drag!)
 *  - Pass 3 (Split-Source 5-Tap Bloom Prefilter -> Dual Kawase Blur):
 *      1 tap half-res nebula + 4-tap exact 4x4 full-res stars -> zero bloom fireflies at ~45% fewer taps
 *  - Pass 4 (Deferred HDR ACES Filmic Composite):
 *      Combines half-res volumetric nebula + full-res crisp stars + dual bloom in a single pass
 */
(function () {
  'use strict';

  const FULLSCREEN_VERT = `#version 300 es
  layout(location = 0) in vec2 a_pos;
  out vec2 v_uv;
  void main() {
    v_uv = a_pos * 0.5 + 0.5;
    gl_Position = vec4(a_pos, 0.0, 1.0);
  }`;

  /* ── Shared GLSL Math Snippet (Compact & Fast — Frame-Constant Matrices Hoisted to Uniforms!) ── */
  const SHARED_MATH_GLSL = `
  vec2 rot2(vec2 p, float a) {
    float c = cos(a), s = sin(a);
    return vec2(p.x * c - p.y * s, p.x * s + p.y * c);
  }

  float diskWarp(vec2 xz, float rMax, float isPrimary) {
    float r = length(xz);
    float rn = clamp(r / rMax, 0.0, 1.0);
    float ang = atan(xz.y, xz.x);
    float amp = isPrimary > 0.5 ? 0.22 : 0.14;
    return amp * pow(rn, 1.65) * sin(ang + (isPrimary > 0.5 ? 0.35 : -0.55));
  }

  vec3 bezier3(vec3 p0, vec3 p1, vec3 p2, vec3 p3, float t) {
    float u = 1.0 - t;
    return u*u*u*p0 + 3.0*u*u*t*p1 + 3.0*u*t*t*p2 + t*t*t*p3;
  }

  vec3 bezier3Tangent(vec3 p0, vec3 p1, vec3 p2, vec3 p3, float t) {
    float u = 1.0 - t;
    return 3.0*u*u*(p1 - p0) + 6.0*u*t*(p2 - p1) + 3.0*t*t*(p3 - p2);
  }
  `;

  /* ── Pass 1 (Half-Res FBO): 6-Step 3D Volumetric Binary Galaxies + Early-Culled Tidal Veil ── */
  const NEBULA_FRAG = `#version 300 es
  precision highp float;

  uniform sampler2D u_noise;
  uniform vec2  u_res;
  uniform float u_time;
  uniform vec3  u_ro;
  uniform vec3  u_right;
  uniform vec3  u_up;
  uniform vec3  u_forward;
  uniform float u_fov;
  uniform float u_camDist;
  uniform float u_yOffset;
  uniform vec3  u_posA;
  uniform vec3  u_posB;
  uniform mat3  u_invMatA;
  uniform mat3  u_invMatB;
  uniform vec3  u_bp0;
  uniform vec3  u_bp1;
  uniform vec3  u_bp2;
  uniform vec3  u_bp3;
  uniform vec3  u_bMid;
  uniform float u_rotA;
  uniform float u_rotB;
  uniform vec3  u_cursorPos;
  uniform float u_cursorStr;
  uniform float u_breathA;
  uniform float u_breathB;
  uniform float u_bridgePulse;
  uniform float u_accent;
  uniform float u_ignition;
  uniform float u_dive;

  out vec4 fragColor;
  ${SHARED_MATH_GLSL}

  struct VolResult {
    vec3 emit;
    vec3 trans;
  };

  VolResult marchGalaxyVolume(
    vec3 ro, vec3 rd, vec3 pos, mat3 invMat, float rMax, float hBound,
    float twistRate, float rotAng, float isPrimary, float breath
  ) {
    VolResult res;
    res.emit = vec3(0.0);
    res.trans = vec3(1.0);

    vec3 lo = invMat * (ro - pos);
    vec3 ld = invMat * rd;

    float rBound = rMax * 1.22;
    vec3 invR = vec3(1.0 / rBound, 1.0 / hBound, 1.0 / rBound);
    vec3 so = lo * invR;
    vec3 sd = ld * invR;
    float A = dot(sd, sd);
    float B = dot(so, sd);
    float C = dot(so, so) - 1.0;
    float disc = B * B - A * C;

    float breathGlow = 1.0 + (breath - 0.5) * 0.22;
    vec3 acc = vec3(0.0);
    vec3 T = vec3(1.0);

    if (disc > 0.0) {
      float sq = sqrt(disc);
      float t0 = max((-B - sq) / A, 0.5);
      float t1 = (-B + sq) / A;

      if (t1 > t0) {
        const int STEPS = 6;
        float dt = (t1 - t0) / float(STEPS);

        // Seamlessly periodic GL_REPEAT texture -> exact integer UV wrap (2 taps/step, zero jump forever!)
        float fMul = isPrimary > 0.5 ? 1.0 : 1.28;
        vec2 flow1 = fract(vec2(0.0036, -0.0024) * fMul * u_time);
        vec2 flow2 = fract(vec2(-0.0026, 0.0018) * fMul * u_time);

        vec3 cWarmInner = vec3(1.00, 0.84, 0.64);
        vec3 cPearl     = vec3(0.84, 0.90, 1.00);
        vec3 cSpicaBlue = vec3(0.32, 0.60, 1.00);
        vec3 cVelvet    = vec3(0.16, 0.19, 0.48);
        vec3 cSakura    = vec3(1.00, 0.36, 0.68);
        vec3 extCoeff   = vec3(1.12, 1.78, 2.34);

        float phaseOffset = isPrimary > 0.5 ? 0.0 : -1.55;
        float scaleUV = isPrimary > 0.5 ? 0.185 : 0.31;
        float rxBulge = isPrimary > 0.5 ? 1.02 : 0.60;
        float ryBulge = isPrimary > 0.5 ? 0.50 : 0.32;
        float invBreathScale = 1.0 / (1.0 + (breath - 0.5) * 0.026);
        float cRot = cos(-rotAng), sRot = sin(-rotAng);

        for (int i = 0; i < STEPS; i++) {
          float t = t0 + (float(i) + 0.5) * dt;
          vec3 p = lo + ld * t;

          vec3 sp = p * invR;
          float boundFade = smoothstep(1.0, 0.18, dot(sp, sp));
          if (boundFade <= 0.001) continue;

          vec2 baseXZ = vec2(p.x * cRot - p.z * sRot, p.x * sRot + p.z * cRot) * invBreathScale;
          float r = length(baseXZ);
          float rn = clamp(r / rMax, 0.0, 1.0);

          float yEff = p.y - diskWarp(baseXZ, rMax, isPrimary);
          float hDisk = (isPrimary > 0.5 ? 0.15 : 0.11) + (isPrimary > 0.5 ? 0.24 : 0.17) * pow(rn, 1.35);
          float hDust = hDisk * 0.44;
          float vDisk = exp(-0.5 * (yEff * yEff) / (hDisk * hDisk));
          float vDust = exp(-0.5 * (yEff * yEff) / (hDust * hDust));

          float qb = length(vec2(r / rxBulge, p.y / ryBulge));
          vec3 bulgeEmit = vec3(0.0);
          if (qb < 2.6) {
            float nuc   = exp(-pow(qb * 2.85, 1.38)) * 1.18;
            float inner = exp(-pow(qb * 1.62, 1.42)) * 0.34;
            bulgeEmit = (vec3(1.00, 0.96, 0.90) * nuc + vec3(1.00, 0.76, 0.52) * inner)
                      * (isPrimary > 0.5 ? 1.08 : 1.16) * breathGlow * boundFade;
          }

          vec3 diskEmit = vec3(0.0);
          float sigmaDust = 0.0;

          if (r < rMax * 1.12 && (vDisk > 0.01 || vDust > 0.01)) {
            float ang = atan(baseXZ.y, baseXZ.x);
            float logR = log(r + 0.40);
            vec2 spUV = rot2(baseXZ, logR * twistRate * 0.76) * scaleUV;

            vec4 n1 = texture(u_noise, spUV + flow1);
            vec2 warp = (n1.rg - 0.5) * 0.16;
            vec4 n2 = texture(u_noise, spUV * 2.35 + warp + vec2(0.27, 0.61) + flow2);

            float innerSmooth = smoothstep(0.04, 0.16, rn);
            float basePhase = 2.0 * (ang + phaseOffset + logR * twistRate);
            float turb = (n1.r - 0.5) * 1.38 + (n2.g - 0.5) * 0.70;
            float arm = 0.5 + 0.5 * cos(basePhase + turb);
            float spur = 0.5 + 0.5 * cos(basePhase * 2.0 + 1.15 + (n2.r - 0.5) * 2.1);
            float armRidge = mix(0.46, mix(0.08, 1.0, pow(arm, 1.72)) + 0.24 * pow(spur, 2.35) * smoothstep(0.14, 0.60, rn), innerSmooth);

            float dustPhase = basePhase + 0.54 + (n1.g - 0.5) * 1.48 + (n2.r - 0.5) * 0.80;
            float dustMain = pow(0.5 + 0.5 * cos(dustPhase), 2.35);
            float dustSpur = pow(0.5 + 0.5 * cos(basePhase * 2.0 + 1.85 + (n2.g - 0.5) * 2.2), 2.9) * 0.42;
            float filament = smoothstep(0.24, 0.82, n2.b * 0.65 + n1.b * 0.35);
            float dustEnv = smoothstep(0.05, 0.18, rn) * pow(max(0.0, 1.0 - rn), 0.72);
            sigmaDust = (dustMain * 0.96 + dustSpur + 0.10 * n2.b) * filament * dustEnv * vDust * boundFade * (isPrimary > 0.5 ? 2.45 : 2.20);

            float diskEnv = smoothstep(1.0, 0.04, rn) * pow(max(0.0, 1.0 - rn), 1.24);
            float fineCloud = smoothstep(0.20, 0.88, n1.r * 0.45 + n2.g * 0.35 + n2.a * 0.20);
            float starSheet = diskEnv * armRidge * (0.42 + 0.58 * fineCloud) * vDisk * boundFade;

            vec3 radialCol = mix(cWarmInner, mix(cVelvet, cSpicaBlue, pow(arm, 1.15)), smoothstep(0.08, 0.38, rn));
            radialCol = mix(radialCol, cPearl, pow(arm, 2.1) * (0.46 + 0.36 * n2.a) * smoothstep(0.12, 0.54, rn));

            float knotNoise = smoothstep(0.62, 0.92, n2.a * 0.62 + n1.a * 0.38);
            float h2Beads = diskEnv * innerSmooth * pow(arm, 3.3) * pow(knotNoise, 1.55) * smoothstep(0.12, 0.30, rn) * smoothstep(0.92, 0.46, rn) * vDisk * boundFade;

            float armBreath = 1.0 + (breath - 0.5) * 0.18 * (0.4 + 0.6 * pow(arm, 1.4));
            diskEmit = (radialCol * starSheet * 0.44 + cSakura * h2Beads * 0.88) * armBreath;

            if (u_cursorStr > 0.005) {
              vec3 worldPt = ro + rd * t;
              vec3 dc = worldPt - u_cursorPos;
              float d2c = dot(dc, dc);
              float spread = 2.4 + 4.8 * (n1.r * 0.55 + n2.g * 0.45);
              float cLift = exp(-d2c / spread) * (0.45 + 0.55 * n2.a) * u_cursorStr;
              diskEmit += mix(cPearl, cSakura, 0.58) * (starSheet * 0.88 + 0.05 * diskEnv * vDisk * boundFade) * cLift * 0.58;
            }
          }

          vec3 tauStep = sigmaDust * dt * extCoeff;
          vec3 stepExt = exp(-tauStep);
          vec3 integ = mix(vec3(1.0), (vec3(1.0) - stepExt) / max(tauStep, vec3(0.0005)), step(vec3(0.0005), tauStep));
          acc += T * (diskEmit + bulgeEmit) * dt * integ;
          T *= stepExt;
        }
      }
    }

    vec3 oc = pos - ro;
    float tClosest = max(dot(oc, rd), 0.5);
    float dPerp = length(ro + rd * tClosest - pos);
    float haloR = isPrimary > 0.5 ? 2.15 : 1.32;
    float polarAura = exp(-pow(dPerp / haloR, 1.65)) * 0.024 * breathGlow;
    vec3 auraCol = isPrimary > 0.5
      ? mix(vec3(0.95, 0.68, 0.56), vec3(0.32, 0.52, 0.96), smoothstep(0.25, haloR * 1.15, dPerp))
      : mix(vec3(1.00, 0.50, 0.76), vec3(0.42, 0.62, 1.00), smoothstep(0.20, haloR * 1.15, dPerp));

    res.emit = (acc + auraCol * polarAura) * (1.0 + 0.16 * u_accent);
    res.trans = T;
    return res;
  }

  // Bounding-sphere early-culled 12-step 3D volumetric tidal veil (skips ~85% of empty screen pixels!)
  vec3 sampleTidalVeil(vec3 ro, vec3 rd) {
    vec3 om = u_bMid - ro;
    float tm = max(dot(om, rd), 0.5);
    vec3 dMid = om - rd * tm;
    if (dot(dMid, dMid) > 13.5) return vec3(0.0);

    vec3 acc = vec3(0.0);
    for (int i = 1; i <= 12; i++) {
      float ti = float(i) / 13.0;
      vec3 cPt = bezier3(u_bp0, u_bp1, u_bp2, u_bp3, ti);
      vec3 oc = cPt - ro;
      float tRay = max(dot(oc, rd), 0.5);
      float d = length(oc - rd * tRay);

      float width = 0.44 + 0.16 * sin(ti * 3.14159265);
      float wBell = pow(sin(ti * 3.14159265), 1.25);
      float g = exp(-pow(d / width, 1.85)) * wBell;
      if (g > 0.0015) {
        float nFlow = texture(u_noise, vec2(ti * 2.1 - u_time * 0.042, d * 0.38 + 0.15)).r;
        float cWake = exp(-dot(cPt - u_cursorPos, cPt - u_cursorPos) / 4.8) * u_cursorStr;
        float dPulse = abs(ti - u_bridgePulse);
        dPulse = min(dPulse, 1.0 - dPulse);
        float pulseGlow = exp(-dPulse * dPulse * 24.0) * 0.55;
        vec3 cRibbon = mix(vec3(0.46, 0.72, 1.00), vec3(1.00, 0.48, 0.78), smoothstep(0.15, 0.85, ti));
        acc += cRibbon * g * (0.0145 + 0.0135 * nFlow + 0.018 * pulseGlow + 0.025 * cWake);
      }
    }
    return acc * (1.0 + 0.18 * u_accent);
  }

  void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);
    uv.y -= u_yOffset * (1.0 - u_dive);

    vec3 rd = normalize(u_forward * u_fov + uv.x * u_right + uv.y * u_up);

    vec2 scr = gl_FragCoord.xy / u_res - 0.5;
    float skyBreath = 1.0 + (u_breathA - 0.5) * 0.10;
    vec3 sky = mix(vec3(0.0068, 0.0046, 0.0140) * skyBreath, vec3(0.0018, 0.0014, 0.0038), smoothstep(0.0, 0.86, length(scr)));

    VolResult volA = marchGalaxyVolume(u_ro, rd, u_posA, u_invMatA, 3.75, 1.65, 2.45, u_rotA, 1.0, u_breathA);
    VolResult volB = marchGalaxyVolume(u_ro, rd, u_posB, u_invMatB, 2.15, 1.12, 2.25, u_rotB, 0.0, u_breathB);
    vec3 veil = sampleTidalVeil(u_ro, rd);

    float depthA = mix(1.08, 0.90, smoothstep(-5.5, 5.5, dot(u_posA - u_ro, u_forward) - u_camDist));
    float depthB = mix(1.08, 0.90, smoothstep(-5.5, 5.5, dot(u_posB - u_ro, u_forward) - u_camDist));

    float zA = dot(u_posA - u_ro, u_forward);
    float zB = dot(u_posB - u_ro, u_forward);
    vec3 col = sky;
    if (zA < zB) {
      col = col * volB.trans + volB.emit * depthB;
      col += veil;
      col = col * volA.trans + volA.emit * depthA;
    } else {
      col = col * volA.trans + volA.emit * depthA;
      col += veil;
      col = col * volB.trans + volB.emit * depthB;
    }

    fragColor = vec4(max(col * u_ignition, 0.0), 1.0);
  }`;

  /* ── Pass 2A (Full-Res Crisp Retina): ~195k Interleaved 3D Stars + Hoisted Mat3 + Fast Sphere-Reject Dust ── */
  const COSMOS_VERT = `#version 300 es
  precision highp float;

  layout(location = 0) in vec4 a_p0;
  layout(location = 1) in vec4 a_p1;
  layout(location = 2) in vec4 a_col; // Normalized Uint8 RGBA (36B interleaved vertex!)

  uniform sampler2D u_noise;
  uniform vec2  u_res;
  uniform float u_dpr;
  uniform float u_time;
  uniform vec3  u_ro;
  uniform vec3  u_right;
  uniform vec3  u_up;
  uniform vec3  u_forward;
  uniform float u_fov;
  uniform float u_camDist;
  uniform float u_yOffset;
  uniform vec3  u_posA;
  uniform vec3  u_posB;
  uniform mat3  u_matA;
  uniform mat3  u_invMatA;
  uniform mat3  u_matB;
  uniform mat3  u_invMatB;
  uniform vec3  u_bp0;
  uniform vec3  u_bp1;
  uniform vec3  u_bp2;
  uniform vec3  u_bp3;
  uniform float u_rotA;
  uniform float u_rotB;
  uniform vec3  u_cursorPos;
  uniform float u_cursorStr;
  uniform float u_breathA;
  uniform float u_breathB;
  uniform float u_bridgePulse;
  uniform float u_accent;
  uniform float u_ignition;
  uniform float u_dive;

  out vec3  v_color;
  out float v_alpha;
  out float v_gaussK;
  ${SHARED_MATH_GLSL}

  float evalDiskDustTau(vec2 baseXZ, float rMax, float twistRate, float cosInc, float isPrimary) {
    float r = length(baseXZ);
    if (r > rMax * 1.12) return 0.0;

    float rn = clamp(r / rMax, 0.0, 1.0);
    float ang = atan(baseXZ.y, baseXZ.x);
    float logR = log(r + 0.40);

    float scaleUV = isPrimary > 0.5 ? 0.185 : 0.31;
    vec2 spUV = rot2(baseXZ, logR * twistRate * 0.76) * scaleUV;
    vec2 drift = vec2(u_time * 0.004, -u_time * 0.0028);

    vec4 n1 = textureLod(u_noise, spUV + drift, 0.0);
    vec2 warp = (n1.rg - 0.5) * 0.15;
    vec4 n2 = textureLod(u_noise, spUV * 2.30 + warp + vec2(0.27, 0.61) - drift * 0.55, 0.0);

    float phaseOffset = isPrimary > 0.5 ? 0.0 : -1.55;
    float basePhase = 2.0 * (ang + phaseOffset + logR * twistRate);
    float dustMainPhase = basePhase + 0.54 + (n1.g - 0.5) * 1.45 + (n2.r - 0.5) * 0.78;
    float dustMain = pow(0.5 + 0.5 * cos(dustMainPhase), 2.30);
    float dustSpur = pow(0.5 + 0.5 * cos(basePhase * 2.0 + 1.85 + (n2.g - 0.5) * 2.2), 2.8) * 0.38;
    float filament = smoothstep(0.26, 0.84, n2.b);
    float dustEnv = smoothstep(0.06, 0.20, rn) * pow(max(0.0, 1.0 - rn), 0.72);
    float pathFactor = clamp(1.0 / max(cosInc, 0.32), 1.0, 2.45);
    float faceFade = smoothstep(0.04, 0.18, cosInc);

    return (dustMain * 0.92 + dustSpur + 0.10 * n2.b) * filament * dustEnv * (isPrimary > 0.5 ? 1.28 : 1.15) * pathFactor * faceFade;
  }

  vec3 computePlaneTransmittance(
    float starDist, vec3 rd, vec3 galPos, vec3 galN, mat3 invMat,
    float rMax, float rMaxSq, float twist, float rotAng, float isPrimary
  ) {
    float den = dot(rd, galN);
    if (abs(den) <= 0.02) return vec3(1.0);
    float tPlane = dot(galPos - u_ro, galN) / den;
    if (tPlane <= 0.5 || tPlane >= starDist + 0.30) return vec3(1.0);

    vec3 dHit = u_ro + rd * tPlane - galPos;
    // Fast world-space sphere cull -> skips invMat + atan + log + 2x textureLod for >85% of non-overlapping stars!
    if (dot(dHit, dHit) > rMaxSq) return vec3(1.0);

    vec3 loc = invMat * dHit;
    vec2 baseXZ = rot2(loc.xz, -rotAng);
    float tau = evalDiskDustTau(baseXZ, rMax, twist, abs(den), isPrimary);
    if (tau <= 0.001) return vec3(1.0);

    float depthBehind = smoothstep(-0.28, 0.42, starDist - tPlane);
    return exp(-tau * depthBehind * vec3(0.95, 1.52, 2.08));
  }

  void main() {
    float role   = a_p1.z;
    float sizePx = a_p1.x;
    float alpha  = a_p1.y * u_ignition;
    vec3  col    = a_col.rgb;
    vec3  worldPos;

    if (role > 3.5) {
      float shellR = a_p0.x;
      float phi    = a_p0.y;
      float cosT   = a_p0.z;
      float sinT   = sqrt(max(0.0, 1.0 - cosT * cosT));
      worldPos = vec3(sinT * cos(phi), cosT, sinT * sin(phi)) * shellR;
    } else if (role < 0.8) {
      float bScale = 1.0 + (u_breathA - 0.5) * 0.026;
      float bGlow  = 1.0 + (u_breathA - 0.5) * 0.18;
      if (role < 0.15) {
        float r = a_p0.x * bScale;
        float ang = a_p0.y + u_rotA;
        vec2 xz = vec2(r * cos(ang), r * sin(ang));
        float y = a_p0.z + diskWarp(xz, 3.75, 1.0);
        worldPos = u_posA + u_matA * vec3(xz.x, y, xz.y);
        col *= mix(1.0, bGlow, 0.55);
      } else if (role < 0.35) {
        float r = a_p0.x;
        float ang = a_p0.y - u_time * a_p0.w + u_rotA;
        worldPos = u_posA + u_matA * vec3(r * cos(ang), a_p0.z, r * sin(ang));
        col *= bGlow;
      } else if (role < 0.55) {
        float u = fract(a_p0.x + u_time * a_p0.w);
        float r = (0.07 + pow(u, 1.16) * 0.93) * 3.75 * bScale;
        float ang = a_p0.y - log(r + 0.40) * 2.45 + u_rotA;
        vec2 xz = vec2(r * cos(ang), r * sin(ang));
        float y = a_p0.z * (0.08 + 0.19 * pow(u, 1.25)) + diskWarp(xz, 3.75, 1.0);
        worldPos = u_posA + u_matA * vec3(xz.x, y, xz.y);
        alpha *= smoothstep(0.0, 0.14, u) * smoothstep(1.0, 0.80, u);
        col *= mix(1.0, bGlow, 0.65);
      } else {
        float r = a_p0.x * bScale;
        float ang = a_p0.y - u_time * a_p0.w + u_rotA;
        worldPos = u_posA + u_matA * vec3(r * cos(ang), a_p0.z, r * sin(ang));
      }
    } else if (role < 1.8) {
      float bScale = 1.0 + (u_breathB - 0.5) * 0.030;
      float bGlow  = 1.0 + (u_breathB - 0.5) * 0.22;
      if (role < 1.15) {
        float r = a_p0.x * bScale;
        float ang = a_p0.y + u_rotB;
        vec2 xz = vec2(r * cos(ang), r * sin(ang));
        float y = a_p0.z + diskWarp(xz, 2.15, 0.0);
        worldPos = u_posB + u_matB * vec3(xz.x, y, xz.y);
        col *= mix(1.0, bGlow, 0.55);
      } else if (role < 1.35) {
        float r = a_p0.x;
        float ang = a_p0.y - u_time * a_p0.w + u_rotB;
        worldPos = u_posB + u_matB * vec3(r * cos(ang), a_p0.z, r * sin(ang));
        col *= bGlow;
      } else if (role < 1.55) {
        float u = fract(a_p0.x + u_time * a_p0.w);
        float r = (0.07 + pow(u, 1.16) * 0.93) * 2.15 * bScale;
        float ang = a_p0.y - log(r + 0.40) * 2.25 + 1.55 + u_rotB;
        vec2 xz = vec2(r * cos(ang), r * sin(ang));
        float y = a_p0.z * (0.07 + 0.16 * pow(u, 1.25)) + diskWarp(xz, 2.15, 0.0);
        worldPos = u_posB + u_matB * vec3(xz.x, y, xz.y);
        alpha *= smoothstep(0.0, 0.14, u) * smoothstep(1.0, 0.80, u);
        col *= mix(1.0, bGlow, 0.65);
      } else {
        float r = a_p0.x * bScale;
        float ang = a_p0.y - u_time * a_p0.w + u_rotB;
        worldPos = u_posB + u_matB * vec3(r * cos(ang), a_p0.z, r * sin(ang));
      }
    } else {
      float t = fract(a_p0.x + u_time * a_p0.w);
      vec3 center = bezier3(u_bp0, u_bp1, u_bp2, u_bp3, t);
      vec3 tang   = normalize(bezier3Tangent(u_bp0, u_bp1, u_bp2, u_bp3, t));
      vec3 n1     = normalize(cross(tang, vec3(0.0, 1.0, 0.0) + vec3(0.001)));
      vec3 n2     = cross(tang, n1);

      float width = 0.62 - 0.18 * sin(t * 3.14159265);
      float twist = t * 2.4 + u_time * 0.12;
      float cT = cos(twist), sT = sin(twist);
      float s1 = a_p0.y * cT - a_p0.z * sT;
      float s2 = a_p0.y * sT + a_p0.z * cT;
      worldPos = center + (n1 * s1 + n2 * s2) * width;

      float dPulse = abs(t - u_bridgePulse);
      dPulse = min(dPulse, 1.0 - dPulse);
      float pulse = exp(-dPulse * dPulse * 24.0);
      col = mix(col, vec3(1.00, 0.72, 0.90), pulse * 0.42) * (1.0 + pulse * 0.48);
      alpha *= smoothstep(0.0, 0.12, t) * smoothstep(1.0, 0.88, t);
    }

    if (role < 3.5 && u_cursorStr > 0.005) {
      vec3 toCursor = u_cursorPos - worldPos;
      float d2 = dot(toCursor, toCursor);
      if (d2 < 22.0) {
        float sSeed = a_p1.w;
        float featherR2 = mix(1.6, 8.8, fract(sSeed * 19.37 + a_p0.x * 1.13));
        float waveA = atan(toCursor.y, toCursor.x);
        float irreg = 0.76 + 0.44 * sin(waveA * 2.0 + sSeed * 6.2831) * cos(waveA * 3.0 - sSeed * 9.42);
        float cursorWake = exp(-d2 / max(featherR2 * irreg, 1.1)) * u_cursorStr;

        float d = sqrt(d2);
        float pullMask = smoothstep(0.0, 1.25, d) * cursorWake;
        worldPos += (toCursor / max(d, 0.001)) * (0.05 + 0.09 * sSeed) * pullMask;
        col = mix(col, vec3(1.00, 0.74, 0.90), cursorWake * 0.50) * (1.0 + cursorWake * 1.05);
        sizePx *= (1.0 + cursorWake * 0.28);
      }
    }

    vec3 rel = worldPos - u_ro;
    float vx = dot(rel, u_right);
    float vy = dot(rel, u_up);
    float vz = dot(rel, u_forward);

    if (vz <= 0.45) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      v_color = vec3(0.0);
      v_alpha = 0.0;
      v_gaussK = 8.6;
      return;
    }

    vec2 proj = vec2(vx, vy) * (u_fov / vz);
    proj.y += u_yOffset * (1.0 - u_dive);
    float minDim = min(u_res.x, u_res.y);
    vec2 ndc = (proj * minDim) / (0.5 * u_res);

    // Early frustum cull before dust extinction texture fetches!
    if (abs(ndc.x) > 1.06 || abs(ndc.y) > 1.06) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      v_color = vec3(0.0);
      v_alpha = 0.0;
      v_gaussK = 8.6;
      return;
    }

    float starDist = length(rel);
    vec3 rd = rel / max(starDist, 0.001);
    vec3 ext = computePlaneTransmittance(starDist, rd, u_posA, u_matA[1], u_invMatA, 3.75, 17.64, 2.45, u_rotA, 1.0)
             * computePlaneTransmittance(starDist, rd, u_posB, u_matB[1], u_invMatB, 2.15, 5.80,  2.25, u_rotB, 0.0);
    col *= ext;

    if (role < 3.5) {
      float depthNuance = mix(1.08, 0.89, smoothstep(-5.5, 5.5, vz - u_camDist));
      alpha *= depthNuance;
    }

    col *= (1.0 + 0.16 * u_accent);
    alpha *= (1.0 - smoothstep(0.45, 0.94, u_dive));

    bool isBgStar = role > 3.5;
    float pScale = isBgStar ? 1.0 : clamp((18.2 * (u_fov / 1.56)) / max(vz, 2.8), 0.55, 2.25);
    float rawSize = clamp(sizePx * pScale * u_dpr, 0.85, 6.4);
    float desiredSigma = rawSize * 0.120;
    float minSigma = isBgStar ? 0.78 : 0.58;
    float effSigma = max(desiredSigma, minSigma);
    float energyComp = (desiredSigma * desiredSigma) / (effSigma * effSigma);
    float ptSize = clamp(effSigma * (isBgStar ? 6.8 : 5.2), 3.0, 10.5);
    float halfRadRatio = (0.5 * ptSize) / effSigma;

    gl_Position = vec4(ndc, 0.0, 1.0);
    gl_PointSize = ptSize;
    v_color = col;
    v_alpha = clamp(alpha, 0.0, 1.0) * energyComp;
    v_gaussK = 0.5 * halfRadRatio * halfRadRatio;
  }`;

  const COSMOS_FRAG = `#version 300 es
  precision mediump float;
  in vec3  v_color;
  in float v_alpha;
  in float v_gaussK;
  out vec4 fragColor;
  void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    float a = exp(-r2 * v_gaussK) * (1.0 - smoothstep(0.66, 1.0, r2)) * v_alpha;
    fragColor = vec4(v_color * a, a);
  }`;

  /* ── Pass 2B: Living 3D Interactive Stardust & Natural Newtonian Comets (Interleaved Dynamic VBO) ── */
  const LIVE_MOTE_VERT = `#version 300 es
  precision highp float;
  layout(location = 0) in vec3  a_worldPos;
  layout(location = 1) in vec4  a_color;
  layout(location = 2) in float a_size;

  uniform vec2  u_res;
  uniform float u_dpr;
  uniform vec3  u_ro;
  uniform vec3  u_right;
  uniform vec3  u_up;
  uniform vec3  u_forward;
  uniform float u_fov;
  uniform float u_yOffset;
  uniform float u_dive;

  out vec4 v_color;

  void main() {
    vec3 rel = a_worldPos - u_ro;
    float vx = dot(rel, u_right);
    float vy = dot(rel, u_up);
    float vz = dot(rel, u_forward);

    if (vz <= 0.6) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      v_color = vec4(0.0);
      return;
    }

    vec2 proj = vec2(vx, vy) * (u_fov / vz);
    proj.y += u_yOffset * (1.0 - u_dive);

    float minDim = min(u_res.x, u_res.y);
    vec2 ndc = (proj * minDim) / (0.5 * u_res);

    float scale = clamp((18.2 * (u_fov / 1.56)) / max(vz, 2.5), 0.50, 2.6);
    gl_Position = vec4(ndc, 0.0, 1.0);
    gl_PointSize = clamp(a_size * scale * u_dpr, 4.0, 16.0);
    v_color = vec4(a_color.rgb, a_color.a * (1.0 - smoothstep(0.35, 0.90, u_dive)));
  }`;

  const LIVE_MOTE_FRAG = `#version 300 es
  precision mediump float;
  in vec4 v_color;
  out vec4 fragColor;
  void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    float core = exp(-r2 * 8.5);
    float halo = exp(-r2 * 2.4) * 0.36;
    float a = (core + halo) * (1.0 - smoothstep(0.64, 1.0, r2)) * v_color.a;
    fragColor = vec4(v_color.rgb * a, a);
  }`;

  /* ── Pass 3 & 4: Split-Source 5-Tap Bloom Prefilter + Deferred ACES Filmic Composite ── */
  const BRIGHT_FRAG = `#version 300 es
  precision mediump float;
  uniform sampler2D u_nebula;
  uniform sampler2D u_scene;
  uniform vec2 u_texel;
  in vec2 v_uv;
  out vec4 fragColor;
  void main() {
    // 1 tap half-res nebula + 4 taps exact 4x4 full-res stars = exact 16-px coverage at 5 taps total!
    vec3 c = texture(u_nebula, v_uv).rgb;
    c += (texture(u_scene, v_uv + vec2(-1.0, -1.0) * u_texel).rgb
        + texture(u_scene, v_uv + vec2( 1.0, -1.0) * u_texel).rgb
        + texture(u_scene, v_uv + vec2(-1.0,  1.0) * u_texel).rgb
        + texture(u_scene, v_uv + vec2( 1.0,  1.0) * u_texel).rgb) * 0.25;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float knee = smoothstep(1.06, 2.75, lum);
    fragColor = vec4(min(c, vec3(4.2)) * knee, 1.0);
  }`;

  const BLUR_FRAG = `#version 300 es
  precision mediump float;
  uniform sampler2D u_tex;
  uniform vec2 u_dir;
  in vec2 v_uv;
  out vec4 fragColor;
  void main() {
    vec3 sum = texture(u_tex, v_uv).rgb * 0.227027;
    sum += (texture(u_tex, v_uv + u_dir * 1.384615).rgb + texture(u_tex, v_uv - u_dir * 1.384615).rgb) * 0.316216;
    sum += (texture(u_tex, v_uv + u_dir * 3.230769).rgb + texture(u_tex, v_uv - u_dir * 3.230769).rgb) * 0.070270;
    fragColor = vec4(sum, 1.0);
  }`;

  const FINAL_FRAG = `#version 300 es
  precision highp float;

  uniform sampler2D u_nebula;
  uniform sampler2D u_scene;
  uniform sampler2D u_bloom1;
  uniform sampler2D u_bloom2;
  uniform float u_dive;
  uniform vec3  u_diveCol;
  uniform float u_surge;
  uniform vec2  u_viewport;
  uniform vec2  u_pointer;
  uniform vec4  u_pill;
  uniform vec4  u_pillMeta;
  uniform vec4  u_menu;
  uniform vec4  u_menuMeta;
  uniform vec4  u_aux;
  uniform vec4  u_auxMeta;

  in vec2 v_uv;
  out vec4 fragColor;

  float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
  }

  vec3 aces(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
  }

  vec3 sampleCosmos(vec2 uv) {
    vec2 centered = uv - 0.5;
    float distSq = dot(centered, centered);
    vec3 sc = texture(u_nebula, uv).rgb + texture(u_scene, uv).rgb;
    vec3 b1 = texture(u_bloom1, uv).rgb;
    vec3 b2 = texture(u_bloom2, uv).rgb;
    float surgeBoost = 1.0 + 0.20 * u_surge;
    vec3 hdr = sc + (b1 * 0.22 + b2 * 0.14) * surgeBoost;
    hdr *= 1.0 - 0.15 * distSq;
    vec3 col = aces(hdr * 1.08);
    return pow(col, vec3(1.0 / 2.2));
  }

  vec3 sampleFrosted(vec2 uv) {
    vec2 stepUv = vec2(9.0) / max(u_viewport, vec2(1.0));
    vec3 neb = (
      texture(u_nebula, clamp(uv + vec2(stepUv.x, stepUv.y), vec2(0.002), vec2(0.998))).rgb +
      texture(u_nebula, clamp(uv + vec2(-stepUv.x, stepUv.y), vec2(0.002), vec2(0.998))).rgb +
      texture(u_nebula, clamp(uv + vec2(stepUv.x, -stepUv.y), vec2(0.002), vec2(0.998))).rgb +
      texture(u_nebula, clamp(uv + vec2(-stepUv.x, -stepUv.y), vec2(0.002), vec2(0.998))).rgb
    ) * 0.25;
    vec3 b1 = texture(u_bloom1, uv).rgb;
    vec3 b2 = texture(u_bloom2, uv).rgb;
    vec3 hdr = neb * 0.82 + b1 * 0.55 + b2 * 0.45;
    vec3 col = aces(hdr * 1.08);
    return pow(col, vec3(1.0 / 2.2));
  }

  float sdRoundedBox(vec2 p, vec2 b, float r) {
    float rr = min(r, min(b.x, b.y));
    vec2 q = abs(p) - b + vec2(rr);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - rr;
  }

  float smin(float a, float b, float k) {
    if (k <= 0.001) return min(a, b);
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
  }

  float evalMainSDF(vec2 px, out float menuW, out float effAlpha) {
    float pA = u_pillMeta.y;
    float mA = u_menuMeta.y;
    float dP = pA > 0.004 ? sdRoundedBox(px - u_pill.xy, u_pill.zw, u_pillMeta.x) : 1e5;
    float dM = mA > 0.004 ? sdRoundedBox(px - u_menu.xy, u_menu.zw, u_menuMeta.x) : 1e5;

    if (pA > 0.004 && mA > 0.004) {
      float k = 18.0 * smoothstep(0.12, 0.92, min(pA, mA)) * u_menuMeta.z;
      float d = smin(dP, dM, k);
      menuW = clamp(0.5 + 0.5 * (dP - dM) / max(k, 2.0), 0.0, 1.0);
      effAlpha = mix(pA, mA, menuW);
      return d;
    }
    if (mA > 0.004) {
      menuW = 1.0;
      effAlpha = mA;
      return dM;
    }
    menuW = 0.0;
    effAlpha = pA;
    return dP;
  }

  vec3 shadeOpticalGlass(
    vec3 baseCol, vec2 px, vec2 uv, float d, vec2 grad,
    vec2 center, float bevelW, float alpha, float menuW, float press
  ) {
    if (alpha < 0.004 || d > 18.0) return baseCol;

    vec3 outCol = baseCol;
    if (d > 0.0) {
      float shadow = exp(-d * 0.21) * mix(0.20, 0.34, menuW) * alpha;
      outCol *= 1.0 - shadow;
      float outerHair = smoothstep(1.15, 0.0, abs(d - 0.55)) * 0.16 * alpha;
      outCol *= 1.0 - outerHair;
    }

    float mask = smoothstep(1.15, -0.45, d) * alpha;
    if (mask <= 0.001) return outCol;

    float edge = clamp(1.0 + d / max(bevelW, 1.0), 0.0, 1.0);
    float bendPow = mix(pow(edge, 2.15), pow(edge, 2.75), menuW);
    float refractPx = mix(11.0 + 3.0 * press, 15.5, menuW);
    vec2 centerPull = (1.0 - menuW) * (px - center) * 0.024;
    vec2 deltaPx = -grad * refractPx * bendPow - centerPull;
    vec2 uvShift = (deltaPx * vec2(1.0, -1.0)) / max(u_viewport, vec2(1.0));
    vec2 dispUv = (-grad * mix(2.1, 1.1, menuW) * pow(edge, 2.5) * vec2(1.0, -1.0)) / max(u_viewport, vec2(1.0));

    vec2 uvG = clamp(uv + uvShift, vec2(0.002), vec2(0.998));
    vec2 uvR = clamp(uv + uvShift + dispUv, vec2(0.002), vec2(0.998));
    vec2 uvB = clamp(uv + uvShift - dispUv, vec2(0.002), vec2(0.998));

    vec3 clearCol = vec3(sampleCosmos(uvR).r, sampleCosmos(uvG).g, sampleCosmos(uvB).b);
    vec3 frostCol = sampleFrosted(uvG);

    float luma = dot(clearCol, vec3(0.2126, 0.7152, 0.0722));
    clearCol = mix(vec3(luma), clearCol, 1.14);

    vec3 pillBody = mix(clearCol, frostCol, 0.18);
    vec3 menuBody = mix(frostCol, clearCol, pow(edge, 1.9) * 0.36);
    vec3 glassCol = mix(pillBody, menuBody, menuW);

    vec3 obsidian = vec3(0.088, 0.072, 0.132);
    float tintAmt = mix(0.26 + 0.10 * press, 0.78, menuW);
    glassCol = mix(glassCol, obsidian, tintAmt);

    vec3 n = normalize(vec3(-grad * pow(edge, 1.38) * mix(1.35, 1.05, menuW), 1.0));
    float fresnel = pow(clamp(1.0 - n.z, 0.0, 1.0), 3.4);
    float hairline = smoothstep(1.5, 0.0, abs(d + 0.65));
    float topLip = max(0.0, -grad.y) * smoothstep(2.4, 0.0, abs(d + 0.85));

    vec2 toPtr = u_pointer - px;
    float ptrDist = length(toPtr);
    float ptrProx = exp(-ptrDist / mix(165.0, 265.0, menuW));
    vec2 ptrDir = toPtr / max(ptrDist, 0.001);
    float cursorRim = pow(max(0.0, dot(grad, ptrDir)), 2.2) * ptrProx;
    float pressGlow = press * exp(-ptrDist / 76.0) * (1.0 - menuW);

    vec3 sakuraTint = vec3(0.98, 0.64, 0.80);
    vec3 rimCol = mix(vec3(0.96, 0.94, 1.0), sakuraTint, 0.16);
    float rimStrength = hairline * (0.14 + 0.22 * cursorRim + 0.15 * topLip) + fresnel * (0.20 + 0.18 * cursorRim);
    float caustic = max(0.0, grad.y) * pow(edge, 2.2) * mix(0.15, 0.09, menuW);

    glassCol += rimCol * rimStrength;
    glassCol += sakuraTint * (caustic + 0.12 * pressGlow);

    return mix(outCol, clamp(glassCol, 0.0, 1.0), mask);
  }

  void main() {
    vec3 col = sampleCosmos(v_uv);

    float glassVis = 1.0 - smoothstep(0.0, 0.32, u_dive);
    float anyGlass = (u_pillMeta.y + u_menuMeta.y + u_auxMeta.y) * glassVis;
    if (anyGlass > 0.002) {
      vec2 px = vec2(v_uv.x, 1.0 - v_uv.y) * u_viewport;

      if ((u_pillMeta.y + u_menuMeta.y) * glassVis > 0.004) {
        float menuW = 0.0;
        float effA = 0.0;
        float d = evalMainSDF(px, menuW, effA);
        if (d < 18.0) {
          float eps = 0.8;
          float mwTmp = 0.0;
          float aTmp = 0.0;
          float gx = evalMainSDF(px + vec2(eps, 0.0), mwTmp, aTmp) - evalMainSDF(px - vec2(eps, 0.0), mwTmp, aTmp);
          float gy = evalMainSDF(px + vec2(0.0, eps), mwTmp, aTmp) - evalMainSDF(px - vec2(0.0, eps), mwTmp, aTmp);
          vec2 grad = normalize(vec2(gx, gy) + vec2(1e-5));
          float pillBevel = min(14.0, min(u_pill.z, u_pill.w) * 0.65);
          float bevelW = mix(pillBevel, 22.0, menuW);
          vec2 center = mix(u_pill.xy, u_menu.xy, menuW);
          col = shadeOpticalGlass(col, px, v_uv, d, grad, center, bevelW, effA * glassVis, menuW, u_pillMeta.z);
        }
      }

      if (u_auxMeta.y * glassVis > 0.004) {
        float dA = sdRoundedBox(px - u_aux.xy, u_aux.zw, u_auxMeta.x);
        if (dA < 18.0) {
          float eps = 0.8;
          float gx = sdRoundedBox(px + vec2(eps, 0.0) - u_aux.xy, u_aux.zw, u_auxMeta.x) - sdRoundedBox(px - vec2(eps, 0.0) - u_aux.xy, u_aux.zw, u_auxMeta.x);
          float gy = sdRoundedBox(px + vec2(0.0, eps) - u_aux.xy, u_aux.zw, u_auxMeta.x) - sdRoundedBox(px - vec2(0.0, eps) - u_aux.xy, u_aux.zw, u_auxMeta.x);
          vec2 grad = normalize(vec2(gx, gy) + vec2(1e-5));
          float auxBevel = min(12.0, min(u_aux.z, u_aux.w) * 0.68);
          col = shadeOpticalGlass(col, px, v_uv, dA, grad, u_aux.xy, auxBevel, u_auxMeta.y * glassVis, 0.0, u_auxMeta.z);
        }
      }
    }

    col = mix(col, u_diveCol, smoothstep(0.38, 0.96, u_dive));
    col += (ign(gl_FragCoord.xy) - 0.5) / 255.0;

    fragColor = vec4(col, 1.0);
  }`;

  /* ── Shared CPU 3D Math (Pre-computed Basis Matrices & Zero-GC Helpers) ── */
  function rotY3(v, a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c];
  }

  function orientA3(v) {
    const cz = 0.987227, sz = -0.159318;
    const ax = v[0] * cz - v[1] * sz, ay = v[0] * sz + v[1] * cz, az = v[2];
    const cx = 0.751806, sx = 0.659385;
    const bx = ax, by = ay * cx - az * sx, bz = ay * sx + az * cx;
    const cy = 0.935897, sy = 0.352274;
    return [bx * cy + bz * sy, by, -bx * sy + bz * cy];
  }

  function orientB3(v) {
    const cz = 0.971338, sz = 0.237703;
    const ax = v[0] * cz - v[1] * sz, ay = v[0] * sz + v[1] * cz, az = v[2];
    const cx = 0.777573, sx = 0.628793;
    const bx = ax, by = ay * cx - az * sx, bz = ay * sx + az * cx;
    const cy = 0.836463, sy = -0.548024;
    return [bx * cy + bz * sy, by, -bx * sy + bz * cy];
  }

  // Pre-baked base orientation column vectors (computed once at startup!)
  const BASE_A_X = orientA3([1, 0, 0]);
  const BASE_A_Y = orientA3([0, 1, 0]);
  const BASE_A_Z = orientA3([0, 0, 1]);
  const BASE_B_X = orientB3([1, 0, 0]);
  const BASE_B_Y = orientB3([0, 1, 0]);
  const BASE_B_Z = orientB3([0, 0, 1]);

  function fillRotMat3(outMat, outInv, bx, by, bz, binAng) {
    const c = Math.cos(binAng), s = Math.sin(binAng);
    const x0 = bx[0] * c + bx[2] * s, x1 = bx[1], x2 = -bx[0] * s + bx[2] * c;
    const y0 = by[0] * c + by[2] * s, y1 = by[1], y2 = -by[0] * s + by[2] * c;
    const z0 = bz[0] * c + bz[2] * s, z1 = bz[1], z2 = -bz[0] * s + bz[2] * c;
    // Column-major mat3 for GLSL
    outMat[0] = x0; outMat[1] = x1; outMat[2] = x2;
    outMat[3] = y0; outMat[4] = y1; outMat[5] = y2;
    outMat[6] = z0; outMat[7] = z1; outMat[8] = z2;
    // Transpose = exact orthogonal inverse
    outInv[0] = x0; outInv[1] = y0; outInv[2] = z0;
    outInv[3] = x1; outInv[4] = y1; outInv[5] = z1;
    outInv[6] = x2; outInv[7] = y2; outInv[8] = z2;
  }

  function diskWarpCPU(x, z, rMax, isPrimary) {
    const r = Math.hypot(x, z);
    const rn = Math.max(0, Math.min(1, r / rMax));
    const ang = Math.atan2(z, x);
    return (isPrimary ? 0.22 : 0.14) * Math.pow(rn, 1.65) * Math.sin(ang + (isPrimary ? 0.35 : -0.55));
  }

  // Pre-baked local bridge attachment endpoints & outward/inward tangents (exact match to spiral spine!)
  const BRIDGE_LOC_A = (() => {
    const a = 0.3697, ca = Math.cos(a), sa = Math.sin(a);
    const x = 2.70 * ca, z = 2.70 * sa;
    return orientA3([x, diskWarpCPU(x, z, 3.75, true), z]);
  })();
  const BRIDGE_TANG_A = (() => {
    const a = 0.3697, ca = Math.cos(a), sa = Math.sin(a);
    const tx = ca + 2.134 * sa, ty = 0.04, tz = sa - 2.134 * ca;
    const l = Math.hypot(tx, ty, tz) || 1;
    return orientA3([tx / l, ty / l, tz / l]);
  })();
  const BRIDGE_LOC_B = (() => {
    const a = 3.1546, cb = Math.cos(a), sb = Math.sin(a);
    const x = 1.58 * cb, z = 1.58 * sb;
    return orientB3([x, diskWarpCPU(x, z, 2.15, false), z]);
  })();
  const BRIDGE_TANG_B = (() => {
    const a = 3.1546, cb = Math.cos(a), sb = Math.sin(a);
    const tx = -(cb + 1.795 * sb), ty = -0.03, tz = -(sb - 1.795 * cb);
    const l = Math.hypot(tx, ty, tz) || 1;
    return orientB3([tx / l, ty / l, tz / l]);
  })();

  function dot3(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  function norm3(v) {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  }

  function smoothstep(edge0, edge1, x) {
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return t * t * (3 - 2 * t);
  }

  function rubberBand(offset, limit, stretch) {
    const abs = Math.abs(offset);
    if (abs <= limit) return offset;
    const excess = abs - limit;
    const damped = limit + (excess * stretch) / (excess + stretch);
    return offset < 0 ? -damped : damped;
  }

  function compile(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error('Shader compile failed: ' + log);
    }
    return sh;
  }

  function linkProgram(gl, vSrc, fSrc) {
    const vs = compile(gl, gl.VERTEX_SHADER, vSrc);
    const fs = compile(gl, gl.FRAGMENT_SHADER, fSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error('Program link failed: ' + gl.getProgramInfoLog(prog));
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return prog;
  }

  function generateNoiseBytes() {
    const N = 512;
    const data = new Uint8Array(N * N * 4);

    function hash2(ix, iy, p, seed) {
      const x = ((ix % p) + p) % p;
      const y = ((iy % p) + p) % p;
      let h = (x * 374761393 + y * 668265263 + seed * 1442695041) | 0;
      h = Math.imul(h ^ (h >>> 13), 1274126177);
      return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
    }

    function vnoise(u, v, p, seed) {
      const x = u * p, y = v * p;
      const ix = Math.floor(x), iy = Math.floor(y);
      const fx = x - ix, fy = y - iy;
      const ux = fx * fx * (3 - 2 * fx);
      const uy = fy * fy * (3 - 2 * fy);
      const a = hash2(ix,     iy,     p, seed);
      const b = hash2(ix + 1, iy,     p, seed);
      const c = hash2(ix,     iy + 1, p, seed);
      const d = hash2(ix + 1, iy + 1, p, seed);
      return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
    }

    function fbm(u, v, baseP, seed, octaves) {
      let sum = 0, amp = 0.5, norm = 0, p = baseP;
      for (let o = 0; o < octaves; o++) {
        sum += amp * vnoise(u, v, p, seed + o * 31);
        norm += amp;
        amp *= 0.5;
        p *= 2;
      }
      return sum / norm;
    }

    function ridgedFbm(u, v, baseP, seed, octaves) {
      let sum = 0, amp = 0.5, norm = 0, p = baseP;
      for (let o = 0; o < octaves; o++) {
        const n = vnoise(u, v, p, seed + o * 47);
        const ridge = 1.0 - Math.abs(2.0 * n - 1.0);
        sum += amp * ridge * ridge;
        norm += amp;
        amp *= 0.52;
        p *= 2;
      }
      return sum / norm;
    }

    for (let y = 0; y < N; y++) {
      const v = y / N;
      for (let x = 0; x < N; x++) {
        const u = x / N;
        const o = (y * N + x) * 4;
        data[o]     = Math.min(255, Math.floor(fbm(u, v, 6, 11, 4) * 255));
        data[o + 1] = Math.min(255, Math.floor(fbm(u, v, 10, 53, 4) * 255));
        data[o + 2] = Math.min(255, Math.floor(ridgedFbm(u, v, 8, 97, 4) * 255));
        data[o + 3] = Math.min(255, Math.floor(fbm(u, v, 16, 157, 4) * 255));
      }
    }
    return { N, data };
  }

  function createNoiseTexture(gl, precomputed) {
    const N = precomputed ? precomputed.N : 4;
    const data = precomputed ? precomputed.data : new Uint8Array(N * N * 4).fill(128);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, N, N, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    return tex;
  }

  // Probe the lightest renderable HDR FBO format: R11F_G11F_B10F (4 B/px!) -> RGBA16F (8 B/px) -> RGBA8
  function selectHdrFboFormat(gl) {
    const hasFloat = Boolean(gl.getExtension('EXT_color_buffer_float'));
    gl.getExtension('OES_texture_float_linear');
    const candidates = hasFloat
      ? [
          { internal: gl.R11F_G11F_B10F, format: gl.RGB,  type: gl.HALF_FLOAT },
          { internal: gl.RGBA16F,        format: gl.RGBA, type: gl.HALF_FLOAT },
          { internal: gl.RGBA8,          format: gl.RGBA, type: gl.UNSIGNED_BYTE }
        ]
      : [{ internal: gl.RGBA8, format: gl.RGBA, type: gl.UNSIGNED_BYTE }];

    for (let i = 0; i < candidates.length; i++) {
      const c = candidates[i];
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, c.internal, 4, 4, 0, c.format, c.type, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      if (ok) return c;
    }
    return { internal: gl.RGBA8, format: gl.RGBA, type: gl.UNSIGNED_BYTE };
  }

  function createFBO(gl, w, h, fmt) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, fmt.internal, w, h, 0, fmt.format, fmt.type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { fbo, tex, w, h };
  }

  function destroyFBO(gl, obj) {
    if (!obj) return;
    gl.deleteFramebuffer(obj.fbo);
    gl.deleteTexture(obj.tex);
  }

  function mix3(a, b, t) {
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  }

  /* ── Pure Natural Two-Body Newtonian Stardust & Click Comets (Single Interleaved Dynamic VBO, Zero Fake Swirl!) ── */
  class LiveStardust3D {
    constructor(gl) {
      this.gl = gl;
      this.prog = linkProgram(gl, LIVE_MOTE_VERT, LIVE_MOTE_FRAG);
      this.loc = {
        res:     gl.getUniformLocation(this.prog, 'u_res'),
        dpr:     gl.getUniformLocation(this.prog, 'u_dpr'),
        ro:      gl.getUniformLocation(this.prog, 'u_ro'),
        right:   gl.getUniformLocation(this.prog, 'u_right'),
        up:      gl.getUniformLocation(this.prog, 'u_up'),
        forward: gl.getUniformLocation(this.prog, 'u_forward'),
        fov:     gl.getUniformLocation(this.prog, 'u_fov'),
        yOffset: gl.getUniformLocation(this.prog, 'u_yOffset'),
        dive:    gl.getUniformLocation(this.prog, 'u_dive')
      };

      // Single interleaved dynamic VBO: [x, y, z, r, g, b, a, size] = 8 floats (32B/vert) -> 1 upload/frame!
      this.maxVerts = 1200;
      this.vertData = new Float32Array(this.maxVerts * 8);

      this.vao = gl.createVertexArray();
      gl.bindVertexArray(this.vao);

      this.vbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.bufferData(gl.ARRAY_BUFFER, this.vertData.byteLength, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 32, 28);

      gl.bindVertexArray(null);

      this.motes = [];
      this.wisps = [];
      // Clean softened central two-body Newtonian gravity (NO fake tornado swirl, NO heavy drag!)
      this.muA = 17.5;
      this.muB = 9.2;
      this.softA2 = 1.85;
      this.softB2 = 1.25;
      // Reusable scratch vector to avoid GC churn inside inner physics loops
      this._acc = [0, 0, 0];
    }

    evalAccelInto(px, py, pz, posA, posB, out) {
      const dxA = posA[0] - px, dyA = posA[1] - py, dzA = posA[2] - pz;
      const rA2 = dxA * dxA + dyA * dyA + dzA * dzA + this.softA2;
      const fA = this.muA / (rA2 * Math.sqrt(rA2));

      const dxB = posB[0] - px, dyB = posB[1] - py, dzB = posB[2] - pz;
      const rB2 = dxB * dxB + dyB * dyB + dzB * dzB + this.softB2;
      const fB = this.muB / (rB2 * Math.sqrt(rB2));

      out[0] = dxA * fA + dxB * fB;
      out[1] = dyA * fA + dyB * fB;
      out[2] = dzA * fA + dzB * fB;
    }

    // Spawn delicate 3D stardust inheriting honest cursor momentum + subtle organic scatter -> pure natural gravity!
    spawnCursorMotes(worldPt, velHint) {
      if (this.motes.length > 460) return;

      const vLen = Math.hypot(velHint[0], velHint[1], velHint[2]);
      const vCap = vLen > 3.2 ? (3.2 / vLen) : 1.0;
      const vx0 = velHint[0] * vCap * 0.28;
      const vy0 = velHint[1] * vCap * 0.28;
      const vz0 = velHint[2] * vCap * 0.24;

      const palette = [
        [1.00, 0.66, 0.85], // Spica sakura pearl
        [0.74, 0.88, 1.00], // crystalline ice-sapphire
        [1.00, 0.94, 0.84]  // warm champagne starlight
      ];

      for (let i = 0; i < 2; i++) {
        const col = palette[Math.floor(Math.random() * palette.length)];
        this.motes.push({
          x: worldPt[0] + (Math.random() - 0.5) * 0.16,
          y: worldPt[1] + (Math.random() - 0.5) * 0.16,
          z: worldPt[2] + (Math.random() - 0.5) * 0.14,
          vx: vx0 + (Math.random() - 0.5) * 0.42,
          vy: vy0 + (Math.random() - 0.5) * 0.42,
          vz: vz0 + (Math.random() - 0.5) * 0.30,
          r: col[0], g: col[1], b: col[2],
          size: 1.85 + Math.random() * 1.40,
          age: 0,
          maxAge: 3.4 + Math.random() * 1.8,
          alpha: 0.82 + Math.random() * 0.14,
          coreFade: 1.0
        });
      }
    }

    // Click-only graceful comet: launches in a fresh random 3D direction and bends freely under two-body gravity!
    spawnClickWisp(worldPt) {
      if (this.wisps.length >= 3) this.wisps.shift();

      const theta = Math.random() * Math.PI * 2;
      const zBias = (Math.random() - 0.5) * 0.55;
      const dir = norm3([Math.cos(theta), Math.sin(theta), zBias]);
      const spd = 2.15 + Math.random() * 1.15;

      const isSakura = Math.random() > 0.42;
      const cr = isSakura ? 1.00 : 0.76;
      const cg = isSakura ? 0.60 : 0.90;
      const cb = isSakura ? 0.84 : 1.00;

      this.wisps.push({
        x: worldPt[0], y: worldPt[1], z: worldPt[2],
        vx: dir[0] * spd, vy: dir[1] * spd, vz: dir[2] * spd,
        r: cr, g: cg, b: cb,
        age: 0,
        maxAge: 6.4,
        shedAccum: 0,
        coreFade: 1.0
      });

      // 11 soft sparkles dispersing isotropically in random 3D directions -> each curves naturally under gravity!
      const mr = isSakura ? 1.00 : 0.84;
      const mg = isSakura ? 0.72 : 0.94;
      const mb = isSakura ? 0.88 : 1.00;
      for (let i = 0; i < 11; i++) {
        const a = Math.random() * Math.PI * 2;
        const elev = (Math.random() - 0.5) * 0.9;
        const sp = 0.45 + Math.random() * 0.95;
        const ce = Math.cos(elev);
        this.motes.push({
          x: worldPt[0] + (Math.random() - 0.5) * 0.10,
          y: worldPt[1] + (Math.random() - 0.5) * 0.10,
          z: worldPt[2] + (Math.random() - 0.5) * 0.10,
          vx: Math.cos(a) * ce * sp,
          vy: Math.sin(a) * ce * sp,
          vz: Math.sin(elev) * sp * 0.7,
          r: mr, g: mg, b: mb,
          size: 1.80 + Math.random() * 1.25,
          age: 0,
          maxAge: 3.0 + Math.random() * 1.6,
          alpha: 0.84,
          coreFade: 1.0
        });
      }
    }

    step(dt, posA, posB) {
      const acc = this._acc;
      const drag = Math.exp(-dt * 0.045); // whisper-light cosmic damping -> honest conic trajectories!

      // Pure Velocity-Verlet two-body gravity for ALL motes (cursor trail + click sparkles + comet wake)
      for (let i = this.motes.length - 1; i >= 0; i--) {
        const m = this.motes[i];
        m.age += dt;
        if (m.age >= m.maxAge) {
          this.motes.splice(i, 1);
          continue;
        }

        const dA = Math.hypot(m.x - posA[0], m.y - posA[1], m.z - posA[2]);
        const dB = Math.hypot(m.x - posB[0], m.y - posB[1], m.z - posB[2]);
        const fA = smoothstep(0.32, 1.05, dA);
        const fB = smoothstep(0.24, 0.78, dB);
        m.coreFade = fA < fB ? fA : fB;
        if (dA < 0.28 || dB < 0.20) {
          this.motes.splice(i, 1);
          continue;
        }

        this.evalAccelInto(m.x, m.y, m.z, posA, posB, acc);
        const ax0 = acc[0], ay0 = acc[1], az0 = acc[2];
        m.x += m.vx * dt + 0.5 * ax0 * dt * dt;
        m.y += m.vy * dt + 0.5 * ay0 * dt * dt;
        m.z += m.vz * dt + 0.5 * az0 * dt * dt;

        this.evalAccelInto(m.x, m.y, m.z, posA, posB, acc);
        m.vx = (m.vx + 0.5 * (ax0 + acc[0]) * dt) * drag;
        m.vy = (m.vy + 0.5 * (ay0 + acc[1]) * dt) * drag;
        m.vz = (m.vz + 0.5 * (az0 + acc[2]) * dt) * drag;
      }

      // Pure Velocity-Verlet two-body gravity for click comets (2 substeps for crisp accuracy)
      const sub = 2;
      const h = dt / sub;
      const wDrag = Math.exp(-h * 0.035);
      for (let i = this.wisps.length - 1; i >= 0; i--) {
        const w = this.wisps[i];
        w.age += dt;
        if (w.age >= w.maxAge) {
          this.wisps.splice(i, 1);
          continue;
        }

        const dA = Math.hypot(w.x - posA[0], w.y - posA[1], w.z - posA[2]);
        const dB = Math.hypot(w.x - posB[0], w.y - posB[1], w.z - posB[2]);
        const fA = smoothstep(0.30, 0.95, dA);
        const fB = smoothstep(0.22, 0.70, dB);
        w.coreFade = fA < fB ? fA : fB;
        if (dA < 0.26 || dB < 0.19) {
          this.wisps.splice(i, 1);
          continue;
        }

        for (let s = 0; s < sub; s++) {
          this.evalAccelInto(w.x, w.y, w.z, posA, posB, acc);
          const ax0 = acc[0], ay0 = acc[1], az0 = acc[2];
          w.x += w.vx * h + 0.5 * ax0 * h * h;
          w.y += w.vy * h + 0.5 * ay0 * h * h;
          w.z += w.vz * h + 0.5 * az0 * h * h;
          this.evalAccelInto(w.x, w.y, w.z, posA, posB, acc);
          w.vx = (w.vx + 0.5 * (ax0 + acc[0]) * h) * wDrag;
          w.vy = (w.vy + 0.5 * (ay0 + acc[1]) * h) * wDrag;
          w.vz = (w.vz + 0.5 * (az0 + acc[2]) * h) * wDrag;
        }

        w.shedAccum += dt * 36;
        while (w.shedAccum >= 1.0 && this.motes.length < 960) {
          w.shedAccum -= 1.0;
          const spread = 0.26;
          this.motes.push({
            x: w.x + (Math.random() - 0.5) * 0.06,
            y: w.y + (Math.random() - 0.5) * 0.06,
            z: w.z + (Math.random() - 0.5) * 0.06,
            vx: w.vx * 0.40 + (Math.random() - 0.5) * spread,
            vy: w.vy * 0.40 + (Math.random() - 0.5) * spread,
            vz: w.vz * 0.40 + (Math.random() - 0.5) * spread,
            r: w.r, g: w.g, b: w.b,
            size: 1.45 + Math.random() * 1.30,
            age: 0,
            maxAge: 2.1 + Math.random() * 1.2,
            alpha: 0.62 * w.coreFade,
            coreFade: w.coreFade
          });
        }
      }
    }

    hasActive() {
      return this.motes.length > 0 || this.wisps.length > 0;
    }

    render(cam, w, h, dpr, ignition) {
      if (!this.hasActive()) return;

      let count = 0;
      const out = this.vertData;
      const push = (x, y, z, r, g, b, a, sz) => {
        if (count >= this.maxVerts) return;
        const o = count * 8;
        out[o]     = x; out[o + 1] = y; out[o + 2] = z;
        out[o + 3] = r; out[o + 4] = g; out[o + 5] = b; out[o + 6] = a;
        out[o + 7] = sz;
        count++;
      };

      for (let i = 0; i < this.motes.length; i++) {
        const m = this.motes[i];
        const t = m.age / m.maxAge;
        const env = Math.min(1.0, t * 7.5) * Math.pow(1.0 - t, 1.50) * m.coreFade;
        push(m.x, m.y, m.z, m.r * 1.45, m.g * 1.45, m.b * 1.45, m.alpha * env * ignition, m.size);
      }

      for (let i = 0; i < this.wisps.length; i++) {
        const wp = this.wisps[i];
        const t = wp.age / wp.maxAge;
        const env = Math.min(1.0, t * 6.0) * Math.pow(1.0 - t, 1.15) * wp.coreFade;
        push(wp.x, wp.y, wp.z, 1.65, 1.48, 1.58, 0.92 * env * ignition, 5.2);
      }

      if (count === 0) return;

      const gl = this.gl;
      gl.useProgram(this.prog);
      gl.bindVertexArray(this.vao);

      gl.uniform2f(this.loc.res, w, h);
      gl.uniform1f(this.loc.dpr, dpr);
      gl.uniform3f(this.loc.ro, cam.ro[0], cam.ro[1], cam.ro[2]);
      gl.uniform3f(this.loc.right, cam.right[0], cam.right[1], cam.right[2]);
      gl.uniform3f(this.loc.up, cam.up[0], cam.up[1], cam.up[2]);
      gl.uniform3f(this.loc.forward, cam.forward[0], cam.forward[1], cam.forward[2]);
      gl.uniform1f(this.loc.fov, cam.fov);
      gl.uniform1f(this.loc.yOffset, cam.yOffset);
      gl.uniform1f(this.loc.dive, cam.dive);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, out.subarray(0, count * 8));
      gl.drawArrays(gl.POINTS, 0, count);
    }
  }

  /**
   * Build single interleaved cache-coherent 36B/vertex star buffer (~195k desktop / ~64k mobile):
   *  - Calibrated density gain preserves exact visual richness while cutting GPU vertex & fill load ~43%!
   */
  function buildSpicaCosmos(isMobile) {
    const nGalA   = isMobile ? 39000 : 122000;
    const nGalB   = isMobile ? 17500 : 54500;
    const nBridge = isMobile ? 5300  : 14500;
    const nStars  = isMobile ? 2200  : 4400;
    const total = nGalA + nGalB + nBridge + nStars;
    const gain = isMobile ? 1.42 : 0.96;

    // Interleaved layout: 36 bytes per vertex -> 8 Float32 (32B) + 4 Uint8 normalized RGBX (4B)
    const strideBytes = 36;
    const rawBuf = new ArrayBuffer(total * strideBytes);
    const f32 = new Float32Array(rawBuf);
    const u8  = new Uint8Array(rawBuf);

    let s = 20260531;
    function rand() {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    }
    function gauss() {
      return (rand() + rand() + rand() + rand() - 2.0) * 0.72;
    }

    let idx = 0;
    function push(x0, y0, z0, w0, sz, br, role, seed, rgb) {
      if (idx >= total) return;
      const fo = idx * 9;
      f32[fo]     = x0; f32[fo + 1] = y0; f32[fo + 2] = z0;   f32[fo + 3] = w0;
      f32[fo + 4] = sz; f32[fo + 5] = br; f32[fo + 6] = role; f32[fo + 7] = seed;
      const bo = idx * 36 + 32;
      u8[bo]     = Math.max(0, Math.min(255, Math.round(rgb[0] * 255)));
      u8[bo + 1] = Math.max(0, Math.min(255, Math.round(rgb[1] * 255)));
      u8[bo + 2] = Math.max(0, Math.min(255, Math.round(rgb[2] * 255)));
      u8[bo + 3] = 255;
      idx++;
    }

    const C_IVORY  = [1.00, 0.96, 0.90];
    const C_AMBER  = [1.00, 0.78, 0.55];
    const C_PEARL  = [0.90, 0.94, 1.00];
    const C_SPICA  = [0.48, 0.74, 1.00];
    const C_SAKURA = [1.00, 0.40, 0.70];
    const C_ROSE   = [0.92, 0.30, 0.58];

    function sampleGalaxy(count, baseRole, rMax, arms, twistRate, isPrimary, phaseOffset) {
      const knots = [];
      const knotCount = isPrimary ? 18 : 10;
      for (let k = 0; k < knotCount; k++) {
        const ku = 0.16 + (k / knotCount) * 0.66 + (rand() - 0.5) * 0.035;
        const kr = ku * rMax;
        const karm = k % arms;
        const kang = (karm * Math.PI * 2) / arms - Math.log(kr + 0.40) * twistRate + phaseOffset + (rand() - 0.5) * 0.08;
        knots.push({ r: kr, ang: kang, u: ku });
      }

      const thickScale = isPrimary ? 1.0 : 0.76;

      for (let i = 0; i < count; i++) {
        const seed = rand();
        const region = rand();
        let x0, y0, z0, w0, rgb, size, baseBright, role = baseRole;

        if (region < 0.19) {
          const u = Math.pow(rand(), 0.76);
          const rho3 = (u / (1.0 + 0.80 * (1.0 - u))) * (rMax * 0.34);
          const cosPhi = 2.0 * rand() - 1.0;
          const sinPhi = Math.sqrt(Math.max(0.0, 1.0 - cosPhi * cosPhi));
          const angle = rand() * Math.PI * 2;
          const r = rho3 * sinPhi;
          const y = rho3 * cosPhi * 0.54;

          role = baseRole + 0.25;
          x0 = r; y0 = angle; z0 = y;
          w0 = (isPrimary ? 0.22 : 0.30) / (0.50 + u * 1.10);

          rgb = mix3(C_IVORY, C_AMBER, Math.pow(u, 0.55));
          const isJewel = rand() > 0.964;
          size = isJewel ? (1.90 + rand() * 0.95) : (0.92 + (1 - u) * 0.46 + rand() * 0.32);
          baseBright = (isJewel ? 0.44 : 0.078) * (0.45 + 0.55 * (1 - u));
        } else if (region < 0.62) {
          const u0 = rand();
          const arm = Math.floor(rand() * arms);
          const isSpur = rand() < 0.24;
          const baseSpread = (isSpur ? 0.42 : 0.18) + u0 * 0.26;
          const spurOffset = isSpur ? (0.24 + rand() * 0.32) * (rand() > 0.5 ? 1 : -1) : 0.0;
          const armOffset = (arm * Math.PI * 2) / arms + spurOffset + gauss() * baseSpread;
          const y = gauss() * thickScale;

          role = baseRole + 0.45;
          x0 = u0; y0 = armOffset; z0 = y;
          w0 = (isPrimary ? 0.042 : 0.056) * (0.76 + rand() * 0.46);

          const isOB = !isSpur && rand() > 0.905;
          if (isOB) {
            rgb = mix3(C_PEARL, C_SPICA, 0.35 + rand() * 0.55);
            size = 1.85 + rand() * 1.00;
            baseBright = (0.48 + rand() * 0.32) * (1.0 - u0 * 0.36);
          } else {
            const warmBlend = Math.max(0.0, 1.0 - u0 / 0.28);
            rgb = mix3(mix3(C_PEARL, C_SPICA, 0.26 + u0 * 0.46), C_AMBER, warmBlend * 0.60);
            size = 0.92 + rand() * 0.48;
            baseBright = (isSpur ? 0.080 : 0.126) * Math.pow(1.0 - u0 * 0.62, 0.70);
          }
        } else if (region < 0.695) {
          const u = Math.pow(rand(), 0.85);
          const rho = (0.22 + u * 0.86) * rMax;
          const cosPhi = 2.0 * rand() - 1.0;
          const sinPhi = Math.sqrt(Math.max(0.0, 1.0 - cosPhi * cosPhi));
          const angle = rand() * Math.PI * 2;
          const r = rho * sinPhi;
          const y = rho * cosPhi * 0.36;

          role = baseRole + 0.65;
          x0 = r; y0 = angle; z0 = y;
          w0 = (isPrimary ? 0.055 : 0.080) / (0.65 + u * 1.40);

          const isSakuraDust = rand() > 0.80;
          rgb = isSakuraDust ? mix3(C_SAKURA, C_PEARL, 0.45) : mix3(C_PEARL, C_SPICA, 0.35 + u * 0.50);
          const isSpark = rand() > 0.95;
          size = isSpark ? (1.70 + rand() * 0.85) : (0.90 + rand() * 0.42);
          baseBright = (isSpark ? 0.34 : 0.056) * Math.pow(1.0 - u * 0.75, 0.85);
        } else if (region < 0.765) {
          const kn = knots[Math.floor(rand() * knots.length)];
          const da = gauss() * 0.14;
          const dr = gauss() * (0.065 + kn.u * 0.09);
          const r = Math.max(0.38, kn.r + dr - da * 0.16);
          const angle = kn.ang + da;
          const y = gauss() * (0.09 + kn.u * 0.14) * thickScale;

          x0 = r; y0 = angle; z0 = y; w0 = 0.0;
          rgb = mix3(C_SAKURA, C_ROSE, rand() * 0.38);
          if (rand() > 0.70) rgb = mix3(rgb, C_IVORY, 0.45);
          const isHot = rand() > 0.71;
          size = isHot ? (1.96 + rand() * 0.95) : (1.06 + rand() * 0.54);
          baseBright = (isHot ? 0.50 : 0.19) * (1.0 - kn.u * 0.30);
        } else {
          const u = Math.pow(rand(), 1.24);
          const r = (0.06 + u * 0.94) * rMax;
          const arm = Math.floor(rand() * arms);
          const isSpur = rand() < 0.30;
          const spiral = -Math.log(r + 0.40) * twistRate + phaseOffset;

          const baseSpread = (isSpur ? 0.46 : 0.20) + u * 0.30;
          const spurOffset = isSpur ? (0.26 + rand() * 0.34) * (rand() > 0.5 ? 1 : -1) : 0.0;
          const angle = (arm * Math.PI * 2) / arms + spiral + spurOffset + gauss() * baseSpread;
          const y = gauss() * (0.12 + Math.pow(u, 1.15) * 0.30) * thickScale;

          x0 = r; y0 = angle; z0 = y; w0 = 0.0;
          const isOB = !isSpur && rand() > 0.915;
          if (isOB) {
            rgb = mix3(C_PEARL, C_SPICA, 0.35 + rand() * 0.55);
            size = 1.84 + rand() * 0.98;
            baseBright = (0.46 + rand() * 0.30) * (1.0 - u * 0.40);
          } else {
            const warmBlend = Math.max(0.0, 1.0 - u / 0.26);
            rgb = mix3(mix3(C_PEARL, C_SPICA, 0.26 + u * 0.46), C_AMBER, warmBlend * 0.64);
            size = 0.92 + rand() * 0.48;
            baseBright = (isSpur ? 0.076 : 0.120) * Math.pow(1.0 - u * 0.66, 0.70);
          }
        }

        push(x0, y0, z0, w0, size, baseBright * gain, role, seed, rgb);
      }
    }

    sampleGalaxy(nGalA, 0.0, 3.75, 2, 2.45, true, 0.0);
    sampleGalaxy(nGalB, 1.0, 2.15, 2, 2.25, false, 1.55);

    for (let i = 0; i < nBridge; i++) {
      const t = rand();
      const s1 = gauss() * 0.48;
      const s2 = gauss() * 0.36;
      const flowSpeed = 0.028 + rand() * 0.022;
      const isSpark = rand() > 0.935;
      const isSakura = !isSpark && rand() > 0.84;
      const rgb = isSakura
        ? mix3(C_SAKURA, C_PEARL, 0.42)
        : mix3(C_PEARL, C_SPICA, 0.30 + t * 0.42);
      const size = isSpark ? (1.76 + rand() * 0.85) : (0.90 + rand() * 0.45);
      const br = (isSpark ? 0.33 : 0.080) * gain;
      push(t, s1, s2, flowSpeed, size, br, 2.0, rand(), rgb);
    }

    const STAR_PAL = [
      [0.76, 0.86, 1.00],
      [0.95, 0.96, 1.00],
      [1.00, 0.93, 0.84],
      [1.00, 0.82, 0.66],
      [0.96, 0.86, 0.96]
    ];
    for (let i = 0; i < nStars; i++) {
      const phi = rand() * Math.PI * 2;
      const cosT = rand() * 2 - 1;
      const depthRoll = rand();
      const shellR = depthRoll < 0.16
        ? (32.0 + rand() * 16.0)
        : depthRoll < 0.48
          ? (48.0 + rand() * 24.0)
          : (72.0 + rand() * 26.0);
      const magRoll = rand();
      const rgb = STAR_PAL[Math.floor(rand() * STAR_PAL.length)];

      let size, br;
      if (magRoll > 0.976) {
        size = 2.55 + rand() * 0.95;
        br = 0.88 + rand() * 0.34;
      } else if (magRoll > 0.84) {
        size = 1.60 + rand() * 0.65;
        br = 0.44 + rand() * 0.30;
      } else {
        size = 1.18 + rand() * 0.44;
        br = 0.17 + rand() * 0.22;
      }
      push(shellR, phi, cosT, 0, size, br, 4.0, rand(), rgb);
    }

    return { rawBuf, count: idx };
  }

  class SpicaCosmosEngine {
    constructor(glCanvas) {
      this.canvas = glCanvas;
      this.gl = glCanvas.getContext('webgl2', {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        powerPreference: 'default'
      });

      this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      this.paused = false;
      this.visible = true;
      this.dirty = true;

      // Curated hero vantage + Apple Showcase Bounded Orbit (±38° yaw, ±26° pitch, 1.2s delayed return)
      this.restYaw = 0.0;
      this.restPitch = 0.16;
      this.restDist = 18.2;
      this.baseFov = 1.56;
      this.baseRoll = 0.0;

      this.maxYawOffset = (38 * Math.PI) / 180;
      this.maxPitchOffset = (26 * Math.PI) / 180;
      this.returnDelayMs = 1200;

      this.yaw = this.restYaw - 0.10;
      this.pitch = this.restPitch + 0.07;
      this.dist = this.restDist + 2.4;
      this.ignition = this.reducedMotion ? 1.0 : 0.0;

      this.targetYaw = this.restYaw;
      this.targetPitch = this.restPitch;
      this.targetDist = this.restDist;

      this.rawDragYaw = 0;
      this.rawDragPitch = 0;
      this.velYaw = 0;
      this.velPitch = 0;
      this.dragReleaseTime = 0;
      this.lastZoomTime = 0;

      this.parallaxYaw = 0;
      this.parallaxPitch = 0;
      this.targetParallaxYaw = 0;
      this.targetParallaxPitch = 0;

      this.intentYaw = 0;
      this.intentPitch = 0;
      this.targetIntentYaw = 0;
      this.targetIntentPitch = 0;

      this.accent = 0;
      this.targetAccent = 0;
      this.surge = 0;
      this.targetSurge = 0;
      this.dive = 0;
      this.targetDive = 0;
      this.diveColor = [0.980, 0.973, 0.961];
      this.yOffset = 0.048;

      // Pre-allocated frame scratch buffers (zero per-frame GC allocation!)
      this.matA = new Float32Array(9);
      this.invMatA = new Float32Array(9);
      this.matB = new Float32Array(9);
      this.invMatB = new Float32Array(9);
      this.posA = [-1.96, -0.72, 1.08];
      this.posB = [3.72, 1.36, -2.04];
      this.bp0 = [0, 0, 0];
      this.bp1 = [0, 0, 0];
      this.bp2 = [0, 0, 0];
      this.bp3 = [0, 0, 0];
      this.bMid = [0, 0, 0];

      this.cursorWorld = [0, 0, 0];
      this.prevCursorWorld = [0, 0, 0];
      this.lastMotePtr = { x: -9999, y: -9999 };
      this.pointerCssX = window.innerWidth * 0.5;
      this.pointerCssY = window.innerHeight * 0.5;
      this.cursorStrength = 0;
      this.targetCursorStrength = 0;
      this.lastCam = null;

      // Optical Liquid Glass lens springs (shared window.SPICA_MOTION physics table)
      const M = window.SPICA_MOTION || {
        travel: { omega: 19.0, zeta: 0.62 },
        hoverX: { omega: 18.0, zeta: 0.46 },
        hoverY: { omega: 13.5, zeta: 0.40 },
        press:  { omega: 18.0, zeta: 0.54 },
        pull:   { omega: 18.0, zeta: 0.52 },
        menu:   { omega: 19.0, zeta: 0.66 },
        pxEps: 0.15, pxVelEps: 0.50,
        unitEps: 0.002, unitVelEps: 0.008,
        pressSquish: 0.065
      };
      this.motion = M;
      const mkSpring = (x) => ({ x, v: 0 });
      this.glassPill = {
        cx: mkSpring(0), cy: mkSpring(0), hw: mkSpring(0), hh: mkSpring(0),
        press: mkSpring(0), pullX: mkSpring(0), pullY: mkSpring(0),
        tx: 0, ty: 0, thw: 0, thh: 0, tPress: 0, tPullX: 0, tPullY: 0,
        radius: 22, alpha: 0, tAlpha: 0, initialized: false
      };
      this.glassMenu = {
        baseCx: 0, baseCy: 0, baseHw: 0, baseHh: 0,
        cx: 0, cy: 0, hw: 0, hh: 0,
        prog: mkSpring(0), tProg: 0,
        radius: 40, alpha: 0, cohesion: 0,
        onSync: null
      };
      this.glassAux = {
        cx: mkSpring(0), cy: mkSpring(0), hw: mkSpring(0), hh: mkSpring(0),
        press: mkSpring(0), pullX: mkSpring(0), pullY: mkSpring(0),
        tx: 0, ty: 0, thw: 0, thh: 0, tPress: 0, tPullX: 0, tPullY: 0,
        radius: 20, alpha: 0, tAlpha: 0, initialized: false
      };

      this.dragging = false;
      this.dragMoved = 0;
      this.lastPtr = { x: 0, y: 0 };
      this.activeTouches = new Map();
      this.pinchDist = 0;
      this.simTime = 0;
      this.lastFrame = performance.now();
      this.fbos = {};
      this.contextLost = false;
      this.cachedNoise = null;
      this.cachedPts = null;
      this.assetsRequested = false;
      this.particleCount = 0;
      this.dprScale = (navigator.hardwareConcurrency && navigator.hardwareConcurrency <= 4) ? 0.85 : 1.0;
      this.emaFrameMs = 16.6;
      this.lastGovCheck = performance.now();

      if (!this.gl) {
        this.renderFallback();
        return;
      }

      this.bindContextEvents();
      try {
        this.initGL();
        this.resize();
      } catch (err) {
        this.renderFallback();
        return;
      }
      this.bindEvents();
      this.targetDist = this.restDist;
      this.dist = this.reducedMotion ? this.restDist : this.restDist + 2.4;
      requestAnimationFrame((t) => this.loop(t));
    }

    initGL() {
      const gl = this.gl;
      this.hdrFmt = selectHdrFboFormat(gl);

      this.noiseTex = createNoiseTexture(gl, this.cachedNoise);
      this.liveDust = new LiveStardust3D(gl);

      this.fsVao = gl.createVertexArray();
      gl.bindVertexArray(this.fsVao);
      const fsBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, fsBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      this.nebProg    = linkProgram(gl, FULLSCREEN_VERT, NEBULA_FRAG);
      this.ptProg     = linkProgram(gl, COSMOS_VERT, COSMOS_FRAG);
      this.brightProg = linkProgram(gl, FULLSCREEN_VERT, BRIGHT_FRAG);
      this.blurProg   = linkProgram(gl, FULLSCREEN_VERT, BLUR_FRAG);
      this.finalProg  = linkProgram(gl, FULLSCREEN_VERT, FINAL_FRAG);

      this.nebLoc = {
        noise:       gl.getUniformLocation(this.nebProg, 'u_noise'),
        res:         gl.getUniformLocation(this.nebProg, 'u_res'),
        time:        gl.getUniformLocation(this.nebProg, 'u_time'),
        ro:          gl.getUniformLocation(this.nebProg, 'u_ro'),
        right:       gl.getUniformLocation(this.nebProg, 'u_right'),
        up:          gl.getUniformLocation(this.nebProg, 'u_up'),
        forward:     gl.getUniformLocation(this.nebProg, 'u_forward'),
        fov:         gl.getUniformLocation(this.nebProg, 'u_fov'),
        camDist:     gl.getUniformLocation(this.nebProg, 'u_camDist'),
        yOffset:     gl.getUniformLocation(this.nebProg, 'u_yOffset'),
        posA:        gl.getUniformLocation(this.nebProg, 'u_posA'),
        posB:        gl.getUniformLocation(this.nebProg, 'u_posB'),
        invMatA:     gl.getUniformLocation(this.nebProg, 'u_invMatA'),
        invMatB:     gl.getUniformLocation(this.nebProg, 'u_invMatB'),
        bp0:         gl.getUniformLocation(this.nebProg, 'u_bp0'),
        bp1:         gl.getUniformLocation(this.nebProg, 'u_bp1'),
        bp2:         gl.getUniformLocation(this.nebProg, 'u_bp2'),
        bp3:         gl.getUniformLocation(this.nebProg, 'u_bp3'),
        bMid:        gl.getUniformLocation(this.nebProg, 'u_bMid'),
        rotA:        gl.getUniformLocation(this.nebProg, 'u_rotA'),
        rotB:        gl.getUniformLocation(this.nebProg, 'u_rotB'),
        cursorPos:   gl.getUniformLocation(this.nebProg, 'u_cursorPos'),
        cursorStr:   gl.getUniformLocation(this.nebProg, 'u_cursorStr'),
        breathA:     gl.getUniformLocation(this.nebProg, 'u_breathA'),
        breathB:     gl.getUniformLocation(this.nebProg, 'u_breathB'),
        bridgePulse: gl.getUniformLocation(this.nebProg, 'u_bridgePulse'),
        accent:      gl.getUniformLocation(this.nebProg, 'u_accent'),
        ignition:    gl.getUniformLocation(this.nebProg, 'u_ignition'),
        dive:        gl.getUniformLocation(this.nebProg, 'u_dive')
      };

      // Single cache-coherent 36B/vertex interleaved VBO (populated off-thread via inline Web Worker)
      this.ptVao = gl.createVertexArray();
      gl.bindVertexArray(this.ptVao);
      this.ptBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.ptBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.cachedPts ? this.cachedPts.rawBuf : 36, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 36, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 36, 16);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 36, 32);
      gl.bindVertexArray(null);
      this.particleCount = this.cachedPts ? this.cachedPts.count : 0;

      if (!this.cachedPts || !this.cachedNoise) {
        this.buildAssetsOffThread(window.innerWidth < 768);
      }

      this.ptLoc = {
        noise:       gl.getUniformLocation(this.ptProg, 'u_noise'),
        res:         gl.getUniformLocation(this.ptProg, 'u_res'),
        dpr:         gl.getUniformLocation(this.ptProg, 'u_dpr'),
        time:        gl.getUniformLocation(this.ptProg, 'u_time'),
        ro:          gl.getUniformLocation(this.ptProg, 'u_ro'),
        right:       gl.getUniformLocation(this.ptProg, 'u_right'),
        up:          gl.getUniformLocation(this.ptProg, 'u_up'),
        forward:     gl.getUniformLocation(this.ptProg, 'u_forward'),
        fov:         gl.getUniformLocation(this.ptProg, 'u_fov'),
        camDist:     gl.getUniformLocation(this.ptProg, 'u_camDist'),
        yOffset:     gl.getUniformLocation(this.ptProg, 'u_yOffset'),
        posA:        gl.getUniformLocation(this.ptProg, 'u_posA'),
        posB:        gl.getUniformLocation(this.ptProg, 'u_posB'),
        matA:        gl.getUniformLocation(this.ptProg, 'u_matA'),
        invMatA:     gl.getUniformLocation(this.ptProg, 'u_invMatA'),
        matB:        gl.getUniformLocation(this.ptProg, 'u_matB'),
        invMatB:     gl.getUniformLocation(this.ptProg, 'u_invMatB'),
        bp0:         gl.getUniformLocation(this.ptProg, 'u_bp0'),
        bp1:         gl.getUniformLocation(this.ptProg, 'u_bp1'),
        bp2:         gl.getUniformLocation(this.ptProg, 'u_bp2'),
        bp3:         gl.getUniformLocation(this.ptProg, 'u_bp3'),
        rotA:        gl.getUniformLocation(this.ptProg, 'u_rotA'),
        rotB:        gl.getUniformLocation(this.ptProg, 'u_rotB'),
        cursorPos:   gl.getUniformLocation(this.ptProg, 'u_cursorPos'),
        cursorStr:   gl.getUniformLocation(this.ptProg, 'u_cursorStr'),
        breathA:     gl.getUniformLocation(this.ptProg, 'u_breathA'),
        breathB:     gl.getUniformLocation(this.ptProg, 'u_breathB'),
        bridgePulse: gl.getUniformLocation(this.ptProg, 'u_bridgePulse'),
        accent:      gl.getUniformLocation(this.ptProg, 'u_accent'),
        ignition:    gl.getUniformLocation(this.ptProg, 'u_ignition'),
        dive:        gl.getUniformLocation(this.ptProg, 'u_dive')
      };

      this.brightLoc = {
        nebula: gl.getUniformLocation(this.brightProg, 'u_nebula'),
        scene:  gl.getUniformLocation(this.brightProg, 'u_scene'),
        texel:  gl.getUniformLocation(this.brightProg, 'u_texel')
      };
      this.blurLoc = {
        tex: gl.getUniformLocation(this.blurProg, 'u_tex'),
        dir: gl.getUniformLocation(this.blurProg, 'u_dir')
      };
      this.finalLoc = {
        nebula:   gl.getUniformLocation(this.finalProg, 'u_nebula'),
        scene:    gl.getUniformLocation(this.finalProg, 'u_scene'),
        bloom1:   gl.getUniformLocation(this.finalProg, 'u_bloom1'),
        bloom2:   gl.getUniformLocation(this.finalProg, 'u_bloom2'),
        dive:     gl.getUniformLocation(this.finalProg, 'u_dive'),
        diveCol:  gl.getUniformLocation(this.finalProg, 'u_diveCol'),
        surge:    gl.getUniformLocation(this.finalProg, 'u_surge'),
        viewport: gl.getUniformLocation(this.finalProg, 'u_viewport'),
        pointer:  gl.getUniformLocation(this.finalProg, 'u_pointer'),
        pill:     gl.getUniformLocation(this.finalProg, 'u_pill'),
        pillMeta: gl.getUniformLocation(this.finalProg, 'u_pillMeta'),
        menu:     gl.getUniformLocation(this.finalProg, 'u_menu'),
        menuMeta: gl.getUniformLocation(this.finalProg, 'u_menuMeta'),
        aux:      gl.getUniformLocation(this.finalProg, 'u_aux'),
        auxMeta:  gl.getUniformLocation(this.finalProg, 'u_auxMeta')
      };
      this.syncGlassReadyClass();
    }

    rebuildFBOs(w, h) {
      const gl = this.gl;
      Object.values(this.fbos).forEach((f) => destroyFBO(gl, f));

      // Split-resolution HDR pipeline: half-res volumetric nebula + full-res crisp stars + 1/4 & 1/8 bloom!
      const nw  = Math.max(128, Math.floor(w * 0.5));
      const nh  = Math.max(128, Math.floor(h * 0.5));
      const b1w = Math.max(64,  Math.floor(w * 0.25));
      const b1h = Math.max(64,  Math.floor(h * 0.25));
      const b2w = Math.max(48,  Math.floor(w * 0.125));
      const b2h = Math.max(48,  Math.floor(h * 0.125));
      const fmt = this.hdrFmt;
      this.fbos = {
        nebula: createFBO(gl, nw,  nh,  fmt),
        scene:  createFBO(gl, w,   h,   fmt),
        b1a:    createFBO(gl, b1w, b1h, fmt),
        b1b:    createFBO(gl, b1w, b1h, fmt),
        b2a:    createFBO(gl, b2w, b2h, fmt),
        b2b:    createFBO(gl, b2w, b2h, fmt)
      };
    }

    bindContextEvents() {
      this.canvas.addEventListener('webglcontextlost', (e) => {
        e.preventDefault();
        this.contextLost = true;
        this.renderFallback();
      }, false);

      this.canvas.addEventListener('webglcontextrestored', () => {
        this.contextLost = false;
        this.canvas.style.background = '';
        this.fbos = {};
        try {
          this.initGL();
          this.resize();
          this.lastFrame = performance.now();
          this.dirty = true;
        } catch (err) {
          this.renderFallback();
        }
      }, false);
    }

    buildAssetsOffThread(isMobile) {
      if (this.assetsRequested) return;
      this.assetsRequested = true;

      const upload = (noise, pts) => {
        this.cachedNoise = noise;
        this.cachedPts = pts;
        if (!this.gl || this.contextLost) return;
        const gl = this.gl;
        gl.bindTexture(gl.TEXTURE_2D, this.noiseTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, noise.N, noise.N, 0, gl.RGBA, gl.UNSIGNED_BYTE, noise.data);
        gl.bindVertexArray(this.ptVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.ptBuf);
        gl.bufferData(gl.ARRAY_BUFFER, pts.rawBuf, gl.STATIC_DRAW);
        gl.bindVertexArray(null);
        this.particleCount = pts.count;
        this.dirty = true;
      };

      if (typeof Worker === 'function' && typeof Blob === 'function') {
        try {
          const workerCode = [
            mix3.toString(),
            generateNoiseBytes.toString(),
            buildSpicaCosmos.toString(),
            'onmessage = (e) => { const noise = generateNoiseBytes(); const pts = buildSpicaCosmos(e.data); postMessage({ noise, pts }, [noise.data.buffer, pts.rawBuf]); };'
          ].join('\n');
          const url = URL.createObjectURL(new Blob([workerCode], { type: 'application/javascript' }));
          const w = new Worker(url);
          w.onmessage = (e) => {
            URL.revokeObjectURL(url);
            w.terminate();
            upload(e.data.noise, e.data.pts);
          };
          w.onerror = () => {
            URL.revokeObjectURL(url);
            w.terminate();
            upload(generateNoiseBytes(), buildSpicaCosmos(isMobile));
          };
          w.postMessage(isMobile);
          return;
        } catch (err) {}
      }

      upload(generateNoiseBytes(), buildSpicaCosmos(isMobile));
    }

    renderFallback() {
      this.syncGlassReadyClass(false);
      this.canvas.style.background =
        'radial-gradient(ellipse 36% 24% at 38% 54%, rgba(255, 224, 198, 0.34), rgba(110, 152, 232, 0.14) 44%, transparent 74%), ' +
        'radial-gradient(ellipse 22% 16% at 66% 36%, rgba(242, 156, 195, 0.28), rgba(162, 118, 220, 0.10) 48%, transparent 76%), ' +
        '#0A0713';
    }

    isGlassReady() {
      return !!(this.gl && !this.contextLost && !this.reducedMotion);
    }

    syncGlassReadyClass(forceState) {
      const ready = forceState !== undefined ? !!forceState : this.isGlassReady();
      if (document.body) {
        document.body.classList.toggle('portal-glass-ready', ready);
      }
      if (!ready && this.glassMenu && typeof this.glassMenu.onSync === 'function') {
        this.glassMenu.onSync(null);
      }
    }

    resize() {
      const isMobile = window.innerWidth < 768;
      const baseDpr = Math.min(window.devicePixelRatio || 1, isMobile ? 1.5 : 2.0);
      this.dpr = Math.max(0.75, +(baseDpr * (this.dprScale || 1.0)).toFixed(2));
      const w = Math.max(1, Math.floor(window.innerWidth * this.dpr));
      const h = Math.max(1, Math.floor(window.innerHeight * this.dpr));
      if (this.canvas.width !== w || this.canvas.height !== h || !this.fbos.scene) {
        this.canvas.width = w;
        this.canvas.height = h;
        if (this.gl && !this.contextLost) this.rebuildFBOs(w, h);
        this.dirty = true;
      }
      const aspect = window.innerWidth / Math.max(window.innerHeight, 1);
      this.restDist = aspect < 1.38
        ? 18.2 + (1.38 - Math.max(aspect, 0.72)) * 9.2
        : 18.2;
      if (!this.dragging && performance.now() - this.lastZoomTime > 2000) {
        this.targetDist = this.restDist;
      }
      this.yOffset = aspect > 1.1 ? 0.048 : 0.036;
    }

    updateFrameGeometry(binAng) {
      const c = Math.cos(binAng), s = Math.sin(binAng);
      const dx = c * 0.8350 - s * 0.5088;
      const dy = c * 0.3050 + s * 0.1108;
      const dz = -c * 0.4580 - s * 0.8537;
      this.posA[0] = -2.35 * dx; this.posA[1] = -2.35 * dy; this.posA[2] = -2.35 * dz;
      this.posB[0] =  4.45 * dx; this.posB[1] =  4.45 * dy; this.posB[2] =  4.45 * dz;

      fillRotMat3(this.matA, this.invMatA, BASE_A_X, BASE_A_Y, BASE_A_Z, binAng);
      fillRotMat3(this.matB, this.invMatB, BASE_B_X, BASE_B_Y, BASE_B_Z, binAng);

      // Compute exact 3D S-curve tidal bridge endpoints & tangents ONCE per frame on CPU!
      const pA = rotY3(BRIDGE_LOC_A, binAng);
      const tA = rotY3(BRIDGE_TANG_A, binAng);
      const pB = rotY3(BRIDGE_LOC_B, binAng);
      const tB = rotY3(BRIDGE_TANG_B, binAng);

      for (let i = 0; i < 3; i++) {
        this.bp0[i] = this.posA[i] + pA[i];
        this.bp3[i] = this.posB[i] + pB[i];
        this.bp1[i] = this.bp0[i] + tA[i] * 1.95;
        this.bp2[i] = this.bp3[i] - tB[i] * 1.65;
        this.bMid[i] = 0.5 * (this.bp0[i] + this.bp3[i]);
      }
    }

    getCameraState(curYaw, curPitch, effDist, curRoll, targetCenter) {
      const diveT = this.dive * this.dive * (3 - 2 * this.dive);
      const dist = effDist + (2.4 - effDist) * diveT;
      const fov  = this.baseFov + (1.02 - this.baseFov) * diveT;

      const lookAt = [targetCenter[0] * diveT, targetCenter[1] * diveT, targetCenter[2] * diveT];
      const ro = [
        lookAt[0] + dist * Math.cos(curPitch) * Math.sin(curYaw),
        lookAt[1] + dist * Math.sin(curPitch),
        lookAt[2] + dist * Math.cos(curPitch) * Math.cos(curYaw)
      ];
      const fx = lookAt[0] - ro[0], fy = lookAt[1] - ro[1], fz = lookAt[2] - ro[2];
      const fLen = Math.hypot(fx, fy, fz) || 1;
      const forward = [fx / fLen, fy / fLen, fz / fLen];

      const wu = Math.abs(forward[1]) > 0.998 ? [0, 0, 1] : [0, 1, 0];
      const rx0 = forward[1] * wu[2] - forward[2] * wu[1];
      const ry0 = forward[2] * wu[0] - forward[0] * wu[2];
      const rz0 = forward[0] * wu[1] - forward[1] * wu[0];
      const rLen = Math.hypot(rx0, ry0, rz0) || 1;
      const right0 = [rx0 / rLen, ry0 / rLen, rz0 / rLen];

      const up0 = [
        right0[1] * forward[2] - right0[2] * forward[1],
        right0[2] * forward[0] - right0[0] * forward[2],
        right0[0] * forward[1] - right0[1] * forward[0]
      ];

      const cr = Math.cos(curRoll), sr = Math.sin(curRoll);
      const right = [
        right0[0] * cr + up0[0] * sr,
        right0[1] * cr + up0[1] * sr,
        right0[2] * cr + up0[2] * sr
      ];
      const up = [
        -right0[0] * sr + up0[0] * cr,
        -right0[1] * sr + up0[1] * cr,
        -right0[2] * sr + up0[2] * cr
      ];

      return { ro, forward, right, up, dist, fov, yOffset: this.yOffset, dive: this.dive };
    }

    screenToWorld3D(clientX, clientY, cam) {
      const w = window.innerWidth, h = window.innerHeight;
      const minDim = Math.min(w, h);
      const ux = (clientX - 0.5 * w) / minDim;
      const uy = (0.5 * h - clientY) / minDim - cam.yOffset * (1.0 - cam.dive);

      const rd = norm3([
        cam.forward[0] * cam.fov + ux * cam.right[0] + uy * cam.up[0],
        cam.forward[1] * cam.fov + ux * cam.right[1] + uy * cam.up[1],
        cam.forward[2] * cam.fov + ux * cam.right[2] + uy * cam.up[2]
      ]);

      const ocA = [this.posA[0] - cam.ro[0], this.posA[1] - cam.ro[1], this.posA[2] - cam.ro[2]];
      const tA = Math.max(dot3(ocA, rd), 1.0);
      const dA = Math.hypot(ocA[0] - rd[0] * tA, ocA[1] - rd[1] * tA, ocA[2] - rd[2] * tA);

      const ocB = [this.posB[0] - cam.ro[0], this.posB[1] - cam.ro[1], this.posB[2] - cam.ro[2]];
      const tB = Math.max(dot3(ocB, rd), 1.0);
      const dB = Math.hypot(ocB[0] - rd[0] * tB, ocB[1] - rd[1] * tB, ocB[2] - rd[2] * tB);

      const den0 = dot3(rd, cam.forward) || 1;
      const tOrigin = -dot3(cam.ro, cam.forward) / den0;

      const wA = Math.exp(-(dA * dA) / 14.0);
      const wB = Math.exp(-(dB * dB) / 7.5);
      const t = (tA * wA + tB * wB + tOrigin * 0.25) / (wA + wB + 0.25);

      return [
        cam.ro[0] + rd[0] * t,
        cam.ro[1] + rd[1] * t,
        cam.ro[2] + rd[2] * t
      ];
    }

    bindEvents() {
      window.addEventListener('resize', () => this.resize(), { passive: true });
      document.addEventListener('visibilitychange', () => {
        this.visible = !document.hidden;
        if (this.visible) {
          this.lastFrame = performance.now();
          this.dirty = true;
        }
      });

      let lastMoteTime = 0;
      window.addEventListener('pointermove', (e) => {
        this.pointerCssX = e.clientX;
        this.pointerCssY = e.clientY;
        const nx = (e.clientX / window.innerWidth) * 2 - 1;
        const ny = (e.clientY / window.innerHeight) * 2 - 1;
        this.dirty = true;

        if (e.pointerType === 'touch' && this.activeTouches.has(e.pointerId)) {
          this.activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY });
          if (this.activeTouches.size === 2) {
            const pts = Array.from(this.activeTouches.values());
            const distNow = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
            if (this.pinchDist > 0) {
              const delta = this.pinchDist - distNow;
              const minDist = Math.max(13.2, this.restDist - 4.8);
              const maxDist = this.restDist + 5.6;
              this.targetDist = Math.max(minDist, Math.min(maxDist, this.targetDist + delta * 0.03));
              this.lastZoomTime = performance.now();
            }
            this.pinchDist = distNow;
            this.dragging = false;
            return;
          }
        }

        if (this.dragging) {
          const dx = e.clientX - this.lastPtr.x;
          const dy = e.clientY - this.lastPtr.y;
          this.dragMoved += Math.hypot(dx, dy);

          const dYaw = -dx * 0.0046;
          const dPitch = dy * 0.0042;
          this.rawDragYaw += dYaw;
          this.rawDragPitch += dPitch;
          this.velYaw = this.velYaw * 0.55 + dYaw * 0.45;
          this.velPitch = this.velPitch * 0.55 + dPitch * 0.45;

          this.targetYaw = this.restYaw + rubberBand(this.rawDragYaw, this.maxYawOffset, 0.14);
          this.targetPitch = this.restPitch + rubberBand(this.rawDragPitch, this.maxPitchOffset, 0.11);

          this.lastPtr = { x: e.clientX, y: e.clientY };
          this.targetCursorStrength = 0;
          return;
        }

        this.targetParallaxYaw   = -nx * 0.105;
        this.targetParallaxPitch = -ny * 0.062;

        if (!this.lastCam || this.reducedMotion || this.paused) return;
        if (e.target.closest('[data-ui-interactive]')) {
          this.targetCursorStrength = 0;
          return;
        }

        const wp = this.screenToWorld3D(e.clientX, e.clientY, this.lastCam);
        const velHint = [
          (wp[0] - this.prevCursorWorld[0]) * 5.0,
          (wp[1] - this.prevCursorWorld[1]) * 5.0,
          (wp[2] - this.prevCursorWorld[2]) * 5.0
        ];
        this.prevCursorWorld = [wp[0], wp[1], wp[2]];
        this.cursorWorld = wp;
        this.targetCursorStrength = 1.0;

        const now = performance.now();
        const ptrStep = Math.hypot(e.clientX - this.lastMotePtr.x, e.clientY - this.lastMotePtr.y);
        if (now - lastMoteTime > 22 && ptrStep > 5 && this.liveDust) {
          lastMoteTime = now;
          this.lastMotePtr = { x: e.clientX, y: e.clientY };
          this.liveDust.spawnCursorMotes(wp, velHint);
        }
      }, { passive: true });

      window.addEventListener('pointerleave', () => {
        this.targetCursorStrength = 0;
        this.dirty = true;
      }, { passive: true });

      window.addEventListener('pointerdown', (e) => {
        if (e.button !== 0 && e.pointerType !== 'touch') return;
        if (e.target.closest('[data-ui-interactive]')) return;
        if (e.pointerType === 'touch') {
          this.activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY });
          if (this.activeTouches.size === 2) {
            const pts = Array.from(this.activeTouches.values());
            this.pinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
            this.dragging = false;
            document.body.classList.remove('is-dragging');
            return;
          }
        }
        this.dragging = true;
        this.dirty = true;
        this.dragMoved = 0;
        this.velYaw = 0;
        this.velPitch = 0;
        this.rawDragYaw = this.targetYaw - this.restYaw;
        this.rawDragPitch = this.targetPitch - this.restPitch;
        this.lastPtr = { x: e.clientX, y: e.clientY };
        document.body.classList.add('is-dragging');
      });

      const endDrag = (e) => {
        if (e && e.pointerType === 'touch') {
          this.activeTouches.delete(e.pointerId);
          if (this.activeTouches.size < 2) this.pinchDist = 0;
        }
        if (!this.dragging) return;
        this.dragging = false;
        this.dirty = true;
        this.dragReleaseTime = performance.now();
        document.body.classList.remove('is-dragging');

        const clampedYawOff = Math.max(-this.maxYawOffset, Math.min(this.maxYawOffset, this.targetYaw - this.restYaw));
        const clampedPitchOff = Math.max(-this.maxPitchOffset, Math.min(this.maxPitchOffset, this.targetPitch - this.restPitch));
        this.targetYaw = this.restYaw + clampedYawOff;
        this.targetPitch = this.restPitch + clampedPitchOff;

        if (this.dragMoved < 6 && e && this.lastCam && this.liveDust && !this.paused && !this.reducedMotion) {
          const wp = this.screenToWorld3D(e.clientX, e.clientY, this.lastCam);
          this.liveDust.spawnClickWisp(wp);
        }
      };
      window.addEventListener('pointerup', endDrag);
      window.addEventListener('pointercancel', endDrag);

      window.addEventListener('wheel', (e) => {
        if (e.target.closest('[data-ui-interactive]')) return;
        this.lastZoomTime = performance.now();
        this.dirty = true;
        const minDist = Math.max(13.2, this.restDist - 4.8);
        const maxDist = this.restDist + 5.6;
        this.targetDist = Math.max(minDist, Math.min(maxDist, this.targetDist + e.deltaY * 0.0075));
      }, { passive: true });

      window.addEventListener('dblclick', (e) => {
        if (e.target.closest('[data-ui-interactive]')) return;
        this.resetOrbit();
      });
    }

    resetOrbit() {
      this.velYaw = 0;
      this.velPitch = 0;
      this.rawDragYaw = 0;
      this.rawDragPitch = 0;
      this.targetYaw = this.restYaw;
      this.targetPitch = this.restPitch;
      this.targetDist = this.restDist;
      this.dirty = true;
    }

    togglePause() {
      this.paused = !this.paused;
      this.dirty = true;
      return this.paused;
    }

    setDestinationIntent(dest) {
      this.dirty = true;
      if (dest === 'writing') {
        this.targetIntentYaw = -0.095;
        this.targetIntentPitch = -0.038;
        this.targetAccent = 0.68;
        this.targetSurge = 0.24;
      } else if (dest === 'projects') {
        this.targetIntentYaw = 0.02;
        this.targetIntentPitch = 0.042;
        this.targetAccent = 0.50;
        this.targetSurge = 0.18;
      } else if (dest === 'about') {
        this.targetIntentYaw = 0.095;
        this.targetIntentPitch = -0.02;
        this.targetAccent = 0.58;
        this.targetSurge = 0.18;
      } else {
        this.targetIntentYaw = 0;
        this.targetIntentPitch = 0;
        this.targetAccent = 0;
        this.targetSurge = 0;
      }
    }

    setInnerTheme(mode) {
      this.diveColor = mode === 'dark' ? [0.086, 0.075, 0.114] : [0.980, 0.973, 0.961];
      this.dirty = true;
    }

    setDive(active) {
      this.targetDive = active ? 1 : 0;
      this.dirty = true;
    }

    _updateLensTarget(slot, rect, opts) {
      opts = opts || {};
      this.dirty = true;
      if (!rect || opts.visible === false) {
        slot.tAlpha = 0;
        slot.tPress = 0;
        slot.tPullX = 0;
        slot.tPullY = 0;
        return;
      }
      const cx = rect.left + rect.width * 0.5;
      const cy = rect.top + rect.height * 0.5;
      const hw = rect.width * 0.5;
      const hh = rect.height * 0.5;
      const emerging = !slot.initialized || slot.alpha < 0.06;
      slot.tx = cx;
      slot.ty = cy;
      slot.thw = hw;
      slot.thh = hh;
      if (opts.radius !== undefined) slot.radius = opts.radius;
      slot.tAlpha = opts.alpha !== undefined ? opts.alpha : 1;
      if (opts.pressed !== undefined) slot.tPress = opts.pressed ? 1 : 0;
      if (opts.pullX !== undefined) slot.tPullX = opts.pullX;
      if (opts.pullY !== undefined) slot.tPullY = opts.pullY;

      if (emerging || this.reducedMotion) {
        slot.initialized = true;
        slot.cx.x = cx; slot.cx.v = 0;
        slot.cy.x = cy; slot.cy.v = 0;
        slot.hw.x = this.reducedMotion ? hw : hw * 0.93;
        slot.hw.v = 0;
        slot.hh.x = this.reducedMotion ? hh : hh * 0.90;
        slot.hh.v = 0;
      }
    }

    setGlassPill(rect, opts) {
      this._updateLensTarget(this.glassPill, rect, opts);
    }

    setGlassAux(rect, opts) {
      this._updateLensTarget(this.glassAux, rect, opts);
    }

    setGlassMenu(rect, opts) {
      opts = opts || {};
      this.dirty = true;
      const gm = this.glassMenu;
      if (rect) {
        gm.baseCx = rect.left + rect.width * 0.5;
        gm.baseCy = rect.top + rect.height * 0.5;
        gm.baseHw = rect.width * 0.5;
        gm.baseHh = rect.height * 0.5;
      }
      if (opts.radius !== undefined) gm.radius = opts.radius;
      if (typeof opts.onSync === 'function') gm.onSync = opts.onSync;
      if (opts.visible !== undefined) {
        gm.tProg = opts.visible ? 1 : 0;
        if (this.reducedMotion) {
          gm.prog.x = gm.tProg;
          gm.prog.v = 0;
        }
      }
      this._syncMenuGeometry();
    }

    _syncMenuGeometry() {
      const gm = this.glassMenu;
      const p = gm.prog.x;
      const alpha = Math.max(0, Math.min(1, p));
      const scale = 0.96 + 0.04 * p;
      const ty = (1 - p) * 10;
      const hw = gm.baseHw * scale;
      const hh = gm.baseHh * scale;
      const baseBottom = gm.baseCy + gm.baseHh;
      gm.cx = gm.baseCx;
      gm.cy = (baseBottom + ty) - hh;
      gm.hw = hw;
      gm.hh = hh;
      gm.alpha = alpha;
      gm.cohesion = alpha;
      if (typeof gm.onSync === 'function' && this.isGlassReady()) {
        gm.onSync(alpha, scale, ty, gm.tProg > 0.5 || alpha > 0.002);
      }
    }

    _stepSpring(s, target, spec, dt, eps, velEps) {
      const f = -spec.omega * spec.omega * (s.x - target) - 2 * spec.zeta * spec.omega * s.v;
      s.v += f * dt;
      s.x += s.v * dt;
      if (Math.abs(s.x - target) < eps && Math.abs(s.v) < velEps) {
        s.x = target;
        s.v = 0;
        return 0;
      }
      return Math.abs(s.x - target) + Math.abs(s.v) * 0.05;
    }

    stepGlassSprings(dt) {
      const M = this.motion;
      let motion = 0;
      const stepLens = (slot) => {
        const aRate = 1 - Math.exp(-dt * (slot.tAlpha > slot.alpha ? 14.0 : 12.0));
        slot.alpha += (slot.tAlpha - slot.alpha) * aRate;
        if (Math.abs(slot.tAlpha - slot.alpha) < M.unitEps) slot.alpha = slot.tAlpha;
        motion += Math.abs(slot.tAlpha - slot.alpha);

        if (slot.alpha > M.unitEps || slot.tAlpha > M.unitEps) {
          motion += this._stepSpring(slot.cx, slot.tx, M.travel, dt, M.pxEps, M.pxVelEps) * 0.01;
          motion += this._stepSpring(slot.cy, slot.ty, M.travel, dt, M.pxEps, M.pxVelEps) * 0.01;
          motion += this._stepSpring(slot.hw, slot.thw, M.hoverX, dt, M.pxEps, M.pxVelEps) * 0.01;
          motion += this._stepSpring(slot.hh, slot.thh, M.hoverY, dt, M.pxEps, M.pxVelEps) * 0.01;
          motion += this._stepSpring(slot.press, slot.tPress, M.press, dt, M.unitEps, M.unitVelEps);
          motion += this._stepSpring(slot.pullX, slot.tPullX, M.pull, dt, M.pxEps, M.pxVelEps) * 0.05;
          motion += this._stepSpring(slot.pullY, slot.tPullY, M.pull, dt, M.pxEps, M.pxVelEps) * 0.05;
        }
      };

      stepLens(this.glassPill);
      stepLens(this.glassAux);

      const gm = this.glassMenu;
      const menuMove = this._stepSpring(gm.prog, gm.tProg, M.menu, dt, M.unitEps, M.unitVelEps);
      if (menuMove > 0 || gm.alpha > 0 || gm.tProg > 0) {
        this._syncMenuGeometry();
      }
      motion += menuMove;
      return motion;
    }

    drawFS() {
      const gl = this.gl;
      gl.bindVertexArray(this.fsVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    blurPass(srcFBO, tmpFBO, dstFBO, sx, sy) {
      const gl = this.gl;
      gl.useProgram(this.blurProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.uniform1i(this.blurLoc.tex, 0);

      gl.bindFramebuffer(gl.FRAMEBUFFER, tmpFBO.fbo);
      gl.viewport(0, 0, tmpFBO.w, tmpFBO.h);
      gl.bindTexture(gl.TEXTURE_2D, srcFBO.tex);
      gl.uniform2f(this.blurLoc.dir, sx / srcFBO.w, 0);
      this.drawFS();

      gl.bindFramebuffer(gl.FRAMEBUFFER, dstFBO.fbo);
      gl.viewport(0, 0, dstFBO.w, dstFBO.h);
      gl.bindTexture(gl.TEXTURE_2D, tmpFBO.tex);
      gl.uniform2f(this.blurLoc.dir, 0, sy / tmpFBO.h);
      this.drawFS();
    }

    loop(now) {
      requestAnimationFrame((t) => this.loop(t));
      if (!this.visible || this.contextLost) return;

      const rawMs = now - this.lastFrame;
      const dt = Math.min(0.05, Math.max(0.001, rawMs / 1000));
      this.lastFrame = now;

      const animating = !this.paused && !this.reducedMotion;
      if (animating) {
        this.simTime += dt;
        this.targetCursorStrength *= Math.exp(-dt * 0.72);
        if (rawMs > 0 && rawMs < 200 && this.particleCount > 0) {
          this.emaFrameMs = this.emaFrameMs * 0.92 + rawMs * 0.08;
          if (now - this.lastGovCheck > 1000) {
            this.lastGovCheck = now;
            if (this.emaFrameMs > 26 && this.dprScale > 0.6) {
              this.dprScale = Math.max(0.6, +(this.dprScale - 0.15).toFixed(2));
              this.resize();
            } else if (this.emaFrameMs < 18 && this.dprScale < 1.0) {
              this.dprScale = Math.min(1.0, +(this.dprScale + 0.1).toFixed(2));
              this.resize();
            }
          }
        }
      }

      if (!this.dragging) {
        const sinceRelease = now - this.dragReleaseTime;
        if (Math.abs(this.velYaw) > 0.0001 || Math.abs(this.velPitch) > 0.0001) {
          const coastScale = dt * 60;
          const nextYawOff = Math.max(-this.maxYawOffset, Math.min(this.maxYawOffset, (this.targetYaw - this.restYaw) + this.velYaw * coastScale));
          const nextPitchOff = Math.max(-this.maxPitchOffset, Math.min(this.maxPitchOffset, (this.targetPitch - this.restPitch) + this.velPitch * coastScale));
          this.targetYaw = this.restYaw + nextYawOff;
          this.targetPitch = this.restPitch + nextPitchOff;
          const coastDecay = Math.exp(-dt * 7.5);
          this.velYaw *= coastDecay;
          this.velPitch *= coastDecay;
        }
        if (sinceRelease > this.returnDelayMs) {
          const returnRamp = Math.min(1.0, (sinceRelease - this.returnDelayMs) / 500);
          const returnRate = 1 - Math.exp(-dt * 1.45 * returnRamp);
          this.targetYaw   += (this.restYaw - this.targetYaw) * returnRate;
          this.targetPitch += (this.restPitch - this.targetPitch) * returnRate;
        }
        if (now - this.lastZoomTime > 2200) {
          const zoomReturn = 1 - Math.exp(-dt * 1.15);
          this.targetDist += (this.restDist - this.targetDist) * zoomReturn;
        }
      }

      const ease = 1 - Math.exp(-dt * (this.dragging ? 11.5 : 5.2));
      const slow = 1 - Math.exp(-dt * 2.8);

      this.ignition       += (1 - this.ignition) * (1 - Math.exp(-dt * 2.2));
      this.yaw            += (this.targetYaw - this.yaw) * ease;
      this.pitch          += (this.targetPitch - this.pitch) * ease;
      this.dist           += (this.targetDist - this.dist) * ease;
      this.parallaxYaw    += (this.targetParallaxYaw - this.parallaxYaw) * slow;
      this.parallaxPitch  += (this.targetParallaxPitch - this.parallaxPitch) * slow;
      this.intentYaw      += (this.targetIntentYaw - this.intentYaw) * ease;
      this.intentPitch    += (this.targetIntentPitch - this.intentPitch) * ease;
      this.accent         += (this.targetAccent - this.accent) * ease;
      this.surge          += (this.targetSurge - this.surge) * ease;
      this.dive           += (this.targetDive - this.dive) * (1 - Math.exp(-dt * 6.5));
      this.cursorStrength += (this.targetCursorStrength - this.cursorStrength) * (1 - Math.exp(-dt * 7.5));
      const glassMotion = this.stepGlassSprings(dt);

      // Zero-GPU idle skip when paused/reduced-motion and all camera/UI springs have settled!
      if (!animating && !this.dragging && !this.dirty) {
        const delta =
          Math.abs(1 - this.ignition) +
          Math.abs(this.targetYaw - this.yaw) +
          Math.abs(this.targetPitch - this.pitch) +
          Math.abs(this.targetDist - this.dist) +
          Math.abs(this.targetParallaxYaw - this.parallaxYaw) +
          Math.abs(this.targetParallaxPitch - this.parallaxPitch) +
          Math.abs(this.targetIntentYaw - this.intentYaw) +
          Math.abs(this.targetIntentPitch - this.intentPitch) +
          Math.abs(this.targetAccent - this.accent) +
          Math.abs(this.targetDive - this.dive) +
          Math.abs(this.targetCursorStrength - this.cursorStrength) +
          glassMotion;
        if (delta < 0.0004) return;
      }
      this.dirty = false;

      const gl = this.gl;
      const { nebula, scene, b1a, b1b, b2a, b2b } = this.fbos;
      if (!scene || !nebula) return;

      const breathA = 0.5 + 0.5 * Math.sin(this.simTime * 0.86);
      const breathB = 0.5 + 0.5 * Math.sin(this.simTime * 0.86 - 1.15);
      const bridgePulse = (this.simTime * 0.14) % 1.0;

      const binAng = Math.sin(this.simTime * 0.11) * 0.095;
      const rotA   = Math.sin(this.simTime * 0.17) * 0.024;
      const rotB   = Math.sin(this.simTime * 0.21) * 0.032;
      this.updateFrameGeometry(binAng);

      const isPortrait = window.innerHeight > window.innerWidth * 1.05;
      const floatAmt = this.dragging ? 0.0 : 1.0;
      const idleBreathYaw   = floatAmt * Math.sin(this.simTime * 0.24) * 0.052;
      const idleBreathPitch = floatAmt * Math.sin(this.simTime * 0.36 + 0.6) * 0.026;
      const idleBreathDist  = floatAmt * Math.cos(this.simTime * 0.43) * 0.26;

      const curYaw = this.yaw + this.parallaxYaw + this.intentYaw + idleBreathYaw;
      const curPitch = Math.max(-1.15, Math.min(1.15, this.pitch + this.parallaxPitch + this.intentPitch + idleBreathPitch));
      const curRoll = (isPortrait ? -0.44 : this.baseRoll) * Math.cos(curPitch);
      const mobilePull = isPortrait ? 3.2 : 0.0;
      const effDist = this.dist + idleBreathDist + mobilePull - this.surge * 0.55;

      const cam = this.getCameraState(curYaw, curPitch, effDist, curRoll, this.posA);
      this.lastCam = cam;

      if (animating && this.liveDust && this.dive < 0.85) {
        this.liveDust.step(dt, this.posA, this.posB);
      }

      // ── Pass 1 (Half-Res Volumetric FBO: 4x fewer fragments, 6 steps x 2 taps!) ──
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, nebula.fbo);
      gl.viewport(0, 0, nebula.w, nebula.h);
      gl.useProgram(this.nebProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.noiseTex);
      gl.uniform1i(this.nebLoc.noise, 0);
      gl.uniform2f(this.nebLoc.res, nebula.w, nebula.h);
      gl.uniform1f(this.nebLoc.time, this.simTime);
      gl.uniform3f(this.nebLoc.ro, cam.ro[0], cam.ro[1], cam.ro[2]);
      gl.uniform3f(this.nebLoc.right, cam.right[0], cam.right[1], cam.right[2]);
      gl.uniform3f(this.nebLoc.up, cam.up[0], cam.up[1], cam.up[2]);
      gl.uniform3f(this.nebLoc.forward, cam.forward[0], cam.forward[1], cam.forward[2]);
      gl.uniform1f(this.nebLoc.fov, cam.fov);
      gl.uniform1f(this.nebLoc.camDist, cam.dist);
      gl.uniform1f(this.nebLoc.yOffset, this.yOffset);
      gl.uniform3f(this.nebLoc.posA, this.posA[0], this.posA[1], this.posA[2]);
      gl.uniform3f(this.nebLoc.posB, this.posB[0], this.posB[1], this.posB[2]);
      gl.uniformMatrix3fv(this.nebLoc.invMatA, false, this.invMatA);
      gl.uniformMatrix3fv(this.nebLoc.invMatB, false, this.invMatB);
      gl.uniform3f(this.nebLoc.bp0, this.bp0[0], this.bp0[1], this.bp0[2]);
      gl.uniform3f(this.nebLoc.bp1, this.bp1[0], this.bp1[1], this.bp1[2]);
      gl.uniform3f(this.nebLoc.bp2, this.bp2[0], this.bp2[1], this.bp2[2]);
      gl.uniform3f(this.nebLoc.bp3, this.bp3[0], this.bp3[1], this.bp3[2]);
      gl.uniform3f(this.nebLoc.bMid, this.bMid[0], this.bMid[1], this.bMid[2]);
      gl.uniform1f(this.nebLoc.rotA, rotA);
      gl.uniform1f(this.nebLoc.rotB, rotB);
      gl.uniform3f(this.nebLoc.cursorPos, this.cursorWorld[0], this.cursorWorld[1], this.cursorWorld[2]);
      gl.uniform1f(this.nebLoc.cursorStr, this.cursorStrength);
      gl.uniform1f(this.nebLoc.breathA, breathA);
      gl.uniform1f(this.nebLoc.breathB, breathB);
      gl.uniform1f(this.nebLoc.bridgePulse, bridgePulse);
      gl.uniform1f(this.nebLoc.accent, this.accent + this.surge * 0.45);
      gl.uniform1f(this.nebLoc.ignition, this.ignition);
      gl.uniform1f(this.nebLoc.dive, this.dive);
      this.drawFS();

      // ── Pass 2A & 2B (Full-Res Crisp Retina Starfield with fast TBDR clear!) ──
      gl.bindFramebuffer(gl.FRAMEBUFFER, scene.fbo);
      gl.viewport(0, 0, scene.w, scene.h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      if (this.dive < 0.92 && (this.particleCount > 0 || (this.liveDust && this.liveDust.hasActive()))) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE);
        if (this.particleCount > 0) {
          gl.useProgram(this.ptProg);
          gl.bindVertexArray(this.ptVao);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, this.noiseTex);
          gl.uniform1i(this.ptLoc.noise, 0);
          gl.uniform2f(this.ptLoc.res, scene.w, scene.h);
          gl.uniform1f(this.ptLoc.dpr, this.dpr);
          gl.uniform1f(this.ptLoc.time, this.simTime);
          gl.uniform3f(this.ptLoc.ro, cam.ro[0], cam.ro[1], cam.ro[2]);
          gl.uniform3f(this.ptLoc.right, cam.right[0], cam.right[1], cam.right[2]);
          gl.uniform3f(this.ptLoc.up, cam.up[0], cam.up[1], cam.up[2]);
          gl.uniform3f(this.ptLoc.forward, cam.forward[0], cam.forward[1], cam.forward[2]);
          gl.uniform1f(this.ptLoc.fov, cam.fov);
          gl.uniform1f(this.ptLoc.camDist, cam.dist);
          gl.uniform1f(this.ptLoc.yOffset, this.yOffset);
          gl.uniform3f(this.ptLoc.posA, this.posA[0], this.posA[1], this.posA[2]);
          gl.uniform3f(this.ptLoc.posB, this.posB[0], this.posB[1], this.posB[2]);
          gl.uniformMatrix3fv(this.ptLoc.matA, false, this.matA);
          gl.uniformMatrix3fv(this.ptLoc.invMatA, false, this.invMatA);
          gl.uniformMatrix3fv(this.ptLoc.matB, false, this.matB);
          gl.uniformMatrix3fv(this.ptLoc.invMatB, false, this.invMatB);
          gl.uniform3f(this.ptLoc.bp0, this.bp0[0], this.bp0[1], this.bp0[2]);
          gl.uniform3f(this.ptLoc.bp1, this.bp1[0], this.bp1[1], this.bp1[2]);
          gl.uniform3f(this.ptLoc.bp2, this.bp2[0], this.bp2[1], this.bp2[2]);
          gl.uniform3f(this.ptLoc.bp3, this.bp3[0], this.bp3[1], this.bp3[2]);
          gl.uniform1f(this.ptLoc.rotA, rotA);
          gl.uniform1f(this.ptLoc.rotB, rotB);
          gl.uniform3f(this.ptLoc.cursorPos, this.cursorWorld[0], this.cursorWorld[1], this.cursorWorld[2]);
          gl.uniform1f(this.ptLoc.cursorStr, this.cursorStrength);
          gl.uniform1f(this.ptLoc.breathA, breathA);
          gl.uniform1f(this.ptLoc.breathB, breathB);
          gl.uniform1f(this.ptLoc.bridgePulse, bridgePulse);
          gl.uniform1f(this.ptLoc.accent, this.accent + this.surge * 0.45);
          gl.uniform1f(this.ptLoc.ignition, this.ignition);
          gl.uniform1f(this.ptLoc.dive, this.dive);
          gl.drawArrays(gl.POINTS, 0, this.particleCount);
        }

        if (this.liveDust) {
          this.liveDust.render(cam, scene.w, scene.h, this.dpr, this.ignition);
        }
        gl.disable(gl.BLEND);
      }

      // ── Pass 3: Split-Source 5-Tap Bloom Prefilter + Dual-Level Separable Blur ──
      gl.bindFramebuffer(gl.FRAMEBUFFER, b1a.fbo);
      gl.viewport(0, 0, b1a.w, b1a.h);
      gl.useProgram(this.brightProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, nebula.tex);
      gl.uniform1i(this.brightLoc.nebula, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, scene.tex);
      gl.uniform1i(this.brightLoc.scene, 1);
      gl.uniform2f(this.brightLoc.texel, 1.0 / scene.w, 1.0 / scene.h);
      this.drawFS();

      this.blurPass(b1a, b1b, b1a, 1.35, 1.35);

      gl.bindFramebuffer(gl.FRAMEBUFFER, b2a.fbo);
      gl.viewport(0, 0, b2a.w, b2a.h);
      gl.useProgram(this.blurProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, b1a.tex);
      gl.uniform1i(this.blurLoc.tex, 0);
      gl.uniform2f(this.blurLoc.dir, 1.2 / b1a.w, 0);
      this.drawFS();

      this.blurPass(b2a, b2b, b2a, 1.75, 1.75);

      // ── Pass 4: Single-Pass Deferred ACES Filmic Composite (Nebula + Crisp Stars + Bloom) ──
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.useProgram(this.finalProg);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, nebula.tex);
      gl.uniform1i(this.finalLoc.nebula, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, scene.tex);
      gl.uniform1i(this.finalLoc.scene, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, b1a.tex);
      gl.uniform1i(this.finalLoc.bloom1, 2);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, b2a.tex);
      gl.uniform1i(this.finalLoc.bloom2, 3);

      gl.uniform1f(this.finalLoc.dive, this.dive);
      gl.uniform3f(this.finalLoc.diveCol, this.diveColor[0], this.diveColor[1], this.diveColor[2]);
      gl.uniform1f(this.finalLoc.surge, this.surge);

      const gp = this.glassPill;
      const gm = this.glassMenu;
      const ga = this.glassAux;
      const squish = this.motion.pressSquish;
      const pStretch = Math.max(-0.09, Math.min(0.09, Math.abs(gp.cx.v) * 0.00009));
      const pPressScale = 1 - squish * gp.press.x;
      const aPressScale = 1 - squish * ga.press.x;

      gl.uniform2f(this.finalLoc.viewport, window.innerWidth, window.innerHeight);
      gl.uniform2f(this.finalLoc.pointer, this.pointerCssX, this.pointerCssY);
      gl.uniform4f(
        this.finalLoc.pill,
        gp.cx.x + gp.pullX.x,
        gp.cy.x + gp.pullY.x,
        Math.max(1, gp.hw.x * (1 + pStretch) * pPressScale),
        Math.max(1, gp.hh.x * (1 - pStretch * 0.55) * pPressScale)
      );
      gl.uniform4f(this.finalLoc.pillMeta, gp.radius, gp.alpha, gp.press.x, pStretch);
      gl.uniform4f(this.finalLoc.menu, gm.cx, gm.cy, Math.max(1, gm.hw), Math.max(1, gm.hh));
      gl.uniform4f(this.finalLoc.menuMeta, gm.radius, gm.alpha, gm.cohesion, 0);
      gl.uniform4f(
        this.finalLoc.aux,
        ga.cx.x + ga.pullX.x,
        ga.cy.x + ga.pullY.x,
        Math.max(1, ga.hw.x * aPressScale),
        Math.max(1, ga.hh.x * aPressScale)
      );
      gl.uniform4f(this.finalLoc.auxMeta, ga.radius, ga.alpha, ga.press.x, 0);
      this.drawFS();
    }
  }

  window.SpicaCosmosEngine = SpicaCosmosEngine;
  window.BlackHoleEngine = SpicaCosmosEngine;
})();
