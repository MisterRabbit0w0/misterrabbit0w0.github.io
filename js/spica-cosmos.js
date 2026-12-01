/*! Spica theme · © 2026 Cedric / 织星 · https://github.com/misterrabbit0w0/misterrabbit0w0.github.io · MIT */
/**
 * Spica Cosmos v3.0 — Living Inward-Embracing Binary Galaxies (Spica × Arp 273 / M51)
 *
 * Designed specifically as Cedric's living interactive personal homepage centerpiece:
 *  1. Golden-Ratio Inward-Embracing Pose ("最美状态")
 *     - Spica A (left-center hero) & Spica B (upper-right partner) lean INWARD toward each other
 *       like a concave celestial cradle opening warmly toward the visitor (both 100% unclipped!)
 *     - Intimate non-intersecting 3D separation (dAB = 7.95 > rA 4.55 + rB 2.40)
 *     - Seamless M51 × Arp 273 S-curve tidal starlight bridge leaving Spica A's lower-right trailing arm
 *       along its exact outward spiral tangent and curving smoothly into Spica B's lower-left spiral arm
 *  2. Living 3D Interactivity ("互动灵气" — 100% True 3D World Space + HDR Bloom, ZERO flat 2D circles!)
 *     - 3D Bioluminescent Cursor Caress: moving your pointer gently illuminates & softly ripples
 *       the 200,000 stars beneath your 3D cursor ray with a warm sakura-pearl glow
 *     - True 3D Gravitational Stardust Motes (~1,400 WebGL 3D motes): pointer movement sheds delicate
 *       3D starlight motes on the galaxy plane that immediately obey real 3D two-body gravity,
 *       spiraling into Spica A / Spica B or tracing figure-8 orbits between them
 *     - Click-Only Soft Starlight Wisp: clicking anywhere in empty space launches ONE gentle,
 *       organically fanning sakura-gold starlight wisp precisely from your cursor into the binary saddle
 *  3. Restrained Hubble Craft × Warm Spica Soul
 *     - Real Beer-Lambert 3D foreground dust extinction carving across warm ivory-gold 3D bulges
 *     - Velvety Spica midnight-indigo cosmos (#0A0713) + 4,400 steady pinpoint field stars
 *     - Unified phase-locked spiral density waves + gentle streaming tidal flow (zero arm shearing!)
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

  /* ── Shared GLSL Math Snippet (Exact identical orientation & curve geometry across all passes) ── */
  const SHARED_GEOM_GLSL = `
  vec2 rot2(vec2 p, float a) {
    float c = cos(a), s = sin(a);
    return vec2(p.x * c - p.y * s, p.x * s + p.y * c);
  }

  vec3 rotY(vec3 v, float a) {
    float c = cos(a), s = sin(a);
    return vec3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
  }

  // Spica A (left-center hero): tilts +50 deg toward camera (+Z), then turns +20 deg RIGHT toward Spica B!
  // Face normal points [+0.26, +0.64, +0.72] -> warm inward embrace!
  vec3 orientA(vec3 v) {
    // 1. rotZ(-0.10 rad) subtle diagonal poise
    float cz = 0.99500, sz = -0.09983;
    vec3 a = vec3(v.x * cz - v.y * sz, v.x * sz + v.y * cz, v.z);
    // 2. rotX(+0.86 rad) open face toward viewer
    float cx = 0.65244, sx = 0.75784;
    vec3 b = vec3(a.x, a.y * cx - a.z * sx, a.y * sx + a.z * cx);
    // 3. rotY(+0.34 rad) turn gently RIGHT toward Spica B
    float cy = 0.94275, sy = 0.33349;
    return vec3(b.x * cy + b.z * sy, b.y, -b.x * sy + b.z * cy);
  }
  vec3 invOrientA(vec3 v) {
    float cy = 0.94275, sy = -0.33349;
    vec3 b = vec3(v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy);
    float cx = 0.65244, sx = -0.75784;
    vec3 a = vec3(b.x, b.y * cx - b.z * sx, b.y * sx + b.z * cx);
    float cz = 0.99500, sz = 0.09983;
    return vec3(a.x * cz - a.y * sz, a.x * sz + a.y * cz, a.z);
  }

  // Spica B (upper-right partner): tilts +44 deg toward camera (+Z), then turns -30 deg LEFT toward Spica A!
  // Face normal points [-0.35, +0.72, +0.60] -> cups gracefully back toward Spica A!
  vec3 orientB(vec3 v) {
    float cz = 0.99002, sz = 0.14087;
    vec3 a = vec3(v.x * cz - v.y * sz, v.x * sz + v.y * cz, v.z);
    float cx = 0.71791, sx = 0.69614;
    vec3 b = vec3(a.x, a.y * cx - a.z * sx, a.y * sx + a.z * cx);
    float cy = 0.86281, sy = -0.50553;
    return vec3(b.x * cy + b.z * sy, b.y, -b.x * sy + b.z * cy);
  }
  vec3 invOrientB(vec3 v) {
    float cy = 0.86281, sy = 0.50553;
    vec3 b = vec3(v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy);
    float cx = 0.71791, sx = -0.69614;
    vec3 a = vec3(b.x, b.y * cx - b.z * sx, b.y * sx + b.z * cx);
    float cz = 0.99002, sz = -0.14087;
    return vec3(a.x * cz - a.y * sz, a.x * sz + a.y * cz, a.z);
  }

  vec3 bezier3(vec3 p0, vec3 p1, vec3 p2, vec3 p3, float t) {
    float u = 1.0 - t;
    return u*u*u*p0 + 3.0*u*u*t*p1 + 3.0*u*t*t*p2 + t*t*t*p3;
  }

  vec3 bezier3Tangent(vec3 p0, vec3 p1, vec3 p2, vec3 p3, float t) {
    float u = 1.0 - t;
    return 3.0*u*u*(p1 - p0) + 6.0*u*t*(p2 - p1) + 3.0*t*t*(p3 - p2);
  }

  // Exact tangent-matched M51 x Arp 273 S-curve tidal bridge control points in world space!
  // Embedded directly INSIDE Spica A's Arm 1 at r=3.15 (aA=-0.025, 3 o'clock -> exact outward tangent RIGHT & UP)
  // and curving directly INSIDE Spica B's Arm 1 at r=1.80 (aB=+2.85, 8:30 o'clock -> exact inward tangent RIGHT & UP)!
  void getBridgeCurve(vec3 posA, vec3 posB, float binAng, out vec3 bp0, out vec3 bp1, out vec3 bp2, out vec3 bp3) {
    // Spica A Arm 1 exact spine: pi - log(3.15 + 0.40) * 2.50 = -0.025 rad
    float aA = -0.025;
    float cA = cos(aA), sA = sin(aA);
    vec3 locA  = vec3(3.15 * cA, 0.0, 3.15 * sA);
    vec3 tangA = normalize(vec3(cA + 2.22 * sA, 0.0, sA - 2.22 * cA));

    // Spica B Arm 1 exact spine (with phaseOffsetB = +1.62): pi - log(1.80 + 0.40) * 2.30 + 1.62 = +2.94 rad
    float aB = 2.94;
    float cB = cos(aB), sB = sin(aB);
    vec3 locB  = vec3(1.80 * cB, 0.0, 1.80 * sB);
    vec3 tangB = normalize(vec3(-(cB + 1.88 * sB), 0.0, -(sB - 1.88 * cB)));

    bp0 = posA + rotY(orientA(locA), binAng);
    vec3 tA = normalize(rotY(orientA(tangA), binAng));

    bp3 = posB + rotY(orientB(locB), binAng);
    vec3 tB = normalize(rotY(orientB(tangB), binAng));

    bp1 = bp0 + tA * 2.45;
    bp2 = bp3 - tB * 1.95;
  }
  `;

  /* ── Pass 1: Analytical 3D Embracing Galaxies + Split-Bulge Dust Extinction + Silky Tidal Veil ── */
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
  uniform float u_binAng;
  uniform float u_rotA;
  uniform float u_rotB;
  uniform vec3  u_cursorPos;
  uniform float u_cursorStr;
  uniform float u_accent;
  uniform float u_ignition;
  uniform float u_dive;

  out vec4 fragColor;
  ${SHARED_GEOM_GLSL}

  struct DiskSample {
    vec3  emission;
    float tau;
  };

  DiskSample sampleGalaxyDisk(vec2 baseXZ, float rMax, float twistRate, float cosInc, float isPrimary, vec3 hitWorld) {
    DiskSample res;
    res.emission = vec3(0.0);
    res.tau = 0.0;

    float r = length(baseXZ);
    if (r > rMax * 1.16) return res;

    float rn = clamp(r / rMax, 0.0, 1.0);
    float ang = atan(baseXZ.y, baseXZ.x);
    float logR = log(r + 0.40);

    float scaleUV = isPrimary > 0.5 ? 0.165 : 0.285;
    vec2 spUV = rot2(baseXZ, logR * twistRate * 0.78) * scaleUV;

    // Continuous dual-phase cyclic advection along the spiral arms (visible silky gas flow when idle, zero seam!)
    float cyc1 = fract(u_time * 0.028);
    float cyc2 = fract(u_time * 0.028 + 0.5);
    float cycBlend = abs(2.0 * cyc1 - 1.0);
    vec2 flowDir = vec2(0.095, -0.068);

    vec4 n1 = mix(
      texture(u_noise, spUV + flowDir * cyc1),
      texture(u_noise, spUV + flowDir * cyc2),
      cycBlend
    );
    vec2 warp = (n1.rg - 0.5) * 0.16;
    vec4 n2 = mix(
      texture(u_noise, spUV * 2.35 + warp + vec2(0.27, 0.61) - flowDir * cyc1 * 0.75),
      texture(u_noise, spUV * 2.35 + warp + vec2(0.27, 0.61) - flowDir * cyc2 * 0.75),
      cycBlend
    );
    vec4 n3 = texture(u_noise, spUV * 5.10 - warp * 0.65 + vec2(0.73, 0.19) + vec2(u_time * 0.005, -u_time * 0.004));

    float innerSmooth = smoothstep(0.03, 0.14, rn);
    float phaseOffset = isPrimary > 0.5 ? 0.0 : -1.62;
    float basePhase = 2.0 * (ang + phaseOffset + logR * twistRate);
    float turb = (n1.r - 0.5) * 1.40 + (n2.g - 0.5) * 0.72;
    float arm = 0.5 + 0.5 * cos(basePhase + turb);
    float spur = 0.5 + 0.5 * cos(basePhase * 2.0 + 1.15 + (n2.r - 0.5) * 2.1);

    float armRidge = mix(0.56, mix(0.16, 1.0, pow(arm, 1.55)) + 0.22 * pow(spur, 2.3) * smoothstep(0.16, 0.60, rn), innerSmooth);

    // Refined velvety espresso-plum interstellar dust lanes (carved 3D depth without harsh muddy brown!)
    float dustMainPhase = basePhase + 0.56 + (n1.g - 0.5) * 1.50 + (n2.r - 0.5) * 0.80;
    float dustMain = pow(0.5 + 0.5 * cos(dustMainPhase), 2.35);
    float dustSpur = pow(0.5 + 0.5 * cos(basePhase * 2.0 + 1.85 + (n2.g - 0.5) * 2.3), 3.0) * 0.42;
    float filament = smoothstep(0.28, 0.84, n2.b * 0.60 + n3.b * 0.40);
    float dustEnv = smoothstep(0.05, 0.18, rn) * pow(max(0.0, 1.0 - rn), 0.75);

    float pathFactor = clamp(1.0 / max(cosInc, 0.28), 1.0, 2.75);
    float baseTau = (dustMain * 0.96 + dustSpur + 0.12 * n2.b) * filament * dustEnv;
    res.tau = baseTau * (isPrimary > 0.5 ? 1.38 : 1.22) * pathFactor;

    vec3 selfExt = exp(-res.tau * vec3(0.40, 0.68, 0.96));

    float diskEnv = smoothstep(1.0, 0.04, rn) * pow(max(0.0, 1.0 - rn), 1.22);
    float fineCloud = smoothstep(0.18, 0.88, n1.r * 0.42 + n2.g * 0.36 + n3.a * 0.22);
    float starSheet = diskEnv * armRidge * (0.44 + 0.56 * fineCloud);

    // Warm Spica Personal-Portal Palette: pearl-champagne inner disk -> crystalline ice-sapphire arms -> beaded sakura H-II knots
    vec3 cWarmInner = vec3(1.00, 0.85, 0.68);
    vec3 cPearl     = vec3(0.84, 0.90, 1.00);
    vec3 cSpicaBlue = vec3(0.40, 0.64, 0.98);
    vec3 cVelvet    = vec3(0.22, 0.24, 0.54);
    vec3 cSakura    = vec3(1.00, 0.38, 0.68);

    vec3 radialStarCol = mix(cWarmInner, mix(cVelvet, cSpicaBlue, pow(arm, 1.15)), smoothstep(0.08, 0.40, rn));
    radialStarCol = mix(radialStarCol, cPearl, pow(arm, 2.1) * (0.48 + 0.38 * n3.a) * smoothstep(0.12, 0.54, rn));

    // Compact beaded Spica sakura H-II nurseries
    float knotNoise = smoothstep(0.64, 0.93, n2.a * 0.52 + n3.a * 0.48);
    float h2Beads = diskEnv * innerSmooth * pow(arm, 3.4) * pow(knotNoise, 1.65) * smoothstep(0.12, 0.30, rn) * smoothstep(0.94, 0.46, rn);

    vec3 emit = (radialStarCol * starSheet * 0.36 + cSakura * h2Beads * 0.62) * selfExt;

    // Organic, smoky feathered cursor luminescence (irregular noise-modulated falloff -> ZERO circular edge!)
    if (u_cursorStr > 0.005) {
      vec3 dc = hitWorld - u_cursorPos;
      float d2c = dot(dc, dc);
      float cloudSpread = 2.6 + 6.2 * (n1.r * 0.55 + n2.g * 0.45);
      float cursorLift = exp(-d2c / cloudSpread) * (0.45 + 0.55 * n2.a) * u_cursorStr;
      emit += mix(cPearl, cSakura, 0.56) * (starSheet * 0.72 + 0.05 * diskEnv) * cursorLift * 0.58;
    }

    float faceFade = smoothstep(0.02, 0.14, cosInc);
    res.emission = emit * faceFade * (1.0 + 0.16 * u_accent);
    res.tau *= faceFade;
    return res;
  }

  vec3 sampleSplit3DBulge(
    vec3 ro, vec3 rd, vec3 center, vec3 axisN,
    float rx, float ry, float tPlane, float planeTau, float intensity
  ) {
    vec3 oc = center - ro;
    float tClosest = dot(oc, rd);
    if (tClosest <= 0.5) return vec3(0.0);

    vec3 pClosest = ro + rd * tClosest - center;
    float h = dot(pClosest, axisN);
    float rPlanar = length(pClosest - axisN * h);
    float q = length(vec2(rPlanar / rx, h / ry));

    float nucleus = exp(-pow(q * 4.2, 1.32)) * 0.96;
    float inner   = exp(-pow(q * 1.80, 1.28)) * 0.38;
    float halo    = exp(-pow(q * 0.76, 1.45)) * 0.10;

    vec3 col = vec3(1.00, 0.96, 0.90) * nucleus
             + vec3(1.00, 0.78, 0.56) * inner
             + vec3(0.84, 0.56, 0.52) * halo;

    float halfSpan = max(ry * 1.35, 0.34);
    float frontFrac = (tPlane > 0.5) ? smoothstep(-halfSpan, halfSpan, tPlane - tClosest) : 1.0;

    // Velvety plum-espresso dust absorption (less muddy yellow-brown, richer violet-umber depth!)
    vec3 dustTrans = exp(-planeTau * vec3(1.08, 1.72, 2.25));
    vec3 vis = mix(dustTrans, vec3(1.0), frontFrac);

    return col * vis * intensity * (1.0 + 0.14 * u_accent);
  }

  // Smooth 3D volumetric Gaussian ribbon along the S-curve bridge (spherically smooth in ALL directions -> ZERO straight edges or box cutoffs!)
  vec3 sampleTidalVeil(vec3 ro, vec3 rd, vec3 bp0, vec3 bp1, vec3 bp2, vec3 bp3) {
    vec3 acc = vec3(0.0);
    for (int i = 1; i <= 15; i++) {
      float ti = float(i) / 16.0;
      vec3 cPt = bezier3(bp0, bp1, bp2, bp3, ti);
      vec3 oc = cPt - ro;
      float tRay = max(dot(oc, rd), 0.5);
      float d = length(oc - rd * tRay);

      float width = 0.52 + 0.16 * sin(ti * 3.14159265);
      float wBell = pow(sin(ti * 3.14159265), 1.35);
      float g = exp(-pow(d / width, 1.85)) * wBell;
      if (g > 0.001) {
        float nFlow = texture(u_noise, vec2(ti * 2.0 - u_time * 0.028, d * 0.35 + 0.15)).r;
        float cWake = exp(-dot(cPt - u_cursorPos, cPt - u_cursorPos) / 5.5) * u_cursorStr;
        vec3 cRibbon = mix(vec3(0.46, 0.70, 1.00), vec3(0.98, 0.46, 0.76), smoothstep(0.18, 0.86, ti));
        acc += cRibbon * g * (0.011 + 0.010 * nFlow + 0.022 * cWake);
      }
    }
    return acc * (1.0 + 0.18 * u_accent);
  }

  void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);
    uv.y -= u_yOffset * (1.0 - u_dive);

    vec3 rd = normalize(u_forward * u_fov + uv.x * u_right + uv.y * u_up);

    // Warm Spica midnight-velvet sky (subtle deep plum-indigo center glow -> serene dark edges)
    vec2 scr = gl_FragCoord.xy / u_res - 0.5;
    vec3 sky = mix(vec3(0.0062, 0.0044, 0.0128), vec3(0.0018, 0.0014, 0.0038), smoothstep(0.0, 0.85, length(scr)));

    // 1. Ray-plane intersections with Spica A & Spica B inward-embracing 3D disks
    vec3 nA = rotY(orientA(vec3(0.0, 1.0, 0.0)), u_binAng);
    float denA = dot(rd, nA);
    float tA = (abs(denA) > 0.015) ? dot(u_posA - u_ro, nA) / denA : -1.0;
    DiskSample diskA;
    diskA.emission = vec3(0.0);
    diskA.tau = 0.0;
    if (tA > 0.5) {
      vec3 hitA = u_ro + rd * tA;
      vec3 locA = invOrientA(rotY(hitA - u_posA, -u_binAng));
      vec2 baseA = rot2(locA.xz, -u_rotA);
      diskA = sampleGalaxyDisk(baseA, 4.55, 2.50, abs(denA), 1.0, hitA);
    }

    vec3 nB = rotY(orientB(vec3(0.0, 1.0, 0.0)), u_binAng);
    float denB = dot(rd, nB);
    float tB = (abs(denB) > 0.015) ? dot(u_posB - u_ro, nB) / denB : -1.0;
    DiskSample diskB;
    diskB.emission = vec3(0.0);
    diskB.tau = 0.0;
    if (tB > 0.5) {
      vec3 hitB = u_ro + rd * tB;
      vec3 locB = invOrientB(rotY(hitB - u_posB, -u_binAng));
      vec2 baseB = rot2(locB.xz, -u_rotB);
      diskB = sampleGalaxyDisk(baseB, 2.45, 2.30, abs(denB), 0.0, hitB);
    }

    // 2. Analytical 3D split-plane golden bulges (foreground dust carves right across each bulge!)
    vec3 bulgeA = sampleSplit3DBulge(u_ro, rd, u_posA, nA, 1.15, 0.48, tA, diskA.tau, 0.84);
    vec3 bulgeB = sampleSplit3DBulge(u_ro, rd, u_posB, nB, 0.64, 0.30, tB, diskB.tau, 0.72);

    // 3. Silky tangent-matched tidal bridge ribbon connecting A & B gracefully
    vec3 bp0, bp1, bp2, bp3;
    getBridgeCurve(u_posA, u_posB, u_binAng, bp0, bp1, bp2, bp3);
    vec3 veil = sampleTidalVeil(u_ro, rd, bp0, bp1, bp2, bp3);

    // Subtle, dignified depth nuance (only ~14% contrast)
    float depthA = mix(1.07, 0.92, smoothstep(-6.0, 6.0, dot(u_posA - u_ro, u_forward) - u_camDist));
    float depthB = mix(1.07, 0.92, smoothstep(-6.0, 6.0, dot(u_posB - u_ro, u_forward) - u_camDist));

    vec3 galA = (diskA.emission + bulgeA) * depthA;
    vec3 galB = (diskB.emission + bulgeB) * depthB;

    vec3 transA = exp(-diskA.tau * vec3(1.08, 1.72, 2.25));
    vec3 transB = exp(-diskB.tau * vec3(1.08, 1.72, 2.25));

    float zA = dot(u_posA - u_ro, u_forward);
    float zB = dot(u_posB - u_ro, u_forward);
    vec3 col = sky;
    if (zA < zB) {
      col = col * transB + galB;
      col += veil;
      col = col * transA + galA;
    } else {
      col = col * transA + galA;
      col += veil;
      col = col * transB + galB;
    }

    fragColor = vec4(max(col * u_ignition, 0.0), 1.0);
  }`;

  /* ── Pass 2A: ~200,000 Crisp 3D Stars + Real Dust Extinction + Bioluminescent Cursor Caress ── */
  const COSMOS_VERT = `#version 300 es
  precision highp float;

  layout(location = 0) in vec4 a_p0;
  layout(location = 1) in vec4 a_p1;
  layout(location = 2) in vec3 a_col;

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
  uniform float u_binAng;
  uniform float u_rotA;
  uniform float u_rotB;
  uniform vec3  u_cursorPos;
  uniform float u_cursorStr;
  uniform float u_accent;
  uniform float u_ignition;
  uniform float u_dive;

  out vec3  v_color;
  out float v_alpha;
  ${SHARED_GEOM_GLSL}

  // Fast 2-tap dust extinction for 380,000 crisp stars (33% faster vertex fetch, identical visual precision!)
  float evalDiskDustTau(vec2 baseXZ, float rMax, float twistRate, float cosInc, float isPrimary) {
    float r = length(baseXZ);
    if (r > rMax * 1.12) return 0.0;

    float rn = clamp(r / rMax, 0.0, 1.0);
    float ang = atan(baseXZ.y, baseXZ.x);
    float logR = log(r + 0.40);

    float scaleUV = isPrimary > 0.5 ? 0.165 : 0.285;
    vec2 spUV = rot2(baseXZ, logR * twistRate * 0.78) * scaleUV;
    vec2 drift = vec2(u_time * 0.0025, -u_time * 0.0018);

    vec4 n1 = textureLod(u_noise, spUV + drift, 0.0);
    vec2 warp = (n1.rg - 0.5) * 0.15;
    vec4 n2 = textureLod(u_noise, spUV * 2.35 + warp + vec2(0.27, 0.61) - drift * 0.55, 0.0);

    float phaseOffset = isPrimary > 0.5 ? 0.0 : -1.62;
    float basePhase = 2.0 * (ang + phaseOffset + logR * twistRate);
    float dustMainPhase = basePhase + 0.56 + (n1.g - 0.5) * 1.50 + (n2.r - 0.5) * 0.80;
    float dustMain = pow(0.5 + 0.5 * cos(dustMainPhase), 2.35);
    float dustSpur = pow(0.5 + 0.5 * cos(basePhase * 2.0 + 1.85 + (n2.g - 0.5) * 2.3), 3.0) * 0.42;
    float filament = smoothstep(0.26, 0.84, n2.b);
    float dustEnv = smoothstep(0.05, 0.18, rn) * pow(max(0.0, 1.0 - rn), 0.75);
    float pathFactor = clamp(1.0 / max(cosInc, 0.28), 1.0, 2.75);
    float faceFade = smoothstep(0.02, 0.14, cosInc);

    return (dustMain * 0.96 + dustSpur + 0.12 * n2.b) * filament * dustEnv * (isPrimary > 0.5 ? 1.38 : 1.22) * pathFactor * faceFade;
  }

  vec3 computePlaneTransmittance(
    vec3 worldPos, float starDist, vec3 rd,
    vec3 galPos, vec3 galN, float rMax, float twist, float rotAng, float isPrimary
  ) {
    float den = dot(rd, galN);
    if (abs(den) <= 0.015) return vec3(1.0);
    float tPlane = dot(galPos - u_ro, galN) / den;
    if (tPlane <= 0.5 || tPlane >= starDist + 0.16) return vec3(1.0);

    vec3 hit = u_ro + rd * tPlane;
    vec3 loc = isPrimary > 0.5
      ? invOrientA(rotY(hit - galPos, -u_binAng))
      : invOrientB(rotY(hit - galPos, -u_binAng));
    vec2 baseXZ = rot2(loc.xz, -rotAng);
    float tau = evalDiskDustTau(baseXZ, rMax, twist, abs(den), isPrimary);
    if (tau <= 0.001) return vec3(1.0);

    float depthBehind = smoothstep(-0.14, 0.26, starDist - tPlane);
    return exp(-tau * depthBehind * vec3(1.08, 1.72, 2.25));
  }

  void main() {
    float role   = a_p1.z;
    float sizePx = a_p1.x;
    float alpha  = a_p1.y * u_ignition;
    vec3  col    = a_col;
    vec3  worldPos;

    if (role > 3.5) {
      // Role 4: 5,500 Crisp Astronomical Magnitude Power-Law Foreground Stars (zero twinkle!)
      float phi  = a_p0.y;
      float cosT = a_p0.z;
      float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
      worldPos = vec3(sinT * cos(phi), cosT, sinT * sin(phi)) * 70.0;
    } else if (role < 0.8) {
      // Spica A Primary Galaxy: unified living counter-clockwise prograde symphony!
      if (role < 0.15) {
        // Role 0.0: Anchored sculpted arm, spur & H-II knot structure with gentle organic shimmer
        float r = a_p0.x;
        float ang = a_p0.y + u_rotA;
        worldPos = u_posA + rotY(orientA(vec3(r * cos(ang), a_p0.z, r * sin(ang))), u_binAng);
      } else if (role < 0.35) {
        // Role 0.25: Continuously swirling 3D golden galactic bulge vortex (axisymmetric -> never tears arms!)
        float r = a_p0.x;
        float ang = a_p0.y - u_time * a_p0.w + u_rotA;
        worldPos = u_posA + rotY(orientA(vec3(r * cos(ang), a_p0.z, r * sin(ang))), u_binAng);
      } else {
        // Role 0.45: True Density-Wave Spiral Streamline River (100k+ stars flowing endlessly ALONG the arms!)
        float u = fract(a_p0.x + u_time * a_p0.w);
        float r = (0.07 + pow(u, 1.18) * 0.93) * 4.55;
        float ang = a_p0.y - log(r + 0.40) * 2.50 + u_rotA;
        worldPos = u_posA + rotY(orientA(vec3(r * cos(ang), a_p0.z, r * sin(ang))), u_binAng);
        alpha *= smoothstep(0.0, 0.14, u) * smoothstep(1.0, 0.82, u);
      }
    } else if (role < 1.8) {
      // Spica B Companion Galaxy: matching continuous prograde bulge vortex + spiral streamline river!
      if (role < 1.15) {
        float r = a_p0.x;
        float ang = a_p0.y + u_rotB;
        worldPos = u_posB + rotY(orientB(vec3(r * cos(ang), a_p0.z, r * sin(ang))), u_binAng);
      } else if (role < 1.35) {
        float r = a_p0.x;
        float ang = a_p0.y - u_time * a_p0.w + u_rotB;
        worldPos = u_posB + rotY(orientB(vec3(r * cos(ang), a_p0.z, r * sin(ang))), u_binAng);
      } else {
        float u = fract(a_p0.x + u_time * a_p0.w);
        float r = (0.07 + pow(u, 1.18) * 0.93) * 2.45;
        float ang = a_p0.y - log(r + 0.40) * 2.30 + 1.62 + u_rotB;
        worldPos = u_posB + rotY(orientB(vec3(r * cos(ang), a_p0.z, r * sin(ang))), u_binAng);
        alpha *= smoothstep(0.0, 0.14, u) * smoothstep(1.0, 0.82, u);
      }
    } else {
      // Role 2: Living Gossamer M51 x Arp 273 S-Curve Tidal Stream (stars drift gently along the tangent-matched bridge!)
      float t = fract(a_p0.x + u_time * a_p0.w);
      vec3 bp0, bp1, bp2, bp3;
      getBridgeCurve(u_posA, u_posB, u_binAng, bp0, bp1, bp2, bp3);

      vec3 center = bezier3(bp0, bp1, bp2, bp3, t);
      vec3 tang   = normalize(bezier3Tangent(bp0, bp1, bp2, bp3, t));
      vec3 n1     = normalize(cross(tang, vec3(0.0, 1.0, 0.0) + vec3(0.001)));
      vec3 n2     = cross(tang, n1);

      float width = 0.72 - 0.22 * sin(t * 3.14159265);
      float twist = t * 2.0 + u_time * 0.08;
      float s1 = a_p0.y * cos(twist) - a_p0.z * sin(twist);
      float s2 = a_p0.y * sin(twist) + a_p0.z * cos(twist);
      worldPos = center + (n1 * s1 + n2 * s2) * width;

      alpha *= smoothstep(0.0, 0.12, t) * smoothstep(1.0, 0.88, t);
    }

    // Organic, Feathered 3D Cursor Caress (ZERO blank circle / ZERO radial cookie-cutter hole!)
    // Each star responds with an irregular randomized falloff radius & smooth zero-at-center gentle swirl
    float cursorWake = 0.0;
    if (role < 3.5 && u_cursorStr > 0.005) {
      vec3 toStar = worldPos - u_cursorPos;
      float d2 = dot(toStar, toStar);
      if (d2 < 26.0) {
        float sSeed = a_p1.w;
        float featherR2 = mix(1.6, 10.5, fract(sSeed * 19.37 + a_p0.x * 1.13));
        float waveA = atan(toStar.y, toStar.x);
        float irreg = 0.72 + 0.52 * sin(waveA * 2.0 + sSeed * 6.2831) * cos(waveA * 3.0 - sSeed * 9.42);
        cursorWake = exp(-d2 / max(featherR2 * irreg, 1.1)) * u_cursorStr;

        // Smooth zero-at-center tangential ripple (NO outward radial push -> ZERO empty circle!)
        float d = sqrt(d2);
        float driftMask = smoothstep(0.0, 1.45, d) * cursorWake;
        vec3 swirlDir = normalize(cross(u_forward, toStar + vec3(0.0001)));
        worldPos += swirlDir * (0.08 + 0.16 * sSeed) * driftMask;
        col = mix(col, vec3(1.00, 0.72, 0.90), cursorWake * 0.56) * (1.0 + cursorWake * 1.22);
        sizePx *= (1.0 + cursorWake * 0.34);
      }
    }

    vec3 rel = worldPos - u_ro;
    float vx = dot(rel, u_right);
    float vy = dot(rel, u_up);
    float vz = dot(rel, u_forward);

    if (vz <= 0.45) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      v_alpha = 0.0;
      return;
    }

    float starDist = length(rel);
    vec3 rd = rel / max(starDist, 0.001);
    vec3 nA = rotY(orientA(vec3(0.0, 1.0, 0.0)), u_binAng);
    vec3 nB = rotY(orientB(vec3(0.0, 1.0, 0.0)), u_binAng);

    vec3 ext = computePlaneTransmittance(worldPos, starDist, rd, u_posA, nA, 4.55, 2.50, u_rotA, 1.0)
             * computePlaneTransmittance(worldPos, starDist, rd, u_posB, nB, 2.45, 2.30, u_rotB, 0.0);
    col *= ext;

    if (role < 3.5) {
      float depthNuance = mix(1.07, 0.91, smoothstep(-6.5, 6.5, vz - u_camDist));
      alpha *= depthNuance;
    }

    vec2 proj = vec2(vx, vy) * (u_fov / vz);
    proj.y += u_yOffset * (1.0 - u_dive);

    float minDim = min(u_res.x, u_res.y);
    vec2 ndc = (proj * minDim) / (0.5 * u_res);

    col *= (1.0 + 0.16 * u_accent);
    alpha *= (1.0 - smoothstep(0.45, 0.94, u_dive));

    float pScale = (role > 3.5) ? 1.0 : clamp((17.8 * (u_fov / 1.60)) / max(vz, 2.8), 0.55, 2.25);
    gl_Position = vec4(ndc, 0.0, 1.0);
    gl_PointSize = clamp(sizePx * pScale * u_dpr, 1.0, 5.4);
    v_color = col;
    v_alpha = clamp(alpha, 0.0, 1.0);
  }`;

  const COSMOS_FRAG = `#version 300 es
  precision mediump float;
  in vec3  v_color;
  in float v_alpha;
  out vec4 fragColor;
  void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    float a = exp(-r2 * 8.6) * (1.0 - smoothstep(0.55, 1.0, r2)) * v_alpha;
    fragColor = vec4(v_color * a, a);
  }`;

  /* ── Pass 2B: Living 3D Interactive Gravitational Stardust Motes & Soft Click Wisps (True 3D World Space!) ── */
  const LIVE_MOTE_VERT = `#version 300 es
  precision highp float;
  layout(location = 0) in vec3  a_worldPos;
  layout(location = 1) in vec4  a_color;     // rgb + alpha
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

    float scale = clamp((17.8 * (u_fov / 1.60)) / max(vz, 2.5), 0.45, 2.8);
    gl_Position = vec4(ndc, 0.0, 1.0);
    gl_PointSize = clamp(a_size * scale * u_dpr, 1.2, 16.0);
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
    // Soft jewel-like stardust mote with gentle silky halo
    float core = exp(-r2 * 10.5);
    float halo = exp(-r2 * 2.8) * 0.34;
    float a = (core + halo) * (1.0 - smoothstep(0.62, 1.0, r2)) * v_color.a;
    fragColor = vec4(v_color.rgb * a, a);
  }`;

  /* ── Pass 3 & 4: Restrained Luminous Optical Bloom + ACES Filmic Composite ── */
  const BRIGHT_FRAG = `#version 300 es
  precision mediump float;
  uniform sampler2D u_tex;
  in vec2 v_uv;
  out vec4 fragColor;
  void main() {
    vec3 c = texture(u_tex, v_uv).rgb;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float knee = smoothstep(1.08, 2.80, lum);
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

  uniform sampler2D u_scene;
  uniform sampler2D u_bloom1;
  uniform sampler2D u_bloom2;
  uniform float u_dive;
  uniform vec3  u_diveCol;
  uniform float u_surge;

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

  void main() {
    vec2 centered = v_uv - 0.5;
    float distSq = dot(centered, centered);

    vec3 scene = texture(u_scene, v_uv).rgb;
    vec3 b1    = texture(u_bloom1, v_uv).rgb;
    vec3 b2    = texture(u_bloom2, v_uv).rgb;

    float surgeBoost = 1.0 + 0.20 * u_surge;
    vec3 hdr = scene + (b1 * 0.21 + b2 * 0.13) * surgeBoost;
    hdr *= 1.0 - 0.16 * distSq;

    vec3 col = aces(hdr * 1.08);
    col = pow(col, vec3(1.0 / 2.2));
    col = mix(col, u_diveCol, smoothstep(0.38, 0.96, u_dive));
    col += (ign(gl_FragCoord.xy) - 0.5) / 255.0;

    fragColor = vec4(col, 1.0);
  }`;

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

  /**
   * Pre-bake 512x512 seamlessly tileable high-frequency filamentary noise texture
   */
  function createNoiseTexture(gl) {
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

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, N, N, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    return tex;
  }

  function createFBO(gl, w, h, useFloat) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const internalFormat = useFloat ? gl.RGBA16F : gl.RGBA8;
    const type = useFloat ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, gl.RGBA, type, null);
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

  /* ── True 3D Interactive Gravitational Stardust & Click-Only Soft Starlight Wisps ── */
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

      this.maxVerts = 1600;
      this.posArr  = new Float32Array(this.maxVerts * 3);
      this.colArr  = new Float32Array(this.maxVerts * 4);
      this.sizeArr = new Float32Array(this.maxVerts);

      this.vao = gl.createVertexArray();
      gl.bindVertexArray(this.vao);

      this.posBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.posArr.byteLength, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      this.colBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.colArr.byteLength, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);

      this.sizeBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.sizeBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.sizeArr.byteLength, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0);

      gl.bindVertexArray(null);

      // Living motes shed by cursor movement + soft click wisps obeying real 3D binary gravity
      this.motes = [];
      this.wisps = [];
      this.muA = 14.5;
      this.muB = 7.6;
    }

    accel3D(p, posA, posB) {
      const dxA = posA[0] - p[0], dyA = posA[1] - p[1], dzA = posA[2] - p[2];
      const rA2 = dxA * dxA + dyA * dyA + dzA * dzA + 0.55;
      const fA = this.muA / (rA2 * Math.sqrt(rA2));

      const dxB = posB[0] - p[0], dyB = posB[1] - p[1], dzB = posB[2] - p[2];
      const rB2 = dxB * dxB + dyB * dyB + dzB * dzB + 0.40;
      const fB = this.muB / (rB2 * Math.sqrt(rB2));

      return [
        dxA * fA + dxB * fB,
        dyA * fA + dyB * fB,
        dzA * fA + dzB * fB
      ];
    }

    // Spawn delicate 3D starlight motes right at the unprojected 3D cursor position!
    spawnCursorMotes(worldPt, velHint, posA, posB) {
      if (this.motes.length > 720) return;

      // Nearest galaxy gives natural swirling orbital tangency
      const dA = Math.hypot(worldPt[0] - posA[0], worldPt[1] - posA[1], worldPt[2] - posA[2]);
      const dB = Math.hypot(worldPt[0] - posB[0], worldPt[1] - posB[1], worldPt[2] - posB[2]);
      const core = dB < dA * 0.68 ? posB : posA;
      const rx = worldPt[0] - core[0], ry = worldPt[1] - core[1], rz = worldPt[2] - core[2];
      const rLen = Math.hypot(rx, ry, rz) || 1;
      // Gentle tangential orbital swirl around nearest galaxy (+Z facing normal -> cross([0, 0, 1], r) = [-ry, rx, 0])
      const tx = -ry / rLen, ty = rx / rLen, tz = 0.08 * (Math.random() - 0.5);
      const orbSpd = Math.min(2.4, Math.sqrt((core === posA ? this.muA : this.muB) / Math.max(rLen, 1.0)) * 0.68);

      const palette = [
        [1.00, 0.64, 0.84], // Spica sakura pearl
        [0.72, 0.88, 1.00], // crystalline ice-sapphire
        [1.00, 0.94, 0.84]  // warm champagne starlight
      ];

      const count = 3;
      for (let i = 0; i < count; i++) {
        const col = palette[Math.floor(Math.random() * palette.length)];
        const jitter = 0.20;
        this.motes.push({
          pos: [
            worldPt[0] + (Math.random() - 0.5) * jitter,
            worldPt[1] + (Math.random() - 0.5) * jitter,
            worldPt[2] + (Math.random() - 0.5) * jitter
          ],
          vel: [
            tx * orbSpd + velHint[0] * 0.22 + (Math.random() - 0.5) * 0.42,
            ty * orbSpd + velHint[1] * 0.22 + (Math.random() - 0.5) * 0.42,
            tz * orbSpd + velHint[2] * 0.22 + (Math.random() - 0.5) * 0.28
          ],
          col,
          size: 2.0 + Math.random() * 1.85,
          age: 0,
          maxAge: 3.4 + Math.random() * 2.2,
          alpha: 0.88 + Math.random() * 0.12
        });
      }
    }

    // Click-only soft starlight wisp: launches gracefully from the exact 3D click location into the binary saddle!
    spawnClickWisp(worldPt, posA, posB) {
      if (this.wisps.length >= 4) this.wisps.shift();
      // Aim gracefully tangent to the midpoint saddle between Spica A & Spica B (never straight into center!)
      const mid = [(posA[0] + posB[0]) * 0.38, (posA[1] + posB[1]) * 0.38, (posA[2] + posB[2]) * 0.38];
      const dx = mid[0] - worldPt[0], dy = mid[1] - worldPt[1], dz = mid[2] - worldPt[2];
      const dist = Math.hypot(dx, dy, dz) || 1;
      // Rotate aim ~32 deg sideways for a sweeping curved gravitational slingshot
      const nx = dx / dist, ny = dy / dist, nz = dz / dist;
      const sx = -ny, sy = nx;
      const dirX = nx * 0.84 + sx * 0.54;
      const dirY = ny * 0.84 + sy * 0.54;
      const dirZ = nz * 0.84;
      const spd = 3.6 + Math.min(1.6, dist * 0.14);

      const isSakura = Math.random() > 0.42;
      this.wisps.push({
        pos: [worldPt[0], worldPt[1], worldPt[2]],
        vel: [dirX * spd, dirY * spd, dirZ * spd],
        col: isSakura ? [1.00, 0.58, 0.82] : [0.76, 0.90, 1.00],
        age: 0,
        maxAge: 7.5,
        shedAccum: 0
      });

      // Soft welcoming burst of 20 shimmering 3D sparkles right at click point
      for (let i = 0; i < 20; i++) {
        const a = (i / 20) * Math.PI * 2 + Math.random() * 0.3;
        const sp = 0.7 + Math.random() * 1.1;
        this.motes.push({
          pos: [worldPt[0], worldPt[1], worldPt[2]],
          vel: [Math.cos(a) * sp + dirX * 0.9, Math.sin(a) * sp + dirY * 0.9, (Math.random() - 0.5) * 0.6],
          col: isSakura ? [1.00, 0.70, 0.88] : [0.84, 0.94, 1.00],
          size: 2.1 + Math.random() * 1.7,
          age: 0,
          maxAge: 2.2 + Math.random() * 1.4,
          alpha: 0.94
        });
      }
    }

    step(dt, posA, posB) {
      // Update living 3D gravitational stardust motes (smooth drag -> spirals gently into nearest galaxy!)
      for (let i = this.motes.length - 1; i >= 0; i--) {
        const m = this.motes[i];
        m.age += dt;
        if (m.age >= m.maxAge) {
          this.motes.splice(i, 1);
          continue;
        }
        const a = this.accel3D(m.pos, posA, posB);
        const drag = Math.exp(-dt * 0.24);
        m.vel[0] = (m.vel[0] + a[0] * dt * 0.42) * drag;
        m.vel[1] = (m.vel[1] + a[1] * dt * 0.42) * drag;
        m.vel[2] = (m.vel[2] + a[2] * dt * 0.42) * drag;
        m.pos[0] += m.vel[0] * dt;
        m.pos[1] += m.vel[1] * dt;
        m.pos[2] += m.vel[2] * dt;
      }

      // Update click-launched soft starlight wisps (Velocity Verlet + organically fanning stardust wake!)
      const sub = 3;
      const h = dt / sub;
      for (let i = this.wisps.length - 1; i >= 0; i--) {
        const w = this.wisps[i];
        w.age += dt;
        if (w.age >= w.maxAge) {
          this.wisps.splice(i, 1);
          continue;
        }
        for (let s = 0; s < sub; s++) {
          const a0 = this.accel3D(w.pos, posA, posB);
          w.pos[0] += w.vel[0] * h + 0.5 * a0[0] * h * h;
          w.pos[1] += w.vel[1] * h + 0.5 * a0[1] * h * h;
          w.pos[2] += w.vel[2] * h + 0.5 * a0[2] * h * h;
          const a1 = this.accel3D(w.pos, posA, posB);
          w.vel[0] += 0.5 * (a0[0] + a1[0]) * h;
          w.vel[1] += 0.5 * (a0[1] + a1[1]) * h;
          w.vel[2] += 0.5 * (a0[2] + a1[2]) * h;
        }

        // Shed a soft, gently fanning stardust tail behind the wisp (NEVER a sharp solid white laser stick!)
        w.shedAccum += dt * 48;
        while (w.shedAccum >= 1.0 && this.motes.length < 1300) {
          w.shedAccum -= 1.0;
          const spread = 0.28;
          this.motes.push({
            pos: [
              w.pos[0] + (Math.random() - 0.5) * 0.08,
              w.pos[1] + (Math.random() - 0.5) * 0.08,
              w.pos[2] + (Math.random() - 0.5) * 0.08
            ],
            vel: [
              w.vel[0] * 0.14 + (Math.random() - 0.5) * spread,
              w.vel[1] * 0.14 + (Math.random() - 0.5) * spread,
              w.vel[2] * 0.14 + (Math.random() - 0.5) * spread
            ],
            col: w.col,
            size: 1.5 + Math.random() * 1.6,
            age: 0,
            maxAge: 1.35 + Math.random() * 1.1,
            alpha: 0.62
          });
        }
      }
    }

    render(cam, w, h, dpr, ignition) {
      if (this.motes.length === 0 && this.wisps.length === 0) return;

      let count = 0;
      const push = (p, r, g, b, a, sz) => {
        if (count >= this.maxVerts) return;
        const o3 = count * 3, o4 = count * 4;
        this.posArr[o3] = p[0]; this.posArr[o3 + 1] = p[1]; this.posArr[o3 + 2] = p[2];
        this.colArr[o4] = r;    this.colArr[o4 + 1] = g;    this.colArr[o4 + 2] = b; this.colArr[o4 + 3] = a;
        this.sizeArr[count] = sz;
        count++;
      };

      for (let i = 0; i < this.motes.length; i++) {
        const m = this.motes[i];
        const t = m.age / m.maxAge;
        const env = Math.min(1.0, t * 8.0) * Math.pow(1.0 - t, 1.55);
        push(m.pos, m.col[0] * 1.55, m.col[1] * 1.55, m.col[2] * 1.55, m.alpha * env * ignition, m.size);
      }

      for (let i = 0; i < this.wisps.length; i++) {
        const wp = this.wisps[i];
        const t = wp.age / wp.maxAge;
        const env = Math.min(1.0, t * 6.0) * Math.pow(1.0 - t, 1.15);
        push(wp.pos, 1.75, 1.56, 1.66, 0.96 * env * ignition, 5.4);
      }

      if (count === 0) return;

      const gl = this.gl;
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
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

      gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.posArr.subarray(0, count * 3));
      gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.colArr.subarray(0, count * 4));
      gl.bindBuffer(gl.ARRAY_BUFFER, this.sizeBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.sizeArr.subarray(0, count));

      gl.drawArrays(gl.POINTS, 0, count);
      gl.disable(gl.BLEND);
    }
  }

  /**
   * Build ~380,000 desktop / ~96,000 mobile ultra-fine optical-continuum 3D stars:
   *  - Spica A (248k): swirling 3D golden bulge + endless spiral streamline rivers + feathered arms/spurs/H-II knots
   *  - Spica B (104k): matching prograde bulge vortex + spiral streamline rivers + companion arms
   *  - M51 x Arp 273 S-Curve Tidal Bridge (22.5k gently flowing starlight motes)
   *  - 5,500 astronomical magnitude power-law pinpoint foreground stars
   */
  function buildSpicaCosmos(isMobile) {
    const nGalA   = isMobile ? 62000 : 248000;
    const nGalB   = isMobile ? 26000 : 104000;
    const nBridge = isMobile ? 5600  : 22500;
    const nStars  = isMobile ? 2400  : 5500;
    const total = nGalA + nGalB + nBridge + nStars;
    // Calibrated brightness for 380k ultra-fine continuum density so highlight balance stays silky, never washed out!
    const gain = isMobile ? 1.15 : 0.68;

    const p0  = new Float32Array(total * 4);
    const p1  = new Float32Array(total * 4);
    const col = new Float32Array(total * 3);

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
      const o4 = idx * 4;
      const o3 = idx * 3;
      p0[o4] = x0; p0[o4 + 1] = y0; p0[o4 + 2] = z0; p0[o4 + 3] = w0;
      p1[o4] = sz; p1[o4 + 1] = br; p1[o4 + 2] = role; p1[o4 + 3] = seed;
      col[o3] = rgb[0]; col[o3 + 1] = rgb[1]; col[o3 + 2] = rgb[2];
      idx++;
    }

    // Warm Spica × Hubble Jewel Palette
    const C_IVORY  = [1.00, 0.96, 0.90];
    const C_AMBER  = [1.00, 0.78, 0.54];
    const C_PEARL  = [0.90, 0.94, 1.00];
    const C_SPICA  = [0.48, 0.74, 1.00];
    const C_SAKURA = [1.00, 0.38, 0.68];
    const C_ROSE   = [0.92, 0.28, 0.56];

    function sampleGalaxy(count, baseRole, rMax, arms, twistRate, isPrimary, phaseOffset) {
      const knots = [];
      const knotCount = isPrimary ? 18 : 10;
      for (let k = 0; k < knotCount; k++) {
        const ku = 0.15 + (k / knotCount) * 0.68 + (rand() - 0.5) * 0.035;
        const kr = ku * rMax;
        const karm = k % arms;
        const kang = (karm * Math.PI * 2) / arms - Math.log(kr + 0.40) * twistRate + phaseOffset + (rand() - 0.5) * 0.08;
        knots.push({ r: kr, ang: kang, u: ku });
      }

      for (let i = 0; i < count; i++) {
        const seed = rand();
        const region = rand();
        let x0, y0, z0, w0, rgb, size, baseBright, role = baseRole;

        if (region < 0.18) {
          // Continuously swirling 3D golden oblate bulge vortex (role = baseRole + 0.25)
          const u = Math.pow(rand(), 0.78);
          const rho3 = (u / (1.0 + 0.85 * (1.0 - u))) * (rMax * 0.30);
          const cosPhi = 2.0 * rand() - 1.0;
          const sinPhi = Math.sqrt(Math.max(0.0, 1.0 - cosPhi * cosPhi));
          const angle = rand() * Math.PI * 2;
          const r = rho3 * sinPhi;
          const y = rho3 * cosPhi * 0.42;

          role = baseRole + 0.25;
          x0 = r;
          y0 = angle;
          z0 = y;
          // Faster inner golden heart swirl, smoother outer bulge rotation
          w0 = (isPrimary ? 0.14 : 0.20) / (0.55 + u * 1.15);

          rgb = mix3(C_IVORY, C_AMBER, Math.pow(u, 0.55));
          const isJewel = rand() > 0.968;
          size = isJewel ? (1.85 + rand() * 0.95) : (0.85 + (1 - u) * 0.44 + rand() * 0.30);
          baseBright = (isJewel ? 0.42 : 0.072) * (0.45 + 0.55 * (1 - u));
        } else if (region < 0.52) {
          // Living Density-Wave Spiral Streamline River (~34% of galaxy stars = ~120k stars visibly streaming along arms!)
          const u0 = rand();
          const arm = Math.floor(rand() * arms);
          const isSpur = rand() < 0.24;
          const baseSpread = (isSpur ? 0.42 : 0.17) + u0 * 0.26;
          const spurOffset = isSpur ? (0.24 + rand() * 0.32) * (rand() > 0.5 ? 1 : -1) : 0.0;
          const armOffset = (arm * Math.PI * 2) / arms + (isPrimary ? 0.0 : 0.0) + spurOffset + gauss() * baseSpread;
          const y = gauss() * (0.036 + u0 * 0.125) * (isPrimary ? 1.0 : 0.80);

          role = baseRole + 0.45;
          x0 = u0;
          y0 = armOffset;
          z0 = y;
          // Continuous silky prograde flow rate along the spiral arm!
          w0 = (isPrimary ? 0.022 : 0.032) * (0.78 + rand() * 0.44);

          const isOB = !isSpur && rand() > 0.90;
          if (isOB) {
            rgb = mix3(C_PEARL, C_SPICA, 0.35 + rand() * 0.55);
            size = 1.80 + rand() * 1.05;
            baseBright = (0.50 + rand() * 0.34) * (1.0 - u0 * 0.36);
          } else {
            const warmBlend = Math.max(0.0, 1.0 - u0 / 0.28);
            rgb = mix3(mix3(C_PEARL, C_SPICA, 0.26 + u0 * 0.46), C_AMBER, warmBlend * 0.62);
            size = 0.86 + rand() * 0.48;
            baseBright = (isSpur ? 0.078 : 0.125) * Math.pow(1.0 - u0 * 0.62, 0.70);
          }
        } else if (region < 0.72) {
          // Seamless broad exponential stellar disk (anchored structure)
          const u = Math.pow(rand(), 1.38);
          const r = (0.04 + u * 0.96) * rMax;
          let angle = rand() * Math.PI * 2;
          const spPhase = arms * (angle - phaseOffset + Math.log(r + 0.40) * twistRate);
          if (0.5 + 0.5 * Math.cos(spPhase) < 0.22 && rand() < 0.48) {
            angle += (rand() > 0.5 ? 0.58 : -0.58);
          }
          const y = gauss() * (0.05 + Math.pow(u, 1.2) * 0.18) * (isPrimary ? 1.0 : 0.78);

          x0 = r; y0 = angle; z0 = y; w0 = 0.0;
          rgb = u < 0.32 ? mix3(C_AMBER, C_PEARL, u / 0.32) : mix3(C_PEARL, C_SPICA, (u - 0.32) / 0.68);
          const isSpark = rand() > 0.958;
          size = isSpark ? (1.75 + rand() * 0.90) : (0.85 + rand() * 0.42);
          baseBright = (isSpark ? 0.44 : 0.078) * Math.pow(1.0 - u * 0.78, 0.85);
        } else if (region < 0.785) {
          // Compact beaded Spica sakura H-II star-forming knots (~6.5%)
          const kn = knots[Math.floor(rand() * knots.length)];
          const da = gauss() * 0.14;
          const dr = gauss() * (0.065 + kn.u * 0.09);
          const r = Math.max(0.42, kn.r + dr - da * 0.16);
          const angle = kn.ang + da;
          const y = gauss() * (0.035 + kn.u * 0.055);

          x0 = r; y0 = angle; z0 = y; w0 = 0.0;
          rgb = mix3(C_SAKURA, C_ROSE, rand() * 0.40);
          if (rand() > 0.70) rgb = mix3(rgb, C_IVORY, 0.45);
          const isHot = rand() > 0.72;
          size = isHot ? (1.95 + rand() * 1.0) : (1.0 + rand() * 0.55);
          baseBright = (isHot ? 0.52 : 0.19) * (1.0 - kn.u * 0.30);
        } else {
          // Anchored sculpted spiral backbone & crisp OB diamond clusters
          const u = Math.pow(rand(), 1.24);
          const r = (0.06 + u * 0.94) * rMax;
          const arm = Math.floor(rand() * arms);
          const isSpur = rand() < 0.28;
          const spiral = -Math.log(r + 0.40) * twistRate + phaseOffset;

          const baseSpread = (isSpur ? 0.44 : 0.18) + u * 0.30;
          const spurOffset = isSpur ? (0.26 + rand() * 0.34) * (rand() > 0.5 ? 1 : -1) : 0.0;
          const angle = (arm * Math.PI * 2) / arms + spiral + spurOffset + gauss() * baseSpread;
          const y = gauss() * (0.036 + u * 0.125) * (isPrimary ? 1.0 : 0.80);

          x0 = r; y0 = angle; z0 = y; w0 = 0.0;
          const isOB = !isSpur && rand() > 0.915;
          if (isOB) {
            rgb = mix3(C_PEARL, C_SPICA, 0.35 + rand() * 0.55);
            size = 1.80 + rand() * 1.05;
            baseBright = (0.48 + rand() * 0.34) * (1.0 - u * 0.40);
          } else {
            const warmBlend = Math.max(0.0, 1.0 - u / 0.26);
            rgb = mix3(mix3(C_PEARL, C_SPICA, 0.26 + u * 0.46), C_AMBER, warmBlend * 0.66);
            size = 0.88 + rand() * 0.48;
            baseBright = (isSpur ? 0.074 : 0.118) * Math.pow(1.0 - u * 0.66, 0.70);
          }
        }

        push(x0, y0, z0, w0, size, baseBright * gain, role, seed, rgb);
      }
    }

    // Role 0.x: Spica A Primary (248k stars, rMax = 4.55, twist = 2.50, phaseOffset = 0.0)
    sampleGalaxy(nGalA, 0.0, 4.55, 2, 2.50, true, 0.0);
    // Role 1.x: Spica B Companion (104k stars, rMax = 2.45, twist = 2.30, phaseOffset = +1.62)
    sampleGalaxy(nGalB, 1.0, 2.45, 2, 2.30, false, 1.62);

    // Role 2: Silky Tangent-Matched M51 x Arp 273 S-Curve Tidal Streamer (22.5k flowing stars!)
    for (let i = 0; i < nBridge; i++) {
      const t = rand();
      const s1 = gauss() * 0.52;
      const s2 = gauss() * 0.30;
      const flowSpeed = 0.016 + rand() * 0.014;
      const isSpark = rand() > 0.94;
      const isSakura = !isSpark && rand() > 0.86;
      const rgb = isSakura
        ? mix3(C_SAKURA, C_PEARL, 0.42)
        : mix3(C_PEARL, C_SPICA, 0.30 + t * 0.42);
      const size = isSpark ? (1.75 + rand() * 0.88) : (0.85 + rand() * 0.44);
      const br = (isSpark ? 0.32 : 0.074) * gain;
      push(t, s1, s2, flowSpeed, size, br, 2.0, rand(), rgb);
    }

    // Role 4: 4,400 Crisp Astronomical Magnitude Power-Law Foreground Stars (zero twinkle!)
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
      const magRoll = rand();
      const rgb = STAR_PAL[Math.floor(rand() * STAR_PAL.length)];

      let size, br;
      if (magRoll > 0.975) {
        size = 2.55 + rand() * 1.05;
        br = 0.92 + rand() * 0.38;
      } else if (magRoll > 0.84) {
        size = 1.60 + rand() * 0.68;
        br = 0.45 + rand() * 0.32;
      } else {
        size = 1.15 + rand() * 0.46;
        br = 0.16 + rand() * 0.22;
      }
      push(0, phi, cosT, 0, size, br, 4.0, rand(), rgb);
    }

    return { p0, p1, col, count: idx };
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

      // Clean frontal hero camera: yaw = 0, pitch = 0.20 -> BOTH inward-embracing galaxies framed squarely!
      this.restYaw = 0.0;
      this.restPitch = 0.20;
      this.restDist = 17.6;
      this.baseFov = 1.58;
      this.baseRoll = 0.0;

      this.yaw = this.restYaw - 0.12;
      this.pitch = this.restPitch + 0.08;
      this.dist = this.restDist + 2.8;
      this.ignition = this.reducedMotion ? 1.0 : 0.0;

      this.targetYaw = this.restYaw;
      this.targetPitch = this.restPitch;
      this.targetDist = this.restDist;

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
      this.yOffset = 0.055;

      // Living 3D cursor interaction state
      this.cursorWorld = [0, 0, 0];
      this.prevCursorWorld = [0, 0, 0];
      this.cursorStrength = 0;
      this.targetCursorStrength = 0;
      this.lastCam = null;
      this.lastPosA = [-2.33, -0.81, 0.65];
      this.lastPosB = [4.93, 1.71, -1.37];

      this.dragging = false;
      this.dragMoved = 0;
      this.lastPtr = { x: 0, y: 0 };
      this.simTime = 0;
      this.lastFrame = performance.now();
      this.fbos = {};

      if (!this.gl) {
        this.renderFallback();
        return;
      }

      this.initGL();
      this.bindEvents();
      this.resize();
      requestAnimationFrame((t) => this.loop(t));
    }

    initGL() {
      const gl = this.gl;
      this.hasFloatFBO = Boolean(gl.getExtension('EXT_color_buffer_float'));
      gl.getExtension('OES_texture_float_linear');

      this.noiseTex = createNoiseTexture(gl);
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
        noise:     gl.getUniformLocation(this.nebProg, 'u_noise'),
        res:       gl.getUniformLocation(this.nebProg, 'u_res'),
        time:      gl.getUniformLocation(this.nebProg, 'u_time'),
        ro:        gl.getUniformLocation(this.nebProg, 'u_ro'),
        right:     gl.getUniformLocation(this.nebProg, 'u_right'),
        up:        gl.getUniformLocation(this.nebProg, 'u_up'),
        forward:   gl.getUniformLocation(this.nebProg, 'u_forward'),
        fov:       gl.getUniformLocation(this.nebProg, 'u_fov'),
        camDist:   gl.getUniformLocation(this.nebProg, 'u_camDist'),
        yOffset:   gl.getUniformLocation(this.nebProg, 'u_yOffset'),
        posA:      gl.getUniformLocation(this.nebProg, 'u_posA'),
        posB:      gl.getUniformLocation(this.nebProg, 'u_posB'),
        binAng:    gl.getUniformLocation(this.nebProg, 'u_binAng'),
        rotA:      gl.getUniformLocation(this.nebProg, 'u_rotA'),
        rotB:      gl.getUniformLocation(this.nebProg, 'u_rotB'),
        cursorPos: gl.getUniformLocation(this.nebProg, 'u_cursorPos'),
        cursorStr: gl.getUniformLocation(this.nebProg, 'u_cursorStr'),
        accent:    gl.getUniformLocation(this.nebProg, 'u_accent'),
        ignition:  gl.getUniformLocation(this.nebProg, 'u_ignition'),
        dive:      gl.getUniformLocation(this.nebProg, 'u_dive')
      };

      const isMobile = window.innerWidth < 768;
      const pts = buildSpicaCosmos(isMobile);
      this.particleCount = pts.count;

      this.ptVao = gl.createVertexArray();
      gl.bindVertexArray(this.ptVao);

      const b0 = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b0);
      gl.bufferData(gl.ARRAY_BUFFER, pts.p0, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);

      const b1 = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b1);
      gl.bufferData(gl.ARRAY_BUFFER, pts.p1, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);

      const b2 = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b2);
      gl.bufferData(gl.ARRAY_BUFFER, pts.col, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);

      gl.bindVertexArray(null);

      this.ptLoc = {
        noise:     gl.getUniformLocation(this.ptProg, 'u_noise'),
        res:       gl.getUniformLocation(this.ptProg, 'u_res'),
        dpr:       gl.getUniformLocation(this.ptProg, 'u_dpr'),
        time:      gl.getUniformLocation(this.ptProg, 'u_time'),
        ro:        gl.getUniformLocation(this.ptProg, 'u_ro'),
        right:     gl.getUniformLocation(this.ptProg, 'u_right'),
        up:        gl.getUniformLocation(this.ptProg, 'u_up'),
        forward:   gl.getUniformLocation(this.ptProg, 'u_forward'),
        fov:       gl.getUniformLocation(this.ptProg, 'u_fov'),
        camDist:   gl.getUniformLocation(this.ptProg, 'u_camDist'),
        yOffset:   gl.getUniformLocation(this.ptProg, 'u_yOffset'),
        posA:      gl.getUniformLocation(this.ptProg, 'u_posA'),
        posB:      gl.getUniformLocation(this.ptProg, 'u_posB'),
        binAng:    gl.getUniformLocation(this.ptProg, 'u_binAng'),
        rotA:      gl.getUniformLocation(this.ptProg, 'u_rotA'),
        rotB:      gl.getUniformLocation(this.ptProg, 'u_rotB'),
        cursorPos: gl.getUniformLocation(this.ptProg, 'u_cursorPos'),
        cursorStr: gl.getUniformLocation(this.ptProg, 'u_cursorStr'),
        accent:    gl.getUniformLocation(this.ptProg, 'u_accent'),
        ignition:  gl.getUniformLocation(this.ptProg, 'u_ignition'),
        dive:      gl.getUniformLocation(this.ptProg, 'u_dive')
      };

      this.brightTexLoc = gl.getUniformLocation(this.brightProg, 'u_tex');
      this.blurLoc = {
        tex: gl.getUniformLocation(this.blurProg, 'u_tex'),
        dir: gl.getUniformLocation(this.blurProg, 'u_dir')
      };
      this.finalLoc = {
        scene:   gl.getUniformLocation(this.finalProg, 'u_scene'),
        bloom1:  gl.getUniformLocation(this.finalProg, 'u_bloom1'),
        bloom2:  gl.getUniformLocation(this.finalProg, 'u_bloom2'),
        dive:    gl.getUniformLocation(this.finalProg, 'u_dive'),
        diveCol: gl.getUniformLocation(this.finalProg, 'u_diveCol'),
        surge:   gl.getUniformLocation(this.finalProg, 'u_surge')
      };
    }

    rebuildFBOs(w, h) {
      const gl = this.gl;
      Object.values(this.fbos).forEach((f) => destroyFBO(gl, f));

      const b1w = Math.max(64, Math.floor(w * 0.25));
      const b1h = Math.max(64, Math.floor(h * 0.25));
      const b2w = Math.max(48, Math.floor(w * 0.125));
      const b2h = Math.max(48, Math.floor(h * 0.125));
      const f = this.hasFloatFBO;
      this.fbos = {
        scene: createFBO(gl, w,   h,   f),
        b1a:   createFBO(gl, b1w, b1h, f),
        b1b:   createFBO(gl, b1w, b1h, f),
        b2a:   createFBO(gl, b2w, b2h, f),
        b2b:   createFBO(gl, b2w, b2h, f)
      };
    }

    renderFallback() {
      this.canvas.style.background =
        'radial-gradient(circle at 46% 50%, rgba(255, 224, 198, 0.32), rgba(245, 118, 174, 0.12) 28%, #0A0713 72%)';
    }

    resize() {
      const isMobile = window.innerWidth < 768;
      this.dpr = Math.min(window.devicePixelRatio || 1, isMobile ? 1.75 : 2.0);
      const w = Math.max(1, Math.floor(window.innerWidth * this.dpr));
      const h = Math.max(1, Math.floor(window.innerHeight * this.dpr));
      if (this.canvas.width !== w || this.canvas.height !== h || !this.fbos.scene) {
        this.canvas.width = w;
        this.canvas.height = h;
        if (this.gl) this.rebuildFBOs(w, h);
      }
      const aspect = window.innerWidth / Math.max(window.innerHeight, 1);
      this.yOffset = aspect > 1.1 ? 0.055 : 0.04;
    }

    /**
     * Exact coplanar Keplerian binary barycenter positions:
     * At binAng = 0: Spica A = [-2.28, -0.78, +0.62], Spica B = [+4.68, +1.60, -1.28] -> dAB = 7.60
     * Intimate, harmonious inward embrace with ZERO 3D disk clipping & 100% inside frame!
     */
    getBinaryPositions(binAng) {
      const c = Math.cos(binAng), s = Math.sin(binAng);
      // e1 points from A -> B; e2 is orthogonal in the inclined orbital plane
      const e1 = [0.9145, 0.3130, -0.2564];
      const e2 = [-0.2700, 0.0,   -0.9629];
      const dx = c * e1[0] + s * e2[0];
      const dy = c * e1[1] + s * e2[1];
      const dz = c * e1[2] + s * e2[2];
      const rA = 2.48, rB = 5.12;
      return {
        posA: [-rA * dx, -rA * dy, -rA * dz],
        posB: [ rB * dx,  rB * dy,  rB * dz]
      };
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

    // Unproject screen pointer (clientX, clientY) cleanly onto the 3D focal plane passing through the barycenter!
    screenToWorld3D(clientX, clientY, cam) {
      const w = window.innerWidth, h = window.innerHeight;
      const minDim = Math.min(w, h);
      const ux = (clientX - 0.5 * w) / minDim;
      const uy = (0.5 * h - clientY) / minDim - cam.yOffset * (1.0 - cam.dive);

      const rdx = cam.forward[0] * cam.fov + ux * cam.right[0] + uy * cam.up[0];
      const rdy = cam.forward[1] * cam.fov + ux * cam.right[1] + uy * cam.up[1];
      const rdz = cam.forward[2] * cam.fov + ux * cam.right[2] + uy * cam.up[2];
      const rLen = Math.hypot(rdx, rdy, rdz) || 1;
      const rd = [rdx / rLen, rdy / rLen, rdz / rLen];

      // Intersect ray with plane perpendicular to camera forward passing through origin (0,0,0)
      const den = rd[0] * cam.forward[0] + rd[1] * cam.forward[1] + rd[2] * cam.forward[2];
      const t = (-(cam.ro[0] * cam.forward[0] + cam.ro[1] * cam.forward[1] + cam.ro[2] * cam.forward[2])) / (den || 1);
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
        if (this.visible) this.lastFrame = performance.now();
      });

      let lastMoteTime = 0;
      window.addEventListener('pointermove', (e) => {
        const nx = (e.clientX / window.innerWidth) * 2 - 1;
        const ny = (e.clientY / window.innerHeight) * 2 - 1;

        if (this.dragging) {
          const dx = e.clientX - this.lastPtr.x;
          const dy = e.clientY - this.lastPtr.y;
          this.dragMoved += Math.hypot(dx, dy);
          this.targetYaw   -= dx * 0.0052;
          this.targetPitch = Math.max(-1.42, Math.min(1.42, this.targetPitch + dy * 0.0048));
          this.lastPtr = { x: e.clientX, y: e.clientY };
          this.targetCursorStrength = 0;
          return;
        }

        this.targetParallaxYaw   = -nx * 0.11;
        this.targetParallaxPitch = -ny * 0.065;

        if (!this.lastCam || this.reducedMotion || this.paused || document.body.classList.contains('in-view')) return;
        if (e.target.closest('[data-ui-interactive]')) {
          this.targetCursorStrength = 0;
          return;
        }

        const wp = this.screenToWorld3D(e.clientX, e.clientY, this.lastCam);
        const velHint = [
          (wp[0] - this.prevCursorWorld[0]) * 6.0,
          (wp[1] - this.prevCursorWorld[1]) * 6.0,
          (wp[2] - this.prevCursorWorld[2]) * 6.0
        ];
        this.prevCursorWorld = [wp[0], wp[1], wp[2]];
        this.cursorWorld = wp;
        this.targetCursorStrength = 1.0;

        const now = performance.now();
        if (now - lastMoteTime > 16 && this.liveDust) {
          lastMoteTime = now;
          this.liveDust.spawnCursorMotes(wp, velHint, this.lastPosA, this.lastPosB);
        }
      }, { passive: true });

      window.addEventListener('pointerleave', () => {
        this.targetCursorStrength = 0;
      }, { passive: true });

      window.addEventListener('pointerdown', (e) => {
        if (e.button !== 0) return;
        if (e.target.closest('[data-ui-interactive]') || document.body.classList.contains('in-view')) return;
        this.dragging = true;
        this.dragMoved = 0;
        this.lastPtr = { x: e.clientX, y: e.clientY };
        document.body.classList.add('is-dragging');
      });

      const endDrag = (e) => {
        if (!this.dragging) return;
        this.dragging = false;
        document.body.classList.remove('is-dragging');
        // Crisp single click in empty space -> release ONE graceful soft starlight wisp into the binary saddle!
        if (this.dragMoved < 6 && e && this.lastCam && this.liveDust && !this.paused && !this.reducedMotion) {
          const wp = this.screenToWorld3D(e.clientX, e.clientY, this.lastCam);
          this.liveDust.spawnClickWisp(wp, this.lastPosA, this.lastPosB);
        }
      };
      window.addEventListener('pointerup', endDrag);
      window.addEventListener('pointercancel', endDrag);

      window.addEventListener('wheel', (e) => {
        if (document.body.classList.contains('in-view')) return;
        if (e.target.closest('[data-ui-interactive]')) return;
        this.targetDist = Math.max(10.5, Math.min(30.0, this.targetDist + e.deltaY * 0.008));
      }, { passive: true });

      window.addEventListener('dblclick', (e) => {
        if (e.target.closest('[data-ui-interactive]') || document.body.classList.contains('in-view')) return;
        this.resetOrbit();
      });
    }

    resetOrbit() {
      this.targetYaw = this.restYaw;
      this.targetPitch = this.restPitch;
      this.targetDist = this.restDist;
    }

    togglePause() {
      this.paused = !this.paused;
      return this.paused;
    }

    setDestinationIntent(dest) {
      if (dest === 'writing') {
        this.targetIntentYaw = -0.10;
        this.targetIntentPitch = -0.04;
        this.targetAccent = 0.70;
        this.targetSurge = 0.24;
      } else if (dest === 'projects') {
        this.targetIntentYaw = 0.02;
        this.targetIntentPitch = 0.045;
        this.targetAccent = 0.50;
        this.targetSurge = 0.18;
      } else if (dest === 'about') {
        this.targetIntentYaw = 0.10;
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
    }

    setDive(active) {
      this.targetDive = active ? 1 : 0;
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
      if (!this.visible) return;

      const dt = Math.min(0.05, Math.max(0.001, (now - this.lastFrame) / 1000));
      this.lastFrame = now;

      if (!this.paused && !this.reducedMotion) {
        this.simTime += dt;
        // Gently decay cursor highlight if pointer rests completely still
        this.targetCursorStrength *= Math.exp(-dt * 0.65);
      }

      const ease = 1 - Math.exp(-dt * 5.6);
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

      const gl = this.gl;
      const { scene, b1a, b1b, b2a, b2b } = this.fbos;
      if (!scene) return;

      // Gentle breathing tidal lock: preserves the exact tangent-matched arm-to-arm S-curve embrace FOREVER!
      const binAng = Math.sin(this.simTime * 0.075) * 0.075;
      const rotA   = Math.sin(this.simTime * 0.14) * 0.025;
      const rotB   = Math.sin(this.simTime * 0.17) * 0.032;
      const { posA, posB } = this.getBinaryPositions(binAng);
      this.lastPosA = posA;
      this.lastPosB = posB;

      const isPortrait = window.innerHeight > window.innerWidth * 1.05;
      // Subtle living 3D camera breath when idle so both galaxies feel weightlessly alive in deep space
      const idleBreathYaw   = this.dragging ? 0.0 : Math.sin(this.simTime * 0.16) * 0.032;
      const idleBreathPitch = this.dragging ? 0.0 : Math.cos(this.simTime * 0.12) * 0.018;
      const curYaw = this.yaw + this.parallaxYaw + this.intentYaw + idleBreathYaw;
      const curPitch = Math.max(-1.44, Math.min(1.44, this.pitch + this.parallaxPitch + this.intentPitch + idleBreathPitch));
      // On portrait mobile, gently tilt roll so the embracing pair sweeps gracefully vertically
      const curRoll = (isPortrait ? -0.46 : this.baseRoll) * Math.cos(curPitch);
      const mobilePull = isPortrait ? 3.8 : 0.0;
      const effDist = this.dist + mobilePull - this.surge * 0.6;

      const cam = this.getCameraState(curYaw, curPitch, effDist, curRoll, posA);
      this.lastCam = cam;

      if (!this.paused && !this.reducedMotion && this.liveDust && this.dive < 0.85) {
        this.liveDust.step(dt, posA, posB);
      }

      // ── Pass 1 (Full 2x Retina Res): Inward-Embracing Galaxies + Dust-Occluded 3D Bulges + Tidal Veil ──
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, scene.fbo);
      gl.viewport(0, 0, scene.w, scene.h);
      gl.useProgram(this.nebProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.noiseTex);
      gl.uniform1i(this.nebLoc.noise, 0);
      gl.uniform2f(this.nebLoc.res, scene.w, scene.h);
      gl.uniform1f(this.nebLoc.time, this.simTime);
      gl.uniform3f(this.nebLoc.ro, cam.ro[0], cam.ro[1], cam.ro[2]);
      gl.uniform3f(this.nebLoc.right, cam.right[0], cam.right[1], cam.right[2]);
      gl.uniform3f(this.nebLoc.up, cam.up[0], cam.up[1], cam.up[2]);
      gl.uniform3f(this.nebLoc.forward, cam.forward[0], cam.forward[1], cam.forward[2]);
      gl.uniform1f(this.nebLoc.fov, cam.fov);
      gl.uniform1f(this.nebLoc.camDist, cam.dist);
      gl.uniform1f(this.nebLoc.yOffset, this.yOffset);
      gl.uniform3f(this.nebLoc.posA, posA[0], posA[1], posA[2]);
      gl.uniform3f(this.nebLoc.posB, posB[0], posB[1], posB[2]);
      gl.uniform1f(this.nebLoc.binAng, binAng);
      gl.uniform1f(this.nebLoc.rotA, rotA);
      gl.uniform1f(this.nebLoc.rotB, rotB);
      gl.uniform3f(this.nebLoc.cursorPos, this.cursorWorld[0], this.cursorWorld[1], this.cursorWorld[2]);
      gl.uniform1f(this.nebLoc.cursorStr, this.cursorStrength);
      gl.uniform1f(this.nebLoc.accent, this.accent + this.surge * 0.45);
      gl.uniform1f(this.nebLoc.ignition, this.ignition);
      gl.uniform1f(this.nebLoc.dive, this.dive);
      this.drawFS();

      // ── Pass 2A & 2B: ~200,000 Crisp 3D Stars + Living 3D Gravitational Cursor Stardust & Click Wisps ──
      if (this.dive < 0.92) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE);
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
        gl.uniform3f(this.ptLoc.posA, posA[0], posA[1], posA[2]);
        gl.uniform3f(this.ptLoc.posB, posB[0], posB[1], posB[2]);
        gl.uniform1f(this.ptLoc.binAng, binAng);
        gl.uniform1f(this.ptLoc.rotA, rotA);
        gl.uniform1f(this.ptLoc.rotB, rotB);
        gl.uniform3f(this.ptLoc.cursorPos, this.cursorWorld[0], this.cursorWorld[1], this.cursorWorld[2]);
        gl.uniform1f(this.ptLoc.cursorStr, this.cursorStrength);
        gl.uniform1f(this.ptLoc.accent, this.accent + this.surge * 0.45);
        gl.uniform1f(this.ptLoc.ignition, this.ignition);
        gl.uniform1f(this.ptLoc.dive, this.dive);
        gl.drawArrays(gl.POINTS, 0, this.particleCount);
        gl.disable(gl.BLEND);

        if (this.liveDust) {
          this.liveDust.render(cam, scene.w, scene.h, this.dpr, this.ignition);
        }
      }

      // ── Pass 3: Restrained Luminous Optical Bloom ──
      gl.bindFramebuffer(gl.FRAMEBUFFER, b1a.fbo);
      gl.viewport(0, 0, b1a.w, b1a.h);
      gl.useProgram(this.brightProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, scene.tex);
      gl.uniform1i(this.brightTexLoc, 0);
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

      // ── Pass 4: ACES Filmic Composite ──
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.useProgram(this.finalProg);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, scene.tex);
      gl.uniform1i(this.finalLoc.scene, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, b1a.tex);
      gl.uniform1i(this.finalLoc.bloom1, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, b2a.tex);
      gl.uniform1i(this.finalLoc.bloom2, 2);

      gl.uniform1f(this.finalLoc.dive, this.dive);
      gl.uniform3f(this.finalLoc.diveCol, this.diveColor[0], this.diveColor[1], this.diveColor[2]);
      gl.uniform1f(this.finalLoc.surge, this.surge);
      this.drawFS();
    }
  }

  window.SpicaCosmosEngine = SpicaCosmosEngine;
  window.BlackHoleEngine = SpicaCosmosEngine;
})();
