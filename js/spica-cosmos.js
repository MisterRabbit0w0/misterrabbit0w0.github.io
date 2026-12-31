/*! Spica theme · © 2026 Cedric / 织星 · https://github.com/misterrabbit0w0/misterrabbit0w0.github.io · MIT */
/**
 * Spica Cosmos v7 — one woven scene, one continuous shot
 *
 * Two stars joined by a spindle of light threads (geometry + camera path: spica-journey.js).
 * Page scroll drives the camera; each thread is a screen-space ribbon whose width is its
 * circle of confusion, so foreground, focal plane and background separate optically.
 * The threads are strings: the pointer strums them, and they ring until they settle.
 *
 * Passes:
 *  0. Strings  data       one texel per thread vertex: wave equation, only while something rings
 *  1. Sky      half-res   night gradient and starlight haze
 *  2. Scene    full-res   threads (instanced ribbons), dust and far stars (points), star bodies
 *  3. Bloom    1/4 + 1/8  soft-knee prefilter and separable blur
 *  4. Final    canvas     ACES composite, text veil, refractive Liquid Glass lenses, page dive
 */
(function () {
  'use strict';

  const J = window.SpicaJourney;
  const MARK = J ? J.MARK : { at: 0, half: 0, gap: 0 };
  const MARK_SIZE = 5.0;      // from the middle of the mark to its tips, in scene units before scaling

  const FULLSCREEN_VERT = `#version 300 es
  layout(location = 0) in vec2 a_pos;
  out vec2 v_uv;
  void main() {
    v_uv = a_pos * 0.5 + 0.5;
    gl_Position = vec4(a_pos, 0.0, 1.0);
  }`;

  /* ── Shared camera, lens and weave functions ── */
  const LENS_GLSL = `
  uniform vec2  u_res;
  uniform vec3  u_ro;
  uniform vec3  u_right;
  uniform vec3  u_up;
  uniform vec3  u_fwd;
  uniform float u_fov;
  uniform vec2  u_shift;
  uniform float u_focus;
  uniform float u_aper;
  uniform float u_dpr;

  vec3 toView(vec3 w) {
    vec3 r = w - u_ro;
    return vec3(dot(r, u_right), dot(r, u_up), dot(r, u_fwd));
  }
  // Homogeneous clip position: the GPU clips whatever passes behind the lens
  vec4 toClip(vec3 v) {
    float m = min(u_res.x, u_res.y);
    return vec4((v.xy * u_fov + u_shift * v.z) * m / (0.5 * u_res), 0.0, v.z);
  }
  // Circle of confusion radius in pixels
  float cocPx(float z) {
    float m = min(u_res.x, u_res.y);
    return min(u_aper * abs(1.0 / max(z, 0.05) - 1.0 / u_focus) * m, 0.115 * m);
  }`;

  const WEAVE_GLSL = `
  uniform highp sampler2D u_curve;
  uniform highp sampler2D u_ring;    // strings: displacement, heat
  uniform int   u_samples;
  uniform float u_time;
  uniform mat3  u_basis;
  uniform mat3  u_home;      // the A-B frame before it turns towards the lens
  uniform float u_scale;
  uniform vec3  u_posA;
  uniform vec3  u_posB;
  uniform vec2  u_rad;
  uniform float u_weave;
  uniform float u_loose;     // the foreground silk: 1 through the scenes, 0 for the ending
  uniform float u_gather;

  uniform vec4  u_edgeLo;    // rows of the first and last thread of each ribbon of the mark
  uniform vec4  u_edgeHi;

  float hash1(float n) { return fract(sin(n * 12.9898) * 43758.5453); }

  // Every fourth ribbon of the weave becomes the same ribbon of the mark, as sixteen threads.
  // Returns (which ribbon, its side, lane across it from -1 to 1, where it passes under its neighbour)
  vec4 markLane(float ribbon, float across) {
    float k = mod(ribbon, 4.0);
    float side = k == 0.0 || k == 3.0 ? -1.0 : 1.0;
    float lane = (floor(across * 16.0) + 0.5) / 8.0 - 1.0 + (fract(across * 16.0) - 0.5) * 0.03;
    return vec4(k, side, lane, (k < 1.5 ? side : -side) * ${MARK.at.toFixed(4)});
  }
  // A ribbon travels as one piece: the seed says which ribbon this is and where across it we are
  vec2 ribbonOf(float seed) {
    float ribbon = floor((seed + 0.185) / 0.37);
    return vec2(ribbon, clamp((seed - ribbon * 0.37) / 0.32 + 0.5, 0.0, 0.999));
  }
  float markEnd(float side, float lane) { return 1.0 - ${MARK.half.toFixed(4)} * (1.0 - side * lane); }

  // Where a thread rests before anything touches it.
  // extra = (woven in, sakura ribbon, position along the mark's ribbon, 1 where it crests over another)
  vec3 threadRest(vec3 p, float s, vec4 move, out vec4 extra) {
    float awn = step(2.5, move.w);
    float loose = step(1.5, move.w) - awn;
    // The awn hangs on star B at one end and on a fixed point of the sky at the other
    vec3 sky = u_home * p + (u_posB - u_home * vec3(${J.STAR_B[0].toFixed(1)}, 0.0, 0.0)) * (1.0 - s);
    // Opposite families counter-rotate around the axis: the weave never stops crossing
    float a = u_time * 0.020 * move.y;
    float c = cos(a), n = sin(a);
    p.yz = vec2(p.y * c - p.z * n, p.y * n + p.z * c);
    p.yz *= 1.0 + (1.0 - loose) * 0.045 * sin(u_time * 0.34 - s * 5.0 + move.x * 6.283);
    p += loose * vec3(0.10, 0.16, 0.12) * sin(u_time * vec3(0.21, 0.27, 0.18) + move.x * 6.283 + s * 3.0);

    extra = vec4(0.0);
    if (u_gather > 0.0 && loose < 0.5) {
      vec2 rib = ribbonOf(move.x);
      float g = clamp(u_gather * 1.45 - hash1(rib.x + 3.0) * 0.34 - rib.y * 0.11, 0.0, 1.0);
      g = mix(g, clamp((u_gather - 0.76) / 0.24, 0.0, 1.0), awn);   // the awn is the last thread in
      g = g * g * (3.0 - 2.0 * g);

      vec4 m = markLane(rib.x, rib.y);
      float along = (s * 2.0 - 1.0) * markEnd(m.y, m.z);
      // It bends below one neighbour and above the other
      float dive = (along - m.w) / 0.21, rise = (along + m.w) / 0.21;
      float lift = 0.055 * (exp(-rise * rise) - exp(-dive * dive));
      vec2 q = vec2(m.y * ${MARK.at.toFixed(4)} + m.z * ${(MARK.half * 0.965).toFixed(4)}, along);
      vec3 woven = vec3(m.x < 1.5 ? q : q.yx, lift) * ${MARK_SIZE.toFixed(1)};
      p = mix(p, woven, g);
      float out3 = (1.0 - g) * (1.0 - g) * (1.0 - g);   // reeled in from far away
      sky = mix(u_basis * woven * u_scale, sky, out3);
      extra = vec4(g, m.x == 1.0 ? 1.0 : 0.0, along, exp(-rise * rise));
    }
    return awn > 0.5 ? sky : u_basis * p * mix(u_scale, 1.0, loose);
  }

  // How far one thread of the mark has been pulled along the given axis, in units of the mark
  float pulled(float row, float along, float end, vec3 axis) {
    float x = clamp(along / end * 0.5 + 0.5, 0.0, 1.0) * float(u_samples - 1);
    int i = int(x);
    vec3 d = mix(texelFetch(u_ring, ivec2(i, int(row)), 0).xyz,
                 texelFetch(u_ring, ivec2(min(i + 1, u_samples - 1), int(row)), 0).xyz, fract(x));
    return dot(d, axis) / (u_scale * ${MARK_SIZE.toFixed(1)});
  }

  // 0 where a thread of the mark passes under its neighbour. The gap follows the neighbour's edges when it is plucked
  float uncovered(vec4 move, vec4 extra) {
    if (extra.x < 0.55) return 1.0;
    vec2 rib = ribbonOf(move.x);
    vec4 m = markLane(rib.x, rib.y);
    int over = m.x == 0.0 ? 3 : m.x == 1.0 ? 2 : m.x == 2.0 ? 0 : 1;
    float side = over == 0 || over == 3 ? -1.0 : 1.0;
    float here = m.y * ${MARK.at.toFixed(4)} + m.z * ${(MARK.half * 0.965).toFixed(4)};
    vec3 axis = m.x < 1.5 ? u_basis[1] : u_basis[0];
    float lo = m.w - ${MARK.half.toFixed(4)} + pulled(u_edgeLo[over], here, markEnd(side, -0.94), axis);
    float hi = m.w + ${MARK.half.toFixed(4)} + pulled(u_edgeHi[over], here, markEnd(side, 0.94), axis);
    float hidden = smoothstep(lo - ${(MARK.gap * 1.25).toFixed(4)}, lo - ${(MARK.gap * 0.55).toFixed(4)}, extra.z)
                 * (1.0 - smoothstep(hi + ${(MARK.gap * 0.55).toFixed(4)}, hi + ${(MARK.gap * 1.25).toFixed(4)}, extra.z));
    return 1.0 - hidden * smoothstep(0.55, 1.0, extra.x);
  }

  // 0 where a star body hides the point
  float unhidden(vec3 w) {
    vec3 d = w - u_ro;
    float len = length(d);
    vec3 rd = d / max(len, 1e-3);
    float vis = 1.0;
    for (int i = 0; i < 2; i++) {
      vec3 oc = (i == 0 ? u_posA : u_posB) - u_ro;
      float R = i == 0 ? u_rad.x : u_rad.y;
      float t = dot(oc, rd);
      float h2 = dot(oc, oc) - t * t;
      if (t > 0.0 && len > t) vis *= smoothstep(R * R * 0.86, R * R * 1.02, h2);
    }
    return vis;
  }

  vec3 threadColor(float tone) {
    vec3 ivory  = vec3(1.00, 0.90, 0.78);
    vec3 pearl  = vec3(0.80, 0.80, 1.00);
    vec3 sakura = vec3(1.00, 0.36, 0.58);
    vec3 c = mix(ivory, pearl, smoothstep(0.04, 0.42, tone));
    return mix(c, sakura, smoothstep(0.38, 0.92, tone));
  }`;

  /* ── Threads: one instanced ribbon per thread, as wide as its blur ── */
  const THREAD_VERT = `#version 300 es
  precision highp float;
  layout(location = 0) in vec4 a_look;   // tone at A, tone at B, glow, width
  layout(location = 1) in vec4 a_move;   // seed, spin, pulse, kind
  ${LENS_GLSL}
  ${WEAVE_GLSL}
  out vec3  v_color;
  out float v_side;
  out float v_soft;

  vec3 at(int i, out float s, out float heat, out vec4 extra) {
    ivec2 tc = ivec2(clamp(i, 0, u_samples - 1), gl_InstanceID);
    vec4 c = texelFetch(u_curve, tc, 0);
    vec4 ring = texelFetch(u_ring, tc, 0);
    s = c.w;
    heat = ring.w;
    return threadRest(c.xyz, c.w, a_move, extra) + ring.xyz;
  }

  void main() {
    int i = gl_VertexID >> 1;
    float side = float(gl_VertexID & 1) * 2.0 - 1.0;
    float s, s1, heat, heat1;
    vec4 extra, extra1;
    vec3 w  = at(i, s, heat, extra);
    vec3 v  = toView(w);
    int j = i < u_samples - 1 ? i + 1 : i - 1;
    vec3 dv = (toView(at(j, s1, heat1, extra1)) - v) * (j > i ? 1.0 : -1.0);

    // Screen-space tangent of the projected curve (valid without projecting the neighbour)
    vec2 tan2 = dv.xy * v.z - v.xy * dv.z;
    vec2 nrm = normalize(vec2(-tan2.y, tan2.x) + vec2(1e-6, 0.0));

    float coc  = cocPx(v.z);
    // As the camera pulls back the lens lets the awn stay sharp all the way out to Arista
    float awn = step(2.5, a_move.w);
    coc = mix(coc, min(coc, 1.6 * u_dpr), awn * smoothstep(0.0, 0.35, u_gather));
    float base = 0.92 * a_look.w * u_dpr * clamp(mix(1.0, 7.0 / max(v.z, 0.5), 0.35), 0.75, 1.9);
    float hw   = max(base, 0.72) * 1.55 + coc;
    vec4 clip  = toClip(v);
    clip.xy += nrm * side * hw / (0.5 * u_res) * v.z;
    gl_Position = clip;

    float loose = step(1.5, a_move.w) - awn;
    float open  = step(0.5, a_move.w) - step(1.5, a_move.w);
    float wound = extra.x;
    float tone  = mix(mix(a_look.x, a_look.y, s * s * (1.4 - 0.4 * s)), mix(0.16, 0.92, extra.y), wound);
    float ends  = mix(1.0, smoothstep(0.0, 0.22, s) * smoothstep(1.0, 0.78, s), loose);
    ends *= mix(1.0, smoothstep(1.0, 0.25, s), open);
    // Until the camera pulls back, the awn is lost in the dark on its way out
    ends *= mix(1.0, mix(smoothstep(0.46, 0.20, s), 1.0, smoothstep(0.04, 0.35, u_gather)), awn);
    float cover = uncovered(a_move, extra);
    ends = mix(ends, 1.0, wound) * cover;

    // Threads are drawn from A to B on first load
    float drawn = mix(smoothstep(u_weave * 1.3, u_weave * 1.3 - 0.22, mix(s, 0.45 + 0.55 * s, awn)), u_weave, loose);
    // The shuttle: now and then a light runs along a thread
    float run = fract(u_time * (0.045 + 0.03 * a_move.x) + a_move.x * 7.0) * 1.3 - 0.15;
    float ds  = (s - run) * 15.0;
    float shuttle = a_move.z * exp(-ds * ds) * 3.4;

    // Sheen slides over each ribbon as it turns to the light
    float sheen = 0.5 + 0.5 * sin(s * 7.5 + a_move.x * 11.0 - u_time * 0.22);
    float hot = 0.16 + 1.25 * sheen * sheen * sheen;
    // Threads converge at the stars; hold them back there so the roots stay fine
    float root = mix(0.34, 1.0, smoothstep(0.35, 2.2, min(length(w - u_posA) / 1.2, length(w - u_posB))));
    hot = mix(hot * root, 0.50 + 0.55 * sheen * sheen + 0.95 * extra.w, wound);
    hot = mix(hot, 0.42 + 0.45 * sheen * sheen, awn * (1.0 - wound));
    float energy = base * 1.55 / hw;
    // Where a blurred thread turns to face the lens its ribbon would end in a hard cut: let it dissolve
    float facing = length(tan2) / max(v.z * length(dv), 1e-5);
    float turnFade = mix(1.0, smoothstep(0.05, 0.55, facing), clamp(coc / (base * 2.0), 0.0, 1.0) * (1.0 - awn));
    float near = smoothstep(0.22, 1.1, v.z);
    float lum = mix(a_look.z, 0.42 + 0.20 * a_look.z, wound) * (hot + shuttle) * energy * near * ends * drawn * turnFade * unhidden(w);
    float shown = mix(1.0, u_loose, loose);
    lum *= shown * mix(1.0, mix(0.56, 0.80, extra.y), wound);

    // A touched string lights up, and the light runs along it
    float lit = heat * energy * near * mix(1.0, ends, awn) * drawn * unhidden(w) * shown * cover * mix(1.0, 0.16, wound);
    v_color = threadColor(tone) * lum * 0.50 + mix(threadColor(tone), vec3(1.0, 0.52, 0.70), 0.62) * lit * 0.40;
    v_side = side;
    v_soft = clamp(coc / (base * 3.0), 0.0, 1.0);
  }`;

  const THREAD_FRAG = `#version 300 es
  precision mediump float;
  in vec3  v_color;
  in float v_side;
  in float v_soft;
  out vec4 fragColor;
  void main() {
    float x2 = v_side * v_side;
    float crisp = exp(-x2 * 4.2) - 0.015;
    float blur  = (1.0 - x2) * (1.0 - x2) * 1.15;
    fragColor = vec4(v_color * max(mix(crisp, blur, v_soft), 0.0), 1.0);
  }`;

  /* ── Points: dust riding the threads, and far stars ── */
  const POINT_VERT = `#version 300 es
  precision highp float;
  layout(location = 0) in vec4 a_p0;
  layout(location = 1) in vec4 a_p1;     // size, glow, tone, kind
  uniform highp sampler2D u_attr;
  uniform float u_farGlow;
  ${LENS_GLSL}
  ${WEAVE_GLSL}
  out vec3  v_color;
  out float v_soft;

  void main() {
    vec3 w;
    float lum = a_p1.y, tone = a_p1.z;
    if (a_p1.w < 0.5) {
      int row = int(a_p0.x);
      vec4 move = texelFetch(u_attr, ivec2(1, row), 0);
      float f = fract(a_p0.y + u_time * a_p0.z);
      float x = f * float(u_samples - 1);
      int i = int(x);
      vec4 c = mix(texelFetch(u_curve, ivec2(i, row), 0),
                   texelFetch(u_curve, ivec2(min(i + 1, u_samples - 1), row), 0), fract(x));
      vec4 extra;
      vec4 ring = texelFetch(u_ring, ivec2(i, row), 0);
      w = threadRest(c.xyz, c.w, move, extra) + ring.xyz;
      tone = mix(mix(tone * 0.3, tone * 1.7, f), mix(0.10, 0.92, extra.y), extra.x);
      lum *= (1.0 + 2.2 * ring.w) * mix(1.0, 0.13, extra.x) * uncovered(move, extra);
      lum *= smoothstep(0.0, 0.06, f) * smoothstep(1.0, 0.94, f) * unhidden(w);
      lum *= smoothstep(u_weave * 1.3, u_weave * 1.3 - 0.22, f) * mix(1.0, u_loose, step(1.5, move.w) - step(2.5, move.w));
      lum *= 0.70 + 0.30 * sin(u_time * (0.8 + a_p0.w * 1.6) + a_p0.w * 40.0);
    } else if (a_p1.w > 1.5) {
      w = u_home * a_p0.xyz;          // Arista
      lum *= u_weave * unhidden(w);
    } else {
      w = a_p0.xyz;
      lum *= u_farGlow * u_weave * unhidden(w);
      lum *= 0.82 + 0.18 * sin(u_time * (0.5 + a_p0.w) + a_p0.w * 60.0);
    }
    vec3 v = toView(w);
    if (v.z < 0.3) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }
    if (a_p1.w > 1.5) {
      // Arista stays a small steady light, however far out of focus
      gl_Position = toClip(v);
      gl_PointSize = 2.0 * a_p1.x * u_dpr;
      v_color = threadColor(tone) * lum;
      v_soft = -1.0;
      return;
    }
    float coc  = min(cocPx(v.z), 17.0 * u_dpr);
    float base = a_p1.x * 1.25 * u_dpr;
    float rad  = base + coc;
    gl_Position = toClip(v);
    gl_PointSize = 2.0 * rad;
    // Spread the same light over the blur disc; keep a little extra so bokeh stays visible
    float energy = pow(base / rad, 1.90);
    v_color = threadColor(tone) * lum * energy * smoothstep(0.3, 1.2, v.z);
    v_soft = clamp(coc / (base * 1.6), 0.0, 1.0);
  }`;

  const POINT_FRAG = `#version 300 es
  precision mediump float;
  in vec3  v_color;
  in float v_soft;
  out vec4 fragColor;
  void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    if (v_soft < 0.0) {               // Arista: a bright grain in a faint halo
      float fall = 1.0 - r2;
      fragColor = vec4(v_color * (exp(-r2 * 46.0) + 0.085 * exp(-r2 * 7.0) * fall * fall), 1.0);
      return;
    }
    float crisp = exp(-r2 * 5.2);
    float disc  = smoothstep(1.0, 0.62, r2) * (0.42 + 0.20 * r2);
    fragColor = vec4(v_color * mix(crisp, disc, v_soft), 1.0);
  }`;

  /* ── Strings: every thread is a damped string between its two ends ──
     One texel per thread vertex. The pointer drags what it touches; let go, it rings.
     Silk hardly stretches, so a string gives way sideways and barely moves along its own length. */
  const RING_FRAG = `#version 300 es
  precision highp float;
  ${LENS_GLSL}
  ${WEAVE_GLSL}
  uniform highp sampler2D u_speed;
  uniform highp sampler2D u_attr;
  uniform float u_dt;
  uniform float u_tension;
  const float ALONG = 0.06;  // share of a push along the string that still moves it
  uniform vec4  u_hand;      // pointer path during this step: from.xy, to.xy
  uniform vec4  u_grip;      // pointer velocity.xy, presence, radius
  uniform vec4  u_tap;       // where, strength, radius
  layout(location = 0) out vec4 o_ring;
  layout(location = 1) out vec4 o_speed;

  void main() {
    ivec2 tc = ivec2(gl_FragCoord.xy);
    int n = u_samples - 1;
    vec4 c = texelFetch(u_curve, tc, 0);
    vec4 move = texelFetch(u_attr, ivec2(1, tc.y), 0);
    vec4 d = texelFetch(u_ring, tc, 0);
    vec3 v = texelFetch(u_speed, tc, 0).xyz;
    vec4 l = texelFetch(u_ring, ivec2(max(tc.x - 1, 0), tc.y), 0);
    vec4 r = texelFetch(u_ring, ivec2(min(tc.x + 1, n), tc.y), 0);

    vec4 extra, near;
    vec3 w = threadRest(c.xyz, c.w, move, extra);
    vec4 cl = texelFetch(u_curve, ivec2(max(tc.x - 1, 0), tc.y), 0);
    vec4 cr = texelFetch(u_curve, ivec2(min(tc.x + 1, n), tc.y), 0);
    vec3 wl = threadRest(cl.xyz, cl.w, move, near), wr = threadRest(cr.xyz, cr.w, move, near);
    vec3 run = normalize(wr - wl + vec3(1e-7));
    float wound = extra.x;
    // The awn runs away from the lens, so its swing is measured as it looks on screen: the same size
    // all the way out, and across the drawn line
    if (move.w > 2.5) {
      vec3 vl = toView(wl), vr = toView(wr);
      float deep = max(toView(w).z, 0.5);
      l.xyz *= deep / max(vl.z, 0.5);
      r.xyz *= deep / max(vr.z, 0.5);
      if (wound < 0.5) {
        vec2 drawn = vr.xy / max(vr.z, 0.5) - vl.xy / max(vl.z, 0.5);
        run = normalize(u_right * drawn.x + u_up * drawn.y + vec3(1e-7));
      }
    }

    // In the mark the strings are short and tight: a small, quick swing
    v += (u_tension * (l.xyz + r.xyz - 2.0 * d.xyz) - mix(62.0, 340.0, wound) * d.xyz) * u_dt;
    v *= exp(-u_dt * mix(1.9, 2.6, wound));

    vec3 view = toView(w + d.xyz * 0.6);
    float touched = 0.0;
    float there = abs(move.w - 2.0) < 0.5 ? u_loose : 1.0;     // silk that has left the picture cannot be touched
    if (view.z > 0.3) {
      vec2 at = view.xy * u_fov / view.z + u_shift;
      vec2 seg = u_hand.zw - u_hand.xy;
      float t = clamp(dot(at - u_hand.xy, seg) / max(dot(seg, seg), 1e-8), 0.0, 1.0);
      vec2 off = at - u_hand.xy - seg * t;
      float grip = u_grip.w * mix(1.0, 1.4, wound);
      float reach = exp(-dot(off, off) / (grip * grip)) * u_grip.z * there;
      vec3 pull = u_right * u_grip.x + u_up * u_grip.y;
      pull -= run * dot(pull, run) * (1.0 - ALONG);
      float pace = min(length(pull) * 1.6, 1.0);
      pull *= view.z / u_fov;
      v += (pull * 0.85 - v) * reach * pace * (1.0 - exp(-u_dt * 34.0));
      touched = reach * (0.16 + 0.84 * pace);

      vec2 from = at - u_tap.xy;
      float hit = exp(-dot(from, from) / (u_tap.w * u_tap.w)) * u_tap.z * there;
      // The threads of the mark lie side by side: push them apart gradually or they swing through each other
      vec2 away = from / max(length(from), mix(1e-5, 0.075, wound));
      vec3 kick = u_right * away.x + u_up * away.y;
      kick -= run * dot(kick, run) * (1.0 - ALONG);
      v += kick * hit * view.z / u_fov;
      touched = max(touched, min(hit, 1.0));
    }
    vec3 x = d.xyz + v * u_dt;
    x -= run * dot(x, run) * (1.0 - exp(-u_dt * 24.0));
    // The nearer its tied end, the less a string can swing
    float taut = sin(3.14159 * c.w);
    float most = mix(move.w > 2.5 ? 0.07 * taut : 0.13, 0.026 * taut, wound) * max(view.z, 0.5) / u_fov;
    float far = length(x);
    if (far > most) {
      vec3 out1 = x / far;
      x = out1 * most;
      v -= out1 * max(dot(v, out1), 0.0);
    }

    float heat = mix(d.w, max(l.w, r.w), 0.16) * exp(-u_dt * 1.7);
    heat = max(heat, touched);
    // Threads are tied to the stars; loose silk hangs from both its ends. Open threads have a free end until
    // they join the mark, where the threads that share a lane have to swing as one
    bool tied = tc.x == 0 || (tc.x == n && (abs(move.w - 1.0) > 0.5 || wound > 0.5));
    o_ring = tied ? vec4(0.0, 0.0, 0.0, heat) : vec4(x, heat);
    o_speed = tied ? vec4(0.0) : vec4(v, 0.0);
  }`;

  /* ── Star bodies: a glowing core wound in silk thread ── */
  const STAR_VERT = `#version 300 es
  precision highp float;
  ${LENS_GLSL}
  uniform vec3  u_center;
  uniform float u_radius;
  uniform float u_reach;
  out vec2 v_px;
  flat out float v_R;
  flat out float v_coc;
  void main() {
    vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
    vec3 v = toView(u_center);
    float R = u_radius * u_fov / max(v.z, 0.2) * min(u_res.x, u_res.y);
    float coc = cocPx(v.z);
    float ext = R * u_reach + coc * 1.2 + 4.0;
    vec4 clip = toClip(v);
    clip.xy += q * ext / (0.5 * u_res) * v.z;
    gl_Position = v.z > 0.3 ? clip : vec4(2.0, 2.0, 2.0, 1.0);
    v_px = q * ext;
    v_R = R;
    v_coc = coc;
  }`;

  // Axis and half width of each skein: golden-angle steps, so no two run alongside each other
  const SKEINS = Array.from({ length: 18 }, (_, k) => {
    const y = 1 - (k + 0.5) / 9, a = k * 2.39996 * 7 + 0.4, r = Math.sqrt(1 - y * y);
    return [r * Math.cos(a), y, r * Math.sin(a), 0.20 + 0.09 * ((k * 0.618) % 1)];
  });

  const STAR_FRAG = `#version 300 es
  precision highp float;
  in vec2 v_px;
  flat in float v_R;
  flat in float v_coc;
  uniform vec3  u_silk;      // colour of the silk
  uniform vec3  u_core;      // light burning underneath it
  uniform vec3  u_halo;
  uniform vec3  u_other;     // direction to the companion
  uniform vec3  u_otherCol;  // and the light it throws across
  uniform float u_power;
  uniform float u_time;
  uniform float u_reach;
  uniform float u_turn;
  uniform float u_unwind;    // extra turns while the thread is being drawn off
  uniform vec3  u_right;
  uniform vec3  u_up;
  uniform vec3  u_fwd;
  out vec4 fragColor;

  const int   WRAPS = ${SKEINS.length};       // skeins of silk, each wound around its own great circle
  const vec4  SKEIN[WRAPS] = vec4[WRAPS](${SKEINS.map((k) => `vec4(${k.map((v) => v.toFixed(5)).join(', ')})`).join(', ')});
  const float STRANDS = 9.0;    // threads side by side in a skein

  float hash1(float n) { return fract(sin(n * 12.9898) * 43758.5453); }

  void main() {
    float r = length(v_px);
    float e = max(v_coc, 0.9);
    float body = 1.0 - smoothstep(v_R - e, v_R + e, r);
    float past = max(r / v_R - 1.0, 0.0);
    float corona = (exp(-past * 7.0) * 0.55 + exp(-past * 1.3) * 0.070) * smoothstep(u_reach - 1.0, 0.0, past);
    vec3 col = vec3(0.0);

    if (body > 0.001) {
      float d = min(r / v_R, 0.999);
      float ndv = sqrt(1.0 - d * d);
      vec3 toEye = -u_fwd;
      vec3 n = normalize(v_px.x / v_R * u_right + v_px.y / v_R * u_up + ndv * toEye);

      float spun = (u_time * 0.035 + u_unwind) * u_turn + u_turn;
      float ca = cos(spun), sa = sin(spun);
      mat3 spin = mat3(ca, 0.0, sa, 0.0, 1.0, 0.0, -sa, 0.0, ca);
      vec3 q = spin * n;

      // One light, high on the viewer's left: a day side of satin, a night side lit from within
      vec3 key = normalize(toEye * 0.16 + u_up * 0.66 - u_right * 0.72);
      vec3 h = normalize(key + toEye);
      float day = smoothstep(-0.28, 0.72, dot(n, key));
      float facing = smoothstep(-0.10, 1.0, dot(n, u_other));
      float rim = pow(1.0 - ndv, 3.0);
      float stir = 0.5 + 0.5 * sin(dot(n, vec3(4.1, 2.3, 3.7)) + u_time * 0.21) * sin(dot(n, vec3(-2.9, 5.3, 1.9)) - u_time * 0.16);
      float inFocus = smoothstep(v_R * 0.34, v_R * 0.03, v_coc);
      mat3 back = transpose(spin);

      // From the last skein wound down to the first, until nothing below can be seen
      vec3 silk = vec3(0.0);
      float left = 1.0, shade = 1.0;
      for (int k = 0; k < WRAPS; k++) {
        float fk = float(k);
        vec3 ax = SKEIN[k].xyz;
        float wide = SKEIN[k].w;
        float lat = dot(q, ax);
        if (abs(lat) > wide) {
          shade *= mix(0.88, 1.0, smoothstep(0.0, 0.07, abs(lat) - wide * 0.86));
          continue;
        }
        vec3 ref = normalize(cross(ax, vec3(0.31, 0.92, 0.23)));
        float along = atan(dot(q, cross(ax, ref)), dot(q, ref));
        // Threads wander a little, so no two lie perfectly parallel
        float x = lat / wide + 0.035 * sin(along * 4.0 + fk) + 0.020 * sin(along * 9.0 + fk * 2.3);
        float lane = (x * 0.5 + 0.5) * STRANDS;
        float thread = floor(lane), mid = abs((thread + 0.5) / STRANDS * 2.0 - 1.0);
        float across = fract(lane) * 2.0 - 1.0;
        float px = v_R * 2.0 * wide / STRANDS * mix(0.40, 1.0, ndv);
        float fine = smoothstep(1.0, 2.8, px) * inFocus;
        float soft = clamp(2.2 / px, 0.12, 0.9);
        float pick = hash1(thread * 1.7 + fk * 17.0);

        // The middle of a skein is closed; towards its edges threads stray and the layer below shows
        float strays = step(pick, 1.15 - smoothstep(0.35, 1.0, mid));
        float body1 = 1.0 - smoothstep(0.86 - soft, 0.86 + soft * 0.3, abs(across));
        float cover = mix(1.0 - smoothstep(0.45, 1.0, abs(x)),
                          strays * mix(body1, 1.0, 1.0 - smoothstep(0.30, 0.55, mid)), fine);

        vec3 side = back * normalize(ax - q * lat);
        vec3 tang = back * normalize(cross(ax, q));
        // Each thread is round; the skein as a whole is slightly domed
        vec3 bump = normalize(n + side * (x * 0.16 * inFocus + across * 0.55 * fine));
        float ta = dot(normalize(tang - bump * dot(tang, bump)), h);
        float sheen = max(1.0 - ta * ta, 0.0);
        // Silk shines across its fibres: every skein catches the light along a different line
        float satin = mix(0.34, 0.12 + 0.88 * pow(sheen, 5.0), 0.72 * inFocus) * day;
        float glint = mix(0.05, pow(sheen, 40.0), inFocus) * day * day;
        float dye = mix(1.0, 0.76 + 0.46 * pick, max(fine, 0.4 * inFocus));

        vec3 c = u_silk * dye * (0.004 + 0.42 * max(dot(bump, key), 0.0) * day + 0.50 * satin);
        c += mix(u_silk, vec3(1.0), 0.6) * glint * 0.60 * dye;
        c *= 1.0 - 0.38 * fine * across * across * across * across;
        // Light from inside escapes between the threads as hairlines
        float slit = mix(0.15, smoothstep(0.80 - soft, 1.0, abs(across)), fine) * (0.35 + 0.85 * pick);
        c += u_core * (0.005 + 0.012 * stir + slit * (0.07 + 0.26 * stir)) * (0.30 + 0.70 * ndv);

        silk += c * mix(1.0, shade, inFocus) * cover * left;
        left *= 1.0 - cover;
        shade *= 1.0 - 0.16 * cover;
        if (left < 0.03) break;
      }
      silk += (u_silk * 0.16 * day + u_core * 0.10 * ndv) * left;
      silk += u_otherCol * facing * facing * (0.14 + 0.50 * day);
      col = silk + u_halo * rim * (0.40 + 1.9 * day);
      float spread = v_R / (v_R + v_coc * 0.55);
      col *= body * spread * spread;
    }
    // The glow belongs to the air around the star, not to its surface
    fragColor = vec4((col + u_halo * corona * (1.0 - 0.96 * body)) * u_power, 1.0);
  }`;

  /* ── Sky: night gradient + starlight haze (half resolution) ── */
  const SKY_FRAG = `#version 300 es
  precision highp float;
  ${LENS_GLSL}
  uniform vec3  u_posA;
  uniform vec3  u_posB;
  uniform vec3  u_haze;
  uniform vec3  u_glow;      // star A, star B, the finished mark
  uniform float u_scale;
  in vec2 v_uv;
  out vec4 fragColor;

  float halo(vec3 rd, vec3 p, float width) {
    vec3 oc = p - u_ro;
    float t = max(dot(oc, rd), 0.0);
    float d2 = (dot(oc, oc) - t * t) / (width * width);
    return 1.0 / (1.0 + d2 * d2 * 0.35 + d2);
  }

  void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y) - u_shift;
    vec3 rd = normalize(u_fwd * u_fov + uv.x * u_right + uv.y * u_up);
    vec3 col = vec3(0.0021, 0.0017, 0.0042);
    float w = max(u_scale, 0.08);
    float a = halo(rd, u_posA, 1.5 * w), b = halo(rd, u_posB, 1.15 * w);
    float mid = halo(rd, 0.5 * (u_posA + u_posB), 5.6);
    col += u_haze * mid;
    col += vec3(0.016, 0.012, 0.014) * a * u_glow.x;
    col += vec3(0.017, 0.005, 0.010) * b * u_glow.y;
    col += vec3(0.0120, 0.0062, 0.0125) * halo(rd, vec3(0.0), 3.8) * u_glow.z;
    fragColor = vec4(col, 1.0);
  }`;

  const BRIGHT_FRAG = `#version 300 es
  precision mediump float;
  uniform sampler2D u_nebula;
  uniform sampler2D u_scene;
  uniform vec2 u_texel;
  in vec2 v_uv;
  out vec4 fragColor;
  void main() {
    // 1 tap half-res sky + 4 bilinear taps covering 4x4 full-res pixels
    vec3 c = texture(u_nebula, v_uv).rgb;
    c += (texture(u_scene, v_uv + vec2(-1.0, -1.0) * u_texel).rgb
        + texture(u_scene, v_uv + vec2( 1.0, -1.0) * u_texel).rgb
        + texture(u_scene, v_uv + vec2(-1.0,  1.0) * u_texel).rgb
        + texture(u_scene, v_uv + vec2( 1.0,  1.0) * u_texel).rgb) * 0.25;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float knee = smoothstep(0.62, 2.10, lum);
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
  uniform vec2  u_veil;
  uniform vec4  u_text;      // text block: centre, half size (CSS px)
  uniform float u_textDim;
  uniform float u_fade;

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
    vec3 hdr = sc + (b1 * 0.34 + b2 * 0.30) * surgeBoost;
    hdr *= 1.0 - 0.30 * distSq;
    // Quiet the light behind text: signed left/right on wide screens, bottom on phones
    float side = u_veil.x > 0.0 ? 1.0 - uv.x : uv.x;
    float keep = (1.0 - abs(u_veil.x) * smoothstep(0.32, 0.62, side)) * (1.0 - u_veil.y * smoothstep(0.60, 0.36, uv.y));
    // ...and a soft pool of shade that follows the text block itself
    vec2 tq = abs(vec2(uv.x, 1.0 - uv.y) * u_viewport - u_text.xy) - u_text.zw;
    float td = length(max(tq, 0.0)) + min(max(tq.x, tq.y), 0.0);
    keep *= 1.0 - u_textDim * (1.0 - smoothstep(-24.0, 190.0, td));
    // Dim the light only: the night itself keeps its colour
    hdr = mix(min(hdr, vec3(0.0034, 0.0027, 0.0062)), hdr, keep);
    hdr *= u_fade;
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

  /* ── Small GL conveniences ── */
  function uniformsOf(gl, prog) {
    const out = {};
    const n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(prog, i);
      out[info.name] = { loc: gl.getUniformLocation(prog, info.name), type: info.type };
    }
    return out;
  }

  function dataTexture(gl, w, h, data) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  function cross3(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }

  // The A -> B axis rises to the right and leans away from the viewer
  const AXIS_D = norm3([0.900, 0.285, -0.330]);
  const AXIS_N = norm3([-AXIS_D[0] * AXIS_D[1], 1 - AXIS_D[1] * AXIS_D[1], -AXIS_D[2] * AXIS_D[1]]);
  const AXIS_B = cross3(AXIS_D, AXIS_N);
  const BASIS = new Float32Array([...AXIS_D, ...AXIS_N, ...AXIS_B]);

  /** The A-B frame, turned from its resting place towards the lens as the mark takes shape. */
  function frameTowards(cam, t) {
    if (t <= 0) return BASIS;
    const face = [-cam.fwd[0], -cam.fwd[1], -cam.fwd[2]];
    const mixTo = (from, to) => norm3([0, 1, 2].map((i) => from[i] + (to[i] - from[i]) * t));
    const d = mixTo(AXIS_D, cam.right);
    const nn = norm3(cross3(mixTo(AXIS_B, face), d));
    return new Float32Array([...d, ...nn, ...cross3(d, nn)]);
  }

  /** Displacement + heat and speed for every thread vertex, stepped by RING_FRAG. */
  function createStrings(gl, w, h) {
    const make = () => {
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      const tex = [0, 1].map((i) => {
        const t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, w, h);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0);
        return t;
      });
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      if (ok) {
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return { fbo, tex, w, h, ok };
    };
    const now = make(), next = make();
    return { now, next, live: now.ok && next.ok };
  }

  function toWorld(v) {
    return [
      AXIS_D[0] * v[0] + AXIS_N[0] * v[1] + AXIS_B[0] * v[2],
      AXIS_D[1] * v[0] + AXIS_N[1] * v[1] + AXIS_B[1] * v[2],
      AXIS_D[2] * v[0] + AXIS_N[2] * v[1] + AXIS_B[2] * v[2]
    ];
  }

  const FOV = 1.56;
  const TOUCH_BAR_PX = 160;   // height changes below this on touch are the browser's address bar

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

      // Journey position (0..4), driven by page scroll
      this.s = 0;
      this.targetS = 0;
      this.sSettledAt = 0;
      this.fade = 1;
      this.onJourney = null;
      this.textRect = [0, 0, 0, 0];
      this.textDim = 0;
      this.shownS = -1;
      this.weave = this.reducedMotion ? 1 : 0;

      // Bounded orbit around the scripted camera (radians; delayed return to rest)
      this.maxYawOffset = (38 * Math.PI) / 180;
      this.maxPitchOffset = (24 * Math.PI) / 180;
      this.returnDelayMs = 1200;
      this.yaw = 0;
      this.pitch = 0;
      this.targetYaw = 0;
      this.targetPitch = 0;
      this.rawDragYaw = 0;
      this.rawDragPitch = 0;
      this.velYaw = 0;
      this.velPitch = 0;
      this.dragReleaseTime = 0;
      this.dragging = false;
      this.dragMoved = 0;
      this.lastPtr = { x: 0, y: 0 };

      this.parallaxX = 0;
      this.parallaxY = 0;
      this.targetParallaxX = 0;
      this.targetParallaxY = 0;
      this.intentYaw = 0;
      this.targetIntentYaw = 0;
      this.glowA = 0;
      this.targetGlowA = 0;
      this.glowB = 0;
      this.targetGlowB = 0;
      this.surge = 0;
      this.targetSurge = 0;
      this.dive = 0;
      this.targetDive = 0;
      this.diveColor = [0.980, 0.973, 0.961];

      this.pointerCssX = window.innerWidth * 0.5;
      this.pointerCssY = window.innerHeight * 0.5;
      // Strings: where the hand was last frame, how present it is, and a pending tap
      this.cursorStrength = 0;
      this.targetCursorStrength = 0;
      this.handFrom = null;
      this.tap = null;
      this.ringUntil = 0;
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
      const mkLens = (radius) => ({
        cx: mkSpring(0), cy: mkSpring(0), hw: mkSpring(0), hh: mkSpring(0),
        press: mkSpring(0), pullX: mkSpring(0), pullY: mkSpring(0),
        tx: 0, ty: 0, thw: 0, thh: 0, tPress: 0, tPullX: 0, tPullY: 0,
        radius, alpha: 0, tAlpha: 0, initialized: false
      });
      this.glassPill = mkLens(22);
      this.glassAux = mkLens(20);
      this.glassMenu = {
        baseCx: 0, baseCy: 0, baseHw: 0, baseHh: 0,
        cx: 0, cy: 0, hw: 0, hh: 0,
        prog: mkSpring(0), tProg: 0,
        radius: 40, alpha: 0, cohesion: 0,
        onSync: null
      };

      this.simTime = 0;
      this.lastFrame = performance.now();
      this.fbos = {};
      this.contextLost = false;
      this.dprScale = (navigator.hardwareConcurrency && navigator.hardwareConcurrency <= 4) ? 0.85 : 1.0;
      this.emaFrameMs = 16.6;
      this.lastGovCheck = performance.now();
      this.cssW = 0;
      this.cssH = 0;

      if (!this.gl || !J) {
        this.gl = null;
        this.renderFallback();
        return;
      }

      const small = window.innerWidth < 768;
      this.threads = J.buildThreads(small);
      this.points = J.buildPoints(this.threads, small);

      this.bindContextEvents();
      try {
        this.initGL();
        this.resize();
      } catch (err) {
        console.error('[Spica]', err);
        this.renderFallback();
        this.gl = null;
        return;
      }
      this.bindEvents();
      requestAnimationFrame((t) => this.loop(t));
    }

    initGL() {
      const gl = this.gl;
      this.hdrFmt = selectHdrFboFormat(gl);

      const mk = (vert, frag) => {
        const prog = linkProgram(gl, vert, frag);
        return { prog, u: uniformsOf(gl, prog) };
      };
      this.progs = {
        sky:    mk(FULLSCREEN_VERT, SKY_FRAG),
        thread: mk(THREAD_VERT, THREAD_FRAG),
        point:  mk(POINT_VERT, POINT_FRAG),
        ring:   mk(FULLSCREEN_VERT, RING_FRAG),
        star:   mk(STAR_VERT, STAR_FRAG),
        bright: mk(FULLSCREEN_VERT, BRIGHT_FRAG),
        blur:   mk(FULLSCREEN_VERT, BLUR_FRAG),
        final:  mk(FULLSCREEN_VERT, FINAL_FRAG)
      };
      this.blurProg = this.progs.blur.prog;
      this.blurLoc = { tex: this.progs.blur.u.u_tex.loc, dir: this.progs.blur.u.u_dir.loc };

      this.fsVao = gl.createVertexArray();
      gl.bindVertexArray(this.fsVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      const pairVao = (data, divisor) => {
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
        gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        for (let i = 0; i < 2; i++) {
          gl.enableVertexAttribArray(i);
          gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 32, i * 16);
          gl.vertexAttribDivisor(i, divisor);
        }
        return vao;
      };
      this.threadVao = pairVao(this.threads.attr, 1);
      this.pointVao = pairVao(this.points.data, 0);
      this.emptyVao = gl.createVertexArray();
      gl.bindVertexArray(null);

      this.curveTex = dataTexture(gl, this.threads.samples, this.threads.count, this.threads.curve);
      this.attrTex = dataTexture(gl, 2, this.threads.count, this.threads.attr);
      this.strings = createStrings(gl, this.threads.samples, this.threads.count);
      this.syncGlassReadyClass();
    }

    use(name, values) {
      const gl = this.gl, p = this.progs[name];
      gl.useProgram(p.prog);
      for (const key in values) {
        const u = p.u['u_' + key], v = values[key];
        if (!u) continue;
        switch (u.type) {
          case gl.FLOAT:      gl.uniform1f(u.loc, v); break;
          case gl.FLOAT_VEC2: gl.uniform2f(u.loc, v[0], v[1]); break;
          case gl.FLOAT_VEC3: gl.uniform3f(u.loc, v[0], v[1], v[2]); break;
          case gl.FLOAT_VEC4: gl.uniform4f(u.loc, v[0], v[1], v[2], v[3]); break;
          case gl.FLOAT_MAT3: gl.uniformMatrix3fv(u.loc, false, v); break;
          default:            gl.uniform1i(u.loc, v);
        }
      }
    }

    bindTex(unit, tex) {
      const gl = this.gl;
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
    }

    target(fbo) {
      const gl = this.gl;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo ? fbo.fbo : null);
      gl.viewport(0, 0, fbo ? fbo.w : this.canvas.width, fbo ? fbo.h : this.canvas.height);
    }

    rebuildFBOs(w, h) {
      const gl = this.gl;
      Object.values(this.fbos).forEach((f) => destroyFBO(gl, f));
      const part = (k, min) => [Math.max(min, Math.floor(w * k)), Math.max(min, Math.floor(h * k))];
      const mk = ([fw, fh]) => createFBO(gl, fw, fh, this.hdrFmt);
      this.fbos = {
        nebula: mk(part(0.5, 128)),
        scene:  mk([w, h]),
        b1a:    mk(part(0.25, 64)),
        b1b:    mk(part(0.25, 64)),
        b2a:    mk(part(0.125, 48)),
        b2b:    mk(part(0.125, 48))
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
          this.contextLost = true;
          this.renderFallback();
        }
      }, false);
    }

    renderFallback() {
      this.syncGlassReadyClass(false);
      this.canvas.style.background =
        'radial-gradient(circle at 46% 56%, rgba(255, 236, 214, 0.42), rgba(196, 184, 232, 0.12) 9%, transparent 26%), ' +
        'radial-gradient(circle at 82% 34%, rgba(242, 156, 195, 0.40), rgba(242, 156, 195, 0.10) 7%, transparent 20%), ' +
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
      const w = this.canvas.clientWidth || window.innerWidth;
      const h = this.canvas.clientHeight || window.innerHeight;
      // Phones resize the viewport while the address bar slides; rebuilding buffers there would stutter
      const touch = window.matchMedia('(hover: none)').matches;
      if (touch && this.fbos.scene && w === this.cssW && Math.abs(h - this.cssH) < TOUCH_BAR_PX && !this.forceResize) return;
      this.forceResize = false;
      this.cssW = w;
      this.cssH = h;
      const baseDpr = Math.min(window.devicePixelRatio || 1, w < 768 ? 1.5 : 2.0);
      this.dpr = Math.max(0.75, +(baseDpr * this.dprScale).toFixed(2));
      const pw = Math.max(1, Math.floor(w * this.dpr));
      const ph = Math.max(1, Math.floor(h * this.dpr));
      if (this.canvas.width !== pw || this.canvas.height !== ph || !this.fbos.scene) {
        this.canvas.width = pw;
        this.canvas.height = ph;
        if (this.gl && !this.contextLost) this.rebuildFBOs(pw, ph);
      }
      this.portrait = 1 - smoothstep(0.80, 1.08, w / Math.max(h, 1));
      this.dirty = true;
    }

    setDprScale(v) {
      this.dprScale = v;
      this.forceResize = true;
      this.resize();
    }

    /** Move to journey position s (0..4). instant skips the glide, e.g. on page load. */
    setJourney(s, instant) {
      this.targetS = Math.max(0, Math.min(4, s));
      if (instant) {
        this.s = this.reducedMotion ? Math.round(this.targetS) : this.targetS;
        if (this.s > 0.3) this.weave = 1;
      }
      this.dirty = true;
    }

    /** Shade the picture behind a text block. strength follows the text's own opacity. */
    setTextShade(rect, strength) {
      this.dirty = true;
      this.textDim = rect ? strength : 0;
      if (rect) this.textRect = [rect.left + rect.width / 2, rect.top + rect.height / 2, rect.width / 2, rect.height / 2];
    }

    /** False when there is no WebGL2 picture and the page has to present itself. */
    isRendering() {
      return !!this.gl && !this.contextLost;
    }

    camera() {
      const pose = J.poseAt(this.s, this.portrait);
      const look = toWorld(pose.look);
      const eye = toWorld(pose.eye);
      const idle = this.reducedMotion ? 0 : 1;
      const diveT = this.dive * this.dive * (3 - 2 * this.dive);

      // Orbit offsets ride on the scripted pose; close-up scenes allow less
      let ox = eye[0] - look[0], oy = eye[1] - look[1], oz = eye[2] - look[2];
      let dist = Math.hypot(ox, oy, oz) || 1;
      const yaw = Math.atan2(ox, oz) + pose.orbit * (
        this.yaw - this.parallaxX * 0.040 + this.intentYaw + idle * Math.sin(this.simTime * 0.13) * 0.030);
      const pitch = Math.max(-1.35, Math.min(1.35, Math.asin(oy / dist) + pose.orbit * (
        this.pitch + this.parallaxY * 0.026 + idle * Math.sin(this.simTime * 0.17 + 0.6) * 0.016)));
      dist *= 1 - 0.55 * diveT;
      const ro = [
        look[0] + dist * Math.cos(pitch) * Math.sin(yaw),
        look[1] + dist * Math.sin(pitch),
        look[2] + dist * Math.cos(pitch) * Math.cos(yaw)
      ];
      const fwd = norm3([look[0] - ro[0], look[1] - ro[1], look[2] - ro[2]]);
      const r0 = norm3(cross3(fwd, [0, 1, 0]));
      const u0 = cross3(r0, fwd);
      const cr = Math.cos(pose.roll), sr = Math.sin(pose.roll);
      const right = [0, 1, 2].map((i) => r0[i] * cr + u0[i] * sr);
      const up = [0, 1, 2].map((i) => u0[i] * cr - r0[i] * sr);

      const m = Math.min(this.cssW, this.cssH);
      const keep = 1 - diveT;
      return {
        pose, ro, fwd, right, up,
        shift: [pose.shift[0] * this.cssW / m * keep, pose.shift[1] * this.cssH / m * keep]
      };
    }

    /** A CSS pixel in the lens units the shaders use (fractions of the short side). */
    lensUnits(x, y) {
      const m = Math.min(this.cssW, this.cssH);
      return [(x - 0.5 * this.cssW) / m, (0.5 * this.cssH - y) / m];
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

      window.addEventListener('pointermove', (e) => {
        this.pointerCssX = e.clientX;
        this.pointerCssY = e.clientY;
        this.dirty = true;

        if (this.dragging) {
          const dx = e.clientX - this.lastPtr.x;
          const dy = e.clientY - this.lastPtr.y;
          this.lastPtr = { x: e.clientX, y: e.clientY };
          this.dragMoved += Math.hypot(dx, dy);
          const dYaw = -dx * 0.0046;
          const dPitch = dy * 0.0042;
          this.rawDragYaw += dYaw;
          this.rawDragPitch += dPitch;
          this.velYaw = this.velYaw * 0.55 + dYaw * 0.45;
          this.velPitch = this.velPitch * 0.55 + dPitch * 0.45;
          this.targetYaw = rubberBand(this.rawDragYaw, this.maxYawOffset, 0.14);
          this.targetPitch = rubberBand(this.rawDragPitch, this.maxPitchOffset, 0.11);
          this.targetCursorStrength = 0;
          return;
        }
        if (e.pointerType === 'touch' || this.reducedMotion) return;

        this.targetParallaxX = (e.clientX / window.innerWidth) * 2 - 1;
        this.targetParallaxY = (e.clientY / window.innerHeight) * 2 - 1;
        this.targetCursorStrength = this.paused || e.target.closest('[data-ui-interactive]') ? 0 : 1;
      }, { passive: true });

      document.documentElement.addEventListener('pointerleave', () => {
        this.targetCursorStrength = 0;
        this.dirty = true;
      }, { passive: true });

      window.addEventListener('pointerdown', (e) => {
        if (e.button !== 0 || !e.isPrimary) return;
        if (e.target.closest('[data-ui-interactive]')) return;
        this.dragging = true;
        this.dirty = true;
        this.dragMoved = 0;
        this.velYaw = 0;
        this.velPitch = 0;
        this.rawDragYaw = this.targetYaw;
        this.rawDragPitch = this.targetPitch;
        this.lastPtr = { x: e.clientX, y: e.clientY };
        document.body.classList.add('is-dragging');
      });

      const endDrag = (e) => {
        if (!this.dragging) return;
        this.dragging = false;
        this.dirty = true;
        this.dragReleaseTime = performance.now();
        document.body.classList.remove('is-dragging');
        const clamp = (v, lim) => Math.max(-lim, Math.min(lim, v));
        this.targetYaw = clamp(this.targetYaw, this.maxYawOffset);
        this.targetPitch = clamp(this.targetPitch, this.maxPitchOffset);
        if (e.type === 'pointerup' && this.dragMoved < 6 && !this.paused && !this.reducedMotion) {
          this.tap = this.lensUnits(e.clientX, e.clientY);
        }
      };
      window.addEventListener('pointerup', endDrag);
      window.addEventListener('pointercancel', endDrag);   // the browser took over for scrolling
    }

    resetOrbit() {
      this.velYaw = 0;
      this.velPitch = 0;
      this.rawDragYaw = 0;
      this.rawDragPitch = 0;
      this.targetYaw = 0;
      this.targetPitch = 0;
      this.dirty = true;
    }

    togglePause() {
      this.paused = !this.paused;
      this.dirty = true;
      return this.paused;
    }

    /** Hovering a destination lights the star it belongs to. */
    setDestinationIntent(dest) {
      this.dirty = true;
      this.targetGlowA = dest === 'writing' ? 1 : dest === 'about' ? 0.5 : 0;
      this.targetGlowB = dest === 'projects' ? 1 : dest === 'about' ? 0.5 : 0;
      this.targetIntentYaw = dest === 'writing' ? -0.05 : dest === 'projects' ? 0.05 : 0;
      this.targetSurge = dest ? 0.2 : 0;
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
        this.governResolution(now, rawMs);
      }

      if (!this.dragging) {
        if (Math.abs(this.velYaw) > 0.0001 || Math.abs(this.velPitch) > 0.0001) {
          const k = dt * 60, decay = Math.exp(-dt * 7.5);
          this.targetYaw = Math.max(-this.maxYawOffset, Math.min(this.maxYawOffset, this.targetYaw + this.velYaw * k));
          this.targetPitch = Math.max(-this.maxPitchOffset, Math.min(this.maxPitchOffset, this.targetPitch + this.velPitch * k));
          this.velYaw *= decay;
          this.velPitch *= decay;
        }
        const since = now - this.dragReleaseTime - this.returnDelayMs;
        if (since > 0) {
          const back = 1 - Math.exp(-dt * 1.45 * Math.min(1, since / 500));
          this.targetYaw -= this.targetYaw * back;
          this.targetPitch -= this.targetPitch * back;
        }
      }

      let moving = 0;
      const approach = (key, targetKey, rate) => {
        const d = this[targetKey] - this[key];
        this[key] += d * (1 - Math.exp(-dt * rate));
        moving += Math.abs(d);
      };
      approach('yaw', 'targetYaw', this.dragging ? 11.5 : 5.2);
      approach('pitch', 'targetPitch', this.dragging ? 11.5 : 5.2);
      approach('parallaxX', 'targetParallaxX', 2.8);
      approach('parallaxY', 'targetParallaxY', 2.8);
      approach('intentYaw', 'targetIntentYaw', 4.0);
      approach('glowA', 'targetGlowA', 5.0);
      approach('glowB', 'targetGlowB', 5.0);
      approach('surge', 'targetSurge', 5.0);
      approach('dive', 'targetDive', 6.5);
      approach('cursorStrength', 'targetCursorStrength', 5.0);

      if (this.reducedMotion) {
        // No flight: dip to black and cut to the next composed frame
        const next = Math.round(this.targetS);
        const want = next === this.s ? 1 : 0;
        this.fade += (want - this.fade) * (1 - Math.exp(-dt * 13));
        if (!want && this.fade < 0.04) this.s = next;
        moving += Math.abs(want - this.fade) > 0.004 ? 1 : 0;
      } else {
        approach('s', 'targetS', 6.2);
        if (Math.abs(this.targetS - this.s) > 0.004) this.sSettledAt = now;
      }

      if (this.onJourney && Math.abs(this.shownS - this.s) > 0.0015) {
        this.shownS = this.s;
        this.onJourney(this.s);
      }

      if (this.weave < 1 && !this.paused) {
        this.weave = Math.min(1, this.weave + dt * (0.24 + 0.55 * (1 - this.weave)));
        moving += 1;
      }
      moving += this.stepGlassSprings(dt);

      // Nothing on screen would change: leave the GPU alone
      if (!animating && !this.dragging && !this.dirty && moving < 0.0006) return;
      this.dirty = false;
      this.render(animating ? dt : 0, now);
    }

    /** Advance the strings by one frame. Runs only while a hand is near or something still rings. */
    stepStrings(dt, now, uniforms) {
      const gl = this.gl, st = this.strings;
      const at = this.lensUnits(this.pointerCssX, this.pointerCssY);
      const from = this.handFrom || at;
      this.handFrom = at;
      if (!st.live || dt <= 0) return;
      if (this.tap || this.cursorStrength > 0.02) this.ringUntil = now + 5000;
      if (now > this.ringUntil) return;

      const steps = Math.max(1, Math.min(4, Math.round(dt * 120)));
      const h = Math.min(dt / steps, 1 / 100);
      const cap = (v) => Math.max(-5, Math.min(5, v));
      const vel = [cap((at[0] - from[0]) / dt), cap((at[1] - from[1]) / dt)];
      // Waves cross a thread in the same time however finely it is sampled
      const pace = 0.72 * this.threads.samples;
      gl.disable(gl.BLEND);
      gl.bindVertexArray(this.fsVao);
      this.bindTex(1, this.attrTex);
      this.bindTex(0, this.curveTex);
      for (let i = 0; i < steps; i++) {
        const a = i / steps, b = (i + 1) / steps;
        const path = (k) => [from[0] + (at[0] - from[0]) * k, from[1] + (at[1] - from[1]) * k];
        this.target(st.next);
        this.bindTex(4, st.now.tex[1]);
        this.bindTex(3, st.now.tex[0]);
        this.use('ring', {
          ...uniforms, attr: 1, ring: 3, speed: 4, dt: h, tension: pace * pace,
          hand: [...path(a), ...path(b)],
          grip: [vel[0], vel[1], this.cursorStrength, 0.040],
          tap: this.tap && i === 0 ? [this.tap[0], this.tap[1], 0.85 - 0.45 * uniforms.gather, 0.11] : [0, 0, 0, 1]
        });
        this.drawFS();
        [st.now, st.next] = [st.next, st.now];
      }
      this.tap = null;
    }

    governResolution(now, rawMs) {
      if (rawMs <= 0 || rawMs >= 200) return;
      this.emaFrameMs = this.emaFrameMs * 0.92 + rawMs * 0.08;
      // Reallocating buffers mid-scroll would drop frames exactly when they matter
      if (now - this.lastGovCheck < 1000 || now - this.sSettledAt < 500 || this.dragging) return;
      this.lastGovCheck = now;
      if (this.emaFrameMs > 25 && this.dprScale > 0.6) {
        this.dprScaleCap = this.dprScale - 0.05;
        this.setDprScale(Math.max(0.6, +(this.dprScale - 0.15).toFixed(2)));
      } else if (this.emaFrameMs < 17.6 && this.dprScale < Math.min(1, this.dprScaleCap || 1)) {
        this.setDprScale(Math.min(1, +(this.dprScale + 0.1).toFixed(2)));
      }
    }

    render(dt, now) {
      const gl = this.gl;
      const { nebula, scene, b1a, b1b, b2a, b2b } = this.fbos;
      if (!scene) return;

      const cam = this.camera();
      this.lastCam = cam;
      const { pose } = cam;

      // At the end the two balls of silk unwind, and their threads weave one star facing the lens
      const gather = pose.gather;
      const turned = smoothstep(0.05, 0.95, gather);
      const basis = frameTowards(cam, turned);
      const scale = 1 + (0.66 + 0.10 * this.portrait - 1) * turned;
      const onAxis = (d) => [basis[0] * d, basis[1] * d, basis[2] * d];
      const posA = onAxis(J.STAR_A[0] * scale);
      const posB = onAxis(J.STAR_B[0] * scale);
      const silkLeft = Math.sqrt(1 - smoothstep(0.12, 0.86, gather));
      const radA = J.RADIUS_A * silkLeft, radB = J.RADIUS_B * silkLeft;
      const breathe = this.reducedMotion ? 0 : Math.sin(this.simTime * 0.55);

      const lens = {
        ro: cam.ro, right: cam.right, up: cam.up, fwd: cam.fwd,
        fov: FOV, shift: cam.shift, focus: pose.focus, aper: pose.aper, dpr: this.dpr
      };
      const lit = Math.min(1, this.weave * 1.6);
      const { perRibbon } = this.threads;
      const weave = {
        edgeLo: [0, 1, 2, 3].map((k) => k * perRibbon), edgeHi: [1, 2, 3, 4].map((k) => k * perRibbon - 1),
        curve: 0, attr: 1, ring: 3, samples: this.threads.samples, time: this.simTime,
        basis, home: BASIS, scale, gather, posA, posB, rad: [radA, radB], weave: this.weave,
        // Gone before the camera backs out past it, so it never drifts through the ending
        loose: 1 - smoothstep(0.01, 0.12, gather)
      };

      // ── 0. Strings ──
      this.stepStrings(dt, now, { ...lens, ...weave });

      // ── 1. Sky ──
      gl.disable(gl.BLEND);
      this.target(nebula);
      this.use('sky', {
        ...lens, res: [nebula.w, nebula.h], posA, posB, haze: pose.haze, scale,
        glow: [
          lit * silkLeft * (1 + 0.10 * breathe + 0.9 * this.glowA),
          lit * silkLeft * (1 - 0.10 * breathe + 0.9 * this.glowB),
          turned * (1 + 0.08 * breathe)
        ]
      });
      this.drawFS();

      // ── 2. Scene (additive light) ──
      this.target(scene);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      const res = [scene.w, scene.h];
      this.bindTex(3, this.strings.now.tex[0]);
      this.bindTex(1, this.attrTex);
      this.bindTex(0, this.curveTex);

      this.use('thread', { ...lens, ...weave, res });
      gl.bindVertexArray(this.threadVao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, this.threads.samples * 2, this.threads.count);

      this.use('point', { ...lens, ...weave, res, farGlow: pose.stars });
      gl.bindVertexArray(this.pointVao);
      gl.drawArrays(gl.POINTS, 0, this.points.count);

      gl.bindVertexArray(this.emptyVao);
      const toB = [basis[0], basis[1], basis[2]], toA = [-basis[0], -basis[1], -basis[2]];
      const star = (look) => {
        if (look.radius < 0.02) return;
        this.use('star', { ...lens, res, time: this.simTime, reach: 4.2, unwind: gather * 5, ...look });
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      };
      star({
        center: posA, radius: radA, turn: 0.4, power: lit * (1 + 0.05 * breathe + 0.45 * this.glowA),
        silk: [0.98, 0.80, 0.61], core: [1.45, 0.86, 0.50], halo: [0.20, 0.13, 0.12],
        other: toB, otherCol: [0.30, 0.055, 0.125]
      });
      star({
        center: posB, radius: radB, turn: 2.1, power: lit * (1 - 0.05 * breathe + 0.45 * this.glowB),
        silk: [1.00, 0.33, 0.49], core: [1.70, 0.56, 0.78], halo: [0.27, 0.045, 0.105],
        other: toA, otherCol: [0.26, 0.19, 0.14]
      });
      gl.disable(gl.BLEND);

      // ── 3. Bloom ──
      this.target(b1a);
      this.bindTex(1, scene.tex);
      this.bindTex(0, nebula.tex);
      this.use('bright', { nebula: 0, scene: 1, texel: [1 / scene.w, 1 / scene.h] });
      this.drawFS();
      this.blurPass(b1a, b1b, b1a, 1.35, 1.35);
      this.blurPass(b1a, b2b, b2a, 1.75, 1.75);
      this.blurPass(b2a, b2b, b2a, 1.75, 1.75);

      // ── 4. Final composite ──
      this.target(null);
      this.bindTex(3, b2a.tex);
      this.bindTex(2, b1a.tex);
      this.bindTex(1, scene.tex);
      this.bindTex(0, nebula.tex);
      const gp = this.glassPill, gm = this.glassMenu, ga = this.glassAux;
      const squish = this.motion.pressSquish;
      const stretch = Math.max(-0.09, Math.min(0.09, Math.abs(gp.cx.v) * 0.00009));
      const pPress = 1 - squish * gp.press.x;
      const aPress = 1 - squish * ga.press.x;
      this.use('final', {
        nebula: 0, scene: 1, bloom1: 2, bloom2: 3,
        dive: this.dive, diveCol: this.diveColor, surge: this.surge,
        veil: [pose.veil * 0.7, pose.veilBottom * 0.7], fade: this.fade,
        text: this.textRect, textDim: this.textDim * 0.90,
        viewport: [this.cssW, this.cssH], pointer: [this.pointerCssX, this.pointerCssY],
        pill: [gp.cx.x + gp.pullX.x, gp.cy.x + gp.pullY.x,
          Math.max(1, gp.hw.x * (1 + stretch) * pPress), Math.max(1, gp.hh.x * (1 - stretch * 0.55) * pPress)],
        pillMeta: [gp.radius, gp.alpha, gp.press.x, stretch],
        menu: [gm.cx, gm.cy, Math.max(1, gm.hw), Math.max(1, gm.hh)],
        menuMeta: [gm.radius, gm.alpha, gm.cohesion, 0],
        aux: [ga.cx.x + ga.pullX.x, ga.cy.x + ga.pullY.x, Math.max(1, ga.hw.x * aPress), Math.max(1, ga.hh.x * aPress)],
        auxMeta: [ga.radius, ga.alpha, ga.press.x, 0]
      });
      this.drawFS();
    }
  }

  window.SpicaCosmosEngine = SpicaCosmosEngine;
})();
