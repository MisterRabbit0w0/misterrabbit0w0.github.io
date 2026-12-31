/*! Spica theme · © 2026 Cedric / 织星 · https://github.com/misterrabbit0w0/misterrabbit0w0.github.io · MIT */
/**
 * Spica Journey — geometry and camera path for the landing page (pure functions, no DOM / no GL)
 *
 * The scene is one woven object: light threads run from the primary star (A) to its
 * sakura companion (B) along the field lines of two opposite charges. Half of the ribbons
 * twist clockwise and half counter-clockwise, so the ribbons cross like warp and weft.
 *
 * One more thread leaves B for Arista, the distant third star: the awn on the ear of wheat.
 *
 * Coordinates are (d, n, b): d runs along the A -> B axis, n points up, b points to the viewer.
 * Scroll drives one continuous camera move through keyed poses:
 *   0 opening   1 writing (star A)   2 inside the weave   3 projects (star B)   4 the mark
 */
(function (root, factory) {
  var api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.SpicaJourney = api;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var HALF = 3.0;          // half the A-B separation
  var RADIUS_A = 0.46;
  var RADIUS_B = 0.30;
  var STAR_A = [-HALF, 0, 0];
  var STAR_B = [HALF, 0, 0];
  // Third star of the system (Waisberg & Katz 2026, doi:10.3847/2515-5172/aea83b), to scale: the close pair
  // are 28.2 solar radii = 0.131 au apart, Arista is seen 8.9 au out, 68 times as far. Its orbit is not
  // known yet, so the direction is ours: clear of the text in every scene
  var ARISTA = [0.240, 0.005, -0.9708].map(function (v) { return v * 2 * HALF * 8.9 / 0.131; });
  var SCENES = ['opening', 'writing', 'weave', 'projects', 'closing'];

  /* ── Camera keys ──
     eye / look in (d, n, b); shift = subject offset as a fraction of the viewport;
     focus = focal distance; aper = lens aperture; veil = darkening behind text
     (+ left, - right); gather = how far the threads have woven themselves into the mark */
  var KEYS = [
    { s: 0.0, eye: [1.6, 1.5, 15.2],  look: [0.2, 0, 0],    shift: [0.155, 0.045],  focus: 14.6, aper: 0.205, roll: 0.00,  veil: 0.62,  gather: 0, orbit: 1.0,  haze: [0.0040, 0.0026, 0.0092], stars: 0.75 },
    { s: 0.5, eye: [-3.6, 2.9, 10.0], look: [-1.8, 0, 0],   shift: [-0.040, 0.030], focus: 9.6,  aper: 0.160, roll: 0.05,  veil: 0.10,  gather: 0, orbit: 0.6,  haze: [0.0036, 0.0024, 0.0080], stars: 0.70 },
    { s: 1.0, eye: [-6.9, 2.9, 3.6],  look: [-3.0, 0, 0],   shift: [-0.205, -0.02], focus: 5.6,  aper: 0.165, roll: 0.04,  veil: -0.72, gather: 0, orbit: 0.45, haze: [0.0026, 0.0017, 0.0050], stars: 0.70 },
    { s: 1.5, eye: [-4.3, 1.9, 2.0],  look: [-0.6, 0, 0],   shift: [-0.060, 0.000], focus: 3.4,  aper: 0.150, roll: -0.10, veil: -0.08, gather: 0, orbit: 0.25, haze: [0.0028, 0.0016, 0.0056], stars: 0.55 },
    { s: 2.0, eye: [-1.2, 0.50, 0.55], look: [3.0, 0, 0],   shift: [0.000, 0.020],  focus: 4.2,  aper: 0.120, roll: -0.26, veil: 0.00,  gather: 0, orbit: 0.20, haze: [0.0026, 0.0011, 0.0044], stars: 0.45 },
    { s: 2.5, eye: [2.3, 1.8, 2.7],   look: [3.0, 0, 0],    shift: [0.090, 0.010],  focus: 2.9,  aper: 0.130, roll: -0.08, veil: 0.10,  gather: 0, orbit: 0.25, haze: [0.0036, 0.0014, 0.0052], stars: 0.55 },
    { s: 3.0, eye: [7.0, 3.25, 1.5],  look: [3.0, 0, 0],    shift: [0.205, -0.045], focus: 5.6,  aper: 0.165, roll: -0.03, veil: 0.72,  gather: 0, orbit: 0.45, haze: [0.0030, 0.0016, 0.0052], stars: 0.70 },
    { s: 3.5, eye: [2.4, 1.8, 15.0],  look: [0.6, 0, 0],    shift: [0.000, 0.020],  focus: 21.0, aper: 0.105, roll: 0.00,  veil: 0.10,  gather: 0.45, orbit: 0.5, haze: [0.0036, 0.0026, 0.0086], stars: 1.00 },
    { s: 4.0, eye: [0.0, 2.2, 25.0],  look: [0, 0, 0],      shift: [0.000, 0.085],  focus: 27.0, aper: 0.110, roll: 0.00,  veil: 0.00,  gather: 1, orbit: 0.8,  haze: [0.0030, 0.0025, 0.0086], stars: 1.60 }
  ];

  // Portrait screens put the subject above the text instead of beside it
  var PORTRAIT = {
    shiftX: [0.00, 0.00, -0.10, 0.00, 0.00, 0.00, 0.10, 0.00, 0.00],
    shiftY: [0.120, 0.120, 0.235, 0.100, 0.020, 0.100, 0.290, 0.150, 0.080],
    dist:   [1.18, 1.12, 1.10, 1.00, 1.00, 1.00, 1.10, 1.12, 1.00],
    roll:   [-0.42, -0.20, 0.04, -0.10, -0.26, -0.08, -0.03, -0.10, 0.00]
  };

  /* Monotone cubic (PCHIP) interpolation: smooth, and never overshoots a key */
  function pchip(xs, ys) {
    var n = xs.length, m = new Array(n), d = new Array(n - 1), h = new Array(n - 1), i;
    for (i = 0; i < n - 1; i++) {
      h[i] = xs[i + 1] - xs[i];
      d[i] = (ys[i + 1] - ys[i]) / h[i];
    }
    m[0] = 0;
    m[n - 1] = 0;
    for (i = 1; i < n - 1; i++) {
      if (d[i - 1] * d[i] <= 0) m[i] = 0;
      else {
        var w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1];
        m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
      }
    }
    return function (x) {
      if (x <= xs[0]) return ys[0];
      if (x >= xs[n - 1]) return ys[n - 1];
      var k = 0;
      while (x > xs[k + 1]) k++;
      var t = (x - xs[k]) / h[k], t2 = t * t, t3 = t2 * t;
      return (2 * t3 - 3 * t2 + 1) * ys[k] + (t3 - 2 * t2 + t) * h[k] * m[k] +
        (-2 * t3 + 3 * t2) * ys[k + 1] + (t3 - t2) * h[k] * m[k + 1];
    };
  }

  var S = KEYS.map(function (k) { return k.s; });
  function track(get) { return pchip(S, KEYS.map(get)); }
  function track3(name) {
    return [0, 1, 2].map(function (i) { return track(function (k) { return k[name][i]; }); });
  }

  var T = {
    eye: track3('eye'), look: track3('look'), haze: track3('haze'),
    shiftX: track(function (k) { return k.shift[0]; }),
    shiftY: track(function (k) { return k.shift[1]; }),
    focus: track(function (k) { return Math.log(k.focus); }),
    aper: track(function (k) { return k.aper; }),
    roll: track(function (k) { return k.roll; }),
    veil: track(function (k) { return k.veil; }),
    gather: track(function (k) { return k.gather; }),
    orbit: track(function (k) { return k.orbit; }),
    stars: track(function (k) { return k.stars; }),
    pShiftX: pchip(S, PORTRAIT.shiftX), pShiftY: pchip(S, PORTRAIT.shiftY),
    pDist: pchip(S, PORTRAIT.dist), pRoll: pchip(S, PORTRAIT.roll)
  };

  function mix(a, b, t) { return a + (b - a) * t; }

  /** Camera pose at journey position s (0..4). portrait: 0 = landscape, 1 = portrait. */
  function poseAt(s, portrait) {
    var p = portrait || 0;
    var x = Math.max(0, Math.min(4, s));
    var look = T.look.map(function (f) { return f(x); });
    var far = mix(1, T.pDist(x), p);
    var eye = T.eye.map(function (f, i) { return look[i] + (f(x) - look[i]) * far; });
    return {
      eye: eye,
      look: look,
      shift: [mix(T.shiftX(x), T.pShiftX(x), p), mix(T.shiftY(x), T.pShiftY(x), p)],
      focus: Math.exp(T.focus(x)) * far,
      aper: T.aper(x),
      roll: mix(T.roll(x), T.pRoll(x), p),
      veil: T.veil(x) * (1 - p),
      veilBottom: p * Math.min(1, Math.abs(T.veil(x)) * 1.25),
      gather: T.gather(x),
      orbit: T.orbit(x),
      haze: T.haze.map(function (f) { return f(x); }),
      stars: T.stars(x)
    };
  }

  /**
   * Map scroll position to journey position.
   * anchors: [{ start, end }] per scene, where the scene is pinned between start and end.
   * While pinned the camera only drifts (HOLD each way); between scenes it travels.
   */
  var HOLD = 0.055;
  function scrollToJourney(y, anchors) {
    var last = anchors.length - 1;
    if (last < 0) return 0;
    if (y <= anchors[0].start) return 0;
    for (var i = 0; i <= last; i++) {
      var a = anchors[i];
      var lo = i === 0 ? 0 : i - HOLD;
      var hi = i === last ? last : i + HOLD;
      if (y <= a.end) {
        var span = a.end - a.start;
        return span > 0 ? mix(lo, hi, (y - a.start) / span) : i;
      }
      if (i < last && y < anchors[i + 1].start) {
        var from = a.end > a.start ? hi : i;
        var next = anchors[i + 1];
        var to = next.end > next.start ? i + 1 - HOLD : i + 1;
        var u = (y - a.end) / Math.max(1, next.start - a.end);
        // Mostly linear so the camera answers the wheel, with softened ends
        var e = u * u * (3 - 2 * u);
        return mix(from, to, mix(u, e, 0.55));
      }
    }
    return last;
  }

  /* ── The mark: an eight-pointed star woven from four ribbons ──
     Two upright ribbons and two level ones pass over and under each other; their ends are cut on
     the slant, so the tips make the star. Units: the tips reach 1. y points up. */
  var MARK = { at: 0.289, half: 0.1725, gap: 0.046 };

  /**
   * Outlines of the visible pieces, ribbon by ribbon: left, right (the sakura one), top, bottom.
   * Each ribbon dives under one neighbour, so it shows as two polygons.
   */
  function markPieces(shape) {
    var m = shape || MARK;
    return [[-1, true], [1, true], [1, false], [-1, false]].map(function (r) {
      var side = r[0], upright = r[1];
      // Uprights pass under where x and y share a sign, level ribbons where they do not
      var under = (upright ? side : -side) * m.at;
      var inner = side * (m.at - m.half), outer = side * (m.at + m.half);
      var short = 1 - 2 * m.half, reach = m.half + m.gap;
      return [
        [[inner, short], [outer, 1], [outer, under + reach], [inner, under + reach]],
        [[inner, under - reach], [outer, under - reach], [outer, -1], [inner, -short]]
      ].map(function (piece) {
        return upright ? piece : piece.map(function (p) { return [p[1], p[0]]; });
      });
    });
  }

  /* ── Thread geometry ── */
  function rng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  /** Field line of charge +qA at A and -qB at B, in the (axis, radius) half plane. */
  function fieldLine(theta, qA, qB, maxR) {
    var x = -HALF + RADIUS_A * 0.96 * Math.cos(theta);
    var r = RADIUS_A * 0.96 * Math.sin(theta);
    var pts = [[x, r]];
    for (var i = 0; i < 6000; i++) {
      var ax = x + HALF, bx = x - HALF;
      var ra = Math.hypot(ax, r), rb = Math.hypot(bx, r);
      if (rb < RADIUS_B * 0.96 || Math.hypot(x, r) > maxR) break;
      var ka = qA / (ra * ra * ra), kb = qB / (rb * rb * rb);
      var ex = ka * ax - kb * bx, er = ka * r - kb * r;
      var el = Math.hypot(ex, er) || 1;
      var step = Math.min(0.10, 0.008 + 0.05 * Math.min(ra, rb));
      x += (ex / el) * step;
      r = Math.max(0, r + (er / el) * step);
      pts.push([x, r]);
    }
    return pts;
  }

  /** Resample a polyline to n points evenly spaced along its length. */
  function resample(pts, n) {
    var acc = [0], i;
    for (i = 1; i < pts.length; i++) {
      acc.push(acc[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
    }
    var total = acc[acc.length - 1], out = [], k = 0;
    for (i = 0; i < n; i++) {
      var want = (i / (n - 1)) * total;
      while (k < pts.length - 2 && acc[k + 1] < want) k++;
      var t = Math.max(0, Math.min(1, (want - acc[k]) / Math.max(1e-6, acc[k + 1] - acc[k])));
      out.push([mix(pts[k][0], pts[k + 1][0], t), mix(pts[k][1], pts[k + 1][1], t)]);
    }
    return out;
  }

  // Ribbons of silk. theta: launch angle at A (wider angle = wider arc); fan: how far theta
  // opens across the ribbon; phi / sweep: position and width around the axis; turn: signed twist
  var RIBBONS = [
    { theta: 0.34, fan: 0.10, phi: 0.3, sweep: 0.50, turn: 3.0,  glow: 0.95 },
    { theta: 0.40, fan: 0.10, phi: 3.5, sweep: 0.50, turn: -3.0, glow: 0.80 },
    { theta: 0.74, fan: 0.13, phi: 1.5, sweep: 0.42, turn: 2.5,  glow: 0.80 },
    { theta: 0.80, fan: 0.15, phi: 4.4, sweep: 0.40, turn: 2.3,  glow: 0.62 },
    { theta: 0.92, fan: 0.14, phi: 2.7, sweep: 0.44, turn: -2.4, glow: 0.70 },
    { theta: 1.02, fan: 0.14, phi: 5.8, sweep: 0.36, turn: -2.2, glow: 0.56 },
    { theta: 1.26, fan: 0.12, phi: 0.7, sweep: 0.30, turn: 1.9,  glow: 0.46 },
    { theta: 1.34, fan: 0.11, phi: 3.9, sweep: 0.28, turn: -1.8, glow: 0.42 },
    { theta: 1.62, fan: 0.08, phi: 5.2, sweep: 0.20, turn: 1.3,  glow: 0.30 },
    { theta: 2.26, fan: 0.10, phi: 1.1, sweep: 0.26, turn: 0.6,  glow: 0.26, open: true },
    { theta: 2.52, fan: 0.12, phi: 3.6, sweep: 0.34, turn: -0.5, glow: 0.24, open: true }
  ];

  // Loose silk hanging between the lens and the subject: the foreground layer.
  // Bezier control points in (d, n, b); open is the offset from one edge of the ribbon to the other
  var LOOSE = [
    { glow: 1.05, tone: 0.86, open: [0.95, -1.55, 0.9], p: [[4.6, 2.6, 9.6], [2.7, 0.45, 11.5], [1.3, -0.45, 11.7], [-1.4, -1.5, 10.4]] },
    { glow: 0.85, tone: 0.20, open: [-0.6, 0.8, 0.5], p: [[-3.6, 1.5, 10.2], [-1.5, 2.25, 11.2], [0.4, 2.8, 11.4], [2.8, 4.3, 10.4]] }
  ];

  /**
   * curve: RGBA32F texels, one row per thread: d, n, b, arc fraction
   * attr:  8 floats per thread: tone at A, tone at B, glow, width, seed, spin, pulse,
   *        kind (0 = A to B, 1 = free end, 2 = loose silk, 3 = the awn)
   * Neighbours in a ribbon share a slowly changing seed, so sheen travels across it like cloth.
   */
  function buildThreads(isMobile) {
    var rand = rng(20260531);
    var n = isMobile ? 80 : 128;
    var perRibbon = isMobile ? 18 : 34;
    var rows = [], attrs = [];

    function spun(theta, phi0, turn) {
      var line = resample(fieldLine(theta, 1.35, 1.0, 24), n);
      var row = new Float32Array(n * 4);
      for (var i = 0; i < n; i++) {
        var a = i / (n - 1);
        var phi = phi0 + turn * a * a * (3 - 2 * a);
        row[i * 4] = line[i][0];
        row[i * 4 + 1] = line[i][1] * Math.cos(phi);
        row[i * 4 + 2] = line[i][1] * Math.sin(phi);
        row[i * 4 + 3] = a;
      }
      return row;
    }

    RIBBONS.forEach(function (rb, ri) {
      for (var k = 0; k < perRibbon; k++) {
        var u = (k / (perRibbon - 1)) * 2 - 1;
        rows.push(spun(rb.theta + rb.fan * u, rb.phi + rb.sweep * u + (rand() - 0.5) * 0.012, rb.turn));
        // Bright selvage on one edge, folds across the middle, a soft fade at the other
        var fold = 0.45 + 0.55 * Math.pow(Math.cos(u * 4.2 + ri), 2);
        var edge = 0.30 + 0.70 * Math.pow(1 - Math.abs(u), 0.7) + (k === 0 ? 1.5 : 0);
        attrs.push([
          0.02, rb.open ? 0.20 : 1.0, rb.glow * fold * edge * (0.8 + rand() * 0.4), k === 0 ? 1.25 : 1.0,
          ri * 0.37 + u * 0.16, (rb.turn > 0 ? 1 : -1) * (rb.open ? 0.1 : 1), k % 9 === 4 ? 1 : 0, rb.open ? 1 : 0
        ]);
      }
    });

    // Single threads between the ribbons keep the spindle's outline readable
    var solo = isMobile ? 18 : 34;
    for (var q = 0; q < solo; q++) {
      var dir = q % 2 ? 1 : -1;
      rows.push(spun(0.3 + rand() * 1.45, rand() * Math.PI * 2, dir * (1.6 + rand() * 1.2)));
      attrs.push([0.02, 1.0, 0.16 + rand() * 0.22, 0.9, rand(), dir, rand() > 0.6 ? 1 : 0, 0]);
    }

    // The awn: leaves B along the axis, bends away and runs out to Arista. Samples spread out with
    // distance, so they stay evenly spaced on screen
    var awn = new Float32Array(n * 4), at = STAR_B.slice(), gone = 0;
    var far = Math.hypot(ARISTA[0] - HALF, ARISTA[1], ARISTA[2]);
    for (var j = 0; j < n; j++) {
      var reach = far * (Math.exp(6 * j / (n - 1)) - 1) / (Math.exp(6) - 1);
      while (gone < reach) {
        var step = Math.min(0.02 + gone * 0.01, reach - gone);
        var left = Math.exp(-gone / 3.2);
        var aim = ARISTA.map(function (v, c) { return (v - at[c]) / Math.hypot(ARISTA[0] - at[0], ARISTA[1] - at[1], ARISTA[2] - at[2]); });
        var dir = [aim[0] + 2.2 * left, aim[1] + 0.25 * left, aim[2] + 0.9 * left];
        var len = Math.hypot(dir[0], dir[1], dir[2]);
        for (var m = 0; m < 3; m++) at[m] += dir[m] / len * step;
        gone = Math.max(gone + step, gone + 1e-6);
      }
      awn.set(j === n - 1 ? ARISTA : at, j * 4);
      awn[j * 4 + 3] = j / (n - 1);
    }
    rows.push(awn);
    attrs.push([0.95, 0.02, 0.90, 1.0, 0.39, 0, 1, 3]);

    LOOSE.forEach(function (b, bi) {
      var count = isMobile ? 16 : 30;
      for (var k = 0; k < count; k++) {
        var u = k / (count - 1);
        var row = new Float32Array(n * 4);
        for (var i = 0; i < n; i++) {
          var t = i / (n - 1), v = 1 - t;
          var w = [v * v * v, 3 * v * v * t, 3 * v * t * t, t * t * t];
          var lift = u * (0.55 + 0.45 * Math.cos(t * 5.0 + bi)) + 0.06 * Math.sin(t * 9 + u * 5);
          for (var c = 0; c < 3; c++) {
            row[i * 4 + c] = b.p[0][c] * w[0] + b.p[1][c] * w[1] + b.p[2][c] * w[2] + b.p[3][c] * w[3] + b.open[c] * lift;
          }
          row[i * 4 + 3] = t;
        }
        rows.push(row);
        attrs.push([b.tone, b.tone * 0.55 + 0.2, b.glow * (0.35 + 0.65 * Math.pow(Math.cos(u * 5 + bi), 2)), 1.0, bi * 0.5 + u * 0.2, 0, 0, 2]);
      }
    });

    var curve = new Float32Array(rows.length * n * 4);
    rows.forEach(function (r, i) { curve.set(r, i * n * 4); });
    var attr = new Float32Array(rows.length * 8);
    attrs.forEach(function (a, i) { attr.set(a, i * 8); });
    return { curve: curve, attr: attr, samples: n, count: rows.length, perRibbon: perRibbon };
  }

  /** 8 floats per point: x, y, z, w, size, glow, tone, kind (0 = dust riding a thread, 1 = far star, 2 = Arista) */
  function buildPoints(threads, isMobile) {
    var rand = rng(7072026);
    var nDust = isMobile ? 3000 : 8000;
    var nFar = isMobile ? 700 : 1500;
    var out = new Float32Array((nDust + nFar + 1) * 8);
    var o = 0;
    for (var i = 0; i < nDust; i++) {
      var row = Math.floor(rand() * threads.count);
      var kind = threads.attr[row * 8 + 7];
      var jewel = rand() > 0.965;
      out.set([
        row, rand(), (0.006 + rand() * 0.012) * (kind === 2 ? 0.3 : 1), rand(),
        jewel ? 1.9 + rand() * 0.9 : 0.85 + rand() * 0.55,
        (jewel ? 1.5 : 0.42) * (0.5 + rand()) * (kind === 0 ? 1 : 0.6),
        mix(threads.attr[row * 8], threads.attr[row * 8 + 1], 0.5), 0
      ], o);
      o += 8;
    }
    for (i = 0; i < nFar; i++) {
      var z = rand() * 2 - 1, a = rand() * Math.PI * 2, q = Math.sqrt(1 - z * z);
      var dist = 45 + Math.pow(rand(), 1.4) * 150;
      var m = rand();
      var bright = m > 0.985 ? 2.6 : m > 0.90 ? 1.1 : 0.34;
      out.set([
        q * Math.cos(a) * dist, z * dist, q * Math.sin(a) * dist, rand(),
        m > 0.985 ? 2.3 : m > 0.90 ? 1.5 : 1.0,
        bright * (0.6 + rand() * 0.7), rand() > 0.94 ? 0.8 : rand() * 0.25, 1
      ], o);
      o += 8;
    }
    out.set([ARISTA[0], ARISTA[1], ARISTA[2], 0, 13, 1.5, 0.05, 2], o);
    return { data: out, count: nDust + nFar + 1 };
  }

  return {
    SCENES: SCENES, KEYS: KEYS, STAR_A: STAR_A, STAR_B: STAR_B, ARISTA: ARISTA,
    RADIUS_A: RADIUS_A, RADIUS_B: RADIUS_B, MARK: MARK, markPieces: markPieces,
    poseAt: poseAt, scrollToJourney: scrollToJourney,
    fieldLine: fieldLine, buildThreads: buildThreads, buildPoints: buildPoints
  };
});
