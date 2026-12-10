/*! Spica theme · © 2026 Cedric / 织星 · https://github.com/misterrabbit0w0/misterrabbit0w0.github.io · MIT */
/**
 * Spica Shared Runtime
 * - Light / Dark / System theme engine with circular View Transition ripple + theme-color sync
 * - Spica Orbit favicon linkage (native loading spinner catch, navigation spin-up,
 *   tab sleep/wake, theme toggle turn, and post reading progress ring)
 * - Pure-portal Spica Cosmos controller (sliding spring dock pill, desktop multi-level
 *   Writing menu with open delay + close delay + Safe Triangle, intent-revealed controls,
 *   and seamless dive navigation into Hexo inner pages)
 * - Inner page enhancements: code block copy buttons, image lightbox, reading progress,
 *   floating TOC spring indicator, Writing live search/category filter, Busuanzi counters
 */
(function () {
  'use strict';

  var STORAGE_KEY = 'spica_theme_mode';
  var faviconCtl = null;
  var activePortalEngine = null;
  var systemDarkMedia = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;

  /* ── Single Canonical Physics Grammar (shared by DOM lenses, tactile gel, CSS linear(), and WebGL2) ── */
  var SPICA_MOTION = Object.freeze({
    travel: { omega: 19.0, zeta: 0.62 },
    hoverX: { omega: 18.0, zeta: 0.46 },
    hoverY: { omega: 13.5, zeta: 0.40 },
    press:  { omega: 18.0, zeta: 0.54 },
    pull:   { omega: 18.0, zeta: 0.52 },
    menu:   { omega: 19.0, zeta: 0.66 },
    pxEps: 0.15,
    pxVelEps: 0.50,
    unitEps: 0.002,
    unitVelEps: 0.008,
    hoverSwellX: 0.034,
    hoverSwellY: 0.038,
    pressSquish: 0.065
  });
  window.SPICA_MOTION = SPICA_MOTION;

  var SVG_ICONS = {
    pause: '<svg viewBox="0 0 24 24"><path d="M9.5 6.75v10.5"/><path d="M14.5 6.75v10.5"/></svg>',
    play:  '<svg viewBox="0 0 24 24"><path d="M8.5 6.5 18 12l-9.5 5.5Z"/></svg>',
    sun:   '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 3.5v2M12 18.5v2M5.99 5.99l1.41 1.41M16.6 16.6l1.41 1.41M3.5 12h2M18.5 12h2M5.99 18.01l1.41-1.41M16.6 7.4l1.41-1.41"/></svg>',
    moon:  '<svg viewBox="0 0 24 24"><path d="M20 13.5A8 8 0 1 1 10.5 4a6.5 6.5 0 0 0 9.5 9.5Z"/></svg>',
    auto:  '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="7.5"/><path d="M12 4.5a7.5 7.5 0 0 1 0 15Z" fill="currentColor" stroke="none"/></svg>',
    copy:  '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2.5"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>'
  };

  function motionReduced() {
    return window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  function onFontsSettled(fn) {
    if (typeof fn !== 'function') return;
    if (document.fonts) {
      if (document.fonts.ready) document.fonts.ready.then(fn);
      if (typeof document.fonts.addEventListener === 'function') {
        document.fonts.addEventListener('loadingdone', fn);
      }
    }
    window.addEventListener('load', function () {
      fn();
      if (document.fonts && document.fonts.ready) document.fonts.ready.then(fn);
    }, { once: true });
  }

  var themeToastEl = null;
  var themeToastTimer = 0;

  function showThemeToast(triggerEl, pref, resolved) {
    if (!document.body) return;
    if (!themeToastEl) {
      themeToastEl = document.createElement('div');
      themeToastEl.className = 'theme-toast';
      themeToastEl.setAttribute('role', 'status');
      themeToastEl.setAttribute('aria-live', 'polite');
      document.body.appendChild(themeToastEl);
    }
    var baseLabel = pref === 'system'
      ? ('跟随系统（' + (resolved === 'dark' ? '深色' : '浅色') + '）')
      : (pref === 'dark' ? '深色模式' : '浅色模式');
    var isPortal = document.body.classList.contains('is-portal');
    themeToastEl.textContent = isPortal ? ('内页' + baseLabel) : baseLabel;

    themeToastEl.classList.remove('is-visible');
    if (triggerEl && typeof triggerEl.getBoundingClientRect === 'function') {
      var r = triggerEl.getBoundingClientRect();
      var tw = themeToastEl.offsetWidth || 120;
      var th = themeToastEl.offsetHeight || 30;
      var left = Math.max(12, Math.min(window.innerWidth - tw - 12, r.right - tw));
      var placeAbove = r.bottom + th + 16 > window.innerHeight;
      var top = placeAbove ? Math.max(12, r.top - th - 10) : Math.min(window.innerHeight - th - 12, r.bottom + 10);
      themeToastEl.style.left = Math.round(left) + 'px';
      themeToastEl.style.top = Math.round(top) + 'px';
    }
    void themeToastEl.offsetWidth;
    themeToastEl.classList.add('is-visible');
    clearTimeout(themeToastTimer);
    themeToastTimer = setTimeout(function () {
      if (themeToastEl) themeToastEl.classList.remove('is-visible');
    }, 1350);
  }

  function getSystemTheme() {
    return (systemDarkMedia && systemDarkMedia.matches) ? 'dark' : 'light';
  }

  function resolveTheme(pref) {
    if (pref === 'dark' || pref === 'light') return pref;
    return getSystemTheme();
  }

  function getNextThemePref(currentPref) {
    var sys = getSystemTheme();
    var opposite = sys === 'dark' ? 'light' : 'dark';
    // Smart 3-state cycle: first click flips immediately against OS, second pins OS mode, third returns to auto
    if (currentPref === 'system') return opposite;
    if (currentPref === opposite) return sys;
    return 'system';
  }

  function getSavedThemePref(defaultPref) {
    try {
      var v = localStorage.getItem(STORAGE_KEY);
      if (v === 'light' || v === 'dark' || v === 'system') return v;
    } catch (e) {}
    return defaultPref || 'system';
  }

  function saveThemePref(mode) {
    try { localStorage.setItem(STORAGE_KEY, mode); } catch (e) {}
  }

  function syncThemeColor(resolved) {
    var tc = document.getElementById('spica-theme-color');
    if (!tc) return;
    var isPortal = document.body && document.body.classList.contains('is-portal');
    tc.setAttribute('content', isPortal ? '#0A0713' : (resolved === 'dark' ? '#13111B' : '#FBF8F4'));
  }

  function themeModeLabel(pref, resolved) {
    if (pref === 'system') {
      return '主题：跟随系统（当前' + (resolved === 'dark' ? '深色' : '浅色') + '）';
    }
    return pref === 'dark' ? '主题：深色（点击切换）' : '主题：浅色（点击切换）';
  }

  function themeModeIcon(pref) {
    if (pref === 'system') return SVG_ICONS.auto;
    return pref === 'dark' ? SVG_ICONS.moon : SVG_ICONS.sun;
  }

  function applyColorMode(mode) {
    var resolved = resolveTheme(mode);
    var root = document.documentElement;
    root.classList.add('theme-switching');
    root.setAttribute('data-color-mode', resolved);
    root.setAttribute('data-theme-pref', mode);
    syncThemeColor(resolved);

    var label = themeModeLabel(mode, resolved);
    var iconMarkup = themeModeIcon(mode);

    var innerIcon = document.getElementById('inner-theme-icon');
    var innerBtn = document.getElementById('inner-theme-toggle');
    if (innerIcon) innerIcon.innerHTML = iconMarkup;
    if (innerBtn) {
      innerBtn.setAttribute('title', label);
      innerBtn.setAttribute('aria-label', label);
      innerBtn.setAttribute('data-theme-pref', mode);
    }

    var portalIcon = document.getElementById('icon-theme');
    var portalBtn = document.getElementById('btn-theme');
    if (portalIcon) portalIcon.innerHTML = iconMarkup;
    if (portalBtn) {
      portalBtn.setAttribute('title', '内页' + label);
      portalBtn.setAttribute('aria-label', '内页' + label);
      portalBtn.setAttribute('data-theme-pref', mode);
    }

    requestAnimationFrame(function () {
      requestAnimationFrame(function () {
        root.classList.remove('theme-switching');
      });
    });
    return resolved;
  }

  function toggleColorMode(triggerEl, onApplied) {
    var currentPref = document.documentElement.getAttribute('data-theme-pref') || 'system';
    var prevResolved = document.documentElement.getAttribute('data-color-mode') || 'light';
    var nextPref = getNextThemePref(currentPref);
    var nextResolved = resolveTheme(nextPref);

    // Commit pref & storage synchronously so rapid clicks never lose a step during View Transitions
    document.documentElement.setAttribute('data-theme-pref', nextPref);
    saveThemePref(nextPref);

    var run = function () {
      var resolved = applyColorMode(nextPref);
      if (faviconCtl) faviconCtl.pulseTheme();
      if (triggerEl && typeof triggerEl._spicaPulse === 'function') triggerEl._spicaPulse();
      showThemeToast(triggerEl, nextPref, resolved);
      if (onApplied) onApplied(resolved);
    };

    var visualChanged = nextResolved !== prevResolved;
    if (!visualChanged || !triggerEl || motionReduced() || !document.startViewTransition || document.body.classList.contains('is-portal')) {
      run();
      return;
    }

    var r = triggerEl.getBoundingClientRect();
    var x = r.left + r.width / 2;
    var y = r.top + r.height / 2;
    var endR = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
    var root = document.documentElement;
    root.style.setProperty('--vt-x', x + 'px');
    root.style.setProperty('--vt-y', y + 'px');
    root.style.setProperty('--vt-r', endR + 'px');
    document.startViewTransition(run);
  }

  /* ── Spica A3 Twin-Star 3D Favicon Linkage (64x64 Canvas PNG for reliable Chrome tab repaints) ── */
  function createFaviconController() {
    var linkEl = document.getElementById('spica-favicon');
    var noop = {
      catchSpin: function () {},
      spinUp: function () {},
      pulseTheme: function () {},
      setProgress: function () {}
    };
    if (!linkEl) return noop;

    // Safari caches dynamic data-URI favicons aggressively; keep its crisp native static SVG + mask-icon.
    var isSafari = /^((?!chrome|android|crios|fxios).)*safari/i.test(navigator.userAgent || '');
    if (isSafari) return noop;

    var canvas = document.createElement('canvas');
    var starCanvas = document.createElement('canvas');
    if (!canvas.getContext || !starCanvas.getContext) return noop;
    var SIZE = 64;
    var SCALE = SIZE / 32; // 2x Retina coordinate scale
    canvas.width = SIZE;
    canvas.height = SIZE;
    starCanvas.width = SIZE;
    starCanvas.height = SIZE;
    var ctx = canvas.getContext('2d');
    var sctx = starCanvas.getContext('2d');
    if (!ctx || !sctx) return noop;

    // Purge any competing static rel="icon" / "shortcut icon" tags so Chrome never overrides our dynamic icon
    Array.prototype.slice.call(document.querySelectorAll('link[rel="icon"], link[rel="shortcut icon"]')).forEach(function (el) {
      if (el !== linkEl && el.parentNode) el.parentNode.removeChild(el);
    });

    var CX = 15.8;
    var CY = 16.4;
    var REST_RX = 13.4;
    var REST_RY = 4.4;
    var TILT_DEG = -30;
    var TILT_RAD = (TILT_DEG * Math.PI) / 180;
    var CT = Math.cos(TILT_RAD);
    var ST = Math.sin(TILT_RAD);
    var FRONT_START = 44;
    var FRONT_END = 184;
    var BACK_START = 184;
    var BACK_END = 302;
    var TOTAL_SWEEP = BACK_END - FRONT_START; // 258 deg flanking Spica B
    var B_DEG = -16;
    var FRAME_MS = 60; // ~16fps tuned to avoid Chrome tab-strip mutation throttling

    function springOut(u) {
      if (u <= 0) return 0;
      if (u >= 1) return 1;
      return 1 - Math.exp(-6.2 * u) * Math.cos(Math.PI * 1.65 * u);
    }

    function wFront(u) {
      return 0.32 + 0.42 * u + 1.12 * Math.sin(Math.pow(u, 0.9) * Math.PI);
    }

    function wBack(u) {
      return 0.74 * (1 - 0.50 * u);
    }

    function wGap(u) {
      return 1.75 + 0.35 * u + 1.35 * Math.sin(u * Math.PI);
    }

    function ellipsePt(rx, ry, deg) {
      var a = (deg * Math.PI) / 180;
      var x0 = rx * Math.cos(a);
      var y0 = ry * Math.sin(a);
      return [CX + x0 * CT - y0 * ST, CY + x0 * ST + y0 * CT];
    }

    function traceStar(c, rx, ry, ax, ay, bx, by) {
      c.beginPath();
      c.moveTo(0, -ry);
      c.bezierCurveTo(ax, -by, bx, -ay, rx, 0);
      c.bezierCurveTo(bx, ay, ax, by, 0, ry);
      c.bezierCurveTo(-ax, by, -bx, ay, -rx, 0);
      c.bezierCurveTo(-bx, -ay, -ax, -by, 0, -ry);
      c.closePath();
    }

    function traceRibbon(c, rx, ry, a1, a2, wFn, steps) {
      var N = steps || 32;
      var out = [];
      var inn = [];
      for (var i = 0; i <= N; i++) {
        var u = i / N;
        var a = ((a1 + (a2 - a1) * u) * Math.PI) / 180;
        var nx0 = Math.cos(a) / rx;
        var ny0 = Math.sin(a) / ry;
        var nl = Math.hypot(nx0, ny0) || 1;
        var ux = nx0 / nl;
        var uy = ny0 / nl;
        var hw = 0.5 * wFn(u);
        var px = rx * Math.cos(a);
        var py = ry * Math.sin(a);
        var ox0 = px + ux * hw;
        var oy0 = py + uy * hw;
        var ix0 = px - ux * hw;
        var iy0 = py - uy * hw;
        out.push([CX + ox0 * CT - oy0 * ST, CY + ox0 * ST + oy0 * CT]);
        inn.push([CX + ix0 * CT - iy0 * ST, CY + ix0 * ST + iy0 * CT]);
      }
      c.beginPath();
      c.moveTo(out[0][0], out[0][1]);
      for (var j = 1; j <= N; j++) c.lineTo(out[j][0], out[j][1]);
      for (var k = N; k >= 0; k--) c.lineTo(inn[k][0], inn[k][1]);
      c.closePath();
    }

    function quantizeRatio(ratio) {
      var clamped = Math.max(0, Math.min(1, ratio || 0));
      return clamped <= 0.02 ? 0 : (clamped >= 0.985 ? 25 : Math.round(clamped * 25));
    }

    function readScrollBucket() {
      var bar = document.getElementById('read-progress');
      if (!bar) return 0;
      var doc = document.documentElement;
      var max = doc.scrollHeight - doc.clientHeight;
      var y = window.scrollY !== undefined ? window.scrollY : (doc.scrollTop || 0);
      return max > 0 ? quantizeRatio(y / max) : 0;
    }

    var darkQuery = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
    var initBucket = readScrollBucket();
    var state = {
      darkChrome: !!(darkQuery && darkQuery.matches),
      sleeping: !!document.hidden,
      progress: initBucket / 25,
      progressBucket: initBucket,
      completedOnce: initBucket === 25,
      caught: false,
      anim: null, // 'catch' | 'spinup' | 'wake' | 'theme' | 'complete'
      rafId: null,
      lastCommit: 0,
      lastSig: ''
    };

    function renderFrame(params) {
      var d = state.darkChrome;
      var sleep = !!params.sleep;
      var ink = sleep ? (d ? '#8E8899' : '#8A868E') : (d ? '#F6F3F8' : '#181818');
      var accent = sleep ? (d ? '#8E8899' : '#8A868E') : (d ? '#FA9FC7' : '#B92B73');

      var rx = params.rx !== undefined ? params.rx : REST_RX;
      var ry = params.ry !== undefined ? params.ry : REST_RY;
      var dotParam = params.dotParam !== undefined ? params.dotParam : B_DEG;
      var starScale = params.starScale !== undefined ? params.starScale : (sleep ? 0.90 : 1);
      var starRot = params.starRot !== undefined ? params.starRot : 0;
      var starOp = params.starOp !== undefined ? params.starOp : (sleep ? 0.54 : 1);
      var bScale = params.bScale !== undefined ? params.bScale : (sleep ? 0.86 : 1);
      var bRot = params.bRot !== undefined ? params.bRot : 0;
      var bOp = params.bOp !== undefined ? params.bOp : (sleep ? 0.52 : 1);

      var prog = params.progress !== undefined
        ? params.progress
        : (params.showProgress ? state.progress : 0);
      var hasProg = prog > 0.005;

      var defaultBackOp = sleep ? 0.18 : (hasProg ? (d ? 0.20 : 0.16) : (d ? 0.40 : 0.34));
      var defaultFrontOp = sleep ? 0.30 : (hasProg ? (d ? 0.20 : 0.16) : (d ? 0.84 : 0.78));
      var backOp = params.backOp !== undefined ? params.backOp : defaultBackOp;
      var frontOp = params.frontOp !== undefined ? params.frontOp : defaultFrontOp;
      var ribbonColor = params.ribbonAccent ? accent : ink;

      var sig = [
        d ? 1 : 0, sleep ? 1 : 0, rx.toFixed(2), ry.toFixed(2), dotParam.toFixed(1),
        starScale.toFixed(3), starRot.toFixed(1), bScale.toFixed(3), bRot.toFixed(1),
        backOp.toFixed(2), frontOp.toFixed(2), params.ribbonAccent ? 1 : 0,
        hasProg ? prog.toFixed(3) : '0'
      ].join('|');
      if (sig === state.lastSig) return null;
      state.lastSig = sig;

      // Clear and set 2x Retina coordinate transform (32x32 -> 64x64)
      ctx.setTransform(SCALE, 0, 0, SCALE, 0, 0);
      ctx.clearRect(0, 0, 32, 32);

      // 1. Back orbital ribbon (behind Spica A)
      ctx.save();
      ctx.globalAlpha = backOp;
      ctx.fillStyle = ribbonColor;
      traceRibbon(ctx, rx, ry, BACK_START, BACK_END, wBack, 24);
      ctx.fill();
      ctx.restore();

      // 1b. Sakura progress back ribbon (when reading > 54%, past left bend 184 deg)
      var endDeg = hasProg ? FRONT_START + TOTAL_SWEEP * Math.min(1, prog) : FRONT_START;
      if (hasProg && endDeg > BACK_START + 0.5) {
        var bFrac = (endDeg - BACK_START) / (BACK_END - BACK_START);
        ctx.save();
        ctx.globalAlpha = sleep ? 0.34 : 0.92;
        ctx.fillStyle = accent;
        traceRibbon(ctx, rx, ry, BACK_START, endDeg, function (u) {
          return wBack(u * bFrac) + 0.24;
        }, Math.max(8, Math.round(24 * bFrac)));
        ctx.fill();
        ctx.restore();
      }

      // 2. Sculpted Spica A star on scratch canvas with optical crossover gap carved via destination-out
      sctx.setTransform(SCALE, 0, 0, SCALE, 0, 0);
      sctx.clearRect(0, 0, 32, 32);
      sctx.save();
      sctx.globalCompositeOperation = 'source-over';
      sctx.globalAlpha = starOp;
      sctx.fillStyle = ink;
      sctx.translate(15.4, 16.0);
      if (Math.abs(starRot) > 0.05) sctx.rotate((starRot * Math.PI) / 180);
      if (Math.abs(starScale - 1) > 0.002) sctx.scale(starScale, starScale);
      traceStar(sctx, 7.3, 10.1, 0.60, 0.80, 2.20, 2.82);
      sctx.fill();
      sctx.restore();

      sctx.save();
      sctx.globalCompositeOperation = 'destination-out';
      sctx.fillStyle = '#000';
      traceRibbon(sctx, rx, ry, FRONT_START - 2, FRONT_END + 2, wGap, 32);
      sctx.fill();
      sctx.restore();

      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(starCanvas, 0, 0);
      ctx.restore();

      // 3. Foreground tapered orbital ribbon (sweeping in front of Spica A)
      ctx.save();
      ctx.globalAlpha = frontOp;
      ctx.fillStyle = ribbonColor;
      traceRibbon(ctx, rx, ry, FRONT_START, FRONT_END, wFront, 32);
      ctx.fill();
      ctx.restore();

      // 3b. Sakura progress front ribbon (clearly legible at 16x16 in Chrome tabs)
      if (hasProg) {
        var fEnd = Math.min(FRONT_END, endDeg);
        if (fEnd > FRONT_START + 0.5) {
          var fFrac = (fEnd - FRONT_START) / (FRONT_END - FRONT_START);
          ctx.save();
          ctx.globalAlpha = sleep ? 0.40 : 1.0;
          ctx.fillStyle = accent;
          traceRibbon(ctx, rx, ry, FRONT_START, fEnd, function (u) {
            return wFront(u * fFrac) + 0.24;
          }, Math.max(8, Math.round(32 * fFrac)));
          ctx.fill();
          ctx.restore();
        }
      }

      // 4. Companion sakura starlet Spica B
      var bPt = ellipsePt(rx, ry, dotParam);
      ctx.save();
      ctx.globalAlpha = bOp;
      ctx.fillStyle = accent;
      ctx.translate(bPt[0], bPt[1]);
      if (Math.abs(bRot) > 0.05) ctx.rotate((bRot * Math.PI) / 180);
      if (Math.abs(bScale - 1) > 0.002) ctx.scale(bScale, bScale);
      traceStar(ctx, 3.45, 3.95, 0.40, 0.46, 1.22, 1.38);
      ctx.fill();
      ctx.restore();

      return canvas.toDataURL('image/png');
    }

    function commit(params) {
      var dataUrl = renderFrame(params);
      if (!dataUrl) return;
      // Append fresh <link rel="icon" type="image/png"> before removing old one so Blink reliably triggers DidUpdateFaviconURL with zero blank flash
      var nextLink = document.createElement('link');
      nextLink.id = 'spica-favicon';
      nextLink.rel = 'icon';
      nextLink.type = 'image/png';
      nextLink.href = dataUrl;
      var head = document.head || document.getElementsByTagName('head')[0];
      if (!head) return;
      head.appendChild(nextLink);
      if (linkEl && linkEl !== nextLink && linkEl.parentNode) {
        linkEl.parentNode.removeChild(linkEl);
      }
      linkEl = nextLink;
    }

    function stopAnim() {
      if (state.rafId) {
        cancelAnimationFrame(state.rafId);
        state.rafId = null;
      }
      state.anim = null;
    }

    function renderIdle() {
      commit({
        sleep: state.sleeping,
        showProgress: true
      });
    }

    function runOneShot(name, durationMs, frameFn, doneFn) {
      stopAnim();
      if (motionReduced() || state.sleeping) {
        renderIdle();
        return;
      }
      state.anim = name;
      state.lastCommit = 0;
      var start = performance.now();

      function tick(now) {
        if (state.anim !== name) return;
        var t = Math.min(1, (now - start) / durationMs);
        if (t >= 1 || now - state.lastCommit >= FRAME_MS) {
          state.lastCommit = now;
          commit(frameFn(t));
        }
        if (t < 1) {
          state.rafId = requestAnimationFrame(tick);
        } else {
          state.rafId = null;
          state.anim = null;
          if (doneFn) doneFn();
          else renderIdle();
        }
      }
      state.rafId = requestAnimationFrame(tick);
    }

    function catchSpin() {
      state.caught = true;
      var liveBucket = readScrollBucket();
      if (liveBucket > state.progressBucket) {
        state.progressBucket = liveBucket;
        state.progress = liveBucket / 25;
        if (liveBucket === 25) state.completedOnce = true;
      }

      runOneShot('catch', 480, function (t) {
        var curBucket = readScrollBucket();
        if (curBucket > state.progressBucket) {
          state.progressBucket = curBucket;
          state.progress = curBucket / 25;
          if (curBucket === 25) state.completedOnce = true;
        }
        var d = state.darkChrome;
        var s = springOut(t);
        var e = 1 - Math.pow(1 - t, 2);
        var targetP = state.progress;
        var hasProg = targetP > 0.005;

        // End opacities match renderIdle() identically -> ZERO jump on settle at any scroll %!
        var endBackOp = hasProg ? (d ? 0.20 : 0.16) : (d ? 0.40 : 0.34);
        var endFrontOp = hasProg ? (d ? 0.20 : 0.16) : (d ? 0.84 : 0.78);
        var startBackOp = d ? 0.56 : 0.50;
        var startFrontOp = d ? 0.90 : 0.84;

        return {
          rx: 12.2 + (REST_RX - 12.2) * s,
          ry: Math.max(3.6, 12.2 + (REST_RY - 12.2) * s),
          dotParam: B_DEG - 180 * (1 - s),
          starScale: 0.74 + 0.26 * s,
          starRot: -20 * (1 - s),
          bRot: 180 * (1 - s),
          backOp: startBackOp + (endBackOp - startBackOp) * e,
          frontOp: startFrontOp + (endFrontOp - startFrontOp) * e,
          progress: hasProg ? targetP * Math.min(1, Math.max(0, s)) : 0
        };
      });
    }

    function spinUp(durationMs) {
      if (motionReduced() || state.sleeping) return;
      var dur = durationMs || 220;
      runOneShot('spinup', dur, function (t) {
        var easeIn = t * t;
        return {
          rx: REST_RX + (12.2 - REST_RX) * easeIn,
          ry: REST_RY + (11.2 - REST_RY) * easeIn,
          dotParam: B_DEG + 145 * easeIn,
          starScale: 1 - 0.18 * easeIn,
          starRot: 24 * easeIn,
          bRot: 120 * easeIn,
          backOp: 0.40 + 0.32 * easeIn,
          frontOp: 0.84 + 0.12 * easeIn,
          ribbonAccent: true,
          progress: 0
        };
      }, function () {
        // Hold unfolded launch silhouette briefly while browser takes over with native spinner
      });
    }

    function wake() {
      runOneShot('wake', 340, function (t) {
        var s = springOut(t);
        var pulse = Math.sin(t * Math.PI);
        return {
          starRot: -24 * (1 - s),
          starScale: 1 + 0.06 * pulse,
          bScale: 1 + 0.22 * pulse,
          bRot: 180 * (1 - s),
          showProgress: true
        };
      });
    }

    function pulseTheme() {
      runOneShot('theme', 380, function (t) {
        var s = springOut(t);
        var pulse = Math.sin(t * Math.PI);
        return {
          starRot: 180 * s,
          starScale: 1 + 0.06 * pulse,
          bScale: 1 + 0.16 * pulse,
          bRot: -180 * s,
          showProgress: true
        };
      });
    }

    function pulseComplete() {
      runOneShot('complete', 380, function (t) {
        var s = springOut(t);
        var pulse = Math.sin(t * Math.PI);
        return {
          starScale: 1 + 0.07 * pulse,
          bScale: 1 + 0.30 * pulse,
          bRot: 180 * s,
          showProgress: true
        };
      });
    }

    function setProgress(ratio) {
      var clamped = Math.max(0, Math.min(1, ratio || 0));
      var bucket = quantizeRatio(clamped);
      state.progress = bucket / 25;

      if (clamped < 0.85) state.completedOnce = false;
      if (bucket === state.progressBucket) return;
      state.progressBucket = bucket;

      if (!state.caught) {
        if (bucket === 25) state.completedOnce = true;
        return;
      }

      if (bucket === 25 && !state.completedOnce && !state.sleeping && !state.anim) {
        state.completedOnce = true;
        pulseComplete();
        return;
      }
      if (!state.anim) renderIdle();
    }

    if (darkQuery) {
      var onSchemeChange = function (e) {
        state.darkChrome = !!e.matches;
        if (!state.anim) renderIdle();
      };
      if (typeof darkQuery.addEventListener === 'function') {
        darkQuery.addEventListener('change', onSchemeChange);
      } else if (typeof darkQuery.addListener === 'function') {
        darkQuery.addListener(onSchemeChange);
      }
    }

    document.addEventListener('visibilitychange', function () {
      state.sleeping = !!document.hidden;
      if (state.sleeping) {
        stopAnim();
        renderIdle();
      } else {
        wake();
      }
    });

    document.addEventListener('click', function (e) {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      var a = e.target && e.target.closest ? e.target.closest('a[href]') : null;
      if (!a || a.target === '_blank' || a.hasAttribute('download')) return;
      var href = a.getAttribute('href') || '';
      if (!href || href.charAt(0) === '#' || /^(mailto:|tel:|javascript:)/i.test(href)) return;
      try {
        var dest = new URL(a.href, window.location.href);
        if (dest.origin !== window.location.origin) return;
        if (dest.pathname === window.location.pathname && dest.search === window.location.search) return;
      } catch (err) {
        return;
      }
      if (!motionReduced() && !state.sleeping) {
        stopAnim();
        commit({
          rx: 12.6,
          ry: 9.2,
          dotParam: B_DEG + 95,
          starScale: 0.86,
          starRot: 18,
          bRot: 90,
          backOp: 0.62,
          frontOp: 0.92,
          ribbonAccent: true,
          progress: 0
        });
      }
    });

    window.addEventListener('pageshow', function (ev) {
      if (ev.persisted) {
        state.sleeping = !!document.hidden;
        if (!state.sleeping) catchSpin();
        else renderIdle();
      }
    });

    var loadFallback = null;
    function triggerInitialCatch() {
      if (state.caught) return;
      clearTimeout(loadFallback);
      catchSpin();
    }

    if (document.readyState === 'complete') {
      triggerInitialCatch();
    } else {
      window.addEventListener('load', triggerInitialCatch, { once: true });
      loadFallback = setTimeout(triggerInitialCatch, 600);
    }

    return {
      catchSpin: catchSpin,
      spinUp: spinUp,
      pulseTheme: pulseTheme,
      setProgress: setProgress
    };
  }

  /* ── Portal Homepage Controller ── */
  function initPortal(initialResolvedTheme) {
    var canvas = document.getElementById('cosmos-canvas');
    if (!canvas || typeof window.SpicaCosmosEngine !== 'function') return;

    var engine = new window.SpicaCosmosEngine(canvas);
    activePortalEngine = engine;
    engine.setInnerTheme(initialResolvedTheme);

    var dockWrap = document.getElementById('dock-wrap');
    var dock = document.getElementById('horizon-dock');
    var dockPill = document.getElementById('dock-pill');
    var dockItems = dock ? Array.from(dock.querySelectorAll('.dock-item')) : [];
    var writingBtn = dock ? dock.querySelector('[data-nav="writing"]') : null;
    var projectsBtn = dock ? dock.querySelector('[data-nav="projects"]') : null;

    var menuEl = document.getElementById('portal-menu');
    var parentsEl = document.getElementById('menu-parents');
    var subsEl = document.getElementById('menu-subs');
    var triPoly = document.getElementById('safe-triangle-poly');
    var dataEl = document.getElementById('spica-portal-data');

    var portalData = { writing: { categories: [], posts: [] }, projects: { allUrl: '/projects/', items: [] } };
    if (dataEl) {
      try { portalData = JSON.parse(dataEl.textContent || '{}'); } catch (e) {}
    }

    var menuOpen = false;
    var activeMenuType = 'writing'; // 'writing' | 'projects'
    var activeParentId = 'all';
    var openTimer = null;
    var closeTimer = null;
    var safeTimer = null;
    var pointerTrail = [];
    var isNavigating = false;

    function navigateWithDive(url) {
      if (!url || isNavigating) return;
      isNavigating = true;
      closeMenuImmediate();
      if (motionReduced()) {
        window.location.href = url;
        return;
      }
      document.body.classList.add('is-diving');
      engine.setDive(true);
      if (faviconCtl) faviconCtl.spinUp(220);
      setTimeout(function () {
        window.location.href = url;
      }, 240);
    }

    // Restore clean state if user returns via browser back-forward cache (bfcache)
    window.addEventListener('pageshow', function (ev) {
      if (ev.persisted || isNavigating) {
        isNavigating = false;
        document.body.classList.remove('is-diving');
        engine.setDive(false);
        engine.setDestinationIntent(null);
        movePillTo(null);
        if (typeof engine.setGlassMenu === 'function') engine.setGlassMenu(null, { visible: false });
        if (typeof engine.setGlassAux === 'function') engine.setGlassAux(null, { visible: false });
      }
    });

    var activePillEl = null;
    var pressedDockEl = null;
    var dockPressOrigin = null;
    var activeAuxEl = null;
    var pressedAuxEl = null;
    var auxPressOrigin = null;

    function measureRestMenuRect() {
      if (!menuEl || !dockWrap) return null;
      var wr = dockWrap.getBoundingClientRect();
      var cs = window.getComputedStyle(menuEl);
      var w = menuEl.offsetWidth;
      var h = menuEl.offsetHeight;
      if (!w || !h) return null;
      var bottomVal = parseFloat(cs.bottom);
      if (isNaN(bottomVal)) bottomVal = wr.height + 16;
      var leftVal = parseFloat(cs.left);
      var cx = wr.left + (isNaN(leftVal) ? wr.width * 0.5 : leftVal);
      var bottomY = wr.bottom - bottomVal;
      return { left: cx - w * 0.5, top: bottomY - h, width: w, height: h };
    }

    function applyPortalMenuFrame(alpha, scale, ty, active) {
      if (!menuEl) return;
      if (alpha === null) {
        menuEl.style.opacity = '';
        menuEl.style.transform = '';
        menuEl.style.visibility = '';
        menuEl.style.pointerEvents = '';
        return;
      }
      menuEl.style.opacity = alpha.toFixed(4);
      menuEl.style.transform =
        'translateX(-50%) translateY(' + ty.toFixed(2) + 'px) scale(' + scale.toFixed(4) + ')';
      menuEl.style.visibility = active ? 'visible' : 'hidden';
      menuEl.style.pointerEvents = menuOpen ? 'auto' : 'none';
    }

    function syncMenuGlass(open) {
      if (!menuEl || typeof engine.setGlassMenu !== 'function') return;
      engine.setGlassMenu(measureRestMenuRect(), {
        visible: open,
        radius: 40,
        onSync: applyPortalMenuFrame
      });
    }

    function movePillTo(el, opts) {
      activePillEl = el || null;
      if (dockPill) {
        if (!el) {
          dockPill.classList.remove('is-visible');
        } else {
          dockPill.style.width = el.offsetWidth + 'px';
          dockPill.style.transform = 'translateX(' + el.offsetLeft + 'px)';
          dockPill.classList.add('is-visible');
        }
      }
      if (typeof engine.setGlassPill === 'function') {
        if (!el) {
          engine.setGlassPill(null, { visible: false });
        } else {
          var o = opts || {};
          engine.setGlassPill(el.getBoundingClientRect(), {
            visible: true,
            radius: 22,
            pressed: !!o.pressed,
            pullX: o.pullX || 0,
            pullY: o.pullY || 0
          });
        }
      }
    }

    function setAuxGlass(el, opts) {
      activeAuxEl = el || null;
      if (el && !menuOpen && activePillEl) {
        movePillTo(null);
      }
      if (typeof engine.setGlassAux !== 'function') return;
      if (!el) {
        engine.setGlassAux(null, { visible: false });
        return;
      }
      var o = opts || {};
      engine.setGlassAux(el.getBoundingClientRect(), {
        visible: true,
        radius: 20,
        pressed: !!o.pressed,
        pullX: o.pullX || 0,
        pullY: o.pullY || 0
      });
    }

    dockItems.forEach(function (item) {
      var key = item.dataset.nav;
      item.addEventListener('pointerenter', function () {
        movePillTo(item);
        engine.setDestinationIntent(key);
        if (key !== 'writing' && key !== 'projects' && menuOpen) closeMenuImmediate();
      });
      item.addEventListener('focus', function () {
        movePillTo(item);
        engine.setDestinationIntent(key);
      });
      item.addEventListener('pointerdown', function (e) {
        if (e.button !== 0 && e.pointerType !== 'touch') return;
        pressedDockEl = item;
        dockPressOrigin = { x: e.clientX, y: e.clientY };
        movePillTo(item, { pressed: true, pullX: 0, pullY: 0 });
      });
      item.addEventListener('click', function (e) {
        var href = item.getAttribute('href');
        if (href && !e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) {
          e.preventDefault();
          navigateWithDive(href);
        }
      });
    });

    if (dock) {
      dock.addEventListener('pointerleave', function () {
        if (!menuOpen && !pressedDockEl) {
          movePillTo(null);
          engine.setDestinationIntent(null);
        }
      });
    }

    /* Desktop Multi-Level Menu (Writing & Projects): Open Delay (140ms) + Close Delay (240ms) + Safe Triangle */
    var OPEN_DELAY = 140;
    var CLOSE_DELAY = 240;
    var SAFE_DEFER_MAX = 320;

    function isDesktopPointer() {
      return window.matchMedia('(hover: hover) and (pointer: fine)').matches && window.innerWidth >= 768;
    }

    function crossSign(p1, p2, p3) {
      return (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y);
    }

    function pointInTriangle(pt, v1, v2, v3) {
      var d1 = crossSign(pt, v1, v2);
      var d2 = crossSign(pt, v2, v3);
      var d3 = crossSign(pt, v3, v1);
      var hasNeg = (d1 < 0) || (d2 < 0) || (d3 < 0);
      var hasPos = (d1 > 0) || (d2 > 0) || (d3 > 0);
      return !(hasNeg && hasPos);
    }

    function updateTriangleDebug(geom) {
      if (!triPoly) return;
      if (!geom || !document.body.classList.contains('debug-triangle')) {
        triPoly.setAttribute('points', '');
        return;
      }
      var pts = [geom.anchor, geom.topCorner, geom.botCorner]
        .map(function (p) { return p.x.toFixed(1) + ',' + p.y.toFixed(1); })
        .join(' ');
      triPoly.setAttribute('points', pts);
    }

    function getSafeTriangleGeometry() {
      if (!menuOpen || !subsEl || pointerTrail.length < 2) return null;
      var subRect = subsEl.getBoundingClientRect();
      var anchor = pointerTrail[0];
      var curr = pointerTrail[pointerTrail.length - 1];
      if (curr.x <= anchor.x + 2) return null;
      var topCorner = { x: subRect.left - 8, y: subRect.top - 12 };
      var botCorner = { x: subRect.left - 8, y: subRect.bottom + 12 };
      return { anchor: anchor, curr: curr, topCorner: topCorner, botCorner: botCorner };
    }

    function appendSubLink(title, meta, url, isExternal) {
      var a = document.createElement('a');
      a.className = 'menu-sub-link';
      a.href = url;
      a.setAttribute('role', 'menuitem');
      if (isExternal) {
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
      }

      var t = document.createElement('span');
      t.className = 'menu-sub-title';
      t.textContent = title;

      var d = document.createElement('span');
      d.className = 'menu-sub-date';
      d.textContent = meta || '';

      a.appendChild(t);
      a.appendChild(d);
      if (!isExternal) {
        a.addEventListener('click', function (e) {
          if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) {
            e.preventDefault();
            navigateWithDive(url);
          }
        });
      }
      subsEl.appendChild(a);
    }

    function renderSubList(parentId) {
      if (!subsEl) return;
      activeParentId = parentId;
      subsEl.innerHTML = '';

      if (activeMenuType === 'writing') {
        var posts = (portalData.writing && portalData.writing.posts) || [];
        var filtered = parentId === 'all'
          ? posts.slice(0, 6)
          : posts.filter(function (p) { return p.category === parentId; }).slice(0, 6);
        filtered.forEach(function (post) {
          appendSubLink(post.title, post.date, post.url, false);
        });
      } else {
        var projList = (portalData.projects && portalData.projects.items) || [];
        if (parentId === 'all') {
          projList.forEach(function (pr) {
            appendSubLink(pr.articleTitle || pr.label, pr.date || '', pr.url, !pr.hasArticle);
          });
        } else {
          var found = projList.find(function (pr) { return pr.id === parentId; });
          if (found && Array.isArray(found.items)) {
            found.items.forEach(function (it) {
              appendSubLink(it.title, it.meta, it.url, !!it.external);
            });
          }
        }
      }

      if (parentsEl) {
        parentsEl.querySelectorAll('.menu-parent-btn').forEach(function (b) {
          b.classList.toggle('is-active', b.dataset.parentId === parentId);
        });
      }
    }

    function getMenuParents(type) {
      if (type === 'writing') {
        var cats = (portalData.writing && portalData.writing.categories) || [];
        return cats.map(function (c) {
          return { id: c.id, label: c.label, count: String(c.count), url: c.url };
        });
      }
      var projs = (portalData.projects && portalData.projects.items) || [];
      var list = [
        { id: 'all', label: '全部', count: String(projs.length), url: (portalData.projects && portalData.projects.allUrl) || '/projects/' }
      ];
      projs.forEach(function (pr) {
        list.push({ id: pr.id, label: pr.label, count: '', url: pr.url });
      });
      return list;
    }

    function renderParents(type) {
      if (!parentsEl) return;
      activeMenuType = type;
      activeParentId = 'all';
      var rows = getMenuParents(type);
      parentsEl.innerHTML = '';

      rows.forEach(function (row) {
        var btn = document.createElement('a');
        btn.className = 'menu-parent-btn' + (row.id === activeParentId ? ' is-active' : '');
        btn.dataset.parentId = row.id;
        btn.href = row.url;
        btn.setAttribute('role', 'menuitem');

        var lbl = document.createElement('span');
        lbl.className = 'menu-parent-label';
        lbl.textContent = row.label;
        btn.appendChild(lbl);

        if (row.count) {
          var cnt = document.createElement('span');
          cnt.className = 'menu-parent-count';
          cnt.textContent = row.count;
          btn.appendChild(cnt);
        }

        btn.addEventListener('pointerenter', function () {
          if (row.id === activeParentId) return;
          clearTimeout(safeTimer);
          var geom = getSafeTriangleGeometry();
          if (geom && pointInTriangle(geom.curr, geom.anchor, geom.topCorner, geom.botCorner)) {
            updateTriangleDebug(geom);
            safeTimer = setTimeout(function () {
              updateTriangleDebug(null);
              renderSubList(row.id);
            }, SAFE_DEFER_MAX);
          } else {
            updateTriangleDebug(null);
            renderSubList(row.id);
          }
        });

        btn.addEventListener('focus', function () {
          renderSubList(row.id);
        });

        btn.addEventListener('click', function (e) {
          if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) {
            e.preventDefault();
            navigateWithDive(row.url);
          }
        });

        parentsEl.appendChild(btn);
      });

      renderSubList('all');
    }

    function syncExpandedButtons(openType) {
      if (writingBtn) writingBtn.setAttribute('aria-expanded', String(openType === 'writing'));
      if (projectsBtn) projectsBtn.setAttribute('aria-expanded', String(openType === 'projects'));
    }

    function openMenu(type, opts) {
      var forceOpen = !!(opts && opts.forceOpen);
      if (!menuEl || (!forceOpen && !isDesktopPointer())) return;
      clearTimeout(closeTimer);
      clearTimeout(safeTimer);
      updateTriangleDebug(null);

      if (!menuOpen || activeMenuType !== type) {
        renderParents(type);
      }
      menuOpen = true;
      menuEl.classList.add('is-open');
      menuEl.setAttribute('aria-hidden', 'false');
      menuEl.setAttribute('aria-label', type === 'projects' ? 'Projects' : 'Writing');
      syncExpandedButtons(type);
      movePillTo(type === 'projects' ? projectsBtn : writingBtn);
      syncMenuGlass(true);
      engine.setDestinationIntent(type);
    }

    function closeMenuImmediate(restoreFocus) {
      var prevType = activeMenuType;
      clearTimeout(openTimer);
      clearTimeout(closeTimer);
      clearTimeout(safeTimer);
      menuOpen = false;
      if (menuEl) {
        menuEl.classList.remove('is-open');
        menuEl.setAttribute('aria-hidden', 'true');
      }
      syncExpandedButtons(null);
      updateTriangleDebug(null);
      syncMenuGlass(false);
      if (restoreFocus) {
        var trigger = prevType === 'projects' ? projectsBtn : writingBtn;
        if (trigger && typeof trigger.focus === 'function') trigger.focus();
      }
    }

    function scheduleOpenMenu(type) {
      if (!isDesktopPointer()) return;
      clearTimeout(closeTimer);
      if (menuOpen) {
        if (activeMenuType !== type) openMenu(type);
        return;
      }
      clearTimeout(openTimer);
      openTimer = setTimeout(function () { openMenu(type); }, OPEN_DELAY);
    }

    function scheduleCloseMenu() {
      clearTimeout(openTimer);
      clearTimeout(closeTimer);
      closeTimer = setTimeout(function () {
        closeMenuImmediate();
        movePillTo(null);
        engine.setDestinationIntent(null);
      }, CLOSE_DELAY);
    }

    if (parentsEl && subsEl && menuEl) {
      renderParents('writing');

      function bindDockMenuTrigger(btn, type) {
        if (!btn) return;
        btn.addEventListener('pointerenter', function () { scheduleOpenMenu(type); });
        btn.addEventListener('pointerleave', scheduleCloseMenu);
        btn.addEventListener('keydown', function (e) {
          if (e.key === 'ArrowUp' || e.key === ' ') {
            if (window.innerWidth < 768) return;
            e.preventDefault();
            openMenu(type, { forceOpen: true });
            var firstParent = parentsEl.querySelector('.menu-parent-btn');
            if (firstParent) firstParent.focus();
          }
        });
      }

      bindDockMenuTrigger(writingBtn, 'writing');
      bindDockMenuTrigger(projectsBtn, 'projects');

      menuEl.addEventListener('pointerenter', function () { clearTimeout(closeTimer); });
      menuEl.addEventListener('pointerleave', scheduleCloseMenu);
      subsEl.addEventListener('pointerenter', function () {
        clearTimeout(safeTimer);
        updateTriangleDebug(null);
      });

      menuEl.addEventListener('keydown', function (e) {
        if (!menuOpen) return;
        var inParents = !!e.target.closest('.menu-col-parent');
        var col = inParents ? parentsEl : subsEl;
        var items = Array.from(col.querySelectorAll('a[role="menuitem"]'));
        var idx = items.indexOf(e.target);

        if (e.key === 'ArrowDown' && items.length) {
          e.preventDefault();
          items[(idx + 1) % items.length].focus();
        } else if (e.key === 'ArrowUp' && items.length) {
          e.preventDefault();
          items[(idx - 1 + items.length) % items.length].focus();
        } else if (e.key === 'ArrowRight' && inParents) {
          var firstSub = subsEl.querySelector('a[role="menuitem"]');
          if (firstSub) {
            e.preventDefault();
            firstSub.focus();
          }
        } else if (e.key === 'ArrowLeft' && !inParents) {
          var activeParent = parentsEl.querySelector('.menu-parent-btn.is-active') || parentsEl.querySelector('.menu-parent-btn');
          if (activeParent) {
            e.preventDefault();
            activeParent.focus();
          }
        } else if (e.key === 'Escape') {
          e.preventDefault();
          closeMenuImmediate(true);
        }
      });

      if (dockWrap) {
        dockWrap.addEventListener('focusout', function () {
          setTimeout(function () {
            if (menuOpen && !dockWrap.contains(document.activeElement)) {
              closeMenuImmediate(false);
              movePillTo(null);
              engine.setDestinationIntent(null);
            }
          }, 0);
        });
      }
    }

    // Safe Triangle tracking + proximity reveal for bottom-right secondary controls
    var intentControls = document.getElementById('intent-controls');
    window.addEventListener('pointermove', function (e) {
      var now = performance.now();
      if (menuOpen) {
        pointerTrail.push({ x: e.clientX, y: e.clientY, t: now });
        if (pointerTrail.length > 10) pointerTrail.shift();
        var geom = getSafeTriangleGeometry();
        if (geom && pointInTriangle(geom.curr, geom.anchor, geom.topCorner, geom.botCorner)) {
          updateTriangleDebug(geom);
        } else if (!e.target.closest('.menu-col-parent')) {
          updateTriangleDebug(null);
        }
      }
      if (intentControls) {
        var distCorner = Math.hypot(window.innerWidth - e.clientX, window.innerHeight - e.clientY);
        intentControls.classList.toggle('is-awake', distCorner < 160);
      }
      if (pressedDockEl && dockPressOrigin) {
        var px = Math.tanh((e.clientX - dockPressOrigin.x) / 28) * 5.5;
        var py = Math.tanh((e.clientY - dockPressOrigin.y) / 28) * 3.5;
        movePillTo(pressedDockEl, { pressed: true, pullX: px, pullY: py });
      }
      if (pressedAuxEl && auxPressOrigin) {
        var ax = Math.tanh((e.clientX - auxPressOrigin.x) / 24) * 4.0;
        var ay = Math.tanh((e.clientY - auxPressOrigin.y) / 24) * 4.0;
        setAuxGlass(pressedAuxEl, { pressed: true, pullX: ax, pullY: ay });
      }
    }, { passive: true });

    function releasePortalPress() {
      if (pressedDockEl) {
        var el = pressedDockEl;
        pressedDockEl = null;
        dockPressOrigin = null;
        if (activePillEl === el) movePillTo(el, { pressed: false, pullX: 0, pullY: 0 });
      }
      if (pressedAuxEl) {
        var ael = pressedAuxEl;
        pressedAuxEl = null;
        auxPressOrigin = null;
        if (activeAuxEl === ael) setAuxGlass(ael, { pressed: false, pullX: 0, pullY: 0 });
      }
    }
    window.addEventListener('pointerup', releasePortalPress, { passive: true });
    window.addEventListener('pointercancel', releasePortalPress, { passive: true });
    window.addEventListener('resize', function () {
      if (activePillEl) movePillTo(activePillEl);
      if (menuOpen && menuEl && typeof engine.setGlassMenu === 'function') {
        engine.setGlassMenu(measureRestMenuRect(), { radius: 40, onSync: applyPortalMenuFrame });
      }
      if (activeAuxEl) setAuxGlass(activeAuxEl);
    }, { passive: true });

    var brandReset = document.getElementById('brand-reset');
    if (brandReset) brandReset.addEventListener('click', function () { engine.resetOrbit(); });

    var auxTargets = [];
    if (brandReset) auxTargets.push(brandReset);
    if (intentControls) {
      auxTargets = auxTargets.concat(Array.from(intentControls.querySelectorAll('.icon-btn')));
    }
    auxTargets.forEach(function (btn) {
      btn.addEventListener('pointerenter', function () { setAuxGlass(btn); });
      btn.addEventListener('focus', function () { setAuxGlass(btn); });
      btn.addEventListener('pointerleave', function () {
        if (pressedAuxEl !== btn && activeAuxEl === btn) setAuxGlass(null);
      });
      btn.addEventListener('blur', function () {
        if (activeAuxEl === btn) setAuxGlass(null);
      });
      btn.addEventListener('pointerdown', function (e) {
        if (e.button !== 0 && e.pointerType !== 'touch') return;
        pressedAuxEl = btn;
        auxPressOrigin = { x: e.clientX, y: e.clientY };
        setAuxGlass(btn, { pressed: true, pullX: 0, pullY: 0 });
      });
    });

    var resetBtn = document.getElementById('btn-reset-orbit');
    if (resetBtn) resetBtn.addEventListener('click', function () { engine.resetOrbit(); });

    var pauseBtn = document.getElementById('btn-pause');
    var pauseIcon = document.getElementById('icon-pause');
    if (pauseBtn && pauseIcon) {
      pauseBtn.addEventListener('click', function () {
        var paused = engine.togglePause();
        pauseBtn.setAttribute('aria-pressed', String(paused));
        pauseIcon.innerHTML = paused ? SVG_ICONS.play : SVG_ICONS.pause;
      });
    }

    var portalThemeBtn = document.getElementById('btn-theme');
    if (portalThemeBtn) {
      portalThemeBtn.addEventListener('click', function () {
        toggleColorMode(portalThemeBtn, function (resolved) {
          engine.setInnerTheme(resolved);
        });
      });
    }

    var triBtn = document.getElementById('btn-triangle');
    if (triBtn) {
      if (new URLSearchParams(window.location.search).has('debug')) {
        triBtn.hidden = false;
      }
      triBtn.addEventListener('click', function () {
        var on = document.body.classList.toggle('debug-triangle');
        triBtn.setAttribute('aria-pressed', String(on));
        if (!on) updateTriangleDebug(null);
      });
    }

    window.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && menuOpen) closeMenuImmediate(true);
    });
  }

  /* ── Code Blocks (Build-time Pre-wrapped Copy Binding + Fallback + Scroll Fade) ── */
  function getCodeText(codeEl) {
    var lines = codeEl.querySelectorAll('.line');
    if (lines.length) {
      return Array.from(lines).map(function (l) { return l.textContent; }).join('\n');
    }
    return (codeEl.textContent || '').replace(/\n$/, '');
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text).then(function () { return true; }).catch(function () { return false; });
    }
    var ta = document.createElement('textarea');
    ta.value = text;
    ta.style.cssText = 'position:fixed;opacity:0;pointer-events:none';
    document.body.appendChild(ta);
    ta.select();
    var ok = false;
    try { ok = document.execCommand('copy'); } catch (e) {}
    document.body.removeChild(ta);
    return Promise.resolve(ok);
  }

  function bindCopyButton(btn, codeEl) {
    if (!btn || !codeEl || btn.dataset.spicaBound) return;
    btn.dataset.spicaBound = '1';
    btn.addEventListener('click', function () {
      copyText(getCodeText(codeEl)).then(function (ok) {
        var lbl = btn.querySelector('.code-copy-label');
        if (!lbl) return;
        lbl.textContent = ok ? '已复制' : '失败';
        btn.classList.toggle('copied', ok);
        if (ok && typeof btn._spicaPulse === 'function') btn._spicaPulse();
        setTimeout(function () {
          lbl.textContent = '复制';
          btn.classList.remove('copied');
        }, 1600);
      });
    });
  }

  function detectLangClass(el) {
    if (!el || !el.classList) return '';
    var tok = Array.from(el.classList).find(function (c) { return c !== 'highlight' && c !== 'hljs'; }) || '';
    var cleaned = tok.replace(/^language-/i, '').toLowerCase();
    return cleaned === 'plaintext' ? 'text' : cleaned;
  }

  function wrapCodeBlock(block, codeEl, lang) {
    if (!block.parentNode || block.closest('.code-block-wrap')) return;
    var wrap = document.createElement('div');
    wrap.className = 'code-block-wrap';

    var header = document.createElement('div');
    header.className = 'code-block-header';

    var langEl = document.createElement('span');
    langEl.className = 'code-block-lang';
    langEl.textContent = lang || 'code';
    header.appendChild(langEl);

    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'code-copy-btn';
    btn.setAttribute('aria-label', '复制代码');
    btn.innerHTML = SVG_ICONS.copy + '<span class="code-copy-label">复制</span>';
    bindCopyButton(btn, codeEl);
    header.appendChild(btn);

    if (!block.hasAttribute('tabindex')) block.setAttribute('tabindex', '0');
    block.parentNode.insertBefore(wrap, block);
    wrap.appendChild(header);
    wrap.appendChild(block);
  }

  function initScrollableAffordance() {
    var pairs = [];
    document.querySelectorAll('.post-body .code-block-wrap').forEach(function (wrap) {
      var scroller = wrap.querySelector('pre, figure.highlight');
      if (scroller) pairs.push({ host: wrap, scroller: scroller });
    });
    document.querySelectorAll('.post-body .table-scroll').forEach(function (box) {
      pairs.push({ host: box, scroller: box });
    });
    if (!pairs.length) return;

    function syncOne(p) {
      var remain = p.scroller.scrollWidth - p.scroller.clientWidth - p.scroller.scrollLeft;
      p.host.classList.toggle('has-scroll-right', remain > 4);
    }
    function syncAll() {
      pairs.forEach(syncOne);
    }

    pairs.forEach(function (p) {
      p.scroller.addEventListener('scroll', function () { syncOne(p); }, { passive: true });
    });
    window.addEventListener('resize', syncAll, { passive: true });
    onFontsSettled(syncAll);
    syncAll();
  }

  function initCodeBlocks() {
    // 1. Bind copy actions on build-time pre-wrapped code blocks (zero CLS)
    document.querySelectorAll('.code-block-wrap').forEach(function (wrap) {
      var btn = wrap.querySelector('.code-copy-btn');
      var codeEl = wrap.querySelector('code') || wrap.querySelector('pre');
      if (btn && codeEl) bindCopyButton(btn, codeEl);
    });

    // 2. Fallback wrap any remaining unwrapped code blocks (e.g. raw custom HTML pages)
    document.querySelectorAll('.post-body figure.highlight').forEach(function (fig) {
      if (fig.closest('.code-block-wrap')) return;
      var codeEl = fig.querySelector('code') || fig.querySelector('pre');
      if (!codeEl) return;
      wrapCodeBlock(fig, codeEl, detectLangClass(fig));
    });
    document.querySelectorAll('.post-body pre').forEach(function (pre) {
      if (pre.closest('.code-block-wrap') || pre.closest('figure.highlight')) return;
      var codeEl = pre.querySelector('code') || pre;
      var lang = detectLangClass(codeEl) || detectLangClass(pre);
      wrapCodeBlock(pre, codeEl, lang);
    });

    initScrollableAffordance();
  }

  /* ── Touch & Keyboard Spoiler Reveal (with multi-line wrap hit fallback) ── */
  function initSpoilers() {
    var spoilers = document.querySelectorAll('.post-body .spoiler');
    if (!spoilers.length) return;
    spoilers.forEach(function (sp) {
      function toggle() {
        var on = sp.classList.toggle('is-revealed');
        sp.setAttribute('aria-expanded', String(on));
      }
      sp.addEventListener('click', toggle);
      sp.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          toggle();
        }
      });
      var host = sp.parentElement;
      if (host) {
        host.addEventListener('click', function (e) {
          if (e.target !== host) return;
          var r = sp.getBoundingClientRect();
          if (e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom) {
            toggle();
          }
        });
      }
    });
  }

  /* ── Image Lightbox (Accessible Dialog + Focus Management + Gallery Prev/Next) ── */
  function initLightbox() {
    var targets = Array.from(document.querySelectorAll('.post-body img, img.post-cover'));
    if (!targets.length) return;

    var lb = document.createElement('div');
    lb.className = 'img-lightbox';
    lb.setAttribute('role', 'dialog');
    lb.setAttribute('aria-modal', 'true');
    lb.setAttribute('aria-label', '图片预览');
    lb.setAttribute('aria-hidden', 'true');
    if ('inert' in lb) lb.inert = true;
    lb.innerHTML =
      '<div class="img-lightbox-backdrop" aria-hidden="true"></div>' +
      '<figure class="img-lightbox-panel">' +
      '<div class="img-lightbox-bar">' +
      '<span class="img-lightbox-counter" aria-live="polite"></span>' +
      '<div class="img-lightbox-actions">' +
      '<button type="button" class="img-lightbox-btn img-lightbox-prev" aria-label="上一张" title="上一张">&lsaquo;</button>' +
      '<button type="button" class="img-lightbox-btn img-lightbox-next" aria-label="下一张" title="下一张">&rsaquo;</button>' +
      '<button type="button" class="img-lightbox-btn img-lightbox-close" aria-label="关闭预览" title="关闭">&times;</button>' +
      '</div></div>' +
      '<figcaption class="img-lightbox-caption"></figcaption>' +
      '</figure>';
    document.body.appendChild(lb);

    var panelEl = lb.querySelector('.img-lightbox-panel');
    var imgEl = null;
    var capEl = lb.querySelector('.img-lightbox-caption');
    var counterEl = lb.querySelector('.img-lightbox-counter');
    var prevBtn = lb.querySelector('.img-lightbox-prev');
    var nextBtn = lb.querySelector('.img-lightbox-next');
    var closeBtn = lb.querySelector('.img-lightbox-close');
    var backdrop = lb.querySelector('.img-lightbox-backdrop');

    var activeIndex = -1;
    var triggerEl = null;
    var touchStartX = null;
    var lbOpen = false;

    function showAt(idx) {
      if (!targets.length) return;
      activeIndex = (idx + targets.length) % targets.length;
      var srcImg = targets[activeIndex];
      var full = srcImg.currentSrc || srcImg.src;
      if (!full) return;
      if (!imgEl && panelEl) {
        imgEl = document.createElement('img');
        imgEl.className = 'img-lightbox-img';
        imgEl.alt = '';
        panelEl.insertBefore(imgEl, capEl);
      }
      if (imgEl) {
        imgEl.src = full;
        imgEl.alt = srcImg.alt || '';
      }
      capEl.textContent = srcImg.alt || '';
      capEl.hidden = !srcImg.alt;

      var multi = targets.length > 1;
      prevBtn.hidden = !multi;
      nextBtn.hidden = !multi;
      counterEl.textContent = multi ? ((activeIndex + 1) + ' / ' + targets.length) : '';
    }

    function openAt(idx, opener) {
      triggerEl = opener || document.activeElement;
      showAt(idx);
      lbOpen = true;
      lb.classList.add('is-open');
      lb.setAttribute('aria-hidden', 'false');
      if ('inert' in lb) lb.inert = false;
      document.body.classList.add('lightbox-open');
      closeBtn.focus();
    }

    function close() {
      if (!lbOpen) return;
      lbOpen = false;
      lb.classList.remove('is-open');
      lb.setAttribute('aria-hidden', 'true');
      if ('inert' in lb) lb.inert = true;
      document.body.classList.remove('lightbox-open');
      if (triggerEl && typeof triggerEl.focus === 'function') {
        triggerEl.focus();
      }
      triggerEl = null;
    }

    backdrop.addEventListener('click', close);
    closeBtn.addEventListener('click', close);
    prevBtn.addEventListener('click', function () { showAt(activeIndex - 1); });
    nextBtn.addEventListener('click', function () { showAt(activeIndex + 1); });

    lb.addEventListener('touchstart', function (e) {
      if (e.touches && e.touches.length === 1) touchStartX = e.touches[0].clientX;
    }, { passive: true });
    lb.addEventListener('touchend', function (e) {
      if (touchStartX === null || targets.length <= 1) return;
      var dx = (e.changedTouches && e.changedTouches[0] ? e.changedTouches[0].clientX : touchStartX) - touchStartX;
      touchStartX = null;
      if (Math.abs(dx) > 48) showAt(activeIndex + (dx < 0 ? 1 : -1));
    }, { passive: true });

    document.addEventListener('keydown', function (e) {
      if (!lbOpen) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        close();
      } else if (e.key === 'ArrowLeft' && targets.length > 1) {
        e.preventDefault();
        showAt(activeIndex - 1);
      } else if (e.key === 'ArrowRight' && targets.length > 1) {
        e.preventDefault();
        showAt(activeIndex + 1);
      } else if (e.key === 'Tab') {
        var focusables = Array.from(lb.querySelectorAll('button:not([hidden])'));
        if (!focusables.length) return;
        var first = focusables[0];
        var last = focusables[focusables.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    });

    targets.forEach(function (img, idx) {
      img.classList.add('img-zoomable');
      img.setAttribute('tabindex', '0');
      img.setAttribute('role', 'button');
      if (!img.getAttribute('aria-label')) {
        img.setAttribute('aria-label', (img.alt ? ('放大预览：' + img.alt) : '放大预览图片'));
      }
      img.addEventListener('click', function () { openAt(idx, img); });
      img.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          openAt(idx, img);
        }
      });
    });
  }

  /* ── Post Reading Progress + Desktop Borderless TOC + Narrow Floating Drawer ── */
  function initPostReading() {
    var bar = document.getElementById('read-progress');
    var aside = document.querySelector('.post-toc-aside');
    var desktopItems = aside ? Array.from(aside.querySelectorAll('.toc-item')) : [];
    var drawer = document.getElementById('toc-drawer');
    var drawerItems = drawer ? Array.from(drawer.querySelectorAll('.toc-item')) : [];
    var fab = document.getElementById('toc-fab');
    var drawerClose = document.getElementById('toc-drawer-close');
    var tocFloating = document.getElementById('toc-floating');
    var tocBackdrop = document.getElementById('toc-backdrop');
    var slug = document.querySelector('.toc-slug');
    if (!bar && !desktopItems.length && !drawerItems.length) return;

    var sourceItems = desktopItems.length ? desktopItems : drawerItems;
    var sections = sourceItems.map(function (el, i) {
      var id = (el.getAttribute('href') || '').slice(1);
      return {
        id: id,
        desktopEl: desktopItems[i] || null,
        drawerEl: drawerItems[i] || null,
        target: document.getElementById(id)
      };
    }).filter(function (s) { return !!s.target; });

    var ticking = false;
    var lastDesktopEl = null;

    function moveSlug(item) {
      if (!slug || !item) return;
      slug.classList.add('on');
      if (!lastDesktopEl) {
        slug.classList.add('instant');
        slug.style.transform = 'translateY(' + item.offsetTop + 'px)';
        slug.style.height = item.offsetHeight + 'px';
        requestAnimationFrame(function () {
          requestAnimationFrame(function () { slug.classList.remove('instant'); });
        });
        return;
      }
      slug.style.transform = 'translateY(' + item.offsetTop + 'px)';
      slug.style.height = item.offsetHeight + 'px';
    }

    function keepVisibleInContainer(container, item) {
      if (!container || !item) return;
      var top = item.offsetTop;
      var bottom = top + item.offsetHeight;
      var viewTop = container.scrollTop;
      var viewBottom = viewTop + container.clientHeight;
      if (top < viewTop + 24) {
        container.scrollTo({ top: Math.max(0, top - 24), behavior: motionReduced() ? 'auto' : 'smooth' });
      } else if (bottom > viewBottom - 24) {
        container.scrollTo({ top: bottom - container.clientHeight + 24, behavior: motionReduced() ? 'auto' : 'smooth' });
      }
    }

    function update() {
      ticking = false;
      var doc = document.documentElement;
      if (bar) {
        var max = doc.scrollHeight - doc.clientHeight;
        var scrollY = window.scrollY !== undefined ? window.scrollY : (doc.scrollTop || 0);
        var ratio = max > 0 ? Math.max(0, Math.min(1, scrollY / max)) : 0;
        bar.style.width = (ratio * 100) + '%';
        if (faviconCtl) faviconCtl.setProgress(ratio);
      }
      if (sections.length) {
        var active = sections[0];
        for (var i = 0; i < sections.length; i++) {
          if (sections[i].target.getBoundingClientRect().top < 120) active = sections[i];
        }
        desktopItems.forEach(function (el) { el.classList.toggle('active', el === active.desktopEl); });
        drawerItems.forEach(function (el) { el.classList.toggle('active', el === active.drawerEl); });
        if (active.desktopEl && active.desktopEl !== lastDesktopEl) {
          moveSlug(active.desktopEl);
          if (aside && aside.offsetParent !== null) {
            keepVisibleInContainer(aside, active.desktopEl);
          }
          lastDesktopEl = active.desktopEl;
        }
      }
    }

    function onScroll() {
      if (!ticking) {
        ticking = true;
        requestAnimationFrame(update);
      }
    }

    // Floating TOC Drawer (<1240px, bidirectional state-class transition + inert)
    if (fab && drawer) {
      var drawerOpen = false;
      drawer.setAttribute('aria-hidden', 'true');
      if ('inert' in drawer) drawer.inert = true;

      function setDrawerOpen(open, restoreFocus) {
        drawerOpen = !!open;
        if (tocFloating) tocFloating.classList.toggle('is-open', drawerOpen);
        drawer.classList.toggle('is-open', drawerOpen);
        drawer.setAttribute('aria-hidden', String(!drawerOpen));
        if ('inert' in drawer) drawer.inert = !drawerOpen;
        fab.setAttribute('aria-expanded', String(drawerOpen));
        if (drawerOpen) {
          var activeItem = drawer.querySelector('.toc-item.active') || drawer.querySelector('.toc-item');
          var list = drawer.querySelector('.toc-drawer-list');
          if (activeItem) {
            if (list) keepVisibleInContainer(list, activeItem);
            activeItem.focus();
          } else if (drawerClose) {
            drawerClose.focus();
          }
        } else if (restoreFocus) {
          fab.focus();
        }
      }

      fab.addEventListener('click', function () {
        setDrawerOpen(!drawerOpen, false);
      });
      if (drawerClose) {
        drawerClose.addEventListener('click', function () { setDrawerOpen(false, true); });
      }
      if (tocBackdrop) {
        tocBackdrop.addEventListener('click', function () { setDrawerOpen(false, false); });
      }
      drawerItems.forEach(function (link) {
        link.addEventListener('click', function () { setDrawerOpen(false, false); });
      });
      document.addEventListener('click', function (e) {
        if (drawerOpen && tocFloating && !tocFloating.contains(e.target)) {
          setDrawerOpen(false, false);
        }
      });
      document.addEventListener('keydown', function (e) {
        if (e.key === 'Escape' && drawerOpen) {
          e.preventDefault();
          setDrawerOpen(false, true);
        }
      });
    }

    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', function () { lastDesktopEl = null; onScroll(); }, { passive: true });
    onFontsSettled(function () { lastDesktopEl = null; update(); });
    update();
  }

  /* ── Writing Archive Live Search, Budding Droplet Clear, Category Filter & Cross-Page Index ── */
  function initWritingFilter(filterLens) {
    var searchInput = document.getElementById('writing-search');
    var searchWrap = document.getElementById('writing-search-wrap');
    var searchClear = document.getElementById('writing-search-clear');
    var pills = Array.from(document.querySelectorAll('.filter-pill[data-filter-cat]'));
    var listEl = document.getElementById('writing-list');
    var resultsEl = document.getElementById('writing-search-results');
    var paginationEl = document.getElementById('writing-pagination');
    var rows = Array.from(document.querySelectorAll('.writing-row'));
    var groups = Array.from(document.querySelectorAll('.year-group'));
    var emptyEl = document.getElementById('writing-empty');
    var countEl = document.getElementById('writing-count');
    var indexEl = document.getElementById('spica-archive-index');
    if (!rows.length || (!searchInput && !pills.length)) return;

    function syncSearchDroplet() {
      if (!searchWrap || !searchInput) return;
      var hasVal = searchInput.value.trim().length > 0;
      searchWrap.classList.toggle('has-query', hasVal);
      if (searchClear) searchClear.setAttribute('tabindex', hasVal ? '0' : '-1');
    }

    var fullIndex = null;
    if (indexEl) {
      try { fullIndex = JSON.parse(indexEl.textContent || '[]'); } catch (e) {}
    }

    var totalCount = countEl ? Number(countEl.dataset.total || rows.length) : rows.length;
    var activeCat = 'all';

    function updateCount(visible, filtering) {
      if (!countEl) return;
      countEl.textContent = filtering ? (visible + ' / ' + totalCount + ' 篇') : (totalCount + ' 篇');
    }

    function renderIndexMatches(matches) {
      if (!resultsEl) return;
      resultsEl.innerHTML = '';
      var byYear = {};
      matches.forEach(function (p) {
        (byYear[p.year] = byYear[p.year] || []).push(p);
      });
      Object.keys(byYear).sort(function (a, b) { return Number(b) - Number(a); }).forEach(function (y) {
        var sec = document.createElement('section');
        sec.className = 'year-group';
        var lbl = document.createElement('div');
        lbl.className = 'year-label';
        lbl.textContent = y;
        sec.appendChild(lbl);

        byYear[y].forEach(function (p) {
          var a = document.createElement('a');
          a.href = p.url;
          a.className = 'writing-row';
          var t = document.createElement('span');
          t.className = 'writing-row-title';
          t.textContent = p.title;
          var r = document.createElement('span');
          r.className = 'writing-row-right';
          if (p.firstCat) {
            var c = document.createElement('span');
            c.className = 'writing-row-cat';
            c.textContent = p.firstCat;
            r.appendChild(c);
          }
          var tm = document.createElement('time');
          tm.dateTime = p.date;
          tm.textContent = p.date;
          r.appendChild(tm);
          a.appendChild(t);
          a.appendChild(r);
          sec.appendChild(a);
        });
        resultsEl.appendChild(sec);
      });
    }

    function apply() {
      var q = (searchInput ? searchInput.value : '').trim().toLowerCase();
      var isFiltering = !!q || activeCat !== 'all';

      if (fullIndex && resultsEl && listEl) {
        if (!isFiltering) {
          resultsEl.hidden = true;
          listEl.hidden = false;
          if (paginationEl) paginationEl.hidden = false;
          if (emptyEl) emptyEl.hidden = true;
          updateCount(totalCount, false);
          return;
        }
        var matches = fullIndex.filter(function (p) {
          var okSearch = !q || p.search.indexOf(q) !== -1;
          var okCat = activeCat === 'all' || (p.cats && p.cats.indexOf(activeCat) !== -1);
          return okSearch && okCat;
        });
        listEl.hidden = true;
        if (paginationEl) paginationEl.hidden = true;
        renderIndexMatches(matches);
        resultsEl.hidden = matches.length === 0;
        if (emptyEl) emptyEl.hidden = matches.length > 0;
        updateCount(matches.length, true);
        return;
      }

      var visibleTotal = 0;
      rows.forEach(function (row) {
        var text = (row.dataset.search || row.textContent || '').toLowerCase();
        var cats = (row.dataset.cats || '').split('|').filter(Boolean);
        var okSearch = !q || text.indexOf(q) !== -1;
        var okCat = activeCat === 'all' || cats.indexOf(activeCat) !== -1;
        var show = okSearch && okCat;
        row.hidden = !show;
        if (show) visibleTotal++;
      });

      groups.forEach(function (g) {
        var hasVisible = Array.from(g.querySelectorAll('.writing-row')).some(function (r) { return !r.hidden; });
        g.hidden = !hasVisible;
      });

      if (emptyEl) emptyEl.hidden = visibleTotal > 0;
      updateCount(visibleTotal, isFiltering);
    }

    if (searchInput) {
      var slashArmedUntil = 0;
      searchInput.addEventListener('beforeinput', function (e) {
        if (slashArmedUntil && performance.now() <= slashArmedUntil && e.data === '/') {
          e.preventDefault();
          slashArmedUntil = 0;
        }
      });
      searchInput.addEventListener('input', function () {
        if (slashArmedUntil && performance.now() <= slashArmedUntil && searchInput.value === '/') {
          searchInput.value = '';
          slashArmedUntil = 0;
        }
        syncSearchDroplet();
        apply();
      });
      searchInput.addEventListener('keydown', function (e) {
        if (e.key === 'Escape') {
          if (searchInput.value) {
            e.preventDefault();
            searchInput.value = '';
            syncSearchDroplet();
            apply();
          } else {
            searchInput.blur();
          }
        }
      });
      if (searchClear) {
        searchClear.addEventListener('click', function () {
          searchInput.value = '';
          syncSearchDroplet();
          apply();
          searchInput.focus();
        });
      }
      document.addEventListener('keydown', function (e) {
        if (e.defaultPrevented || e.key !== '/' || e.metaKey || e.ctrlKey || e.altKey) return;
        var tag = document.activeElement && document.activeElement.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (document.activeElement && document.activeElement.isContentEditable)) return;
        e.preventDefault();
        slashArmedUntil = performance.now() + 140;
        searchInput.focus();
      });
      document.addEventListener('keyup', function (e) {
        if (e.key === '/') slashArmedUntil = 0;
      });
      syncSearchDroplet();
    }

    pills.forEach(function (btn) {
      btn.addEventListener('click', function () {
        activeCat = btn.dataset.filterCat || 'all';
        pills.forEach(function (b) {
          var active = b === btn;
          b.classList.toggle('is-active', active);
          b.setAttribute('aria-pressed', String(active));
        });
        if (filterLens && typeof filterLens.syncActive === 'function') {
          filterLens.syncActive(btn);
        }
        apply();
      });
    });
  }

  /* ── Liquid Glass Damped Spring Physics & Traveling Capsule Lens (Strict Idle-Zero) ── */
  function stepDampedSpring(s, target, spec, dt, eps, velEps) {
    var f = -spec.omega * spec.omega * (s.x - target) - 2 * spec.zeta * spec.omega * s.v;
    s.v += f * dt;
    s.x += s.v * dt;
    if (Math.abs(s.x - target) < eps && Math.abs(s.v) < velEps) {
      s.x = target;
      s.v = 0;
      return false;
    }
    return true;
  }

  function initGlassLensTrack(container, itemSelector, opts) {
    if (!container) return null;
    var items = Array.from(container.querySelectorAll(itemSelector));
    if (!items.length) return null;

    opts = opts || {};
    var activeClass = opts.activeClass || 'is-active';
    var lens = document.createElement('span');
    lens.className = 'lg-lens' + (opts.accent ? ' is-accent' : '');
    lens.setAttribute('aria-hidden', 'true');
    container.insertBefore(lens, container.firstChild);
    container.setAttribute('data-lg-lens-ready', '1');

    var activeEl = items.find(function (el) { return el.classList.contains(activeClass); }) || null;
    var hoverEl = null;
    var targetEl = activeEl;
    var initialized = false;
    var rafId = 0;
    var lastTime = 0;

    var sx = { x: 0, v: 0 };
    var sy = { x: 0, v: 0 };
    var sw = { x: 0, v: 0 };
    var sh = { x: 0, v: 0 };
    var tx = 0, ty = 0, tw = 0, th = 0;

    function measure(el) {
      if (!el) return null;
      var cr = container.getBoundingClientRect();
      var er = el.getBoundingClientRect();
      if (!er.width || !er.height) return null;
      return { x: er.left - cr.left, y: er.top - cr.top, w: er.width, h: er.height };
    }

    function applyLensDom(stretchX, stretchY) {
      lens.style.width = sw.x.toFixed(2) + 'px';
      lens.style.height = sh.x.toFixed(2) + 'px';
      lens.style.transform =
        'translate3d(' + sx.x.toFixed(2) + 'px,' + sy.x.toFixed(2) + 'px,0) ' +
        'scale(' + stretchX.toFixed(4) + ',' + stretchY.toFixed(4) + ')';
    }

    function tick(now) {
      var dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;

      // Shared SPICA_MOTION jelly-geek physics (same travel + out-of-phase width/height as Portal WebGL2)
      var mx = stepDampedSpring(sx, tx, SPICA_MOTION.travel, dt, SPICA_MOTION.pxEps, SPICA_MOTION.pxVelEps);
      var my = stepDampedSpring(sy, ty, SPICA_MOTION.travel, dt, SPICA_MOTION.pxEps, SPICA_MOTION.pxVelEps);
      var mw = stepDampedSpring(sw, tw, SPICA_MOTION.hoverX, dt, SPICA_MOTION.pxEps, SPICA_MOTION.pxVelEps);
      var mh = stepDampedSpring(sh, th, SPICA_MOTION.hoverY, dt, SPICA_MOTION.pxEps, SPICA_MOTION.pxVelEps);

      var speed = Math.abs(sx.v);
      var stretchX = 1 + Math.min(0.09, speed * 0.00016);
      var stretchY = 1 / Math.sqrt(stretchX);
      applyLensDom(stretchX, stretchY);

      if (mx || my || mw || mh) {
        rafId = requestAnimationFrame(tick);
      } else {
        applyLensDom(1, 1);
        rafId = 0;
      }
    }

    function moveTo(el, snap) {
      targetEl = el || null;
      if (!targetEl) {
        lens.classList.remove('is-visible');
        return;
      }
      var m = measure(targetEl);
      if (!m) return;
      tx = m.x; ty = m.y; tw = m.w; th = m.h;
      lens.classList.add('is-visible');

      if (!initialized || snap || motionReduced()) {
        initialized = true;
        sx.x = tx; sx.v = 0;
        sy.x = ty; sy.v = 0;
        sw.x = tw; sw.v = 0;
        sh.x = th; sh.v = 0;
        if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
        applyLensDom(1, 1);
        return;
      }

      if (!rafId) {
        lastTime = performance.now();
        rafId = requestAnimationFrame(tick);
      }
    }

    items.forEach(function (el) {
      el.addEventListener('pointerenter', function () {
        hoverEl = el;
        moveTo(el, false);
      });
      el.addEventListener('focus', function () {
        hoverEl = el;
        moveTo(el, false);
      });
    });

    // If pointer moves onto a sibling control inside the container (e.g. theme toggle), return lens to active item
    Array.from(container.children).forEach(function (child) {
      if (child === lens || items.indexOf(child) !== -1) return;
      child.addEventListener('pointerenter', function () {
        hoverEl = null;
        lens.style.setProperty('--lg-glint-op', '0');
        moveTo(activeEl, false);
      });
    });

    container.addEventListener('pointermove', function (e) {
      var lr = lens.getBoundingClientRect();
      if (!lr.width || !lr.height) return;
      var rx = ((e.clientX - lr.left) / lr.width) * 100;
      var ry = ((e.clientY - lr.top) / lr.height) * 100;
      lens.style.setProperty('--lg-mx', rx.toFixed(1) + '%');
      lens.style.setProperty('--lg-my', ry.toFixed(1) + '%');
      lens.style.setProperty('--lg-glint-op', '1');
    }, { passive: true });

    container.addEventListener('pointerleave', function () {
      hoverEl = null;
      lens.style.setProperty('--lg-glint-op', '0');
      moveTo(activeEl, false);
    });

    container.addEventListener('focusout', function () {
      setTimeout(function () {
        if (!container.contains(document.activeElement)) {
          hoverEl = null;
          moveTo(activeEl, false);
        }
      }, 0);
    });

    function resync() {
      if (targetEl) moveTo(targetEl, !hoverEl);
    }

    window.addEventListener('resize', resync, { passive: true });
    onFontsSettled(resync);
    if (typeof ResizeObserver === 'function') {
      var ro = new ResizeObserver(resync);
      ro.observe(container);
      items.forEach(function (el) { ro.observe(el); });
    }
    if (activeEl) moveTo(activeEl, true);

    return {
      syncActive: function (nextActive, snap) {
        activeEl = nextActive || null;
        if (!hoverEl || hoverEl === activeEl) {
          moveTo(activeEl, !!snap);
        }
      }
    };
  }

  function initTactileGelControls() {
    var clearDrop = document.getElementById('writing-search-clear');
    if (clearDrop) {
      clearDrop.addEventListener('pointermove', function (e) {
        var r = clearDrop.getBoundingClientRect();
        if (!r.width || !r.height) return;
        clearDrop.style.setProperty('--lg-mx', (((e.clientX - r.left) / r.width) * 100).toFixed(1) + '%');
        clearDrop.style.setProperty('--lg-my', (((e.clientY - r.top) / r.height) * 100).toFixed(1) + '%');
      }, { passive: true });
    }

    if (motionReduced()) return;
    var finePointer = window.matchMedia && window.matchMedia('(hover: hover) and (pointer: fine)').matches;

    var els = Array.from(document.querySelectorAll(
      '#inner-theme-toggle, #toc-fab, .action-link, .code-copy-btn, .taxonomy-item, .page-btn:not(.is-disabled), .toc-drawer-close, .img-lightbox-btn'
    ));
    if (!els.length) return;

    var activeStates = new Set();
    var downStates = new Set();
    var rafId = 0;
    var lastTime = 0;

    function tickAll(now) {
      var dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;

      activeStates.forEach(function (st) {
        // Unified SPICA_MOTION jelly-geek springs (out-of-phase hover X/Y + press + pull)
        var a = stepDampedSpring(st.hx, st.thx, SPICA_MOTION.hoverX, dt, SPICA_MOTION.unitEps, SPICA_MOTION.unitVelEps);
        var b = stepDampedSpring(st.hy, st.thy, SPICA_MOTION.hoverY, dt, SPICA_MOTION.unitEps, SPICA_MOTION.unitVelEps);
        var c = stepDampedSpring(st.pr, st.tpr, SPICA_MOTION.press, dt, SPICA_MOTION.unitEps, SPICA_MOTION.unitVelEps);
        var d = stepDampedSpring(st.px, st.tpx, SPICA_MOTION.pull, dt, SPICA_MOTION.pxEps, SPICA_MOTION.pxVelEps);
        var e = stepDampedSpring(st.py, st.tpy, SPICA_MOTION.pull, dt, SPICA_MOTION.pxEps, SPICA_MOTION.pxVelEps);

        var pressScale = 1 - SPICA_MOTION.pressSquish * st.pr.x;
        var sx = (1 + SPICA_MOTION.hoverSwellX * st.hx.x) * pressScale;
        var sy = (1 + SPICA_MOTION.hoverSwellY * st.hy.x) * pressScale;
        var tx = st.px.x;
        var ty = st.py.x;

        var settled = !a && !b && !c && !d && !e;
        var atRest = st.thx === 0 && st.thy === 0 && st.tpr === 0 && st.tpx === 0 && st.tpy === 0;
        if (settled && atRest) {
          st.el.style.transform = '';
          activeStates.delete(st);
        } else {
          st.el.style.transform =
            'translate3d(' + tx.toFixed(2) + 'px,' + ty.toFixed(2) + 'px,0) ' +
            'scale(' + sx.toFixed(4) + ',' + sy.toFixed(4) + ')';
          if (settled) activeStates.delete(st);
        }
      });

      if (activeStates.size > 0) {
        rafId = requestAnimationFrame(tickAll);
      } else {
        rafId = 0;
      }
    }

    function wake(st) {
      activeStates.add(st);
      if (!rafId) {
        lastTime = performance.now();
        rafId = requestAnimationFrame(tickAll);
      }
    }

    function releaseAllDown() {
      if (!downStates.size) return;
      downStates.forEach(function (st) {
        st.down = false;
        st.tpr = 0;
        st.tpx = 0;
        st.tpy = 0;
        wake(st);
      });
      downStates.clear();
    }
    window.addEventListener('pointerup', releaseAllDown, { passive: true });
    window.addEventListener('pointercancel', releaseAllDown, { passive: true });

    els.forEach(function (el) {
      el.setAttribute('data-lg-gel', '1');
      var st = {
        el: el,
        hx: { x: 0, v: 0 }, hy: { x: 0, v: 0 },
        pr: { x: 0, v: 0 }, px: { x: 0, v: 0 }, py: { x: 0, v: 0 },
        thx: 0, thy: 0, tpr: 0, tpx: 0, tpy: 0,
        down: false, ox: 0, oy: 0
      };
      el._spicaPulse = function () {
        st.hx.v += 9.5;
        st.hy.v -= 7.0;
        wake(st);
      };

      if (finePointer) {
        el.addEventListener('pointerenter', function () {
          st.thx = 1;
          st.thy = 1;
          wake(st);
        });
        el.addEventListener('pointermove', function (e) {
          var r = el.getBoundingClientRect();
          if (r.width && r.height) {
            el.style.setProperty('--lg-mx', (((e.clientX - r.left) / r.width) * 100).toFixed(1) + '%');
            el.style.setProperty('--lg-my', (((e.clientY - r.top) / r.height) * 100).toFixed(1) + '%');
          }
          if (st.down) {
            st.tpx = Math.tanh((e.clientX - st.ox) / 24) * 3.5;
            st.tpy = Math.tanh((e.clientY - st.oy) / 24) * 3.0;
            wake(st);
          }
        }, { passive: true });
        el.addEventListener('pointerleave', function () {
          st.thx = 0;
          st.thy = 0;
          if (st.down) {
            st.down = false;
            downStates.delete(st);
            st.tpr = 0;
            st.tpx = 0;
            st.tpy = 0;
          }
          wake(st);
        });
      }

      el.addEventListener('pointerdown', function (e) {
        if (e.button !== 0 && e.pointerType !== 'touch') return;
        st.down = true;
        downStates.add(st);
        st.ox = e.clientX;
        st.oy = e.clientY;
        st.tpr = 1;
        wake(st);
      });
    });
  }

  /* ── Busuanzi Counters (hidden by default for zero CLS; revealed only when populated) ── */
  function initCounter(cfg) {
    if (!cfg || !cfg.enable || cfg.provider !== 'busuanzi' || !cfg.script) return;
    var pageContainer = document.getElementById('busuanzi_container_page_pv');
    var siteContainer = document.getElementById('busuanzi_container_site_pv');
    if (!pageContainer && !siteContainer) return;

    var h = window.location.hostname;
    if (h === 'localhost' || h === '127.0.0.1' || h === '::1') return;

    function watchValue(valId, container) {
      var valEl = document.getElementById(valId);
      if (!valEl || !container || typeof MutationObserver !== 'function') return;
      var obs = new MutationObserver(function () {
        if (/\d/.test(valEl.textContent || '')) {
          container.hidden = false;
          obs.disconnect();
        }
      });
      obs.observe(valEl, { childList: true, characterData: true, subtree: true });
    }

    watchValue('busuanzi_value_page_pv', pageContainer);
    watchValue('busuanzi_value_site_pv', siteContainer);

    var s = document.createElement('script');
    s.async = true;
    s.src = cfg.script;
    document.head.appendChild(s);
  }

  /* ── Live OS prefers-color-scheme Sync (active when pref === "system") ── */
  function bindSystemThemeSync() {
    if (!systemDarkMedia) return;
    var onSchemeChange = function () {
      var pref = document.documentElement.getAttribute('data-theme-pref') || 'system';
      if (pref !== 'system') return;
      var resolved = applyColorMode('system');
      if (activePortalEngine) activePortalEngine.setInnerTheme(resolved);
    };
    if (typeof systemDarkMedia.addEventListener === 'function') {
      systemDarkMedia.addEventListener('change', onSchemeChange);
    } else if (typeof systemDarkMedia.addListener === 'function') {
      systemDarkMedia.addListener(onSchemeChange);
    }
  }

  /* ── Entrypoint ── */
  window.initSpica = function (cfg) {
    cfg = cfg || {};
    var pref = getSavedThemePref(cfg.themeMode || 'system');
    var resolved = applyColorMode(pref);
    bindSystemThemeSync();
    faviconCtl = createFaviconController();
    window.spicaFavicon = faviconCtl;

    var innerThemeBtn = document.getElementById('inner-theme-toggle');
    if (innerThemeBtn) {
      innerThemeBtn.addEventListener('click', function () {
        toggleColorMode(innerThemeBtn);
      });
    }

    if (document.body.classList.contains('is-portal')) {
      initPortal(resolved);
    } else {
      initGlassLensTrack(document.querySelector('.inner-links'), 'a.inner-link', { activeClass: 'is-current', accent: false });
      var filterLens = initGlassLensTrack(document.querySelector('.filter-pills'), '.filter-pill', { activeClass: 'is-active', accent: true });
      initCodeBlocks();
      initSpoilers();
      initLightbox();
      initPostReading();
      initWritingFilter(filterLens);
      initTactileGelControls();
      initCounter(cfg.counter);
    }
  };
})();
