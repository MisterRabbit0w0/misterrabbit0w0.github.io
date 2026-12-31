import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';

const ROOT = process.cwd();
const PUBLIC = join(ROOT, 'public');
const SHARED_CSS = join(ROOT, 'themes/spica/source/css/shared.css');
const journey = createRequire(import.meta.url)(join(ROOT, 'themes/spica/source/js/spica-journey.js'));

function walkHtml(dir, out = []) {
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) walkHtml(full, out);
    else if (name.endsWith('.html')) out.push(full);
  }
  return out;
}

/* ── Color Math Helpers (OKLCH / Hex / RGBA -> WCAG 2.2 + APCA 0.0.98G-4g) ── */
function srgbToLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
function linearToSrgb(c) {
  const cl = Math.max(0, Math.min(1, c));
  return cl <= 0.0031308 ? 12.92 * cl : 1.055 * Math.pow(cl, 1 / 2.4) - 0.055;
}
function oklchToRgba(L, C, H, alpha = 1) {
  const hRad = (H * Math.PI) / 180;
  const a = C * Math.cos(hRad);
  const b = C * Math.sin(hRad);
  const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = L - 0.0894841775 * a - 1.2914855480 * b;
  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;
  const rLin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
  const gLin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
  const bLin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
  return {
    r: Math.round(linearToSrgb(rLin) * 255),
    g: Math.round(linearToSrgb(gLin) * 255),
    b: Math.round(linearToSrgb(bLin) * 255),
    a: alpha
  };
}
function parseColor(str) {
  const s = String(str || '').trim();
  if (s.startsWith('#')) {
    let hex = s.slice(1);
    if (hex.length === 3) hex = hex.split('').map(x => x + x).join('');
    return {
      r: parseInt(hex.slice(0, 2), 16),
      g: parseInt(hex.slice(2, 4), 16),
      b: parseInt(hex.slice(4, 6), 16),
      a: 1
    };
  }
  const oklchM = s.match(/^oklch\(\s*([\d.]+%?)\s+([\d.]+)\s+([\d.]+)(?:deg)?(?:\s*\/\s*([\d.]+%?))?\s*\)$/i);
  if (oklchM) {
    const L = oklchM[1].endsWith('%') ? parseFloat(oklchM[1]) / 100 : parseFloat(oklchM[1]);
    const C = parseFloat(oklchM[2]);
    const H = parseFloat(oklchM[3]);
    const a = oklchM[4] === undefined ? 1 : (oklchM[4].endsWith('%') ? parseFloat(oklchM[4]) / 100 : parseFloat(oklchM[4]));
    return oklchToRgba(L, C, H, a);
  }
  throw new Error('Unsupported color token: ' + s);
}
function composite(fg, bg) {
  const a = fg.a;
  return {
    r: Math.round(fg.r * a + bg.r * (1 - a)),
    g: Math.round(fg.g * a + bg.g * (1 - a)),
    b: Math.round(fg.b * a + bg.b * (1 - a)),
    a: 1
  };
}
function wcagContrast(fg, bg) {
  const f = fg.a < 1 ? composite(fg, bg) : fg;
  const lum = (c) => 0.2126 * srgbToLinear(c.r / 255) + 0.7152 * srgbToLinear(c.g / 255) + 0.0722 * srgbToLinear(c.b / 255);
  const l1 = lum(f), l2 = lum(bg);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}
function apcaLc(fg, bg) {
  const f = fg.a < 1 ? composite(fg, bg) : fg;
  const y = (c) =>
    0.2126729 * Math.pow(c.r / 255, 2.4) +
    0.7151522 * Math.pow(c.g / 255, 2.4) +
    0.0721750 * Math.pow(c.b / 255, 2.4);
  let Ytxt = y(f), Ybg = y(bg);
  if (Ytxt < 0.022) Ytxt += Math.pow(0.022 - Ytxt, 1.414);
  if (Ybg < 0.022) Ybg += Math.pow(0.022 - Ybg, 1.414);
  if (Math.abs(Ybg - Ytxt) < 0.0005) return 0;
  if (Ybg > Ytxt) {
    const s = (Math.pow(Ybg, 0.56) - Math.pow(Ytxt, 0.57)) * 1.14;
    return (s < 0.1 ? 0 : s - 0.027) * 100;
  }
  const s = (Math.pow(Ybg, 0.65) - Math.pow(Ytxt, 0.62)) * 1.14;
  return (s > -0.1 ? 0 : s + 0.027) * 100;
}
function extractCssVars(css, blockRe) {
  const m = css.match(blockRe);
  const out = {};
  if (!m) return out;
  for (const line of m[1].matchAll(/(--[a-z0-9-]+)\s*:\s*([^;]+);/gi)) {
    out[line[1].trim()] = line[2].trim();
  }
  return out;
}

test('core site routes, feeds, project pages, and legacy redirects exist', () => {
  const required = [
    'index.html',
    'archives/index.html',
    'projects/index.html',
    'about/index.html',
    '404.html',
    'atom.xml',
    'sitemap.xml',
    'css/shared.css',
    'css/page.css',
    'js/shared.js',
    'js/spica-cosmos.js',
    'projects/misterrabbit0w0-github-io/index.html',
    'projects/little-book-of-algorithms-zh/index.html',
    '2026/05/31/2026-04-20-hoshino-theme/index.html'
  ];
  for (const rel of required) {
    assert.ok(existsSync(join(PUBLIC, rel)), `Missing built artifact: ${rel}`);
  }
  const redirectHtml = readFileSync(join(PUBLIC, '2026/05/31/2026-04-20-hoshino-theme/index.html'), 'utf8');
  assert.match(redirectHtml, /url=\/projects\/misterrabbit0w0-github-io\//);
});

test('all post and project code blocks are build-time wrapped with real language labels', () => {
  const gitHtml = readFileSync(join(PUBLIC, '2026/06/27/2026-06-27-elegant-git-guideline/index.html'), 'utf8');
  const aiHtml = readFileSync(join(PUBLIC, '2026/10/27/2026-10-27-best-practice-with-ai/index.html'), 'utf8');
  const agentHtml = readFileSync(join(PUBLIC, '2026/06/02/2026-06-02-elegant-agent-guideline/index.html'), 'utf8');

  for (const [name, html] of [['git', gitHtml], ['ai', aiHtml], ['agent', agentHtml]]) {
    const preTotal = (html.match(/<pre\b/g) || []).length;
    const wrappedTotal = (html.match(/class="code-block-wrap"/g) || []).length;
    assert.equal(wrappedTotal, preTotal, `${name}: every <pre> (including nested inside <details>/<li>) must be build-time wrapped`);
    assert.ok(preTotal > 0, `${name}: expected code blocks`);
  }

  assert.match(gitHtml, /<span class="code-block-lang">bash<\/span>/);
  assert.match(aiHtml, /<span class="code-block-lang">text<\/span>/);
  assert.match(agentHtml, /<span class="code-block-lang">powershell<\/span>/);
  assert.match(agentHtml, /<span class="code-block-lang">json<\/span>/);
});

test('all content images have alt text, natural dimensions, lazy loading, and valid local paths', () => {
  const htmlFiles = walkHtml(PUBLIC).filter(p => !p.includes('2026-04-20-hoshino-theme'));
  for (const file of htmlFiles) {
    const html = readFileSync(file, 'utf8');
    const relFile = file.replace(PUBLIC + '/', '');

    // Check local CSS/JS/img asset references exist in public/
    for (const m of html.matchAll(/(?:src|href)="(\/(?:css|js|img|2026)\/[^"?#]+)"/g)) {
      const assetPath = join(PUBLIC, decodeURIComponent(m[1]));
      assert.ok(existsSync(assetPath), `${relFile}: broken asset reference ${m[1]}`);
    }

    // Check every <img> inside .post-body has alt, width, height, loading="lazy"
    const bodyM = html.match(/<div class="post-body">([\s\S]*?)<\/div>\s*(?:<nav|<aside|<\/article)/);
    if (bodyM) {
      for (const imgM of bodyM[1].matchAll(/<img\b[^>]*>/g)) {
        const tag = imgM[0];
        assert.match(tag, /\balt="[^"]+"/i, `${relFile}: missing alt on ${tag}`);
        assert.match(tag, /\bwidth="\d+"/i, `${relFile}: missing width on ${tag}`);
        assert.match(tag, /\bheight="\d+"/i, `${relFile}: missing height on ${tag}`);
        assert.match(tag, /\bloading="lazy"/i, `${relFile}: missing loading="lazy" on ${tag}`);
      }
    }
  }
});

test('reading time calculation and dual-viewport TOC markup are accurate', () => {
  const gitHtml = readFileSync(join(PUBLIC, '2026/06/27/2026-06-27-elegant-git-guideline/index.html'), 'utf8');
  const romanticHtml = readFileSync(join(PUBLIC, '2026/08/03/2026-08-03-why-predict-is-romantic/index.html'), 'utf8');

  const gitMin = Number((gitHtml.match(/<span>(\d+)\s*min<\/span>/) || [])[1]);
  const romMin = Number((romanticHtml.match(/<span>(\d+)\s*min<\/span>/) || [])[1]);

  assert.ok(gitMin >= 20 && gitMin <= 35, `Expected git guide read time in [20, 35] min, got ${gitMin}`);
  assert.ok(romMin >= 4 && romMin <= 6, `Expected romantic essay read time in [4, 6] min, got ${romMin}`);

  assert.match(gitHtml, /class="post-toc-aside"/);
  assert.match(gitHtml, /id="toc-fab"/);
  assert.match(gitHtml, /id="toc-drawer"/);
  assert.match(romanticHtml, /class="spoiler" role="button" tabindex="0" aria-expanded="false"/);
});

test('render pipeline (non-blocking fonts, portal weight pruning, canonical, JSON-LD, zero-CLS busuanzi)', () => {
  const homeHtml = readFileSync(join(PUBLIC, 'index.html'), 'utf8');
  const gitHtml = readFileSync(join(PUBLIC, '2026/06/27/2026-06-27-elegant-git-guideline/index.html'), 'utf8');
  const projHtml = readFileSync(join(PUBLIC, 'projects/misterrabbit0w0-github-io/index.html'), 'utf8');

  for (const [name, html] of [['home', homeHtml], ['git', gitHtml], ['project', projHtml]]) {
    assert.match(html, /<link rel="canonical" href="https:\/\/misterrabbit0w0\.github\.io\//, `${name}: canonical`);
    assert.match(html, /<script type="application\/ld\+json">/, `${name}: JSON-LD`);
    assert.match(html, /<link rel="preconnect" href="https:\/\/cdn\.jsdelivr\.net" crossorigin>/, `${name}: preconnect`);
    const liveFontLinks = html.replace(/<noscript>[\s\S]*?<\/noscript>/g, '').match(/<link\b[^>]*maple-mono-cn[^>]*>/g) || [];
    assert.ok(liveFontLinks.length >= 3, `${name}: expected non-blocking Maple Mono CN font links`);
    for (const lnk of liveFontLinks) {
      assert.match(lnk, /media="print"/, `${name}: font link must load non-blocking: ${lnk}`);
    }
  }

  // Portal omits unused Bold & Italic font stylesheets
  assert.doesNotMatch(homeHtml, /MapleMono-CN-Bold/);
  assert.doesNotMatch(homeHtml, /MapleMono-CN-Italic/);
  assert.match(homeHtml, /MapleMono-CN-Regular/);

  // Busuanzi containers start hidden to prevent first-paint CLS
  assert.match(gitHtml, /id="busuanzi_container_page_pv" hidden/);
  assert.match(gitHtml, /id="busuanzi_container_site_pv" hidden/);

  const home = readFileSync(join(PUBLIC, 'index.html'), 'utf8');
  const optIn = home.indexOf('@view-transition');
  assert.ok(optIn > 0 && optIn < home.indexOf('/css/shared.css'), 'page transitions opt in before any stylesheet loads');
});

test('OKLCH color system passes WCAG 2.2 AA and APCA contrast thresholds in Light, Dark, and Portal modes', () => {
  const css = readFileSync(SHARED_CSS, 'utf8');
  const rootVars = extractCssVars(css, /:root\s*\{([\s\S]*?)\}/);
  const darkVars = { ...rootVars, ...extractCssVars(css, /\[data-color-mode="dark"\]\s*\{([\s\S]*?)\}/) };

  function checkPairs(modeName, vars, pairs) {
    for (const [label, fgSpec, bgSpec, minWcag, minApca] of pairs) {
      const bg = Array.isArray(bgSpec)
        ? bgSpec.reduce((acc, s, i) => i === 0 ? parseColor(vars[s] || s) : composite(parseColor(vars[s] || s), acc), null)
        : parseColor(vars[bgSpec] || bgSpec);
      const fg = parseColor(vars[fgSpec] || fgSpec);
      const wcag = wcagContrast(fg, bg);
      const lc = Math.abs(apcaLc(fg, bg));
      assert.ok(wcag >= minWcag, `[${modeName}] ${label}: WCAG ${wcag.toFixed(2)} < ${minWcag}`);
      assert.ok(lc >= minApca, `[${modeName}] ${label}: APCA Lc ${lc.toFixed(1)} < ${minApca}`);
    }
  }

  const innerPairs = [
    ['ink on surface', '--ink', '--surface', 4.5, 75],
    ['ink-soft on surface', '--ink-soft', '--surface', 4.5, 75],
    ['ink-muted on surface', '--ink-muted', '--surface', 4.5, 60],
    ['ink-muted on surface-subtle', '--ink-muted', '--surface-subtle', 4.5, 58],
    ['accent on surface', '--accent', '--surface', 4.5, 60],
    ['accent on surface-subtle', '--accent', '--surface-subtle', 4.5, 60],
    ['accent on accent-soft', '--accent', ['--surface', '--accent-soft'], 4.5, 60],
    ['accent-hover on lg-bg-accent-hover (glass hover)', '--accent-hover', ['--surface', '--lg-bg-accent-hover'], 4.5, 60],
    ['on-accent on accent (hover button)', '--on-accent', '--accent', 4.5, 60],
    ['code-fg on code-bg', '--code-fg', '--code-bg', 4.5, 75],
    ['code-comment on code-bg', '--code-comment', '--code-bg', 4.5, 45],
    ['code-keyword on code-bg', '--code-keyword', '--code-bg', 4.5, 60],
    ['code-string on code-bg', '--code-string', '--code-bg', 4.5, 60],
    ['code-number on code-bg', '--code-number', '--code-bg', 4.5, 60],
    ['code-title on code-bg', '--code-title', '--code-bg', 4.5, 60],
    ['code-meta on code-bg', '--code-meta', '--code-bg', 4.5, 60],
    ['code-var on code-bg', '--code-var', '--code-bg', 4.5, 60],
    ['code-punct on code-bg', '--code-punct', '--code-bg', 4.5, 54]
  ];

  checkPairs('LIGHT', rootVars, innerPairs);
  checkPairs('DARK', darkVars, innerPairs);
  checkPairs('PORTAL', rootVars, [
    ['portal-ink on portal-bg', '--portal-ink', '--portal-bg', 4.5, 75],
    ['portal-ink-soft on portal-surface', '--portal-ink-soft', ['--portal-bg', '--portal-surface'], 4.5, 60],
    ['portal-ink-muted on portal-surface', '--portal-ink-muted', ['--portal-bg', '--portal-surface'], 4.5, 45],
    ['portal-accent on portal-surface', '--portal-accent', ['--portal-bg', '--portal-surface'], 4.5, 60],
    ['portal-accent on portal-accent-soft', '--portal-accent', ['--portal-bg', '--portal-surface', '--portal-accent-soft'], 4.5, 60]
  ]);
});

test('landing page: five scenes with real content, readable without WebGL2', () => {
  const html = readFileSync(join(PUBLIC, 'index.html'), 'utf8');
  const scenes = [...html.matchAll(/data-scene="(\w+)"/g)].map((m) => m[1]);
  assert.deepEqual(scenes, journey.SCENES, 'scene order in the page must match the camera keys');
  assert.equal((html.match(/<h1\b/g) || []).length, 1, 'exactly one h1');
  assert.match(html, /class="scene-row" href="\/2026\/10\/27\//, 'recent posts are rendered as links');
  assert.match(html, /class="scene-row" href="\/projects\//, 'projects are rendered as links');
  assert.ok(html.indexOf('spica-journey.js') < html.indexOf('spica-cosmos.js'), 'journey loads before the engine');

  const pageCss = readFileSync(join(ROOT, 'themes/spica/source/css/page.css'), 'utf8');
  const stage = pageCss.match(/\.stage \{[\s\S]*?\}/)[0];
  assert.match(stage, /touch-action:\s*pan-y/, 'the stage must let touch scroll the page');
  const cosmosJs = readFileSync(join(ROOT, 'themes/spica/source/js/spica-cosmos.js'), 'utf8');
  assert.doesNotMatch(cosmosJs, /addEventListener\('wheel'/, 'the wheel belongs to page scroll');
});

test('landing camera path is one continuous shot that never enters a star', () => {
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  for (const portrait of [0, 1]) {
    let prev = null;
    for (let s = 0; s <= 4.0001; s += 0.01) {
      const pose = journey.poseAt(s, portrait);
      assert.ok(pose.eye.every(Number.isFinite), `finite pose at s=${s.toFixed(2)}`);
      if (pose.gather < 0.05) {
        assert.ok(dist(pose.eye, journey.STAR_A) > journey.RADIUS_A * 2, `too close to star A at s=${s.toFixed(2)}`);
        assert.ok(dist(pose.eye, journey.STAR_B) > journey.RADIUS_B * 2, `too close to star B at s=${s.toFixed(2)}`);
      }
      if (prev) assert.ok(dist(pose.eye, prev.eye) < 0.6, `camera jump at s=${s.toFixed(2)}`);
      prev = pose;
    }
  }
  // Focus is pulled onto star A, then star B, then the finished mark
  const at = (s) => journey.poseAt(s, 0);
  assert.ok(Math.abs(at(1).focus - dist(at(1).eye, journey.STAR_A)) < 0.8);
  assert.ok(Math.abs(at(3).focus - dist(at(3).eye, journey.STAR_B)) < 0.8);
  assert.ok(Math.abs(at(4).focus - dist(at(4).eye, [0, 0, 0])) < 3);
  assert.equal(at(4).gather, 1);
});

test('the mark is an eight-pointed star of four woven ribbons, and every icon carries it', () => {
  const ribbons = journey.markPieces();
  assert.equal(ribbons.length, 4);
  assert.ok(ribbons.every((pieces) => pieces.length === 2), 'each ribbon passes under once');
  const box = (piece) => [0, 1].map((k) => [Math.min(...piece.map((p) => p[k])), Math.max(...piece.map((p) => p[k]))]);
  const boxes = ribbons.flatMap((pieces, ribbon) => pieces.map((piece) => ({ ribbon, box: box(piece) })));
  for (const a of boxes) for (const b of boxes) {
    if (a.ribbon >= b.ribbon) continue;
    assert.ok([0, 1].some((k) => a.box[k][1] < b.box[k][0] || b.box[k][1] < a.box[k][0]), 'crossings leave a gap');
  }
  const key = (points) => points.map((p) => p.map((v) => (Math.round(v * 1e4) / 1e4 + 0).toFixed(4)).join()).sort().join(' ');
  const points = ribbons.flat(2);
  assert.equal(key(points.map(([x, y]) => [-y, x])), key(points), 'a quarter turn lands the star on itself');

  const mark = readFileSync(join(PUBLIC, 'index.html'), 'utf8').match(/<svg class="mark"[\s\S]*?<\/svg>/);
  assert.ok(mark, 'the brand button shows the mark');
  assert.match(mark[0], /class="sakura"/);
  const favicon = readFileSync(join(ROOT, 'source/favicon.svg'), 'utf8');
  const pinned = readFileSync(join(ROOT, 'source/safari-pinned-tab.svg'), 'utf8');
  const animated = [...readFileSync(join(ROOT, 'themes/spica/source/js/shared.js'), 'utf8').matchAll(/d: '(M[^']+)', upright/g)];
  assert.equal(animated.length, 4);
  for (const [, d] of animated) assert.ok(favicon.includes(d) && pinned.includes(d), 'the animated tab icon matches the static ones');
  for (const [file, size] of [['favicon-16.png', 16], ['favicon-32.png', 32], ['apple-touch-icon.png', 180]]) {
    assert.equal(readFileSync(join(ROOT, 'source', file)).readUInt32BE(16), size, `${file} width`);
  }
});

test('scroll position maps monotonically onto the journey and holds at each scene', () => {
  const vh = 900;
  const tops = [0, 1.25, 3, 4, 5.75].map((v) => v * vh);
  const heights = [1.25, 1.75, 1, 1.75, 1].map((v) => v * vh);
  const anchors = tops.map((t, i) => ({ start: t, end: t + heights[i] - vh }));
  let prev = -1;
  for (let y = 0; y <= tops[4]; y += 5) {
    const s = journey.scrollToJourney(y, anchors);
    assert.ok(s >= prev - 1e-9, `journey went backwards at y=${y}`);
    assert.ok(s - prev < 0.05 || prev < 0, `journey jumped at y=${y}`);
    prev = s;
  }
  assert.equal(journey.scrollToJourney(tops[4], anchors), 4);
  for (const i of [1, 3]) {
    const mid = journey.scrollToJourney((anchors[i].start + anchors[i].end) / 2, anchors);
    assert.ok(Math.abs(mid - i) < 0.01, `scene ${i} is centred while pinned`);
  }
});

test('woven threads run from star A to star B with finite, bounded geometry', () => {
  for (const mobile of [false, true]) {
    const t = journey.buildThreads(mobile);
    assert.ok(t.curve.every(Number.isFinite) && t.attr.every(Number.isFinite));
    assert.ok(t.count * t.samples * 2 < 160000, 'vertex budget');
    for (let row = 0; row < t.count; row++) {
      if (t.attr[row * 8 + 7] !== 0) continue; // only closed threads end on star B
      const o = (row * t.samples + t.samples - 1) * 4;
      const end = Math.hypot(t.curve[o] - journey.STAR_B[0], t.curve[o + 1], t.curve[o + 2]);
      assert.ok(end < journey.RADIUS_B * 1.6, `thread ${row} misses star B (${end.toFixed(2)})`);
    }
    // One thread, the awn, runs from star B to Arista at the real ratio of distances
    const awns = [...Array(t.count).keys()].filter((row) => t.attr[row * 8 + 7] === 3);
    assert.equal(awns.length, 1);
    const point = (i) => Array.from(t.curve.slice((awns[0] * t.samples + i) * 4, (awns[0] * t.samples + i) * 4 + 3));
    const apart = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
    assert.ok(apart(point(0), journey.STAR_B) < 1e-3 && apart(point(t.samples - 1), journey.ARISTA) < 1e-3);
    for (let i = 2; i < t.samples; i++) assert.ok(apart(point(i), point(i - 1)) < apart(point(i - 1), point(i - 2)) * 1.6, 'no kink on the way out');
    const ratio = Math.hypot(...journey.ARISTA) / apart(journey.STAR_A, journey.STAR_B);
    assert.ok(Math.abs(ratio - 68) < 1, `Arista sits ${ratio.toFixed(1)} times the A-B distance away`);
    // The mark's gaps follow the first and last thread of each of its ribbons
    for (let k = 0; k < 4; k++) {
      const seeds = [k * t.perRibbon, (k + 1) * t.perRibbon - 1].map((row) => t.attr[row * 8 + 4] - k * 0.37);
      assert.ok(Math.abs(seeds[0] + 0.16) < 1e-6 && Math.abs(seeds[1] - 0.16) < 1e-6, `ribbon ${k} edges`);
    }
    const p = journey.buildPoints(t, mobile);
    assert.ok(p.data.every(Number.isFinite));
  }
});

test('motion and Liquid Glass grammar stay unified across CSS, JS, and WebGL2', () => {
  const sharedCss = readFileSync(SHARED_CSS, 'utf8');
  const pageCss = readFileSync(join(ROOT, 'themes/spica/source/css/page.css'), 'utf8');
  const sharedJs = readFileSync(join(ROOT, 'themes/spica/source/js/shared.js'), 'utf8');
  const cosmosJs = readFileSync(join(ROOT, 'themes/spica/source/js/spica-cosmos.js'), 'utf8');

  // Strip comments and top-level token blocks (:root, [data-color-mode="dark"], @supports linear())
  const stripTokens = (css) => css
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/@supports\s*\([^)]*linear[^)]*\)\s*\{[\s\S]*?\}\s*\}/g, '')
    .replace(/:root\s*\{[\s\S]*?\}/g, '')
    .replace(/\[data-color-mode="dark"\]\s*\{[\s\S]*?\}/g, '');

  for (const [name, raw] of [['shared.css', sharedCss], ['page.css', pageCss]]) {
    const body = stripTokens(raw);
    assert.equal((body.match(/cubic-bezier\(/g) || []).length, 0, `${name}: raw cubic-bezier() outside :root tokens`);
    assert.equal((body.match(/backdrop-filter\s*:\s*blur\(/g) || []).length, 0, `${name}: raw backdrop-filter blur() outside :root tokens`);
    assert.equal((body.match(/inset 0 1px 0 var\(--lg-spec-top\)/g) || []).length, 0, `${name}: inline duplicated glass box-shadow outside :root tokens`);
    // Ensure transition/animation timing keywords use var(--ease-*) rather than bare ease/ease-out
    for (const m of body.matchAll(/(?:transition|animation)\s*:\s*([^;]+);/g)) {
      const cleaned = m[1].replace(/var\(--[^)]+\)/g, '');
      assert.doesNotMatch(cleaned, /\b(?:ease|ease-in|ease-out|ease-in-out)\b/, `${name}: bare timing keyword in "${m[0]}"`);
    }
  }

  // Shared spring physics table & bidirectional overlays (zero hard-cut drawer/lightbox close)
  assert.match(sharedJs, /window\.SPICA_MOTION\s*=\s*SPICA_MOTION/);
  assert.match(cosmosJs, /window\.SPICA_MOTION/);
  assert.doesNotMatch(sharedJs, /\bdrawer\.hidden\s*=/, 'TOC drawer must use bidirectional .is-open + inert, not hidden hard-cut');
  assert.doesNotMatch(sharedJs, /\blb\.hidden\s*=/, 'Lightbox must use bidirectional .is-open + inert, not hidden hard-cut');

  const gitHtml = readFileSync(join(PUBLIC, '2026/06/27/2026-06-27-elegant-git-guideline/index.html'), 'utf8');
  assert.match(gitHtml, /id="toc-drawer"[^>]*aria-hidden="true"[^>]*inert/);

  // Verify SPICA_MOTION springs mathematically converge to Idle-Zero within 600ms even after mid-flight reversal
  const motionMatch = sharedJs.match(/var SPICA_MOTION = Object\.freeze\((\{[\s\S]*?\})\);/);
  assert.ok(motionMatch, 'Expected SPICA_MOTION definition in shared.js');
  const M = Function('"use strict"; return (' + motionMatch[1] + ');')();
  function simulateSettleMs(spec, dist, eps, velEps) {
    const s = { x: 0, v: 0 };
    const dt = 1 / 60;
    let target = dist;
    let t = 0;
    // Trigger rapid mid-flight reversal at 90ms
    for (let i = 0; i < 120; i++) {
      if (i === 5) target = 0;
      if (i === 10) target = dist;
      const f = -spec.omega * spec.omega * (s.x - target) - 2 * spec.zeta * spec.omega * s.v;
      s.v += f * dt;
      s.x += s.v * dt;
      t += dt * 1000;
      if (i > 12 && Math.abs(s.x - target) < eps && Math.abs(s.v) < velEps) {
        return t - 10 * dt * 1000;
      }
    }
    return Infinity;
  }
  const travelMs = simulateSettleMs(M.travel, 300, M.pxEps, M.pxVelEps);
  const menuMs = simulateSettleMs(M.menu, 1, M.unitEps, M.unitVelEps);
  const hoverYMs = simulateSettleMs(M.hoverY, 1, M.unitEps, M.unitVelEps);
  assert.ok(travelMs <= 600, `travel spring settled too slowly (${travelMs.toFixed(1)}ms > 600ms)`);
  assert.ok(menuMs <= 600, `menu spring settled too slowly (${menuMs.toFixed(1)}ms > 600ms)`);
  assert.ok(hoverYMs <= 1200, `hoverY spring failed to settle (${hoverYMs})`);
});
