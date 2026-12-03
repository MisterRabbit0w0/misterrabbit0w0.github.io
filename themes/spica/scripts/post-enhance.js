'use strict';

// Build-time content enhancer for Spica theme (zero-CLS code blocks, image dims/alt, table scroll wrappers)
const { existsSync, readFileSync } = require('fs');
const { join, basename, extname } = require('path');

const COPY_SVG =
  '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
  'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
  '<rect x="9" y="9" width="13" height="13" rx="2.5"/>' +
  '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';

function escapeAttr(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function readImageDimensions(filePath) {
  try {
    if (!existsSync(filePath)) return null;
    const buf = readFileSync(filePath);
    // PNG
    if (buf.length > 24 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4E && buf[3] === 0x47) {
      return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
    }
    // GIF
    if (buf.length > 10 && buf.toString('ascii', 0, 3) === 'GIF') {
      return { width: buf.readUInt16LE(6), height: buf.readUInt16LE(8) };
    }
    // WebP (VP8 / VP8L / VP8X)
    if (buf.length > 30 && buf.toString('ascii', 0, 4) === 'RIFF' && buf.toString('ascii', 8, 12) === 'WEBP') {
      const chunk = buf.toString('ascii', 12, 16);
      if (chunk === 'VP8X') {
        const w = 1 + buf.readUIntLE(24, 3);
        const h = 1 + buf.readUIntLE(27, 3);
        return { width: w, height: h };
      }
      if (chunk === 'VP8 ' && buf.length > 30) {
        return { width: buf.readUInt16LE(26) & 0x3FFF, height: buf.readUInt16LE(28) & 0x3FFF };
      }
      if (chunk === 'VP8L' && buf.length > 25) {
        const bits = buf.readUInt32LE(21);
        return { width: (bits & 0x3FFF) + 1, height: ((bits >> 14) & 0x3FFF) + 1 };
      }
    }
    // JPEG
    if (buf.length > 4 && buf[0] === 0xFF && buf[1] === 0xD8) {
      let i = 2;
      while (i < buf.length - 9) {
        if (buf[i] !== 0xFF) { i++; continue; }
        const marker = buf[i + 1];
        if (marker === 0xC0 || marker === 0xC1 || marker === 0xC2) {
          return { height: buf.readUInt16BE(i + 5), width: buf.readUInt16BE(i + 7) };
        }
        const len = buf.readUInt16BE(i + 2);
        if (len < 2) break;
        i += 2 + len;
      }
    }
  } catch (e) {}
  return null;
}

function resolveLocalImagePath(hexo, src, assetDir) {
  if (!src || /^https?:|^data:|^\/\//i.test(src)) return null;
  const clean = decodeURIComponent(src.split(/[?#]/)[0]);
  const root = (hexo.config.root || '/').replace(/\/$/, '');
  const rel = root && clean.startsWith(root + '/') ? clean.slice(root.length + 1) : clean.replace(/^\/+/, '');

  const direct = join(hexo.source_dir, rel);
  if (existsSync(direct)) return direct;

  if (assetDir) {
    const fileName = basename(clean);
    const inAsset = join(assetDir, fileName);
    if (existsSync(inAsset)) return inAsset;
  }

  // Fallback for permalink-prefixed post asset URLs (/YYYY/MM/DD/<slug>/<file>)
  const parts = rel.split('/');
  if (parts.length >= 2) {
    const guessSlug = parts[parts.length - 2];
    const guessFile = parts[parts.length - 1];
    const inPosts = join(hexo.source_dir, '_posts', guessSlug, guessFile);
    if (existsSync(inPosts)) return inPosts;
  }
  return null;
}

function humanizeAlt(src) {
  const name = basename(decodeURIComponent(String(src || '').split(/[?#]/)[0]), extname(String(src || '')));
  if (!name) return '文章配图';
  if (/^img[_-]?v\d|^[0-9a-f-]{16,}$/i.test(name)) return '文章插图';
  return name.replace(/[-_]+/g, ' ').trim();
}

function detectLangFromClass(classStr) {
  const tokens = String(classStr || '').split(/\s+/).filter(Boolean);
  const raw = tokens.find(c => c !== 'highlight' && c !== 'hljs') || '';
  const cleaned = raw.replace(/^language-/i, '').toLowerCase();
  if (!cleaned) return 'code';
  if (cleaned === 'plaintext' || cleaned === 'plain') return 'text';
  return cleaned;
}

function buildCodeWrapper(lang, innerHtml) {
  return (
    '<div class="code-block-wrap">' +
    '<div class="code-block-header">' +
    '<span class="code-block-lang">' + escapeAttr(lang) + '</span>' +
    '<button type="button" class="code-copy-btn" aria-label="复制代码">' +
    COPY_SVG + '<span class="code-copy-label">复制</span></button>' +
    '</div>' +
    innerHtml +
    '</div>'
  );
}

function enhanceContentHtml(hexo, html, assetDir) {
  if (!html || typeof html !== 'string') return html;

  // 1. Wrap figure.highlight blocks (if highlight.wrap is ever enabled)
  let out = html.replace(/<figure\b([^>]*class="[^"]*\bhighlight\b[^"]*"[^>]*)>([\s\S]*?)<\/figure>/gi, (m, attrs, inner) => {
    const clsM = attrs.match(/\bclass="([^"]+)"/i);
    const lang = detectLangFromClass(clsM ? clsM[1] : '');
    const markedInner = inner.replace(/<pre\b/gi, '<pre data-spica-wrapped="1"');
    return buildCodeWrapper(lang, '<figure' + attrs + ' tabindex="0">' + markedInner + '</figure>');
  });

  // 2. Wrap ALL standalone <pre><code ...>...</code></pre> (including nested inside <details>, <li>, <blockquote>)
  out = out.replace(/<pre\b([^>]*)><code\b([^>]*)>([\s\S]*?)<\/code><\/pre>/gi, (m, preAttrs, codeAttrs, inner) => {
    if (/\bdata-spica-wrapped\b/.test(preAttrs)) return m;
    const clsM = codeAttrs.match(/\bclass="([^"]+)"/i) || preAttrs.match(/\bclass="([^"]+)"/i);
    const lang = detectLangFromClass(clsM ? clsM[1] : '');
    const tabAttr = /\btabindex=/i.test(preAttrs) ? '' : ' tabindex="0"';
    return buildCodeWrapper(lang, '<pre' + preAttrs + tabAttr + ' data-spica-wrapped="1"><code' + codeAttrs + '>' + inner + '</code></pre>');
  });

  // 3. Wrap <table> in a keyboard-scrollable container with edge-fade hook
  out = out.replace(/<table\b([\s\S]*?)<\/table>/gi, (m) => {
    return '<div class="table-scroll" tabindex="0" role="region" aria-label="数据表格">' + m + '</div>';
  });

  // 4. Add natural width/height, lazy loading, and accessible alt fallback to images
  out = out.replace(/<img\b([^>]*?)>/gi, (m, rawAttrs) => {
    const srcM = rawAttrs.match(/\bsrc="([^"]+)"/i);
    if (!srcM) return m;
    const src = srcM[1];
    let attrs = rawAttrs.trim();

    if (!/\bwidth=/i.test(attrs) && !/\bheight=/i.test(attrs)) {
      const localPath = resolveLocalImagePath(hexo, src, assetDir);
      const dims = localPath ? readImageDimensions(localPath) : null;
      if (dims && dims.width > 0 && dims.height > 0) {
        attrs += ' width="' + dims.width + '" height="' + dims.height + '"';
      }
    }
    if (!/\bloading=/i.test(attrs)) {
      attrs += ' loading="lazy"';
    }
    if (!/\bdecoding=/i.test(attrs)) {
      attrs += ' decoding="async"';
    }
    if (!/\balt=/i.test(attrs)) {
      attrs += ' alt="' + escapeAttr(humanizeAlt(src)) + '"';
    }
    return '<img ' + attrs + '>';
  });

  return out;
}

if (typeof hexo !== 'undefined') {
  hexo.extend.filter.register('after_post_render', function (data) {
    if (!data || !data.content) return data;
    const assetDir = data.asset_dir || (data.full_source ? data.full_source.replace(/\.[^.]+$/, '') : null);
    data.content = enhanceContentHtml(hexo, data.content, assetDir);
    return data;
  }, 15);
}

module.exports = { enhanceContentHtml };
