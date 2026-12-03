'use strict';

// Shared template helpers for Spica theme:
// - spica_read_time(html): CJK + Latin + code-block aware reading time
// - spica_extract_toc(html): Safe heading extraction for desktop rail & mobile drawer
// - spica_excerpt(html, maxLen): Plain-text excerpt fallback for OpenGraph / JSON-LD

function decodeEntities(str) {
  return String(str || '')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&#x27;/g, "'")
    .replace(/&#x2F;/g, '/');
}

function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function computeReadMinutes(html) {
  const src = String(html || '');
  // Measure code blocks separately (roughly 35 lines/min) so long code dumps do not skew prose math
  let codeLines = 0;
  const withoutCode = src.replace(/<pre\b[^>]*>([\s\S]*?)<\/pre>/gi, (_, inner) => {
    const plain = inner.replace(/<[^>]+>/g, '').trim();
    if (plain) codeLines += plain.split(/\r?\n/).length;
    return ' ';
  });

  const plainProse = decodeEntities(withoutCode.replace(/<[^>]+>/g, ' '));
  const cjkChars = (plainProse.match(/[\u3400-\u9fff\uf900-\ufaff]/g) || []).length;
  const latinWords = (plainProse.replace(/[\u3400-\u9fff\uf900-\ufaff]/g, ' ').match(/[A-Za-z0-9_]+/g) || []).length;

  // Reading speeds: ~300 CJK chars/min, ~200 English words/min, ~35 code lines/min
  const minutes = (cjkChars / 300) + (latinWords / 200) + (codeLines / 35);
  return Math.max(1, Math.round(minutes));
}

function extractTocItems(html) {
  const content = String(html || '');
  const re = /<h([234])\b[^>]*\bid="([^"]+)"[^>]*>([\s\S]*?)<\/h\1>/gi;
  const items = [];
  let m;
  while ((m = re.exec(content)) !== null) {
    const text = decodeEntities(m[3].replace(/<[^>]+>/g, '')).trim();
    if (text) {
      items.push({ level: Number(m[1]), id: m[2], text });
    }
  }
  return items;
}

function extractExcerpt(html, maxLen) {
  const limit = maxLen || 150;
  const plain = decodeEntities(
    String(html || '')
      .replace(/<pre\b[^>]*>[\s\S]*?<\/pre>/gi, ' ')
      .replace(/<[^>]+>/g, ' ')
  ).replace(/\s+/g, ' ').trim();
  if (plain.length <= limit) return plain;
  return plain.slice(0, limit).trim() + '…';
}

hexo.extend.helper.register('spica_read_time', function (html) {
  return computeReadMinutes(html) + ' min';
});

hexo.extend.helper.register('spica_extract_toc', function (html) {
  return extractTocItems(html);
});

hexo.extend.helper.register('spica_render_toc', function (html) {
  return extractTocItems(html).map(function (t) {
    return '<a href="#' + escapeHtml(t.id) + '" class="toc-item toc-h' + t.level + '">' + escapeHtml(t.text) + '</a>';
  }).join('');
});

hexo.extend.helper.register('spica_excerpt', function (html, maxLen) {
  return extractExcerpt(html, maxLen);
});
