'use strict';

const { readdirSync, readFileSync, existsSync } = require('fs');
const { join, basename, extname } = require('path');
const fm = require('hexo-front-matter');
const { enhanceContentHtml } = require('./post-enhance');

function normalizeLegacyPath(p) {
  let s = String(p || '').trim().replace(/^\/+/, '');
  if (!s) return '';
  if (s.endsWith('/')) return s + 'index.html';
  if (!s.endsWith('.html')) return s + '/index.html';
  return s;
}

function escapeAttr(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function buildRedirectHtml(targetUrl, title) {
  const safeUrl = escapeAttr(targetUrl);
  const safeTitle = escapeAttr(title || targetUrl);
  return '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">' +
    '<meta http-equiv="refresh" content="0; url=' + safeUrl + '">' +
    '<link rel="canonical" href="' + safeUrl + '">' +
    '<title>' + safeTitle + '</title></head><body>' +
    '<p>Redirecting to <a href="' + safeUrl + '">' + safeTitle + '</a>…</p>' +
    '<script>window.location.replace(' + JSON.stringify(targetUrl) + ');</script>' +
    '</body></html>';
}

function loadProjects(hexo) {
  const dir = join(hexo.source_dir, '_projects');
  if (!existsSync(dir)) return [];

  return readdirSync(dir)
    .filter(name => extname(name) === '.md')
    .map(name => {
      const filePath = join(dir, name);
      const parsed = fm.parse(readFileSync(filePath, 'utf8'));
      const data = parsed;
      const slug = data.slug || basename(name, '.md');
      const links = Array.isArray(data.links) ? data.links : [];
      const tags = Array.isArray(data.tags) ? data.tags : [];
      const legacyPaths = Array.isArray(data.legacy_paths) ? data.legacy_paths : [];
      const rawContent = String(parsed._content || '').trim();
      const hasArticle = rawContent.length > 0;
      const detailPath = 'projects/' + slug + '/';

      return {
        slug,
        filePath,
        title: data.title || slug,
        article_title: data.article_title || data.title || slug,
        date: data.date || null,
        updated: data.updated || null,
        description: data.description || '',
        cover: data.cover || '',
        featured: !!data.featured,
        archive: !!data.archive,
        cat: data.cat || '',
        lang: data.lang || '',
        lang_color: data.lang_color || '#c4b5fd',
        stars: data.stars || '',
        tags,
        order: Number(data.order) || 0,
        links,
        legacyPaths,
        rawContent,
        hasArticle,
        detailPath,
        detailUrl: '/' + detailPath,
        primaryUrl: (links.find(l => l.primary) || links[0] || {}).url || '',
        url: hasArticle ? ('/' + detailPath) : ((links.find(l => l.primary) || links[0] || {}).url || '')
      };
    })
    .sort((a, b) => {
      if (a.featured !== b.featured) return a.featured ? -1 : 1;
      if (a.order !== b.order) return a.order - b.order;
      return a.title.localeCompare(b.title, 'zh-CN');
    });
}

hexo.extend.helper.register('get_projects', function () {
  return loadProjects(hexo);
});

hexo.extend.helper.register('get_featured_project', function () {
  const items = loadProjects(hexo);
  return items.find(p => p.featured) || items[0] || null;
});

hexo.extend.helper.register('get_project_cards', function () {
  return loadProjects(hexo).filter(p => !p.featured && !p.archive);
});

hexo.extend.helper.register('get_project_archive', function () {
  return loadProjects(hexo).filter(p => p.archive);
});

// Generate dedicated /projects/<slug>/ detail pages + optional legacy URL redirects
hexo.extend.generator.register('spica-projects', async function () {
  const items = loadProjects(hexo);
  const articleProjects = items.filter(p => p.hasArticle);
  const routes = [];

  for (let i = 0; i < articleProjects.length; i++) {
    const item = articleProjects[i];
    const rendered = { content: item.rawContent, engine: 'markdown' };
    await hexo.post.render(item.filePath, rendered);

    routes.push({
      path: item.detailPath + 'index.html',
      layout: ['project', 'page'],
      data: {
        layout: 'project',
        title: item.title,
        article_title: item.article_title,
        description: item.description,
        slug: item.slug,
        path: item.detailPath,
        date: item.date,
        updated: item.updated,
        lang: item.lang,
        tags: item.tags,
        links: item.links,
        content: enhanceContentHtml(hexo, rendered.content || '', item.filePath.replace(/\.[^.]+$/, '')),
        prevProject: i > 0 ? articleProjects[i - 1] : null,
        nextProject: i < articleProjects.length - 1 ? articleProjects[i + 1] : null
      }
    });

    const targetUrl = (hexo.config.root || '/').replace(/\/$/, '') + '/' + item.detailPath;
    item.legacyPaths.forEach(lp => {
      const outPath = normalizeLegacyPath(lp);
      if (outPath) {
        routes.push({
          path: outPath,
          data: buildRedirectHtml(targetUrl, item.article_title)
        });
      }
    });
  }

  return routes;
});
