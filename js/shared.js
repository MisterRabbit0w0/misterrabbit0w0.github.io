/*! Spica theme · © 2026 Cedric / 织星 · https://github.com/misterrabbit0w0/misterrabbit0w0.github.io · MIT */
/**
 * Spica Shared Runtime
 * - Light / Dark / System theme engine with circular View Transition ripple
 * - Pure-portal Spica Cosmos controller (sliding spring dock pill, desktop multi-level
 *   Writing menu with open delay + close delay + Safe Triangle, intent-revealed controls,
 *   and seamless dive navigation into Hexo inner pages)
 * - Inner page enhancements: code block copy buttons, image lightbox, reading progress,
 *   floating TOC spring indicator, Writing live search/category filter, Busuanzi counters
 */
(function () {
  'use strict';

  var STORAGE_KEY = 'spica_theme_mode';
  var NIGHT_START = 18;
  var DAY_START = 6;

  var SVG_ICONS = {
    pause: '<svg viewBox="0 0 24 24"><path d="M9 6.5v11"/><path d="M15 6.5v11"/></svg>',
    play:  '<svg viewBox="0 0 24 24"><path d="M8.5 6.5 18 12l-9.5 5.5Z"/></svg>',
    sun:   '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 3.5v2M12 18.5v2M5.99 5.99l1.41 1.41M16.6 16.6l1.41 1.41M3.5 12h2M18.5 12h2M5.99 18.01l1.41-1.41M16.6 7.4l1.41-1.41"/></svg>',
    moon:  '<svg viewBox="0 0 24 24"><path d="M20 13.5A8 8 0 1 1 10.5 4a6.5 6.5 0 0 0 9.5 9.5Z"/></svg>',
    copy:  '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2.5"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>'
  };

  function motionReduced() {
    return window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  function resolveTheme(pref) {
    if (pref === 'dark' || pref === 'light') return pref;
    var h = new Date().getHours();
    return (h >= NIGHT_START || h < DAY_START) ? 'dark' : 'light';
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

  function applyColorMode(mode) {
    var resolved = resolveTheme(mode);
    var root = document.documentElement;
    root.classList.add('theme-switching');
    root.setAttribute('data-color-mode', resolved);
    root.setAttribute('data-theme-pref', mode);

    var innerIcon = document.getElementById('inner-theme-icon');
    var innerBtn = document.getElementById('inner-theme-toggle');
    if (innerIcon) innerIcon.innerHTML = resolved === 'dark' ? SVG_ICONS.sun : SVG_ICONS.moon;
    if (innerBtn) innerBtn.setAttribute('aria-pressed', String(resolved === 'dark'));

    var portalIcon = document.getElementById('icon-theme');
    var portalBtn = document.getElementById('btn-theme');
    if (portalIcon) portalIcon.innerHTML = resolved === 'dark' ? SVG_ICONS.moon : SVG_ICONS.sun;
    if (portalBtn) portalBtn.setAttribute('aria-pressed', String(resolved === 'dark'));

    requestAnimationFrame(function () {
      requestAnimationFrame(function () {
        root.classList.remove('theme-switching');
      });
    });
    return resolved;
  }

  function toggleColorMode(triggerEl, onApplied) {
    var current = document.documentElement.getAttribute('data-color-mode') || 'light';
    var next = current === 'dark' ? 'light' : 'dark';
    var run = function () {
      var resolved = applyColorMode(next);
      saveThemePref(next);
      if (onApplied) onApplied(resolved);
    };

    if (!triggerEl || motionReduced() || !document.startViewTransition || document.body.classList.contains('is-portal')) {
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

  /* ── Portal Homepage Controller ── */
  function initPortal(initialResolvedTheme) {
    var canvas = document.getElementById('cosmos-canvas');
    if (!canvas || typeof window.SpicaCosmosEngine !== 'function') return;

    var engine = new window.SpicaCosmosEngine(canvas);
    engine.setInnerTheme(initialResolvedTheme);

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
      }
    });

    function movePillTo(el) {
      if (!dockPill) return;
      if (!el) {
        dockPill.classList.remove('is-visible');
        return;
      }
      dockPill.style.width = el.offsetWidth + 'px';
      dockPill.style.transform = 'translateX(' + el.offsetLeft + 'px)';
      dockPill.classList.add('is-visible');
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
        if (!menuOpen) {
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

    function openMenu(type) {
      if (!menuEl || !isDesktopPointer()) return;
      clearTimeout(closeTimer);
      clearTimeout(safeTimer);
      updateTriangleDebug(null);

      if (!menuOpen || activeMenuType !== type) {
        renderParents(type);
      }
      menuOpen = true;
      menuEl.classList.add('is-open');
      menuEl.setAttribute('aria-label', type === 'projects' ? 'Projects' : 'Writing');
      syncExpandedButtons(type);
      movePillTo(type === 'projects' ? projectsBtn : writingBtn);
      engine.setDestinationIntent(type);
    }

    function closeMenuImmediate() {
      clearTimeout(openTimer);
      clearTimeout(closeTimer);
      clearTimeout(safeTimer);
      menuOpen = false;
      if (menuEl) menuEl.classList.remove('is-open');
      syncExpandedButtons(null);
      updateTriangleDebug(null);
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

      if (writingBtn) {
        writingBtn.addEventListener('pointerenter', function () { scheduleOpenMenu('writing'); });
        writingBtn.addEventListener('pointerleave', scheduleCloseMenu);
      }
      if (projectsBtn) {
        projectsBtn.addEventListener('pointerenter', function () { scheduleOpenMenu('projects'); });
        projectsBtn.addEventListener('pointerleave', scheduleCloseMenu);
      }
      menuEl.addEventListener('pointerenter', function () { clearTimeout(closeTimer); });
      menuEl.addEventListener('pointerleave', scheduleCloseMenu);
      subsEl.addEventListener('pointerenter', function () {
        clearTimeout(safeTimer);
        updateTriangleDebug(null);
      });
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
    }, { passive: true });

    var brandReset = document.getElementById('brand-reset');
    if (brandReset) brandReset.addEventListener('click', function () { engine.resetOrbit(); });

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
      if (e.key === 'Escape' && menuOpen) closeMenuImmediate();
    });
  }

  /* ── Code Blocks (Copy Button + Subtle Language Header) ── */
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
    btn.addEventListener('click', function () {
      copyText(getCodeText(codeEl)).then(function (ok) {
        var lbl = btn.querySelector('.code-copy-label');
        if (!lbl) return;
        lbl.textContent = ok ? '已复制' : '失败';
        btn.classList.toggle('copied', ok);
        setTimeout(function () {
          lbl.textContent = '复制';
          btn.classList.remove('copied');
        }, 1600);
      });
    });
    header.appendChild(btn);

    block.parentNode.insertBefore(wrap, block);
    wrap.appendChild(header);
    wrap.appendChild(block);
  }

  function initCodeBlocks() {
    document.querySelectorAll('figure.highlight').forEach(function (fig) {
      var codeEl = fig.querySelector('code') || fig.querySelector('pre');
      if (!codeEl) return;
      var lang = Array.from(fig.classList).find(function (c) { return c !== 'highlight'; }) || '';
      wrapCodeBlock(fig, codeEl, lang);
    });
    document.querySelectorAll('.post-body > pre:not(.code-block-wrap pre)').forEach(function (pre) {
      var codeEl = pre.querySelector('code') || pre;
      var lang = '';
      if (codeEl !== pre) {
        lang = (Array.from(codeEl.classList).find(function (c) { return c.indexOf('language-') === 0; }) || '').replace('language-', '');
      }
      wrapCodeBlock(pre, codeEl, lang);
    });
  }

  /* ── Image Lightbox ── */
  function initLightbox() {
    var targets = document.querySelectorAll('.post-body img, img.post-cover');
    if (!targets.length) return;

    var lb = document.createElement('div');
    lb.className = 'img-lightbox';
    lb.hidden = true;
    lb.innerHTML =
      '<button type="button" class="img-lightbox-backdrop" aria-label="关闭预览"></button>' +
      '<figure class="img-lightbox-panel">' +
      '<button type="button" class="img-lightbox-close" aria-label="关闭">&times;</button>' +
      '<img class="img-lightbox-img" alt="">' +
      '<figcaption class="img-lightbox-caption"></figcaption>' +
      '</figure>';
    document.body.appendChild(lb);

    function close() {
      lb.hidden = true;
      document.body.classList.remove('lightbox-open');
      lb.querySelector('.img-lightbox-img').removeAttribute('src');
    }

    lb.querySelector('.img-lightbox-backdrop').addEventListener('click', close);
    lb.querySelector('.img-lightbox-close').addEventListener('click', close);
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && !lb.hidden) close();
    });

    targets.forEach(function (img) {
      img.classList.add('img-zoomable');
      img.addEventListener('click', function () {
        var full = img.currentSrc || img.src;
        if (!full) return;
        lb.querySelector('.img-lightbox-img').src = full;
        var cap = lb.querySelector('.img-lightbox-caption');
        cap.textContent = img.alt || '';
        cap.hidden = !img.alt;
        lb.hidden = false;
        document.body.classList.add('lightbox-open');
      });
    });
  }

  /* ── Post Reading Progress + Floating Borderless TOC ── */
  function initPostReading() {
    var bar = document.getElementById('read-progress');
    var items = Array.from(document.querySelectorAll('.toc-item'));
    var slug = document.querySelector('.toc-slug');
    if (!bar && !items.length) return;

    var sections = items.map(function (el) {
      return { el: el, target: document.getElementById((el.getAttribute('href') || '').slice(1)) };
    }).filter(function (s) { return !!s.target; });

    var ticking = false;
    var lastEl = null;

    function moveSlug(item) {
      if (!slug) return;
      slug.classList.add('on');
      if (!lastEl) {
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

    function update() {
      ticking = false;
      var doc = document.documentElement;
      if (bar) {
        var max = doc.scrollHeight - doc.clientHeight;
        bar.style.width = (max > 0 ? (doc.scrollTop / max) * 100 : 0) + '%';
      }
      if (sections.length) {
        var active = sections[0];
        for (var i = 0; i < sections.length; i++) {
          if (sections[i].target.getBoundingClientRect().top < 120) active = sections[i];
        }
        items.forEach(function (el) { el.classList.toggle('active', el === active.el); });
        if (active.el !== lastEl) {
          moveSlug(active.el);
          lastEl = active.el;
        }
      }
    }

    function onScroll() {
      if (!ticking) {
        ticking = true;
        requestAnimationFrame(update);
      }
    }

    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', function () { lastEl = null; onScroll(); }, { passive: true });
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(function () { lastEl = null; update(); });
    }
    update();
  }

  /* ── Writing Archive Live Search & Category Filter ── */
  function initWritingFilter() {
    var searchInput = document.getElementById('writing-search');
    var pills = Array.from(document.querySelectorAll('.filter-pill[data-filter-cat]'));
    var rows = Array.from(document.querySelectorAll('.writing-row'));
    var groups = Array.from(document.querySelectorAll('.year-group'));
    var emptyEl = document.getElementById('writing-empty');
    if (!rows.length || (!searchInput && !pills.length)) return;

    var activeCat = 'all';

    function apply() {
      var q = (searchInput ? searchInput.value : '').trim().toLowerCase();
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
    }

    if (searchInput) {
      searchInput.addEventListener('input', apply);
    }

    pills.forEach(function (btn) {
      btn.addEventListener('click', function () {
        activeCat = btn.dataset.filterCat || 'all';
        pills.forEach(function (b) { b.classList.toggle('is-active', b === btn); });
        apply();
      });
    });
  }

  /* ── Busuanzi Counters (quietly skipped on localhost) ── */
  function initCounter(cfg) {
    if (!cfg || !cfg.enable || cfg.provider !== 'busuanzi' || !cfg.script) return;
    if (!document.querySelector('#busuanzi_container_page_pv, #busuanzi_container_site_pv')) return;

    var hide = function () {
      document.querySelectorAll('#busuanzi_container_page_pv, #busuanzi_container_site_pv').forEach(function (el) {
        el.hidden = true;
      });
    };

    var h = window.location.hostname;
    if (h === 'localhost' || h === '127.0.0.1' || h === '::1') {
      hide();
      return;
    }

    var s = document.createElement('script');
    s.async = true;
    s.src = cfg.script;
    s.onerror = hide;
    document.head.appendChild(s);
  }

  /* ── Entrypoint ── */
  window.initSpica = function (cfg) {
    cfg = cfg || {};
    var pref = getSavedThemePref(cfg.themeMode || 'system');
    var resolved = applyColorMode(pref);

    var innerThemeBtn = document.getElementById('inner-theme-toggle');
    if (innerThemeBtn) {
      innerThemeBtn.addEventListener('click', function () {
        toggleColorMode(innerThemeBtn);
      });
    }

    if (document.body.classList.contains('is-portal')) {
      initPortal(resolved);
    } else {
      initCodeBlocks();
      initLightbox();
      initPostReading();
      initWritingFilter();
      initCounter(cfg.counter);
    }
  };
})();
