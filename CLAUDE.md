# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Hexo 静态博客，使用自制 **Spica** 主题（EJS 模板，滚动驱动、一镜到底的 WebGL2 “织星”长幅落地页 + 极简果味暖纸白/暗夜内页 + 单一樱花粉强调色 + Maple Mono CN 多字重排版），部署在 GitHub Pages (misterrabbit0w0.github.io)。站点语言为中文，时区 Asia/Shanghai。作者署名：Cedric / 织星。

## Common Commands

```bash
npm run server      # 启动本地开发服务器 (hexo server)
npm run build       # 生成静态文件 (hexo generate)
npm run clean       # 清理构建产物 (hexo clean)
npm run deploy      # 部署 (hexo deploy)
hexo new "标题"     # 创建新文章
hexo new page "名称" # 创建新页面
hexo new draft "标题" # 创建草稿
```

## Architecture

- **`_config.yml`** — Hexo 主配置（站点信息、永久链接格式、分页等）
- **`source/_posts/`** — 博客文章（Markdown + YAML front matter）
- **`scaffolds/`** — 新建内容的模板（post、page、draft）
- **`themes/spica/`** — 自制主题（当前启用）
  - **`_config.yml`** — 主题配置（brand、landing 落地页文案、nav、social、counter、about、footer、effects）
  - **`layout/`** — EJS 模板：`layout.ejs`（门户与内页分流骨架 + skip link）、`index.ejs`（五幕长幅落地页 opening / writing / weave / projects / closing + 常驻 Dock 与 Writing/Projects 多级安全三角、键盘菜单）、`archive.ejs`（文章列表与跨页筛选索引，被 category/tag 复用）、`post.ejs` / `project.ejs`（单篇与项目详情 + 桌面无边框 TOC + `<1240px` 浮动目录抽屉 + 阅读进度）、`page.ejs`（按 `page.layout` / `page.type` 分流 projects/about/categories/tags/default）、`404.ejs`
  - **`source/css/`** — `shared.css`（OKLCH 全局 tokens、暖纸白/暗夜、字体回退度量、打印样式与壳层）+ `page.css`（落地页分幕与各内页样式）
  - **`source/js/`** — `spica-journey.js`（纯函数：双星间的光丝几何、伸向第三颗星 `ARISTA` 的“麦芒”丝（线程 kind 3，距离按真实比例 68:1）、镜头关键帧、滚动 → 镜头位置映射、品牌标识轮廓 `MARK` / `markPieces`，可在 Node 里测试；调构图改这里的 `KEYS` / `PORTRAIT` / `RIBBONS`）+ `spica-cosmos.js`（落地页 WebGL2 引擎：丝带宽度即弥散圆的真实景深、丝线缠绕的星体、可被指针拨动的弦模拟 `RING_FRAG`、拖拽环绕、折射玻璃 Dock、自适应 DPR 帧预算与 `webglcontextlost` 恢复）+ `shared.js`（三态主题切换 `prefers-color-scheme`、安全三角与键盘菜单、代码块复制与横滚提示、无障碍灯箱、TOC 抽屉、剧透触屏显隐与筛选）
  - **`scripts/`** — `helpers.js`（中英+代码阅读时长、TOC 与摘要 helper）、`post-enhance.js`（构建期零 CLS 代码块封装、本地图片尺寸与 `alt` 补齐、表格滚动容器）、`projects-generator.js`、`404-middleware.js`、`banner.js`、`post-tags.js` 文章组件 tag plugin（`{% spoiler %}`、`{% dialogue %}`、`{% rating %}`、`{% linkcard %}`、`{% gallery %}`）
- **品牌标识** — 四条丝带一压一穿编成的八角星，右侧竖带为樱花粉：轮廓由 `SpicaJourney.markPieces` 算出，小尺寸图标用更宽的缝隙。落地页最后一幕由全部光丝织成它；静态版本在 `source/favicon*`、`apple-touch-icon.png`、`safari-pinned-tab.svg`、`_partial/icon.ejs` 的 `mark`，以及 `shared.js` 的 `MARK_RIBBONS`（标签页图标动画），改轮廓时要一起更新
- **`test/theme.test.mjs`** — 构建产物与 OKLCH 对比度回归测试（`npm test`）

## Deployment

推送到 `main` 分支时，GitHub Actions (`.github/workflows/build.yml`) 自动执行 `npm run clean && npm run build`，然后将 `public/` 目录部署到 `gh-pages` 分支。使用 Node 20。

## Key Configuration

- 永久链接格式：`:year/:month/:day/:title/`
- 每页文章数：10
- 语法高亮：highlight.js
- 文章版权协议：CC BY-NC-SA 4.0
- 模板引擎：EJS + Markdown
