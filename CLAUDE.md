# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Hexo 静态博客，使用自制 **Spica** 主题（EJS 模板，首屏 `100dvh` 交互式 WebGL2 双星系门户 + 极简果味暖纸白/暗夜内页 + 单一樱花粉强调色 + Maple Mono CN 多字重排版），部署在 GitHub Pages (misterrabbit0w0.github.io)。站点语言为中文，时区 Asia/Shanghai。作者署名：Cedric / 织星。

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
  - **`_config.yml`** — 主题配置（brand、nav、social、counter、about、footer、effects）
  - **`layout/`** — EJS 模板：`layout.ejs`（门户与内页分流骨架 + skip link）、`index.ejs`（`100dvh` 纯入口双星系门户 + Writing/Projects 多级安全三角与键盘菜单）、`archive.ejs`（文章列表与跨页筛选索引，被 category/tag 复用）、`post.ejs` / `project.ejs`（单篇与项目详情 + 桌面无边框 TOC + `<1240px` 浮动目录抽屉 + 阅读进度）、`page.ejs`（按 `page.layout` / `page.type` 分流 projects/about/categories/tags/default）、`404.ejs`
  - **`source/css/`** — `shared.css`（OKLCH 全局 tokens、暖纸白/暗夜、字体回退度量、打印样式与壳层）+ `page.css`（门户首屏与各内页样式）
  - **`source/js/`** — `spica-cosmos.js`（首屏 WebGL2 双星系交互引擎，支持 Worker 异步生成、自适应 DPR 帧预算与 `webglcontextlost` 恢复）+ `shared.js`（三态主题切换 `prefers-color-scheme`、安全三角与键盘菜单、代码块复制与横滚提示、无障碍灯箱、TOC 抽屉、剧透触屏显隐与筛选）
  - **`scripts/`** — `helpers.js`（中英+代码阅读时长、TOC 与摘要 helper）、`post-enhance.js`（构建期零 CLS 代码块封装、本地图片尺寸与 `alt` 补齐、表格滚动容器）、`projects-generator.js`、`404-middleware.js`、`banner.js`、`post-tags.js` 文章组件 tag plugin（`{% spoiler %}`、`{% dialogue %}`、`{% rating %}`、`{% linkcard %}`、`{% gallery %}`）
- **`test/theme.test.mjs`** — 构建产物与 OKLCH 对比度回归测试（`npm test`）

## Deployment

推送到 `main` 分支时，GitHub Actions (`.github/workflows/build.yml`) 自动执行 `npm run clean && npm run build`，然后将 `public/` 目录部署到 `gh-pages` 分支。使用 Node 20。

## Key Configuration

- 永久链接格式：`:year/:month/:day/:title/`
- 每页文章数：10
- 语法高亮：highlight.js
- 文章版权协议：CC BY-NC-SA 4.0
- 模板引擎：EJS + Markdown
