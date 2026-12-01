---
title: 小小算法书中文版
article_title: 《小小算法书》中文版上线
date: 2026-04-20 10:00:00
description: 《The Little Book of Algorithms》的中文翻译，独立仓库 + VitePress 站点。
featured: true
cover: https://t.alcy.cc/pc
lang: Markdown
lang_color: "#f9a8d4"
tags:
  - 译本
  - 算法
  - KaTeX
  - VitePress
links:
  - text: 在线阅读
    url: https://misterrabbit0w0.github.io/little-book-of-algorithms-zh/
    primary: true
  - text: GitHub 源码
    url: https://github.com/misterrabbit0w0/little-book-of-algorithms-zh
legacy_paths:
  - /2026/04/20/2026-04-20-little-book-of-algorithms-zh/
order: 1
---

花了几天时间，把《The Little Book of Algorithms》翻译成了中文版，部署在 [misterrabbit0w0.github.io/little-book-of-algorithms-zh](https://misterrabbit0w0.github.io/little-book-of-algorithms-zh/)

## 基本情况

- **11 章**，覆盖算法基础 → 字符串 → 图论 → 动态规划 → 机器学习 / 深度学习
- 中文用词尽量自然，保留原作的精炼节奏

## 几个小坑

翻译过程中踩到不少 markdown/LaTeX 边界 bug：

- 表格单元里的 `$|g|_2$` 会被 markdown-it 按 `|` 切列
- `$$...$$` 块里碰到 `_{subscript}` 会被解析成 `<em>`
- 行首的 `+` 会被吃成列表项，把 `$$...$$` 劈成两半
- setext heading：公式块里单独一行 `=` 会把上一行变 `<h1>`

全部在 [.vitepress/theme/index.ts](https://github.com/misterrabbit0w0/little-book-of-algorithms-zh/blob/main/.vitepress/theme/index.ts) 里加了一层客户端 pass-0 解包 + regex 放宽解决了。

## 去哪读

[在线版](https://misterrabbit0w0.github.io/little-book-of-algorithms-zh/)（KaTeX 即时渲染，响应式布局），源码在 [GitHub](https://github.com/misterrabbit0w0/little-book-of-algorithms-zh)。

发现翻译问题或者排版 bug，欢迎来提 issue 和 PR。
