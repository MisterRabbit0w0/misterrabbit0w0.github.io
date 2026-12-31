# misterrabbit0w0.github.io

Cedric / 织星 的个人博客，基于 [Hexo](https://hexo.io/) + 自制 **Spica** 主题构建，部署在 GitHub Pages。

- 在线访问：<https://misterrabbit0w0.github.io>
- 主题目录：[`themes/spica/`](themes/spica/)

## 本地开发

```bash
npm install
npm run server    # http://localhost:4000
npm run build     # 生成 public/
npm run clean     # 清缓存
npm test          # 构建产物、对比度与动效语法回归测试
```

详细开发约定见 [CLAUDE.md](CLAUDE.md)。

## 主题特性

- 一镜到底的 WebGL2 长幅落地页：两颗星之间由光丝织成纺锤，另有一根丝按真实比例伸向远处的第三颗星 Arista，滚动推动镜头，每根丝线按真实景深虚化，指针划过会像琴弦一样被拨动，最后织成品牌标识（自适应帧预算、安全三角多级悬浮导航与实时折射透镜）
- 极简暖纸白 / 黑曜石暗夜内页：90% 暖中性色 + 10% 单一樱花粉强调色，基于 OKLCH 色阶（WCAG 2.2 AA 与 APCA 对比度校验），支持 Light / Dark / 跟随系统三态切换
- 全站 `Maple Mono CN` 多字重等宽排版，零嵌套卡片、零冗余分割符，构建期代码块零 CLS 封装与双视口文章目录

## 文章组件

写作时可用的自定义 tag plugin（源码 [`themes/spica/scripts/post-tags.js`](themes/spica/scripts/post-tags.js)，样式在 `themes/spica/source/css/page.css`「文章组件」区块）。

> 示例里的角色与链接出自《ATRI -My Dear Moments-》。

### 剧透条 `spoiler`

行内樱粉遮罩模糊条，悬停 / 点按显形，未显形时不可选中：

```markdown
结局里{% spoiler %}他被卡车撞了{% endspoiler %}，非常温柔。
```

### 台词 `dialogue`

粉色角色签 + 台词，正文支持 markdown，多段连用自然堆叠：

```markdown
{% dialogue 亚托莉 %}
他说自己必须拯救地球，于是我问道——地球也包括我吗？
{% enddialogue %}
```

### 评分 `rating`

八角星评分，0–5 分、0.5 步进，带无障碍标注：

```markdown
{% rating 4.5 %}
```

### 链接卡 `linkcard`

外链书签卡。以 `|` 分段；标题、描述可省略（省略标题时取域名）：

```markdown
{% linkcard https://atri-mdm.com/ | ATRI -My Dear Moments- | 时间流逝吧，你是多么残酷 %}
{% linkcard https://hexo.io/zh-cn/ %}
```

### 图组 `gallery`

2 或 3 列图片网格，可选共同说明；移动端自动降列，图片自动接灯箱放大：

```markdown
{% gallery 2 两张并排的头像 %}
![头像](a.jpg)
![头像二号](b.jpg)
{% endgallery %}
```

### 原生元素（纯 CSS，无需 plugin）

- 折叠块：`<details><summary>标题</summary>内容</details>`，chevron 旋转示意开合
- 按键帽：`<kbd>Ctrl</kbd> + <kbd>C</kbd>`
- 引用：`> 引文` 或 `{% blockquote @作者 https://链接 《作品》 %}`——大引号排版，署名行自动小字右对齐

## 动效维护

Spica 的交互动效由统一的弹簧物理参数表 `window.SPICA_MOTION`（`themes/spica/source/js/shared.js`）与 CSS `linear()` 采样曲线（`themes/spica/source/css/shared.css` 中的 `--ease-calm` / `--ease-snappy` / `--ease-jelly`）共同驱动，不依赖第三方动画库。

- 导航滑块、液态玻璃触感按压与门户 WebGL2 折射透镜共用同一套阻尼弹簧参数，静止后严格归零（Idle-Zero），不占用后台帧率。
- 目录抽屉与图片灯箱采用双向状态类（`.is-open` + `inert`）平滑过渡；主题切换与阅读进度保持克制单向反馈。
- 系统开启 `prefers-reduced-motion` 后自动停用弹簧位移、View Transition 圆形揭幕与连续星系运动，仅保留瞬时状态切换。

## 致谢

- 字体：[**Maple Mono CN**](https://github.com/subframe7536/maple-font)（OFL 协议），中文子集由[中文网字计划](https://chinese-font.netlify.app/)的 cn-font-split 切片，经 jsDelivr CDN 分发
- 图标：部分来自 [Feather Icons](https://feathericons.com/)（内联 SVG）

## License

- **代码**（主题、脚本、配置）：[MIT](LICENSE)
- **文章内容**（`source/_posts/`）：[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh)
