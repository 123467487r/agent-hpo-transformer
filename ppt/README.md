# docs/ppt/ 期末汇报 PPT 工程说明

> 课程：人工智能与数学 期末汇报（约 10 分钟 / 10–12 页）  
> 模板：Tongji-Beamer（同济大学 Beamer 主题），主题文件已拷贝到 `theme/`，原 `Tongji-Beamer/` 未改动。  
> 最后更新：2026-12-28

## 文件一览

| 文件 | 说明 |
|---|---|
| `main.tex` | 汇报主文件；当前 7 页（封面 + 无监督优化引子 + 雷达测距 + 隔墙探测误差 + gprMax/B-scan/BP 一句话 + BP 后向投影 + 真实墙体误差与应对） |
| `main.pdf` | **最新编译结果（7 页，轮次 81：第 7 页配图已标注理论双曲线与椭圆）** |
| `main_7pages.pdf` | 同 main.pdf 的最新 7 页副本 |
| `main_5pages.pdf` | 轮次 73 旧 5 页版（被占用暂未删，可忽略/关后删） |
| `preview_p1.png` | 封面预览图 |
| `preview_p2.png`、`preview_p2_hi.png` | 第 2 页预览图（110 / 180 dpi） |
| `preview_p3.png`、`preview_p3_hi.png` | 第 3 页预览图（110 / 180 dpi） |
| `preview_p4.png`、`preview_p4_hi.png` | 第 4 页预览图（110 / 180 dpi） |
| `preview_p5.png`、`preview_p5_hi.png` | 第 5 页预览图（110 / 180 dpi） |
| `preview_p6.png`、`preview_p6_hi.png` | 第 6 页预览图（110 / 180 dpi） |
| `preview_p7.png`、`preview_p7_hi.png` | 第 7 页预览图（110 / 180 dpi） |
| `config.md` | **PPT 专用配置**：基本信息、逐页进度、维护规则、每轮提问与回答记录 |
| `原理问答.md` | **研究原理笔记**：每页制作前问答后总结的原理，随时可调阅 |
| `theme/` | Tongji-Beamer 主题：5 个 `beamer*tongji.sty` + `logo.pdf` |
| `figs/` | 配图文件夹：`fig01`–`fig20`（裁自文献，300 dpi，含原图注）+ `*_cn.png` 中文图注版；`p5_scene3d.png`/`p5_ascan.png`/`p5_bscan.png`（第 5 页自绘）；`contact_sheet.png`、`INDEX.md` |

## 怎么编译

在 `docs/ppt/` 目录下（Git Bash）：

```bash
TEXINPUTS="theme//;" xelatex main.tex
TEXINPUTS="theme//;" xelatex main.tex   # 跑两次，页码/导航才稳定
pdftoppm -png -r 110 -singlefile main.pdf preview_p1
```

若 `main.pdf` 被 PDF 查看器占用无法覆盖，可先编译到临时 jobname（`-jobname=main_build`），关闭查看器后再覆盖 `main.pdf`。

## 制作流程（用户约定）

1. 每做下一页之前，先通过 `AskUserQuestion` 充分对话、提问该页涉及的原理。
2. 问答总结写入 `原理问答.md` 和 `config.md`。
3. 用户说“可以做这一页了”后，再往 `main.tex` 加这一页并编译、预览。
4. 同步更新 `notes/对话记录.md`、`notes/产出文件清单.md`。
