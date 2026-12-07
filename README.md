# RAG 学习助手

一个面向个人学习资料的本地 RAG 问答项目。它可以把 PDF、TXT、DOCX 文档构建成 ChromaDB 向量库，并通过 CLI 或 Web UI 进行带来源上下文的问答。

项目当前定位是单用户、本地运行、轻量部署。API Key、原始资料、向量库、虚拟环境都属于本地运行环境，不应提交到版本控制。

## 功能特性

- 本地知识库问答：基于 ChromaDB 做向量检索，再将相关片段注入对话上下文。
- 多 Provider 支持：Google Gemini、OpenAI 兼容接口、Anthropic Claude。
- 主模型与 Embedding 可分开配置：Anthropic 可用于对话，Embedding 需使用 Gemini 或 OpenAI 兼容服务。
- 文档导入：支持 PDF、TXT、DOCX；PDF 会做文本质量检测，扫描版或乱码页可通过 OCR 流程处理。
- PDF 表格入库：将可识别表格通过内部 `table_to_markdown()` 转成 Markdown，作为独立文本块入库。
- 增量构建：支持按 manifest 处理新增、修改、删除的文档。
- OCR 构建质量报告：构建进度会汇总 PDF 总页数、入库文本页数、OCR 页数、跳过正文页数、跳过原因、平均文本质量和表格跳过情况。
- 检索质量保护：支持低相关度提示、严格未命中策略、可选 LLM rerank。检索阈值可通过 Web UI 滑块实时调节。
- 结构化来源引用：助手回答中的事实使用 `[n]` 编号引用，Web UI 在回答下方按相同编号列出文本来源、页码、内容类型和 score。
- 图表入库（可选）：构建知识库时可调用 OpenAI 兼容多模态模型（默认配置 mimo-v2.5）为 PDF 内嵌图片生成"用户搜得到"的中文描述，作为 `content_type=figure` 文本块入库；命中后 Web UI 会在来源行右侧显示缩略图。
- 检索质量评估：提供本地 JSON/JSONL 评估入口，只执行检索，不调用 LLM 回答。
- 连续对话：默认保留最近 16 轮完整问答，并自动将更早的问答合并为一段上下文，供普通问答和 RAG 使用。
- 长期记忆文档：使用本地私有 `data/memory/memory.md` 保存已确认学习档案，并自动生成待确认草稿。
- Web UI：提供简洁的本地聊天界面、助手回答 Markdown/LaTeX 渲染、RAG 开关、会话重置、资料上传和知识库构建入口。

## 项目结构

```text
myAgent/
├── main.py                  # 交互式 CLI 入口
├── config.py                # 配置与运行时校验
├── pyproject.toml           # 项目元数据与依赖声明
├── requirements.txt         # pip 依赖列表
├── agent/                   # StudyAgent 核心逻辑
├── providers/               # LLM Provider 抽象与实现
├── retrieval/               # Embedding、向量库封装与检索评估
├── knowledge_base/          # 文档加载、切分、知识库构建
├── prompts/                 # 系统提示词
├── templates/               # 可提交的本地记忆模板
├── web/                     # FastAPI Web UI
├── tests/                   # 单元测试
└── data/                    # 本地数据目录，不提交原始资料与向量库
```

## 环境准备

### 本机 DeepSeek + 免费本地 Embedding 测试

本机配置通过项目根目录下不提交的 `.env` 加载。对话可设置
`PROVIDER=openai`、`OPENAI_BASE_URL=https://api.deepseek.com`、
`OPENAI_MODEL=deepseek-flash`；网页 `/setup` 提供仅用于 DeepSeek 官方接口的
密钥输入和连接测试，密钥保存在本机 `.env`，不会返回给前端状态接口。

本地向量化依赖使用 `pip install -r requirements-local.txt` 安装。
设置 `EMBEDDING_PROVIDER=local`、`LOCAL_EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5`
及 `LOCAL_EMBEDDING_CACHE`。模型应预先下载到该缓存目录；运行时仅加载本地文件，
使用 CPU 推理，不调用付费 Embedding API。更换模型后需重建原知识库。
测试配置关闭图表入库、重排、连续对话和长期记忆，并使用严格未命中策略。

推荐使用 Python 3.10 及以上版本。

```bash
python -m venv .venv
```

Windows CMD:

```bat
.venv\Scripts\activate.bat
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

本机如果已有 `Scripts/activate` 这类历史虚拟环境，可以继续本地使用；它只是本机环境，不是仓库内容要求。

安装依赖：

```bash
pip install -e .
```

或：

```bash
pip install -r requirements.txt
```

## 配置

推荐通过环境变量配置 API Key。默认主模型和 Embedding 都使用 Gemini。

Windows CMD:

```bat
set PROVIDER=gemini
set EMBEDDING_PROVIDER=gemini
set GEMINI_API_KEY=your-gemini-key
```

PowerShell:

```powershell
$env:PROVIDER="gemini"
$env:EMBEDDING_PROVIDER="gemini"
$env:GEMINI_API_KEY="your-gemini-key"
```

Linux / macOS:

```bash
export PROVIDER=gemini
export EMBEDDING_PROVIDER=gemini
export GEMINI_API_KEY=your-gemini-key
```

配置校验会在启动 CLI、Web UI 调用、知识库构建时执行。API Key 为空或仍是 `YOUR_...` 占位值时，程序会返回明确的配置错误。

### Provider 配置

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `PROVIDER` | `gemini` | 主对话模型，支持 `gemini`、`anthropic`、`openai` |
| `EMBEDDING_PROVIDER` | `gemini` | 向量化模型，支持 `gemini`、`openai` |
| `EMBEDDING_FALLBACK_PROVIDER` | 空值 | Embedding 失败时的备用 provider，留空表示不自动切换 |
| `GEMINI_API_KEY` | 空值 | Gemini API Key |
| `ANTHROPIC_API_KEY` | `YOUR_ANTHROPIC_API_KEY` | Anthropic API Key |
| `OPENAI_API_KEY` | `YOUR_OPENAI_API_KEY` | OpenAI 或 OpenAI 兼容服务 API Key |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容接口地址 |
| `LONG_TERM_MEMORY_ENABLED` | `true` | 是否启用长期记忆文档 |
| `LONG_TERM_MEMORY_PATH` | `data/memory/memory.md` | 本地私有长期记忆文件 |
| `LONG_TERM_MEMORY_TEMPLATE_PATH` | `templates/memory.template.md` | 长期记忆模板文件 |

使用 OpenAI 兼容本地服务时，可以这样配置：

```bat
set PROVIDER=openai
set OPENAI_BASE_URL=http://localhost:11434/v1
set OPENAI_API_KEY=ollama
```

Anthropic 不提供 Embedding。如果主对话使用 Anthropic，请单独设置 Embedding：

```bat
set PROVIDER=anthropic
set EMBEDDING_PROVIDER=gemini
set ANTHROPIC_API_KEY=your-anthropic-key
set GEMINI_API_KEY=your-gemini-key
```

图表入库的 VLM 调用使用独立的 `MIMO_*` 配置（见"图表入库"小节），与主对话 / Embedding provider 解耦。

### 运行参数

下面这些配置项都是可选的，未设置时使用默认值。所有数值项都做了非法值兜底（空字符串、`abc` 等会自动回退到默认值并按上下界截断）。

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `EMBEDDING_BATCH_SIZE` | `50` | 向量化批大小，按配额或稳定性可调小 |
| `RELEVANCE_THRESHOLD` | `0.70` | 低相关度阈值，max_score 低于该值会触发盲区策略；可在 Web UI 实时调节 |
| `LOW_CONFIDENCE_MODE` | `advisory` | 低相关时的策略：`advisory` 或 `strict` |
| `LOW_CONFIDENCE_ALLOW_GENERAL` | `true` | advisory 模式下是否允许使用通用知识展开作答 |
| `RERANK_ENABLED` | `false` | 是否启用 LLM 重排 |
| `RERANK_CANDIDATE_MULTIPLIER` | `3` | 重排时召回候选数 = `top_k * 该倍数` |
| `RERANK_MAX_CANDIDATES` | `15` | 重排候选上限 |
| `MEMORY_ENABLED` | `true` | 连续对话的初始开关 |
| `MEMORY_MAX_TURNS` | `16` | 保留原文的完整问答轮数，超出的部分自动压缩 |
| `MEMORY_SUMMARY_MAX_CHARS` | `1200` | 较早对话的压缩记录长度上限 |
| `MEMORY_SUMMARY_MAX_TOKENS` | `400` | 每次压缩的模型输出 token 上限 |

一轮包含一个问题和一次成功回答。默认从第 17 轮回答结束起，每多一轮就额外调用一次对话模型，把刚移出窗口的一轮合并进已有的压缩上下文。压缩失败时会保留限长的本地摘录。关闭连续对话会清空近期问答和压缩上下文，重新开启时从新的一轮开始。聊天面板仍显示原有消息，长期学习档案由 `LONG_TERM_MEMORY_ENABLED` 独立控制。

旧版的 `MEMORY_SUMMARY_ENABLED`、`MEMORY_SUMMARY_TRIGGER_TURNS` 和 `MEMORY_KEEP_RECENT_TURNS` 已停用。压缩由连续对话的窗口大小决定。

## 构建知识库

将资料放入 `data/raw/`，然后运行：

```bash
python knowledge_base/build_kb.py
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--input` / `-i` | 指定输入目录，默认 `./data/raw` |
| `--clear` / `-c` | 清空现有向量库后重新构建 |
| `--incremental` / `-n` | 增量构建，只处理变化的文件 |
| `--ocr` / `-o` | 强制启用 OCR |

示例：

```bash
python knowledge_base/build_kb.py --incremental
python knowledge_base/build_kb.py --input ./my_textbooks --clear
```

从旧版升级后，重启应用，点一次“增量构建”即可迁移旧索引。若资料和构建清单一致，程序会直接复制本地保存的向量，成功后再切换索引，无需重新调用模型。新索引从第一批向量开始就会写入检索所需的磁盘文件。

PDF 构建会按页检测文本质量。字体映射损坏时会尝试 OCR。若 OCR 不可用或结果仍不合格，构建器跳过该页正文，继续处理表格和已启用的图表提取。向量库 metadata 会保留页码、抽取方式、文本质量分数和内容类型。

PDF 表格会先由 PyMuPDF 尝试识别，再通过内部 `table_to_markdown()` 转成 Markdown 文本块独立入库。正文块会标记 `content_type=text`；表格块会标记 `content_type=table`、`page_no`、`table_index`、`extraction_method=table_pymupdf`。表格识别失败或转换后的表格文本质量不合格时只跳过表格，不影响该页正文 OCR/text 处理。

构建过程中会通过原有进度输出生成 `[OCR 构建质量报告]`，包括 PDF 文件数、总页数、入库文本页数、OCR 页数、跳过正文页数、跳过原因、平均文本质量、表格块数、跳过表格块数和表格跳过原因。Web UI 的构建状态区会显示构建任务返回的进度消息，不额外写长期报告文件。

OCR 依赖不是核心依赖。如需处理扫描版 PDF 或乱码 PDF，可额外安装：

```bash
pip install pytesseract pillow
```

还需要安装系统级 Tesseract OCR 引擎。Windows 可参考 [UB Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)。当前 OCR 通过 PyMuPDF 渲染页面，不依赖 Poppler 或 `pdf2image`。

开启“构建时抽取图表”后，纯图片 PDF 即使没有文字层、OCR 也未取得可用正文，仍可凭符合提取条件的图片描述入库。检索结果保留原 PDF 页码和缩略图。质量报告中的“跳过正文页数”只统计正文提取，图片处理结果见“图表入库报告”。

## 启动 CLI

```bash
python main.py
```

CLI 命令：

| 命令 | 说明 |
| --- | --- |
| `/reset` | 重置对话历史 |
| `/rag` | 开启知识库检索 |
| `/no-rag` | 关闭知识库检索 |
| `/blindspot-advisory` | 低相关度时允许通用知识回答，并提示未经过私有库校验 |
| `/blindspot-cautious` | advisory 模式 + 不允许通用知识，只给方向性建议 |
| `/blindspot-strict` | 低相关度时优先提示知识库未命中 |
| `/rerank-on` / `/rerank-off` | 开启或关闭 LLM 重排 |
| `/memory-on` / `/memory-off` | 开启或关闭连续对话 |
| `/memory` | 查看长期 memory 与待确认草稿 |
| `/memory-approve <id>` | 确认一条长期 memory 草稿 |
| `/memory-discard <id>` | 丢弃一条长期 memory 草稿 |
| `/memory-clear` | 清空长期 memory，执行前需输入 `yes` 确认 |
| `/status` | 查看当前运行状态 |
| `/help` | 查看命令帮助 |
| `/quit` / `/exit` | 退出程序 |

## 启动 Web UI

```bash
uvicorn web.app:app --reload
```

浏览器打开：

```text
http://127.0.0.1:8000
```

Web UI 提供：

- 聊天问答
- 单轮图片问答
- 助手回答 Markdown 渲染
- LaTeX 公式渲染
- RAG 开关
- 会话重置
- 盲区策略切换（通用回答 / 严格未命中）
- 相关度阈值实时调节（滑块 + 数字框，节流提交）
- LLM 重排开关
- 连续对话开关
- 长期 memory 查看、草稿确认/丢弃、清空
- 运行状态查看
- 知识库资料上传、列表查看和删除
- 知识库增量或全量构建
- 构建进度查看
- 助手回答下方的带编号文本来源列表（与回答正文里的 `[n]` 一一对应）

在 Web UI 中不需要手动输入 slash 命令；CLI 命令对应的界面控件如下：

| CLI 命令 | Web UI 控件 |
| --- | --- |
| `/reset` | "重置对话"按钮 |
| `/rag` / `/no-rag` | "启用 RAG"开关 |
| `/blindspot-advisory` / `/blindspot-strict` | "回答策略"二段选择 |
| `/blindspot-cautious` | 暂无单独控件，可直接通过 CLI 切换；Web 端等价配置是"通用回答"+ 后端环境变量 `LOW_CONFIDENCE_ALLOW_GENERAL=false` |
| 阈值调节 | "相关度阈值"滑块 + 数字框（拖动停顿后自动落库） |
| `/rerank-on` / `/rerank-off` | "LLM 重排"开关 |
| `/memory-on` / `/memory-off` | “会话”面板中的“连续对话”开关 |
| `/memory` | 展开"记忆"面板即可查看 |
| `/memory-approve <id>` / `/memory-discard <id>` | "记忆"面板中的草稿"确认"/"丢弃"按钮 |
| `/memory-clear` | "记忆"面板中的"清空 memory"按钮 |
| `/status` | "状态"面板 |

长期 memory 的真实文件默认是 `data/memory/memory.md`，首次使用时会从 `templates/memory.template.md` 创建。已确认记忆会注入后续回答，用于个性化学习辅导；待确认草稿只作为线索，不会被当作已确认事实。清空长期记忆后，当前聊天窗口、近期问答和压缩上下文仍然保留。

在侧栏按课程新建、命名和切换学习助手。每个助手有独立的资料、检索索引和会话。“原有资料”沿用项目默认知识库，新建助手从空库开始。

在“知识库”上传 `.pdf`、`.txt`、`.docx` 时，可选择“追加资料（同名覆盖）”或“替换此助手全部资料”。上传和移除会自动更新当前助手的索引。更新期间可继续查询上一个版本，构建失败时会保留上一个版本。替换成功前的原始文件保存在该助手的 `previous-uploads` 目录。

聊天框支持上传 `.png`、`.jpg`、`.jpeg`、`.webp` 图片，并随当前这一轮问题发送给多模态模型。图片不会写入长期会话历史，不会进入 `data/raw`，也不会参与知识库检索。

Web UI 只对助手回答启用 Markdown 渲染，支持标题、段落、加粗、列表、引用、链接、行内代码、代码块和 GFM 表格；用户消息、构建状态和来源列表仍按纯文本显示。前端会先用本地内置的 `marked` 解析 Markdown，再用 `DOMPurify` 清洗 HTML，最后通过 KaTeX 自动渲染回答中的 LaTeX 公式。推荐行内公式使用 `\(...\)`，独立公式使用 `\[...\]` 或 `$$...$$`；为避免普通文本误判，默认不启用单 `$...$` 行内公式。

如果模型误把 `\(...\)` 这类公式包进 Markdown 行内代码，或输出了 `\\(...\\)`、`\\omega` 这类过度转义形式，前端会先归一化再交给 KaTeX 渲染；代码块中的内容仍保持原样，不触发公式渲染。

Markdown、DOMPurify 和 KaTeX 都从 `web/static/vendor/` 加载，不依赖 CDN。

当前 Web UI 面向本地单用户使用，没有登录、权限隔离或多租户设计。

## 检索阈值与盲区策略

知识库检索使用余弦相似度，分数被裁剪到 `[0, 1]`，越接近 1 表示与问题方向越一致。需要注意：

- 主流稠密向量（Gemini、OpenAI text-embedding-3 等）受各向异性影响，**任意两段中文文本的相似度通常落在 0.55–0.65**——这是背景噪声水平，不代表内容相关。
- 因此默认阈值 `RELEVANCE_THRESHOLD=0.70`：低于该值视为低相关，触发当前盲区策略。
- 阈值过低（比如 0.30）会让背景噪声永远过线，盲区策略形同虚设；阈值过高则真正命中也会被拦下。

调阈值的两种方式：

- 临时：Web UI 侧栏"回答策略"里直接拖滑块或在数字框输入，停顿约 250 ms 后自动落库。
- 持久：通过环境变量 `RELEVANCE_THRESHOLD` 设置默认值。

盲区策略含义：

| 模式 | 行为 |
| --- | --- |
| `advisory`（默认） | 低相关时允许使用通用知识展开作答，但必须明确标注"未经过私有知识库校验"。 |
| `advisory` + `LOW_CONFIDENCE_ALLOW_GENERAL=false` | 低相关时禁止展开，只给方向性建议（CLI `/blindspot-cautious` 等价）。 |
| `strict` | 低相关时直接 1–3 句告知未命中私有知识库，不展开通用解答。 |

如果切到 `strict` 后模型仍然展开作答，先 `/reset` 一次：之前 `advisory` 留下的长篇 assistant 历史会被新一轮模型当作风格参考，比 retrieval_notice 还有说服力。

## 图表入库（可选）

文本检索碰到电路图、波形、框图这类信息密集的插图时基本失效——纯文字描述里只有图编号，向量检索没法命中。打开图表入库后，构建流程会：

1. 用 PyMuPDF 抽出 PDF 内嵌图片，过滤掉小于 `FIGURE_MIN_PIXELS` 的小图
2. 同一文件里出现 ≥ `FIGURE_DUPLICATE_THRESHOLD` 次的图视为页眉页脚装饰，整书丢弃
3. 把每张图加上"上下文段落 + 标准 prompt"喂给 OpenAI 兼容 VLM，要求生成 100-200 字的结构化描述（图类型、关键元件/坐标轴、核心结论、3-5 个搜索关键词）
4. 装饰图（VLM 自己判定为"装饰图"）和空描述被跳过
5. 描述按 `sha256(image) + 章节标题` 缓存到 `data/figures/cache.json`，重复构建免费命中
6. 图描述以 `content_type=figure` 入库，缩略图按 hash 存到 `data/figures/`，命中时 Web UI 直接在来源行渲染

### 配置

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `FIGURE_EXTRACTION_ENABLED` | `false` | 是否在构建时抽图。CLI 没有专门开关，可通过环境变量打开；Web UI 在"知识库"面板里有勾选 |
| `FIGURE_DESCRIBER_PROVIDER` | `mimo` | 描述 provider，目前实现走 OpenAI 兼容 SDK |
| `MIMO_API_KEY` | 空 | OpenAI 兼容服务的 API key |
| `MIMO_BASE_URL` | 空 | OpenAI 兼容端点（小米 mimo / 智谱 / OpenAI / 本地 Qwen-VL 路由） |
| `MIMO_MODEL` | `mimo-v2.5` | 描述模型名 |
| `FIGURE_DESCRIBER_MAX_TOKENS` | `32768` | 单次描述生成 token 上限（reasoning 模型需足够预算） |
| `FIGURE_DESCRIBER_TEMPERATURE` | `0.2` | 描述生成 temperature |
| `FIGURE_MIN_PIXELS` | `100` | 单边像素小于该值的图片直接跳过 |
| `FIGURE_DUPLICATE_THRESHOLD` | `3` | 同一 PDF 出现 ≥ 该次数的图视为装饰，整书丢弃 |
| `FIGURE_RENDER_PAGE_FALLBACK` | `true` | 没抓到内嵌位图但有较多矢量绘图时，渲染整页作为候选 |
| `FIGURE_RENDER_PAGE_ZOOM` | `1.5` | 整页渲染倍率，越高 VLM 看得越清楚但图越大 |
| `FIGURE_RENDER_PAGE_DRAWING_THRESHOLD` | `50` | 触发整页渲染的最小矢量绘图条数 |
| `FIGURE_CACHE_PATH` | `data/figures/cache.json` | 描述缓存文件 |
| `FIGURE_IMAGE_DIR` | `data/figures` | 缩略图本地保存目录，会被自动 mount 到 `/figures` |

### 启用步骤

```bat
set FIGURE_EXTRACTION_ENABLED=true
set MIMO_API_KEY=your-key
set MIMO_BASE_URL=https://your-mimo-endpoint/v1
set MIMO_MODEL=mimo-v2.5
```

或者保持环境变量默认关，转而在 Web UI"知识库"面板里勾选"构建时抽取图表"，再点击"全量重建"或"增量构建"。Web UI 勾选只对当次构建任务生效，不会改默认值。

### 报错速查

构建报告里出现 `404 Not Found / openresty` 之类、所有图都 `describe_failed`，几乎都是端点配置问题。系统会在第一次失败后短路并打印 `base_url` 和 `model`，照下面 checklist 排查：

1. `MIMO_BASE_URL` 是否以 `/v1` 结尾？OpenAI SDK 默认会拼 `${base_url}/chat/completions`，缺少 `/v1` 时实际请求是 `https://x.com/chat/completions`，nginx 反代直接 404。
2. `MIMO_MODEL` 是否被服务端接受？把名字打错或写成测试模型，部分网关也是回 404。
3. `MIMO_API_KEY` 是否可用？401 / Unauthorized 同样会被短路。

构建启动时会先发一次极小的 ping 请求做自检；自检挂了不会走批量 VLM 调用，所以不会浪费 token，也不会污染图表缓存。

### 注意事项

- 大多数 PDF 教材里的电路图、波形图、框图都是**矢量绘制**的（线段拼出来的），`page.get_images()` 抓不到。系统默认开启"整页渲染回退"（`FIGURE_RENDER_PAGE_FALLBACK=true`）：当一页没有内嵌位图但矢量绘图条数 ≥ `FIGURE_RENDER_PAGE_DRAWING_THRESHOLD` 时，整页渲染成 PNG 让 VLM 描述。
- 如果开了图表入库但构建报告显示 0 张候选图，先确认 `FIGURE_RENDER_PAGE_FALLBACK` 是否开着、再把 `FIGURE_RENDER_PAGE_DRAWING_THRESHOLD` 调小（比如 20）。门槛太低会把所有正文页都渲染了，太高则会漏图。
- 同一张图在不同章节会按章节标题各生成一份描述，避免上下文丢失；缓存键也按 `(sha256, heading)` 拆分。
- 增量构建时只对新增/修改文件抽图，不会让旧文件全量重跑 VLM。
- 如果不想入库的图也烧 token，把 `FIGURE_MIN_PIXELS` 调大或者 `FIGURE_DUPLICATE_THRESHOLD` 调小是最快的成本控制手段。

## 作为库调用

结构化问答：

```python
from agent.study_agent import StudyAgent

agent = StudyAgent()
response = agent.ask_with_metadata("什么是采样定理？", use_rag=True)

print(response.answer)
print(response.used_rag)
print(response.retrieval_failed)
print(response.low_confidence)
print(response.citations)
```

带进度回调的知识库构建：

```python
from knowledge_base.build_kb import build_knowledge_base

events = []
build_knowledge_base("data/raw", incremental=True, progress_callback=events.append)
```

## 检索质量评估

评估入口只做 embedding 和向量检索，不调用 LLM 生成回答。评估集可以是 JSON 数组、包含 `cases` 字段的 JSON 对象，或 JSONL 文件。每条样本至少包含 `question`，并可用 `expected_source` 或 `expected_sources` 标记期望命中的来源。

示例：

```json
[
  {
    "id": "sampling-1",
    "question": "什么是采样定理？",
    "expected_sources": ["信号与系统.pdf"]
  }
]
```

运行：

```bash
python -m retrieval.evaluate data/eval/retrieval_cases.json --top-k 5
python -m retrieval.evaluate data/eval/retrieval_cases.jsonl --json
```

输出会包含 top-k 命中、最高分、是否命中期望来源和低相关度标记，可作为检索回归工具使用。

## 运行测试

```bash
python -m compileall -q main.py config.py agent providers retrieval knowledge_base web tests
python -m unittest discover -s tests -v
```

## 数据与版本控制

仓库应只提交源码、提示词、文档和测试。以下内容属于本地运行产物，不应提交：

- 虚拟环境：`.venv/`、`venv/`、`Scripts/`、`Lib/`、`Include/`、`share/`
- Python 缓存：`__pycache__/`、`*.pyc`
- 本地配置：`.env`
- 原始学习资料：`data/raw/**/*.pdf`、`data/raw/**/*.docx`、`data/raw/**/*.txt`
- 向量库默认使用 `data/chroma_db/`。Windows 路径含非 ASCII 字符时，索引存到当前用户
  `%LOCALAPPDATA%/project4nlp/chroma/` 下按项目路径区分的目录。可用 `CHROMA_PATH` 显式指定存储位置。
  首次切换目录时，请从原资料重新建库。

检索默认融合 BM25 和向量检索。设置 `HYBRID_RETRIEVAL_ENABLED=false` 可回到纯向量检索。
如需启用已有的重排开关，可设置 `RERANK_BACKEND=local` 使用本地 Cross Encoder，
并用 `LOCAL_RERANK_MODEL` 和 `LOCAL_RERANK_CACHE` 选择已下载的模型。
本地重排默认不会自动下载权重。配置不正确时检索保留原候选顺序，运行状态会提示重排回退。

严格模式在缺少可用证据或检索失败时返回对应状态。模型实际引用的文件、页码或 Word 表号随回答展示。
对于已有索引，分块、OCR、图表处理和 Embedding 配置发生变化时，建库会校验配置并重新处理相关资料。
使用同名但不同版本权重时可显式设置 `EMBEDDING_REVISION`。
有简体中文和英文 Tesseract 语言包时，将 `OCR_TESSDATA_PATH` 指向其所在目录即可使用 PyMuPDF 的本地 OCR。
扫描页或文本质量不足的页面会尝试 OCR，普通页面优先使用内嵌文字。
- 真实长期记忆：`data/memory/`
- 构建 manifest：`data/raw/manifest.json`

如果切换了 Embedding provider 或 embedding 模型，建议使用 `--clear` 全量重建向量库，避免新旧向量维度不一致。

## 依赖说明

| 依赖 | 用途 |
| --- | --- |
| `google-generativeai` | Gemini 对话与 Embedding |
| `openai` | OpenAI 及兼容接口 |
| `anthropic` | Anthropic Claude 对话 |
| `chromadb` | 向量数据库 |
| `PyMuPDF` | PDF 文本与表格解析 |
| `python-docx` | DOCX 文档解析 |
| `fastapi` / `uvicorn` | Web API 与本地 Web UI |
| `jinja2` | Web 模板渲染 |
| `httpx` | Web API 测试客户端 |

Provider 工厂采用按需导入。只配置 Gemini 时，不会因为未使用的 Anthropic 或 OpenAI provider 初始化失败。

## 前端资产

`web/static/vendor/` 下随仓库提供 `marked` / `DOMPurify` / `KaTeX` 静态资源，
分别用于助手回答的 Markdown 解析、HTML 清洗和 LaTeX 公式渲染。这些不属于
Python 依赖，不在 `requirements.txt` 中。

## License

MIT
