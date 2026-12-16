# RAG 学习助手

面向课程学习的本地问答工具，支持将 PDF、TXT 和 DOCX 导入知识库，按课程检索并显示回答出处。项目另含一套图书馆座位查询 Agent，可用自然语言查询两馆的模拟数据。

软件架构和实现流程见[技术设计](docs/技术设计.md)。

## Windows 快速启动

在仓库根目录使用本机 Python 3.10 或更高版本。依赖已装好时，直接运行第二条命令。

```powershell
python -X utf8 -m pip install --user -r requirements.txt
python -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```

打开 [本机首页](http://127.0.0.1:8000)。在侧栏选取或新建学习助手，再用「上传并建库」导入资料。命令行模式使用 `python main.py`，进入后输入 `/help` 查看命令。

## 模型配置

在仓库根目录的 `.env` 或当前 PowerShell 会话配置模型。对话和向量化可以分别选择服务。

| 用途 | 选择与配置 |
| --- | --- |
| 默认 Gemini | `PROVIDER=gemini`、`EMBEDDING_PROVIDER=gemini`，填写 `GEMINI_API_KEY`。 |
| DeepSeek 对话 | 在[本机连接页](http://127.0.0.1:8000/setup)填写密钥和模型名。也可设置 `PROVIDER=openai`、`OPENAI_BASE_URL=https://api.deepseek.com`、`OPENAI_MODEL`、`OPENAI_API_KEY`。 |
| 其他 OpenAI 兼容服务 | 同样设 `PROVIDER=openai`，填写实际服务地址、模型名和密钥。兼容服务提供向量接口时可设 `EMBEDDING_PROVIDER=openai`。 |
| Anthropic 对话 | 设置 `PROVIDER=anthropic`、`ANTHROPIC_API_KEY`，并另选向量化服务。 |
| 本地向量化 | 安装 `requirements-local.txt`，设置 `EMBEDDING_PROVIDER=local` 和 `LOCAL_EMBEDDING_CACHE`。 |

本地向量化使用预先下载的模型。默认模型为 `BAAI/bge-small-zh-v1.5`，可通过 `LOCAL_EMBEDDING_MODEL` 指定。缓存目录可通过 `LOCAL_EMBEDDING_CACHE` 指定。安装命令如下。

```powershell
python -X utf8 -m pip install --user -r requirements-local.txt
```

`EMBEDDING_FALLBACK_PROVIDER` 可指定备用服务，留空时维持当前服务。模型和运行参数的完整默认值见 [config.py](config.py)。

## 学习助手与知识库

- 网页支持多个学习助手，各自保存资料、索引和会话。「上传并建库」可追加资料或替换该助手的全部资料，更新过程中仍可查询上一次成功构建的索引。
- 命令行默认从 `data/raw/` 读取资料。用 `--input` 指定其他目录，用 `--incremental` 依据变动更新，用 `--clear` 全量重建。更换向量化模型或索引位置后，用原始资料重建索引。
- PDF 会按页检查正文质量并保留出处。表格可转成独立文本块。需要处理扫描页时可用 `--ocr`。系统需安装 Tesseract，语言包路径可用 `OCR_TESSDATA_PATH` 设置。Windows 上的可选 OCR 依赖可用 `python -m pip install --user pytesseract pillow` 安装。

```powershell
python knowledge_base/build_kb.py --incremental
```

默认索引目录是 `data/chroma_db/`。Windows 项目路径含非 ASCII 字符时，索引默认放在当前用户的 `%LOCALAPPDATA%/project4nlp/chroma/` 下，可用 `CHROMA_PATH` 指定位置。

<details>
<summary>命令行建库选项</summary>

| 选项 | 用途 |
| --- | --- |
| `--input` / `-i` | 指定资料目录，默认 `data/raw/`。 |
| `--incremental` / `-n` | 只处理新增、修改和移除的文档。 |
| `--clear` / `-c` | 使用当前资料与配置全量重建。 |
| `--ocr` / `-o` | 显式启用 OCR。 |

构建进度会显示正文页、OCR 页、跳过页以及表格处理情况。增量构建失败时，可从进度信息定位文件并继续查询已发布的索引。

</details>

### 检索和会话

- 默认融合 BM25 与向量检索，设置 `HYBRID_RETRIEVAL_ENABLED=false` 可切换到纯向量检索。可选重排由 `RERANK_ENABLED` 控制，`RERANK_BACKEND=local` 使用本地 Cross Encoder，模型与缓存分别通过 `LOCAL_RERANK_MODEL` 和 `LOCAL_RERANK_CACHE` 配置。
- 网页可调 `RELEVANCE_THRESHOLD` 对应的相关度阈值。低相关时，`advisory` 模式提示答案未经过知识库校验，`strict` 模式提示证据不足。`LOW_CONFIDENCE_ALLOW_GENERAL=false` 可进一步约束通用回答。
- 回答用 `[n]` 标明出处，网页显示文件名和可用的页码等信息。单轮可上传图片给多模态模型。回答支持 Markdown 和 LaTeX 显示。
- `MEMORY_ENABLED` 控制连续对话，默认保留最近 16 轮并压缩较早内容。`LONG_TERM_MEMORY_ENABLED` 单独控制学习档案，草稿经确认后才写入档案。

### 可选图表入库

在知识库面板勾选「构建时抽取图表」，或设置 `FIGURE_EXTRACTION_ENABLED=true`。这个功能通过独立的 OpenAI 兼容多模态接口生成可检索的图片描述。

- `MIMO_BASE_URL` 指定兼容 API 地址，`MIMO_MODEL` 指定视觉模型，`MIMO_API_KEY` 填写该接口的密钥。
- 稠密矢量页面可通过 `FIGURE_RENDER_PAGE_FALLBACK` 走整页渲染，`FIGURE_RENDER_PAGE_DRAWING_THRESHOLD` 控制触发条件。命中图表时，来源列表可显示页码和缩略图。
- 如果图表描述接口返回 404，先核对接口地址和模型名。返回 401 时核对密钥。

## 图书馆座位查询 Agent

从首页进入[图书馆助手](http://127.0.0.1:8000/library)，使用支持原生工具调用的 OpenAI 兼容模型。助手可查两馆的开放信息和可预约座位，网页能展开工具参数和结果。运行方式、演示提问和评分集中在[图书馆座位查询 Agent 运行与验收](docs/图书馆座位查询Agent_运行与验收.md)。

## 评估与测试

```powershell
python -m retrieval.evaluate data/eval/retrieval_cases.json --top-k 5
python -m unittest discover -s tests
```

检索评估接受 JSON 或 JSONL。每题至少填写 `question`，可用 `expected_sources` 标记期望命中的资料，使用 `--json` 导出结果。示例样本为 `{"question": "什么是采样定理？", "expected_sources": ["信号与系统.pdf"]}`。该命令只运行向量化与检索。历史结果见[测试报告](docs/测试报告.docx)。

<details>
<summary>常用 CLI 命令和 Python 调用</summary>

| 命令 | 用途 |
| --- | --- |
| `/rag`、`/no-rag` | 切换知识库检索。 |
| `/reset`、`/status` | 重置或查看会话。 |
| `/rerank-on`、`/rerank-off` | 切换重排。 |
| `/memory`、`/memory-on`、`/memory-off` | 查看学习档案或切换连续对话。 |

通过 `StudyAgent.ask_with_metadata()` 可以同时取得回答正文和来源列表，例如：

```python
from agent.study_agent import StudyAgent

response = StudyAgent().ask_with_metadata("什么是采样定理？", use_rag=True)
print(response.answer, response.citations)
```

</details>

## 代码与本地数据

| 路径 | 用途 |
| --- | --- |
| `agent/`、`providers/` | 问答编排、图书馆工具和模型接口 |
| `knowledge_base/`、`retrieval/` | 文档解析、分块、索引、检索与评估 |
| `web/`、`tests/` | 网页与 API、自动化测试 |

密钥、`.env`、原始课件、向量索引、模型权重、运行日志和真实学习档案保存在本机。

## 许可证

MIT
