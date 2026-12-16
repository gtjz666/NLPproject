# 项目迁移说明

> **项目来源**：本项目主体部分继承自非公开个人项目 [`RAG-based-Study-Assistant`](https://github.com/Mexodus-Br/RAG-based-Study-Assistant.git)
>
> **归档路径**：前身项目源码及相应文档位于 `/RAG_Based_Study_Assistant.zip`

![私有仓库首页截图](screenshot.png)

## 原项目已实现功能

### 核心检索与问答

* **本地知识库问答**：基于 `ChromaDB` 进行向量检索，并将相关片段精准注入对话上下文。
* **检索质量保护**：支持低相关度提示、严格未命中策略及可选的 `LLM rerank`，且检索阈值可自由调节。
* **结构化来源引用**：助手回答中的事实依据使用 `[n]` 编号标注，Web UI 会在回答下方按相同编号列出文本来源、页码、内容类型及 `score`。

### 文档解析与知识库构建

* **多格式文档导入**：支持 `PDF`、`TXT`、`DOCX` 格式；针对 PDF 自动进行文本质量检测，扫描版或乱码页可通过 Tesseract OCR 流程处理。
* **PDF 表格入库**：通过内部 `table_to_markdown()` 函数将可识别表格转为 Markdown 格式，作为独立文本块入库。
* **图表多模态入库**：构建知识库时可调用 OpenAI 兼容多模态模型，为 PDF 内嵌图片生成“用户搜得到”的中文描述，并以 `content_type=figure` 作为文本块入库；检索命中后，Web UI 会在来源行右侧展示缩略图。
* **增量构建**：支持依据 `manifest` 自动处理新增、修改与删除的文档，避免全量重建。
* **OCR 构建质量报告**：构建进度实时汇总 PDF 总页数、入库页数、OCR 页数、跳过页数、跳过原因、平均文本质量及表格跳过情况。

### 记忆管理与模型兼容

* **Provider 兼容层**：内置 `Google Gemini`、`OpenAI`、`Anthropic` 兼容接口。
* **长期记忆文档**：使用本地私有 `data/memory/memory.md` 保存已确认的学习档案，并支持自动生成待确认草稿。

### 交互界面

* **Web UI**：提供简洁的本地聊天界面，支持助手回答的 `Markdown / LaTeX` 渲染，并集成 RAG 开关、会话重置、资料上传及知识库构建入口。