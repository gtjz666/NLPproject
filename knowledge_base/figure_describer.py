"""
图表 VLM 描述器

把 PDF 页面里抽出的图片喂给多模态 LLM，生成"未来用户用自然语言提问时
能命中"的描述文本。结果以图片内容哈希为键缓存到本地，避免重复构建时反
复烧 token。

设计要点：
- 配置上独立于主对话 provider（FIGURE_DESCRIBER_*），允许把描述工作交给
  另一个端点，比如 mimo。
- 调用走 OpenAI 兼容 SDK，所以任何兼容服务（mimo / OpenAI / 智谱 / 本地
  Qwen-VL 路由）只要支持 chat.completions 的 image_url part 就能跑。
- 缓存键用 image_phash + 章节标题；同一张图出现在不同章节时会得到不同的
  描述，避免上下文丢失。
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


SYSTEM_PROMPT = (
    "你是教材插图索引器。你的目标是让用户用自然语言提问时能命中这张图。"
    "只输出中文描述本身，不要前缀（不要写“这张图展示了”等套话）。"
)

USER_PROMPT_TEMPLATE = """请阅读这张教材插图，并按下列结构生成 100-200 字的中文描述：

1. 一句话指出图的类型：电路图 / 曲线图 / 波形图 / 框图 / 流程图 / 示意图 / 其他。
2. 列出图中关键元件、变量或坐标轴名称。
3. 用一句话给出图所表达的核心结论或关系；如果是曲线图，描述趋势；如果是电路，描述拓扑。
4. 在结尾追加一行“关键词：xxx；xxx；xxx”，列出 3-5 个用户可能用来搜索这张图的提问关键词。

注意：
- 图中可能含有的文字会由另一路 OCR 流程处理，你不需要复述图中的字符串。
- 如果你不确定某个元件名称或变量符号，宁可省略也不要编造。
- 如果这张图明显是装饰性内容（实验照片、人物头像、页眉 logo、纯花纹），只输出一行：装饰图。

<上下文>
PDF 来源：{source}
页码：第 {page_no} 页
章节标题：{heading}
</上下文>"""


FULL_PAGE_PROMPT_TEMPLATE = """这是教材的一整页扫描或渲染图，可能同时包含正文和插图。
你的任务只针对其中的非文字内容（电路图、波形图、框图、示意图等），生成 100-200 字的中文描述：

1. 先指出本页有几张图，每张图的类型（电路图 / 曲线图 / 波形图 / 框图 / 流程图 / 示意图 / 其他）。
2. 对每张图列出关键元件、变量或坐标轴名称，以及核心结论或趋势/拓扑。
3. 在结尾追加一行“关键词：xxx；xxx；xxx”，列出 3-5 个用户可能用来搜索本页插图的提问关键词。

注意：
- 不要复述本页正文里的整段文字（OCR 已经覆盖），只描述图本身。
- 如果整页只有正文、没有可识别的插图，只输出一行：装饰图。
- 如果你不确定某个元件名称或符号，宁可省略也不要编造。

<PDF_CONTEXT_FULL_PAGE>
PDF 来源：{source}
页码：第 {page_no} 页
章节标题：{heading}
</PDF_CONTEXT_FULL_PAGE>"""


@dataclass
class FigureDescription:
    text: str
    is_decorative: bool
    model: str


def _log_usage(
    logger_: logging.Logger,
    source: str,
    page_no: int,
    response,
    *,
    retry: bool,
) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    prompt = getattr(usage, "prompt_tokens", None) or 0
    completion = getattr(usage, "completion_tokens", None) or 0
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None) or 0 if details else 0
    suffix = "（重试）" if retry else ""
    logger_.warning(
        "VLM token 用量%s: %s 第 %s 页 | prompt=%d completion=%d reasoning=%d",
        suffix, source, page_no, prompt, completion, reasoning,
    )


class FigureDescriberError(RuntimeError):
    """所有 figure_describer 内部抛出的错误统一类型。"""


class FigureDescriberCache:
    """
    描述缓存。键 = sha256(image_bytes) + 章节标题哈希；这样同一张图出现在
    不同章节时会重新生成（教材里复用插图很常见，章节变了语义就变）。
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data: dict[str, dict] = {}
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("figure cache 解析失败，将重置: %s", exc)
                self._data = {}
        else:
            self._data = {}
        self._loaded = True

    def get(self, key: str) -> dict | None:
        with self._lock:
            self._ensure_loaded()
            return self._data.get(key)

    def put(self, key: str, value: dict):
        with self._lock:
            self._ensure_loaded()
            self._data[key] = value
            self._flush()

    def _flush(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def make_key(image_sha256: str, heading: str, recipe: str = "") -> str:
        heading_hash = hashlib.sha1(
            (heading or "").encode("utf-8")
        ).hexdigest()[:8]
        if recipe:
            return f"{image_sha256}:{heading_hash}:{recipe}"
        return f"{image_sha256}:{heading_hash}"


class FigureDescriber:
    """OpenAI 兼容多模态描述器。"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        cache: FigureDescriberCache,
        *,
        max_tokens: int = 400,
        temperature: float = 0.2,
    ):
        if not api_key:
            raise FigureDescriberError(
                "FIGURE_DESCRIBER api_key 为空（mimo 需要 MIMO_API_KEY）"
            )
        self.model = model
        self.cache = cache
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.endpoint_fingerprint = hashlib.sha256((base_url or "").encode("utf-8")).hexdigest()

        # 延迟到这里 import，避免 openai 还没装好的环境跑别的功能也炸。
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url or None)

    @classmethod
    def from_config(cls) -> "FigureDescriber":
        from config import (
            FIGURE_CACHE_PATH,
            FIGURE_DESCRIBER_MAX_TOKENS,
            FIGURE_DESCRIBER_TEMPERATURE,
            MIMO_API_KEY,
            MIMO_BASE_URL,
            MIMO_MODEL,
        )

        cache = FigureDescriberCache(FIGURE_CACHE_PATH)
        return cls(
            api_key=MIMO_API_KEY,
            base_url=MIMO_BASE_URL,
            model=MIMO_MODEL,
            cache=cache,
            max_tokens=FIGURE_DESCRIBER_MAX_TOKENS,
            temperature=FIGURE_DESCRIBER_TEMPERATURE,
        )

    @staticmethod
    def _unpack_response(response) -> tuple[str, str]:
        """从 OpenAI 兼容响应里取 (content_text, finish_reason)。

        - mimo 等 reasoning 模型会在思考结束后把答案放在 message.content；
          reasoning_content 仅供调试，不参与索引。
        - finish_reason 用来判断是不是因为预算耗尽截断了输出。
        """
        try:
            choice = response.choices[0]
        except (AttributeError, IndexError):
            return "", ""
        content = getattr(choice.message, "content", None) or ""
        finish_reason = getattr(choice, "finish_reason", "") or ""
        return content, finish_reason

    def verify(self) -> None:
        """
        发一次极小的 chat 请求验证 endpoint + model + key 是否可用。
        404/401 等典型错误能在花 token 前就暴露。
        """
        try:
            self.client.chat.completions.create(
                model=self.model,
                max_tokens=8,
                max_completion_tokens=8,
                temperature=0.0,
                messages=[{"role": "user", "content": "ping"}],
            )
        except Exception as exc:
            base_url = getattr(self.client, "base_url", None) or "<sdk default>"
            raise FigureDescriberError(
                f"VLM endpoint 自检失败 (base_url={base_url}, model={self.model}): {exc}"
            ) from exc

    def describe(
        self,
        image_bytes: bytes,
        *,
        mime_type: str,
        source: str,
        page_no: int,
        heading: str,
        is_full_page_render: bool = False,
    ) -> FigureDescription:
        sha = hashlib.sha256(image_bytes).hexdigest()
        if is_full_page_render:
            prompt = FULL_PAGE_PROMPT_TEMPLATE.format(
                source=source,
                page_no=page_no,
                heading=heading or "（未识别）",
            )
        else:
            prompt = USER_PROMPT_TEMPLATE.format(
                source=source,
                page_no=page_no,
                heading=heading or "（未识别）",
            )
        recipe = hashlib.sha256(json.dumps([
            self.model, self.endpoint_fingerprint, self.temperature, self.max_tokens,
            SYSTEM_PROMPT, prompt, mime_type,
        ], ensure_ascii=False).encode("utf-8")).hexdigest()
        cache_key = FigureDescriberCache.make_key(sha, heading or "", recipe)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return FigureDescription(
                text=cached.get("text", ""), is_decorative=bool(cached.get("is_decorative", False)),
                model=cached.get("model", self.model),
            )
        data_url = f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                # 同时传 OpenAI 旧字段 max_tokens 和新字段 max_completion_tokens：
                # mimo 等部分实现只识别 max_completion_tokens，OpenAI 官方端互相
                # 兼容，传两份不会冲突。
                max_tokens=self.max_tokens,
                max_completion_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ],
            )
        except Exception as exc:
            # 把 base_url + model 一起带上，404/认证错最常见的原因就是这两条配错。
            base_url = getattr(self.client, "base_url", None) or "<sdk default>"
            raise FigureDescriberError(
                f"调用图表描述模型失败 (base_url={base_url}, model={self.model}): {exc}"
            ) from exc

        text, finish_reason = self._unpack_response(response)
        _log_usage(logger, source, page_no, response, retry=False)
        # mimo / 其他 reasoning 模型会把 max_completion_tokens 同时用于 thinking。
        # 如果思考吃完了预算、最终 content 留空（finish_reason=length），用 4×
        # 预算重试一次再放弃，避免成本翻倍但没有结果。
        if not text and finish_reason == "length":
            logger.warning(
                "%s 第 %s 页 figure 描述被截断（reasoning 吃光预算），按 4× 预算重试",
                source,
                page_no,
            )
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens * 4,
                    max_completion_tokens=self.max_tokens * 4,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": data_url}},
                            ],
                        },
                    ],
                )
            except Exception as exc:
                base_url = getattr(self.client, "base_url", None) or "<sdk default>"
                raise FigureDescriberError(
                    f"调用图表描述模型失败（重试阶段）(base_url={base_url}, model={self.model}): {exc}"
                ) from exc
            text, finish_reason = self._unpack_response(response)
            _log_usage(logger, source, page_no, response, retry=True)

        text = (text or "").strip()
        is_decorative = _looks_decorative(text)
        result = FigureDescription(
            text=text,
            is_decorative=is_decorative,
            model=self.model,
        )
        self.cache.put(
            cache_key,
            {
                "text": text,
                "is_decorative": is_decorative,
                "model": self.model,
            },
        )
        return result


_DECORATIVE_MARKERS: tuple[str, ...] = ("装饰图", "装饰性图", "装饰内容")


def _looks_decorative(text: str) -> bool:
    head = (text or "").strip().splitlines()[:1]
    if not head:
        return False
    first_line = head[0].strip().rstrip("。")
    return first_line in _DECORATIVE_MARKERS


def filter_unique_figures(
    figures: Iterable[dict],
    *,
    duplicate_threshold: int,
) -> list[dict]:
    """
    把同一文件里出现 >= duplicate_threshold 次的图视为页眉页脚装饰，整书丢弃。

    figures 期望每项至少含 {"sha256": str, "source": str, ...}；返回过滤后的
    list，原顺序保持。
    """
    counts: dict[tuple[str, str], int] = {}
    for fig in figures:
        key = (fig.get("source", ""), fig.get("sha256", ""))
        counts[key] = counts.get(key, 0) + 1

    duplicate_keys = {
        key for key, count in counts.items()
        if count >= duplicate_threshold
    }
    return [
        fig for fig in figures
        if (fig.get("source", ""), fig.get("sha256", "")) not in duplicate_keys
    ]
