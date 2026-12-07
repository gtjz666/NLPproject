"""
文档加载器
支持 PDF、TXT、DOCX 格式
支持 OCR 识别扫描版 PDF
"""
import hashlib
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

MIN_QUALITY_TEXT_CHARS = 30
MIN_TEXT_QUALITY_SCORE = 0.65
MAX_SUSPICIOUS_GLYPH_RATIO = 0.02
OCR_LANGUAGE = "chi_sim+eng"
OCR_ZOOM = 2.0
OCR_MUPDF_DPI = 180


@dataclass(frozen=True)
class TextQuality:
    score: float
    usable: bool
    reason: str


def _normalize_rel_path(path: str) -> str:
    """统一相对路径格式，便于跨平台比对。"""
    return path.replace("\\", "/")


def _is_cjk_unified(ch: str) -> bool:
    code = ord(ch)
    return 0x4E00 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF


def _is_suspicious_pdf_glyph(ch: str) -> bool:
    code = ord(ch)
    if (
        code == 0xFFFD
        or 0x0000 <= code <= 0x0008
        or 0x000E <= code <= 0x001F
        or 0x007F <= code <= 0x009F
        or 0xE000 <= code <= 0xF8FF
        or 0xFFF0 <= code <= 0xFFFF
        or 0x3100 <= code <= 0x318F
        or 0x1200 <= code <= 0x137F
    ):
        return True

    if ch.isascii() or _is_cjk_unified(ch) or 0x0370 <= code <= 0x03FF:
        return False
    if 0x1D400 <= code <= 0x1D7FF:
        return False
    if 0xFF00 <= code <= 0xFFEF:
        return False

    return unicodedata.category(ch).startswith("L")


def _is_expected_text_char(ch: str) -> bool:
    if ch.isspace() or ch.isascii():
        return True
    if _is_cjk_unified(ch):
        return True
    code = ord(ch)
    if 0x3000 <= code <= 0x303F or 0xFF00 <= code <= 0xFFEF:
        return True
    if 0x0370 <= code <= 0x03FF:
        return True
    if 0x1D400 <= code <= 0x1D7FF:
        return True
    category = unicodedata.category(ch)
    return category[0] in {"N", "P", "S"}


def assess_text_quality(text: str) -> TextQuality:
    """Estimate whether extracted PDF text is readable enough to enter RAG."""
    compact = "".join(ch for ch in text if not ch.isspace())
    if not compact:
        return TextQuality(score=0.0, usable=False, reason="empty")

    total = len(compact)
    suspicious = sum(1 for ch in compact if _is_suspicious_pdf_glyph(ch))
    expected = sum(1 for ch in compact if _is_expected_text_char(ch))
    controls = sum(1 for ch in compact if unicodedata.category(ch) in {"Cc", "Cf"})
    replacement = compact.count("\ufffd")

    expected_ratio = expected / total
    suspicious_ratio = suspicious / total
    control_ratio = controls / total
    replacement_ratio = replacement / total
    score = max(
        0.0,
        min(
            1.0,
            expected_ratio
            - suspicious_ratio * 1.5
            - control_ratio
            - replacement_ratio * 2,
        ),
    )

    if total < MIN_QUALITY_TEXT_CHARS:
        return TextQuality(score=round(score, 3), usable=False, reason="too_short")
    if replacement_ratio > 0.02:
        return TextQuality(score=round(score, 3), usable=False, reason="replacement_chars")
    if control_ratio > 0.03:
        return TextQuality(score=round(score, 3), usable=False, reason="control_chars")
    if suspicious_ratio > MAX_SUSPICIOUS_GLYPH_RATIO:
        return TextQuality(score=round(score, 3), usable=False, reason="suspicious_glyphs")
    if score < MIN_TEXT_QUALITY_SCORE:
        return TextQuality(score=round(score, 3), usable=False, reason="low_readability")

    return TextQuality(score=round(score, 3), usable=True, reason="ok")


def assess_table_text_quality(text: str) -> TextQuality:
    """
    Estimate whether extracted table text is safe enough to enter RAG.

    表格常常很短，所以不能沿用正文的最小字符数门槛；但仍要拦截
    PDF 字体映射损坏导致的异常字形。
    """
    compact = "".join(ch for ch in text if not ch.isspace())
    if not compact:
        return TextQuality(score=0.0, usable=False, reason="empty")

    total = len(compact)
    suspicious = sum(1 for ch in compact if _is_suspicious_pdf_glyph(ch))
    expected = sum(1 for ch in compact if _is_expected_text_char(ch))
    controls = sum(1 for ch in compact if unicodedata.category(ch) in {"Cc", "Cf"})
    replacement = compact.count("\ufffd")

    expected_ratio = expected / total
    suspicious_ratio = suspicious / total
    control_ratio = controls / total
    replacement_ratio = replacement / total
    score = max(
        0.0,
        min(
            1.0,
            expected_ratio
            - suspicious_ratio * 1.5
            - control_ratio
            - replacement_ratio * 2,
        ),
    )

    if replacement_ratio > 0.02:
        return TextQuality(score=round(score, 3), usable=False, reason="replacement_chars")
    if control_ratio > 0.03:
        return TextQuality(score=round(score, 3), usable=False, reason="control_chars")
    if suspicious_ratio > MAX_SUSPICIOUS_GLYPH_RATIO:
        return TextQuality(score=round(score, 3), usable=False, reason="suspicious_glyphs")
    if total >= MIN_QUALITY_TEXT_CHARS and score < MIN_TEXT_QUALITY_SCORE:
        return TextQuality(score=round(score, 3), usable=False, reason="low_readability")

    return TextQuality(score=round(score, 3), usable=True, reason="ok")


@lru_cache(maxsize=1)
def _get_ocr_unavailable_reason() -> str | None:
    from config import OCR_TESSDATA_PATH

    if OCR_TESSDATA_PATH:
        root = Path(OCR_TESSDATA_PATH)
        missing = [lang for lang in OCR_LANGUAGE.split("+") if not (root / f"{lang}.traineddata").is_file()]
        return f"本地 OCR 缺少语言包: {', '.join(missing)}" if missing else None
    try:
        import pytesseract
    except ImportError as exc:
        return f"pytesseract 未安装: {exc}"

    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:
        return f"Tesseract OCR 不可用: {exc}"

    return None


def _ocr_page(page) -> str:
    from config import OCR_TESSDATA_PATH

    if OCR_TESSDATA_PATH:
        parsed = page.get_textpage_ocr(
            language=OCR_LANGUAGE, dpi=OCR_MUPDF_DPI, full=True, tessdata=OCR_TESSDATA_PATH,
        )
        return page.get_text("text", textpage=parsed)

    import fitz
    import pytesseract
    from PIL import Image

    matrix = fitz.Matrix(OCR_ZOOM, OCR_ZOOM)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return pytesseract.image_to_string(image, lang=OCR_LANGUAGE)


def _page_document(
    content: str,
    source: str | None,
    page_no: int,
    method: str,
    quality: TextQuality,
    content_type: str = "text",
) -> dict:
    doc = {
        "content": content,
        "metadata": {
            "page_no": page_no,
            "extraction_method": method,
            "text_quality": quality.score,
            "content_type": content_type,
        },
    }
    if source is not None:
        doc["source"] = source
    return doc


def _escape_markdown_cell(value) -> str:
    text = "" if value is None else str(value)
    text = re.sub(r"\s*\n\s*", "<br>", text.strip())
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return text.replace("|", "\\|")


def _table_to_rows(table) -> list[list[str]]:
    raw_rows = table.extract() if hasattr(table, "extract") else table
    rows: list[list[str]] = []
    for raw_row in raw_rows or []:
        if raw_row is None:
            continue
        row = [_escape_markdown_cell(cell) for cell in list(raw_row)]
        if any(cell for cell in row):
            rows.append(row)
    return rows


def _rows_to_markdown(rows: list[list[str]]) -> str:
    column_count = max(len(row) for row in rows)
    normalized_rows = [
        row + [""] * (column_count - len(row))
        for row in rows
    ]

    header = [
        cell if cell else f"列{idx + 1}"
        for idx, cell in enumerate(normalized_rows[0])
    ]
    separator = ["---"] * column_count
    body = normalized_rows[1:]

    markdown_rows = [header, separator, *body]
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in markdown_rows
    )


def table_to_markdown(table) -> str:
    """
    将 PyMuPDF 表格对象转换为 Markdown。

    空表格会返回空字符串，调用方据此跳过入库。
    """
    rows = _table_to_rows(table)
    if not rows:
        return ""

    return _rows_to_markdown(rows)


def _iter_page_tables(page):
    if not hasattr(page, "find_tables"):
        return []

    finder = page.find_tables()
    tables = getattr(finder, "tables", finder)
    return list(tables or [])


def _table_document(
    content: str,
    source: str | None,
    page_no: int,
    table_index: int,
) -> dict:
    doc = {
        "content": content,
        "metadata": {
            "page_no": page_no,
            "table_index": table_index,
            "content_type": "table",
            "extraction_method": "table_pymupdf",
        },
    }
    if source is not None:
        doc["source"] = source
    return doc


def _extract_page_table_documents(
    page,
    source: str | None,
    page_no: int,
    report: dict | None = None,
) -> list[dict]:
    try:
        tables = _iter_page_tables(page)
    except Exception as exc:
        logger.warning(
            "%s 第 %s 页表格识别失败，已跳过表格: %s",
            source or "PDF",
            page_no,
            exc,
        )
        return []

    documents = []
    for table_index, table in enumerate(tables):
        rows = _table_to_rows(table)
        if not rows:
            continue
        quality_text = "\n".join(" ".join(row) for row in rows)
        quality = assess_table_text_quality(quality_text)
        if not quality.usable:
            if report is not None:
                report["skipped_table_blocks"] += 1
                _add_table_skip_reason(report, quality.reason)
            logger.warning(
                "%s 第 %s 页表格 %s 文本质量不合格，已跳过 (reason=%s, score=%.3f)",
                source or "PDF",
                page_no,
                table_index,
                quality.reason,
                quality.score,
            )
            continue
        markdown = _rows_to_markdown(rows)
        if not markdown.strip():
            continue
        content = f"表格 {table_index + 1}（第 {page_no} 页）\n\n{markdown}"
        documents.append(_table_document(content, source, page_no, table_index))
    return documents


def _figure_document(
    content: str,
    source: str | None,
    page_no: int,
    figure_index: int,
    metadata_extra: dict | None = None,
) -> dict:
    metadata = {
        "page_no": page_no,
        "figure_index": figure_index,
        "content_type": "figure",
        "extraction_method": "vlm",
    }
    if metadata_extra:
        metadata.update(metadata_extra)
    doc: dict = {"content": content, "metadata": metadata}
    if source is not None:
        doc["source"] = source
    return doc


def _guess_image_mime(ext: str) -> str:
    ext = (ext or "").lower().lstrip(".")
    if ext in {"jpg", "jpeg"}:
        return "image/jpeg"
    if ext == "png":
        return "image/png"
    if ext == "webp":
        return "image/webp"
    if ext in {"jp2", "jpx"}:
        return "image/jp2"
    return "image/png"


def _count_page_drawings(page) -> int:
    """估计一页矢量绘图条数；用来判定矢量电路/波形页。"""
    if not hasattr(page, "get_drawings"):
        return 0
    try:
        return len(list(page.get_drawings()))
    except Exception:
        return 0


def _render_page_as_figure(
    page,
    *,
    source: str | None,
    page_no: int,
    zoom: float,
) -> dict | None:
    """
    把整页渲染成 PNG 作为 figure 候选，供 VLM 描述矢量电路/波形/框图。
    渲染前先检查 PyMuPDF 是否可用；若失败返回 None，由调用方静默跳过。
    """
    try:
        import fitz
    except Exception:
        return None
    try:
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        png_bytes = pix.tobytes("png")
    except Exception as exc:
        logger.warning(
            "%s 第 %s 页渲染回退失败: %s",
            source or "PDF",
            page_no,
            exc,
        )
        return None

    sha = hashlib.sha256(png_bytes).hexdigest()
    return {
        "image_bytes": png_bytes,
        "ext": "png",
        "mime_type": "image/png",
        "width": pix.width,
        "height": pix.height,
        "sha256": sha,
        "source": source,
        "page_no": page_no,
        "figure_index": 0,
        # 用一个独特的标记，方便 build_kb 在调用 VLM 时改 prompt（"这是整页"
        # 而不是"这是一张插图"）。
        "is_full_page_render": True,
    }


def _extract_page_figure_raw(
    page,
    *,
    source: str | None,
    page_no: int,
    min_pixels: int,
) -> list[dict]:
    """
    抽取一页里所有内嵌图片的原始字节与基本元信息。

    返回每项：
        {
            "image_bytes": bytes,
            "ext": "png" / "jpeg" / ...,
            "mime_type": "image/png",
            "width": int, "height": int,
            "sha256": str,
            "source": source, "page_no": page_no,
            "figure_index": idx in page,
        }

    过滤规则只在这里做静态尺寸过滤，更复杂的去重 / VLM 判定留给后续阶段，
    避免把策略硬绑在 PyMuPDF 调用现场。
    """
    if not hasattr(page, "get_images"):
        return []

    try:
        images_meta = list(page.get_images(full=True))
    except Exception as exc:
        logger.warning(
            "%s 第 %s 页 get_images 失败，已跳过: %s",
            source or "PDF",
            page_no,
            exc,
        )
        return []

    parent = getattr(page, "parent", None)
    if parent is None:
        return []

    out: list[dict] = []
    for figure_index, meta in enumerate(images_meta):
        if not meta:
            continue
        xref = meta[0]
        try:
            data = parent.extract_image(xref)
        except Exception as exc:
            logger.warning(
                "%s 第 %s 页 figure %s 提取失败: %s",
                source or "PDF",
                page_no,
                figure_index,
                exc,
            )
            continue
        if not data:
            continue
        image_bytes = data.get("image")
        if not image_bytes:
            continue
        width = int(data.get("width") or 0)
        height = int(data.get("height") or 0)
        if width and height and (width < min_pixels or height < min_pixels):
            continue
        ext = (data.get("ext") or "").lower()
        sha = hashlib.sha256(image_bytes).hexdigest()
        out.append(
            {
                "image_bytes": image_bytes,
                "ext": ext,
                "mime_type": _guess_image_mime(ext),
                "width": width,
                "height": height,
                "sha256": sha,
                "source": source,
                "page_no": page_no,
                "figure_index": figure_index,
            }
        )
    return out


def _new_pdf_report(source: str | None, path: str, total_pages: int) -> dict:
    return {
        "source": source or Path(path).name,
        "total_pages": total_pages,
        "indexed_pages": 0,
        "ocr_pages": 0,
        "skipped_pages": 0,
        "skip_reasons": {},
        "quality_scores": [],
        "table_blocks": 0,
        "skipped_table_blocks": 0,
        "table_skip_reasons": {},
        "figure_blocks": 0,
        "skipped_figure_blocks": 0,
        "figure_skip_reasons": {},
    }


def _pdf_page_count(doc) -> int:
    for attr in ("page_count", "pageCount"):
        value = getattr(doc, attr, None)
        if value is not None:
            return int(value)
    try:
        return len(doc)
    except TypeError:
        return len(getattr(doc, "pages", []))


def _add_skip_reason(report: dict, reason: str):
    reasons = report.setdefault("skip_reasons", {})
    reasons[reason] = int(reasons.get(reason, 0)) + 1


def _add_table_skip_reason(report: dict, reason: str):
    reasons = report.setdefault("table_skip_reasons", {})
    reasons[reason] = int(reasons.get(reason, 0)) + 1


def _add_figure_skip_reason(report: dict, reason: str):
    reasons = report.setdefault("figure_skip_reasons", {})
    reasons[reason] = int(reasons.get(reason, 0)) + 1


def load_pdf_text(path: str) -> str:
    """
    使用 PyMuPDF 提取 PDF 中的嵌入文本
    
    Args:
        path: PDF 文件路径
    
    Returns:
        str: 提取的文本内容
    """
    import fitz
    
    doc = fitz.open(path)
    text = ""
    
    for page in doc:
        text += page.get_text("text")
    
    doc.close()
    return text


def _collect_page_figures(
    page,
    *,
    source: str | None,
    page_no: int,
    min_pixels: int,
    render_fallback: bool,
    render_zoom: float,
    drawing_threshold: int,
    figure_buffer: list[dict],
) -> None:
    """
    把一页能拿到的 figure 候选都塞进 figure_buffer。

    优先用 page.get_images() 抽嵌入位图；若该页没有嵌入位图但矢量绘图
    条数足够多（常见于电路图、波形图、框图），并启用了 render_fallback，
    则渲染整页作为单张候选。
    """
    embedded = _extract_page_figure_raw(
        page,
        source=source,
        page_no=page_no,
        min_pixels=min_pixels,
    )
    if embedded:
        figure_buffer.extend(embedded)
        return

    if not render_fallback:
        return

    drawings = _count_page_drawings(page)
    if drawings < drawing_threshold:
        return

    rendered = _render_page_as_figure(
        page,
        source=source,
        page_no=page_no,
        zoom=render_zoom,
    )
    if rendered is not None:
        figure_buffer.append(rendered)


def load_pdf_pages(
    path: str,
    use_ocr: bool = False,
    auto_detect: bool = True,
    source: str | None = None,
    pdf_reports: list[dict] | None = None,
    figure_buffer: list[dict] | None = None,
    figure_min_pixels: int = 100,
    figure_render_page_fallback: bool = False,
    figure_render_page_zoom: float = 1.5,
    figure_render_page_drawing_threshold: int = 50,
) -> list[dict]:
    """
    按页提取 PDF 文本，过滤低质量乱码页，并在需要时尝试 OCR。

    Args:
        figure_buffer: 当不为 None 时，把页面里抽到的 raw 图片字节追加进
            该 list，由调用方（如 build_kb）后续交给 VLM 描述。loader 自身
            不调用任何 LLM。
        figure_min_pixels: 单边像素小于该值的图认为是装饰元素，直接跳过。
        figure_render_page_fallback: 当一页的 get_images() 返回 0 但矢量绘
            图条数较多时，渲染整页作为 figure 候选——专门覆盖矢量电路/波形/
            框图。
        figure_render_page_zoom: 整页渲染时的放大倍数，影响 VLM 看到的清晰度。
        figure_render_page_drawing_threshold: 矢量绘图条数门槛；低于该值的
            页面不会触发整页渲染（避免把正文页也渲染了）。

    Returns:
        list[dict]: [{"content": str, "source": str, "metadata": {...}}, ...]
    """
    import fitz

    documents = []
    doc = fitz.open(path)
    report = _new_pdf_report(source, path, _pdf_page_count(doc))
    try:
        for page_index, page in enumerate(doc):
            page_no = page_index + 1
            embedded_text = page.get_text("text") or ""
            embedded_quality = assess_text_quality(embedded_text)
            skip_reason = embedded_quality.reason

            candidates: list[tuple[str, str, TextQuality]] = []
            if embedded_text.strip():
                candidates.append(("embedded", embedded_text, embedded_quality))

            needs_ocr = use_ocr or (auto_detect and not embedded_quality.usable)
            if needs_ocr:
                unavailable = _get_ocr_unavailable_reason()
                if unavailable:
                    skip_reason = "ocr_unavailable"
                    logger.warning(
                        "%s 第 %s 页文本质量较低(%s)，但 OCR 不可用: %s",
                        Path(path).name,
                        page_no,
                        embedded_quality.reason,
                        unavailable,
                    )
                else:
                    try:
                        ocr_text = _ocr_page(page)
                        ocr_quality = assess_text_quality(ocr_text)
                        if not ocr_quality.usable:
                            skip_reason = ocr_quality.reason
                        candidates.insert(0, ("ocr", ocr_text, ocr_quality))
                    except Exception as exc:
                        skip_reason = "ocr_failed"
                        logger.warning(
                            "%s 第 %s 页 OCR 失败: %s",
                            Path(path).name,
                            page_no,
                            exc,
                        )

            best = next(
                (
                    (method, text, quality)
                    for method, text, quality in candidates
                    if quality.usable and text.strip()
                ),
                None,
            )
            if best is None:
                logger.warning(
                    "%s 第 %s 页未提取到可用正文 (reason=%s, score=%.3f)",
                    Path(path).name,
                    page_no,
                    embedded_quality.reason,
                    embedded_quality.score,
                )
                report["skipped_pages"] += 1
                _add_skip_reason(report, skip_reason)
            else:
                method, text, quality = best
                report["indexed_pages"] += 1
                if method == "ocr":
                    report["ocr_pages"] += 1
                report["quality_scores"].append(quality.score)
                documents.append(_page_document(text, source, page_no, method, quality))

            # 正文、表格和图片分别提取，纯图片页同样进入候选图收集流程。
            table_documents = _extract_page_table_documents(
                page, source, page_no, report=report
            )
            report["table_blocks"] += len(table_documents)
            documents.extend(table_documents)
            if figure_buffer is not None:
                _collect_page_figures(
                    page,
                    source=source,
                    page_no=page_no,
                    min_pixels=figure_min_pixels,
                    render_fallback=figure_render_page_fallback,
                    render_zoom=figure_render_page_zoom,
                    drawing_threshold=figure_render_page_drawing_threshold,
                    figure_buffer=figure_buffer,
                )
    finally:
        doc.close()
        if pdf_reports is not None:
            pdf_reports.append(report)

    return documents


def load_pdf_ocr(path: str) -> str:
    """
    使用 OCR 提取扫描版 PDF 中的文字
    
    需要安装:
        pip install pdf2image pytesseract pillow
    
    还需要安装 Tesseract OCR 引擎:
        Windows: https://github.com/UB-Mannheim/tesseract/wiki
        Linux: sudo apt-get install tesseract-ocr tesseract-ocr-chi-sim
        Mac: brew install tesseract tesseract-lang
    
    Args:
        path: PDF 文件路径
    
    Returns:
        str: 提取的文本内容
    """
    pages = load_pdf_pages(path, use_ocr=True, auto_detect=True)
    return "\n\n".join(page["content"] for page in pages)


def load_pdf(path: str, use_ocr: bool = False, auto_detect: bool = True) -> str:
    """
    提取 PDF 文本
    
    Args:
        path: PDF 文件路径
        use_ocr: 是否使用 OCR（适用于扫描版 PDF）
        auto_detect: 是否在嵌入文本低质量时尝试 OCR
    
    Returns:
        str: 提取的文本内容
    """
    pages = load_pdf_pages(path, use_ocr=use_ocr, auto_detect=auto_detect)
    return "\n\n".join(page["content"] for page in pages)


def is_scanned_pdf(path: str, threshold: int = 100) -> bool:
    """
    检测 PDF 是否为扫描版（图片形式）
    
    通过检查提取的文本量来判断：
    - 如果文本量很少，可能是扫描版
    
    Args:
        path: PDF 文件路径
        threshold: 文本量阈值（字符数）
    
    Returns:
        bool: 是否可能是扫描版
    """
    text = load_pdf_text(path)
    quality = assess_text_quality(text)
    return len(text.strip()) < threshold or not quality.usable


def load_txt(path: str) -> str:
    """
    读取 TXT 文件
    """
    for encoding in ("utf-8", "gbk", "gb2312", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法解码文件: {path}，尝试了 utf-8/gbk/gb2312/latin-1")


def _docx_blocks(container, prefix="表"):
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    parent = container._element
    if hasattr(parent, "body"):
        parent = parent.body
    table_number = 0
    for element in parent:
        if isinstance(element, CT_P):
            text = Paragraph(element, container).text.strip()
            if text:
                yield "text", text
        elif isinstance(element, CT_Tbl):
            table_number += 1
            yield "table", _docx_table_text(Table(element, container), f"{prefix}{table_number}")


def _docx_table_text(table, label):
    rows = []
    seen = {}
    for row_number, row in enumerate(table.rows, 1):
        values = [""] * row.grid_cols_before
        for cell in row.cells:
            position = (row_number, len(values) + 1)
            origin = seen.get(cell._tc)
            if origin is not None:
                value = f"同第{origin[0]}行第{origin[1]}列"
            else:
                seen[cell._tc] = position
                value = "；".join(text for _, text in _docx_blocks(cell, f"{label}子表"))
            values.append(value)
        values.extend([""] * row.grid_cols_after)
        rows.append(values)
    if not rows:
        return label
    headers = [name or f"列{i}" for i, name in enumerate(rows[0], 1)]
    lines = [label + " 表头：" + "；".join(headers)]
    for row_number, values in enumerate(rows[1:], 2):
        fields = [
            f"{headers[i] if i < len(headers) else f'列{i + 1}'}：{value}"
            for i, value in enumerate(values) if value
        ]
        if fields:
            lines.append(f"{label} 第{row_number}行：" + "；".join(fields))
    return "\n".join(lines)


def load_docx(path: str) -> str:
    """Extract paragraphs and structured table rows in document order."""
    from docx import Document

    return "\n\n".join(text for _, text in _docx_blocks(Document(path)))


def load_document(path: str, use_ocr: bool = False, auto_detect: bool = True) -> str:
    """
    根据文件扩展名自动选择加载器
    
    Args:
        path: 文件路径
        use_ocr: PDF 是否使用 OCR
        auto_detect: 是否自动检测扫描版 PDF（仅 PDF 有效）
    
    Returns:
        str: 文档内容
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return load_pdf(str(path), use_ocr=use_ocr, auto_detect=auto_detect)
    
    loaders = {
        ".txt": load_txt,
        ".docx": load_docx,
    }
    
    if suffix not in loaders:
        raise ValueError(f"不支持的文件格式: {suffix}，支持: {list(loaders.keys())}")
    
    return loaders[suffix](str(path))


def load_documents(
    directory: str,
    use_ocr: bool = False,
    auto_detect: bool = True,
    include_sources: list[str] | set[str] | None = None,
    load_report: dict | None = None,
    figure_buffer: list[dict] | None = None,
    figure_min_pixels: int = 100,
    figure_render_page_fallback: bool = False,
    figure_render_page_zoom: float = 1.5,
    figure_render_page_drawing_threshold: int = 50,
) -> list[dict]:
    """
    批量加载目录下的所有文档
    
    Args:
        directory: 文档目录路径
        use_ocr: PDF 是否使用 OCR
        auto_detect: 是否自动检测扫描版 PDF
        include_sources: 指定仅处理的相对路径列表（相对 directory）
        load_report: 可选构建报告容器，当前会写入 PDF 页级处理统计
        figure_buffer: 可选 list；不为 None 时把 PDF 内嵌图片的原始字节追
            加进去，由调用方决定是否走 VLM 描述。
        figure_min_pixels: 图片最小边像素阈值，过滤页眉页脚装饰小图。
    
    Returns:
        list[dict]: [{"content": str, "source": str}, ...]
    """
    directory = Path(directory)
    documents = []
    supported_extensions = {".pdf", ".txt", ".docx"}
    include_filter = None

    if include_sources:
        include_filter = {
            _normalize_rel_path(str(source)) for source in include_sources
        }
    
    for file_path in directory.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
            relative_source = str(file_path.relative_to(directory))
            normalized_source = _normalize_rel_path(relative_source)

            if include_filter is not None and normalized_source not in include_filter:
                continue

            try:
                if file_path.suffix.lower() == ".pdf":
                    pdf_pages = load_pdf_pages(
                        str(file_path),
                        use_ocr=use_ocr,
                        auto_detect=auto_detect,
                        source=relative_source,
                        pdf_reports=load_report.setdefault("pdf_reports", [])
                        if load_report is not None else None,
                        figure_buffer=figure_buffer,
                        figure_min_pixels=figure_min_pixels,
                        figure_render_page_fallback=figure_render_page_fallback,
                        figure_render_page_zoom=figure_render_page_zoom,
                        figure_render_page_drawing_threshold=figure_render_page_drawing_threshold,
                    )
                    if pdf_pages:
                        documents.extend(pdf_pages)
                        logger.info(
                            "已加载 %s (%s 页可用)",
                            file_path.name,
                            len(pdf_pages),
                        )
                    else:
                        logger.warning("%s 未提取到可用文本页", file_path.name)
                    continue

                if file_path.suffix.lower() == ".docx":
                    from docx import Document

                    table_index = 0
                    pending = []
                    for kind, text in _docx_blocks(Document(str(file_path))):
                        if kind == "text":
                            pending.append(text)
                            continue
                        if pending:
                            documents.append({"content": "\n\n".join(pending), "source": relative_source})
                            pending.clear()
                        table_index += 1
                        documents.append({
                            "content": text, "source": relative_source,
                            "metadata": {"content_type": "table", "table_index": table_index},
                        })
                    if pending:
                        documents.append({"content": "\n\n".join(pending), "source": relative_source})
                    if not pending and not table_index and load_report is not None:
                        load_report.setdefault("empty_sources", []).append(relative_source)
                    continue

                content = load_document(
                    str(file_path), use_ocr=use_ocr, auto_detect=auto_detect
                )
                
                if len(content.strip()) > 0:
                    documents.append({
                        "content": content,
                        "source": relative_source
                    })
                    logger.info("已加载: %s (%s 字符)", file_path.name, len(content))
                else:
                    if load_report is not None:
                        load_report.setdefault("empty_sources", []).append(relative_source)
                    logger.warning("%s 内容为空", file_path.name)
            except Exception as e:
                if load_report is not None:
                    load_report.setdefault("failed_sources", []).append(relative_source)
                logger.warning("加载失败: %s - %s", file_path.name, e)
    
    return documents
