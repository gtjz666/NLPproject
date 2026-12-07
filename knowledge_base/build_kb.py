"""
知识库构建脚本
串联 load → chunk → embed → store 流程
支持增量更新：仅处理新增或修改的文件
"""

import argparse
import hashlib
import json
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from atomic_file import atomic_writer
from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_BATCH_SIZE,
    RAW_DATA_DIR,
    validate_runtime_config,
)

MANIFEST_FILENAME = "manifest.json"


def _configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )


def _print_config_errors(errors: list[str]):
    print("配置错误，无法构建知识库：")
    for error in errors:
        print(f"  - {error}")


def _emit_progress(message: str, progress_callback: Callable[[str], None] | None):
    if progress_callback is not None:
        progress_callback(message)
    else:
        print(message)


def _file_hash(path: str | Path) -> str:
    """计算文件的 SHA256 哈希。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_chunk_id(source: str, chunk_index: int, content: str) -> str:
    """生成稳定且幂等的 chunk id。"""
    raw = f"{source}::{chunk_index}::{content}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def _extract_course_metadata(source: str) -> dict[str, str | int | None]:
    """
    从 source 相对路径提取课程最小元数据。

    约定路径优先级：
    - course_id: 第一层目录（至少两层时生效）
    - unit: 第二层目录（至少三层时生效）
    - chapter: 倒数第二层目录（至少三层时生效），否则使用文件名

    层级不足时填 None，由调用方过滤掉，避免把 "default" 这样的占位
    值当成真课程写进向量库 metadata。
    """
    normalized = source.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    filename = os.path.basename(source)
    stem, ext = os.path.splitext(filename)

    course_id = parts[0] if len(parts) >= 2 else None
    unit = parts[1] if len(parts) >= 3 else None
    chapter = parts[-2] if len(parts) >= 3 else stem

    return {
        "course_id": course_id,
        "unit": unit,
        "chapter": chapter,
        "knowledge_point": stem,
        "doc_type": ext.lstrip(".").lower() or None,
    }


def _load_manifest(manifest_path: str) -> dict[str, str]:
    """加载 manifest，不存在返回空 dict。"""
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_manifest(manifest_path: str, manifest: dict[str, str]):
    """保存 manifest。"""
    with atomic_writer(manifest_path, encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def _scan_sources(input_dir):
    """Hash each file once; retain its identity to detect changes during extraction."""
    root = Path(input_dir)
    if not root.is_dir():
        raise NotADirectoryError(input_dir)
    hashes, identities = {}, {}

    def raise_scan_error(error):
        raise error

    for directory, _, names in os.walk(root, onerror=raise_scan_error):
        for name in names:
            path = Path(directory, name)
            if path.suffix.lower() not in {".pdf", ".docx", ".txt"}:
                continue
            source = str(path.relative_to(root))
            identities[source] = _file_identity(path)
            hashes[source] = _file_hash(path)
    return hashes, identities


def _file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _format_skip_reasons(pdf_reports: list[dict]) -> str:
    totals: dict[str, int] = {}
    for report in pdf_reports:
        for reason, count in (report.get("skip_reasons") or {}).items():
            totals[reason] = totals.get(reason, 0) + int(count)

    if not totals:
        return "无"
    return ", ".join(
        f"{reason}: {count}"
        for reason, count in sorted(totals.items())
    )


def _format_table_skip_reasons(pdf_reports: list[dict]) -> str:
    totals: dict[str, int] = {}
    for report in pdf_reports:
        for reason, count in (report.get("table_skip_reasons") or {}).items():
            totals[reason] = totals.get(reason, 0) + int(count)

    if not totals:
        return "无"
    return ", ".join(
        f"{reason}: {count}"
        for reason, count in sorted(totals.items())
    )


def _emit_pdf_quality_report(
    emit: Callable[[str], None],
    load_report: dict | None,
):
    pdf_reports = (load_report or {}).get("pdf_reports") or []
    if not pdf_reports:
        return

    total_pages = sum(int(report.get("total_pages", 0)) for report in pdf_reports)
    indexed_pages = sum(int(report.get("indexed_pages", 0)) for report in pdf_reports)
    ocr_pages = sum(int(report.get("ocr_pages", 0)) for report in pdf_reports)
    skipped_pages = sum(int(report.get("skipped_pages", 0)) for report in pdf_reports)
    table_blocks = sum(int(report.get("table_blocks", 0)) for report in pdf_reports)
    skipped_table_blocks = sum(
        int(report.get("skipped_table_blocks", 0)) for report in pdf_reports
    )
    quality_scores = [
        float(score)
        for report in pdf_reports
        for score in (report.get("quality_scores") or [])
    ]
    avg_quality = (
        f"{sum(quality_scores) / len(quality_scores):.3f}"
        if quality_scores else "无可用文本页"
    )

    emit("\n[OCR 构建质量报告]")
    emit(f"  PDF 文件数: {len(pdf_reports)}")
    emit(f"  总页数: {total_pages}")
    emit(f"  入库文本页数: {indexed_pages}")
    emit(f"  OCR 页数: {ocr_pages}")
    emit(f"  跳过正文页数: {skipped_pages}")
    emit(f"  跳过原因: {_format_skip_reasons(pdf_reports)}")
    emit(f"  平均文本质量: {avg_quality}")
    emit(f"  表格块数: {table_blocks}")
    emit(f"  跳过表格块数: {skipped_table_blocks}")
    emit(f"  表格跳过原因: {_format_table_skip_reasons(pdf_reports)}")


def _heading_for_figure(figure: dict, documents: list[dict]) -> str:
    """从同源 + 同页或上一页的文本块里挑一段非空文字作为 heading 上下文。"""
    source = figure.get("source")
    page_no = int(figure.get("page_no") or 0)
    candidate_pages = [page_no, page_no - 1]
    for target in candidate_pages:
        for doc in documents:
            metadata = doc.get("metadata") or {}
            if doc.get("source") != source:
                continue
            if metadata.get("content_type", "text") != "text":
                continue
            if int(metadata.get("page_no") or 0) != target:
                continue
            text = (doc.get("content") or "").strip()
            if not text:
                continue
            # 取前 80 字作为 heading 提示，足够让 VLM 抓到章节语义。
            return text.replace("\n", " ")[:80]
    return ""


def _persist_figure_thumbnail(
    figure: dict,
    image_dir: str,
) -> str | None:
    image_bytes = figure.get("image_bytes")
    if not image_bytes:
        return None
    sha = figure.get("sha256") or ""
    ext = (figure.get("ext") or "png").lower()
    if ext not in {"png", "jpg", "jpeg", "webp"}:
        ext = "png"
    name = f"{sha[:16]}.{ext}" if sha else f"figure_{int.from_bytes(os.urandom(4), 'big')}.{ext}"
    target = os.path.join(image_dir, name)
    os.makedirs(image_dir, exist_ok=True)
    if not os.path.exists(target):
        with open(target, "wb") as f:
            f.write(image_bytes)
    # 用相对项目根目录的 posix 风格路径，便于 web 直接拼成 /static-figures/<...>
    return target.replace("\\", "/")


def _figure_documents(
    figure_buffer: list[dict],
    documents: list[dict],
    *,
    duplicate_threshold: int,
    image_dir: str,
    emit: Callable[[str], None],
) -> tuple[list[dict], dict]:
    """
    把 loader 抓到的 figure 原始字节交给 VLM，生成可入库的文本块。

    返回：(figure_documents, figure_report)
        figure_documents 形如 loader 产出的页文档 dict，可直接走 chunk + embed。
        figure_report 汇总 figure 数量、跳过原因、所用模型等。
    """
    from knowledge_base.figure_describer import (
        FigureDescriber,
        FigureDescriberError,
        filter_unique_figures,
    )

    report = {
        "total_figures": 0,
        "described_figures": 0,
        "skipped_figures": 0,
        "skip_reasons": {},
        "model": None,
    }

    if not figure_buffer:
        return [], report

    report["total_figures"] = len(figure_buffer)
    deduped = filter_unique_figures(
        figure_buffer,
        duplicate_threshold=duplicate_threshold,
    )
    duplicates_removed = len(figure_buffer) - len(deduped)
    if duplicates_removed:
        report["skipped_figures"] += duplicates_removed
        report["skip_reasons"]["duplicate"] = duplicates_removed

    if not deduped:
        return [], report

    try:
        describer = FigureDescriber.from_config()
    except FigureDescriberError as exc:
        emit(f"图表入库已请求，但 describer 未就绪: {exc}")
        report["skipped_figures"] += len(deduped)
        report["skip_reasons"]["describer_unavailable"] = len(deduped)
        return [], report

    # 在烧大批量 token 前先发一次极小请求验通：404 / 401 / 模型名错都能立刻暴露。
    try:
        describer.verify()
    except FigureDescriberError as exc:
        emit(f"图表 VLM 自检失败：{exc}")
        emit(
            "  常见原因：MIMO_BASE_URL 缺 /v1、MIMO_MODEL 拼错、MIMO_API_KEY 无效。"
            "本次构建跳过图表入库，文本与表格仍正常入库。"
        )
        report["skipped_figures"] += len(deduped)
        report["skip_reasons"]["verify_failed"] = len(deduped)
        return [], report

    report["model"] = describer.model
    figure_documents: list[dict] = []
    abort_reason: str | None = None
    for figure in deduped:
        if abort_reason is not None:
            report["skipped_figures"] += 1
            report["skip_reasons"]["aborted"] = (
                report["skip_reasons"].get("aborted", 0) + 1
            )
            continue
        heading = _heading_for_figure(figure, documents)
        try:
            description = describer.describe(
                figure["image_bytes"],
                mime_type=figure.get("mime_type", "image/png"),
                source=figure.get("source") or "",
                page_no=int(figure.get("page_no") or 0),
                heading=heading,
                is_full_page_render=bool(figure.get("is_full_page_render")),
            )
        except FigureDescriberError as exc:
            emit(
                f"  描述失败（{figure.get('source')} 第 {figure.get('page_no')} 页 #{figure.get('figure_index')}）: {exc}"
            )
            report["skipped_figures"] += 1
            report["skip_reasons"]["describe_failed"] = (
                report["skip_reasons"].get("describe_failed", 0) + 1
            )
            message = str(exc)
            # 端点 / 模型名错的典型征兆：404 / model_not_found / 401。
            # 第一张就这么挂的话，再跑 19 次也是同样错，直接 short-circuit。
            if any(
                token in message
                for token in ("404 Not Found", "model_not_found", "401", "Unauthorized")
            ):
                abort_reason = message
                emit(
                    "  检测到 endpoint / 模型名错误，已停止后续图表描述请求；"
                    "请检查 MIMO_BASE_URL 是否包含 /v1 等正确路径，以及 MIMO_MODEL 是否被服务端接受。"
                )
            continue

        text = (description.text or "").strip()
        if description.is_decorative or not text:
            report["skipped_figures"] += 1
            reason = "decorative" if description.is_decorative else "empty_description"
            report["skip_reasons"][reason] = report["skip_reasons"].get(reason, 0) + 1
            continue

        thumbnail_path = _persist_figure_thumbnail(figure, image_dir)
        page_no = int(figure.get("page_no") or 0)
        is_full_page = bool(figure.get("is_full_page_render"))
        figure_label = "整页" if is_full_page else f"图 {figure.get('figure_index', 0) + 1}"
        content = (
            f"{figure_label}（{figure.get('source')} 第 {page_no} 页）\n\n{text}"
        )
        metadata: dict = {
            "page_no": page_no,
            "figure_index": int(figure.get("figure_index") or 0),
            "content_type": "figure",
            "extraction_method": (
                f"vlm_full_page:{describer.model}"
                if is_full_page else f"vlm:{describer.model}"
            ),
        }
        if thumbnail_path:
            metadata["image_path"] = thumbnail_path
        figure_documents.append(
            {
                "content": content,
                "source": figure.get("source"),
                "metadata": metadata,
            }
        )
        report["described_figures"] += 1

    return figure_documents, report


def _emit_figure_report(emit: Callable[[str], None], figure_report: dict | None):
    if not figure_report or not figure_report.get("total_figures"):
        return
    emit("\n[图表入库报告]")
    emit(f"  抽到图片数: {figure_report.get('total_figures', 0)}")
    emit(f"  入库图块数: {figure_report.get('described_figures', 0)}")
    emit(f"  跳过图块数: {figure_report.get('skipped_figures', 0)}")
    reasons = figure_report.get("skip_reasons") or {}
    if reasons:
        formatted = ", ".join(
            f"{name}: {count}" for name, count in sorted(reasons.items())
        )
        emit(f"  跳过原因: {formatted}")
    if figure_report.get("model"):
        emit(f"  描述模型: {figure_report['model']}")


def _store_chunks(chunks, embedder, vector_db, batch_size):
    """Write batches to the unpublished collection, retaining only one batch of vectors."""
    if hasattr(embedder, "lock_space"):
        embedder.lock_space()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        texts = [chunk["content"] for chunk in batch]
        embeddings = embedder.embed_texts(texts)
        if len(embeddings) != len(batch):
            raise ValueError("Embedding 返回数量与分块数量不一致")
        metadatas = []
        ids = []
        for chunk in batch:
            source = chunk["source"]
            index = chunk["chunk_index"]
            ids.append(_make_chunk_id(source, index, chunk["content"]))
            metadata = _extract_course_metadata(source)
            metadata.update(chunk.get("metadata") or {})
            metadata.update(source=source, chunk_index=index)
            metadatas.append({k: v for k, v in metadata.items() if v is not None})
        vector_db.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)


def build_knowledge_base(
    input_dir: str,
    clear_existing: bool = False,
    use_ocr: bool = False,
    incremental: bool = False,
    progress_callback: Callable[[str], None] | None = None,
    extract_figures: bool | None = None,
    *,
    index_dir: str | None = None,
    required_sources: set[str] | None = None,
):
    """
    构建知识库

    Args:
        input_dir: 输入文档目录
        clear_existing: 是否清空现有数据
        use_ocr: 是否使用 OCR（适用于扫描版 PDF）
        incremental: 是否增量更新
        progress_callback: 可选进度回调；为空时打印到终端
        extract_figures: 是否抽取 PDF 内嵌图片并通过 VLM 生成描述入库。
            None 时使用配置项 FIGURE_EXTRACTION_ENABLED；显式传入 True/False
            会覆盖配置（Web UI 临时勾选用）。
        index_dir: 指定独立向量库目录；为空时沿用项目默认目录。
        required_sources: 本次上传的相对文件路径，更新时须生成至少一个可检索分块。
    """
    _configure_logging()
    from retrieval.vector_db import VectorDB

    vector_db = VectorDB(index_dir) if index_dir else VectorDB()
    with vector_db.build_lock:
        _build_locked(
            vector_db, input_dir, clear_existing, use_ocr, incremental,
            progress_callback, extract_figures, required_sources,
        )


def _build_locked(
    vector_db, input_dir, clear_existing, use_ocr, incremental, progress_callback, extract_figures,
    required_sources=None,
):
    from config import (
        FIGURE_DUPLICATE_THRESHOLD,
        FIGURE_EXTRACTION_ENABLED,
        FIGURE_IMAGE_DIR,
        FIGURE_MIN_PIXELS,
        FIGURE_RENDER_PAGE_DRAWING_THRESHOLD,
        FIGURE_RENDER_PAGE_FALLBACK,
        FIGURE_RENDER_PAGE_ZOOM,
    )

    figures_enabled = (
        FIGURE_EXTRACTION_ENABLED if extract_figures is None else bool(extract_figures)
    )
    from retrieval.embedder import Embedder, configured_identity
    from config import (
        FIGURE_DESCRIBER_MAX_TOKENS, FIGURE_DESCRIBER_TEMPERATURE, MIMO_BASE_URL, MIMO_MODEL,
        OCR_TESSDATA_PATH,
    )
    from knowledge_base.figure_describer import FULL_PAGE_PROMPT_TEMPLATE, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
    from knowledge_base.loader import OCR_LANGUAGE, OCR_MUPDF_DPI, OCR_ZOOM, _get_ocr_unavailable_reason

    embedding = configured_identity()
    recipe = {
        "parser_version": 2, "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
        "use_ocr": bool(use_ocr), "ocr_language": OCR_LANGUAGE, "ocr_zoom": OCR_ZOOM,
        "extract_figures": figures_enabled,
        "figure_options": [
            FIGURE_DUPLICATE_THRESHOLD, FIGURE_MIN_PIXELS, FIGURE_RENDER_PAGE_FALLBACK,
            FIGURE_RENDER_PAGE_ZOOM, FIGURE_RENDER_PAGE_DRAWING_THRESHOLD, MIMO_MODEL,
            hashlib.sha256(MIMO_BASE_URL.encode()).hexdigest(),
            FIGURE_DESCRIBER_MAX_TOKENS, FIGURE_DESCRIBER_TEMPERATURE,
            hashlib.sha256((SYSTEM_PROMPT + USER_PROMPT_TEMPLATE + FULL_PAGE_PROMPT_TEMPLATE).encode()).hexdigest(),
        ] if figures_enabled else [],
    }
    emit = lambda message: _emit_progress(message, progress_callback)
    manifest_path = os.path.join(input_dir, MANIFEST_FILENAME)
    current, identities = _scan_sources(input_dir)
    root_key = str(Path(input_dir).resolve())
    published = vector_db.published_manifests()
    settings = vector_db.published_settings()
    recipes = settings.get("recipes", {})
    old_embedding = settings.get("embedding")
    if any(Path(source).suffix.lower() == ".pdf" for source in current):
        language_files = [Path(OCR_TESSDATA_PATH, f"{lang}.traineddata") for lang in OCR_LANGUAGE.split("+")]
        recipe["ocr_runtime"] = {
            "available": _get_ocr_unavailable_reason() is None,
            "engine": "pymupdf-tesseract" if OCR_TESSDATA_PATH else "pytesseract",
            "embedded_ocr_dpi": OCR_MUPDF_DPI,
            "language_hashes": {
                path.name: (hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None)
                for path in language_files
            } if OCR_TESSDATA_PATH else {},
        }
    other_roots = {root for root, hashes in (published or {}).items() if root != root_key and hashes}
    # Older builds only have the raw-directory manifest. Each new generation stores
    # its own committed manifest, so an interrupted mirror write cannot hide changes.
    if published is None:
        has_legacy_data = not clear_existing and vector_db.count() > 0
        old = _load_manifest(manifest_path) if has_legacy_data else {}
        if has_legacy_data and incremental and not os.path.exists(manifest_path):
            emit("旧索引缺少 manifest，将重新处理当前资料，保留来源无法核对的旧分块。")
    else:
        old = published.get(root_key, {})

    incremental = incremental and not clear_existing
    recipe_changed = recipes.get(root_key) != recipe
    if not clear_existing and old_embedding != embedding and other_roots:
        if old_embedding is not None or any(old.get(source) != digest for source, digest in current.items()):
            raise ValueError("当前索引含其他资料目录，无法验证或切换 Embedding；请用包含全部资料的目录全量重建。")
        # A multi-root legacy index can still use the existing checkpoint migration.
        # Keep its identity unknown until a full rebuild covers all roots.
        recipe_changed = False
    rebuild_current = not clear_existing and (recipe_changed or old_embedding not in (None, embedding))
    if rebuild_current and vector_db.count():
        emit("解析、分块或 Embedding 配置已变化，将重建当前资料的分块与向量。")
    batch_size = max(1, EMBEDDING_BATCH_SIZE)
    changed = set(current)
    deleted = set()
    if incremental:
        if not rebuild_current:
            changed = {source for source, digest in current.items() if old.get(source) != digest}
        deleted = old.keys() - current.keys()
        if not changed and not deleted:
            if published is None and not os.path.exists(manifest_path) and not current:
                raise ValueError("输入目录没有可构建的资料，已保留当前索引")
            manifests = published if published is not None else {root_key: old}
            if vector_db.migrate_checkpoint_policy(manifests, batch_size):
                emit("已将现有向量复制到新索引，完成本地索引升级")
            if published is not None:
                _sync_manifest(manifest_path, old)
            emit("知识库已是最新，无需更新")
            return

    emit("开始增量更新知识库" if incremental else "开始构建知识库")
    if not current and not deleted:
        raise ValueError("输入目录没有可构建的资料，已保留当前索引")

    load_report = {}
    figure_buffer = [] if figures_enabled else None
    documents = []
    if changed:
        from knowledge_base.loader import load_documents

        emit(f"[1/4] 加载文档: {len(changed)} 个")
        documents = load_documents(
            input_dir,
            use_ocr=use_ocr,
            include_sources=changed,
            load_report=load_report,
            figure_buffer=figure_buffer,
            figure_min_pixels=FIGURE_MIN_PIXELS,
            figure_render_page_fallback=FIGURE_RENDER_PAGE_FALLBACK,
            figure_render_page_zoom=FIGURE_RENDER_PAGE_ZOOM,
            figure_render_page_drawing_threshold=FIGURE_RENDER_PAGE_DRAWING_THRESHOLD,
        )
        _emit_pdf_quality_report(emit, load_report)

    # 图表 VLM 描述（开关可由 Web UI 临时打开）
    if figures_enabled and changed:
        if not figure_buffer:
            emit(
                "\n[图表入库] 已启用，但本次构建未抓到任何候选图。"
                "可能原因：PDF 内嵌位图为 0（教材常见，因为图都是矢量绘制），"
                "或 FIGURE_RENDER_PAGE_FALLBACK 关闭。"
                "若需覆盖矢量页，请确认 FIGURE_RENDER_PAGE_FALLBACK=true 并降低"
                "FIGURE_RENDER_PAGE_DRAWING_THRESHOLD。"
            )
        else:
            emit(
                f"\n[图表入库] 抽到 {len(figure_buffer)} 张候选图，调用 VLM 生成描述..."
            )
            figure_documents, figure_report = _figure_documents(
                figure_buffer,
                documents,
                duplicate_threshold=FIGURE_DUPLICATE_THRESHOLD,
                image_dir=FIGURE_IMAGE_DIR,
                emit=emit,
            )
            _emit_figure_report(emit, figure_report)
            if figure_documents:
                documents = list(documents) + figure_documents

    # A successfully parsed empty file may replace old chunks. A failed or unreadable
    # source must leave the complete previous generation available for a retry.
    handled = {doc["source"] for doc in documents}
    handled.update(load_report.get("empty_sources", []))
    missing = (changed - handled) | set(load_report.get("failed_sources", []))
    if missing:
        raise RuntimeError("未能读取有效内容，已保留当前索引: " + ", ".join(sorted(missing)))

    from knowledge_base.chunker import chunk_documents

    emit(f"[2/4] 文档分块 (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    chunks = chunk_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    empty_uploads = (set(required_sources or ()) & changed) - {chunk["source"] for chunk in chunks}
    if empty_uploads:
        raise ValueError("未提取到可检索内容，已保留当前资料: " + ", ".join(sorted(empty_uploads)))
    emit(f"  共生成 {len(chunks)} 个文本块")
    # Default (append) mode retains old sources outside this scan. A later
    # incremental build still needs their hashes to recognize deletions.
    manifest = current if incremental or clear_existing or rebuild_current else {**old, **current}
    replaced_sources = changed | deleted
    if rebuild_current:
        replaced_sources |= old.keys() - current.keys()
    manifests = {}
    if published and not clear_existing:
        for root, hashes in published.items():
            if root != root_key:
                manifests[root] = {s: h for s, h in hashes.items() if s not in replaced_sources}
    manifests[root_key] = manifest
    build_recipes = {root: value for root, value in recipes.items() if root in manifests and not clear_existing}
    build_recipes[root_key] = recipe
    emit("[3/4] 准备向量索引")
    with vector_db.stage(
        manifests,
        retain=not clear_existing,
        replaced_sources=replaced_sources,
        batch_size=batch_size,
        recipes=build_recipes,
        embedding=embedding,
    ) as stage:
        emit("[4/4] 写入新版本")
        retained_count = stage.count()
        if retained_count and old_embedding is None:
            raise ValueError("存在身份未知的旧向量，请用包含全部资料的目录全量重建。")
        if chunks:
            embedder = Embedder()
            actual_identity = getattr(embedder, "identity", embedding)
            if actual_identity != embedding:
                raise ValueError("构建所用 Embedding 与配置不一致，已保留当前索引。")
            _store_chunks(chunks, embedder, stage, batch_size)
        if stage.count() != retained_count + len(chunks):
            raise RuntimeError("写入分块数与预期不符，已保留当前索引")
        for source, identity in identities.items():
            if _file_identity(Path(input_dir, source)) != identity:
                raise RuntimeError(f"构建期间源文件已更改，请重试: {source}")

    _sync_manifest(manifest_path, manifest)
    emit(f"知识库构建完成！本次处理块数: {len(chunks)}，向量库总数: {vector_db.count()}")


def _sync_manifest(path, manifest):
    """Refresh the user-visible mirror; the published generation is authoritative."""
    try:
        try:
            previous = _load_manifest(path) if os.path.exists(path) else None
        except ValueError:
            previous = None
        if previous != manifest:
            _save_manifest(path, manifest)
    except (OSError, ValueError) as error:
        logging.getLogger(__name__).warning("同步 manifest 失败: %s", error)


def main():
    _configure_logging()
    parser = argparse.ArgumentParser(description="构建 RAG 知识库")
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=RAW_DATA_DIR,
        help=f"输入文档目录 (默认: {RAW_DATA_DIR})",
    )
    parser.add_argument("--clear", "-c", action="store_true", help="清空现有数据")
    parser.add_argument(
        "--ocr", "-o", action="store_true", help="使用 OCR 识别扫描版 PDF"
    )
    parser.add_argument(
        "--incremental",
        "-n",
        action="store_true",
        help="增量更新（仅处理新增/修改/删除的文件）",
    )

    args = parser.parse_args()

    config_errors = validate_runtime_config(require_embedding=True)
    if config_errors:
        _print_config_errors(config_errors)
        sys.exit(1)

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"输入目录不存在: {args.input}")

    try:
        build_knowledge_base(
            args.input,
            clear_existing=args.clear,
            use_ocr=args.ocr,
            incremental=args.incremental,
        )
    except Exception as e:
        print(f"构建失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
