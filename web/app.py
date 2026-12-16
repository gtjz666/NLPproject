"""
FastAPI Web UI for the RAG study assistant.
"""

from __future__ import annotations

import base64
import logging
import shutil
import threading
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from anyio import CapacityLimiter, to_thread
from anyio.lowlevel import RunVar
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from agent.learning_memory import LearningMemoryStore, learning_memory_path_for
from agent.long_term_memory import LongTermMemoryStore
from agent.study_agent import StudyAgent
from atomic_file import atomic_writer
from config import (
    FIGURE_IMAGE_DIR,
    LONG_TERM_MEMORY_ENABLED,
    LONG_TERM_MEMORY_PATH,
    LONG_TERM_MEMORY_TEMPLATE_PATH,
    RAW_DATA_DIR,
    validate_runtime_config,
)
from knowledge_base.build_kb import build_knowledge_base
from web.assistants import AssistantCatalog, AssistantSession, DEFAULT_ASSISTANT
from web.library import library_router

BASE_DIR = Path(__file__).resolve().parent
SUPPORTED_KB_EXTENSIONS = {".pdf", ".txt", ".docx"}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
MAX_CHAT_IMAGES = 4
MAX_CHAT_IMAGE_BYTES = 8 * 1024 * 1024
# 单个知识库文件大小上限：默认 200 MB。本地教材 PDF 一般不会超过这个量级，
# 上限既能拦截误传，也避免一直阻塞写入而前端没有反馈。
MAX_KB_FILE_BYTES = 200 * 1024 * 1024
ASSET_VERSION = "20261216-dark-webui"
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    message: str
    use_rag: bool = True


class BuildRequest(BaseModel):
    input_dir: str = "data/raw"
    incremental: bool = True
    clear_existing: bool = False
    use_ocr: bool = False
    extract_figures: bool | None = None


class SessionSettingsRequest(BaseModel):
    low_confidence_mode: str | None = None
    rerank_enabled: bool | None = None
    memory_enabled: bool | None = None
    long_term_memory_enabled: bool | None = None
    relevance_threshold: float | None = None


class LearningItemCreateRequest(BaseModel):
    topic: str
    outcome: str | None = None
    mastery: str | None = None
    correct_count: int = 0
    wrong_count: int = 0
    note: str = ""


class LearningItemReviewRequest(BaseModel):
    outcome: Literal["correct", "wrong", "weak", "reviewing", "mastered"]
    note: str = ""


class LearningItemUpdateRequest(BaseModel):
    topic: str | None = None
    mastery: str | None = None
    correct_count: int | None = None
    wrong_count: int | None = None
    note: str | None = None


class AssistantNameRequest(BaseModel):
    name: str


@dataclass
class BuildJob:
    job_id: str
    status: str = "queued"
    messages: list[str] = field(default_factory=list)
    error: str | None = None
    assistant_id: str = DEFAULT_ASSISTANT


class WebState(AssistantSession):
    def __init__(self):
        super().__init__()
        self.agent_lock = threading.Lock()
        self.library_lock = threading.Lock()
        self.library_agent = None
        self.catalog_lock = threading.Lock()
        self.assistants: dict[str, AssistantSession] = {}
        self.jobs: dict[str, BuildJob] = {}
        self.jobs_lock = threading.Lock()

    def reset_agents(self):
        with self.catalog_lock:
            self.agent = None
            self.library_agent = None
            for assistant in self.assistants.values():
                assistant.agent = None


state = WebState()
_chat_worker = RunVar[CapacityLimiter]("chat_worker")
app = FastAPI(title="RAG Study Assistant")
from web.local_setup import setup_router

app.include_router(setup_router(state))
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.include_router(library_router(state, templates, ASSET_VERSION))
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# 把 VLM 生成的缩略图目录挂出去，让前端的 citation 能直接 <img src> 引用。
# 目录可能在第一次构建之前不存在，先确保创建。
_FIGURE_DIR_PATH = Path(FIGURE_IMAGE_DIR).resolve()
_FIGURE_DIR_PATH.mkdir(parents=True, exist_ok=True)
app.mount(
    "/figures",
    StaticFiles(directory=str(_FIGURE_DIR_PATH)),
    name="figures",
)


@app.middleware("http")
async def add_local_asset_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in {"/", "/library"} or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, max-age=0"
    return response


def _figure_image_url(image_path: str | None) -> str | None:
    """把存进 metadata 的 figure 缩略图相对路径，转成前端可访问的 /figures/<name>。"""
    if not image_path:
        return None
    posix_path = str(image_path).replace("\\", "/")
    raw_root = Path(FIGURE_IMAGE_DIR).resolve()
    try:
        rel = Path(posix_path).resolve().relative_to(raw_root)
    except ValueError:
        # path 已经只是文件名 / 不在缩略图目录里
        rel = Path(posix_path).name
    rel_posix = str(rel).replace("\\", "/")
    return f"/figures/{rel_posix}"


def _enrich_citations(citations: list[dict]) -> list[dict]:
    enriched = []
    for citation in citations or []:
        item = dict(citation)
        url = _figure_image_url(item.get("image_path"))
        if url:
            item["image_url"] = url
        enriched.append(item)
    return enriched


def _job_payload(job: BuildJob) -> dict:
    return asdict(job)




def _raw_data_root() -> Path:
    return Path(RAW_DATA_DIR).resolve()


def _catalog() -> AssistantCatalog:
    return AssistantCatalog(_raw_data_root().parent / "assistants")


def _assistant_scope(assistant: str = DEFAULT_ASSISTANT) -> AssistantSession:
    if assistant == DEFAULT_ASSISTANT:
        return state
    with state.catalog_lock:
        if assistant not in _catalog().read():
            raise HTTPException(status_code=404, detail="学习助手不存在")
        if assistant not in state.assistants:
            state.assistants[assistant] = AssistantSession(assistant)
        return state.assistants[assistant]


def _is_supported_kb_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_KB_EXTENSIONS


def _safe_upload_name(filename: str | None) -> str:
    name = Path(filename or "").name
    if not name or name in {".", ".."}:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    if not _is_supported_kb_file(Path(name)):
        allowed = ", ".join(sorted(SUPPORTED_KB_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"仅支持上传: {allowed}")
    return name


def _resolve_raw_file(relative_path: str, raw_root: Path) -> Path:
    normalized = relative_path.replace("\\", "/").strip("/")
    path = Path(normalized)
    if not normalized or path.is_absolute() or ".." in path.parts:
        raise HTTPException(status_code=400, detail="文件路径不合法")
    if not _is_supported_kb_file(path):
        raise HTTPException(status_code=400, detail="不支持的文件格式")

    target = (raw_root / path).resolve()
    try:
        target.relative_to(raw_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="文件路径不合法") from exc
    return target


def _knowledge_file_payload(path: Path, raw_root: Path) -> dict:
    stat = path.stat()
    return {
        "path": path.relative_to(raw_root).as_posix(),
        "name": path.name,
        "size": stat.st_size,
        "modified_at": stat.st_mtime,
    }


def _memory_path(scope: AssistantSession) -> str:
    storage = scope.storage(_raw_data_root())
    return str(storage / "memory.md") if storage else LONG_TERM_MEMORY_PATH


def _memory_store(scope: AssistantSession) -> LongTermMemoryStore:
    """
    返回当前进程共享的 long-term memory store。

    当 agent 已经初始化时复用 agent 内部实例，确保 web 层的
    approve/discard/clear 与 agent 自动写入的 draft 共用同一把锁；
    否则按 config 路径新建一个，作为只读/管理操作的入口。
    """
    if scope.agent is not None and scope.agent.long_term_memory is not None:
        return scope.agent.long_term_memory
    return LongTermMemoryStore(
        _memory_path(scope),
        template_path=LONG_TERM_MEMORY_TEMPLATE_PATH,
    )


def _learning_memory_store(scope: AssistantSession) -> LearningMemoryStore:
    if scope.agent is not None and getattr(scope.agent, "learning_memory", None) is not None:
        return scope.agent.learning_memory
    return LearningMemoryStore(learning_memory_path_for(_memory_path(scope)))


def _is_long_term_memory_enabled(scope: AssistantSession) -> bool:
    if scope.agent is not None and hasattr(scope.agent, "long_term_memory_enabled"):
        return bool(scope.agent.long_term_memory_enabled)
    return bool(LONG_TERM_MEMORY_ENABLED)


def _memory_payload(scope: AssistantSession) -> dict:
    if not _is_long_term_memory_enabled(scope):
        return {
            "enabled": False,
            "path": None,
            "confirmed_markdown": "",
            "confirmed_sections": {},
            "drafts": [],
            "learning_items": [],
            "learning_summary": {"total": 0, "weak_count": 0, "reviewing_count": 0, "mastered_count": 0},
        }

    snapshot = _memory_store(scope).snapshot()
    learning_store = _learning_memory_store(scope)
    return {
        "enabled": True,
        "path": snapshot.path,
        "confirmed_markdown": snapshot.confirmed_markdown,
        "confirmed_sections": snapshot.confirmed_sections,
        "drafts": [draft.__dict__ for draft in snapshot.drafts],
        "learning_items": learning_store.list_items(),
        "learning_summary": learning_store.summary(),
    }


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _validate_image_upload(upload: UploadFile):
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"仅支持图片格式: {allowed}")
    expected_type = SUPPORTED_IMAGE_TYPES[suffix]
    if upload.content_type and upload.content_type.split(";")[0].lower() != expected_type:
        raise HTTPException(status_code=400, detail=f"图片 MIME 类型不匹配: {upload.filename}")
    return expected_type


def _read_image_attachment(upload: UploadFile) -> dict:
    mime_type = _validate_image_upload(upload)
    data = upload.file.read(MAX_CHAT_IMAGE_BYTES + 1)
    if len(data) > MAX_CHAT_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail=f"图片超过 8 MB: {upload.filename}")
    return {
        "filename": Path(upload.filename or "image").name,
        "mime_type": mime_type,
        "data_base64": base64.b64encode(data).decode("ascii"),
    }


async def _parse_chat_request(request: Request) -> tuple[str, bool, list[dict]]:
    content_type = request.headers.get("content-type", "")
    if (
        content_type.startswith("multipart/form-data")
        or content_type.startswith("application/x-www-form-urlencoded")
    ):
        async with request.form() as form:
            message = str(form.get("message") or "").strip()
            use_rag = _parse_bool(form.get("use_rag", "true"))
            uploads = [item for item in form.getlist("images") if getattr(item, "filename", None)]
            if len(uploads) > MAX_CHAT_IMAGES:
                raise HTTPException(status_code=400, detail=f"单次最多上传 {MAX_CHAT_IMAGES} 张图片")
            attachments = [
                await to_thread.run_sync(_read_image_attachment, upload) for upload in uploads
            ]
            return message, use_rag, attachments

    payload = ChatRequest.model_validate(await request.json())
    return payload.message.strip(), payload.use_rag, []


def _get_or_create_agent(scope: AssistantSession) -> StudyAgent:
    if scope.agent is None:
        index_dir = scope.index_dir(_raw_data_root())
        if index_dir:
            scope.agent = StudyAgent(index_dir=index_dir, long_term_memory_path=_memory_path(scope))
        else:
            scope.agent = StudyAgent()
    return scope.agent


def _runtime_status(scope: AssistantSession) -> dict | None:
    chat_errors = validate_runtime_config(require_embedding=False)
    if chat_errors:
        return None

    with state.agent_lock:
        return _get_or_create_agent(scope).get_runtime_status()


def _config_payload(scope: AssistantSession) -> dict:
    chat_errors = validate_runtime_config(require_embedding=False)
    build_errors = validate_runtime_config(require_embedding=True)
    runtime_status = None
    agent_error = None

    if not chat_errors:
        try:
            runtime_status = _runtime_status(scope)
        except Exception as exc:
            agent_error = str(exc)
            chat_errors = [f"Agent 初始化失败: {exc}"]

    return {
        "chat_errors": chat_errors,
        "build_errors": build_errors,
        "can_chat": not chat_errors,
        "can_build": not build_errors,
        "agent_error": agent_error,
        "runtime_status": runtime_status,
    }


def _run_build_job(scope: AssistantSession, job: BuildJob, operation):
    def progress(message: str):
        with state.jobs_lock:
            job.messages.append(message)

    with state.jobs_lock:
        job.status = "running"

    error = None
    tail = []
    try:
        operation(progress)
    except Exception as exc:
        error = str(exc) or type(exc).__name__
        tail = traceback.format_exc().splitlines()[-4:]
        logger.exception("助手 %s 构建失败", scope.assistant_id)
    finally:
        with state.jobs_lock:
            job.status = "failed" if error else "done"
            job.error = error
            if error:
                job.messages.extend(["构建失败", *tail])
            scope.active_job_id = None
        scope.kb_lock.release()


def _acquire_kb(scope: AssistantSession):
    if not scope.kb_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="此助手正在更新资料，请等当前任务完成")


@contextmanager
def _kb_mutation(scope: AssistantSession):
    _acquire_kb(scope)
    try:
        yield
    finally:
        scope.kb_lock.release()


def _queue_build(scope: AssistantSession, operation) -> dict:
    _acquire_kb(scope)
    job = BuildJob(uuid.uuid4().hex, assistant_id=scope.assistant_id)
    with state.jobs_lock:
        state.jobs[job.job_id] = job
        scope.active_job_id = job.job_id
        payload = _job_payload(job)
    try:
        threading.Thread(target=_run_build_job, args=(scope, job, operation), daemon=True).start()
    except Exception:
        with state.jobs_lock:
            state.jobs.pop(job.job_id)
            scope.active_job_id = None
        scope.kb_lock.release()
        raise
    return payload


def _validate_build():
    errors = validate_runtime_config(require_embedding=True)
    if errors:
        raise HTTPException(status_code=400, detail=errors)


def _build_for_scope(scope: AssistantSession, request: BuildRequest, progress, required_sources=None):
    raw = scope.raw_root(_raw_data_root())
    input_dir = request.input_dir
    if scope is not state or input_dir == "data/raw":
        input_dir = str(raw)
    options = {}
    if index_dir := scope.index_dir(_raw_data_root()):
        options["index_dir"] = index_dir
    if required_sources:
        options["required_sources"] = required_sources
    build_knowledge_base(
        input_dir,
        clear_existing=request.clear_existing,
        use_ocr=request.use_ocr,
        incremental=request.incremental,
        progress_callback=progress,
        extract_figures=request.extract_figures,
        **options,
    )


def _save_assistant(assistant_id: str | None, payload: AssistantNameRequest) -> dict:
    name = payload.name.strip()
    if not name or len(name) > 40:
        raise HTTPException(status_code=400, detail="请输入 1–40 个字符的助手名称")
    with state.catalog_lock:
        try:
            saved_id = _catalog().save(assistant_id, name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="学习助手不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": saved_id, "name": name}


@app.get("/", response_class=HTMLResponse)
def index(request: Request, scope: AssistantSession = Depends(_assistant_scope)):
    with state.catalog_lock:
        assistants = _catalog().read()
    return templates.TemplateResponse(
        request,
        "index.html",
        {"asset_version": ASSET_VERSION, "assistants": assistants, "assistant_id": scope.assistant_id},
    )


@app.get("/api/health")
def health():
    return {"ok": True, "service": "rag-study-assistant"}


@app.get("/api/status")
def api_status(scope: AssistantSession = Depends(_assistant_scope)):
    return _config_payload(scope)


@app.get("/api/assistants")
def api_list_assistants():
    with state.catalog_lock:
        assistants = _catalog().read()
    return {"assistants": [{"id": key, "name": name} for key, name in assistants.items()]}


@app.post("/api/assistants", status_code=201)
def api_create_assistant(payload: AssistantNameRequest):
    return _save_assistant(None, payload)


@app.patch("/api/assistants/{assistant_id}")
def api_rename_assistant(assistant_id: str, payload: AssistantNameRequest):
    return _save_assistant(assistant_id, payload)


@app.get("/api/memory")
def api_memory(scope: AssistantSession = Depends(_assistant_scope)):
    return _memory_payload(scope)


@app.post("/api/memory/drafts/{draft_id}/approve")
def api_approve_memory_draft(draft_id: str, scope: AssistantSession = Depends(_assistant_scope)):
    if not _is_long_term_memory_enabled(scope):
        raise HTTPException(status_code=400, detail="长期记忆未启用")
    draft = _memory_store(scope).approve_draft(draft_id)
    if draft is None:
        raise HTTPException(status_code=404, detail="memory draft not found")
    return {"ok": True, "memory": _memory_payload(scope)}


@app.post("/api/memory/drafts/{draft_id}/discard")
def api_discard_memory_draft(draft_id: str, scope: AssistantSession = Depends(_assistant_scope)):
    if not _is_long_term_memory_enabled(scope):
        raise HTTPException(status_code=400, detail="长期记忆未启用")
    draft = _memory_store(scope).discard_draft(draft_id)
    if draft is None:
        raise HTTPException(status_code=404, detail="memory draft not found")
    return {"ok": True, "memory": _memory_payload(scope)}


@app.post("/api/memory/items", status_code=201)
def api_create_learning_item(payload: LearningItemCreateRequest, scope: AssistantSession = Depends(_assistant_scope)):
    if not _is_long_term_memory_enabled(scope):
        raise HTTPException(status_code=400, detail="长期记忆未启用")
    store = _learning_memory_store(scope)
    try:
        if payload.outcome:
            item = store.record_result(payload.topic, outcome=payload.outcome, note=payload.note)
            if item is None:
                raise ValueError("知识点名称不能为空")
        else:
            item = store.upsert_item(
                payload.topic,
                mastery=payload.mastery,
                correct_count=payload.correct_count,
                wrong_count=payload.wrong_count,
                note=payload.note,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "item": item, "memory": _memory_payload(scope)}


@app.post("/api/memory/items/{item_id}/review")
def api_review_learning_item(
    item_id: str,
    payload: LearningItemReviewRequest,
    scope: AssistantSession = Depends(_assistant_scope),
):
    if not _is_long_term_memory_enabled(scope):
        raise HTTPException(status_code=400, detail="长期记忆未启用")
    store = _learning_memory_store(scope)
    existing = next((entry for entry in store.list_items(sort_by_priority=False) if entry["id"] == item_id), None)
    if existing is None:
        raise HTTPException(status_code=404, detail="learning memory item not found")
    item = store.record_result(existing["topic"], outcome=payload.outcome, note=payload.note)
    return {"ok": True, "item": item, "memory": _memory_payload(scope)}


@app.patch("/api/memory/items/{item_id}")
def api_correct_learning_item(
    item_id: str,
    payload: LearningItemUpdateRequest,
    scope: AssistantSession = Depends(_assistant_scope),
):
    if not _is_long_term_memory_enabled(scope):
        raise HTTPException(status_code=400, detail="长期记忆未启用")
    store = _learning_memory_store(scope)
    try:
        item = store.correct_item(
            item_id,
            topic=payload.topic,
            mastery=payload.mastery,
            correct_count=payload.correct_count,
            wrong_count=payload.wrong_count,
            note=payload.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if item is None:
        raise HTTPException(status_code=404, detail="learning memory item not found")
    return {"ok": True, "item": item, "memory": _memory_payload(scope)}


@app.delete("/api/memory/items/{item_id}")
def api_delete_learning_item(item_id: str, scope: AssistantSession = Depends(_assistant_scope)):
    if not _is_long_term_memory_enabled(scope):
        raise HTTPException(status_code=400, detail="长期记忆未启用")
    if not _learning_memory_store(scope).delete_item(item_id):
        raise HTTPException(status_code=404, detail="learning memory item not found")
    return {"ok": True, "memory": _memory_payload(scope)}


@app.post("/api/memory/clear")
def api_clear_memory(scope: AssistantSession = Depends(_assistant_scope)):
    if not _is_long_term_memory_enabled(scope):
        raise HTTPException(status_code=400, detail="长期记忆未启用")
    _memory_store(scope).clear()
    _learning_memory_store(scope).clear()
    return {"ok": True, "memory": _memory_payload(scope)}


@app.post("/api/chat")
async def api_chat(request: Request, scope: AssistantSession = Depends(_assistant_scope)):
    message, use_rag, attachments = await _parse_chat_request(request)
    if not message and not attachments:
        raise HTTPException(status_code=400, detail="message 或图片不能为空")

    # Only one chat uses the shared agent at a time. Waiters take no worker
    # threads, leaving the default pool available for health and build progress.
    limiter = _chat_worker.get(None)
    if limiter is None:
        limiter = CapacityLimiter(1)
        _chat_worker.set(limiter)
    return await to_thread.run_sync(_answer_chat, scope, message, use_rag, attachments, limiter=limiter)


def _answer_chat(scope: AssistantSession, message: str, use_rag: bool, attachments: list[dict]) -> dict:
    config = _config_payload(scope)
    if not config["can_chat"]:
        raise HTTPException(status_code=400, detail=config["chat_errors"])

    with state.agent_lock:
        agent = _get_or_create_agent(scope)
        response = agent.ask_with_metadata(
            message,
            use_rag=use_rag,
            attachments=attachments,
        )
        runtime_status = agent.get_runtime_status()

    return {
        "answer": response.answer,
        "answer_status": response.status,
        "used_rag": response.used_rag,
        "retrieval_failed": response.retrieval_failed,
        "low_confidence": response.low_confidence,
        "error": response.error,
        "citations": _enrich_citations(response.citations),
        "runtime_status": runtime_status,
    }


@app.post("/api/reset")
def api_reset(scope: AssistantSession = Depends(_assistant_scope)):
    config = _config_payload(scope)
    if not config["can_chat"]:
        raise HTTPException(status_code=400, detail=config["chat_errors"])

    with state.agent_lock:
        agent = _get_or_create_agent(scope)
        agent.reset()
        runtime_status = agent.get_runtime_status()

    return {"ok": True, "runtime_status": runtime_status}


@app.patch("/api/session/settings")
def api_session_settings(payload: SessionSettingsRequest, scope: AssistantSession = Depends(_assistant_scope)):
    config = _config_payload(scope)
    if not config["can_chat"]:
        raise HTTPException(status_code=400, detail=config["chat_errors"])

    if payload.low_confidence_mode is not None:
        mode = payload.low_confidence_mode.strip().lower()
        if mode not in {"advisory", "strict"}:
            raise HTTPException(
                status_code=400,
                detail="low_confidence_mode 只支持 advisory 或 strict",
            )
    else:
        mode = None

    if payload.relevance_threshold is not None:
        if not (0.0 <= payload.relevance_threshold <= 1.0):
            raise HTTPException(
                status_code=400,
                detail="relevance_threshold 必须在 [0.0, 1.0] 之间",
            )

    with state.agent_lock:
        agent = _get_or_create_agent(scope)
        if mode == "advisory":
            agent.set_low_confidence_mode("advisory")
            agent.set_low_confidence_allow_general(True)
        elif mode == "strict":
            agent.set_low_confidence_mode("strict")

        if payload.rerank_enabled is not None:
            agent.set_rerank_enabled(payload.rerank_enabled)

        if payload.memory_enabled is not None:
            agent.set_memory_enabled(payload.memory_enabled)

        if payload.long_term_memory_enabled is not None and hasattr(agent, "set_long_term_memory_enabled"):
            agent.set_long_term_memory_enabled(payload.long_term_memory_enabled)

        if payload.relevance_threshold is not None:
            agent.set_relevance_threshold(payload.relevance_threshold)

        runtime_status = agent.get_runtime_status()

    return {"ok": True, "runtime_status": runtime_status}


@app.get("/api/kb/files")
def api_list_kb_files(scope: AssistantSession = Depends(_assistant_scope)):
    with scope.files_lock:
        raw_root = scope.previous_raw or scope.raw_root(_raw_data_root())
        files = [
            _knowledge_file_payload(path, raw_root)
            for path in sorted(raw_root.rglob("*"))
            if path.is_file() and _is_supported_kb_file(path)
        ]
        with state.jobs_lock:
            return {"files": files, "active_job_id": scope.active_job_id}


def _write_uploads(files: list[UploadFile], raw_root: Path) -> list[dict]:
    if not files:
        raise HTTPException(status_code=400, detail="请选择要上传的文件")

    raw_root.mkdir(parents=True, exist_ok=True)

    names = [_safe_upload_name(upload.filename) for upload in files]
    if len({name.casefold() for name in names}) != len(names):
        raise HTTPException(status_code=400, detail="本次上传含同名文件，请保留其中一份")
    saved = []
    for upload, filename in zip(files, names):
        target = _resolve_raw_file(filename, raw_root)

        written = 0
        with atomic_writer(target, "wb") as out:
            while chunk := upload.file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_KB_FILE_BYTES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"文件超过大小上限 {MAX_KB_FILE_BYTES // (1024 * 1024)} MB: {filename}",
                    )
                out.write(chunk)
        saved.append(_knowledge_file_payload(target, raw_root))

    return saved


def _apply_library_change(scope, work_dir, request, progress, *, uploads=None, delete_path=None):
    raw = scope.raw_root(_raw_data_root())
    candidate = work_dir / "candidate"
    backup = work_dir / "previous"
    if request.clear_existing and raw.exists():
        archive = raw.parent / "previous-uploads"
        archive.mkdir(exist_ok=True)
        backup = archive / uuid.uuid4().hex
    if raw.exists() and not request.clear_existing:
        shutil.copytree(raw, candidate)
    else:
        candidate.mkdir()

    sources = set()
    if uploads is not None:
        for path in uploads.iterdir():
            target = _resolve_raw_file(path.name, candidate)
            path.replace(target)
            sources.add(target.name)
    if delete_path is not None:
        _resolve_raw_file(delete_path, candidate).unlink()

    with scope.files_lock:
        had_raw = raw.exists()
        if had_raw:
            raw.rename(backup)
        try:
            candidate.rename(raw)
        except Exception:
            if had_raw:
                backup.rename(raw)
            raise
        scope.previous_raw = backup
    try:
        _build_for_scope(scope, request, progress, required_sources=sources)
    except Exception:
        with scope.files_lock:
            raw.rename(work_dir / "failed")
            if had_raw:
                backup.rename(raw)
            scope.previous_raw = None
        raise
    else:
        with scope.files_lock:
            scope.previous_raw = None
        if request.clear_existing:
            with state.agent_lock:
                if scope.agent is not None:
                    scope.agent.reset()


def _workspace(scope: AssistantSession):
    parent = scope.raw_root(_raw_data_root()).parent
    parent.mkdir(parents=True, exist_ok=True)
    return TemporaryDirectory(prefix=".kb-upload-", dir=parent, ignore_cleanup_errors=True)


@app.post("/api/kb/files")
def api_upload_kb_files(
    files: list[UploadFile] = File(...),
    mode: Literal["append", "replace"] | None = Form(None),
    extract_figures: bool = Form(False),
    scope: AssistantSession = Depends(_assistant_scope),
):
    if mode is None and scope is state:
        with _kb_mutation(scope), scope.files_lock:
            return {"files": _write_uploads(files, _raw_data_root())}

    _validate_build()
    workspace = _workspace(scope)
    work_dir = Path(workspace.name)
    uploads = work_dir / "incoming"
    request = BuildRequest(clear_existing=(mode == "replace"), extract_figures=extract_figures)

    def operation(progress):
        with workspace:
            _apply_library_change(scope, work_dir, request, progress, uploads=uploads)

    try:
        _write_uploads(files, uploads)
        return _queue_build(scope, operation)
    except Exception:
        workspace.cleanup()
        raise


@app.delete("/api/kb/files/{file_path:path}")
def api_delete_kb_file(
    file_path: str,
    rebuild: bool = False,
    extract_figures: bool = False,
    scope: AssistantSession = Depends(_assistant_scope),
):
    raw = scope.raw_root(_raw_data_root())
    target = _resolve_raw_file(file_path, raw)
    if rebuild or scope is not state:
        _validate_build()
        with scope.files_lock:
            active = scope.previous_raw or raw
            if not _resolve_raw_file(file_path, active).is_file():
                raise HTTPException(status_code=404, detail="文件不存在")

        def operation(progress):
            with _workspace(scope) as work:
                request = BuildRequest(extract_figures=extract_figures)
                _apply_library_change(scope, Path(work), request, progress, delete_path=file_path)

        return _queue_build(scope, operation)

    with _kb_mutation(scope), scope.files_lock:
        if not target.is_file():
            raise HTTPException(status_code=404, detail="文件不存在")
        target.unlink()
    return {"ok": True, "path": target.relative_to(raw).as_posix()}


@app.post("/api/kb/build")
def api_build_kb(payload: BuildRequest, scope: AssistantSession = Depends(_assistant_scope)):
    _validate_build()
    return _queue_build(scope, lambda progress: _build_for_scope(scope, payload, progress))


@app.get("/api/kb/jobs/{job_id}")
def api_get_job(job_id: str, scope: AssistantSession = Depends(_assistant_scope)):
    with state.jobs_lock:
        job = state.jobs.get(job_id)
        if job is None or job.assistant_id != scope.assistant_id:
            raise HTTPException(status_code=404, detail="job not found")
        return _job_payload(job)


def reset_state_for_tests():
    state.reset_agents()
    with state.catalog_lock:
        state.assistants.clear()
    with state.jobs_lock:
        state.jobs.clear()
