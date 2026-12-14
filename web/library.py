"""Local web endpoints for the library assistant."""

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import config
from agent.library.dialog import LibraryAgent
from providers import create_provider


class LibraryChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


def library_router(state, templates, asset_version):
    router = APIRouter()

    @router.get("/library", response_class=HTMLResponse)
    def library_page(request: Request):
        return templates.TemplateResponse(request=request, name="library.html",
                                          context={"asset_version": asset_version})

    @router.post("/api/library/chat")
    def library_chat(payload: LibraryChatRequest):
        question = payload.message.strip()
        if not question:
            return {"answer": "请输入要查询的问题。", "status": "clarify", "trace": []}
        with state.library_lock:
            with state.agent_lock:
                if state.library_agent is None:
                    if config.PROVIDER.strip().lower() != "openai":
                        return {"answer": "图书馆助手需要支持工具调用的 OpenAI 兼容模型，请先配置模型连接。",
                                "status": "error", "trace": []}
                    if config.validate_runtime_config():
                        return {"answer": "图书馆助手的模型连接尚未配置，请先完成连接设置。",
                                "status": "error", "trace": []}
                    try:
                        state.library_agent = LibraryAgent(create_provider("openai"))
                    except Exception:
                        return {"answer": "模型客户端初始化失败，请检查连接配置。", "status": "error", "trace": []}
                agent = state.library_agent
            return agent.ask(question)

    @router.post("/api/library/reset")
    def library_reset():
        with state.library_lock, state.agent_lock:
            if state.library_agent is not None:
                state.library_agent.reset()
        return {"ok": True}

    return router
