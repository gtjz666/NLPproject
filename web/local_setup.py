"""Local-only DeepSeek credential setup. Never return the stored key."""

import sys
from pathlib import Path

from dotenv import set_key
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from openai import OpenAI, APIStatusError
from pydantic import BaseModel, Field

import config


class DeepSeekConnection(BaseModel):
    api_key: str = Field(repr=False)
    model: str = "deepseek-flash"


def setup_router(state):
    router = APIRouter()
    templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

    @router.get("/setup", response_class=HTMLResponse)
    def setup_page(request: Request):
        return templates.TemplateResponse(
            request=request, name="setup.html", context={}
        )

    @router.get("/api/setup/status")
    def connection_status():
        return {
            "configured": config._is_valid_api_key(config.OPENAI_API_KEY),
            "provider": config.PROVIDER,
            "model": config.OPENAI_MODEL,
            "embedding_provider": config.EMBEDDING_PROVIDER,
            "embedding_model": config.LOCAL_EMBEDDING_MODEL,
        }

    @router.post("/api/setup/deepseek")
    def save_connection(payload: DeepSeekConnection, request: Request):
        origin = request.headers.get("origin")
        if origin and origin not in {"http://127.0.0.1:8000", "http://localhost:8000"}:
            raise HTTPException(403, "请从本机设置页面保存配置。")
        key = payload.api_key.strip()
        model = payload.model.strip()
        if not 10 <= len(key) <= 512 or not 1 <= len(model) <= 120:
            raise HTTPException(400, "请填写密钥和模型名称。")
        # Verify credentials without generating an answer or exposing error bodies.
        try:
            with OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=20, max_retries=0) as client:
                available = {item.id for item in client.models.list().data}
        except APIStatusError as exc:
            raise HTTPException(400, f"DeepSeek 连接失败（HTTP {exc.status_code}），请检查密钥和账户权限。") from None
        except Exception:
            raise HTTPException(400, "暂时无法连接 DeepSeek，请检查网络后重试。") from None
        if model not in available:
            raise HTTPException(400, "该模型不在账户的可用模型列表中，请核对模型名称。")

        with state.agent_lock:
            env_path = Path(config.__file__).resolve().parent / ".env"
            set_key(str(env_path), "OPENAI_API_KEY", key)
            set_key(str(env_path), "PROVIDER", "openai")
            set_key(str(env_path), "OPENAI_BASE_URL", "https://api.deepseek.com")
            set_key(str(env_path), "OPENAI_MODEL", model)
            config.OPENAI_API_KEY = key
            config.PROVIDER = "openai"
            config.OPENAI_BASE_URL = "https://api.deepseek.com"
            config.OPENAI_MODEL = model
            # Existing modules import config values; update their snapshots too.
            module = sys.modules.get("providers.openai_compat")
            if module:
                module.OPENAI_API_KEY = key
                module.OPENAI_BASE_URL = config.OPENAI_BASE_URL
                module.OPENAI_MODEL = model
            import agent.study_agent as study_agent

            study_agent.PROVIDER = "openai"
            state.reset_agents()
        return {"ok": True, "model": model, "message": "连接成功，配置已保存在本机。"}

    return router
