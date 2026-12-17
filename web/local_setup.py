"""Local-only DeepSeek credential setup. Never return the stored key."""

import sys
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import set_key
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from openai import OpenAI, APIStatusError
from pydantic import BaseModel, Field

import config


class DeepSeekConnection(BaseModel):
    api_key: str = Field(repr=False)
    model: str | None = None


def _is_loopback_origin(origin: str) -> bool:
    parsed = urlsplit(origin)
    return parsed.scheme in {"http", "https"} and parsed.hostname in {"127.0.0.1", "localhost", "::1"}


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
        if origin and not _is_loopback_origin(origin):
            raise HTTPException(403, "请从本机设置页面保存配置。")
        key = payload.api_key.strip()
        requested_model = (payload.model or "").strip()
        if not 10 <= len(key) <= 512 or len(requested_model) > 120:
            raise HTTPException(400, "请填写密钥和模型名称。")
        # Verify credentials without generating an answer or exposing error bodies.
        try:
            with OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=20, max_retries=0) as client:
                available = {item.id for item in client.models.list().data}
        except APIStatusError as exc:
            raise HTTPException(400, f"DeepSeek 连接失败（HTTP {exc.status_code}），请检查密钥和账户权限。") from None
        except Exception:
            raise HTTPException(400, "暂时无法连接 DeepSeek，请检查网络后重试。") from None
        if requested_model:
            if requested_model not in available:
                sample = "、".join(sorted(available)[:5])
                hint = f"（可用模型示例：{sample}）" if sample else ""
                raise HTTPException(400, f"该模型不在账户的可用模型列表中，请核对模型名称{hint}。")
            model = requested_model
        else:
            model = next(
                (m for m in ("deepseek-chat", config.OPENAI_MODEL, "deepseek-flash") if m and m in available),
                next(iter(sorted(available)), "deepseek-chat"),
            )

        with state.library_lock, state.agent_lock:
            env_path = Path(config.__file__).resolve().parent / ".env"
            set_key(str(env_path), "OPENAI_API_KEY", key)
            set_key(str(env_path), "PROVIDER", "openai")
            set_key(str(env_path), "OPENAI_BASE_URL", "https://api.deepseek.com")
            set_key(str(env_path), "OPENAI_MODEL", model)
            config.OPENAI_API_KEY = key
            config.PROVIDER = "openai"
            config.OPENAI_BASE_URL = "https://api.deepseek.com"
            config.OPENAI_MODEL = model
            # 若未配置云端 Embedding Key，自动切到本地向量模型避免建库入口不可用。
            if (
                config.EMBEDDING_PROVIDER.strip().lower() == "gemini"
                and not config._is_valid_api_key(config.GEMINI_API_KEY)
            ):
                set_key(str(env_path), "EMBEDDING_PROVIDER", "local")
                config.EMBEDDING_PROVIDER = "local"
                embedder_module = sys.modules.get("retrieval.embedder")
                if embedder_module:
                    embedder_module.EMBEDDING_PROVIDER = "local"
            # Existing modules import config values; update their snapshots too.
            module = sys.modules.get("providers.openai_compat")
            if module:
                module.OPENAI_API_KEY = key
                module.OPENAI_BASE_URL = config.OPENAI_BASE_URL
                module.OPENAI_MODEL = model
            import agent.study_agent as study_agent

            study_agent.PROVIDER = "openai"
            state.reset_agents()
        return {"ok": True, "model": model, "message": f"连接成功（模型：{model}），配置已保存在本机。"}

    return router
