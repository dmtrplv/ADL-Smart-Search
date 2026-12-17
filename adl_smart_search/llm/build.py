from __future__ import annotations

from typing import Any, Optional

from ..llm_providers import (
    BUILD_DEFAULT_API_KIND,
    CORP_API_KIND,
    GIGACHAT_PROVIDER_ID,
    OPENAI_PROVIDER_ID,
    resolve_provider_id,
)
from .base import LLMProvider
from .corp_async import CorporateAsyncConfig, CorporateAsyncProvider
from .gigachat import GigaChatConfig, GigaChatProvider
from .ollama import OllamaConfig, OllamaProvider
from .openai_compatible import (
    OpenAICompatibleConfig,
    OpenAICompatibleProvider,
)


def build_provider(
    mode: str,
    ollama_model: str,
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    api_model: Optional[str] = None,
    openai_base_url: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    openai_model: Optional[str] = None,
    api_kind: Optional[str] = None,
    corp_provider: Optional[str] = None,
    corp_model_kwargs_json: Optional[str] = None,
    corp_poll_timeout_s: Optional[int] = None,
    corp_poll_interval_s: Optional[float] = None,
    gigachat_credentials: Optional[str] = None,
    gigachat_scope: Optional[str] = None,
    gigachat_model: Optional[str] = None,
    gigachat_base_url: Optional[str] = None,
    gigachat_ca_bundle_file: Optional[str] = None,
    gigachat_verify_ssl_certs: Optional[bool] = None,
    gigachat_timeout_s: Optional[float] = None,
    gigachat_temperature: Optional[float] = None,
    gigachat_max_tokens: Optional[int] = None,
    ollama_options: Optional[dict[str, Any]] = None,
    ollama_base_url: Optional[str] = None,
) -> LLMProvider:
    mode = (mode or "").strip().lower()
    if mode in ("ollama", "local", ""):
        return OllamaProvider(
            OllamaConfig(
                model=ollama_model,
                base_url=(ollama_base_url or "").strip(),
                options=ollama_options if isinstance(ollama_options, dict) else None,
            )
        )
    if mode in ("api", "openai"):
        raw_kind = (api_kind or BUILD_DEFAULT_API_KIND).strip().lower()
        kind = resolve_provider_id(raw_kind)
        if kind == OPENAI_PROVIDER_ID:
            if not openai_base_url or not openai_api_key or not openai_model:
                raise ValueError(
                    "OpenAI-совместимый API требует openai_base_url, openai_api_key и openai_model"
                )
            return OpenAICompatibleProvider(
                OpenAICompatibleConfig(
                    base_url=openai_base_url,
                    api_key=openai_api_key,
                    model=openai_model,
                )
            )
        if kind == CORP_API_KIND:
            if not api_base_url or not api_key or not api_model or not (corp_provider or "").strip():
                raise ValueError("Corporate async API требует api_base_url, api_key, api_model и provider")
            return CorporateAsyncProvider(
                CorporateAsyncConfig(
                    base_url=api_base_url,
                    api_key=api_key,
                    provider=corp_provider or "",
                    model=api_model,
                    model_kwargs_json=(corp_model_kwargs_json or ""),
                    poll_timeout_s=int(corp_poll_timeout_s or 120),
                    poll_interval_s=float(corp_poll_interval_s or 1.0),
                )
            )
        if kind == GIGACHAT_PROVIDER_ID:
            if not (gigachat_credentials or "").strip() or not (gigachat_model or "").strip():
                raise ValueError("GigaChat требует credentials и model")
            return GigaChatProvider(
                GigaChatConfig(
                    credentials=(gigachat_credentials or "").strip(),
                    model=(gigachat_model or "").strip(),
                    scope=(gigachat_scope or "GIGACHAT_API_PERS").strip(),
                    base_url=(gigachat_base_url or "").strip(),
                    ca_bundle_file=(gigachat_ca_bundle_file or "").strip(),
                    verify_ssl_certs=bool(gigachat_verify_ssl_certs is not False),
                    timeout_s=float(gigachat_timeout_s or 120),
                    temperature=float(gigachat_temperature if gigachat_temperature is not None else 0.2),
                    max_tokens=int(gigachat_max_tokens or 4096),
                )
            )
        raise ValueError(f"Неизвестный API kind: {raw_kind}")
    raise ValueError(f"Неизвестный режим LLM: {mode}")
