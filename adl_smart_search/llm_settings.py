"""Единый реестр LLM-настроек: типы, значения по умолчанию и назначение.

Здесь описано, какие LLM-настройки существуют, сохраняются ли они в
``config/llm.json`` (``LLM_SETTINGS_TYPES``), инициализируются ли в
``session_state`` и какие значения использовать по умолчанию. UI-виджеты и
``SidebarState`` остаются явными, но сверяются с этим реестром тестом.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from adl_smart_search.llm_providers import (
    FALLBACK_CHAT_PROVIDER,
    GIGACHAT_MODEL_OPTIONS,
    GIGACHAT_SCOPE_OPTIONS,
    resolve_chat_provider,
)


@dataclass(frozen=True)
class LLMSettingSpec:
    """Описание одной LLM-настройки.

    ``persist`` — ключ входит в ``LLM_SETTINGS_TYPES`` (типизированно
    сохраняется в ``llm.json`` и применяется к ``AppConfig``).
    ``session`` — ключ инициализируется в ``session_state`` в
    ``init_llm_session_defaults``.
    ``ui_state`` — значение только UI-каталога (в ``AppConfig`` его нет).
    ``falsy_default`` — если значение в cfg пустое, подставить ``default``.
    ``provider_default`` — значением по умолчанию служит выбранный провайдер.
    """

    key: str
    type: type
    default: Any = None
    persist: bool = True
    session: bool = True
    ui_state: bool = False
    falsy_default: bool = False
    provider_default: bool = False


LLM_SETTINGS: tuple[LLMSettingSpec, ...] = (
    # Ollama
    LLMSettingSpec("llm_mode", str, "api", falsy_default=True),
    LLMSettingSpec("ollama_model", str, "", falsy_default=True),
    LLMSettingSpec("ollama_base_url", str, "", falsy_default=True),
    LLMSettingSpec("ollama_use_temperature", bool, False),
    LLMSettingSpec("ollama_temperature", float, 0.2),
    LLMSettingSpec("ollama_use_top_p", bool, False),
    LLMSettingSpec("ollama_top_p", float, 0.9),
    LLMSettingSpec("ollama_use_repeat_penalty", bool, False),
    LLMSettingSpec("ollama_repeat_penalty", float, 1.15),
    LLMSettingSpec("ollama_use_num_predict", bool, False),
    LLMSettingSpec("ollama_num_predict", int, 900),
    # Провайдер и сессионные ключи
    LLMSettingSpec(
        "api_kind", str, FALLBACK_CHAT_PROVIDER, persist=False, provider_default=True
    ),
    LLMSettingSpec("chat_provider", str, FALLBACK_CHAT_PROVIDER, provider_default=True),
    LLMSettingSpec(
        "chat_provider_saved",
        str,
        FALLBACK_CHAT_PROVIDER,
        persist=False,
        provider_default=True,
    ),
    LLMSettingSpec(
        "chat_provider_choice",
        str,
        FALLBACK_CHAT_PROVIDER,
        persist=False,
        provider_default=True,
    ),
    # corp_async (МЭШ.ИИ.Хаб)
    LLMSettingSpec("api_base_url", str, "", falsy_default=True),
    LLMSettingSpec("api_key", str, "", persist=False, falsy_default=True),
    LLMSettingSpec("api_model", str, "", falsy_default=True),
    # OpenAI-совместимый API (ИИ Соцблока)
    LLMSettingSpec("openai_base_url", str, "", falsy_default=True),
    LLMSettingSpec("openai_api_key", str, "", persist=False, falsy_default=True),
    LLMSettingSpec("openai_model", str, "", falsy_default=True),
    # GigaChat
    LLMSettingSpec(
        "gigachat_credentials", str, "", persist=False, falsy_default=True
    ),
    LLMSettingSpec(
        "gigachat_scope", str, GIGACHAT_SCOPE_OPTIONS[0], falsy_default=True
    ),
    LLMSettingSpec(
        "gigachat_model", str, GIGACHAT_MODEL_OPTIONS[0], falsy_default=True
    ),
    LLMSettingSpec("gigachat_base_url", str, "", falsy_default=True),
    LLMSettingSpec("gigachat_ca_bundle_file", str, "", falsy_default=True),
    LLMSettingSpec("gigachat_verify_ssl_certs", bool, True),
    LLMSettingSpec("gigachat_timeout_s", float, 120.0, falsy_default=True),
    LLMSettingSpec("gigachat_temperature", float, 0.2, falsy_default=True),
    LLMSettingSpec("gigachat_max_tokens", int, 4096, falsy_default=True),
    LLMSettingSpec("gigachat_context_window", int, 32000, falsy_default=True),
    # corp_async: параметры генерации и каталог моделей
    LLMSettingSpec(
        "corp_model_name",
        str,
        "(вручную)",
        persist=False,
        session=True,
        ui_state=True,
    ),
    LLMSettingSpec(
        "corp_aux_model_name",
        str,
        "(вручную)",
        persist=False,
        session=True,
        ui_state=True,
    ),
    LLMSettingSpec("corp_provider", str, "", falsy_default=True),
    LLMSettingSpec("corp_use_temperature", bool, False),
    LLMSettingSpec("corp_temperature", float, 0.2),
    LLMSettingSpec("corp_use_max_tokens", bool, False),
    LLMSettingSpec("corp_max_tokens", int, 8192),
    LLMSettingSpec("corp_use_top_p", bool, False),
    LLMSettingSpec("corp_top_p", float, 0.9),
    LLMSettingSpec("corp_use_top_k", bool, False),
    LLMSettingSpec("corp_top_k", int, 40),
    LLMSettingSpec("corp_use_enable_thinking", bool, False),
    LLMSettingSpec("corp_enable_thinking", bool, False),
    LLMSettingSpec("corp_use_presence_penalty", bool, False),
    LLMSettingSpec("corp_presence_penalty", float, 0.0),
    LLMSettingSpec("corp_use_repetition_penalty", bool, False),
    LLMSettingSpec("corp_repetition_penalty", float, 1.0),
    LLMSettingSpec("corp_aux_use_temperature", bool, False),
    LLMSettingSpec("corp_aux_temperature", float, 0.2),
    LLMSettingSpec("corp_aux_use_max_tokens", bool, False),
    LLMSettingSpec("corp_aux_max_tokens", int, 8192),
    LLMSettingSpec("corp_aux_use_top_p", bool, False),
    LLMSettingSpec("corp_aux_top_p", float, 0.9),
    LLMSettingSpec("corp_aux_use_top_k", bool, False),
    LLMSettingSpec("corp_aux_top_k", int, 40),
    LLMSettingSpec("corp_aux_use_enable_thinking", bool, False),
    LLMSettingSpec("corp_aux_enable_thinking", bool, False),
    LLMSettingSpec("corp_aux_use_presence_penalty", bool, False),
    LLMSettingSpec("corp_aux_presence_penalty", float, 0.0),
    LLMSettingSpec("corp_aux_use_repetition_penalty", bool, False),
    LLMSettingSpec("corp_aux_repetition_penalty", float, 1.0),
    LLMSettingSpec("corp_poll_timeout_s", int, 180),
    LLMSettingSpec("corp_poll_interval_s", float, 1.0),
    LLMSettingSpec("corp_model_kwargs_json", str, "{}", falsy_default=True),
    # Отдельная модель для перевода и расширения (dev)
    LLMSettingSpec("llm_aux_model_enabled", bool, False),
    LLMSettingSpec("ollama_aux_model", str, "", falsy_default=True),
    LLMSettingSpec("api_aux_model", str, "", falsy_default=True),
    LLMSettingSpec("openai_aux_model", str, "", falsy_default=True),
    LLMSettingSpec("corp_aux_provider", str, "", falsy_default=True),
    LLMSettingSpec("corp_aux_model_kwargs_json", str, "", falsy_default=True),
    LLMSettingSpec("gigachat_aux_model", str, "", falsy_default=True),
    LLMSettingSpec(
        "corp_context_window", int, 8192, persist=False, session=True, ui_state=True
    ),
    # Бюджет ADL-контекста для ИИ — часть настроек LLM, но session_state
    # инициализируется в app.py до вызова init_llm_session_defaults.
    LLMSettingSpec("context_tokens_archetypes", int, 10000, session=False),
    LLMSettingSpec("context_tokens_fields", int, 10000, session=False),
)

LLM_SETTINGS_BY_KEY: dict[str, LLMSettingSpec] = {
    spec.key: spec for spec in LLM_SETTINGS
}
LLM_SETTINGS_TYPES: dict[str, type] = {
    spec.key: spec.type for spec in LLM_SETTINGS if spec.persist
}
LLM_UI_DEFAULTS: dict[str, Any] = {
    spec.key: spec.default for spec in LLM_SETTINGS if spec.ui_state
}

# Имена параметров генерации corp_async/aux; используются UI-панелью.
CORP_GENERATION_FIELDS: tuple[str, ...] = (
    "temperature",
    "max_tokens",
    "top_p",
    "top_k",
    "enable_thinking",
    "presence_penalty",
    "repetition_penalty",
)


def _cast_setting(kind: type, value: Any) -> Any:
    if kind is bool:
        return bool(value)
    if kind is int:
        return int(value)
    if kind is float:
        return float(value)
    return str(value)


def build_llm_session_defaults(cfg, persisted: dict | None = None) -> dict:
    """Значения session_state для всех LLM-настроек.

    ``cfg`` уже содержит значения из env/config/llm.json, а ``persisted`` нужен
    только для UI-полей каталога моделей, которых нет в ``AppConfig``.
    """
    persisted = persisted or {}
    default_provider = resolve_chat_provider(
        getattr(cfg, "chat_provider", "") or ""
    )
    out: dict = {}
    for spec in LLM_SETTINGS:
        if not spec.session:
            continue
        if spec.provider_default:
            out[spec.key] = default_provider
        elif spec.ui_state:
            if spec.type is int:
                out[spec.key] = int(persisted.get(spec.key) or 0) or int(spec.default)
            else:
                out[spec.key] = str(persisted.get(spec.key) or spec.default)
        else:
            raw = getattr(cfg, spec.key, spec.default)
            if spec.falsy_default and not raw:
                raw = spec.default
            out[spec.key] = _cast_setting(spec.type, raw)
    return out
