"""Единый реестр LLM-провайдеров (без Streamlit и UI-зависимостей).

Здесь в одном месте описано всё, что различается между провайдерами:

* идентификаторы, порядок в UI, подписи и допустимые алиасы;
* обязательные поля (что проверить перед запуском);
* секретные поля (что нельзя писать в ``llm.json``);
* сборка параметров для ``llm.build_provider`` из конфига.

Чтобы добавить провайдера, достаточно добавить ``ProviderSpec`` в
``PROVIDER_SPECS`` (и, если у него уникальные поля настроек, рендерер в UI).
Списки, подписи, проверки и параметры подтянутся из реестра автоматически.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

OPENAI_PROVIDER_ID = "openai_compatible"
GIGACHAT_PROVIDER_ID = "gigachat"
CORP_API_KIND = "corp_async"

# Резерв, если в config/llm.json не задан chat_provider: чтобы приложение
# работало «из коробки». Рабочее значение по умолчанию — в llm.json.
FALLBACK_CHAT_PROVIDER = OPENAI_PROVIDER_ID
# build_provider исторически считает gigachat дефолтом при пустом api_kind.
BUILD_DEFAULT_API_KIND = GIGACHAT_PROVIDER_ID

GIGACHAT_SCOPE_OPTIONS = (
    "GIGACHAT_API_PERS",
    "GIGACHAT_API_B2B",
    "GIGACHAT_API_CORP",
)
# Модели GigaChat API (PERS/B2B). Порядок — от лёгкой к самой мощной.
_GIGACHAT_MODEL_OPTIONS = (
    "GigaChat-2",
    "GigaChat-2-Pro",
    "GigaChat-2-Max",
    "GigaChat-3-Lightning",
    "GigaChat-3-Pro",
    "GigaChat-3-Ultra",
)
GIGACHAT_MODEL_OPTIONS = list(_GIGACHAT_MODEL_OPTIONS)


@dataclass(frozen=True)
class RequiredField:
    """Поле конфига, без которого провайдер нельзя запустить."""

    name: str
    label: str


@dataclass(frozen=True)
class ProviderSpec:
    """Описание одного LLM-провайдера."""

    id: str
    label: str
    aliases: tuple[str, ...] = ()
    required_fields: tuple[RequiredField, ...] = ()
    missing_prefix: str = ""
    secret_fields: tuple[str, ...] = ()
    # Какой UI-рендерер использовать в dev-панели (см. ui/sidebar.py).
    ui_kind: str = ""
    model_options: tuple[str, ...] = ()
    params: Callable[[Any, bool], dict[str, Any]] | None = None


def safe_load_json_dict(raw: str) -> dict:
    raw = (raw or "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        logger.debug("safe_load_json_dict: invalid JSON, fallback to {}")
        return {}


def merged_ollama_options_json(cfg) -> str:
    base: dict = {}
    if getattr(cfg, "ollama_use_temperature", False):
        base["temperature"] = float(getattr(cfg, "ollama_temperature", cfg.ollama_temperature))
    if getattr(cfg, "ollama_use_top_p", False):
        base["top_p"] = float(getattr(cfg, "ollama_top_p", cfg.ollama_top_p))
    if getattr(cfg, "ollama_use_repeat_penalty", False):
        base["repeat_penalty"] = float(getattr(cfg, "ollama_repeat_penalty", cfg.ollama_repeat_penalty))
    if getattr(cfg, "ollama_use_num_predict", False):
        base["num_predict"] = int(getattr(cfg, "ollama_num_predict", cfg.ollama_num_predict))
    return json.dumps(base, ensure_ascii=False)


def _merged_corp_model_kwargs_json(cfg, raw: str, *, aux: bool = False) -> str:
    """
    Берём базовый JSON из UI и добавляем параметры генерации МЭШ.ИИ.Хаб.

    Для aux-модели используются поля ``corp_aux_*``. ``temperature`` и
    ``enable_thinking`` уходят внутрь ``chat_template_kwargs``, остальные
    параметры — на верхний уровень.

    ``max_tokens`` отправляем всегда: у некоторых провайдеров маленький лимит
    по умолчанию обрезает ответ. Явное значение в JSON или включённый чекбокс
    имеют приоритет.
    """
    prefix = "corp_aux_" if aux else "corp_"

    def value(name: str, default):
        return getattr(cfg, prefix + name, default)

    base: dict = {}
    raw = (raw or "").strip()
    if raw:
        try:
            base = json.loads(raw)
            if not isinstance(base, dict):
                base = {}
        except Exception:
            logger.warning("merged_corp_model_kwargs_json: invalid model_kwargs JSON, fallback to {}")
            base = {}

    max_tokens = int(value("max_tokens", 8192))
    if bool(value("use_max_tokens", False)) or "max_tokens" not in base:
        base["max_tokens"] = max_tokens

    # temperature и enable_thinking — только внутри chat_template_kwargs.
    chat_raw = base.get("chat_template_kwargs")
    had_chat_kwargs = isinstance(chat_raw, dict)
    chat_kwargs = dict(chat_raw) if had_chat_kwargs else {}
    if bool(value("use_temperature", False)):
        # Старое значение на верхнем уровне больше не отправляем.
        base.pop("temperature", None)
        chat_kwargs["temperature"] = float(value("temperature", 0.2))
    if bool(value("use_enable_thinking", False)):
        chat_kwargs["enable_thinking"] = bool(value("enable_thinking", False))
    if chat_kwargs or had_chat_kwargs:
        base["chat_template_kwargs"] = chat_kwargs

    if bool(value("use_top_p", False)):
        base["top_p"] = float(value("top_p", 0.9))
    if bool(value("use_top_k", False)):
        base["top_k"] = int(value("top_k", 40))
    if bool(value("use_presence_penalty", False)):
        base["presence_penalty"] = float(value("presence_penalty", 0.0))
    if bool(value("use_repetition_penalty", False)):
        base["repetition_penalty"] = float(value("repetition_penalty", 1.0))
    return json.dumps(base, ensure_ascii=False)


def merged_corp_model_kwargs_json(cfg) -> str:
    """model_kwargs основной модели corp_async."""
    return _merged_corp_model_kwargs_json(
        cfg, getattr(cfg, "corp_model_kwargs_json", "") or ""
    )


def merged_corp_aux_model_kwargs_json(cfg) -> str:
    """model_kwargs вспомогательной модели corp_async (перевод/расширение).

    Если отдельных kwargs нет (пустая строка), берём kwargs основной модели.
    Явный ``{}`` из каталога означает «своих параметров нет» и не подменяется
    kwargs основной модели — это важно при выборе aux-модели другого провайдера.
    """
    raw = getattr(cfg, "corp_aux_model_kwargs_json", "") or ""
    if not raw.strip():
        raw = getattr(cfg, "corp_model_kwargs_json", "") or ""
    return _merged_corp_model_kwargs_json(cfg, raw, aux=True)


def _model_for(cfg, main_key: str, aux_key: str, aux: bool) -> str:
    """Основная или вспомогательная модель; пустая aux = основная."""
    main = str(getattr(cfg, main_key, "") or "")
    if not aux or not bool(getattr(cfg, "llm_aux_model_enabled", False)):
        return main
    aux_value = str(getattr(cfg, aux_key, "") or "").strip()
    return aux_value or main


def _openai_params(cfg, aux: bool) -> dict[str, Any]:
    return {
        "openai_base_url": getattr(cfg, "openai_base_url", "") or "",
        "openai_api_key": getattr(cfg, "openai_api_key", "") or "",
        "openai_model": _model_for(cfg, "openai_model", "openai_aux_model", aux),
    }


def _gigachat_params(cfg, aux: bool) -> dict[str, Any]:
    return {
        "gigachat_credentials": getattr(cfg, "gigachat_credentials", "") or "",
        "gigachat_scope": getattr(cfg, "gigachat_scope", GIGACHAT_SCOPE_OPTIONS[0])
        or GIGACHAT_SCOPE_OPTIONS[0],
        "gigachat_model": _model_for(cfg, "gigachat_model", "gigachat_aux_model", aux),
        "gigachat_base_url": getattr(cfg, "gigachat_base_url", "") or "",
        "gigachat_ca_bundle_file": getattr(cfg, "gigachat_ca_bundle_file", "") or "",
        "gigachat_verify_ssl_certs": bool(getattr(cfg, "gigachat_verify_ssl_certs", True)),
        "gigachat_timeout_s": float(getattr(cfg, "gigachat_timeout_s", 120.0) or 120.0),
        "gigachat_temperature": float(getattr(cfg, "gigachat_temperature", 0.2) or 0.2),
        "gigachat_max_tokens": int(getattr(cfg, "gigachat_max_tokens", 4096) or 4096),
    }


def _corp_params(cfg, aux: bool) -> dict[str, Any]:
    corp_provider = getattr(cfg, "corp_provider", "") or ""
    if aux:
        corp_provider = getattr(cfg, "corp_aux_provider", "") or corp_provider
    return {
        "api_base_url": getattr(cfg, "api_base_url", "") or "",
        "api_key": getattr(cfg, "api_key", "") or "",
        "api_model": _model_for(cfg, "api_model", "api_aux_model", aux),
        "corp_provider": corp_provider,
        "corp_model_kwargs_json": (
            merged_corp_aux_model_kwargs_json(cfg)
            if aux
            else merged_corp_model_kwargs_json(cfg)
        ),
        "corp_poll_timeout_s": int(
            getattr(cfg, "corp_poll_timeout_s", cfg.corp_poll_timeout_s)
            or cfg.corp_poll_timeout_s
        ),
        "corp_poll_interval_s": float(
            getattr(cfg, "corp_poll_interval_s", cfg.corp_poll_interval_s)
            or cfg.corp_poll_interval_s
        ),
    }


def _common_params(cfg, aux: bool) -> dict[str, Any]:
    return {
        "mode": getattr(cfg, "llm_mode", "") or "api",
        "ollama_model": _model_for(cfg, "ollama_model", "ollama_aux_model", aux),
        "ollama_base_url": getattr(cfg, "ollama_base_url", "") or "",
        "ollama_options": safe_load_json_dict(merged_ollama_options_json(cfg)),
        "api_kind": resolve_chat_provider(
            getattr(cfg, "api_kind", "") or "",
            getattr(cfg, "chat_provider", "") or "",
        ),
    }


PROVIDER_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        id=OPENAI_PROVIDER_ID,
        label="ИИ Соцблока",
        aliases=("openai", "compatible"),
        required_fields=(
            RequiredField("openai_base_url", "OpenAI base url"),
            RequiredField("openai_api_key", "OpenAI API key (OPENAI_API_KEY)"),
            RequiredField("openai_model", "OpenAI model"),
        ),
        missing_prefix="Для OpenAI-совместимого API заполните: ",
        secret_fields=("openai_api_key",),
        ui_kind=OPENAI_PROVIDER_ID,
        params=_openai_params,
    ),
    ProviderSpec(
        id=GIGACHAT_PROVIDER_ID,
        label="ГигаЧат",
        aliases=("giga",),
        required_fields=(
            RequiredField(
                "gigachat_credentials",
                "GigaChat credentials (GIGACHAT_CREDENTIALS)",
            ),
            RequiredField("gigachat_model", "GigaChat model"),
        ),
        missing_prefix="Для GigaChat заполните: ",
        secret_fields=("gigachat_credentials",),
        ui_kind=GIGACHAT_PROVIDER_ID,
        model_options=_GIGACHAT_MODEL_OPTIONS,
        params=_gigachat_params,
    ),
    ProviderSpec(
        id=CORP_API_KIND,
        label="МЭШ.ИИ.Хаб",
        aliases=("corporate_async", "async"),
        required_fields=(
            RequiredField("api_base_url", "API base url"),
            RequiredField("api_key", "API key"),
            RequiredField("api_model", "API model"),
            RequiredField("corp_provider", "Corp provider"),
        ),
        missing_prefix="Для LLM по API заполните: ",
        secret_fields=("api_key",),
        ui_kind=CORP_API_KIND,
        params=_corp_params,
    ),
)

PROVIDER_BY_ID: dict[str, ProviderSpec] = {spec.id: spec for spec in PROVIDER_SPECS}
CHAT_PROVIDER_OPTIONS: tuple[str, ...] = tuple(spec.id for spec in PROVIDER_SPECS)
CHAT_PROVIDER_LABELS: dict[str, str] = {spec.id: spec.label for spec in PROVIDER_SPECS}
API_KIND_OPTIONS: list[str] = list(CHAT_PROVIDER_OPTIONS)
SECRET_FIELDS: frozenset[str] = frozenset(
    field for spec in PROVIDER_SPECS for field in spec.secret_fields
)


def resolve_chat_provider(value: str | None, default: str | None = None) -> str:
    """Допустимый провайдер чата.

    Приоритет: явное значение → ``default`` из конфига → резервный вариант.
    """
    if value in CHAT_PROVIDER_OPTIONS:
        return value
    if default in CHAT_PROVIDER_OPTIONS:
        return default
    return FALLBACK_CHAT_PROVIDER


def resolve_provider_id(value: str | None) -> str | None:
    """Канонический ID провайдера по ID или алиасу (для build_provider)."""
    token = (value or "").strip().lower()
    if not token:
        return None
    for spec in PROVIDER_SPECS:
        if token == spec.id or token in spec.aliases:
            return spec.id
    return None


def get_provider_spec(provider_id: str) -> ProviderSpec | None:
    return PROVIDER_BY_ID.get(provider_id)


def missing_llm_fields_message(cfg) -> str:
    """Сообщение о незаполненных обязательных полях активного провайдера."""
    mode = (getattr(cfg, "llm_mode", "") or "").strip().lower()
    if mode != "api":
        return ""
    provider_id = resolve_chat_provider(
        (getattr(cfg, "api_kind", "") or "").strip().lower(),
        (getattr(cfg, "chat_provider", "") or "").strip().lower(),
    )
    spec = PROVIDER_BY_ID[provider_id]
    missing = [
        field.label
        for field in spec.required_fields
        if not str(getattr(cfg, field.name, "") or "").strip()
    ]
    if not missing:
        return ""
    return f"{spec.missing_prefix}{', '.join(missing)}."


def build_provider_params(cfg, *, aux: bool = False) -> dict[str, Any]:
    """Собирает kwargs для ``llm.build_provider`` из настроек всех провайдеров."""
    params = _common_params(cfg, aux)
    for spec in PROVIDER_SPECS:
        if spec.params is not None:
            params.update(spec.params(cfg, aux))
    return params
