"""LLM-настройки в UI: каталог моделей, кэш провайдеров, дефолты сессии."""

import json
import os

import streamlit as st

from adl_smart_search import llm_providers
from adl_smart_search.config import (
    DEFAULT_CORP_CATALOG_PATH,
    LEGACY_CORP_CATALOG_PATH,
)
from adl_smart_search.corp_catalog import (
    corp_catalog_by_name,
    resolve_corp_catalog_from_paths,
)
from adl_smart_search.embedder import get_default_embedder
from adl_smart_search.llm import build_provider
from adl_smart_search.llm_settings import build_llm_session_defaults

# Реестр провайдеров живёт в adl_smart_search.llm_providers; здесь — реэкспорт
# и UI-обёртки, чтобы существующие импорты продолжали работать.
API_KIND_OPTIONS = llm_providers.API_KIND_OPTIONS
CHAT_PROVIDER_OPTIONS = llm_providers.CHAT_PROVIDER_OPTIONS
CHAT_PROVIDER_LABELS = llm_providers.CHAT_PROVIDER_LABELS
CORP_API_KIND = llm_providers.CORP_API_KIND
# Провайдеры, доступные для выбора в чате обычного режима. МЭШ.ИИ.Хаб пока
# оставлен в коде и dev-настройках, но в пользовательской радиокнопке скрыт.
CHAT_PROVIDER_UI_OPTIONS = tuple(
    kind for kind in CHAT_PROVIDER_OPTIONS if kind != CORP_API_KIND
)
FALLBACK_CHAT_PROVIDER = llm_providers.FALLBACK_CHAT_PROVIDER
GIGACHAT_MODEL_OPTIONS = llm_providers.GIGACHAT_MODEL_OPTIONS
resolve_chat_provider = llm_providers.resolve_chat_provider
missing_llm_fields_message = llm_providers.missing_llm_fields_message
safe_load_json_dict = llm_providers.safe_load_json_dict
merged_ollama_options_json = llm_providers.merged_ollama_options_json
merged_corp_model_kwargs_json = llm_providers.merged_corp_model_kwargs_json
merged_corp_aux_model_kwargs_json = llm_providers.merged_corp_aux_model_kwargs_json


def resolve_ui_chat_provider(value: str | None, default: str | None = None) -> str:
    """Провайдер для радиокнопки чата обычного режима (без скрытых из UI)."""
    if value in CHAT_PROVIDER_UI_OPTIONS:
        return value
    if default in CHAT_PROVIDER_UI_OPTIONS:
        return default
    return CHAT_PROVIDER_UI_OPTIONS[0]


def selected_chat_provider(cfg=None) -> str:
    """Провайдер, выбранный радиокнопкой в чате.

    Выбор живёт в session_state и не меняет значение по умолчанию из
    ``config/llm.json`` (``chat_provider``). Если Streamlit вычистил состояние
    виджета (радио не отрисовалось в прогоне), восстанавливаем последний выбор.
    """
    saved = st.session_state.get("chat_provider_saved")
    choice = st.session_state.get("chat_provider_choice")
    default = getattr(cfg, "chat_provider", "") if cfg is not None else ""
    return resolve_chat_provider(choice or saved, default)


def selected_ui_chat_provider(cfg=None) -> str:
    """Провайдер обычного чата с учётом того, что часть провайдеров скрыта в UI."""
    saved = st.session_state.get("chat_provider_saved")
    choice = st.session_state.get("chat_provider_choice")
    default = getattr(cfg, "chat_provider", "") if cfg is not None else ""
    return resolve_ui_chat_provider(choice or saved, default)


def load_ui_catalog(cfg) -> list[dict]:
    """Каталог для UI: env/файл → config/corp_catalog.json → data/ → legacy."""
    configured = getattr(cfg, "corp_catalog_path", "") or ""
    config_dir = getattr(cfg, "config_dir", "") or "./config"
    index_dir = getattr(cfg, "index_dir", "") or "./data"
    return resolve_corp_catalog_from_paths(
        configured,
        os.path.join(config_dir, "corp_catalog.json"),
        os.path.join(index_dir, "corp_catalog.json"),
        DEFAULT_CORP_CATALOG_PATH,
        LEGACY_CORP_CATALOG_PATH,
    )


def apply_corp_catalog_selection(catalog: list[dict]):
    """
    on_change callback: при выборе модели из каталога подставляем provider/model/model_kwargs/context_window.
    """
    name = (st.session_state.get("corp_model_name") or "").strip()
    if not name or name == "(вручную)":
        return
    item = corp_catalog_by_name(catalog).get(name)
    if not item:
        return
    new_provider = (item.get("provider") or "").strip()
    st.session_state["corp_provider"] = new_provider
    st.session_state["api_model"] = item.get("model", "") or ""
    kwargs = item.get("model_kwargs", {}) or {}
    st.session_state["corp_model_kwargs_json"] = json.dumps(kwargs, ensure_ascii=False)
    context_window = item.get("context_window")
    if isinstance(context_window, (int, float)) and context_window > 0:
        st.session_state["corp_context_window"] = int(context_window)


def apply_corp_aux_catalog_selection(catalog: list[dict]):
    """on_change: модель для перевода/расширения из каталога.

    Внутри corp_async можно смешивать aiedu-v2 и mosgpt: провайдер
    подставляется из выбранной модели автоматически.
    """
    name = (st.session_state.get("corp_aux_model_name") or "").strip()
    if not name or name == "(вручную)":
        st.session_state["corp_aux_provider"] = ""
        st.session_state.pop("corp_aux_model_warning", None)
        return
    item = corp_catalog_by_name(catalog).get(name)
    if not item:
        return
    st.session_state["corp_aux_provider"] = (item.get("provider") or "").strip()
    st.session_state["api_aux_model"] = item.get("model", "") or ""
    st.session_state["corp_aux_model_kwargs_json"] = json.dumps(
        item.get("model_kwargs", {}) or {}, ensure_ascii=False
    )
    st.session_state.pop("corp_aux_model_warning", None)


@st.cache_resource
def get_embedder(model_name: str):
    return get_default_embedder(model_name=model_name)


def _provider_params(cfg, *, aux: bool) -> dict:
    """Параметры build_provider из реестра провайдеров."""
    return llm_providers.build_provider_params(cfg, aux=aux)


@st.cache_resource
def get_llm_provider_cached(role: str, params_json: str):
    """Кэш провайдеров: role разделяет основную и вспомогательную модели.

    Разные экземпляры важны не только для модели, но и для статистики:
    ``usage_total``/``last_finish_reason`` перевода и расширения не должны
    смешиваться со статистикой ответа.
    """
    return build_provider(**json.loads(params_json))


def _get_provider(cfg, *, role: str, aux: bool):
    params = _provider_params(cfg, aux=aux)
    return get_llm_provider_cached(
        role,
        json.dumps(params, sort_keys=True, ensure_ascii=False),
    )


def get_llm_provider(cfg):
    """Провайдер для ответов ИИ."""
    return _get_provider(cfg, role="answer", aux=False)


def get_aux_llm_provider(cfg):
    """Провайдер для перевода запроса и предложения расширений."""
    return _get_provider(cfg, role="aux", aux=True)


def init_llm_session_defaults(cfg, persisted: dict | None = None) -> None:
    """
    UI state: фиксируем значения LLM-настроек в session_state,
    чтобы они не сбрасывались при переключении режимов.

    ``persisted`` — данные из data/llm.json: ими заполняются поля, которых нет в cfg
    (выбранная модель каталога и размер контекста).
    """
    persisted = persisted or {}
    default_provider = resolve_chat_provider(
        getattr(cfg, "chat_provider", "") or ""
    )
    llm_defaults = build_llm_session_defaults(cfg, persisted)
    for k, v in llm_defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    # Защита от битых/старых значений в session_state или llm.json.
    if st.session_state.get("llm_mode") not in ("ollama", "api"):
        st.session_state["llm_mode"] = "api"
    if st.session_state.get("chat_provider") not in CHAT_PROVIDER_OPTIONS:
        st.session_state["chat_provider"] = default_provider
    if st.session_state.get("api_kind") not in API_KIND_OPTIONS:
        st.session_state["api_kind"] = default_provider
    # Радио могло не отрисоваться в прошлом прогоне — Streamlit удаляет состояние
    # такого виджета. Возвращаем последний явный выбор, а не значение из конфига.
    saved = st.session_state.get("chat_provider_saved")
    if saved not in CHAT_PROVIDER_OPTIONS:
        saved = default_provider
        st.session_state["chat_provider_saved"] = saved
    if st.session_state.get("chat_provider_choice") not in CHAT_PROVIDER_OPTIONS:
        st.session_state["chat_provider_choice"] = saved
