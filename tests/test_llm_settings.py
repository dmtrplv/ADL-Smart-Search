from dataclasses import fields

from adl_smart_search import llm_settings
from adl_smart_search.config import AppConfig
from adl_smart_search.ui.settings import LLM_SETTINGS_TYPES, LLM_UI_DEFAULTS
from adl_smart_search.ui.sidebar import SidebarState, _state_from_config

_NON_LLM_SIDEBAR_FIELDS = {
    "adl_dir",
    "index_dir",
    "ckm_adl_dir",
    "auto_strictness",
    "keyword_bonus",
    "phrase_bonus",
    "misuse_penalty",
    "weak_match_penalty",
    "enable_misuse_penalty",
    "enable_weak_match_penalty",
    "max_results",
    "sim_floor",
    "sim_floor_pure",
}
# Эти session-ключи не входят в SidebarState: UI-каталог, временные
# переключатели радиокнопки провайдера и параметры Ollama, которые
# читаются/применяются напрямую через session_state в sidebar.py.
_NOT_IN_SIDEBAR_STATE = {
    "chat_provider_saved",
    "chat_provider_choice",
    "corp_model_name",
    "corp_aux_model_name",
    "corp_context_window",
    "ollama_use_temperature",
    "ollama_temperature",
    "ollama_use_top_p",
    "ollama_top_p",
    "ollama_use_repeat_penalty",
    "ollama_repeat_penalty",
    "ollama_use_num_predict",
    "ollama_num_predict",
}


def test_persisted_and_ui_settings_exist_on_app_config():
    cfg = AppConfig(adl_dir=".")
    for key in LLM_SETTINGS_TYPES:
        assert hasattr(cfg, key), key
    for key in LLM_UI_DEFAULTS:
        assert not hasattr(cfg, key), key
        assert key not in LLM_SETTINGS_TYPES


def test_build_llm_session_defaults_keeps_defaults_and_ui_state():
    cfg = AppConfig(adl_dir=".")
    cfg.api_key = "corp-key"
    cfg.gigachat_scope = ""
    cfg.ollama_model = ""

    defaults = llm_settings.build_llm_session_defaults(
        cfg, {"corp_model_name": "catalog", "corp_context_window": "16384"}
    )

    assert defaults["llm_mode"] == "api"
    assert defaults["api_kind"] == "openai_compatible"
    assert defaults["chat_provider"] == "openai_compatible"
    assert defaults["chat_provider_saved"] == "openai_compatible"
    assert defaults["chat_provider_choice"] == "openai_compatible"
    assert defaults["api_key"] == "corp-key"
    assert defaults["gigachat_scope"] == "GIGACHAT_API_PERS"
    assert defaults["ollama_model"] == ""
    assert defaults["corp_model_kwargs_json"] == "{}"
    assert defaults["corp_model_name"] == "catalog"
    assert defaults["corp_aux_model_name"] == "(вручную)"
    assert defaults["corp_context_window"] == 16384
    assert "context_tokens_archetypes" not in defaults
    assert "context_tokens_fields" not in defaults
    assert isinstance(defaults["corp_poll_timeout_s"], int)
    assert isinstance(defaults["corp_poll_interval_s"], float)


def test_build_llm_session_defaults_resolves_default_provider():
    cfg = AppConfig(adl_dir=".", chat_provider="corp_async")

    defaults = llm_settings.build_llm_session_defaults(cfg)

    assert defaults["api_kind"] == "corp_async"
    assert defaults["chat_provider"] == "corp_async"
    assert defaults["chat_provider_saved"] == "corp_async"
    assert defaults["chat_provider_choice"] == "corp_async"


def test_sidebar_state_llm_fields_match_registry():
    expected = {
        spec.key
        for spec in llm_settings.LLM_SETTINGS
        if spec.session and spec.key not in _NOT_IN_SIDEBAR_STATE
    }
    actual = {field.name for field in fields(SidebarState)} - _NON_LLM_SIDEBAR_FIELDS

    assert actual == expected


def test_state_from_config_fills_sidebar_llm_fields():
    cfg = AppConfig(adl_dir=".")
    cfg.corp_temperature = 0.7
    cfg.corp_use_top_p = True

    state = _state_from_config(cfg, {})

    assert state.corp_temperature == 0.7
    assert state.corp_use_top_p is True
