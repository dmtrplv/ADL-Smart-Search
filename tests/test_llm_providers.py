from adl_smart_search import llm_providers
from adl_smart_search.config import AppConfig


def _cfg(**overrides) -> AppConfig:
    cfg = AppConfig(adl_dir=".")
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_registry_defines_provider_order_labels_and_fallback():
    assert llm_providers.CHAT_PROVIDER_OPTIONS == (
        "openai_compatible",
        "gigachat",
        "corp_async",
    )
    assert llm_providers.CHAT_PROVIDER_LABELS == {
        "openai_compatible": "ИИ Соцблока",
        "gigachat": "ГигаЧат",
        "corp_async": "МЭШ.ИИ.Хаб",
    }
    assert llm_providers.FALLBACK_CHAT_PROVIDER == "openai_compatible"
    assert [spec.id for spec in llm_providers.PROVIDER_SPECS] == list(
        llm_providers.CHAT_PROVIDER_OPTIONS
    )


def test_secret_fields_are_derived_from_registry():
    assert llm_providers.SECRET_FIELDS == frozenset(
        {"openai_api_key", "gigachat_credentials", "api_key"}
    )


def test_resolve_provider_id_accepts_canonical_ids_and_aliases():
    assert llm_providers.resolve_provider_id("openai") == "openai_compatible"
    assert llm_providers.resolve_provider_id("compatible") == "openai_compatible"
    assert llm_providers.resolve_provider_id(" GIGA ") == "gigachat"
    assert llm_providers.resolve_provider_id("corporate_async") == "corp_async"
    assert llm_providers.resolve_provider_id("async") == "corp_async"
    assert llm_providers.resolve_provider_id("unknown") is None
    assert llm_providers.resolve_provider_id("") is None


def test_missing_llm_fields_message_uses_registry_per_provider():
    cfg = _cfg(
        api_kind="openai_compatible",
        chat_provider="openai_compatible",
        openai_base_url="https://example.test/v1",
    )
    assert llm_providers.missing_llm_fields_message(cfg) == (
        "Для OpenAI-совместимого API заполните: "
        "OpenAI API key (OPENAI_API_KEY), OpenAI model."
    )

    cfg = _cfg(api_kind="gigachat", chat_provider="gigachat", gigachat_model="GigaChat-2")
    assert llm_providers.missing_llm_fields_message(cfg) == (
        "Для GigaChat заполните: GigaChat credentials (GIGACHAT_CREDENTIALS)."
    )

    cfg = _cfg(api_kind="corp_async", chat_provider="corp_async", api_base_url="https://x")
    assert llm_providers.missing_llm_fields_message(cfg) == (
        "Для LLM по API заполните: API key, API model, Corp provider."
    )

    cfg = _cfg(
        api_kind="openai_compatible",
        openai_base_url="https://x",
        openai_api_key="key",
        openai_model="model",
    )
    assert llm_providers.missing_llm_fields_message(cfg) == ""

    cfg = _cfg(llm_mode="ollama")
    assert llm_providers.missing_llm_fields_message(cfg) == ""


def test_build_provider_params_collects_every_provider_group():
    cfg = _cfg(
        llm_mode="api",
        api_kind="gigachat",
        chat_provider="gigachat",
        openai_base_url="https://openai.example/v1",
        openai_api_key="openai-key",
        openai_model="openai-model",
        api_base_url="https://mesh.example/async",
        api_key="mesh-key",
        api_model="mesh-model",
        corp_provider="aiedu-v2",
        gigachat_credentials="gc-key",
        gigachat_model="GigaChat-2",
    )

    params = llm_providers.build_provider_params(cfg, aux=False)

    assert params["api_kind"] == "gigachat"
    assert params["openai_base_url"] == "https://openai.example/v1"
    assert params["openai_api_key"] == "openai-key"
    assert params["openai_model"] == "openai-model"
    assert params["api_base_url"] == "https://mesh.example/async"
    assert params["api_key"] == "mesh-key"
    assert params["api_model"] == "mesh-model"
    assert params["corp_provider"] == "aiedu-v2"
    assert params["gigachat_credentials"] == "gc-key"
    assert params["gigachat_model"] == "GigaChat-2"
