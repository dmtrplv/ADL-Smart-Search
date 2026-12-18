"""LLM-провайдеры и обёртки вызова модели.

Публичный API сохранён прежним: код приложения и тесты по-прежнему
импортируют всё из ``adl_smart_search.llm``; реализации разнесены по
адаптерам провайдеров.
"""

from __future__ import annotations

from .base import (
    _MAX_ANSWER_CONTINUATIONS,
    _TRUNCATION_NOTE,
    _TRUNCATION_REASONS,
    LLMAssistantTurn,
    LLMError,
    LLMProvider,
    LLMToolCall,
    _find_finish_reason,
    _is_length_finish,
    _merge_answer_parts,
    chat_with_continuation,
)
from .build import build_provider
from .corp_async import (
    CorporateAsyncConfig,
    CorporateAsyncProvider,
    _corp_length_error_hint,
    _extract_corp_async_text,
    _extract_response_resource_id,
)
from .gigachat import (
    GigaChatConfig,
    GigaChatProvider,
    _default_gigachat_ca_bundle,
    _resolve_gigachat_ca_bundle,
)
from .http import (
    _format_http_error_for_user,
    _jsonapi_error_detail,
    _requests_get_with_retries,
    _requests_post_with_retries,
    _shorten_text,
    _sleep_backoff_s,
)
from .ollama import OllamaConfig, OllamaProvider
from .openai_compatible import OpenAICompatibleConfig, OpenAICompatibleProvider

__all__ = [
    "LLMAssistantTurn",
    "LLMError",
    "LLMProvider",
    "LLMToolCall",
    "_MAX_ANSWER_CONTINUATIONS",
    "_TRUNCATION_NOTE",
    "_TRUNCATION_REASONS",
    "_find_finish_reason",
    "_is_length_finish",
    "_merge_answer_parts",
    "chat_with_continuation",
    "build_provider",
    "CorporateAsyncConfig",
    "CorporateAsyncProvider",
    "_corp_length_error_hint",
    "_extract_corp_async_text",
    "_extract_response_resource_id",
    "GigaChatConfig",
    "GigaChatProvider",
    "_default_gigachat_ca_bundle",
    "_resolve_gigachat_ca_bundle",
    "_format_http_error_for_user",
    "_jsonapi_error_detail",
    "_requests_get_with_retries",
    "_requests_post_with_retries",
    "_shorten_text",
    "_sleep_backoff_s",
    "OllamaConfig",
    "OllamaProvider",
    "OpenAICompatibleConfig",
    "OpenAICompatibleProvider",
]
