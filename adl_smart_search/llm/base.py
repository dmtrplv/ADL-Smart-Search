from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from ..prompts import PromptConfigError

logger = logging.getLogger(__name__)


@dataclass
class LLMToolCall:
    """Запрос модели на вызов инструмента в нейтральном формате."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    arguments_error: str = ""
    raw_arguments: str = ""


@dataclass
class LLMAssistantTurn:
    """Ответ модели в режиме инструментов: текст и/или вызовы инструментов."""

    content: str = ""
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    finish_reason: str = ""


class LLMProvider:
    # True у провайдеров с нативным OpenAI-подобным tool calling.
    supports_native_tools: bool = False
    # Заполняется провайдером: "stop" | "length" | ... (если API это сообщает).
    last_finish_reason: str = ""
    # Статистика токенов последнего запроса (если провайдер её отдаёт).
    # Например: {"input_tokens": 1234, "output_tokens": 456, "cached_tokens": 0}.
    last_usage: dict[str, int] = {}
    # Сумма по всем вызовам внутри одного ответа (автопродолжение может вызвать
    # модель несколько раз). Сбрасывается в chat_with_continuation.
    usage_total: dict[str, int] = {}

    def chat(self, messages: list[dict[str, Any]]) -> str:
        """
        messages: [{"role": "system"|"user"|"assistant", "content": "..."}]
        """
        raise NotImplementedError

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        tool_choice: str | None = "auto",
    ) -> LLMAssistantTurn:
        """Один шаг модели с доступными инструментами (нативный tool calling).

        Провайдеры без поддержки инструментов не переопределяют метод:
        агентский цикл использует для них JSON-протокол через ``chat()``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} не поддерживает нативный вызов инструментов"
        )

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages)


class LLMError(RuntimeError):
    """
    Ошибка вызова LLM, пригодная для показа пользователю в UI.
    Не должна содержать секретов (ключи, токены).
    """

    def __init__(
        self,
        user_message: str,
        *,
        status_code: Optional[int] = None,
        error_type: str = "llm_error",
        details: str = "",
    ):
        super().__init__(user_message)
        self.user_message = user_message
        self.status_code = status_code
        self.error_type = error_type
        self.details = details


# Сколько раз пробуем дописать ответ, если модель упёрлась в лимит токенов.
_MAX_ANSWER_CONTINUATIONS = 2
_TRUNCATION_NOTE = (
    "\n\n_… Ответ оборван лимитом модели. "
    "Если это повторяется, увеличьте лимит ответа (max_tokens / num_predict) в настройках LLM._"
)
_TRUNCATION_REASONS = {"length", "max_tokens", "max_output_tokens", "token_limit", "token-limit"}


def _is_length_finish(reason: Any) -> bool:
    return str(reason or "").strip().lower() in _TRUNCATION_REASONS


def _find_finish_reason(payload: Any, depth: int = 0) -> str:
    """Ищет finish_reason/truncated в ответе любого формата (recursive, с ограничением глубины)."""
    if depth > 6:
        return ""
    if isinstance(payload, dict):
        for key in ("finish_reason", "stop_reason", "done_reason"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        if payload.get("truncated") is True or payload.get("incomplete") is True:
            return "length"
        for value in payload.values():
            found = _find_finish_reason(value, depth + 1)
            if found:
                return found
    elif isinstance(payload, list):
        for item in payload:
            found = _find_finish_reason(item, depth + 1)
            if found:
                return found
    return ""


def _merge_answer_parts(parts: list[str]) -> str:
    """Склеивает части ответа, убирая возможный повтор на стыке (модель начала с уже сказанного)."""
    out = ""
    for raw in parts:
        part = (raw or "").strip()
        if not part:
            continue
        if not out:
            out = part
            continue
        overlap = 0
        max_overlap = min(len(out), len(part), 300)
        for size in range(max_overlap, 0, -1):
            if out.endswith(part[:size]):
                overlap = size
                break
        rest = part[overlap:].lstrip()
        if rest:
            out = out + ("" if overlap else "\n") + rest
    return out


def chat_with_continuation(
    provider: LLMProvider,
    messages: list[dict[str, str]],
    *,
    max_continuations: int = _MAX_ANSWER_CONTINUATIONS,
    continuation_prompt: str = "",
) -> str:
    """Вызывает LLM и дописывает ответ, если провайдер сообщил об обрыве по лимиту токенов.

    Провайдер должен выставлять ``last_finish_reason``. Ограничение в 2 продолжения
    защищает от бесконечного цикла и лишних расходов. Текст автопродолжения
    берётся из ``config/prompts.json`` и передаётся вызывающим кодом.
    """
    convo = list(messages)
    parts: list[str] = []
    truncated = False
    attempts = max(0, int(max_continuations)) + 1
    # Новый ответ — новая статистика (автопродолжение суммирует вызовы).
    try:
        provider.usage_total = {}
    except Exception:
        pass
    for attempt in range(attempts):
        try:
            text = provider.chat(convo) or ""
        except Exception as e:
            # Первый вызов должен пробросить ошибку как раньше. Если уже есть
            # частичный ответ, лучше показать его с пометкой, чем потерять.
            if not parts:
                raise
            logger.warning("chat_with_continuation: continuation failed: %s", e)
            truncated = True
            break
        parts.append(text)
        truncated = _is_length_finish(getattr(provider, "last_finish_reason", ""))
        if not truncated or attempt == attempts - 1:
            break
        partial = _merge_answer_parts(parts)
        if not partial:
            break
        prompt = (continuation_prompt or "").strip()
        if not prompt:
            raise PromptConfigError(
                "Не задан промпт автопродолжения ответа: "
                "проверьте ключ continuation_prompt в config/prompts.json."
            )
        convo = convo + [
            {"role": "assistant", "content": partial},
            {"role": "user", "content": prompt},
        ]
    answer = _merge_answer_parts(parts)
    if truncated:
        answer = (answer + _TRUNCATION_NOTE).strip() if answer else _TRUNCATION_NOTE.strip()
    return answer
