from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from .base import LLMAssistantTurn, LLMError, LLMProvider, LLMToolCall
from .http import _format_http_error_for_user, _shorten_text

logger = logging.getLogger(__name__)


@dataclass
class OpenAICompatibleConfig:
    """
    Универсальный провайдер под корпоративный API в стиле OpenAI:
    POST {base_url}/chat/completions
    """

    base_url: str
    api_key: str
    model: str
    timeout_s: int = 120


class OpenAICompatibleProvider(LLMProvider):
    supports_native_tools = True

    def __init__(self, cfg: OpenAICompatibleConfig):
        self.cfg = cfg

    def _chat_completion(self, payload: dict[str, Any]) -> dict:
        import requests

        self.last_finish_reason = ""
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=self.cfg.timeout_s)
            if r.status_code >= 400:
                raise LLMError(
                    _format_http_error_for_user(r.status_code, r.text),
                    status_code=r.status_code,
                    error_type="http_error",
                    details=_shorten_text(r.text),
                )
            return r.json()
        except LLMError:
            raise
        except requests.exceptions.SSLError as e:
            raise LLMError(
                "Ошибка SSL при подключении к LLM API (сертификат/прокси).",
                error_type="ssl_error",
                details=str(e),
            )
        except requests.exceptions.ProxyError as e:
            raise LLMError(
                "Ошибка прокси при подключении к LLM API.",
                error_type="proxy_error",
                details=str(e),
            )
        except requests.exceptions.ConnectTimeout as e:
            raise LLMError(
                "Таймаут соединения с LLM API.",
                error_type="connect_timeout",
                details=str(e),
            )
        except requests.exceptions.ReadTimeout as e:
            raise LLMError(
                "Таймаут ожидания ответа от LLM API.",
                error_type="read_timeout",
                details=str(e),
            )
        except requests.exceptions.Timeout as e:
            raise LLMError(
                "Таймаут при обращении к LLM API.",
                error_type="timeout",
                details=str(e),
            )
        except requests.exceptions.RequestException as e:
            raise LLMError(
                "Сетевая ошибка при обращении к LLM API.",
                error_type="network_error",
                details=str(e),
            )

    def chat(self, messages: list[dict[str, Any]]) -> str:
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": 0.2,
        }
        data = self._chat_completion(payload)
        try:
            choice = data["choices"][0]
            self.last_finish_reason = str(choice.get("finish_reason") or "")
            return (choice["message"]["content"] or "").strip()
        except Exception:
            logger.warning(
                "OpenAICompatibleProvider: response missing choices[0].message.content",
            )
            return ""

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        tool_choice: str | None = "auto",
    ) -> LLMAssistantTurn:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": 0.2,
        }
        if tools:
            payload["tools"] = tools
            if tool_choice:
                payload["tool_choice"] = tool_choice
        data = self._chat_completion(payload)
        try:
            choice = data["choices"][0]
            self.last_finish_reason = str(choice.get("finish_reason") or "")
            message = choice.get("message") or {}
        except Exception:
            logger.warning(
                "OpenAICompatibleProvider: response missing choices[0].message",
            )
            return LLMAssistantTurn(finish_reason=self.last_finish_reason)

        content = str(message.get("content") or "").strip()
        calls: list[LLMToolCall] = []
        raw_calls = message.get("tool_calls") or []
        if isinstance(raw_calls, list):
            for i, raw in enumerate(raw_calls):
                if not isinstance(raw, dict):
                    continue
                fn = raw.get("function") or {}
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                raw_args = fn.get("arguments")
                args: dict[str, Any] = {}
                args_error = ""
                raw_args_text = ""
                if isinstance(raw_args, dict):
                    args = dict(raw_args)
                    raw_args_text = json.dumps(args, ensure_ascii=False)
                elif isinstance(raw_args, str):
                    raw_args_text = raw_args
                    if raw_args.strip():
                        try:
                            parsed = json.loads(raw_args)
                        except Exception as e:
                            args_error = f"некорректный JSON аргументов: {e}"
                        else:
                            if isinstance(parsed, dict):
                                args = parsed
                            else:
                                args_error = "аргументы должны быть JSON-объектом"
                elif raw_args is not None:
                    raw_args_text = str(raw_args)
                    args_error = "аргументы должны быть JSON-объектом или строкой"
                calls.append(
                    LLMToolCall(
                        id=str(raw.get("id") or f"call_{i}"),
                        name=name,
                        arguments=args,
                        arguments_error=args_error,
                        raw_arguments=raw_args_text,
                    )
                )
        return LLMAssistantTurn(
            content=content,
            tool_calls=calls,
            finish_reason=self.last_finish_reason,
        )
