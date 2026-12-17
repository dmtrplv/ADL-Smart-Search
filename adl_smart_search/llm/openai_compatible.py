from __future__ import annotations

import logging
from dataclasses import dataclass

from .base import LLMError, LLMProvider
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
    def __init__(self, cfg: OpenAICompatibleConfig):
        self.cfg = cfg

    def chat(self, messages: list[dict[str, str]]) -> str:
        import requests

        self.last_finish_reason = ""
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": 0.2,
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
            data = r.json()
            try:
                choice = data["choices"][0]
                self.last_finish_reason = str(choice.get("finish_reason") or "")
                return (choice["message"]["content"] or "").strip()
            except Exception:
                logger.warning(
                    "OpenAICompatibleProvider: response missing choices[0].message.content: %s",
                    _shorten_text(r.text),
                )
                return ""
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
