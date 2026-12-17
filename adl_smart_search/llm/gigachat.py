from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import LLMError, LLMProvider
from .http import _shorten_text

logger = logging.getLogger(__name__)


@dataclass
class GigaChatConfig:
    credentials: str
    model: str
    scope: str = "GIGACHAT_API_PERS"
    base_url: str = ""
    ca_bundle_file: str = ""
    verify_ssl_certs: bool = True
    timeout_s: float = 120.0
    temperature: float = 0.2
    max_tokens: int = 4096


def _default_gigachat_ca_bundle() -> str:
    """Ищет корневой сертификат Минцифры рядом с проектом/exe."""
    candidates = [
        Path.cwd() / "sertificates" / "Russian_Trusted_Root_CA.cer",
        Path(__file__).resolve().parents[2] / "sertificates" / "Russian_Trusted_Root_CA.cer",
        Path(sys.executable).resolve().parent / "sertificates" / "Russian_Trusted_Root_CA.cer",
    ]
    meipass = getattr(sys, "_MEIPASS", "")
    if meipass:
        candidates.append(Path(meipass) / "sertificates" / "Russian_Trusted_Root_CA.cer")
    for path in candidates:
        if path.is_file():
            return str(path)
    return ""


def _resolve_gigachat_ca_bundle(path: str) -> str:
    p = Path(path).expanduser()
    if p.is_file():
        return str(p)
    if not p.is_absolute():
        for base in (
            Path.cwd(),
            Path(__file__).resolve().parents[2],
            Path(sys.executable).resolve().parent,
        ):
            candidate = base / p
            if candidate.is_file():
                return str(candidate)
    return path


class GigaChatProvider(LLMProvider):
    def __init__(self, cfg: GigaChatConfig):
        self.cfg = cfg
        self._client = None

    def _client_or_create(self):
        if self._client is not None:
            return self._client
        from gigachat import GigaChat

        kwargs: dict[str, Any] = {
            "credentials": self.cfg.credentials,
            "scope": self.cfg.scope,
            "model": self.cfg.model,
            "timeout": float(self.cfg.timeout_s),
            "verify_ssl_certs": bool(self.cfg.verify_ssl_certs),
            "max_retries": 2,
            "retry_backoff_factor": 0.5,
        }
        if (self.cfg.base_url or "").strip():
            kwargs["base_url"] = self.cfg.base_url.strip()
        ca_bundle = (self.cfg.ca_bundle_file or "").strip() or _default_gigachat_ca_bundle()
        if ca_bundle:
            kwargs["ca_bundle_file"] = _resolve_gigachat_ca_bundle(ca_bundle)
        self._client = GigaChat(**kwargs)
        return self._client

    def chat(self, messages: list[dict[str, str]]) -> str:
        from gigachat.exceptions import (
            AuthenticationError,
            BadRequestError,
            ForbiddenError,
            GigaChatException,
            NotFoundError,
            RateLimitError,
            RequestEntityTooLargeError,
            ServerError,
            UnprocessableEntityError,
        )
        from gigachat.models import ChatCompletionRequest, ChatMessage, ChatModelOptions

        self.last_finish_reason = ""
        self.last_usage = {}
        request = ChatCompletionRequest(
            model=self.cfg.model,
            messages=[
                ChatMessage(role=str(m.get("role") or "user"), content=str(m.get("content") or ""))
                for m in (messages or [])
                if m.get("content")
            ],
            model_options=ChatModelOptions(
                temperature=float(self.cfg.temperature),
                max_tokens=int(self.cfg.max_tokens),
            ),
        )
        try:
            response = self._client_or_create().chat.create(request)
        except AuthenticationError as e:
            raise LLMError(
                "401: GigaChat не принял авторизационный ключ. Проверьте GIGACHAT_CREDENTIALS.",
                status_code=401,
                error_type="auth_error",
                details=_shorten_text(str(e)),
            ) from e
        except ForbiddenError as e:
            raise LLMError(
                "403: нет доступа к GigaChat. Проверьте scope (GIGACHAT_API_PERS/B2B/CORP) и модель.",
                status_code=403,
                error_type="forbidden",
                details=_shorten_text(str(e)),
            ) from e
        except RateLimitError as e:
            retry_after = getattr(e, "retry_after", None)
            hint = f" Повторите через {retry_after} с." if retry_after else ""
            raise LLMError(
                "429: превышен лимит запросов GigaChat." + hint,
                status_code=429,
                error_type="rate_limit",
                details=_shorten_text(str(e)),
            ) from e
        except RequestEntityTooLargeError as e:
            raise LLMError(
                "413: контекст слишком большой для GigaChat. Уменьшите число выбранных результатов.",
                status_code=413,
                error_type="too_large",
                details=_shorten_text(str(e)),
            ) from e
        except (BadRequestError, UnprocessableEntityError) as e:
            raise LLMError(
                f"400: GigaChat отклонил запрос. {_shorten_text(str(e), 400)}",
                status_code=400,
                error_type="bad_request",
                details=_shorten_text(str(e)),
            ) from e
        except NotFoundError as e:
            raise LLMError(
                "404: модель GigaChat не найдена. Проверьте GIGACHAT_MODEL.",
                status_code=404,
                error_type="not_found",
                details=_shorten_text(str(e)),
            ) from e
        except ServerError as e:
            raise LLMError(
                "5xx: ошибка на стороне GigaChat.",
                status_code=500,
                error_type="server_error",
                details=_shorten_text(str(e)),
            ) from e
        except GigaChatException as e:
            text = str(e)
            if "certificate" in text.lower() or "ssl" in text.lower():
                raise LLMError(
                    "Ошибка SSL при подключении к GigaChat. Укажите сертификат Минцифры "
                    "или включите отключение проверки SSL (только для отладки).",
                    error_type="ssl_error",
                    details=_shorten_text(text),
                ) from e
            raise LLMError(
                f"Ошибка GigaChat: {_shorten_text(text, 400)}",
                error_type="gigachat_error",
                details=_shorten_text(text),
            ) from e
        except Exception as e:
            text = str(e)
            if "certificate" in text.lower() or "ssl" in text.lower():
                raise LLMError(
                    "Ошибка SSL при подключении к GigaChat. Укажите сертификат Минцифры "
                    "или включите отключение проверки SSL (только для отладки).",
                    error_type="ssl_error",
                    details=_shorten_text(text),
                ) from e
            raise LLMError(
                f"Ошибка GigaChat: {_shorten_text(text, 400)}",
                error_type="gigachat_error",
                details=_shorten_text(text),
            ) from e

        parts: list[str] = []
        finish_reason = str(getattr(response, "finish_reason", "") or "")
        for message in getattr(response, "messages", None) or []:
            role = str(getattr(message, "role", "") or "")
            if role and role != "assistant":
                continue
            for part in getattr(message, "content", None) or []:
                text = getattr(part, "text", None)
                if text:
                    parts.append(str(text))
            if not finish_reason:
                finish_reason = str(getattr(message, "finish_reason", "") or "")
        self.last_finish_reason = finish_reason
        self._capture_usage(response)
        return "\n".join(p for p in parts if p).strip()

    def _capture_usage(self, response: Any) -> None:
        """Сохраняет статистику токенов: в UI видно, сколько стоил запрос."""
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        out: dict[str, int] = {}
        for src, dst in (
            ("input_tokens", "input_tokens"),
            ("output_tokens", "output_tokens"),
            ("total_tokens", "total_tokens"),
        ):
            value = getattr(usage, src, None)
            if isinstance(value, int):
                out[dst] = value
        details = getattr(usage, "input_tokens_details", None)
        cached = getattr(details, "cached_tokens", None) if details is not None else None
        if isinstance(cached, int):
            out["cached_tokens"] = cached
        if not out:
            return
        self.last_usage = out
        totals = dict(getattr(self, "usage_total", None) or {})
        for key, value in out.items():
            totals[key] = int(totals.get(key, 0)) + int(value)
        self.usage_total = totals
        logger.info(
            "GigaChat usage: input=%s output=%s cached=%s total=%s",
            out.get("input_tokens"),
            out.get("output_tokens"),
            out.get("cached_tokens"),
            out.get("total_tokens"),
        )
