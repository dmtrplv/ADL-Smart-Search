from __future__ import annotations

from typing import Optional

from .base import LLMError


def _shorten_text(s: str, limit: int = 1200) -> str:
    s = (s or "").strip()
    if len(s) <= limit:
        return s
    return s[:limit] + "…"


def _format_http_error_for_user(status_code: int, body_text: str = "") -> str:
    if status_code in (401,):
        return "401 Unauthorized: неверный ключ/авторизация для LLM API."
    if status_code in (403,):
        return "403 Forbidden: нет прав на доступ к модели/эндпоинту LLM API."
    if status_code in (404,):
        return "404 Not Found: неверный URL/эндпоинт LLM API."
    if status_code in (408,):
        return "408 Request Timeout: сервер не успел обработать запрос LLM API."
    if status_code in (413,):
        return "413 Payload Too Large: слишком большой контекст/запрос для LLM API."
    if status_code in (429,):
        return "429 Too Many Requests: лимит запросов/квота LLM API (rate limit)."
    if 500 <= status_code <= 599:
        return f"{status_code} Server Error: ошибка на стороне LLM API."
    detail = _jsonapi_error_detail(body_text)
    if status_code == 400 and detail:
        return f"HTTP 400: {detail}"
    hint = detail or _shorten_text(body_text, 300)
    return f"HTTP {status_code}: ошибка LLM API. {hint}".strip()


def _jsonapi_error_detail(body_text: str) -> str:
    """Достаёт человекочитаемый detail из JSON:API-ошибки."""
    import json

    try:
        data = json.loads(body_text or "")
    except Exception:
        return ""
    errors = data.get("errors") if isinstance(data, dict) else None
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        return str(errors[0].get("detail") or errors[0].get("title") or "").strip()
    return ""


def _sleep_backoff_s(attempt: int) -> float:
    # attempt: 0..N
    # 0.5, 1.0, 2.0 ...
    return min(6.0, 0.5 * (2**max(0, attempt)))


def _requests_post_with_retries(url: str, *, headers: dict, json: dict, timeout_s: int, max_retries: int):
    import time

    import requests

    last_exc: Optional[Exception] = None
    for attempt in range(max(0, int(max_retries)) + 1):
        try:
            r = requests.post(url, headers=headers, json=json, timeout=timeout_s)
            if r.status_code in (429,) or 500 <= r.status_code <= 599:
                if attempt < max_retries:
                    time.sleep(_sleep_backoff_s(attempt))
                    continue
            if r.status_code >= 400:
                raise LLMError(
                    f"{_format_http_error_for_user(r.status_code, r.text)} (POST {url})",
                    status_code=r.status_code,
                    error_type="http_error",
                    details=_shorten_text(r.text),
                )
            return r
        except LLMError:
            raise
        except requests.exceptions.SSLError as e:
            raise LLMError(
                "Ошибка SSL при подключении к LLM API (сертификат/прокси).",
                error_type="ssl_error",
                details=str(e),
            )
        except requests.exceptions.ProxyError as e:
            raise LLMError("Ошибка прокси при подключении к LLM API.", error_type="proxy_error", details=str(e))
        except requests.exceptions.Timeout as e:
            last_exc = e
            if attempt < max_retries:
                time.sleep(_sleep_backoff_s(attempt))
                continue
            raise LLMError("Таймаут при обращении к LLM API.", error_type="timeout", details=str(e))
        except requests.exceptions.RequestException as e:
            last_exc = e
            if attempt < max_retries:
                time.sleep(_sleep_backoff_s(attempt))
                continue
            raise LLMError("Сетевая ошибка при обращении к LLM API.", error_type="network_error", details=str(e))
    raise LLMError("Не удалось выполнить запрос к LLM API.", error_type="network_error", details=str(last_exc or ""))


def _requests_get_with_retries(url: str, *, headers: dict, timeout_s: int, max_retries: int):
    import time

    import requests

    last_exc: Optional[Exception] = None
    for attempt in range(max(0, int(max_retries)) + 1):
        try:
            r = requests.get(url, headers=headers, timeout=timeout_s)
            if r.status_code in (429,) or 500 <= r.status_code <= 599:
                if attempt < max_retries:
                    time.sleep(_sleep_backoff_s(attempt))
                    continue
            return r
        except requests.exceptions.SSLError as e:
            raise LLMError(
                "Ошибка SSL при подключении к LLM API (сертификат/прокси).",
                error_type="ssl_error",
                details=str(e),
            )
        except requests.exceptions.ProxyError as e:
            raise LLMError("Ошибка прокси при подключении к LLM API.", error_type="proxy_error", details=str(e))
        except requests.exceptions.Timeout as e:
            last_exc = e
            if attempt < max_retries:
                time.sleep(_sleep_backoff_s(attempt))
                continue
            raise LLMError("Таймаут при обращении к LLM API.", error_type="timeout", details=str(e))
        except requests.exceptions.RequestException as e:
            last_exc = e
            if attempt < max_retries:
                time.sleep(_sleep_backoff_s(attempt))
                continue
            raise LLMError("Сетевая ошибка при обращении к LLM API.", error_type="network_error", details=str(e))
    raise LLMError("Не удалось выполнить запрос к LLM API.", error_type="network_error", details=str(last_exc or ""))
