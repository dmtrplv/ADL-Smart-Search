from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from .base import LLMError, LLMProvider, _find_finish_reason
from .http import (
    _format_http_error_for_user,
    _requests_get_with_retries,
    _requests_post_with_retries,
    _shorten_text,
)

logger = logging.getLogger(__name__)


@dataclass
class CorporateAsyncConfig:
    """
    Корпоративный async API:
      POST {base_url}   (пример: https://.../message/async/v1)
      GET  {base_url}/{id}

    Авторизация:
      X-Api-Key: <key>
      accept: application/vnd.api+json
      Content-Type: application/json
    """

    base_url: str
    api_key: str
    provider: str
    model: str
    model_kwargs_json: str = ""  # UI-friendly JSON text
    timeout_s: int = 120
    poll_interval_s: float = 1.0
    poll_timeout_s: int = 120
    max_retries: int = 2


class CorporateAsyncProvider(LLMProvider):
    def __init__(self, cfg: CorporateAsyncConfig):
        self.cfg = cfg

    def chat(self, messages: list[dict[str, str]]) -> str:
        import json
        import time
        import uuid

        base = (self.cfg.base_url or "").strip().rstrip("/")
        if not base:
            raise ValueError("Corporate async API требует base_url")
        if not (self.cfg.api_key or "").strip():
            raise ValueError("Corporate async API требует api_key (X-Api-Key)")

        self.last_finish_reason = ""

        model_kwargs: dict[str, Any] = {}
        if (self.cfg.model_kwargs_json or "").strip():
            try:
                model_kwargs = json.loads(self.cfg.model_kwargs_json)
                if not isinstance(model_kwargs, dict):
                    model_kwargs = {}
            except Exception as e:
                raise LLMError(
                    "Некорректный JSON в model_kwargs (ожидается объект).",
                    error_type="bad_model_kwargs",
                    details=str(e),
                )

        headers = {
            "accept": "application/vnd.api+json",
            "Content-Type": "application/json",
            "X-Api-Key": self.cfg.api_key,
        }
        post_url = base
        poll_interval = max(0.2, float(self.cfg.poll_interval_s or 1.0))
        poll_timeout = max(1, int(self.cfg.poll_timeout_s))
        # Если API принял запрос, но ресурс так и не появился (только 404),
        # имеет смысл один раз повторить запрос с новым id: у async API бывает
        # несколько реплик и результат может «потеряться» на одной из них.
        attempts = 2

        for attempt in range(attempts):
            req_id = str(uuid.uuid4())
            payload = {
                "data": {
                    "id": req_id,
                    "type": "message",
                    "attributes": {
                        "provider": self.cfg.provider,
                        "model": self.cfg.model,
                        "model_kwargs": model_kwargs,
                        "messages": messages,
                    },
                }
            }

            # 1) POST
            post_resp = _requests_post_with_retries(
                post_url,
                headers=headers,
                json=payload,
                timeout_s=self.cfg.timeout_s,
                max_retries=self.cfg.max_retries,
            )
            resource_id = _extract_response_resource_id(post_resp) or req_id
            logger.info(
                "corp_async POST: status=%s req_id=%s resource_id=%s attempt=%s",
                getattr(post_resp, "status_code", "?"),
                req_id,
                resource_id,
                attempt + 1,
            )

            # 2) Poll GET until ready/timeout
            get_url = f"{base}/{resource_id}"
            deadline = time.time() + poll_timeout
            started = time.time()
            last_body = ""
            last_status: int | None = None
            not_ready = 0
            seen_non_404 = False

            while time.time() < deadline:
                r = _requests_get_with_retries(
                    get_url,
                    headers={"accept": "application/vnd.api+json", "X-Api-Key": self.cfg.api_key},
                    timeout_s=self.cfg.timeout_s,
                    max_retries=self.cfg.max_retries,
                )
                last_body = r.text or ""
                last_status = r.status_code
                # Некоторые реализации async API возвращают 404 первые N секунд
                # после принятия POST (ресурс ещё не материализован).
                if r.status_code == 404:
                    not_ready += 1
                    time.sleep(poll_interval)
                    continue
                if not seen_non_404:
                    seen_non_404 = True
                    logger.info(
                        "corp_async GET: resource_id=%s status=%s after %.1fs",
                        resource_id,
                        r.status_code,
                        time.time() - started,
                    )
                if r.status_code >= 400:
                    hint = _corp_length_error_hint(r.text)
                    message = (
                        hint
                        if hint
                        else f"{_format_http_error_for_user(r.status_code, r.text)} (GET {get_url})"
                    )
                    raise LLMError(
                        message,
                        status_code=r.status_code,
                        error_type="http_error",
                        details=_shorten_text(r.text),
                    )
                try:
                    data = r.json()
                except Exception:
                    # иногда backend может отвечать не JSON при ошибках/прокси
                    raise LLMError(
                        "Не удалось распарсить ответ LLM API (ожидали JSON).",
                        error_type="bad_json",
                        details=_shorten_text(last_body),
                    )

                done, text = _extract_corp_async_text(data)
                if done:
                    # finish_reason может лежать в attributes, message или nested model_response.
                    if text and not text.startswith("Ошибка провайдера:"):
                        self.last_finish_reason = _find_finish_reason(data)
                    return (text or "").strip()

                time.sleep(poll_interval)

            elapsed = time.time() - started
            logger.warning(
                "corp_async polling timeout: resource_id=%s attempt=%s "
                "elapsed=%.1fs last_status=%s not_ready_404=%s",
                resource_id,
                attempt + 1,
                elapsed,
                last_status,
                not_ready,
            )
            if attempt + 1 < attempts and not seen_non_404:
                logger.warning(
                    "corp_async: resource stayed 404 for %.1fs, retrying with a new id",
                    elapsed,
                )
                time.sleep(poll_interval)
                continue

            if last_status == 404:
                message = (
                    "МЭШ.ИИ.Хаб не опубликовал результат за "
                    f"{poll_timeout} с (последний ответ 404). "
                    "Похоже на задержку или сбой на стороне API/модели."
                )
            else:
                message = "Истекло время ожидания результата LLM (async polling timeout)."
            raise LLMError(
                message,
                error_type="poll_timeout",
                details=_shorten_text(last_body),
            )


def _extract_response_resource_id(response) -> str:
    """``data.id`` из ответа POST на async endpoint (если API его вернул)."""
    try:
        data = response.json()
    except Exception:
        return ""
    if isinstance(data, dict):
        item = data.get("data")
        if isinstance(item, dict):
            return str(item.get("id") or "").strip()
    return ""


def _corp_length_error_hint(body_text: str) -> str:
    """Понятная подсказка, если провайдер вернул finish_reason=length."""
    import json

    try:
        data = json.loads(body_text or "")
    except Exception:
        return ""
    errors = data.get("errors") if isinstance(data, dict) else None
    if not isinstance(errors, list) or not errors or not isinstance(errors[0], dict):
        return ""
    meta = errors[0].get("meta")
    model_response = meta.get("model_response") if isinstance(meta, dict) else None
    choices = model_response.get("choices") if isinstance(model_response, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    choice = choices[0]
    if str(choice.get("finish_reason") or "").strip().lower() != "length":
        return ""
    message = choice.get("message")
    reasoning = ""
    content = ""
    if isinstance(message, dict):
        reasoning = str(message.get("reasoning") or "").strip()
        content = str(message.get("content") or "").strip()
    if reasoning and not content:
        return (
            "Модель израсходовала лимит токенов на reasoning и не выдала ответ. "
            "Отключите enable_thinking в corp_catalog.json или увеличьте max_tokens."
        )
    return (
        "Модель оборвала ответ по лимиту токенов (finish_reason=length). "
        "Увеличьте max_tokens в corp_catalog.json."
    )


def _extract_corp_async_text(resp_json: dict) -> tuple[bool, str]:
    """
    Возвращает (done, text).
    Поддерживает несколько возможных форматов результата.
    """
    # Ожидаем JSON:API style: {"data": {"attributes": ...}}
    data = resp_json.get("data") if isinstance(resp_json, dict) else None
    attrs = (data or {}).get("attributes") if isinstance(data, dict) else None
    if not isinstance(attrs, dict):
        # возможно прямой формат
        attrs = resp_json if isinstance(resp_json, dict) else {}

    # 1) Статус/готовность (может лежать и в attributes, и в data)
    data_status = data if isinstance(data, dict) else {}
    status = str(
        attrs.get("status")
        or attrs.get("state")
        or data_status.get("status")
        or data_status.get("state")
        or ""
    ).lower()
    done = status in (
        "done",
        "completed",
        "complete",
        "success",
        "succeeded",
        "ready",
        "finished",
        "ok",
    )

    # 2) Пытаемся извлечь текст
    # возможные поля: "content", "message", "output_text", "result", "response"
    text = ""
    if isinstance(attrs.get("content"), str):
        text = attrs.get("content") or ""
    elif isinstance(attrs.get("message"), dict) and isinstance(attrs.get("message", {}).get("content"), str):
        # формат из примера Mesh AI: attributes.message.content
        text = attrs.get("message", {}).get("content") or ""
    elif isinstance(attrs.get("output_text"), str):
        text = attrs.get("output_text") or ""
    elif isinstance(attrs.get("result"), str):
        text = attrs.get("result") or ""
    elif isinstance(attrs.get("response"), str):
        text = attrs.get("response") or ""
    else:
        # иногда возвращают массив сообщений
        msgs = attrs.get("messages") or attrs.get("output") or attrs.get("choices")
        if isinstance(msgs, list) and msgs:
            # берем последний content, который строка
            for item in reversed(msgs):
                if isinstance(item, dict):
                    c = item.get("content")
                    if isinstance(c, str) and c.strip():
                        text = c
                        break
                    m = item.get("message")
                    if isinstance(m, dict) and isinstance(m.get("content"), str):
                        text = m.get("content") or ""
                        break

    # 3) Если явно есть ошибка
    err = attrs.get("error") or attrs.get("errors")
    if err:
        return True, f"Ошибка провайдера: {_shorten_text(str(err), 800)}"

    # 4) Если статус не пришёл, но текст уже есть — считаем готовым.
    if text and not status:
        return True, text
    if done and text:
        return True, text
    return False, ""
