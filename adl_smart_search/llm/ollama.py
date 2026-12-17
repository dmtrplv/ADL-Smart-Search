from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from .base import LLMProvider

logger = logging.getLogger(__name__)


@dataclass
class OllamaConfig:
    model: str
    base_url: str = ""  # e.g. http://127.0.0.1:11434 or http://LAN_IP:11434
    options: Optional[dict[str, Any]] = None


class OllamaProvider(LLMProvider):
    def __init__(self, cfg: OllamaConfig):
        self.cfg = cfg

    def _client(self):
        import ollama

        if self.cfg.base_url:
            return ollama.Client(host=self.cfg.base_url)
        return ollama.Client()

    def chat(self, messages: list[dict[str, str]]) -> str:
        default_opts: dict[str, Any] = {
            "temperature": 0.2,
            "top_p": 0.9,
            "repeat_penalty": 1.15,
            # num_predict не ограничиваем: 900 токенов обрезали длинные ответы.
            # Лимит добавляется, только если пользователь включил его в настройках.
        }
        opts = dict(default_opts)
        if isinstance(self.cfg.options, dict):
            # подмешиваем только валидные значения (None игнорируем)
            for k, v in self.cfg.options.items():
                if v is None:
                    continue
                opts[k] = v

        self.last_finish_reason = ""
        client = self._client()
        resp = client.chat(
            model=self.cfg.model,
            messages=messages,
            # Настройки против "зацикливания" и мусорного вывода на малых моделях.
            options=opts,
        )
        try:
            if isinstance(resp, dict):
                reason = resp.get("done_reason") or resp.get("finish_reason") or ""
            else:
                reason = getattr(resp, "done_reason", "") or getattr(resp, "finish_reason", "")
            self.last_finish_reason = str(reason or "")
            return resp["message"]["content"] or ""
        except Exception:
            # фоллбек на старый формат
            # Склеим историю в один prompt (на случай старого интерфейса).
            logger.debug("OllamaProvider: chat response without 'message.content', fallback to generate")
            joined = "\n\n".join(
                [
                    f"{m.get('role','')}: {m.get('content','')}".strip()
                    for m in (messages or [])
                    if m.get("content")
                ]
            )
            resp2 = client.generate(model=self.cfg.model, prompt=joined)
            return (resp2 or {}).get("response", "") or ""
