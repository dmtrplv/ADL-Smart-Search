"""Сессионная история агентских чатов: список чатов и активный чат.

Модуль не зависит от Streamlit: функции работают с любым mutable mapping
(в приложении это ``st.session_state``). История живёт только в памяти сессии.
"""

from __future__ import annotations

import copy
import uuid
from typing import Any, MutableMapping

AGENT_CHATS_KEY = "agent_chats"
AGENT_ACTIVE_CHAT_KEY = "agent_active_chat_id"
LEGACY_MESSAGES_KEY = "agent_chat_messages"

MAX_AGENT_CHATS = 10
CHAT_TITLE_MAX_LEN = 60
DEFAULT_CHAT_TITLE = "Новый чат"


def _new_chat_id() -> str:
    return uuid.uuid4().hex


def _clean_title(text: str) -> str:
    title = " ".join(str(text or "").split())
    if not title:
        return DEFAULT_CHAT_TITLE
    if len(title) > CHAT_TITLE_MAX_LEN:
        title = title[: CHAT_TITLE_MAX_LEN - 1].rstrip() + "…"
    return title


def _clean_messages(messages: Any) -> list[dict]:
    out: list[dict] = []
    if not isinstance(messages, list):
        return out
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role not in ("user", "assistant"):
            continue
        item = copy.deepcopy(message)
        item["role"] = role
        item["content"] = str(message.get("content") or "")
        out.append(item)
    return out


def title_from_messages(messages: list[dict] | None) -> str:
    """Заголовок чата по первому непустому вопросу пользователя."""
    for message in _clean_messages(messages):
        if message["role"] == "user" and message["content"].strip():
            return _clean_title(message["content"])
    return DEFAULT_CHAT_TITLE


def make_chat(messages: list[dict] | None = None, *, chat_id: str | None = None) -> dict:
    msgs = _clean_messages(messages)
    return {
        "id": str(chat_id or _new_chat_id()),
        "title": title_from_messages(msgs),
        "messages": msgs,
    }


def _normalize_chats(raw: Any) -> list[dict]:
    if not isinstance(raw, list):
        return []
    out: list[dict] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        chat_id = str(item.get("id") or "").strip()
        if not chat_id or chat_id in seen:
            continue
        messages = _clean_messages(item.get("messages"))
        if not messages:
            continue
        seen.add(chat_id)
        out.append(
            {
                "id": chat_id,
                "title": _clean_title(
                    str(item.get("title") or title_from_messages(messages))
                ),
                "messages": messages,
            }
        )
        if len(out) >= MAX_AGENT_CHATS:
            break
    return out


def _trim_chats(chats: list[dict], active_id: str) -> list[dict]:
    if len(chats) <= MAX_AGENT_CHATS:
        return chats
    kept = chats[:MAX_AGENT_CHATS]
    if active_id and all(chat["id"] != active_id for chat in kept):
        active_chat = next((chat for chat in chats if chat["id"] == active_id), None)
        if active_chat is not None:
            kept = [active_chat] + [chat for chat in kept if chat["id"] != active_id][
                : MAX_AGENT_CHATS - 1
            ]
    return kept


def ensure_agent_chats(state: MutableMapping[str, Any]) -> str:
    """Нормализует состояние истории, мигрирует старый одиночный чат.

    Возвращает id активного чата. Активный чат может быть пустым и тогда
    отсутствовать в списке ``agent_chats`` — это заготовка для нового диалога.
    """
    chats = _normalize_chats(state.get(AGENT_CHATS_KEY))
    raw_active = state.get(AGENT_ACTIVE_CHAT_KEY)
    active = raw_active.strip() if isinstance(raw_active, str) else ""

    had_legacy = LEGACY_MESSAGES_KEY in state
    legacy_messages = _clean_messages(state.get(LEGACY_MESSAGES_KEY))
    if had_legacy:
        if not chats and legacy_messages:
            chat = make_chat(legacy_messages)
            chats = [chat]
            active = chat["id"]
        try:
            state.pop(LEGACY_MESSAGES_KEY, None)
        except Exception:
            pass

    if not active:
        active = chats[0]["id"] if chats else _new_chat_id()

    state[AGENT_CHATS_KEY] = _trim_chats(chats, active)
    state[AGENT_ACTIVE_CHAT_KEY] = active
    return active


def get_chats(state: MutableMapping[str, Any]) -> list[dict]:
    ensure_agent_chats(state)
    return state[AGENT_CHATS_KEY]


def get_active_chat_id(state: MutableMapping[str, Any]) -> str:
    return ensure_agent_chats(state)


def get_active_chat(state: MutableMapping[str, Any]) -> dict | None:
    active = ensure_agent_chats(state)
    return next(
        (chat for chat in state[AGENT_CHATS_KEY] if chat["id"] == active),
        None,
    )


def get_active_messages(state: MutableMapping[str, Any]) -> list[dict]:
    chat = get_active_chat(state)
    return copy.deepcopy(chat["messages"]) if chat else []


def get_chat_messages(state: MutableMapping[str, Any], chat_id: str) -> list[dict]:
    ensure_agent_chats(state)
    chat = next(
        (item for item in state[AGENT_CHATS_KEY] if item["id"] == chat_id),
        None,
    )
    return copy.deepcopy(chat["messages"]) if chat else []


def save_chat_messages(
    state: MutableMapping[str, Any],
    chat_id: str,
    messages: list[dict],
) -> None:
    """Сохраняет сообщения чата; непустой чат поднимается в начало списка."""
    ensure_agent_chats(state)
    chat_id = str(chat_id or "").strip()
    if not chat_id:
        return
    clean = _clean_messages(messages)
    chats = [chat for chat in state[AGENT_CHATS_KEY] if chat["id"] != chat_id]
    if clean:
        chats.insert(
            0,
            {
                "id": chat_id,
                "title": title_from_messages(clean),
                "messages": clean,
            },
        )
    active_id = str(state.get(AGENT_ACTIVE_CHAT_KEY) or "")
    state[AGENT_CHATS_KEY] = _trim_chats(chats, active_id)
    if not state.get(AGENT_CHATS_KEY) and active_id == chat_id:
        state[AGENT_ACTIVE_CHAT_KEY] = _new_chat_id()


def create_new_chat(state: MutableMapping[str, Any]) -> str:
    """Делает активным новый пустой чат; старые чаты остаются в истории."""
    ensure_agent_chats(state)
    existing_ids = {chat["id"] for chat in state[AGENT_CHATS_KEY]}
    new_id = _new_chat_id()
    while new_id in existing_ids:
        new_id = _new_chat_id()
    state[AGENT_ACTIVE_CHAT_KEY] = new_id
    return new_id


def switch_chat(state: MutableMapping[str, Any], chat_id: str) -> bool:
    ensure_agent_chats(state)
    chat_id = str(chat_id or "").strip()
    if any(chat["id"] == chat_id for chat in state[AGENT_CHATS_KEY]):
        state[AGENT_ACTIVE_CHAT_KEY] = chat_id
        return True
    return False
