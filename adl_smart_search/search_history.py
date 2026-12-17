"""Сессионная история поисков: снимки формы и выдачи без Streamlit.

Один снимок — состояние вкладки сразу после завершения поиска: параметры
формы, результат и отпечаток индекса. Снимки живут только в
``st.session_state``, по 10 последних на вкладку, и используются, чтобы
вернуться к прошлому поиску без повторного запуска.
"""

from __future__ import annotations

import copy
import time
import uuid
from typing import Any, Mapping, MutableMapping

MAX_SEARCH_HISTORY = 10
SNAPSHOT_VERSION = 1

EXPAND_STATE_DEFAULTS: dict[str, Any] = {
    "expand_terms": [],
    "expand_selected": [],
    "expand_query": "",
    "expand_open": False,
    "expand_results": False,
    "expand_last_kind": "",
    "expand_last_msg": "",
}

RESULT_STATE_DEFAULTS: dict[str, Any] = {
    "top_indices": [],
    "result_groups": [],
    "visible_count": 0,
    "match_debug": {},
    "score_by_idx": {},
    "similarity_by_idx": {},
    "bonus_by_idx": {},
    "penalty_by_idx": {},
    "zscore_by_idx": {},
    "suggestions": [],
    "translation_note": "",
    "query_en_used": "",
    "query_en": "",
    "scores": [],
    "expanded_query": "",
    "empty_kind": "",
    "searched": False,
}


def make_snapshot(
    prefix: str,
    state: Mapping[str, Any],
    *,
    query: str,
    source_mode: str | None,
    filter_selection: list[str] | None,
    index_fingerprint: Any,
    now: float | None = None,
    entry_id: str | None = None,
) -> dict:
    """Снимает текущее состояние вкладки для истории поисков."""
    expand = {
        key: copy.deepcopy(state.get(f"{prefix}_{key}", default))
        for key, default in EXPAND_STATE_DEFAULTS.items()
    }
    result = {
        key: copy.deepcopy(state.get(f"{prefix}_{key}", default))
        for key, default in RESULT_STATE_DEFAULTS.items()
    }
    return {
        "version": SNAPSHOT_VERSION,
        "id": entry_id or uuid.uuid4().hex,
        "created_at": float(now if now is not None else time.time()),
        "query": str(query or ""),
        "source_mode": source_mode,
        "filter_selection": list(filter_selection or []),
        "expand": expand,
        "result": result,
        "index_fingerprint": index_fingerprint,
    }


def append_snapshot(
    history: list[dict] | None,
    snapshot: dict,
    *,
    limit: int = MAX_SEARCH_HISTORY,
) -> list[dict]:
    """Добавляет снимок в начало истории и обрезает до лимита."""
    items = list(history or [])
    items.insert(0, snapshot)
    return items[: max(1, int(limit))]


def snapshot_matches_index(snapshot: dict, index_fingerprint: Any) -> bool:
    """Совпадает ли отпечаток индекса снимка с текущим индексом."""
    return snapshot.get("index_fingerprint") == index_fingerprint


def snapshot_fits_docs(snapshot: dict, docs_count: int) -> bool:
    """Проверяет, что индексы результатов попадают в текущий список документов."""
    if docs_count < 0:
        return False
    result = snapshot.get("result") or {}
    groups = result.get("result_groups") or []
    for group in groups:
        for idx in group or []:
            try:
                if not 0 <= int(idx) < docs_count:
                    return False
            except (TypeError, ValueError):
                return False
    for idx in result.get("top_indices") or []:
        try:
            if not 0 <= int(idx) < docs_count:
                return False
        except (TypeError, ValueError):
            return False
    for item in result.get("suggestions") or []:
        if not isinstance(item, dict) or "index" not in item:
            continue
        try:
            idx = int(item.get("index"))
        except (TypeError, ValueError):
            return False
        if not 0 <= idx < docs_count:
            return False
    return True


def restore_form_state(
    prefix: str,
    state: MutableMapping[str, Any],
    snapshot: dict,
    *,
    filter_key: str,
    filter_options: list[str],
    source_modes: list[str],
    show_source_picker: bool,
) -> None:
    """Подставляет в форму параметры поиска из снимка."""
    query = str(snapshot.get("query") or "")
    state[f"{prefix}_query"] = query
    state[f"{prefix}_query_saved"] = query

    if show_source_picker and source_modes:
        saved_mode = snapshot.get("source_mode")
        if saved_mode not in source_modes:
            saved_mode = source_modes[0]
        state[f"{prefix}_source_mode"] = saved_mode
        state[f"{prefix}_source_mode_saved"] = saved_mode

    allowed_options = set(filter_options or [])
    filter_selection = [
        value
        for value in (snapshot.get("filter_selection") or [])
        if value in allowed_options
    ]
    state[filter_key] = list(filter_selection)
    state[f"{filter_key}_saved"] = list(filter_selection)

    # Старые значения чекбоксов расширения не должны перебить снимок.
    for key in list(state.keys()):
        if key.startswith(f"{prefix}_expand_term_"):
            state.pop(key, None)
    expand = snapshot.get("expand") or {}
    for key, default in EXPAND_STATE_DEFAULTS.items():
        state[f"{prefix}_{key}"] = copy.deepcopy(expand.get(key, default))


def reset_selection_state(prefix: str, state: MutableMapping[str, Any]) -> None:
    """Убирает выбранные результаты и их чекбоксы (возврат к свежей выдаче)."""
    for key in list(state.keys()):
        if key.startswith(f"{prefix}_pick_") and key not in (
            f"{prefix}_pick_all",
            f"{prefix}_pick_keys",
        ):
            state.pop(key, None)
    try:
        epoch = int(state.get(f"{prefix}_selection_epoch") or 0) + 1
    except (TypeError, ValueError):
        epoch = 1
    state[f"{prefix}_selection_epoch"] = epoch
    state[f"{prefix}_pick_all"] = False
    state[f"{prefix}_pick_keys"] = []
    state[f"{prefix}_selected"] = []
    state[f"{prefix}_selected_persisted"] = []


def pick_widget_key(prefix: str, key: str, state: Mapping[str, Any]) -> str:
    """Ключ чекбокса результата с учетом поколения после сброса выбора.

    Streamlit может помнить состояние виджета с тем же ключом. После
    восстановления истории поколение меняется, поэтому новый чекбокс
    создаётся с новым ключом и гарантированно начинается с ``False``.
    """
    try:
        epoch = int(state.get(f"{prefix}_selection_epoch") or 0)
    except (TypeError, ValueError):
        epoch = 0
    if epoch <= 0:
        return str(key)
    return f"{key}__sel{epoch}"


def clear_result_state(prefix: str, state: MutableMapping[str, Any]) -> None:
    """Очищает выдачу вкладки (например, если индекс изменился)."""
    for key, default in RESULT_STATE_DEFAULTS.items():
        state[f"{prefix}_{key}"] = copy.deepcopy(default)


def restore_result_state(
    prefix: str, state: MutableMapping[str, Any], snapshot: dict
) -> None:
    """Восстанавливает выдачу из снимка без ссылок на исходные объекты."""
    clear_result_state(prefix, state)
    result = snapshot.get("result") or {}
    for key in RESULT_STATE_DEFAULTS:
        if key in result:
            state[f"{prefix}_{key}"] = copy.deepcopy(result[key])
