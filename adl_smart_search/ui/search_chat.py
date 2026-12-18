"""Боковая панель чата с ИИ для вкладок поиска.

Здесь живёт вся оркестрация чата: выбор провайдера, история сообщений,
контекст для ИИ, отправка первого вопроса и уточнений. ``ui/search_tab.py``
отвечает за поиск и выдачу и вызывает ``render_chat_sidebar`` в конце
отрисовки вкладки.
"""

import uuid

import streamlit as st

from adl_smart_search.llm import chat_with_continuation
from adl_smart_search.orchestrator import make_llm_dialog
from adl_smart_search.prompts import (
    apply_placeholders,
    compose_system_prompt,
    format_default_question,
    prompt_text,
)
from adl_smart_search.rag import make_rag_selection_key
from adl_smart_search.ui.context import TabContext
from adl_smart_search.ui.dialog import (
    append_chat_message,
    clear_chat_session,
    get_chat_messages,
    rag_selection_stale,
    render_chat_messages,
    render_pending_chat_message,
    render_usage_caption,
    report_llm_error,
    send_followup,
    store_last_usage,
)
from adl_smart_search.ui.llm_provider import (
    CHAT_PROVIDER_LABELS,
    CHAT_PROVIDER_UI_OPTIONS,
    selected_ui_chat_provider,
)

# Автоскролл истории чата: при первом показе и при добавлении сообщений.
# iframe имеет height=1, поэтому у внутреннего документа обязательно убираем
# отступы и прокрутку — иначе браузер рисует в нём полосу прокрутки,
# которая выглядит как короткий «обрубок» справа от чата.
_CHAT_SCROLL_JS = """
<style>html,body{margin:0;padding:0;height:0;overflow:hidden}</style>
<script>
setTimeout(() => {
  try {
    const doc = window.parent.document;
    const box = doc.querySelector('[class*="__PREFIX___chat_history"]');
    if (!box) return;
    const count = box.querySelectorAll('[data-testid="stChatMessage"]').length;
    const prev = parseInt(box.dataset.chatMsgCount || '-1', 10);
    if (prev < 0 || count !== prev) box.scrollTop = box.scrollHeight;
    box.dataset.chatMsgCount = String(count);
  } catch (e) {}
}, 100);
</script>
"""


def render_chat_sidebar(
    ctx: TabContext,
    spec,
    *,
    docs: list[dict] | None,
    parts: dict[str, str],
    query: str,
    top_indices: list[int],
) -> None:
    """Рисует чат с ИИ в сайдбаре для текущей вкладки поиска."""
    prefix = spec.prefix

    def _on_chat_provider_change():
        kind = st.session_state.get("chat_provider_choice")
        if kind not in CHAT_PROVIDER_UI_OPTIONS:
            return
        # Выбор действует только в текущей сессии и НЕ меняет значение
        # по умолчанию из config/llm.json (chat_provider).
        st.session_state["chat_provider_saved"] = kind
        st.session_state["api_kind"] = kind

    with st.sidebar:
        with st.container(key=f"{prefix}_chat_panel"):
            st.markdown(
                '<div class="chat-panel-title">Чат с ИИ</div>', unsafe_allow_html=True
            )

            has_history = bool(get_chat_messages(prefix))
            current_kind = selected_ui_chat_provider(ctx.cfg)
            provider_labels = CHAT_PROVIDER_LABELS
            if ctx.cfg.llm_mode != "ollama" and current_kind in provider_labels:
                if (
                    st.session_state.get("chat_provider_choice")
                    not in CHAT_PROVIDER_UI_OPTIONS
                ):
                    # Виджет мог быть вычищен, когда радио не отрисовывалось,
                    # либо в старой сессии остался скрытый из UI провайдер:
                    # восстанавливаем последний видимый выбор.
                    saved = st.session_state.get("chat_provider_saved")
                    st.session_state["chat_provider_choice"] = (
                        saved
                        if saved in CHAT_PROVIDER_UI_OPTIONS
                        else current_kind
                    )
                st.radio(
                    "Провайдер",
                    options=list(CHAT_PROVIDER_UI_OPTIONS),
                    horizontal=True,
                    format_func=lambda kind: provider_labels[kind],
                    help=(
                        "ИИ Соцблока доступен через OpenVPN. "
                        "ГигаЧат доступен без VPN."
                    ),
                    key="chat_provider_choice",
                    on_change=_on_chat_provider_change,
                )
            elif ctx.cfg.llm_mode == "ollama":
                st.caption("Активен локальный провайдер Ollama (dev-режим).")
            else:
                st.caption(
                    "Активен OpenAI-совместимый провайдер (выбран в dev-настройках)."
                )

            if not top_indices and not has_history:
                st.caption(
                    "Выполните поиск и выберите нужные результаты, чтобы начать чат с ИИ"
                )
            else:
                with st.container(key=f"{prefix}_chat_history"):
                    render_chat_messages(prefix)
                    # Сюда временно рисуем только что отправленный вопрос,
                    # пока ИИ готовит ответ.
                    pending_message_placeholder = st.empty()

                    sel = st.session_state.get(f"{prefix}_selected") or []
                    dialog_stale = has_history and rag_selection_stale(prefix, sel)
                    starting_new = not has_history or dialog_stale

                    if ctx.dev_mode:
                        # В dev-режиме контекст виден всегда: до первого ответа — тот,
                        # что уйдёт в модель, после — контекст из истории диалога.
                        if starting_new:
                            if sel:
                                ctx_preview = spec.build_context(
                                    query,
                                    [docs[i] for i in sel],
                                    embedder=ctx.embedder,
                                    query_en=st.session_state.get(
                                        f"{prefix}_query_en", ""
                                    ),
                                    expanded_query=st.session_state.get(
                                        f"{prefix}_expanded_query", ""
                                    ),
                                )
                                ctx_title = "Контекст для ИИ (новый запрос)"
                                ctx_note = "Будет отправлен со следующим сообщением."
                            else:
                                ctx_preview = ""
                                ctx_title = "Контекст для ИИ"
                                ctx_note = "Появится после выбора результатов поиска."
                        else:
                            ctx_preview = (
                                st.session_state.get(f"{prefix}_rag_context") or ""
                            )
                            ctx_title = "Контекст для ИИ (из истории диалога)"
                            pinned_query = (
                                st.session_state.get(f"{prefix}_rag_query") or ""
                            )
                            ctx_note = (
                                f"Запрос, для которого собран контекст: {pinned_query}"
                                if pinned_query
                                else "Контекст из первого сообщения текущего диалога."
                            )
                        if ctx_preview:
                            with st.expander(ctx_title, expanded=False):
                                size = f"{len(ctx_preview):,}".replace(",", " ")
                                st.caption(f"{ctx_note} · {size} символов")
                                st.text(ctx_preview)
                        else:
                            st.caption(f"{ctx_title}: {ctx_note}")
                        render_usage_caption(prefix)

                if "_chat_scroll_token" not in st.session_state:
                    st.session_state["_chat_scroll_token"] = uuid.uuid4().hex
                scroll_seq = int(st.session_state.get("_chat_scroll_seq") or 0) + 1
                st.session_state["_chat_scroll_seq"] = scroll_seq
                scroll_token = st.session_state["_chat_scroll_token"]
                st.iframe(
                    _CHAT_SCROLL_JS.replace("__PREFIX__", prefix)
                    + f"\n<!-- chat-scroll-{scroll_token}-{prefix}-{scroll_seq} -->",
                    height=1,
                )
                # Сюда же попадёт будущий ответ: сначала спиннер, после rerun — сообщения.
                thinking_placeholder = st.empty()

                with st.container(key=f"{prefix}_chat_composer"):
                    if ctx.dev_mode and starting_new and sel and spec.context_tokens_key:
                        budget = int(st.session_state.get(spec.context_tokens_key) or 0)
                        if budget > 0:
                            st.caption(
                                "Контекст для ИИ ограничен ~"
                                f"{budget:,} токенами.".replace(",", " ")
                            )
                    if not sel:
                        st.caption(
                            spec.select_first_warning
                            if starting_new
                            else "Отметьте хотя бы один результат, чтобы продолжить диалог."
                        )
                    if dialog_stale:
                        st.warning(spec.stale_warning)

                    placeholder = (
                        "Спросить у ИИ…" if starting_new else "Уточняющий вопрос…"
                    )
                    chat_key = f"{prefix}_ai_input"
                    if starting_new:
                        # Первое сообщение предзаполняем редактируемым промптом.
                        prefill_sig = f"{query}\x00{spec.default_question_key}\x00{int(dialog_stale)}"
                        if (
                            st.session_state.get(f"{prefix}_ai_prefill_sig")
                            != prefill_sig
                        ):
                            st.session_state[chat_key] = format_default_question(
                                parts, spec.default_question_key, query
                            )
                            st.session_state[f"{prefix}_ai_prefill_sig"] = prefill_sig
                    else:
                        st.session_state.pop(f"{prefix}_ai_prefill_sig", None)
                    reset = False
                    # Enter отправляет сообщение; Shift+Enter — перенос строки.
                    user_q = st.chat_input(
                        placeholder,
                        key=chat_key,
                        max_chars=4000,
                        disabled=not sel,
                    )
                    submitted = user_q is not None
                    if has_history:
                        reset = st.button(
                            "Сбросить чат",
                            use_container_width=True,
                            key=f"{prefix}_ai_reset",
                        )

                if reset:
                    clear_chat_session(prefix)
                    st.rerun()

                if submitted:
                    sel = st.session_state.get(f"{prefix}_selected") or []
                    question = (user_q or "").strip()
                    if not sel:
                        with thinking_placeholder.container():
                            st.warning(spec.select_first_warning)
                    elif ctx.llm_setup_msg or ctx.llm_provider is None:
                        with thinking_placeholder.container():
                            st.warning(
                                ctx.llm_setup_msg
                                or "LLM не настроен: проверьте настройки LLM."
                            )
                    elif not starting_new:
                        if not question:
                            with thinking_placeholder.container():
                                st.warning("Введите уточняющий вопрос.")
                        else:
                            send_followup(
                                prefix=prefix,
                                question=question,
                                stale_warning_text=spec.stale_warning,
                                llm_setup_msg=ctx.llm_setup_msg,
                                llm_provider=ctx.llm_provider,
                                prompts=parts,
                                status_placeholder=thinking_placeholder,
                                pending_message_placeholder=pending_message_placeholder,
                            )
                    else:
                        q = question or format_default_question(
                            parts, spec.default_question_key, query
                        )
                        selected_docs = [docs[i] for i in sel]
                        ctx_text = spec.build_context(
                            query,
                            selected_docs,
                            embedder=ctx.embedder,
                            query_en=st.session_state.get(f"{prefix}_query_en", ""),
                            expanded_query=st.session_state.get(
                                f"{prefix}_expanded_query", ""
                            ),
                        )
                        st.session_state[f"{prefix}_rag_context"] = ctx_text
                        st.session_state[f"{prefix}_rag_query"] = query
                        st.session_state[f"{prefix}_rag_selection_key"] = (
                            make_rag_selection_key(sel)
                        )
                        # Сразу показываем вопрос, чтобы он не исчезал на время ответа.
                        append_chat_message(prefix, "user", q)
                        render_pending_chat_message(
                            pending_message_placeholder, prefix, q
                        )
                        try:
                            prompt = apply_placeholders(
                                prompt_text(parts, "answer_user_prompt"),
                                context=ctx_text,
                                question=q,
                            )
                            with thinking_placeholder.container():
                                with st.spinner("ИИ думает..."):
                                    sys_p = compose_system_prompt(
                                        parts,
                                        query=query,
                                    )
                                    dialog = make_llm_dialog(
                                        system_prompt=sys_p, user_prompt=prompt
                                    )
                                    ans = chat_with_continuation(
                                        ctx.llm_provider,
                                        dialog,
                                        continuation_prompt=str(
                                            parts.get("continuation_prompt") or ""
                                        ),
                                    )
                            store_last_usage(prefix, ctx.llm_provider)
                            st.session_state["last_error"] = ""
                            st.session_state["last_error_details"] = ""
                            st.session_state[f"{prefix}_dialog_messages"] = dialog + [
                                {"role": "assistant", "content": ans}
                            ]
                            append_chat_message(prefix, "assistant", ans)
                            st.session_state.pop(chat_key, None)
                            st.session_state.pop(f"{prefix}_ai_prefill_sig", None)
                            st.rerun()
                        except Exception as e:
                            report_llm_error(e)

                if st.session_state.get("last_error"):
                    with thinking_placeholder.container():
                        st.error(st.session_state["last_error"])
                        if ctx.dev_mode and st.session_state.get("last_error_details"):
                            with st.expander(
                                "Подробнее (для диагностики)", expanded=False
                            ):
                                st.text(st.session_state["last_error_details"][:4000])
