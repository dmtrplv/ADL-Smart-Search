"""Агентский режим (alpha): чат-только интерфейс и показ источников."""

from __future__ import annotations

import json
import logging
import os
import uuid

import streamlit as st

from adl_smart_search.agent import (
    AgentError,
    AgentSearchConfig,
    AgentToolkit,
    run_agent,
    sessions,
)
from adl_smart_search.llm import LLMError
from adl_smart_search.prompts import PromptConfigError
from adl_smart_search.query_expand import looks_latin
from adl_smart_search.search_service import extract_values_and_units
from adl_smart_search.ui.context import TabContext, prompts_from_session
from adl_smart_search.ui.dialog import highlight_refs_markdown, store_last_usage
from adl_smart_search.ui.search_tab import (
    _TRANSLATION_CACHE_KEY,
    _translate_query_cached,
    highlight_matches_html,
    render_context_with_translation,
)
from adl_smart_search.ui.tab_fields import (
    _archetype_lookup,
    _field_block_span,
)
from adl_smart_search.ui.warmup import render_warmup_notice

logger = logging.getLogger(__name__)

AGENT_ERROR_KEY = "agent_last_error"
AGENT_ERROR_DETAILS_KEY = "agent_last_error_details"
AGENT_PROMPT_KEY = "agent_system"

_TOOL_STATUS = {
    "search_archetypes": "Ищу архетипы…",
    "search_fields": "Ищу поля…",
    "get_archetype": "Открываю архетип…",
}

_MAX_SOURCE_CONTEXT_CHARS = 12000
_MAX_SOURCE_TEXT_CHARS = 8000

_AGENT_SCROLL_JS = """
<style>html,body{margin:0;padding:0;height:0;overflow:hidden}</style>
<script>
setTimeout(() => {
  try {
    const doc = window.parent.document;
    const win = window.parent;
    const box = doc.querySelector('.st-key-agent_chat_history');
    if (!box) return;
    if (win.__adlAgentScrollCleanup) {
      try { win.__adlAgentScrollCleanup(); } catch (e) {}
    }
    // При переключении чата сбрасываем запомненное число сообщений, чтобы
    // история нового чата прокрутилась вниз, даже если сообщений столько же.
    const chatId = "__CHAT_ID__";
    if (win.__adlAgentChatId !== chatId) {
      win.__adlAgentChatId = chatId;
      win.__adlAgentMsgCount = -1;
    }
    const state = { observer: null, onToggle: null, onSummaryClick: null, timer: null, inputObserver: null };
    win.__adlAgentScrollCleanup = () => {
      try { if (state.observer) state.observer.disconnect(); } catch (e) {}
      try { if (state.inputObserver) state.inputObserver.disconnect(); } catch (e) {}
      try { if (state.onToggle) doc.removeEventListener('toggle', state.onToggle, true); } catch (e) {}
      try { if (state.onSummaryClick) doc.removeEventListener('click', state.onSummaryClick, true); } catch (e) {}
      if (state.timer) clearTimeout(state.timer);
    };
    const scrollToBottom = (smooth) => {
      box.scrollTo({ top: box.scrollHeight, behavior: smooth ? 'smooth' : 'auto' });
    };
    const scrollToAssistant = (msg, smooth) => {
      const holder = (msg.closest && msg.closest('[class*="agent_chatmsg"]')) || msg;
      const b = box.getBoundingClientRect();
      const r = holder.getBoundingClientRect();
      const messageTop = box.scrollTop + (r.top - b.top) - 8;
      const bottomTop = box.scrollHeight - box.clientHeight;
      // Максимально вниз, но начало нового ответа ИИ не поднимаем выше верха.
      const target = Math.max(0, Math.min(bottomTop, messageTop));
      box.scrollTo({ top: target, behavior: smooth ? 'smooth' : 'auto' });
    };
    const isAssistant = (msg) => {
      const holder = (msg.closest && msg.closest('[class*="agent_chatmsg"]')) || msg;
      return String(holder.className || '').includes('_assistant');
    };
    const getCount = () => box.querySelectorAll('[data-testid="stChatMessage"]').length;
    const scrollForNewMessage = (prevCount, smooth) => {
      const msgs = box.querySelectorAll('[data-testid="stChatMessage"]');
      if (!msgs.length) return;
      const last = msgs[msgs.length - 1];
      if (prevCount < 0 || !isAssistant(last)) {
        scrollToBottom(false);
      } else {
        scrollToAssistant(last, smooth);
      }
    };
    let prev = typeof win.__adlAgentMsgCount === 'number' ? win.__adlAgentMsgCount : -1;
    let count = getCount();
    if (count !== prev) {
      scrollForNewMessage(prev, false);
      win.__adlAgentMsgCount = count;
      prev = count;
    }
    state.observer = new MutationObserver(() => {
      const current = getCount();
      if (current === prev) {
        // Пока ждём ответ, под сообщением пользователя появляются статус и
        // спиннер — держим их внизу видимой области.
        const msgs = box.querySelectorAll('[data-testid="stChatMessage"]');
        if (msgs.length && !isAssistant(msgs[msgs.length - 1])) {
          scrollToBottom(false);
        }
        return;
      }
      if (state.timer) clearTimeout(state.timer);
      state.timer = setTimeout(() => {
        const c = getCount();
        if (c === prev) return;
        scrollForNewMessage(prev, true);
        win.__adlAgentMsgCount = c;
        prev = c;
      }, 80);
    });
    state.observer.observe(box, { childList: true, subtree: true });

    // Поле ввода теперь в потоке flex-колонки чата; при его росте история
    // просто становится ниже. Если пользователь был внизу — держим низ.
    const inputBox = doc.querySelector('.st-key-agent_input');
    const keepBottomOnInputResize = () => {
      if (box.scrollHeight - box.scrollTop - box.clientHeight < 60) {
        scrollToBottom(false);
      }
    };
    if (win.ResizeObserver && inputBox) {
      state.inputObserver = new win.ResizeObserver(keepBottomOnInputResize);
      state.inputObserver.observe(inputBox);
    }

    const alignDetails = (details, smooth) => {
      if (!details || !details.open || !box.contains(details)) return;
      const b = box.getBoundingClientRect();
      const r = details.getBoundingClientRect();
      const top = Math.max(0, box.scrollTop + (r.top - b.top) - 8);
      box.scrollTo({ top, behavior: smooth ? 'smooth' : 'auto' });
    };
    state.onToggle = (event) => {
      const details = event.target && event.target.closest ? event.target.closest('details') : null;
      if (!details || !box.contains(details) || !details.open) return;
      alignDetails(details, true);
      setTimeout(() => alignDetails(details, true), 180);
      setTimeout(() => alignDetails(details, true), 380);
    };
    state.onSummaryClick = (event) => {
      const summary = event.target && event.target.closest ? event.target.closest('summary') : null;
      if (!summary) return;
      const details = summary.closest('details');
      if (!details || !box.contains(details)) return;
      setTimeout(() => alignDetails(details, true), 80);
      setTimeout(() => alignDetails(details, true), 260);
    };
    doc.addEventListener('toggle', state.onToggle, true);
    doc.addEventListener('click', state.onSummaryClick, true);
  } catch (e) {}
}, 100);
</script>
"""

# Центрированная колонка чата в духе чат-приложений: уже основного контента
# Streamlit и дополнительно сжимается при сужении окна. Прокручивается только
# история чата, поле ввода закреплено внизу экрана.
AGENT_CHAT_CSS = """
<style>
/* В агентском режиме не скроллим всю страницу — только историю сообщений. */
body:has(.st-key-agent_chat_page) [data-testid="stAppScrollToBottomContainer"],
body:has(.st-key-agent_chat_page) [data-testid="stMain"] {
  overflow-x: hidden !important;
  overflow-y: auto !important;
  height: 100dvh !important;
  scrollbar-gutter: stable !important;
}
body:has(.st-key-agent_chat_page) [data-testid="stMainBlockContainer"] {
  height: 100dvh !important;
  max-height: 100dvh !important;
  overflow: hidden !important;
  display: flex !important;
  flex-direction: column !important;
  padding-bottom: 0 !important;
  box-sizing: border-box !important;
}
body:has(.st-key-agent_chat_page) [data-testid="stMainBlockContainer"] > div {
  display: flex;
  flex-direction: column;
  flex: 1 1 auto;
  min-height: 0;
  width: 100%;
}
body:has(.st-key-agent_chat_page) [data-testid="stLayoutWrapper"]:has(> .st-key-agent_chat_page) {
  display: flex;
  flex-direction: column;
  flex: 1 1 auto;
  min-height: 0;
  width: 100%;
}

.st-key-agent_chat_page {
  width: min(820px, 82vw) !important;
  max-width: 100% !important;
  margin-left: auto !important;
  margin-right: auto !important;
  align-self: center !important;
  flex: 1 1 auto !important;
  min-height: 0 !important;
  display: flex !important;
  flex-direction: column !important;
  overflow: hidden !important;
  padding-left: 0 !important;
  padding-right: 0 !important;
  padding-bottom: 0 !important;
  box-sizing: border-box !important;
}

body:has(.st-key-agent_chat_page) [data-testid="stLayoutWrapper"]:has(> .st-key-agent_chat_history) {
  display: flex;
  flex-direction: column;
  flex: 1 1 auto;
  min-height: 0;
  width: 100%;
}
.st-key-agent_chat_history {
  flex: 1 1 auto !important;
  min-height: 0 !important;
  width: 100% !important;
  display: flex;
  flex-direction: column;
  overflow-y: auto !important;
  overflow-x: hidden !important;
  padding-right: 4px;
}
/* История растёт снизу: пока сообщений мало, они прижаты к полю ввода. */
.st-key-agent_chat_page .st-key-agent_chat_history::before {
  content: "";
  flex: 0 0 auto;
  margin-top: auto;
}

/* Многострочный ввод растёт постепенно и не раздувает нижнюю панель. */
.st-key-agent_input [data-testid="stChatInput"] {
  height: auto !important;
}
.st-key-agent_input textarea {
  field-sizing: content;
  min-height: 2.75rem !important;
  max-height: 4.5rem !important;
  height: auto !important;
  overflow-y: auto !important;
  resize: none !important;
}

/* Кнопка отправки и счётчик не отдельной строкой снизу, а справа от поля:
   начало ввода в одну строку больше не увеличивает высоту панели. */
.st-key-agent_input [data-testid="stChatInput"] > div > div {
  flex-direction: row !important;
  align-items: center !important;
  gap: 0.5rem !important;
}
.st-key-agent_input [data-testid="stChatInput"] > div > div > div:first-child {
  flex: 1 1 auto !important;
  min-width: 0 !important;
}
.st-key-agent_input [data-testid="stChatInput"] > div > div > div:nth-child(2) {
  flex: 0 0 auto !important;
  display: flex !important;
  flex-direction: row !important;
  align-items: center !important;
  width: auto !important;
  height: auto !important;
  min-height: 0 !important;
  align-self: center !important;
}
.st-key-agent_input [data-testid="stChatInput"] div:has(> [data-testid="InputInstructions"]) {
  display: none !important;
}
.st-key-agent_input [data-testid="stChatInput"] div:has(> [data-testid="stChatInputSubmitButton"]) {
  display: flex !important;
  align-items: center !important;
  width: auto !important;
  height: auto !important;
  padding: 0 !important;
}
.st-key-agent_input [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"] {
  margin: 0 !important;
}

/* Компактная шапка карточек источников. */
.st-key-agent_chat_page [class*="agent_source_card"] {
  gap: 0.25rem !important;
}
.st-key-agent_chat_page [class*="agent_source_card"] [data-testid="stVerticalBlock"] {
  gap: 0.25rem !important;
}
.st-key-agent_chat_page [class*="agent_source_card"] [data-testid="stMarkdownContainer"] p {
  margin-top: 0 !important;
  margin-bottom: 0.15rem !important;
}
.st-key-agent_chat_page [class*="agent_source_card"] [data-testid="stCode"],
.st-key-agent_chat_page [class*="agent_source_card"] [data-testid="stCodeBlock"] {
  margin-top: 0 !important;
  margin-bottom: 0 !important;
}
.st-key-agent_chat_page [class*="agent_source_card"] pre {
  margin: 0 !important;
  padding: 0.3rem 0.5rem !important;
  line-height: 1.3 !important;
  min-height: 0 !important;
}

/* Поле ввода — нижний элемент flex-колонки чата: не скроллится вместе с
   историей и сам выравнивается по колонке при открытом/закрытом сайдбаре. */
body:has(.st-key-agent_chat_page) .st-key-agent_input {
  position: static !important;
  left: auto !important;
  transform: none !important;
  bottom: auto !important;
  width: 100% !important;
  max-width: 100% !important;
  z-index: auto !important;
  flex: 0 0 auto !important;
  padding: 0.4rem 0 0.2rem 0 !important;
  box-sizing: border-box !important;
  background: transparent !important;
}

/* Сайдбар истории агентских чатов. */
.agent-sidebar-title {
  font-size: 0.8rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  opacity: 0.7;
  margin: 0.1rem 0 0.4rem 0;
}
.st-key-agent_chat_sidebar [data-testid="stVerticalBlock"] {
  gap: 0.35rem !important;
}
.st-key-agent_chat_sidebar [data-testid="stButton"] button {
  justify-content: flex-start !important;
  text-align: left !important;
  padding: 0.35rem 0.55rem !important;
  min-height: 2rem !important;
  font-size: 0.88rem !important;
  line-height: 1.25 !important;
}
.st-key-agent_chat_sidebar [data-testid="stButton"] button p {
  max-width: 100%;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  text-align: left !important;
}

/* Аватары в агентском чате не нужны: и так понятно, где чьё сообщение. */
.st-key-agent_chat_page [data-testid^="stChatMessageAvatar"] {
  display: none !important;
}

/* Бабблы: вопрос пользователя — справа, ответ ИИ — слева на всю ширину чата. */
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_user"] [data-testid="stChatMessage"],
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_assistant"] [data-testid="stChatMessage"] {
  background: transparent;
  padding: 0;
  gap: 0.5rem;
}
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_user"] [data-testid="stChatMessage"] {
  flex-direction: row-reverse;
}
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_user"] [data-testid="stChatMessageContent"],
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_assistant"] [data-testid="stChatMessageContent"] {
  min-width: 0;
  overflow-wrap: anywhere;
  word-break: break-word;
  border-radius: 16px;
  padding: 10px 14px;
  margin-top: 0 !important;
  margin-bottom: 0 !important;
}
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_user"] [data-testid="stChatMessageContent"] {
  flex: 0 1 auto !important;
  width: fit-content !important;
  max-width: 82%;
  background: rgba(31, 119, 180, 0.16);
  margin-left: auto !important;
  margin-right: 0 !important;
}
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_assistant"] [data-testid="stChatMessageContent"] {
  flex: 1 1 auto !important;
  width: auto !important;
  max-width: none !important;
  background: rgba(128, 128, 128, 0.10);
  margin-left: 0 !important;
  margin-right: 0 !important;
}

/* Заголовки в ответах ИИ внутри чата: меньше и компактнее стандартных. */
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_assistant"]
  [data-testid="stChatMessageContent"] :is(h1,h2,h3,h4,h5,h6) {
  font-weight: 650 !important;
  line-height: 1.25 !important;
  margin: 0.55em 0 0.3em !important;
  padding: 0 !important;
}
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_assistant"]
  [data-testid="stChatMessageContent"] h1 { font-size: 1.15rem !important; }
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_assistant"]
  [data-testid="stChatMessageContent"] h2 { font-size: 1.08rem !important; }
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_assistant"]
  [data-testid="stChatMessageContent"] h3 { font-size: 1.0rem !important; }
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_assistant"]
  [data-testid="stChatMessageContent"] :is(h4,h5,h6) { font-size: 0.95rem !important; }
.st-key-agent_chat_page [class*="agent_chatmsg"][class*="_assistant"]
  [data-testid="stChatMessageContent"] :is(h1,h2,h3,h4,h5,h6):first-child {
  margin-top: 0 !important;
}
</style>
"""


def _ensure_state() -> None:
    sessions.ensure_agent_chats(st.session_state)
    if AGENT_ERROR_KEY not in st.session_state:
        st.session_state[AGENT_ERROR_KEY] = ""
    if AGENT_ERROR_DETAILS_KEY not in st.session_state:
        st.session_state[AGENT_ERROR_DETAILS_KEY] = ""


def _reset_agent_transient() -> None:
    st.session_state[AGENT_ERROR_KEY] = ""
    st.session_state[AGENT_ERROR_DETAILS_KEY] = ""
    st.session_state.pop("agent_last_usage", None)
    st.session_state.pop("agent_input", None)


def start_new_agent_chat() -> None:
    """Начать новый пустой чат; текущий непустой остаётся в истории."""
    sessions.create_new_chat(st.session_state)
    _reset_agent_transient()


def switch_agent_chat(chat_id: str) -> None:
    """Переключить активный чат из списка истории."""
    if sessions.switch_chat(st.session_state, chat_id):
        _reset_agent_transient()


def _translate_for_agent(ctx: TabContext, parts: dict[str, str]):
    def _translate(query: str) -> str:
        q = (query or "").strip()
        if not q or looks_latin(q):
            return q
        provider = getattr(ctx, "llm_aux_provider", None)
        if provider is None or getattr(ctx, "llm_setup_msg", ""):
            return q
        cache = st.session_state.setdefault(_TRANSLATION_CACHE_KEY, {})
        if not isinstance(cache, dict):
            cache = {}
            st.session_state[_TRANSLATION_CACHE_KEY] = cache
        try:
            query_en, note = _translate_query_cached(
                cache,
                q,
                provider,
                system=str((parts or {}).get("translate") or ""),
                user_template=str((parts or {}).get("translate_user") or ""),
            )
            return query_en if note == "translated" and query_en else q
        except Exception:
            logger.exception("agent: CKM query translation failed")
            return q

    return _translate


def _build_toolkit(
    ctx: TabContext,
    parts: dict[str, str],
    *,
    on_model_warmup=None,
) -> AgentToolkit:
    cfg = ctx.cfg
    enabled_sources = [
        str(s.name)
        for s in (getattr(ctx, "sources", None) or [])
        if getattr(s, "enabled", True)
    ]
    arch_vocab = st.session_state.get("arch_token_vocab")
    field_vocab = st.session_state.get("field_token_vocab")
    config = AgentSearchConfig(
        keyword_bonus=float(getattr(ctx, "keyword_bonus", 0.5)),
        phrase_bonus=float(getattr(ctx, "phrase_bonus", 0.15)),
        misuse_penalty=float(getattr(ctx, "misuse_penalty", 0.5)),
        weak_match_penalty=float(getattr(ctx, "weak_match_penalty", 0.25)),
        enable_misuse_penalty=bool(getattr(ctx, "enable_misuse_penalty", True)),
        enable_weak_match_penalty=bool(getattr(ctx, "enable_weak_match_penalty", True)),
        strictness=float(getattr(ctx, "auto_strictness", 0.6)),
        max_results=int(getattr(ctx, "max_results", 10)),
        sim_floor=float(getattr(ctx, "sim_floor", 0.30)),
        sim_floor_pure=float(getattr(ctx, "sim_floor_pure", 0.55)),
        sim_floor_pure_cross=float(getattr(ctx, "sim_floor_pure_cross", 0.30)),
        simi_pref_eps=float(getattr(cfg, "simi_pref_eps", 1e-4)),
        arch_token_vocab=set(arch_vocab) if isinstance(arch_vocab, (set, list, tuple)) else set(),
        field_token_vocab=set(field_vocab) if isinstance(field_vocab, (set, list, tuple)) else set(),
    )
    return AgentToolkit(
        docs=getattr(ctx, "docs", None),
        vectors=getattr(ctx, "vectors", None),
        embedder=getattr(ctx, "embedder", None),
        field_docs=getattr(ctx, "field_docs", None),
        field_vectors=getattr(ctx, "field_vectors", None),
        resources=getattr(ctx, "resources", None),
        config=config,
        enabled_sources=enabled_sources,
        source_labels=getattr(ctx, "source_labels", None) or {},
        translate_query=_translate_for_agent(ctx, parts),
        on_model_warmup=on_model_warmup,
    )


def _find_archetype_doc(ctx: TabContext, ref: dict) -> dict | None:
    docs = getattr(ctx, "docs", None) or []
    source = str(ref.get("source") or "").strip().lower()
    file_key = str(ref.get("file") or "")
    base = os.path.basename(file_key.replace("\\", "/")).casefold()
    fallback = None
    for doc in docs:
        doc_source = str(doc.get("source") or "local").strip().lower()
        if source and doc_source != source:
            continue
        doc_file = str(doc.get("file") or "")
        if doc_file == file_key:
            return doc
        if fallback is None and os.path.basename(doc_file.replace("\\", "/")).casefold() == base:
            fallback = doc
    return fallback


def _find_field_doc(ctx: TabContext, ref: dict) -> dict | None:
    docs = getattr(ctx, "field_docs", None) or []
    source = str(ref.get("source") or "").strip().lower()
    file_key = str(ref.get("file") or "")
    at_code = str(ref.get("at_code") or "").strip()
    path = str(ref.get("path") or "").strip()
    fallback = None
    for doc in docs:
        doc_source = str(doc.get("source") or "local").strip().lower()
        if source and doc_source != source:
            continue
        if str(doc.get("file") or "") != file_key:
            continue
        if at_code and str(doc.get("at_code") or "").strip() != at_code:
            continue
        if path and str(doc.get("path") or "").strip() == path:
            return doc
        if fallback is None:
            fallback = doc
    return fallback


def _render_archetype_context(doc: dict, ctx: TabContext, parts: dict[str, str]) -> None:
    source = str(doc.get("source") or "local").lower()
    text = str(doc.get("full_context") or "")[:_MAX_SOURCE_CONTEXT_CHARS]
    if source == "ckm" and ctx is not None:
        render_context_with_translation(
            text,
            [],
            [],
            cache_key=f"agent:arch:{source}:{doc.get('file') or ''}",
            ctx=ctx,
            prompts=parts,
        )
    else:
        st.html(highlight_matches_html(text, [], []))


def _field_header_line(doc: dict) -> str:
    path = doc.get("path") or doc.get("field", "")
    field_name = str(doc.get("field") or "").strip()
    if not field_name:
        field_name = (str(path).split("/")[-1] if path else "").strip()
    at_code = str(doc.get("at_code") or "").strip()
    vt = doc.get("value_types")
    dv_types = (
        [str(x) for x in vt if str(x).startswith("DV_")]
        if isinstance(vt, list)
        else []
    )
    rm_type = str(doc.get("rm_type") or "")
    type_s = ", ".join(dv_types) if dv_types else (rm_type or "—")
    values, units = extract_values_and_units(doc)
    extras: list[str] = []
    if units:
        extras.append("ед.: " + ", ".join(units))
    if values:
        extras.append("значения: " + "; ".join(values[:8]))
    extra_s = (" | " + " | ".join(extras)) if extras else ""
    return f"{field_name or '—'} ({at_code}) [{type_s}]{extra_s}"


def _render_field_context(
    doc: dict,
    *,
    ctx: TabContext,
    parts: dict[str, str],
    archetype_by_key: dict,
    archetype_by_file: dict,
) -> None:
    field_name = str(doc.get("field") or "").strip()
    at_code = str(doc.get("at_code") or "").strip()
    file_key = str(doc.get("file") or "")
    source = str(doc.get("source") or "local").strip().lower()
    arch = (archetype_by_key or {}).get((source, file_key)) or (
        archetype_by_file or {}
    ).get(file_key)
    if arch:
        full = str(arch.get("full_context") or "")
        text = full[:_MAX_SOURCE_CONTEXT_CHARS]
        focus = _field_block_span(full, at_code, field_name)
        cache_key = f"agent:field:{source}:{file_key}:{at_code}:{field_name}"
        if source == "ckm" and ctx is not None:
            render_context_with_translation(
                text,
                [],
                [],
                focus_span=focus,
                cache_key=cache_key,
                ctx=ctx,
                prompts=parts,
            )
        else:
            st.html(highlight_matches_html(text, [], [], focus_span=focus))
        return
    text = str(doc.get("text") or "")[:_MAX_SOURCE_TEXT_CHARS]
    cache_key = f"agent:fieldtext:{source}:{file_key}:{at_code}"
    if source == "ckm" and ctx is not None:
        render_context_with_translation(
            text,
            [],
            [],
            cache_key=cache_key,
            ctx=ctx,
            prompts=parts,
        )
    else:
        st.html(highlight_matches_html(text, [], []))


def _render_source_ref(
    ref: dict,
    *,
    ctx: TabContext,
    parts: dict[str, str],
    archetype_by_key: dict,
    archetype_by_file: dict,
    card_key: str,
) -> None:
    kind = str(ref.get("kind") or "")
    if kind == "field":
        doc = _find_field_doc(ctx, ref)
        if doc is None:
            with st.container(border=True, key=card_key):
                st.caption(
                    "Источник не найден в текущем индексе: "
                    f"{ref.get('archetype_id') or ref.get('file')} "
                    f"({ref.get('at_code') or '—'})"
                )
            return
        fn = os.path.basename(str(doc.get("file") or ""))
        if fn.lower().endswith(".adl"):
            fn = fn[:-4]
        with st.container(border=True, key=card_key):
            st.code(fn, language=None)
            st.code(_field_header_line(doc), language=None)
            _render_field_context(
                doc,
                ctx=ctx,
                parts=parts,
                archetype_by_key=archetype_by_key,
                archetype_by_file=archetype_by_file,
            )
        return

    if kind == "archetype":
        doc = _find_archetype_doc(ctx, ref)
        if doc is None:
            with st.container(border=True, key=card_key):
                st.caption(
                    "Источник не найден в текущем индексе: "
                    f"{ref.get('id') or ref.get('file') or '—'}"
                )
            return
        fn = os.path.basename(str(doc.get("file") or ""))
        if fn.lower().endswith(".adl"):
            fn = fn[:-4]
        with st.container(border=True, key=card_key):
            st.code(fn, language=None)
            _render_archetype_context(doc, ctx, parts)
        return

    with st.container(border=True, key=card_key):
        st.caption(
            f"Неизвестный тип источника: {kind or '—'} "
            f"({json.dumps(ref, ensure_ascii=False)})"
        )


def _source_tab_label(index: int, ref: dict) -> str:
    kind = str(ref.get("kind") or "")
    source = str(ref.get("source") or "local").strip().lower()
    source_label = {"ckm": "CKM", "local": "local"}.get(source, source.upper())
    if kind == "field":
        name = str(ref.get("field") or ref.get("archetype_id") or "поле")
        at_code = str(ref.get("at_code") or "").strip()
        if at_code:
            name = f"{name} ({at_code})"
    elif kind == "archetype":
        name = str(ref.get("id") or os.path.basename(str(ref.get("file") or "")))
        name = name or "архетип"
    else:
        name = kind or "источник"
    label = f"{index + 1}. {name} · {source_label}"
    if len(label) > 44:
        label = label[:43].rstrip() + "…"
    return label


def _render_source_safe(
    ref: dict,
    *,
    ctx: TabContext,
    parts: dict[str, str],
    archetype_by_key: dict,
    archetype_by_file: dict,
    card_key: str,
) -> None:
    try:
        _render_source_ref(
            ref,
            ctx=ctx,
            parts=parts,
            archetype_by_key=archetype_by_key,
            archetype_by_file=archetype_by_file,
            card_key=card_key,
        )
    except Exception:
        logger.exception("agent: cannot render source %r", ref)
        st.caption(f"Не удалось показать источник: {ref.get('file') or ref}")


def _render_sources(
    sources: list[dict],
    ctx: TabContext,
    parts: dict[str, str],
    *,
    message_key: str,
) -> None:
    if not sources:
        st.caption("Ответ без опоры на базу: источники не использованы.")
        return
    valid = [ref for ref in sources if isinstance(ref, dict)]
    if not valid:
        st.caption("Ответ без опоры на базу: источники не использованы.")
        return
    archetype_by_key, archetype_by_file = _archetype_lookup(
        getattr(ctx, "docs", None) or []
    )
    # Один уровень раскрытия: внутри «Источников» — карточки без вложенных
    # expander'ов (иначе интерфейс выглядел как двойное раскрытие).
    with st.expander(
        f"Источники ({len(valid)})",
        expanded=False,
        key=f"agent_sources_expander_{message_key}",
    ):
        if len(valid) == 1:
            _render_source_safe(
                valid[0],
                ctx=ctx,
                parts=parts,
                archetype_by_key=archetype_by_key,
                archetype_by_file=archetype_by_file,
                card_key=f"agent_source_card_{message_key}_0",
            )
            return
        labels = [_source_tab_label(i, ref) for i, ref in enumerate(valid)]
        tabs = st.tabs(labels, key=f"agent_sources_tabs_{message_key}")
        for index, (ref, tab) in enumerate(zip(valid, tabs)):
            with tab:
                _render_source_safe(
                    ref,
                    ctx=ctx,
                    parts=parts,
                    archetype_by_key=archetype_by_key,
                    archetype_by_file=archetype_by_file,
                    card_key=f"agent_source_card_{message_key}_{index}",
                )


def _render_messages(
    ctx: TabContext,
    parts: dict[str, str],
    *,
    messages: list[dict],
    chat_id: str,
) -> None:
    for position, message in enumerate(messages or []):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        content = str(message.get("content") or "")
        if role not in ("user", "assistant") or not content:
            continue
        message_key = f"{chat_id}_{position}"
        with st.container(key=f"agent_chatmsg_{message_key}_{role}"):
            with st.chat_message(role):
                if role == "assistant":
                    st.markdown(highlight_refs_markdown(content))
                    _render_sources(
                        list(message.get("sources") or []),
                        ctx,
                        parts,
                        message_key=message_key,
                    )
                else:
                    st.markdown(content)


def _history_from_messages(messages: list[dict]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        content = str(message.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            out.append({"role": role, "content": content})
    return out


def _render_scroll_iframe(chat_id: str) -> None:
    """Инъекция JS автоскролла; уникальный комментарий заставляет скрипт
    перезапускаться на каждом rerun Streamlit."""
    if "_agent_scroll_token" not in st.session_state:
        st.session_state["_agent_scroll_token"] = uuid.uuid4().hex
    seq = int(st.session_state.get("_agent_scroll_seq") or 0) + 1
    st.session_state["_agent_scroll_seq"] = seq
    token = st.session_state["_agent_scroll_token"]
    script = _AGENT_SCROLL_JS.replace("__CHAT_ID__", str(chat_id))
    st.iframe(
        f"{script}\n<!-- agent-scroll-{token}-{seq} -->",
        height=1,
    )


def _render_agent_sidebar() -> None:
    chats = sessions.get_chats(st.session_state)
    active_id = sessions.get_active_chat_id(st.session_state)
    active_messages = sessions.get_active_messages(st.session_state)
    with st.sidebar:
        with st.container(key="agent_chat_sidebar"):
            st.markdown(
                '<div class="agent-sidebar-title">Чаты</div>',
                unsafe_allow_html=True,
            )
            st.button(
                "Новый чат",
                key="agent_new_chat_btn",
                use_container_width=True,
                disabled=not bool(active_messages),
                on_click=start_new_agent_chat,
            )
            if chats:
                st.caption(
                    f"Последние чаты: {len(chats)} из {sessions.MAX_AGENT_CHATS}"
                )
                for chat in chats:
                    title = str(chat.get("title") or sessions.DEFAULT_CHAT_TITLE)
                    is_active = chat["id"] == active_id
                    st.button(
                        title,
                        key=f"agent_chat_open_{chat['id']}",
                        use_container_width=True,
                        type="primary" if is_active else "secondary",
                        on_click=switch_agent_chat,
                        args=(chat["id"],),
                        help=title,
                    )
            else:
                st.caption(
                    "История чатов этой сессии появится здесь (до 10)."
                )


def render_agent_view(ctx: TabContext) -> None:
    """Рисует полноэкранный чат агентского режима (без вкладок поиска)."""
    _ensure_state()
    st.markdown(AGENT_CHAT_CSS, unsafe_allow_html=True)
    _render_agent_sidebar()
    with st.container(key="agent_chat_page"):
        _render_agent_chat(ctx)


def _render_agent_chat(ctx: TabContext) -> None:
    parts = prompts_from_session()
    prompt_ready = bool(str(parts.get(AGENT_PROMPT_KEY) or "").strip())
    llm_ready = not (getattr(ctx, "llm_setup_msg", "") or ctx.llm_provider is None)
    input_disabled = not llm_ready or not prompt_ready
    active_chat_id = sessions.get_active_chat_id(st.session_state)
    messages = sessions.get_active_messages(st.session_state)

    st.subheader("ИИ-помощник (alpha)")
    st.caption(
        "Экспериментальный режим: ИИ сам ищет архетипы и поля в базе "
        "и показывает использованные источники. Используется ИИ Соцблока. "
        "Требуется запущенный OpenVPN. ИИ может ошибаться. "
        "Финальное решение за вами."
    )

    if not llm_ready:
        st.warning(
            "Для агентского режима нужен провайдер «ИИ Соцблока» "
            "(OpenAI-совместимый API с нативным tool calling). "
            + (
                ctx.llm_setup_msg
                or "LLM не настроена: проверьте настройки LLM в dev-режиме или config/."
            )
        )
    if not prompt_ready:
        st.warning(
            "Для ИИ-помощника не задан системный промпт: добавьте ключ "
            "«agent_system» в config/prompts.json (dev-режим → «Промпты»)."
        )

    error = str(st.session_state.get(AGENT_ERROR_KEY) or "").strip()
    if error:
        st.error(error)
        if getattr(ctx, "dev_mode", False) and st.session_state.get(AGENT_ERROR_DETAILS_KEY):
            with st.expander(
                "Подробнее (для диагностики)",
                expanded=False,
                key="agent_error_details_expander",
            ):
                st.text(str(st.session_state.get(AGENT_ERROR_DETAILS_KEY) or "")[:4000])

    if not messages:
        st.caption(
            "Например: «Какой архетип подходит для температуры тела?» или "
            "«Какое поле хранит систолическое артериальное давление?»."
        )

    with st.container(key="agent_chat_history"):
        _render_messages(ctx, parts, messages=messages, chat_id=active_chat_id)
        pending_slot = st.empty()
        warmup_slot = st.empty()
        status_slot = st.empty()
        thinking_slot = st.empty()
    _render_scroll_iframe(active_chat_id)

    user_q = st.chat_input(
        "Спросите про архетипы и поля…",
        key="agent_input",
        max_chars=4000,
        disabled=input_disabled,
    )
    if user_q is None:
        return
    question = str(user_q or "").strip()
    if not question:
        return

    history = _history_from_messages(messages)
    messages = sessions.get_active_messages(st.session_state)
    messages.append({"role": "user", "content": question})
    sessions.save_chat_messages(st.session_state, active_chat_id, messages)
    st.session_state[AGENT_ERROR_KEY] = ""
    st.session_state[AGENT_ERROR_DETAILS_KEY] = ""
    with pending_slot.container():
        with st.container(key="agent_chatmsg_pending_user"):
            with st.chat_message("user"):
                st.markdown(question)

    def _on_event(event: dict) -> None:
        kind = str(event.get("type") or "")
        if kind == "model_warmup":
            render_warmup_notice(warmup_slot)
        elif kind == "tool_start":
            name = str(event.get("name") or "")
            label = _TOOL_STATUS.get(name, "Вызываю инструмент…")
            status_slot.markdown(f"_{label}_")
        elif kind == "tool_end":
            if getattr(ctx.embedder, "is_loaded", False):
                warmup_slot.empty()
        elif kind == "finalizing":
            status_slot.markdown("_Формирую итоговый ответ…_")

    try:
        toolkit = _build_toolkit(
            ctx,
            parts,
            on_model_warmup=lambda: _on_event({"type": "model_warmup"}),
        )
        with thinking_slot.container():
            with st.spinner("ИИ-помощник думает…"):
                result = run_agent(
                    question=question,
                    history=history,
                    prompts=parts,
                    provider=ctx.llm_provider,
                    toolkit=toolkit,
                    on_event=_on_event,
                )
        store_last_usage("agent", ctx.llm_provider)
        saved_messages = sessions.get_chat_messages(st.session_state, active_chat_id)
        saved_messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "sources": list(result.sources or []),
            }
        )
        sessions.save_chat_messages(
            st.session_state, active_chat_id, saved_messages
        )
    except PromptConfigError as e:
        st.session_state[AGENT_ERROR_KEY] = e.user_message
    except LLMError as e:
        logger.warning("agent LLM request failed: %s", e.user_message)
        st.session_state[AGENT_ERROR_KEY] = e.user_message
        st.session_state[AGENT_ERROR_DETAILS_KEY] = str(getattr(e, "details", "") or "")
    except AgentError as e:
        st.session_state[AGENT_ERROR_KEY] = e.user_message
        st.session_state[AGENT_ERROR_DETAILS_KEY] = str(e.details or "")
    except Exception as e:
        logger.exception("agent request failed")
        st.session_state[AGENT_ERROR_KEY] = f"Не удалось получить ответ: {e}"
        st.session_state[AGENT_ERROR_DETAILS_KEY] = ""
    st.rerun()
