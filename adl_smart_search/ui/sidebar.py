"""Настройки разработчика (индексация, поиск, LLM) — блок над разделами."""

import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

import streamlit as st

from adl_smart_search.config import AppConfig, from_env
from adl_smart_search.corp_catalog import catalog_providers
from adl_smart_search.index_build_info import save_kind_build_info
from adl_smart_search.index_cache import clear_index_cache
from adl_smart_search.index_files import (
    CKM_SOURCE,
    LOCAL_SOURCE,
    index_filenames,
    index_kind_files_exist,
    source_index_dir,
)
from adl_smart_search.prompts import (
    PROMPT_LABELS,
    PROMPT_PART_KEYS,
    PromptConfigError,
    load_prompts,
    prompts_path,
    save_prompts,
)
from adl_smart_search.ui.context import prompts_from_session
from adl_smart_search.ui.indexing import (
    build_archetype_index_with_progress,
    build_field_index_with_progress,
    delete_archetype_index_files,
    delete_field_index_files,
)
from adl_smart_search.ui.llm_provider import load_ui_catalog
from adl_smart_search.ui.settings import (
    LLM_SETTINGS_TYPES,
    LLM_UI_DEFAULTS,
    SEARCH_SETTINGS_TYPES,
    index_last_built_label,
    load_llm_settings,
    load_settings,
    save_llm_settings,
    save_settings,
)
from adl_smart_search.ui.sidebar_llm import render_llm_settings

logger = logging.getLogger(__name__)


def corp_provider_options(cfg) -> list[str]:
    """Список провайдеров: ENV ADL_CORP_PROVIDERS или из каталога (пустой = ручной ввод)."""
    if (getattr(cfg, "corp_providers", "") or "").strip():
        return [""] + [p.strip() for p in cfg.corp_providers.split(",") if p.strip()]
    return [""] + catalog_providers(load_ui_catalog(cfg))


@dataclass
class SidebarState:
    adl_dir: str
    index_dir: str
    ckm_adl_dir: str
    auto_strictness: float
    keyword_bonus: float
    phrase_bonus: float
    misuse_penalty: float
    weak_match_penalty: float
    enable_misuse_penalty: bool
    enable_weak_match_penalty: bool
    max_results: int
    sim_floor: float
    sim_floor_pure: float
    llm_mode: str
    ollama_model: str
    ollama_base_url: str
    api_kind: str
    chat_provider: str
    api_base_url: str
    api_key: str
    api_model: str
    openai_base_url: str
    openai_api_key: str
    openai_model: str
    corp_provider: str
    corp_model_kwargs_json: str
    corp_poll_timeout_s: int
    corp_poll_interval_s: float
    corp_use_temperature: bool
    corp_temperature: float
    corp_use_max_tokens: bool
    corp_max_tokens: int
    corp_use_top_p: bool
    corp_top_p: float
    corp_use_top_k: bool
    corp_top_k: int
    corp_use_enable_thinking: bool
    corp_enable_thinking: bool
    corp_use_presence_penalty: bool
    corp_presence_penalty: float
    corp_use_repetition_penalty: bool
    corp_repetition_penalty: float
    corp_aux_use_temperature: bool
    corp_aux_temperature: float
    corp_aux_use_max_tokens: bool
    corp_aux_max_tokens: int
    corp_aux_use_top_p: bool
    corp_aux_top_p: float
    corp_aux_use_top_k: bool
    corp_aux_top_k: int
    corp_aux_use_enable_thinking: bool
    corp_aux_enable_thinking: bool
    corp_aux_use_presence_penalty: bool
    corp_aux_presence_penalty: float
    corp_aux_use_repetition_penalty: bool
    corp_aux_repetition_penalty: float
    gigachat_credentials: str
    gigachat_scope: str
    gigachat_model: str
    gigachat_base_url: str
    gigachat_ca_bundle_file: str
    gigachat_verify_ssl_certs: bool
    gigachat_timeout_s: float
    gigachat_temperature: float
    gigachat_max_tokens: int
    gigachat_context_window: int
    llm_aux_model_enabled: bool
    ollama_aux_model: str
    api_aux_model: str
    openai_aux_model: str
    corp_aux_provider: str
    corp_aux_model_kwargs_json: str
    gigachat_aux_model: str

    def apply_to_cfg(self, cfg: AppConfig) -> None:
        cfg.adl_dir = self.adl_dir
        cfg.preferred_lang = cfg.preferred_lang or "ru"
        cfg.index_dir = self.index_dir
        cfg.ckm_adl_dir = self.ckm_adl_dir
        cfg.keyword_bonus = self.keyword_bonus
        cfg.phrase_bonus = self.phrase_bonus
        cfg.misuse_penalty = self.misuse_penalty
        cfg.weak_match_penalty = self.weak_match_penalty
        cfg.enable_misuse_penalty = self.enable_misuse_penalty
        cfg.enable_weak_match_penalty = self.enable_weak_match_penalty
        cfg.max_results = int(self.max_results)
        cfg.sim_floor = float(self.sim_floor)
        cfg.sim_floor_pure = float(self.sim_floor_pure)
        cfg.simi_pref_eps = float(os.getenv("ADL_SIMI_PREF_EPS", str(cfg.simi_pref_eps)))
        cfg.llm_mode = self.llm_mode
        cfg.ollama_model = self.ollama_model
        cfg.ollama_base_url = self.ollama_base_url
        cfg.ollama_use_temperature = bool(st.session_state.get("ollama_use_temperature", cfg.ollama_use_temperature))
        cfg.ollama_temperature = float(st.session_state.get("ollama_temperature", cfg.ollama_temperature))
        cfg.ollama_use_top_p = bool(st.session_state.get("ollama_use_top_p", cfg.ollama_use_top_p))
        cfg.ollama_top_p = float(st.session_state.get("ollama_top_p", cfg.ollama_top_p))
        cfg.ollama_use_repeat_penalty = bool(
            st.session_state.get("ollama_use_repeat_penalty", cfg.ollama_use_repeat_penalty)
        )
        cfg.ollama_repeat_penalty = float(st.session_state.get("ollama_repeat_penalty", cfg.ollama_repeat_penalty))
        cfg.ollama_use_num_predict = bool(st.session_state.get("ollama_use_num_predict", cfg.ollama_use_num_predict))
        cfg.ollama_num_predict = int(st.session_state.get("ollama_num_predict", cfg.ollama_num_predict))
        cfg.api_base_url = self.api_base_url
        cfg.api_key = self.api_key
        cfg.api_model = self.api_model
        cfg.openai_base_url = self.openai_base_url
        cfg.openai_api_key = self.openai_api_key
        cfg.openai_model = self.openai_model
        cfg.api_kind = self.api_kind
        cfg.chat_provider = self.chat_provider
        cfg.corp_provider = self.corp_provider
        cfg.corp_model_kwargs_json = self.corp_model_kwargs_json
        cfg.corp_poll_timeout_s = int(self.corp_poll_timeout_s)
        cfg.corp_poll_interval_s = float(self.corp_poll_interval_s)
        cfg.corp_use_temperature = bool(self.corp_use_temperature)
        cfg.corp_temperature = float(self.corp_temperature)
        cfg.corp_use_max_tokens = bool(self.corp_use_max_tokens)
        cfg.corp_max_tokens = int(self.corp_max_tokens)
        cfg.corp_use_top_p = bool(self.corp_use_top_p)
        cfg.corp_top_p = float(self.corp_top_p)
        cfg.corp_use_top_k = bool(self.corp_use_top_k)
        cfg.corp_top_k = int(self.corp_top_k)
        cfg.corp_use_enable_thinking = bool(self.corp_use_enable_thinking)
        cfg.corp_enable_thinking = bool(self.corp_enable_thinking)
        cfg.corp_use_presence_penalty = bool(self.corp_use_presence_penalty)
        cfg.corp_presence_penalty = float(self.corp_presence_penalty)
        cfg.corp_use_repetition_penalty = bool(self.corp_use_repetition_penalty)
        cfg.corp_repetition_penalty = float(self.corp_repetition_penalty)
        cfg.corp_aux_use_temperature = bool(self.corp_aux_use_temperature)
        cfg.corp_aux_temperature = float(self.corp_aux_temperature)
        cfg.corp_aux_use_max_tokens = bool(self.corp_aux_use_max_tokens)
        cfg.corp_aux_max_tokens = int(self.corp_aux_max_tokens)
        cfg.corp_aux_use_top_p = bool(self.corp_aux_use_top_p)
        cfg.corp_aux_top_p = float(self.corp_aux_top_p)
        cfg.corp_aux_use_top_k = bool(self.corp_aux_use_top_k)
        cfg.corp_aux_top_k = int(self.corp_aux_top_k)
        cfg.corp_aux_use_enable_thinking = bool(self.corp_aux_use_enable_thinking)
        cfg.corp_aux_enable_thinking = bool(self.corp_aux_enable_thinking)
        cfg.corp_aux_use_presence_penalty = bool(self.corp_aux_use_presence_penalty)
        cfg.corp_aux_presence_penalty = float(self.corp_aux_presence_penalty)
        cfg.corp_aux_use_repetition_penalty = bool(self.corp_aux_use_repetition_penalty)
        cfg.corp_aux_repetition_penalty = float(self.corp_aux_repetition_penalty)
        cfg.gigachat_credentials = self.gigachat_credentials
        cfg.gigachat_scope = self.gigachat_scope
        cfg.gigachat_model = self.gigachat_model
        cfg.gigachat_base_url = self.gigachat_base_url
        cfg.gigachat_ca_bundle_file = self.gigachat_ca_bundle_file
        cfg.gigachat_verify_ssl_certs = bool(self.gigachat_verify_ssl_certs)
        cfg.gigachat_timeout_s = float(self.gigachat_timeout_s)
        cfg.gigachat_temperature = float(self.gigachat_temperature)
        cfg.gigachat_max_tokens = int(self.gigachat_max_tokens)
        cfg.gigachat_context_window = int(self.gigachat_context_window)
        cfg.llm_aux_model_enabled = bool(self.llm_aux_model_enabled)
        cfg.ollama_aux_model = self.ollama_aux_model
        cfg.api_aux_model = self.api_aux_model
        cfg.openai_aux_model = self.openai_aux_model
        cfg.corp_aux_provider = self.corp_aux_provider
        cfg.corp_aux_model_kwargs_json = self.corp_aux_model_kwargs_json
        cfg.gigachat_aux_model = self.gigachat_aux_model


def _run_folder_dialog(description: str) -> str:
    """Открывает системный диалог выбора папки и возвращает Unicode-путь.

    PowerShell 5.1 при перенаправлении stdout на русской Windows отдаёт путь
    в OEM-кодировке (CP866), поэтому явно переключаем его на UTF-8 и читаем
    вывод с той же кодировкой.
    """
    ps = rf"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms | Out-Null
$dlg = New-Object System.Windows.Forms.FolderBrowserDialog
$dlg.Description = "{description}"
$dlg.ShowNewFolderButton = $false
if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{
  Write-Output $dlg.SelectedPath
}}
"""
    p = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if p.returncode != 0:
        return ""
    return (p.stdout or "").strip()


def browse_dir(session_key: str = "adl_dir", description: str = "Выберите папку") -> None:
    # Важно:
    # - tkinter диалоги часто падают в Streamlit с "main thread is not in main loop"
    #   (callback выполняется не в GUI main thread).
    # - Поэтому на Windows используем FolderBrowserDialog через отдельный pwsh-процесс.
    try:
        path = ""
        if sys.platform.startswith("win"):
            path = _run_folder_dialog(description)
        if path:
            st.session_state[session_key] = path
            return
    except Exception as e:
        st.warning(f"Не удалось открыть диалог выбора папки: {e}")
        logger.warning("browse_dir: folder dialog failed: %s", e)


def browse_adl_dir() -> None:
    browse_dir("adl_dir", "Выберите папку с .adl")


def _reload_merged_indexes(cfg: AppConfig, adl_dir: str, index_dir: str, ckm_adl_dir: str):
    """После пересборки сбрасывает общий кэш индексов.

    Сами данные загрузятся в app.py на следующем rerun; в session_state копий
    больше нет, поэтому старый набор освобождается.
    """
    clear_index_cache()
    return None


def _record_build_info(index_root: str, source: str, kind: str, cfg: AppConfig, embed_dim: int = 0) -> None:
    from adl_smart_search.index_store import INDEX_FORMAT_VERSION, PARSER_VERSION

    save_kind_build_info(
        index_root,
        source,
        kind,
        parser_version=PARSER_VERSION,
        index_format_version=INDEX_FORMAT_VERSION,
        embed_model=cfg.embed_model_name,
        embed_dim=embed_dim,
    )


def _rebuild_kind(
    adl_dir: str,
    index_dir: str,
    kind: str,
    cfg: AppConfig,
    source: str = LOCAL_SOURCE,
    full: bool = False,
    record_build_info: bool = True,
):
    """Пересобирает индекс одного вида (archetype/field) с прогресс-баром.

    full=False — инкрементально (файлы не удаляются, пересчитываются только изменившиеся .adl).
    full=True — полная пересборка: файлы индекса сначала удаляются.
    """
    if full:
        if kind == "archetype":
            delete_archetype_index_files(index_dir)
        else:
            delete_field_index_files(index_dir)
    if kind == "archetype":
        docs, vectors = build_archetype_index_with_progress(
            adl_dir=adl_dir,
            preferred_lang=cfg.preferred_lang or "ru",
            index_dir=index_dir,
            embed_model_name=cfg.embed_model_name,
            source=source,
        )
    else:
        docs, vectors = build_field_index_with_progress(
            adl_dir=adl_dir,
            preferred_lang=cfg.preferred_lang or "ru",
            index_dir=index_dir,
            embed_model_name=cfg.embed_model_name,
            source=source,
        )
    if record_build_info:
        embed_dim = int(getattr(vectors, "shape", (0, 0))[1]) if getattr(vectors, "ndim", 0) == 2 else 0
        _record_build_info(os.path.dirname(index_dir), source, kind, cfg, embed_dim)
    return docs, vectors


# (подпись строки, подпись кнопки-иконки)
INDEX_ROWS = (
    ("Локальная база — архетипы", LOCAL_SOURCE, "archetype", "Индексировать архетипы локальной базы"),
    ("Локальная база — поля", LOCAL_SOURCE, "field", "Индексировать поля локальной базы"),
    ("CKM — архетипы", CKM_SOURCE, "archetype", "Индексировать архетипы CKM"),
    ("CKM — поля", CKM_SOURCE, "field", "Индексировать поля CKM"),
)


@st.dialog("Полная пересборка индексов", width="small")
def _full_rebuild_dialog() -> None:
    st.write(
        "Индексы архетипов и полей для локальной базы и CKM будут собраны заново. "
        "Это может занять несколько минут — не закрывайте вкладку. "
        "Старые индексы останутся на месте, пока новые не будут готовы."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Отмена", use_container_width=True):
            st.session_state["full_rebuild_open"] = False
            st.rerun()
    with c2:
        if st.button("Пересобрать", type="primary", use_container_width=True):
            st.session_state["full_rebuild_confirm"] = True
            st.session_state["full_rebuild_open"] = False
            st.rerun()


def _run_full_rebuild(cfg: AppConfig, adl_dir: str, ckm_adl_dir: str, index_dir: str) -> bool:
    """Полная пересборка всех индексов; старые файлы заменяются только после успеха."""
    st.toast("Полная пересборка индексов запущена", icon="⏳")
    ok = True
    local_dir = (adl_dir or "").strip()
    ckm_dir = (ckm_adl_dir or "").strip()
    plan = (
        (LOCAL_SOURCE, local_dir, source_index_dir(index_dir, LOCAL_SOURCE),
         bool(local_dir) and os.path.isdir(local_dir)),
        (CKM_SOURCE, ckm_dir, source_index_dir(index_dir, CKM_SOURCE),
         bool(ckm_dir) and os.path.isdir(ckm_dir)),
    )
    for src_name, src_adl, idx_dir, src_ok in plan:
        if not src_ok:
            st.info(f"Источник {src_name}: полная пересборка пропущена (нет папки с .adl).")
            continue
        os.makedirs(idx_dir, exist_ok=True)
        tmp_dir = os.path.join(idx_dir, ".rebuild_tmp")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(tmp_dir, exist_ok=True)
        dims: dict[str, int] = {}
        try:
            for kind in ("archetype", "field"):
                title = next(t for t, s, k, _ in INDEX_ROWS if s == src_name and k == kind)
                with st.spinner(f"Полная пересборка: {title}..."):
                    docs, vectors = _rebuild_kind(
                        src_adl,
                        tmp_dir,
                        kind,
                        cfg,
                        source=src_name,
                        full=False,
                        record_build_info=False,
                    )
                dims[kind] = (
                    int(getattr(vectors, "shape", (0, 0))[1])
                    if getattr(vectors, "ndim", 0) == 2
                    else 0
                )
                st.success(f"Готово: {title} = {len(docs)}")
            # Старые файлы не трогаем, пока оба новых индекса не собраны.
            for kind in ("archetype", "field"):
                for fn in index_filenames(kind):
                    src_path = os.path.join(tmp_dir, fn)
                    dst_path = os.path.join(idx_dir, fn)
                    if os.path.exists(src_path):
                        os.replace(src_path, dst_path)
                _record_build_info(index_dir, src_name, kind, cfg, dims.get(kind, 0))
        except Exception as e:
            logger.exception("full rebuild failed for %s", src_name)
            ok = False
            st.error(
                f"Полная пересборка {src_name} не удалась: {e}. "
                "Проверьте индекс и при необходимости повторите."
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    _reload_merged_indexes(cfg, adl_dir, index_dir, ckm_adl_dir)
    return ok


def _render_index_error_highlight(err_local: bool, err_ckm: bool) -> None:
    """Красная подсветка обязательных полей папок, если индекс не запущен из-за пустой папки."""
    rules = []
    for key, on in (("adl_dir", err_local), ("ckm_adl_dir", err_ckm)):
        if not on:
            continue
        rules.append(
            f".st-key-{key} [data-testid='stBaseInput']{{border:2px solid #ff4b4b !important;"
            f"border-radius:6px;box-shadow:0 0 0 1px rgba(255,75,75,.35) !important;}}"
        )
    if rules:
        st.markdown(f"<style>{' '.join(rules)}</style>", unsafe_allow_html=True)


def _state_from_config(cfg: AppConfig, settings: dict) -> SidebarState:
    """Состояние без виджетов — для пользовательского режима (значения из env/settings)."""
    return SidebarState(
        adl_dir=(settings.get("adl_dir") or cfg.adl_dir or ""),
        index_dir=(cfg.index_dir or settings.get("index_dir") or ""),
        ckm_adl_dir=(settings.get("ckm_adl_dir") or cfg.ckm_adl_dir or ""),
        auto_strictness=float(settings.get("auto_strictness", cfg.auto_strictness) or cfg.auto_strictness),
        keyword_bonus=float(cfg.keyword_bonus),
        phrase_bonus=float(cfg.phrase_bonus),
        misuse_penalty=float(cfg.misuse_penalty),
        weak_match_penalty=float(cfg.weak_match_penalty),
        enable_misuse_penalty=bool(cfg.enable_misuse_penalty),
        enable_weak_match_penalty=bool(cfg.enable_weak_match_penalty),
        max_results=int(cfg.max_results),
        sim_floor=float(cfg.sim_floor),
        sim_floor_pure=float(cfg.sim_floor_pure),
        llm_mode=cfg.llm_mode,
        ollama_model=cfg.ollama_model,
        ollama_base_url=cfg.ollama_base_url,
        api_kind=cfg.api_kind,
        chat_provider=cfg.chat_provider,
        api_base_url=cfg.api_base_url,
        api_key=cfg.api_key,
        api_model=cfg.api_model,
        openai_base_url=cfg.openai_base_url,
        openai_api_key=cfg.openai_api_key,
        openai_model=cfg.openai_model,
        corp_provider=cfg.corp_provider,
        corp_model_kwargs_json=cfg.corp_model_kwargs_json,
        corp_poll_timeout_s=int(cfg.corp_poll_timeout_s),
        corp_poll_interval_s=float(cfg.corp_poll_interval_s),
        corp_use_temperature=bool(cfg.corp_use_temperature),
        corp_temperature=float(cfg.corp_temperature),
        corp_use_max_tokens=bool(cfg.corp_use_max_tokens),
        corp_max_tokens=int(cfg.corp_max_tokens),
        corp_use_top_p=bool(cfg.corp_use_top_p),
        corp_top_p=float(cfg.corp_top_p),
        corp_use_top_k=bool(cfg.corp_use_top_k),
        corp_top_k=int(cfg.corp_top_k),
        corp_use_enable_thinking=bool(cfg.corp_use_enable_thinking),
        corp_enable_thinking=bool(cfg.corp_enable_thinking),
        corp_use_presence_penalty=bool(cfg.corp_use_presence_penalty),
        corp_presence_penalty=float(cfg.corp_presence_penalty),
        corp_use_repetition_penalty=bool(cfg.corp_use_repetition_penalty),
        corp_repetition_penalty=float(cfg.corp_repetition_penalty),
        corp_aux_use_temperature=bool(cfg.corp_aux_use_temperature),
        corp_aux_temperature=float(cfg.corp_aux_temperature),
        corp_aux_use_max_tokens=bool(cfg.corp_aux_use_max_tokens),
        corp_aux_max_tokens=int(cfg.corp_aux_max_tokens),
        corp_aux_use_top_p=bool(cfg.corp_aux_use_top_p),
        corp_aux_top_p=float(cfg.corp_aux_top_p),
        corp_aux_use_top_k=bool(cfg.corp_aux_use_top_k),
        corp_aux_top_k=int(cfg.corp_aux_top_k),
        corp_aux_use_enable_thinking=bool(cfg.corp_aux_use_enable_thinking),
        corp_aux_enable_thinking=bool(cfg.corp_aux_enable_thinking),
        corp_aux_use_presence_penalty=bool(cfg.corp_aux_use_presence_penalty),
        corp_aux_presence_penalty=float(cfg.corp_aux_presence_penalty),
        corp_aux_use_repetition_penalty=bool(cfg.corp_aux_use_repetition_penalty),
        corp_aux_repetition_penalty=float(cfg.corp_aux_repetition_penalty),
        gigachat_credentials=cfg.gigachat_credentials,
        gigachat_scope=cfg.gigachat_scope,
        gigachat_model=cfg.gigachat_model,
        gigachat_base_url=cfg.gigachat_base_url,
        gigachat_ca_bundle_file=cfg.gigachat_ca_bundle_file,
        gigachat_verify_ssl_certs=bool(cfg.gigachat_verify_ssl_certs),
        gigachat_timeout_s=float(cfg.gigachat_timeout_s),
        gigachat_temperature=float(cfg.gigachat_temperature),
        gigachat_max_tokens=int(cfg.gigachat_max_tokens),
        gigachat_context_window=int(cfg.gigachat_context_window),
        llm_aux_model_enabled=bool(getattr(cfg, "llm_aux_model_enabled", False)),
        ollama_aux_model=getattr(cfg, "ollama_aux_model", "") or "",
        api_aux_model=getattr(cfg, "api_aux_model", "") or "",
        openai_aux_model=getattr(cfg, "openai_aux_model", "") or "",
        corp_aux_provider=getattr(cfg, "corp_aux_provider", "") or "",
        corp_aux_model_kwargs_json=getattr(cfg, "corp_aux_model_kwargs_json", "") or "{}",
        gigachat_aux_model=getattr(cfg, "gigachat_aux_model", "") or "",
    )


_BLOCK_INDEX_KEYS = ("adl_dir", "ckm_adl_dir")
_LLM_UI_KEYS = ("corp_model_name", "corp_aux_model_name", "corp_context_window")
_PROMPT_SESSION_KEYS = (
    "system_prompt",
    *(f"prompt_{key}" for key in PROMPT_PART_KEYS),
)


def _dev_flash(kind: str, text: str) -> None:
    st.session_state["_dev_settings_msg"] = (kind, text)


def _render_dev_flash() -> None:
    data = st.session_state.pop("_dev_settings_msg", None)
    if not data:
        return
    kind, text = data
    if kind == "error":
        st.error(text)
    else:
        st.success(text)


def _save_settings_block(
    cfg: AppConfig, keys: tuple[str, ...], message: str
) -> None:
    """Записывает ключи одного блока в config/settings.json."""
    config_dir = cfg.config_dir or "."
    payload = dict(load_settings(config_dir))
    for key in keys:
        if key in st.session_state:
            payload[key] = st.session_state[key]
    save_settings(config_dir, payload)
    _dev_flash("ok", message)


def _save_llm_block(cfg: AppConfig) -> None:
    config_dir = cfg.config_dir or "."
    payload = dict(load_llm_settings(config_dir))
    for key in (*LLM_SETTINGS_TYPES, *_LLM_UI_KEYS):
        if key in st.session_state:
            payload[key] = st.session_state[key]
    payload["corp_model_name"] = (
        payload.get("corp_model_name") or LLM_UI_DEFAULTS["corp_model_name"]
    )
    payload["corp_aux_model_name"] = (
        payload.get("corp_aux_model_name") or LLM_UI_DEFAULTS["corp_aux_model_name"]
    )
    payload["corp_context_window"] = (
        int(payload.get("corp_context_window") or 0)
        or LLM_UI_DEFAULTS["corp_context_window"]
    )
    save_llm_settings(config_dir, payload)
    _dev_flash("ok", "Настройки LLM сохранены")


def _save_prompts_block(cfg: AppConfig) -> None:
    try:
        save_prompts(cfg.config_dir or ".", prompts_from_session())
    except PromptConfigError as e:
        _dev_flash("error", str(e))
        return
    except Exception:
        logger.exception("cannot save prompts")
        _dev_flash("error", "Не удалось сохранить промпты.")
        return
    _dev_flash("ok", "Промпты сохранены")


def _reset_settings_block(cfg: AppConfig, keys: tuple[str, ...], message: str) -> None:
    """Сбрасывает черновик блока к значениям конфига (файл не меняется)."""
    values = load_settings(cfg.config_dir)
    for key in keys:
        if key in values:
            st.session_state[key] = values[key]
            continue
        default = getattr(cfg, key, None)
        if default is None:
            st.session_state.pop(key, None)
        else:
            st.session_state[key] = default
    _dev_flash("ok", message)


def _reset_llm_block(cfg: AppConfig) -> None:
    values = load_llm_settings(cfg.config_dir)
    for key in LLM_SETTINGS_TYPES:
        if key in values:
            st.session_state[key] = values[key]
        else:
            default = getattr(cfg, key, None)
            if default is not None:
                st.session_state[key] = default
    for key in _LLM_UI_KEYS:
        st.session_state[key] = values.get(key, LLM_UI_DEFAULTS[key])
    _dev_flash("ok", "Настройки LLM сброшены к конфигу")


def _reset_prompts_block(cfg: AppConfig) -> bool:
    try:
        values = load_prompts(cfg.config_dir or ".")
    except PromptConfigError as e:
        _dev_flash("error", str(e))
        return False
    st.session_state["system_prompt"] = values.get(
        "system_prompt", st.session_state.get("system_prompt", "")
    )
    for key in PROMPT_PART_KEYS:
        st.session_state[f"prompt_{key}"] = values.get(key, "")
    return True


def _capture_baseline(keys) -> dict:
    return {key: st.session_state.get(key) for key in keys}


def _update_baseline(name: str, keys) -> None:
    data = st.session_state.setdefault("_dev_baseline", {})
    data[name] = _capture_baseline(keys)


def _block_is_dirty(name: str, keys) -> bool:
    data = st.session_state.get("_dev_baseline") or {}
    base = data.get(name)
    if base is None:
        return False
    for key in keys:
        if key not in st.session_state:
            continue
        current = st.session_state.get(key)
        if str(current) != str(base.get(key)):
            return True
    return False


def _render_block_actions(
    *,
    label: str,
    dirty: bool,
    save_key: str,
    reset_key: str,
    on_save,
    on_reset,
    save_args: tuple,
    reset_args: tuple,
) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.button(
            "Сохранить",
            key=save_key,
            use_container_width=True,
            on_click=on_save,
            args=save_args,
        )
    with c2:
        st.button(
            "Сбросить",
            key=reset_key,
            use_container_width=True,
            on_click=on_reset,
            args=reset_args,
        )
    if dirty:
        st.caption(
            '<span style="color:#d13438;font-weight:600">'
            f"• {label}: есть несохранённые изменения"
            "</span>",
            unsafe_allow_html=True,
        )


def _save_search_action(cfg: AppConfig) -> None:
    _save_settings_block(
        cfg, tuple(SEARCH_SETTINGS_TYPES), "Настройки поиска сохранены"
    )
    _update_baseline("search", tuple(SEARCH_SETTINGS_TYPES))


def _save_index_action(cfg: AppConfig) -> None:
    _save_settings_block(cfg, _BLOCK_INDEX_KEYS, "Пути индексации сохранены")
    _update_baseline("index", _BLOCK_INDEX_KEYS)


def _save_all_action(cfg: AppConfig) -> None:
    _save_search_action(cfg)
    _save_index_action(cfg)
    _save_llm_block(cfg)
    _update_baseline("llm", (*LLM_SETTINGS_TYPES, *_LLM_UI_KEYS))
    _save_prompts_block(cfg)
    _update_baseline("prompts", _PROMPT_SESSION_KEYS)
    _dev_flash("ok", "Все настройки сохранены")


def _reset_search_action(cfg: AppConfig) -> None:
    _reset_settings_block(
        cfg, tuple(SEARCH_SETTINGS_TYPES), "Настройки поиска сброшены к конфигу"
    )
    _update_baseline("search", tuple(SEARCH_SETTINGS_TYPES))


def _search_factory_defaults(cfg: AppConfig) -> dict:
    """Значения поиска из кода/окружения — без учёта config/settings.json."""
    base = from_env(default_adl_dir=cfg.adl_dir)
    return {key: getattr(base, key) for key in SEARCH_SETTINGS_TYPES}


def _reset_search_defaults_action(cfg: AppConfig) -> None:
    """Черновик поиска → заводские значения из кода (в файл не пишет)."""
    for key, value in _search_factory_defaults(cfg).items():
        st.session_state[key] = value
    _dev_flash(
        "ok",
        "Настройки поиска сброшены к заводским. Нажмите «Сохранить», чтобы записать их в конфиг.",
    )


def _reset_index_action(cfg: AppConfig) -> None:
    _reset_settings_block(cfg, _BLOCK_INDEX_KEYS, "Пути индексации сброшены к конфигу")
    _update_baseline("index", _BLOCK_INDEX_KEYS)


def _reset_llm_action(cfg: AppConfig) -> None:
    _reset_llm_block(cfg)
    _update_baseline("llm", (*LLM_SETTINGS_TYPES, *_LLM_UI_KEYS))


def _reset_prompts_action(cfg: AppConfig) -> None:
    if _reset_prompts_block(cfg):
        _update_baseline("prompts", _PROMPT_SESSION_KEYS)
        _dev_flash("ok", "Промпты сброшены к конфигу")


def _reset_all_action(cfg: AppConfig) -> None:
    """Черновики всех блоков → значения из config/. Файлы не меняются."""
    _reset_settings_block(cfg, tuple(SEARCH_SETTINGS_TYPES), "")
    _reset_settings_block(cfg, _BLOCK_INDEX_KEYS, "")
    _reset_llm_block(cfg)
    _update_baseline("search", tuple(SEARCH_SETTINGS_TYPES))
    _update_baseline("index", _BLOCK_INDEX_KEYS)
    _update_baseline("llm", (*LLM_SETTINGS_TYPES, *_LLM_UI_KEYS))
    if not _reset_prompts_block(cfg):
        _dev_flash(
            "error",
            "Остальные настройки сброшены к конфигу, промпты сбросить не удалось.",
        )
        return
    _update_baseline("prompts", _PROMPT_SESSION_KEYS)
    _dev_flash("ok", "Все настройки сброшены к конфигу")


# Приблизительные размеры поля промпта: ширина сайдбара ~45 символов,
# строка ~20 px. Подстройка статическая — при следующем открытии настроек.
_PROMPT_CHARS_PER_LINE = 45
_PROMPT_LINE_HEIGHT_PX = 20
_PROMPT_FIELD_MIN_HEIGHT = 120
_PROMPT_FIELD_MAX_HEIGHT = 1000

# Точная подгонка высоты полей промптов под содержимое: ширина сайдбара
# меняется, поэтому статическая оценка может промахнуться. Скрипт отрабатывает
# при открытии настроек и при раскрытии блока «Промпты».
_PROMPT_FIELDS_JS = """
<style>html,body{margin:0;padding:0;height:0;overflow:hidden}</style>
<script>
setTimeout(() => {
  try {
    const doc = window.parent.document;
    const box = doc.querySelector('.st-key-prompt_fields');
    if (!box) return;
    const fit = () => {
      for (const ta of box.querySelectorAll('textarea')) {
        // height:auto даёт минимум в 2 строки, поэтому меряем с нулевой высотой.
        ta.style.height = '0px';
        const need = ta.scrollHeight;
        if (!need) continue;
        ta.style.height = Math.min(need + 2, __MAX__) + 'px';
      }
    };
    fit();
    const details = box.closest('details');
    if (details && !details.__adlPromptFit) {
      details.__adlPromptFit = true;
      details.addEventListener('toggle', () => {
        if (details.open) setTimeout(fit, 30);
      });
    }
  } catch (e) {}
}, 120);
</script>
"""


def prompt_field_height(text: str) -> int:
    """Высота text_area под текущий текст промпта (без динамического слежения)."""
    lines = 0
    for line in (text or "").splitlines() or [""]:
        lines += max(1, -(-len(line) // _PROMPT_CHARS_PER_LINE))
    lines = max(1, lines)
    height = _PROMPT_FIELD_MIN_HEIGHT + (lines - 1) * _PROMPT_LINE_HEIGHT_PX
    return max(_PROMPT_FIELD_MIN_HEIGHT, min(_PROMPT_FIELD_MAX_HEIGHT, height))


def render_dev_settings(
    cfg: AppConfig,
    settings: dict,
    dev_mode: bool,
) -> SidebarState:
    """Настройки разработчика в свёрнутом блоке над разделами.

    В пользовательском режиме виджеты не рисуются: значения берутся из env/settings.
    В dev-режиме «Сохранить» пишет в ``config/`` текущего окружения: папку проекта
    при запуске из Python или репозиторий, выбранный при запуске exe.

    Изменения виджетов живут в ``session_state`` как черновик и применяются сразу,
    но в файлы попадают только по кнопке «Сохранить» (или «Сохранить всё»).
    """
    if not dev_mode:
        return _state_from_config(cfg, settings)

    catalog = load_ui_catalog(cfg)
    provider_options = corp_provider_options(cfg)
    # Сохранённый провайдер может отсутствовать в каталоге на этой машине — не теряем его.
    saved_provider = (st.session_state.get("corp_provider") or "").strip()
    if saved_provider and saved_provider not in provider_options:
        provider_options.append(saved_provider)

    if dev_mode:
        done = st.session_state.pop("full_rebuild_done", None)
        if done == "ok":
            st.success("Полная пересборка индексов завершена.")
        elif done == "error":
            st.error(
                "Полная пересборка индексов завершилась с ошибкой. "
                "Подробности в logs/app.log."
            )
    if dev_mode and st.session_state.get("full_rebuild_confirm"):
        st.info(
            "Полная пересборка индексов запущена. Это может занять несколько минут — "
            "не закрывайте вкладку."
        )

    with st.expander("Настройки (dev)", expanded=False):
        _render_dev_flash()
        st.caption(
            "Режим разработчика · изменения применяются сразу, но записываются "
            "в config/ репозитория (или проекта) только по кнопке «Сохранить»."
        )
        c_save, c_reset = st.columns(2)
        with c_save:
            st.button(
                "Сохранить всё",
                use_container_width=True,
                key="save_all_settings_btn",
                help="Записать текущие значения всех блоков в конфиг.",
                on_click=_save_all_action,
                args=(cfg,),
            )
        with c_reset:
            st.button(
                "Сбросить всё",
                use_container_width=True,
                key="reset_all_settings_btn",
                help=(
                    "Вернуть значения всех блоков к config/. Файлы не меняются; "
                    "чтобы записать, нажмите «Сохранить всё»."
                ),
                on_click=_reset_all_action,
                args=(cfg,),
            )

        if dev_mode:
            with st.expander("Индексация", expanded=False):
                st.markdown("**Локальная база архетипов**")
                c_a1, c_a2 = st.columns([5, 2])
                with c_a1:
                    adl_dir = st.text_input(
                        "Папка с .adl",
                        value=(settings.get("adl_dir") or cfg.adl_dir or ""),
                        label_visibility="collapsed",
                        autocomplete="adl_dir",
                        key="adl_dir",
                    )
                with c_a2:
                    st.button("Обзор", use_container_width=True, key="browse_adl_dir_btn", on_click=browse_adl_dir)

                st.markdown("**Архетипы CKM**")
                c_c1, c_c2 = st.columns([5, 2])
                with c_c1:
                    ckm_adl_dir = st.text_input(
                        "Папка CKM",
                        value=(settings.get("ckm_adl_dir") or cfg.ckm_adl_dir or ""),
                        help="Зеркало международной базы архетипов (например, C:/CKM-mirror/local/archetypes).",
                        label_visibility="collapsed",
                        autocomplete="ckm_adl_dir",
                        key="ckm_adl_dir",
                    )
                with c_c2:
                    st.button(
                        "Обзор",
                        use_container_width=True,
                        key="browse_ckm_dir_btn",
                        on_click=browse_dir,
                        args=("ckm_adl_dir", "Выберите папку CKM"),
                    )

                # Убираем выбор языка: работаем только с русскими терминами
                if cfg.repo_root:
                    index_dir = cfg.index_dir
                    st.caption(f"Папка индексов: `{index_dir}` (из подключённого репозитория)")
                else:
                    index_dir = st.text_input(
                        "Папка индексов",
                        value=(settings.get("index_dir") or cfg.index_dir),
                        help="Корень дерева индексов: внутри будут подпапки local/ и ckm/ (обычно: ./data).",
                        autocomplete="index_dir",
                        key="index_dir",
                    )

                local_dir = (adl_dir or "").strip()
                ckm_dir_s = (ckm_adl_dir or "").strip()
                local_folder_ok = bool(local_dir) and os.path.isdir(local_dir)
                ckm_folder_ok = bool(ckm_dir_s) and os.path.isdir(ckm_dir_s)
                local_idx_dir = source_index_dir(index_dir or "./data", LOCAL_SOURCE)
                ckm_idx_dir = source_index_dir(index_dir or "./data", CKM_SOURCE)

                st.markdown("**Индексы**")
                row_clicks: dict[tuple[str, str], bool] = {}
                c_local, c_ckm = st.columns(2)
                for src_name, src_label, src_col in (
                    (LOCAL_SOURCE, "Локальная база", c_local),
                    (CKM_SOURCE, "CKM", c_ckm),
                ):
                    with src_col:
                        st.markdown(f"**{src_label}**")
                        for kind, kind_label in (("archetype", "Архетипы"), ("field", "Поля")):
                            idx_dir = local_idx_dir if src_name == LOCAL_SOURCE else ckm_idx_dir
                            _, _, _, tip = next(
                                row for row in INDEX_ROWS if row[1] == src_name and row[2] == kind
                            )
                            c_btn, c_txt = st.columns([1, 8], vertical_alignment="center")
                            with c_btn:
                                row_clicks[(src_name, kind)] = st.button(
                                    "",
                                    icon=":material/refresh:",
                                    help=f"{tip} (инкрементально)",
                                    key=f"idx_{src_name}_{kind}_btn",
                                    use_container_width=True,
                                )
                            with c_txt:
                                st.caption(f"{kind_label}: {index_last_built_label(idx_dir, kind)}")

                b_all_col, b_full_col = st.columns([1, 1])
                with b_all_col:
                    b_index_all = st.button(
                        "Индексировать всё",
                        use_container_width=True,
                        key="idx_all_btn",
                        type="primary",
                    )
                with b_full_col:
                    b_full_rebuild = st.button(
                        "Полная пересборка…",
                        use_container_width=True,
                        key="idx_full_rebuild_btn",
                    )

                if st.session_state.get("full_rebuild_confirm"):
                    st.session_state["full_rebuild_confirm"] = False
                    st.session_state.pop("full_rebuild_done", None)
                    st.info(
                        "Полная пересборка индексов запущена. Это может занять несколько минут — "
                        "не закрывайте вкладку."
                    )
                    ok = _run_full_rebuild(cfg, adl_dir, ckm_adl_dir, index_dir)
                    st.session_state["full_rebuild_done"] = "ok" if ok else "error"
                    st.rerun()

                idx_err_local = False
                idx_err_ckm = False

                for title, src_name, kind, _tip in INDEX_ROWS:
                    if not row_clicks.get((src_name, kind)):
                        continue
                    if src_name == LOCAL_SOURCE:
                        src_adl, src_ok = local_dir, local_folder_ok
                        idx_dir = local_idx_dir
                    else:
                        src_adl, src_ok = ckm_dir_s, ckm_folder_ok
                        idx_dir = ckm_idx_dir
                    if not src_ok:
                        if src_name == LOCAL_SOURCE:
                            st.error("Укажите папку с .adl (локальная база), чтобы индексировать данные.")
                            idx_err_local = True
                        else:
                            st.error("Укажите папку CKM (.adl), чтобы индексировать данные CKM.")
                            idx_err_ckm = True
                        continue
                    if kind == "field" and not index_kind_files_exist(idx_dir, "archetype"):
                        st.warning(f"Сначала постройте индекс архетипов ({title}): он нужен как основа.")
                        continue
                    with st.spinner(f"Индексация: {title}..."):
                        docs, _ = _rebuild_kind(src_adl, idx_dir, kind, cfg, source=src_name)
                    _reload_merged_indexes(cfg, adl_dir, index_dir, ckm_adl_dir)
                    st.success(f"Готово: {title} = {len(docs)}")

                if idx_err_local or idx_err_ckm:
                    _render_index_error_highlight(idx_err_local, idx_err_ckm)

                if b_index_all:
                    any_built = False
                    for src_name, src_adl, src_ok, idx_dir in (
                        (LOCAL_SOURCE, local_dir, local_folder_ok, local_idx_dir),
                        (CKM_SOURCE, ckm_dir_s, ckm_folder_ok, ckm_idx_dir),
                    ):
                        if not src_ok:
                            st.info(
                                f"Источник {src_name}: пропущен (не указана папка с .adl)."
                            )
                            continue
                        for kind in ("archetype", "field"):
                            title = next(t for t, s, k, _ in INDEX_ROWS if s == src_name and k == kind)
                            with st.spinner(f"Индексация: {title}..."):
                                docs, _ = _rebuild_kind(src_adl, idx_dir, kind, cfg, source=src_name)
                            any_built = True
                            st.success(f"Готово: {title} = {len(docs)}")
                    if any_built:
                        _reload_merged_indexes(cfg, adl_dir, index_dir, ckm_adl_dir)

                if b_full_rebuild:
                    st.session_state["full_rebuild_open"] = True

                _render_block_actions(
                    label="Индексация",
                    dirty=_block_is_dirty("index", _BLOCK_INDEX_KEYS),
                    save_key="save_index_settings_btn",
                    reset_key="reset_index_settings_btn",
                    on_save=_save_index_action,
                    on_reset=_reset_index_action,
                    save_args=(cfg,),
                    reset_args=(cfg,),
                )
        else:
            adl_dir = (settings.get("adl_dir") or cfg.adl_dir or "")
            index_dir = (settings.get("index_dir") or cfg.index_dir or "")
            ckm_adl_dir = (settings.get("ckm_adl_dir") or cfg.ckm_adl_dir or "")

        if dev_mode:
            with st.expander("Поиск", expanded=False):
                st.markdown("**Отбор результатов**")
                auto_strictness = st.slider(
                    "Строгость выдачи",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(settings.get("auto_strictness", cfg.auto_strictness) or cfg.auto_strictness),
                    step=0.05,
                    help="Выше = меньше результатов (жёстче порог по score). Ниже = больше результатов.",
                    key="auto_strictness",
                )
                max_results = st.slider(
                    "Максимум результатов",
                    min_value=3,
                    max_value=20,
                    value=int(cfg.max_results),
                    step=1,
                    help="Верхняя граница длины выдачи (в любом режиме — общий лимит).",
                    key="max_results",
                )
                sim_floor = st.slider(
                    "Порог схожести (есть совпадение)",
                    min_value=0.0,
                    max_value=0.8,
                    value=float(cfg.sim_floor),
                    step=0.05,
                    help="Документы с похожестью ниже порога не показываются (защита от мусора).",
                    key="sim_floor",
                )
                sim_floor_pure = st.slider(
                    "Порог схожести (только смысл)",
                    min_value=0.0,
                    max_value=0.9,
                    value=float(cfg.sim_floor_pure),
                    step=0.05,
                    help=(
                        "Порог для документов без буквальных совпадений: "
                        "чистая семантика требует более высокой схожести."
                    ),
                    key="sim_floor_pure",
                )

                st.markdown("**Веса ранжирования**")
                keyword_bonus = st.slider(
                    "Вес точного совпадения",
                    min_value=0.0,
                    max_value=1.5,
                    value=float(cfg.keyword_bonus),
                    step=0.05,
                    help=(
                        "Вклад буквальных совпадений (BM25) в score. "
                        "score = sim + вес × нормированный BM25. 0 = только смысл."
                    ),
                    key="keyword_bonus",
                )
                phrase_bonus = st.slider(
                    "Вес словосочетания",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(cfg.phrase_bonus),
                    step=0.05,
                    help=(
                        "Бонус, если слова запроса стоят рядом как словосочетание "
                        "(допускается одно вставное слово). 0 = не учитывать."
                    ),
                    key="phrase_bonus",
                )
                misuse_penalty = st.slider(
                    "Вес штрафа misuse",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(cfg.misuse_penalty),
                    step=0.05,
                    help=(
                        "Понижение приоритета, если слова запроса совпали с блоком "
                        "«недопустимое использование». Множитель: 0.5 = −50% score."
                    ),
                    key="misuse_penalty",
                )
                weak_match_penalty = st.slider(
                    "Вес штрафа за слабое совпадение",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(cfg.weak_match_penalty),
                    step=0.05,
                    help="Понижение приоритета, если слова запроса нашлись только в имени файла/якоре.",
                    key="weak_match_penalty",
                )
                enable_misuse_penalty = st.checkbox(
                    "Включить misuse-штраф",
                    value=bool(cfg.enable_misuse_penalty),
                    key="enable_misuse_penalty",
                )
                enable_weak_match_penalty = st.checkbox(
                    "Включить штраф за слабое совпадение",
                    value=bool(cfg.enable_weak_match_penalty),
                    key="enable_weak_match_penalty",
                )
                _render_block_actions(
                    label="Поиск",
                    dirty=_block_is_dirty("search", tuple(SEARCH_SETTINGS_TYPES)),
                    save_key="save_search_settings_btn",
                    reset_key="reset_search_settings_btn",
                    on_save=_save_search_action,
                    on_reset=_reset_search_action,
                    save_args=(cfg,),
                    reset_args=(cfg,),
                )
                st.button(
                    "Сбросить к заводским настройкам",
                    use_container_width=True,
                    key="reset_search_defaults_btn",
                    help=(
                        "Вернуть пороги, веса и лимиты к значениям из кода. "
                        "Действует сразу в текущей сессии; чтобы записать в конфиг, "
                        "нажмите «Сохранить»."
                    ),
                    on_click=_reset_search_defaults_action,
                    args=(cfg,),
                )

        with st.expander("LLM", expanded=False):
            llm_state = render_llm_settings(
                cfg,
                catalog=catalog,
                provider_options=provider_options,
            )
            _render_block_actions(
                label="LLM",
                dirty=_block_is_dirty(
                    "llm", (*LLM_SETTINGS_TYPES, *_LLM_UI_KEYS)
                ),
                save_key="save_llm_settings_btn",
                reset_key="reset_llm_settings_btn",
                on_save=_save_llm_block,
                on_reset=_reset_llm_action,
                save_args=(cfg,),
                reset_args=(cfg,),
            )

        with st.expander("Промпты", expanded=False):
            st.caption(
                f"Все промпты хранятся в `{prompts_path(cfg.config_dir)}`. "
                "Изменения применяются сразу, а в файл попадают по кнопке «Сохранить». "
                "Пустые обязательные поля не сохраняются."
            )
            with st.container(key="prompt_fields"):
                st.text_area(
                    "Основной системный промпт",
                    value=st.session_state.get("system_prompt", ""),
                    height=prompt_field_height(st.session_state.get("system_prompt", "")),
                    key="system_prompt",
                    help=(
                        "Базовые правила ответа, включая правила для вопросов вне темы. "
                        "Можно использовать {query} — подставится поисковый запрос."
                    ),
                )
                for part_key in PROMPT_PART_KEYS:
                    part_value = st.session_state.get(f"prompt_{part_key}", "")
                    st.text_area(
                        PROMPT_LABELS[part_key],
                        value=part_value,
                        height=prompt_field_height(part_value),
                        key=f"prompt_{part_key}",
                    )
            # Точная подгонка высоты под содержимое: ширина сайдбара меняется,
            # поэтому статическая оценка в prompt_field_height может промахнуться.
            st.session_state["_prompt_fit_seq"] = (
                int(st.session_state.get("_prompt_fit_seq") or 0) + 1
            )
            st.iframe(
                _PROMPT_FIELDS_JS.replace("__MAX__", str(_PROMPT_FIELD_MAX_HEIGHT))
                + f"\n<!-- prompts-{st.session_state['_prompt_fit_seq']} -->",
                height=1,
            )
            _render_block_actions(
                label="Промпты",
                dirty=_block_is_dirty("prompts", _PROMPT_SESSION_KEYS),
                save_key="save_prompts_btn",
                reset_key="reset_prompts_btn",
                on_save=_save_prompts_block,
                on_reset=_reset_prompts_action,
                save_args=(cfg,),
                reset_args=(cfg,),
            )

        # Снимок значений для индикатора «есть несохранённые изменения».
    # Делается после отрисовки виджетов: иначе на первом прогоне сессии
    # ключей ещё нет и индикатор ложно срабатывал бы.
    baseline = st.session_state.setdefault("_dev_baseline", {})
    baseline.setdefault("search", _capture_baseline(tuple(SEARCH_SETTINGS_TYPES)))
    baseline.setdefault("index", _capture_baseline(_BLOCK_INDEX_KEYS))
    baseline.setdefault(
        "llm", _capture_baseline((*LLM_SETTINGS_TYPES, *_LLM_UI_KEYS))
    )
    baseline.setdefault("prompts", _capture_baseline(_PROMPT_SESSION_KEYS))

    state = SidebarState(
        adl_dir=adl_dir,
        index_dir=index_dir,
        ckm_adl_dir=(ckm_adl_dir or "").strip(),
        auto_strictness=float(auto_strictness),
        keyword_bonus=float(keyword_bonus),
        phrase_bonus=float(phrase_bonus),
        misuse_penalty=float(misuse_penalty),
        weak_match_penalty=float(weak_match_penalty),
        enable_misuse_penalty=bool(enable_misuse_penalty),
        enable_weak_match_penalty=bool(enable_weak_match_penalty),
        max_results=int(max_results),
        sim_floor=float(sim_floor),
        sim_floor_pure=float(sim_floor_pure),
        **llm_state,
    )

    # Настройки сохранены в конфиг? Нет: изменения живут в session_state
    # как черновик и пишутся в файлы только по кнопке «Сохранить».

    # Полная пересборка: диалог подтверждения (сама пересборка — в блоке «Индексация»).
    if st.session_state.get("full_rebuild_open"):
        st.session_state["full_rebuild_open"] = False
        _full_rebuild_dialog()

    return state
