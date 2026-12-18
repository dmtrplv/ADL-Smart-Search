import logging
import os
import sys
import threading
from pathlib import Path

import streamlit as st

from adl_smart_search import __version__
from adl_smart_search.app_paths import (
    CONFIG_DIR_ENV,
    DATA_ROOT_ENV,
    DEFAULT_EMIASTEMPLATES_DIR,
    INDEX_DIR_ENV,
    LOCAL_DIR_ENV,
    REPO_ROOT_ENV,
    apply_paths_env,
    data_layout,
    data_root_from_repo,
    repo_root_from_data_root,
    resolve_app_paths,
    write_bootstrap,
)
from adl_smart_search.config import from_env
from adl_smart_search.embedder import warmup_embedder
from adl_smart_search.env_file import load_app_envs
from adl_smart_search.index_cache import get_index_resources
from adl_smart_search.index_files import index_files_exist, source_index_dir
from adl_smart_search.index_store import index_model_matches
from adl_smart_search.llm_providers import OPENAI_PROVIDER_ID
from adl_smart_search.logging_setup import setup_logging
from adl_smart_search.prompts import PromptConfigError, load_prompts
from adl_smart_search.sources import CKM_SOURCE, LOCAL_SOURCE, discover_sources
from adl_smart_search.ui.agent_view import render_agent_view
from adl_smart_search.ui.context import TabContext, init_session_defaults
from adl_smart_search.ui.indexing import maybe_move_legacy_indexes_to_data
from adl_smart_search.ui.llm_provider import (
    get_aux_llm_provider,
    get_embedder,
    get_llm_provider,
    init_llm_session_defaults,
    missing_llm_fields_message,
    selected_ui_chat_provider,
)
from adl_smart_search.ui.settings import (
    CONTEXT_BUDGET_KEYS,
    apply_llm_settings,
    apply_search_settings,
    cleanup_legacy_overrides,
    dev_mode_available,
    is_dev_mode,
    load_llm_settings,
    load_settings,
)
from adl_smart_search.ui.sidebar import browse_dir, render_dev_settings
from adl_smart_search.ui.tab_archetypes import render_archetype_tab
from adl_smart_search.ui.tab_fields import render_fields_tab
from adl_smart_search.update_client import (
    check_for_update,
    launch_updater,
    restart_target,
    update_check_enabled,
    write_update_job,
)

logger = logging.getLogger(__name__)

_APP_ICON = (
    Path(__file__).resolve().parent
    / "adl_smart_search"
    / "assets"
    / "adl_search.png"
)


def _app_root() -> str:
    """Папка, рядом с которой ищем `.env`: папка exe (frozen) или корень проекта."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _finish_shutdown() -> None:
    """Убирает runtime-файл и завершает процесс после отрисовки страницы."""
    runtime_file = (os.environ.get("ADL_RUNTIME_FILE") or "").strip()
    if runtime_file:
        try:
            os.remove(runtime_file)
        except OSError:
            pass
    try:
        logging.shutdown()
    except Exception:
        pass
    os._exit(0)


def _shutdown_app() -> None:
    """Мягкое завершение: сначала показываем страницу, потом гасим процесс."""
    st.session_state["_shutting_down"] = True
    st.rerun()


def _render_shutdown_page() -> None:
    st.title("ADL Smart Search")
    st.success("Приложение остановлено.")
    st.caption(
        "Сервер остановлен. Вкладку браузера можно закрыть. "
        "Если приложение запущено из терминала, его окно также можно закрыть."
    )
    # Даём браузеру получить и отрисовать этот ответ, затем выходим.
    timer = threading.Timer(1.0, _finish_shutdown)
    timer.daemon = False
    timer.start()


def _env_candidates(paths) -> list[str]:
    """Единственный `.env` — в config/ того же репозитория или проекта."""
    return [os.path.join(paths.config_dir, ".env")]


def _needs_data_setup(paths) -> bool:
    if paths.is_dev:
        # Из проекта всегда работаем с проектом; отсутствие data/config — ошибка
        # разработчика, а не экран подключения пользовательского репозитория.
        return False
    return not paths.has_data


def _connect_data_repo(path: str, paths) -> bool:
    selected = (path or "").strip().strip('"').strip("'")
    if not selected:
        st.error("Укажите папку репозитория emiastemplates.")
        return False
    data_root = data_root_from_repo(selected)
    if data_root is None:
        st.error(
            r"Не найдена папка Soft\ADL Smart Search с config/ и data/. "
            "Выберите корень репозитория emiastemplates."
        )
        return False
    if os.path.normcase(os.path.abspath(data_root)) == os.path.normcase(os.path.abspath(selected)):
        repo_root = repo_root_from_data_root(data_root)
    else:
        repo_root = os.path.abspath(selected)
    layout = data_layout(data_root)
    if layout is None:
        return False
    config_dir, data_dir = layout
    write_bootstrap(repo_root, paths.local_config_dir)
    # Явно публикуем путь: на следующем rerun resolve_app_paths не должен
    # подхватить старый ADL_INDEX_DIR из предыдущего запуска.
    os.environ[REPO_ROOT_ENV] = os.path.abspath(repo_root)
    os.environ[DATA_ROOT_ENV] = data_root
    os.environ[INDEX_DIR_ENV] = data_dir
    os.environ[CONFIG_DIR_ENV] = config_dir
    os.environ[LOCAL_DIR_ENV] = paths.local_dir
    os.environ.setdefault("ADL_LOG_DIR", paths.logs_dir)
    st.success("Папка с данными подключена.")
    st.rerun()
    return True


def _render_data_setup(paths) -> None:
    title_col, exit_col = st.columns([5.6, 0.45], vertical_alignment="center")
    with title_col:
        st.title("ADL Smart Search")
    with exit_col:
        if st.button(
            "✖",
            use_container_width=False,
            key="setup_exit_btn",
            help="Остановить локальный сервер / завершить работу. Вкладку браузера нужно закрыть вручную.",
        ):
            _shutdown_app()
    st.error("Не найдена папка с данными (индексами и базовыми конфигами).")
    st.caption(
        "По умолчанию приложение использует "
        rf"`{DEFAULT_EMIASTEMPLATES_DIR}\Soft\ADL Smart Search`. "
        "Если папка репозитория emiastemplates на вашем ПК "
        "расположена в другом месте, укажите путь к ней. "
        "Путь сохранится в пользовательском профиле и не будет "
        "перезаписываться обновлениями."
    )

    st.session_state.setdefault("_data_setup_manual", "")
    col_path, col_browse = st.columns([5, 1], vertical_alignment="bottom")
    with col_path:
        manual = st.text_input(
            "Папка репозитория emiastemplates",
            key="_data_setup_manual",
            placeholder=DEFAULT_EMIASTEMPLATES_DIR,
        )
    with col_browse:
        st.button(
            "Обзор",
            use_container_width=True,
            key="_data_setup_browse",
            on_click=browse_dir,
            args=("_data_setup_manual", "Выберите папку emiastemplates"),
        )
    if st.button("Подключить", use_container_width=True):
        _connect_data_repo(manual, paths)

    st.info(
        "Если данных в репозитории ещё нет: "
        "склонируйте/подтяните репозиторий через Git, "
        "затем выберите папку emiastemplates."
    )


def _render_update_notice(paths) -> None:
    """Баннер обновления приложения (только в exe-режиме)."""
    if paths.is_dev or not update_check_enabled():
        return
    info = check_for_update(__version__)
    if not info:
        return
    manifest = info["manifest"]
    latest = str(manifest.get("version") or "").strip()
    if not latest or st.session_state.get("_update_dismissed") == latest:
        return

    notes = str(manifest.get("notes") or "").strip()
    st.info(f"Доступна новая версия приложения: **{latest}** (у вас {__version__}).")
    if notes:
        st.caption(notes)
    c_update, c_later = st.columns(2)
    with c_update:
        if st.button("Обновить сейчас", type="primary", use_container_width=True):
            try:
                job_path, _manifest_path = write_update_job(
                    manifest=manifest,
                    feed_url=info["feed_url"],
                    install_dir=paths.install_dir,
                    restart_exe=restart_target(paths.install_dir),
                    current_version=__version__,
                    channel=info["channel"],
                )
                launch_updater(job_path, paths.install_dir)
            except Exception as e:
                logger.exception("update: cannot start updater")
                st.error(
                    "Не удалось запустить обновление: "
                    f"{e}. Скачайте полный архив и распакуйте вручную."
                )
                return
            st.success("Обновление запущено. Приложение сейчас закроется, откроется updater.")
            _shutdown_app()
    with c_later:
        if st.button("Позже", use_container_width=True):
            st.session_state["_update_dismissed"] = latest
            st.rerun()


def main():
    st.set_page_config(
        page_title="ADL Smart Search",
        page_icon=str(_APP_ICON) if _APP_ICON.is_file() else "🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    if st.session_state.get("_shutting_down"):
        _render_shutdown_page()
        return

    install_root = _app_root()
    paths = resolve_app_paths(install_root)
    cleanup_legacy_overrides(paths.local_config_dir)
    needs_setup = _needs_data_setup(paths)
    if needs_setup:
        # Не фиксируем ADL_INDEX_DIR: иначе после подключения репозитория
        # resolve_app_paths на следующем rerun предпочтёт старый пустой путь.
        os.environ.pop(INDEX_DIR_ENV, None)
        os.environ[REPO_ROOT_ENV] = paths.repo_root
        os.environ[DATA_ROOT_ENV] = paths.data_root
        os.environ[CONFIG_DIR_ENV] = paths.config_dir
        os.environ[LOCAL_DIR_ENV] = paths.local_dir
        os.environ.setdefault("ADL_LOG_DIR", paths.logs_dir)
    else:
        apply_paths_env(paths)
    env_path = load_app_envs(_env_candidates(paths))
    setup_logging()
    logger = logging.getLogger("app.main")
    logger.info(
        "paths: repo=%s data_root=%s config=%s data=%s source=%s env=%s",
        paths.repo_root,
        paths.data_root,
        paths.config_dir,
        paths.data_dir,
        paths.source,
        env_path or "-",
    )

    if needs_setup:
        _render_data_setup(paths)
        return

    # Кнопка Deploy нужна только для Streamlit Community Cloud — в локальном приложении скрываем.
    st.markdown(
        '<style>[data-testid="stAppDeployButton"],.stAppDeployButton,'
        '[aria-label="Deploy"]{display:none !important}'
        '[data-testid="stMainBlockContainer"]{padding-top:3.25rem !important}'
        '[data-testid="stMainBlockContainer"] h1{'
        "padding-top:0.2rem !important;padding-bottom:0.2rem !important}"
        '[data-testid="stMain"],[data-testid="stAppScrollToBottomContainer"]{'
        "scrollbar-gutter:stable}"
        ".st-key-app_exit_btn,.st-key-setup_exit_btn{"
        "display:flex !important;justify-content:flex-end !important}"
        ".st-key-app_exit_btn button,.st-key-setup_exit_btn button{"
        "position:relative !important;"
        "width:2.25rem !important;height:2.25rem !important;"
        "min-width:2.25rem !important;min-height:2.25rem !important;"
        "max-width:2.25rem !important;max-height:2.25rem !important;"
        "aspect-ratio:1/1 !important;padding:0 !important;"
        "display:flex !important;align-items:center !important;"
        "justify-content:center !important;"
        "color:transparent !important;font-size:0 !important;line-height:0 !important}"
        ".st-key-app_exit_btn button p,.st-key-setup_exit_btn button p,"
        ".st-key-app_exit_btn button span,.st-key-setup_exit_btn button span{"
        "margin:0 !important;padding:0 !important;color:transparent !important;"
        "font-size:0 !important;line-height:0 !important}"
        ".st-key-app_exit_btn button::before,.st-key-setup_exit_btn button::before,"
        ".st-key-app_exit_btn button::after,.st-key-setup_exit_btn button::after{"
        "content:'' !important;position:absolute !important;left:50% !important;"
        "top:50% !important;width:0.85rem !important;height:2px !important;"
        "border-radius:1px !important;background:#d93025 !important;"
        "text-indent:0 !important;opacity:1 !important;pointer-events:none !important}"
        ".st-key-app_exit_btn button::before,.st-key-setup_exit_btn button::before{"
        "transform:translate(-50%,-50%) rotate(45deg) !important}"
        ".st-key-app_exit_btn button::after,.st-key-setup_exit_btn button::after{"
        "transform:translate(-50%,-50%) rotate(-45deg) !important}"
        ".st-key-app_exit_btn button:hover,.st-key-setup_exit_btn button:hover{"
        "background:rgba(217,48,37,0.12) !important;"
        "border-color:rgba(217,48,37,0.45) !important}"
        ".app-version{"
        "position:fixed;right:0.9rem;bottom:0.45rem;font-size:0.72rem;line-height:1;"
        "opacity:0.35;pointer-events:none;user-select:none;z-index:1000}</style>"
        f'<div class="app-version">v{__version__}</div>',
        unsafe_allow_html=True,
    )

    can_use_dev_mode = dev_mode_available()
    if can_use_dev_mode:
        title_col, dev_col, agent_col, exit_col = st.columns(
            [4.8, 1.0, 1.7, 0.65], vertical_alignment="center"
        )
    else:
        title_col, agent_col, exit_col = st.columns(
            [5.5, 1.7, 0.65], vertical_alignment="center"
        )
    with title_col:
        st.title("ADL Smart Search")
    # По умолчанию — пользовательский режим; --dev / ADL_DEV_MODE=1 включают его сразу.
    # В стандартной exe-сборке переключателя нет: dev-режим отключён принудительно.
    if "dev_mode" not in st.session_state or not can_use_dev_mode:
        st.session_state["dev_mode"] = is_dev_mode()
    dev_mode = False
    if can_use_dev_mode:
        with dev_col:
            dev_mode = st.toggle(
                "dev-режим",
                key="dev_mode",
                help="Показать настройки индексации, поиска, LLM и промптов",
            )
    st.session_state.setdefault("agent_mode", False)
    with agent_col:
        agent_mode = st.toggle(
            "ИИ-помощник (alpha)",
            key="agent_mode",
            help=(
                "Экспериментальный режим: ИИ сам ищет архетипы и поля "
                "и отвечает в чате"
            ),
        )
    with exit_col:
        if st.button(
            "✖",
            use_container_width=False,
            key="app_exit_btn",
            help="Завершить работу: остановить локальный сервер. Вкладку браузера нужно закрыть вручную.",
        ):
            _shutdown_app()
    _render_update_notice(paths)

    logger.info("start: dev=%s agent=%s", dev_mode, agent_mode)
    cfg = from_env(default_adl_dir="")
    settings = load_settings(cfg.config_dir)
    apply_search_settings(cfg, settings)
    # Выбор провайдера ИИ не сохраняется: при запуске действует значение
    # из config/llm.json (по умолчанию МЭШ.ИИ.Хаб).
    llm_persisted = load_llm_settings(cfg.config_dir)
    apply_llm_settings(cfg, llm_persisted)
    # Бюджеты контекста — часть настроек LLM, но вкладки читают их из
    # session_state (как dev-виджеты), поэтому заполняем после llm.json.
    for _budget_key in CONTEXT_BUDGET_KEYS:
        st.session_state.setdefault(
            _budget_key, int(getattr(cfg, _budget_key, 10000))
        )
    init_llm_session_defaults(cfg, llm_persisted)
    try:
        prompts = load_prompts(cfg.config_dir)
    except PromptConfigError as e:
        # Промпты нужны только для запросов к LLM. Поиск и индексация
        # продолжают работать; ошибка появится при обращении к ИИ.
        prompts = {}
        logger.warning("prompts unavailable: %s", e)
    init_session_defaults(prompts)

    state = render_dev_settings(cfg, settings, dev_mode)

    if not os.path.isdir(state.adl_dir):
        # Индексы лежат в <index_dir>/local и <index_dir>/ckm.
        local_idx_dir = source_index_dir(state.index_dir or "./data", LOCAL_SOURCE)
        ckm_idx_dir = source_index_dir(state.index_dir or "./data", CKM_SOURCE)
        if not (index_files_exist(local_idx_dir) or index_files_exist(ckm_idx_dir)):
            if paths.is_dev:
                st.error(
                    "В проекте нет индексов. Ожидались "
                    f"{local_idx_dir} или {ckm_idx_dir}. "
                    "Соберите индексы (dev-панель или scripts/build-index.ps1) "
                    "или задайте ADL_REPO_ROOT / ADL_DATA_ROOT / ADL_INDEX_DIR."
                )
                st.stop()
            if dev_mode:
                st.error("Папка с .adl не найдена.")
                st.stop()
            else:
                st.error("Индекс не найден. Включите dev-режим переключателем сверху и постройте индекс.")
                st.stop()

    state.apply_to_cfg(cfg)
    # Провайдер ИИ выбирается радиокнопкой в чате. Это должно произойти
    # до get_llm_provider(), иначе выбор в интерфейсе не влияет на запросы.
    # Агентский режим (alpha) пока работает только с проверенным OpenAI-
    # совместимым API (нативный tool calling); выбор чата не меняем, чтобы
    # после выключения режима вернуться к нему.
    if agent_mode:
        cfg.llm_mode = "api"
        cfg.api_kind = OPENAI_PROVIDER_ID
    else:
        cfg.api_kind = selected_ui_chat_provider(cfg)

    # Миграция индексов в ./data при необходимости (только для старой раскладки).
    if not cfg.repo_root:
        maybe_move_legacy_indexes_to_data(state.index_dir)

    sources = discover_sources(cfg)

    # Индексы и векторы общие для всех сессий: копирование в session_state
    # умножалось на каждую открытую вкладку/переподключение.
    resources = get_index_resources(sources)
    docs = resources.docs
    vectors = resources.vectors
    field_docs = resources.field_docs
    field_vectors = resources.field_vectors

    # Ссылки оставляем в session_state для совместимости; сами данные общие.
    st.session_state["docs"] = docs
    st.session_state["vectors"] = vectors
    st.session_state["field_docs"] = field_docs
    st.session_state["field_vectors"] = field_vectors
    st.session_state["arch_token_vocab"] = resources.arch_token_vocab
    st.session_state["field_token_vocab"] = resources.field_token_vocab

    embedder = get_embedder(cfg.embed_model_name)

    # Предсобранный индекс мог быть построен другой моделью эмбеддингов.
    # Сверяем по embed_model из меты БЕЗ загрузки модели (загрузка SentenceTransformer ~10с).
    # Если имя совпадает — индекс совместим, пропускаем. При legacy/отличии — помечаем
    # index_dir'ы для ленивой проверки dim при первом поиске (там модель и так нужна на encode).
    pending_dim_check: list[tuple[str, str]] = []
    for bundle in resources.bundles:
        if not bundle.is_built:
            continue
        for kind in ("archetype", "field"):
            match = index_model_matches(bundle.spec.index_dir, cfg.embed_model_name, kind)
            if match is False or match is None:
                pending_dim_check.append((bundle.spec.index_dir, kind))
    st.session_state["embed_dim_check_pending"] = pending_dim_check

    llm_provider = None
    llm_aux_provider = None
    llm_setup_msg = missing_llm_fields_message(cfg)
    if llm_setup_msg:
        if dev_mode:
            llm_setup_msg += " Блок «Настройки (dev)» → «LLM»."
        else:
            llm_setup_msg += (
                " Включите dev-режим переключателем сверху и заполните «LLM»"
                " (настройки сохранятся) или задайте ключи в config/.env репозитория с данными."
            )
    if not llm_setup_msg:
        try:
            llm_provider = get_llm_provider(cfg)
        except Exception as e:
            llm_provider = None
            # Не падаем при рендеринге: покажем, когда пользователь нажмёт "Спросить у ИИ"
            st.session_state["last_error"] = f"Ошибка настройки LLM: {e}"
            logger.warning("LLM setup failed: %s", e)
        if llm_provider is not None:
            try:
                llm_aux_provider = get_aux_llm_provider(cfg)
            except Exception as e:
                # Вспомогательная модель не должна ломать ответы: откатываемся
                # на основную модель, перевод/расширение продолжат работать.
                llm_aux_provider = llm_provider
                logger.warning("Aux LLM setup failed, using main provider: %s", e)

    ctx = TabContext(
        dev_mode=dev_mode,
        cfg=cfg,
        adl_dir=state.adl_dir,
        index_dir=state.index_dir,
        preferred_lang=cfg.preferred_lang,
        sources=sources,
        source_labels={s.name: s.label for s in sources},
        docs=docs,
        vectors=vectors,
        field_docs=field_docs,
        field_vectors=field_vectors,
        embedder=embedder,
        llm_provider=llm_provider,
        llm_aux_provider=llm_aux_provider,
        llm_setup_msg=llm_setup_msg,
        auto_strictness=float(state.auto_strictness),
        keyword_bonus=float(state.keyword_bonus),
        phrase_bonus=float(state.phrase_bonus),
        misuse_penalty=float(state.misuse_penalty),
        weak_match_penalty=float(state.weak_match_penalty),
        enable_misuse_penalty=bool(state.enable_misuse_penalty),
        enable_weak_match_penalty=bool(state.enable_weak_match_penalty),
        max_results=int(state.max_results),
        sim_floor=float(state.sim_floor),
        sim_floor_pure=float(state.sim_floor_pure),
        sim_floor_pure_cross=float(cfg.sim_floor_pure_cross),
        sim_low_confidence=float(cfg.sim_low_confidence),
        resources=resources,
    )

    if agent_mode:
        render_agent_view(ctx)
    else:
        view = st.segmented_control(
            "Раздел",
            options=["Архетипы", "Поля"],
            default="Архетипы",
            key="active_view",
            label_visibility="collapsed",
        )
        if view == "Поля":
            render_fields_tab(ctx)
        else:
            render_archetype_tab(ctx)

    # Старый "одноэкранный" режим поиска/LLM удалён — используйте разделы "Архетипы" и "Поля".

    # Модель эмбеддингов не грузим на старте (проверка совместимости — по имени, см. выше).
    # Прогреваем её в фоне: пока пользователь читает раздел/печатает запрос, torch+веса
    # догружаются в RAM, первый поиск не «зависает». Если модель не успеет — поиск покажет спиннер.
    warmup_embedder(cfg.embed_model_name)


if __name__ == "__main__":
    main()
