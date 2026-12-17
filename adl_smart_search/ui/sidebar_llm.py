"""LLM-панель dev-настроек и рендереры провайдеров.

Виджеты и ключи session_state сохранены прежними; ``ui/sidebar.py`` вызывает
``render_llm_settings`` и получает готовые значения для ``SidebarState``.
"""

import streamlit as st

from adl_smart_search.config import AppConfig
from adl_smart_search.llm_providers import (
    GIGACHAT_PROVIDER_ID,
    GIGACHAT_SCOPE_OPTIONS,
    OPENAI_PROVIDER_ID,
    PROVIDER_SPECS,
    get_provider_spec,
)
from adl_smart_search.ui.llm_provider import (
    CHAT_PROVIDER_LABELS,
    CHAT_PROVIDER_OPTIONS,
    CORP_API_KIND,
    GIGACHAT_MODEL_OPTIONS,
    apply_corp_aux_catalog_selection,
    apply_corp_catalog_selection,
    safe_load_json_dict,
    selected_chat_provider,
)


def _render_gigachat_settings(cfg: AppConfig):
    """Поля GigaChat. Ключ авторизации берётся из .env и не сохраняется в llm.json."""
    st.caption(
        "Ключ авторизации храните в `.env` (`GIGACHAT_CREDENTIALS`). "
        "Поле ниже — только для текущей сессии."
    )
    credentials = st.text_input(
        "GigaChat ключ авторизации",
        value=st.session_state.get("gigachat_credentials", cfg.gigachat_credentials),
        type="password",
        key="gigachat_credentials",
        autocomplete="off",
        help="Долгоживущий ключ из личного кабинета GigaChat API.",
    )
    scope_options = list(GIGACHAT_SCOPE_OPTIONS)
    saved_scope = st.session_state.get("gigachat_scope", cfg.gigachat_scope) or scope_options[0]
    scope = st.selectbox(
        "GigaChat scope",
        options=scope_options,
        index=scope_options.index(saved_scope) if saved_scope in scope_options else 0,
        key="gigachat_scope",
        help="PERS — физлицо (freemium), B2B/CORP — ИП/юрлицо.",
    )
    model_options = list(GIGACHAT_MODEL_OPTIONS)
    saved_model = st.session_state.get("gigachat_model", cfg.gigachat_model) or model_options[0]
    if saved_model not in model_options:
        # Сохранённое значение из прошлых версий не теряем.
        model_options.append(saved_model)
    model = st.selectbox(
        "GigaChat model",
        options=model_options,
        index=model_options.index(saved_model) if saved_model in model_options else 0,
        key="gigachat_model",
        help="Lite — GigaChat-2; далее Pro/Max/Lightning/Ultra.",
    )
    aux_model = st.session_state.get("gigachat_aux_model", "") or ""
    if bool(st.session_state.get("llm_aux_model_enabled", False)):
        aux_options = list(model_options)
        saved_aux = aux_model or model
        if saved_aux not in aux_options:
            aux_options.append(saved_aux)
        aux_model = st.selectbox(
            "GigaChat model (перевод/расширение)",
            options=aux_options,
            index=aux_options.index(saved_aux),
            key="gigachat_aux_model",
            help="Для перевода запроса и предложения расширений. Провайдер тот же.",
        )
    verify_ssl = st.checkbox(
        "Проверять SSL-сертификат",
        value=bool(st.session_state.get("gigachat_verify_ssl_certs", cfg.gigachat_verify_ssl_certs)),
        key="gigachat_verify_ssl_certs",
        help="Для Python нужен корневой сертификат Минцифры. Отключение — только для отладки.",
    )
    ca_bundle = st.text_input(
        "CA-сертификат Минцифры",
        value=st.session_state.get("gigachat_ca_bundle_file", cfg.gigachat_ca_bundle_file),
        key="gigachat_ca_bundle_file",
        help="Путь к Russian_Trusted_Root_CA.cer. Пусто — ищется в папке sertificates рядом с приложением.",
        autocomplete="off",
    )
    with st.expander("GigaChat: дополнительно", expanded=False):
        base_url = st.text_input(
            "Base URL (опционально)",
            value=st.session_state.get("gigachat_base_url", cfg.gigachat_base_url),
            key="gigachat_base_url",
            help="Пусто = https://api.giga.chat/v1",
            autocomplete="off",
        )
        timeout_s = st.number_input(
            "Таймаут запроса (с)",
            min_value=10.0,
            max_value=600.0,
            value=float(st.session_state.get("gigachat_timeout_s", cfg.gigachat_timeout_s)),
            step=10.0,
            key="gigachat_timeout_s",
        )
        temperature = st.slider(
            "GigaChat temperature",
            min_value=0.0,
            max_value=1.5,
            value=float(st.session_state.get("gigachat_temperature", cfg.gigachat_temperature)),
            step=0.05,
            key="gigachat_temperature",
        )
        max_tokens = st.slider(
            "GigaChat max_tokens",
            min_value=128,
            max_value=8192,
            value=int(st.session_state.get("gigachat_max_tokens", cfg.gigachat_max_tokens)),
            step=128,
            key="gigachat_max_tokens",
        )
        context_window = st.slider(
            "Контекст для ИИ (токенов)",
            min_value=8000,
            max_value=128000,
            value=int(st.session_state.get("gigachat_context_window", cfg.gigachat_context_window)),
            step=8000,
            key="gigachat_context_window",
        )
    return {
        "gigachat_credentials": credentials,
        "gigachat_scope": scope,
        "gigachat_model": model,
        "gigachat_base_url": base_url,
        "gigachat_ca_bundle_file": ca_bundle,
        "gigachat_verify_ssl_certs": verify_ssl,
        "gigachat_timeout_s": timeout_s,
        "gigachat_temperature": temperature,
        "gigachat_max_tokens": max_tokens,
        "gigachat_context_window": context_window,
        "gigachat_aux_model": aux_model,
    }


CORP_GEN_KEYS = (
    "corp_use_temperature",
    "corp_temperature",
    "corp_use_max_tokens",
    "corp_max_tokens",
    "corp_use_top_p",
    "corp_top_p",
    "corp_use_top_k",
    "corp_top_k",
    "corp_use_enable_thinking",
    "corp_enable_thinking",
    "corp_use_presence_penalty",
    "corp_presence_penalty",
    "corp_use_repetition_penalty",
    "corp_repetition_penalty",
)
CORP_AUX_GEN_KEYS = tuple(f"corp_aux_{key[len('corp_'):]}" for key in CORP_GEN_KEYS)


def _corp_generation_defaults(cfg: AppConfig, prefix: str) -> dict:
    defaults = {
        "temperature": 0.2,
        "max_tokens": 8192,
        "top_p": 0.9,
        "top_k": 40,
        "enable_thinking": False,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    }
    out: dict = {}
    for name, default in defaults.items():
        use_key = f"{prefix}_use_{name}"
        val_key = f"{prefix}_{name}"
        out[use_key] = bool(st.session_state.get(use_key, getattr(cfg, use_key, False)))
        fallback = getattr(cfg, val_key, default)
        value = st.session_state.get(val_key, fallback)
        if isinstance(default, bool):
            out[val_key] = bool(value)
        elif isinstance(default, int):
            out[val_key] = int(value)
        else:
            out[val_key] = float(value)
    return out


def _render_thinking_toggle(prefix: str, raw_json: str, label: str) -> dict:
    """Явный переключатель thinking — только для моделей с его поддержкой.

    Поддержка определяется по ``chat_template_kwargs.enable_thinking`` в
    ``model_kwargs`` (обычно приходит из ``corp_catalog.json``). Если ключа нет,
    переключатель не отрисовывается и параметр не отправляется.
    """
    chat = safe_load_json_dict(raw_json).get("chat_template_kwargs")
    supported = isinstance(chat, dict) and isinstance(chat.get("enable_thinking"), bool)
    use_key = f"{prefix}_use_enable_thinking"
    value_key = f"{prefix}_enable_thinking"
    if not supported:
        st.session_state[use_key] = False
        st.session_state[value_key] = False
        return {use_key: False, value_key: False}
    if value_key not in st.session_state:
        st.session_state[value_key] = bool(chat.get("enable_thinking"))
    enabled = st.toggle(
        label,
        key=value_key,
        help=(
            "Модель поддерживает режим размышлений: в corp_catalog.json задан "
            "chat_template_kwargs.enable_thinking. Отправляется как этот же параметр."
        ),
    )
    st.session_state[use_key] = True
    return {use_key: True, value_key: bool(enabled)}


def _render_corp_generation_settings(
    cfg: AppConfig,
    *,
    title: str,
    key_prefix: str,
    raw_json: str,
    from_catalog: bool,
    catalog_model: str = "",
) -> dict:
    """Параметры генерации для основной или aux-модели corp_async.

    Блокируются только параметры, которые уже заданы в ``model_kwargs``
    (например, из corp_catalog). Остальные можно настроить вручную.
    """
    data = safe_load_json_dict(raw_json)
    chat = data.get("chat_template_kwargs")
    if not isinstance(chat, dict):
        chat = {}

    sync_marker = f"{key_prefix}_catalog_sync_model"
    if from_catalog:
        # Заблокированные значения берем из JSON, отсутствующие — оставляем
        # пользователю (но сбрасываем старый «включено», чтобы не тянуть
        # параметры от предыдущей модели). Синхронизируем только при смене
        # модели: иначе ручные правки чекбоксов сбрасывались бы на каждом rerun.
        if st.session_state.get(sync_marker) != catalog_model:
            def _sync_num(name: str, source: dict, key: str, cast) -> None:
                present = key in source and isinstance(source.get(key), (int, float))
                st.session_state[f"{key_prefix}_use_{name}"] = present
                if present:
                    st.session_state[f"{key_prefix}_{name}"] = cast(source[key])

            _sync_num("temperature", chat, "temperature", float)
            _sync_num("max_tokens", data, "max_tokens", int)
            _sync_num("top_p", data, "top_p", float)
            _sync_num("top_k", data, "top_k", int)
            _sync_num("presence_penalty", data, "presence_penalty", float)
            _sync_num("repetition_penalty", data, "repetition_penalty", float)
            thinking_present = isinstance(chat.get("enable_thinking"), bool)
            st.session_state[f"{key_prefix}_use_enable_thinking"] = thinking_present
            st.session_state[f"{key_prefix}_enable_thinking"] = (
                bool(chat.get("enable_thinking")) if thinking_present else False
            )
            st.session_state[sync_marker] = catalog_model
    else:
        st.session_state.pop(sync_marker, None)

    locked = {
        "temperature": from_catalog and isinstance(chat.get("temperature"), (int, float)),
        "max_tokens": from_catalog and isinstance(data.get("max_tokens"), (int, float)),
        "top_p": from_catalog and isinstance(data.get("top_p"), (int, float)),
        "top_k": from_catalog and isinstance(data.get("top_k"), (int, float)),
        "presence_penalty": from_catalog
        and isinstance(data.get("presence_penalty"), (int, float)),
        "repetition_penalty": from_catalog
        and isinstance(data.get("repetition_penalty"), (int, float)),
    }

    def _session(name: str, default):
        return st.session_state.get(f"{key_prefix}_{name}", default)

    with st.expander(title, expanded=False):
        if from_catalog:
            st.caption(
                "Параметры, заданные в corp_catalog, заблокированы. "
                "Остальные можно настроить вручную."
            )

        use_temperature = st.checkbox(
            "Задать temperature",
            key=f"{key_prefix}_use_temperature",
            help="Передаётся внутри chat_template_kwargs.",
            disabled=locked["temperature"],
        )
        temperature = st.slider(
            "temperature",
            min_value=0.0,
            max_value=1.5,
            value=float(_session("temperature", getattr(cfg, f"{key_prefix}_temperature", cfg.corp_temperature))),
            step=0.05,
            disabled=locked["temperature"] or not use_temperature,
            key=f"{key_prefix}_temperature",
        )
        use_max_tokens = st.checkbox(
            "Задать свой лимит ответа (max_tokens)",
            key=f"{key_prefix}_use_max_tokens",
            help="По умолчанию отправляется 8192 токена, чтобы ответы не обрывались.",
            disabled=locked["max_tokens"],
        )
        max_tokens = st.slider(
            "max_tokens",
            min_value=128,
            max_value=16384,
            value=int(_session("max_tokens", getattr(cfg, f"{key_prefix}_max_tokens", cfg.corp_max_tokens))),
            step=128,
            disabled=locked["max_tokens"] or not use_max_tokens,
            help=(
                "Сколько токенов разрешить на ответ. "
                "Если ответы обрываются — увеличьте (например, 8192)."
            ),
            key=f"{key_prefix}_max_tokens",
        )
        use_top_p = st.checkbox(
            "Задать top_p",
            key=f"{key_prefix}_use_top_p",
            help="Nucleus sampling: доля вероятностной массы для выбора токенов.",
            disabled=locked["top_p"],
        )
        top_p = st.slider(
            "top_p",
            min_value=0.0,
            max_value=1.0,
            value=float(_session("top_p", getattr(cfg, f"{key_prefix}_top_p", cfg.corp_top_p))),
            step=0.05,
            disabled=locked["top_p"] or not use_top_p,
            key=f"{key_prefix}_top_p",
        )
        use_top_k = st.checkbox(
            "Задать top_k",
            key=f"{key_prefix}_use_top_k",
            help="Ограничивает выбор k наиболее вероятными токенами.",
            disabled=locked["top_k"],
        )
        top_k = st.slider(
            "top_k",
            min_value=0,
            max_value=200,
            value=int(_session("top_k", getattr(cfg, f"{key_prefix}_top_k", cfg.corp_top_k))),
            step=1,
            disabled=locked["top_k"] or not use_top_k,
            key=f"{key_prefix}_top_k",
        )
        use_presence_penalty = st.checkbox(
            "Задать presence_penalty",
            key=f"{key_prefix}_use_presence_penalty",
            help=(
                "Штраф за появление новых тем: положительное значение "
                "поощряет новые темы, отрицательное — повторение."
            ),
            disabled=locked["presence_penalty"],
        )
        presence_penalty = st.slider(
            "presence_penalty",
            min_value=-2.0,
            max_value=2.0,
            value=float(
                _session(
                    "presence_penalty",
                    getattr(cfg, f"{key_prefix}_presence_penalty", cfg.corp_presence_penalty),
                )
            ),
            step=0.1,
            disabled=locked["presence_penalty"] or not use_presence_penalty,
            key=f"{key_prefix}_presence_penalty",
        )
        use_repetition_penalty = st.checkbox(
            "Задать repetition_penalty",
            key=f"{key_prefix}_use_repetition_penalty",
            help="Больше 1.0 уменьшает повторы, меньше 1.0 — поощряет их.",
            disabled=locked["repetition_penalty"],
        )
        repetition_penalty = st.slider(
            "repetition_penalty",
            min_value=0.5,
            max_value=2.0,
            value=float(
                _session(
                    "repetition_penalty",
                    getattr(cfg, f"{key_prefix}_repetition_penalty", cfg.corp_repetition_penalty),
                )
            ),
            step=0.05,
            disabled=locked["repetition_penalty"] or not use_repetition_penalty,
            key=f"{key_prefix}_repetition_penalty",
        )

    return {
        f"{key_prefix}_use_temperature": bool(use_temperature),
        f"{key_prefix}_temperature": float(temperature),
        f"{key_prefix}_use_max_tokens": bool(use_max_tokens),
        f"{key_prefix}_max_tokens": int(max_tokens),
        f"{key_prefix}_use_top_p": bool(use_top_p),
        f"{key_prefix}_top_p": float(top_p),
        f"{key_prefix}_use_top_k": bool(use_top_k),
        f"{key_prefix}_top_k": int(top_k),
        f"{key_prefix}_use_presence_penalty": bool(use_presence_penalty),
        f"{key_prefix}_presence_penalty": float(presence_penalty),
        f"{key_prefix}_use_repetition_penalty": bool(use_repetition_penalty),
        f"{key_prefix}_repetition_penalty": float(repetition_penalty),
    }



def _render_api_base_key_model(
    cfg: AppConfig,
    catalog: list[dict],
    provider_options: list[str],
    *,
    kind: str = CORP_API_KIND,
):
    """
    Поля подключения для API-режима.

    У corp_async (МЭШ.ИИ.Хаб) и OpenAI-совместимого API отдельные настройки,
    чтобы данные МЭШ не подставлялись в OpenAI-режим.
    Возвращает dict с api_base_url, api_key, api_model, corp_provider,
    openai_base_url, openai_api_key, openai_model.
    """
    provider = get_provider_spec(kind)
    ui_kind = provider.ui_kind if provider is not None else kind
    provider_label = provider.label if provider is not None else "ИИ Соцблока"

    out = {
        "api_base_url": st.session_state.get("api_base_url", ""),
        "api_key": st.session_state.get("api_key", ""),
        "api_model": st.session_state.get("api_model", ""),
        "api_aux_model": st.session_state.get("api_aux_model", ""),
        "corp_provider": st.session_state.get("corp_provider", "") or "",
        "corp_aux_provider": st.session_state.get("corp_aux_provider", "") or "",
        "corp_aux_model_kwargs_json": st.session_state.get("corp_aux_model_kwargs_json", "{}") or "{}",
        "openai_base_url": st.session_state.get("openai_base_url", ""),
        "openai_api_key": st.session_state.get("openai_api_key", ""),
        "openai_model": st.session_state.get("openai_model", ""),
        "openai_aux_model": st.session_state.get("openai_aux_model", ""),
    }

    if ui_kind == OPENAI_PROVIDER_ID:
        out["openai_base_url"] = st.text_input(
            f"Base URL ({provider_label})",
            value=st.session_state.get("openai_base_url", ""),
            help="Напр.: https://ai.mos.social/api — к нему добавляется /chat/completions.",
            key="openai_base_url",
            autocomplete="openai_base_url",
        )
        out["openai_api_key"] = st.text_input(
            f"API key ({provider_label})",
            value=st.session_state.get("openai_api_key", ""),
            type="password",
            help="Храните в .env (`OPENAI_API_KEY`); поле — только для текущей сессии.",
            key="openai_api_key",
            autocomplete="off",
        )
        out["openai_model"] = st.text_input(
            f"Модель ({provider_label})",
            value=st.session_state.get("openai_model", ""),
            help="ID модели, напр. Qwen4.",
            key="openai_model",
            autocomplete="openai_model",
        )
        if bool(st.session_state.get("llm_aux_model_enabled", False)):
            out["openai_aux_model"] = st.text_input(
                f"Модель перевода/расширения ({provider_label})",
                value=(
                    st.session_state.get("openai_aux_model", "")
                    or st.session_state.get("openai_model", "")
                ),
                key="openai_aux_model",
                autocomplete="openai_aux_model",
                help="Модель для перевода запроса и расширения. Пусто = основная модель.",
            )
        return out

    # corp_async (МЭШ.ИИ.Хаб)
    out["api_base_url"] = st.text_input(
        "API base url",
        value=st.session_state.get("api_base_url", ""),
        help="Полный URL async endpoint, напр.: https://.../async/v1",
        key="api_base_url",
        autocomplete="api_base_url",
    )
    out["api_key"] = st.text_input(
        "API key",
        value=st.session_state.get("api_key", ""),
        type="password",
        help="Храните в .env (`LLM_API_KEY`); поле — только для текущей сессии.",
        key="api_key",
        autocomplete="off",
    )

    catalog_names = [x.get("model_name") for x in (catalog or []) if x.get("model_name")]
    saved_model_name = (st.session_state.get("corp_model_name") or "").strip()
    if (
        saved_model_name
        and saved_model_name != "(вручную)"
        and saved_model_name not in catalog_names
    ):
        catalog_names.append(saved_model_name)
    model_options = ["(вручную)"] + catalog_names
    st.selectbox(
        "Модель",
        options=model_options,
        index=model_options.index(saved_model_name) if saved_model_name in model_options else 0,
        help=(
            "Модель из corp_catalog.json. Провайдер, API model и параметры "
            "подставятся из каталога; model_kwargs можно поправить вручную."
        ),
        key="corp_model_name",
        on_change=apply_corp_catalog_selection,
        args=(catalog,),
    )
    catalog_model_names = {
        str(x.get("model_name")) for x in (catalog or []) if x.get("model_name")
    }
    selected_model_name = (st.session_state.get("corp_model_name") or "").strip()
    from_catalog = selected_model_name in catalog_model_names
    out["corp_provider"] = st.selectbox(
        "API provider",
        options=provider_options,
        index=(
            provider_options.index(st.session_state.get("corp_provider", ""))
            if st.session_state.get("corp_provider", "") in provider_options
            else 0
        ),
        help=(
            "Берётся из corp_catalog.json для выбранной модели. "
            "Редактируется только в режиме «(вручную)»."
        ),
        key="corp_provider",
        disabled=from_catalog,
    )
    out["api_model"] = st.text_input(
        "API model",
        value=st.session_state.get("api_model", ""),
        help=(
            "Берётся из corp_catalog.json. Редактируется только в режиме «(вручную)». "
            "Для corp_async отправляется как attributes.model."
        ),
        key="api_model",
        autocomplete="api_model",
        disabled=from_catalog,
    )
    main_kwargs_json = st.text_area(
        "model_kwargs (JSON)",
        value=st.session_state.get("corp_model_kwargs_json", "{}") or "{}",
        height=120,
        help=(
            "Базовый JSON (cluster/service_url). temperature и "
            "enable_thinking добавляются в chat_template_kwargs, "
            "остальные параметры — на верхний уровень."
        ),
        key="corp_model_kwargs_json",
    )
    out["corp_model_kwargs_json"] = main_kwargs_json
    out.update(
        _render_corp_generation_settings(
            cfg,
            title="Параметры генерации",
            key_prefix="corp",
            raw_json=main_kwargs_json,
            from_catalog=from_catalog,
            catalog_model=selected_model_name,
        )
    )
    out.update(
        _render_thinking_toggle("corp", main_kwargs_json, "Размышления (thinking)")
    )
    if bool(st.session_state.get("llm_aux_model_enabled", False)):
        st.markdown("**Модель для перевода и расширения**")
        aux_catalog_names = [
            x.get("model_name") for x in (catalog or []) if x.get("model_name")
        ]
        saved_aux_name = (st.session_state.get("corp_aux_model_name") or "").strip()
        if saved_aux_name and saved_aux_name not in aux_catalog_names:
            # Модель исчезла из каталога — сбрасываем на основную.
            st.session_state["corp_aux_model_name"] = "(вручную)"
            saved_aux_name = "(вручную)"
            st.session_state["api_aux_model"] = st.session_state.get("api_model", "")
            st.session_state["corp_aux_provider"] = ""
            st.session_state["corp_aux_model_kwargs_json"] = st.session_state.get(
                "corp_model_kwargs_json", "{}"
            )
        aux_options = ["(вручную)"] + aux_catalog_names
        st.selectbox(
            "Модель (перевод/расширение)",
            options=aux_options,
            index=aux_options.index(saved_aux_name) if saved_aux_name in aux_options else 0,
            key="corp_aux_model_name",
            on_change=apply_corp_aux_catalog_selection,
            args=(catalog,),
            help=(
                "Можно выбрать модель любого провайдера МЭШ.ИИ.Хаб "
                "(aiedu-v2 или mosgpt): провайдер подставится автоматически."
            ),
        )
        aux_from_catalog = saved_aux_name in {
            str(x.get("model_name")) for x in (catalog or []) if x.get("model_name")
        }
        out["api_aux_model"] = st.text_input(
            "API model (перевод/расширение)",
            value=(
                st.session_state.get("api_aux_model", "")
                or st.session_state.get("api_model", "")
            ),
            key="api_aux_model",
            autocomplete="api_aux_model",
            help=(
                "Берётся из corp_catalog.json. Редактируется только в режиме "
                "«(вручную)». Пусто = основная модель."
            ),
            disabled=aux_from_catalog,
        )
        out["corp_aux_provider"] = st.session_state.get("corp_aux_provider", "") or ""
        aux_kwargs_json = st.text_area(
            "model_kwargs (JSON, перевод/расширение)",
            value=(
                st.session_state.get("corp_aux_model_kwargs_json", "")
                or st.session_state.get("corp_model_kwargs_json", "{}")
                or "{}"
            ),
            height=90,
            key="corp_aux_model_kwargs_json",
            help="Пусто = как у основной модели.",
        )
        out["corp_aux_model_kwargs_json"] = aux_kwargs_json
        out.update(
            _render_corp_generation_settings(
                cfg,
                title="Параметры генерации (перевод/расширение)",
                key_prefix="corp_aux",
                raw_json=aux_kwargs_json,
                from_catalog=aux_from_catalog,
                catalog_model=saved_aux_name,
            )
        )
        out.update(
            _render_thinking_toggle(
                "corp_aux",
                aux_kwargs_json,
                "Размышления (thinking) — перевод/расширение",
            )
        )
    return out



def render_llm_settings(
    cfg: AppConfig,
    *,
    catalog: list[dict],
    provider_options: list[str],
) -> dict:
    """Рисует поля LLM в dev-панели и возвращает значения для SidebarState."""
    corp_model_kwargs_json = st.session_state.get("corp_model_kwargs_json", "{}") or "{}"
    corp_poll_timeout_s = int(st.session_state.get("corp_poll_timeout_s", cfg.corp_poll_timeout_s))
    corp_poll_interval_s = float(st.session_state.get("corp_poll_interval_s", cfg.corp_poll_interval_s))
    corp_gen = _corp_generation_defaults(cfg, "corp")
    corp_aux_gen = _corp_generation_defaults(cfg, "corp_aux")
    gigachat_credentials = st.session_state.get("gigachat_credentials", cfg.gigachat_credentials)
    gigachat_scope = st.session_state.get("gigachat_scope", cfg.gigachat_scope)
    gigachat_model = st.session_state.get("gigachat_model", cfg.gigachat_model)
    gigachat_base_url = st.session_state.get("gigachat_base_url", cfg.gigachat_base_url)
    gigachat_ca_bundle_file = st.session_state.get(
        "gigachat_ca_bundle_file", cfg.gigachat_ca_bundle_file
    )
    gigachat_verify_ssl_certs = bool(
        st.session_state.get("gigachat_verify_ssl_certs", cfg.gigachat_verify_ssl_certs)
    )
    gigachat_timeout_s = float(st.session_state.get("gigachat_timeout_s", cfg.gigachat_timeout_s))
    gigachat_temperature = float(
        st.session_state.get("gigachat_temperature", cfg.gigachat_temperature)
    )
    gigachat_max_tokens = int(st.session_state.get("gigachat_max_tokens", cfg.gigachat_max_tokens))
    gigachat_context_window = int(
        st.session_state.get("gigachat_context_window", cfg.gigachat_context_window)
    )
    openai_base_url = st.session_state.get(
        "openai_base_url", getattr(cfg, "openai_base_url", "") or ""
    )
    openai_api_key = st.session_state.get(
        "openai_api_key", getattr(cfg, "openai_api_key", "") or ""
    )
    openai_model = st.session_state.get("openai_model", getattr(cfg, "openai_model", "") or "")

    # index= (а не только key) — виджет впервые появляется вместе с Dev-блоком.
    llm_mode = st.radio(
        "Режим",
        options=["api", "ollama"],
        index=0 if st.session_state.get("llm_mode") != "ollama" else 1,
        horizontal=True,
        format_func=lambda x: "API" if x == "api" else "Ollama",
        key="llm_mode",
    )
    st.radio(
        "Провайдер по умолчанию",
        options=list(CHAT_PROVIDER_OPTIONS),
        format_func=lambda kind: CHAT_PROVIDER_LABELS.get(kind, kind),
        horizontal=True,
        key="chat_provider",
        help=(
            "С каким провайдером запускается новая сессия (config/llm.json: "
            "chat_provider). Радиокнопка в чате переключает провайдера только "
            "в текущей сессии и это значение не меняет."
        ),
    )
    llm_aux_model_enabled = st.checkbox(
        "Отдельная модель для перевода и расширения",
        value=bool(st.session_state.get("llm_aux_model_enabled", False)),
        key="llm_aux_model_enabled",
        help=(
            "Перевод запроса для CKM и предложение расширений могут идти "
            "через более простую модель. Провайдер у обеих моделей общий."
        ),
    )
    ollama_aux_model = st.session_state.get("ollama_aux_model", "")
    api_aux_model = st.session_state.get("api_aux_model", "")
    openai_aux_model = st.session_state.get("openai_aux_model", "")
    corp_aux_provider = st.session_state.get("corp_aux_provider", "") or ""
    corp_aux_model_kwargs_json = (
        st.session_state.get("corp_aux_model_kwargs_json", "{}") or "{}"
    )
    gigachat_aux_model = st.session_state.get("gigachat_aux_model", "")

    if llm_mode == "ollama":
        ollama_model = st.text_input(
            "Ollama model",
            value=st.session_state.get("ollama_model", ""),
            key="ollama_model",
            autocomplete="ollama_model",
        )
        if llm_aux_model_enabled:
            ollama_aux_model = st.text_input(
                "Ollama model (перевод/расширение)",
                value=st.session_state.get("ollama_aux_model", ""),
                key="ollama_aux_model",
                autocomplete="ollama_aux_model",
                help="Пусто = использовать основную модель.",
            )
        ollama_base_url = st.text_input(
            "Ollama base url",
            value=st.session_state.get("ollama_base_url", ""),
            key="ollama_base_url",
            help="Пусто = локально. Удалённо: http://<IP>:11434",
            autocomplete="ollama_base_url",
        )
        st.markdown("**Параметры генерации (Ollama, опционально)**")
        st.checkbox(
            "Задать temperature",
            value=bool(st.session_state.get("ollama_use_temperature", cfg.ollama_use_temperature)),
            key="ollama_use_temperature",
        )
        st.slider(
            "temperature",
            min_value=0.0,
            max_value=1.5,
            value=float(st.session_state.get("ollama_temperature", cfg.ollama_temperature)),
            step=0.05,
            disabled=not bool(st.session_state.get("ollama_use_temperature", cfg.ollama_use_temperature)),
            key="ollama_temperature",
        )
        st.checkbox(
            "Задать top_p",
            value=bool(st.session_state.get("ollama_use_top_p", cfg.ollama_use_top_p)),
            key="ollama_use_top_p",
        )
        st.slider(
            "top_p",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state.get("ollama_top_p", cfg.ollama_top_p)),
            step=0.05,
            disabled=not bool(st.session_state.get("ollama_use_top_p", cfg.ollama_use_top_p)),
            key="ollama_top_p",
        )
        st.checkbox(
            "Задать repeat_penalty",
            value=bool(st.session_state.get("ollama_use_repeat_penalty", cfg.ollama_use_repeat_penalty)),
            key="ollama_use_repeat_penalty",
        )
        st.slider(
            "repeat_penalty",
            min_value=0.8,
            max_value=2.0,
            value=float(st.session_state.get("ollama_repeat_penalty", cfg.ollama_repeat_penalty)),
            step=0.05,
            disabled=not bool(
                st.session_state.get("ollama_use_repeat_penalty", cfg.ollama_use_repeat_penalty)
            ),
            key="ollama_repeat_penalty",
        )
        st.checkbox(
            "Ограничить длину (num_predict)",
            value=bool(st.session_state.get("ollama_use_num_predict", cfg.ollama_use_num_predict)),
            key="ollama_use_num_predict",
        )
        st.slider(
            "num_predict",
            min_value=64,
            max_value=4096,
            value=int(st.session_state.get("ollama_num_predict", cfg.ollama_num_predict)),
            step=64,
            disabled=not bool(st.session_state.get("ollama_use_num_predict", cfg.ollama_use_num_predict)),
            key="ollama_num_predict",
        )
        api_kind = selected_chat_provider(cfg)
        corp_model_kwargs_json = st.session_state.get("corp_model_kwargs_json", "{}") or "{}"
        api_base_url = st.session_state.get("api_base_url", "")
        api_key = st.session_state.get("api_key", "")
        api_model = st.session_state.get("api_model", "")
        corp_provider = st.session_state.get("corp_provider", "") or ""
    else:
        # API mode: настройки всех провайдеров редактируются всегда,
        # активного выбирает радиокнопка в чате. Состав и подписи — из реестра.
        openai_fields: dict = {}
        corp_fields: dict = {}
        gc: dict = {}
        for provider in PROVIDER_SPECS:
            st.markdown(f"**{provider.label}**")
            if provider.ui_kind == OPENAI_PROVIDER_ID:
                openai_fields = _render_api_base_key_model(
                    cfg, catalog, provider_options, kind=provider.id
                )
            elif provider.ui_kind == CORP_API_KIND:
                corp_fields = _render_api_base_key_model(
                    cfg, catalog, provider_options, kind=provider.id
                )
                corp_model_kwargs_json = corp_fields.get(
                    "corp_model_kwargs_json", corp_model_kwargs_json
                )
                corp_gen.update(
                    {key: corp_fields[key] for key in corp_gen if key in corp_fields}
                )
                corp_aux_gen.update(
                    {key: corp_fields[key] for key in corp_aux_gen if key in corp_fields}
                )
                cpt1, cpt2 = st.columns([1, 1])
                with cpt1:
                    corp_poll_timeout_s = st.number_input(
                        "poll timeout (s)",
                        min_value=10,
                        max_value=600,
                        value=int(
                            st.session_state.get(
                                "corp_poll_timeout_s", cfg.corp_poll_timeout_s
                            )
                        ),
                        key="corp_poll_timeout_s",
                    )
                with cpt2:
                    corp_poll_interval_s = st.number_input(
                        "poll interval (s)",
                        min_value=0.2,
                        max_value=10.0,
                        value=float(
                            st.session_state.get(
                                "corp_poll_interval_s", cfg.corp_poll_interval_s
                            )
                        ),
                        key="corp_poll_interval_s",
                    )
            elif provider.ui_kind == GIGACHAT_PROVIDER_ID:
                gc = _render_gigachat_settings(cfg)
                gigachat_credentials = gc["gigachat_credentials"]
                gigachat_scope = gc["gigachat_scope"]
                gigachat_model = gc["gigachat_model"]
                gigachat_base_url = gc["gigachat_base_url"]
                gigachat_ca_bundle_file = gc["gigachat_ca_bundle_file"]
                gigachat_verify_ssl_certs = gc["gigachat_verify_ssl_certs"]
                gigachat_timeout_s = gc["gigachat_timeout_s"]
                gigachat_temperature = gc["gigachat_temperature"]
                gigachat_max_tokens = gc["gigachat_max_tokens"]
                gigachat_context_window = gc["gigachat_context_window"]
                gigachat_aux_model = gc["gigachat_aux_model"]
            else:
                raise ValueError(
                    f"Нет UI-рендерера для провайдера: {provider.id}"
                )

        api_fields = {**corp_fields, **openai_fields}
        api_base_url = api_fields["api_base_url"]
        api_key = api_fields["api_key"]
        api_model = api_fields["api_model"]
        api_aux_model = api_fields.get("api_aux_model", "")
        corp_provider = api_fields["corp_provider"]
        corp_aux_provider = api_fields.get("corp_aux_provider", "") or ""
        corp_aux_model_kwargs_json = api_fields.get(
            "corp_aux_model_kwargs_json", "{}"
        )
        openai_base_url = api_fields["openai_base_url"]
        openai_api_key = api_fields["openai_api_key"]
        openai_model = api_fields["openai_model"]
        openai_aux_model = api_fields.get("openai_aux_model", "")
        api_kind = selected_chat_provider(cfg)

        ollama_model = st.session_state.get("ollama_model", "")
        ollama_base_url = st.session_state.get("ollama_base_url", "")

    st.markdown("**Контекст для ИИ**")
    st.number_input(
        "Бюджет контекста: архетипы (токены)",
        min_value=1000,
        max_value=200000,
        step=1000,
        value=int(
            st.session_state.get(
                "context_tokens_archetypes",
                getattr(cfg, "context_tokens_archetypes", 10000),
            )
        ),
        key="context_tokens_archetypes",
        help=(
            "Сколько токенов отводить на ADL-контекст во вкладке «Архетипы». "
            "10 000 ≈ 30 000 символов. Больше — больше архетипов, "
            "но выше риск шума и дольше ответ."
        ),
    )
    st.number_input(
        "Бюджет контекста: поля (токены)",
        min_value=1000,
        max_value=200000,
        step=1000,
        value=int(
            st.session_state.get(
                "context_tokens_fields",
                getattr(cfg, "context_tokens_fields", 10000),
            )
        ),
        key="context_tokens_fields",
        help=(
            "Сколько токенов отводить на ADL-контекст во вкладке «Поля». "
            "10 000 ≈ 30 000 символов. Поля короткие, поэтому их "
            "обычно помещается много."
        ),
    )

    return {
        "llm_mode": llm_mode,
        "ollama_model": ollama_model,
        "ollama_base_url": ollama_base_url,
        "api_kind": api_kind,
        "chat_provider": str(
            st.session_state.get("chat_provider") or cfg.chat_provider or ""
        ),
        "api_base_url": api_base_url,
        "api_key": api_key,
        "api_model": api_model,
        "openai_base_url": openai_base_url,
        "openai_api_key": openai_api_key,
        "openai_model": openai_model,
        "corp_provider": corp_provider,
        "corp_model_kwargs_json": corp_model_kwargs_json,
        "corp_poll_timeout_s": int(corp_poll_timeout_s),
        "corp_poll_interval_s": float(corp_poll_interval_s),
        **corp_gen,
        **corp_aux_gen,
        "gigachat_credentials": gigachat_credentials,
        "gigachat_scope": gigachat_scope,
        "gigachat_model": gigachat_model,
        "gigachat_base_url": gigachat_base_url,
        "gigachat_ca_bundle_file": gigachat_ca_bundle_file,
        "gigachat_verify_ssl_certs": bool(gigachat_verify_ssl_certs),
        "gigachat_timeout_s": float(gigachat_timeout_s),
        "gigachat_temperature": float(gigachat_temperature),
        "gigachat_max_tokens": int(gigachat_max_tokens),
        "gigachat_context_window": int(gigachat_context_window),
        "llm_aux_model_enabled": bool(llm_aux_model_enabled),
        "ollama_aux_model": ollama_aux_model,
        "api_aux_model": api_aux_model,
        "openai_aux_model": openai_aux_model,
        "corp_aux_provider": corp_aux_provider,
        "corp_aux_model_kwargs_json": corp_aux_model_kwargs_json,
        "gigachat_aux_model": gigachat_aux_model,
    }

