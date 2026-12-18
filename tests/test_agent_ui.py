import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from adl_smart_search.ui.agent_view import AGENT_CHAT_CSS
from adl_smart_search.ui.search_tab import CHAT_SIDEBAR_CSS

APP = str(Path(__file__).resolve().parents[1] / "app.py")
FIXTURE_PROMPTS = Path(__file__).resolve().parent / "fixtures" / "prompts.json"


def _prepare(tmp_path, monkeypatch):
    adl_dir = tmp_path / "adl"
    adl_dir.mkdir()
    monkeypatch.setenv("ADL_DIR", str(adl_dir))
    monkeypatch.setenv("ADL_INDEX_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ADL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("ADL_LOCAL_DIR", str(tmp_path / "local"))
    monkeypatch.setenv("ADL_DEV_MODE", "0")
    for key in ("OPENAI_API_KEY", "ADL_REPO_ROOT", "ADL_DATA_ROOT"):
        monkeypatch.delenv(key, raising=False)
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.setenv("ADL_ENV_FILE", str(empty_env))


def _toggle_by_label(at: AppTest, label: str):
    return next(toggle for toggle in at.toggle if toggle.label == label)


def test_agent_mode_toggle_hides_tabs_and_shows_llm_setup_notice(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    at = AppTest.from_file(APP, default_timeout=120).run()

    agent_toggle = _toggle_by_label(at, "ИИ-помощник (alpha)")
    assert agent_toggle.value is False
    assert any(item.key == "arch_query" for item in at.text_input)

    agent_toggle.set_value(True).run()

    assert not any(item.key == "arch_query" for item in at.text_input)
    assert any("ИИ-помощник (alpha)" in item.value for item in at.subheader)
    assert any("ИИ Соцблока" in item.value for item in at.caption)
    assert any("OpenAI" in item.value for item in at.warning)
    assert len(at.chat_input) == 1
    assert at.chat_input[0].disabled is True

    _toggle_by_label(at, "ИИ-помощник (alpha)").set_value(False).run()
    assert any(item.key == "arch_query" for item in at.text_input)


def test_agent_mode_warns_when_agent_prompt_missing(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    data = json.loads(FIXTURE_PROMPTS.read_text(encoding="utf-8"))
    data.pop("agent_system", None)
    custom_prompts = tmp_path / "prompts_without_agent.json"
    custom_prompts.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("ADL_PROMPTS_FILE", str(custom_prompts))

    at = AppTest.from_file(APP, default_timeout=120).run()
    _toggle_by_label(at, "ИИ-помощник (alpha)").set_value(True).run()

    assert any("agent_system" in item.value for item in at.warning)


def test_agent_mode_uses_openai_provider_even_if_chat_provider_differs(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "llm.json").write_text(
        json.dumps(
            {
                "chat_provider": "gigachat",
                "openai_base_url": "https://example.test/api",
                "openai_model": "Qwen4",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert at.session_state["chat_provider_choice"] == "gigachat"
    assert at.session_state["chat_provider_saved"] == "gigachat"

    _toggle_by_label(at, "ИИ-помощник (alpha)").set_value(True).run()

    # Сессионный выбор провайдера для обычного чата не подменяется.
    assert at.session_state["chat_provider_saved"] == "gigachat"
    assert any("ИИ Соцблока" in item.value for item in at.caption)
    assert not any("OpenAI" in item.value for item in at.warning)
    assert len(at.chat_input) == 1
    assert at.chat_input[0].disabled is False

    _toggle_by_label(at, "ИИ-помощник (alpha)").set_value(False).run()
    assert at.session_state["chat_provider_choice"] == "gigachat"


AGENT_VIEW_APP = """
from types import SimpleNamespace

import numpy as np
import streamlit as st

from adl_smart_search.llm import LLMAssistantTurn, LLMProvider, LLMToolCall
from adl_smart_search.ui.agent_view import render_agent_view


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))


class FakeProvider(LLMProvider):
    supports_native_tools = True

    def chat_with_tools(self, messages, tools, *, tool_choice="auto"):
        last = str((messages[-1] if messages else {}).get("content") or "")
        if "без источников" in last.lower():
            return LLMAssistantTurn(content="Просто ответ без базы.")
        if any(m.get("role") == "tool" for m in messages):
            return LLMAssistantTurn(
                content="Подходит `openEHR-EHR-OBSERVATION.body_temperature.v2` (at0004)."
            )
        return LLMAssistantTurn(
            tool_calls=[
                LLMToolCall(
                    id="call-1",
                    name="search_archetypes",
                    arguments={"query": "температура тела"},
                )
            ]
        )

    def chat(self, messages):
        return "Итоговый ответ после лимита"


st.session_state.setdefault("prompt_agent_system", "Тестовый агентский промпт.")
st.session_state.setdefault("system_prompt", "")
cfg = SimpleNamespace(
    simi_pref_eps=1e-4,
    llm_mode="api",
    chat_provider="openai_compatible",
    embed_model_name="fake",
)
sources = [SimpleNamespace(name="local", label="Локальная", enabled=True)]
docs = [
    {
        "file": "Local/Observations/openEHR-EHR-OBSERVATION.body_temperature.v2.adl",
        "source": "local",
        "anchor": "body temperature",
        "full_context": (
            "ЦЕЛЬ: \\"Измерить температуру тела.\\"\\n"
            "СТРУКТУРА:\\n"
            "- Температура тела (at0004) | DV_QUANTITY"
        ),
    }
]
ctx = SimpleNamespace(
    dev_mode=False,
    cfg=cfg,
    docs=docs,
    vectors=np.array([[1.0, 0.0]], dtype=np.float32),
    field_docs=[],
    field_vectors=np.zeros((0, 2), dtype=np.float32),
    embedder=FakeEmbedder(),
    llm_provider=FakeProvider(),
    llm_aux_provider=None,
    llm_setup_msg="",
    sources=sources,
    source_labels={"local": "Локальная"},
    resources=None,
    keyword_bonus=0.5,
    phrase_bonus=0.15,
    misuse_penalty=0.5,
    weak_match_penalty=0.25,
    enable_misuse_penalty=True,
    enable_weak_match_penalty=True,
    auto_strictness=0.6,
    max_results=10,
    sim_floor=0.0,
    sim_floor_pure=0.0,
    sim_floor_pure_cross=0.0,
)
render_agent_view(ctx)
"""


def test_agent_view_sends_question_shows_sources_and_clears_chat():
    at = AppTest.from_string(AGENT_VIEW_APP, default_timeout=30).run()

    assert len(at.chat_input) == 1
    assert at.chat_input[0].disabled is False
    assert any("ИИ Соцблока" in caption.value for caption in at.caption)
    assert any("Требуется запущенный OpenVPN" in caption.value for caption in at.caption)
    assert any(button.label == "Новый чат" for button in at.button)

    at.chat_input[0].set_value("Какая температура тела?").run()

    chats = at.session_state["agent_chats"]
    assert len(chats) == 1
    old_chat_id = chats[0]["id"]
    assert chats[0]["title"] == "Какая температура тела?"
    messages = chats[0]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert "body_temperature" in messages[1]["content"]
    assert messages[1]["sources"][0]["kind"] == "archetype"
    assert messages[1]["sources"][0]["source"] == "local"
    labels = [expander.label for expander in at.expander]
    assert labels == ["Источники (1)"]
    assert any("body_temperature.v2" in item.value for item in at.code)
    assert any("Температура тела" in str(item.proto.body) for item in at.get("html"))

    next(button for button in at.button if button.label == "Новый чат").click().run()

    assert at.session_state["agent_active_chat_id"] != old_chat_id
    assert len(at.session_state["agent_chats"]) == 1
    assert at.session_state["agent_chats"][0]["messages"] == messages
    assert len(at.chat_message) == 0

    # Клик по чату в сайдбаре возвращает его сообщения.
    next(
        button for button in at.button if button.label == "Какая температура тела?"
    ).click().run()
    assert at.session_state["agent_active_chat_id"] == old_chat_id
    assert len(at.chat_message) == 2


def test_agent_sources_have_single_expander_level_and_tabs():
    at = AppTest.from_string(AGENT_VIEW_APP, default_timeout=30).run()
    at.session_state["agent_chat_messages"] = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "a",
            "sources": [
                {
                    "kind": "archetype",
                    "source": "local",
                    "file": "Local/Observations/openEHR-EHR-OBSERVATION.body_temperature.v2.adl",
                    "id": "openEHR-EHR-OBSERVATION.body_temperature.v2",
                },
                {
                    "kind": "field",
                    "source": "local",
                    "file": "Local/Observations/openEHR-EHR-OBSERVATION.body_temperature.v2.adl",
                    "at_code": "at0004",
                    "path": "",
                    "field": "Температура тела",
                    "archetype_id": "openEHR-EHR-OBSERVATION.body_temperature.v2",
                },
            ],
        },
    ]
    at.run()

    labels = [expander.label for expander in at.expander]
    assert labels == ["Источники (2)"]
    assert not any("Метаданные и структура архетипа" in label for label in labels)


def test_chat_code_highlighting_is_not_overridden_in_either_chat():
    for css in (AGENT_CHAT_CSS, CHAT_SIDEBAR_CSS):
        assert 'stChatMessageContent"] code' not in css


def test_agent_chat_css_keeps_sidebar_and_collapse_control():
    assert 'section[data-testid="stSidebar"]' not in AGENT_CHAT_CSS
    assert "stSidebarCollapsedControl" not in AGENT_CHAT_CSS


def test_agent_view_marks_answer_without_sources():
    at = AppTest.from_string(AGENT_VIEW_APP, default_timeout=30).run()

    at.chat_input[0].set_value("Ответь без источников").run()

    messages = at.session_state["agent_chats"][0]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["role"] == "assistant"
    assert messages[1]["sources"] == []
    assert any("Ответ без опоры на базу" in c.value for c in at.caption)
