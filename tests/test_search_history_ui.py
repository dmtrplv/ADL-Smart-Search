from streamlit.testing.v1 import AppTest

SEARCH_TAB_APP = """
from types import SimpleNamespace

import numpy as np
import streamlit as st

from adl_smart_search.ui.search_tab import SearchTabSpec, render_search_tab


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        out = []
        for text in texts:
            out.append([1.0, 0.0] if "alpha" in (text or "").lower() else [0.0, 1.0])
        return np.asarray(out, dtype=np.float32)


def render_name(doc, md, dev_mode, fn, sources):
    st.markdown(f"RESULT:{doc.get('file')}")


def render_details(*args, **kwargs):
    return None


cfg = SimpleNamespace(
    simi_pref_eps=1e-4,
    llm_mode="api",
    chat_provider="openai_compatible",
    embed_model_name="fake",
)
sources = [
    SimpleNamespace(name="local", label="Локальная", enabled=True, index_dir="missing-local"),
    SimpleNamespace(name="ckm", label="CKM", enabled=True, index_dir="missing-ckm"),
]
ctx = SimpleNamespace(
    dev_mode=False,
    cfg=cfg,
    sources=sources,
    source_labels={"local": "Локальная", "ckm": "CKM"},
    resources=None,
    embedder=FakeEmbedder(),
    llm_provider=None,
    llm_aux_provider=None,
    llm_setup_msg="",
    keyword_bonus=0.5,
    phrase_bonus=0.15,
    misuse_penalty=0.5,
    weak_match_penalty=0.25,
    enable_misuse_penalty=True,
    enable_weak_match_penalty=True,
    auto_strictness=0.6,
    max_results=10,
    sim_floor=0.30,
    sim_floor_pure=0.55,
    sim_floor_pure_cross=0.30,
    sim_low_confidence=0.45,
)
docs = [
    {"file": "alpha.adl", "source": "local", "anchor": "alpha", "text": "alpha"},
    {"file": "beta.adl", "source": "local", "anchor": "beta", "text": "beta"},
]
vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
spec = SearchTabSpec(
    prefix="arch",
    top_caption="Архетипы",
    query_help="Запрос",
    filter_label="Класс",
    filter_help="Фильтр",
    filter_options=["A", "B"],
    filter_key="arch_class_filter",
    filter_matches=lambda selected, doc: True,
    vocab_key="arch_token_vocab",
    min_k=1,
    result_count_label="Найдено:",
    pick_all_label="Выбрать все",
    make_pick_key=lambda doc, idx: f"arch_pick_{doc.get('file', '')}",
    render_result_name=render_name,
    render_result_details=render_details,
    result_label=lambda doc: str(doc.get("file") or ""),
    default_question_key="default_question_archetypes",
    build_context=lambda *args, **kwargs: "context",
    select_first_warning="Выберите результат",
    stale_warning="Выбор изменился",
)
render_search_tab(ctx, spec, docs, vectors)
"""


def _search(at: AppTest, query: str) -> None:
    at.text_input(key="arch_query").set_value(query)
    next(button for button in at.button if button.label == "Искать").click().run()


def test_search_history_restores_query_and_results():
    at = AppTest.from_string(SEARCH_TAB_APP, default_timeout=30).run()

    _search(at, "alpha")
    _search(at, "beta")

    history = at.session_state["arch_search_history"]
    assert [entry["query"] for entry in history] == ["beta", "alpha"]
    assert at.session_state["arch_top_indices"] == [1]

    next(button for button in at.button if button.label.startswith("alpha")).click().run()

    assert at.text_input(key="arch_query").value == "alpha"
    assert at.session_state["arch_top_indices"] == [0]
    assert at.session_state["arch_selected"] == []
    assert len(at.session_state["arch_search_history"]) == 2


def test_restoring_history_clears_selection_for_same_archetype():
    at = AppTest.from_string(SEARCH_TAB_APP, default_timeout=30).run()
    _search(at, "alpha")

    result_checkbox = next(
        checkbox for checkbox in at.checkbox if checkbox.key != "arch_pick_all"
    )
    result_checkbox.check().run()
    assert at.session_state["arch_selected"] == [0]

    next(button for button in at.button if button.label.startswith("alpha")).click().run()

    assert at.session_state["arch_selected"] == []
    assert at.session_state["arch_selected_persisted"] == []
    assert at.session_state["arch_selection_epoch"] == 1
    checks = [c for c in at.checkbox if c.key != "arch_pick_all"]
    assert checks
    assert all(not checkbox.value for checkbox in checks)
    assert all(checkbox.key.endswith("__sel1") for checkbox in checks)


def test_search_history_changed_index_warns_and_does_not_restore_results():
    at = AppTest.from_string(SEARCH_TAB_APP, default_timeout=30).run()
    _search(at, "alpha")
    history = at.session_state["arch_search_history"]
    history[0]["index_fingerprint"] = ("changed",)
    at.run()

    next(button for button in at.button if button.label.startswith("alpha")).click().run()

    assert any("Индексы изменились" in warning.value for warning in at.warning)
    assert at.text_input(key="arch_query").value == "alpha"
    assert at.session_state["arch_searched"] is False
    assert at.session_state["arch_top_indices"] == []
