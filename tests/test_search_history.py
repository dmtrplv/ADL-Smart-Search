from adl_smart_search import search_history


def _state_with_results():
    return {
        "arch_query": "старый запрос",
        "arch_query_saved": "старый запрос",
        "arch_source_mode": "local",
        "arch_source_mode_saved": "local",
        "arch_class_filter": ["OBSERVATION"],
        "arch_class_filter_saved": ["OBSERVATION"],
        "arch_expand_terms": ["term1", "term2"],
        "arch_expand_selected": ["term1"],
        "arch_expand_query": "старый запрос",
        "arch_expand_open": True,
        "arch_expand_results": True,
        "arch_expand_last_kind": "success",
        "arch_expand_last_msg": "Предложено: 2",
        "arch_expand_term_old": True,
        "arch_top_indices": [2, 1],
        "arch_result_groups": [[2], [1]],
        "arch_visible_count": 1,
        "arch_match_debug": {2: {"matched_unique": ["body"]}},
        "arch_score_by_idx": {2: 0.9},
        "arch_similarity_by_idx": {2: 0.8},
        "arch_bonus_by_idx": {2: 0.1},
        "arch_penalty_by_idx": {2: 1.0},
        "arch_zscore_by_idx": {2: 0.0},
        "arch_suggestions": [{"index": 0, "sim": 0.3}],
        "arch_translation_note": "translated",
        "arch_query_en_used": "body",
        "arch_query_en": "body",
        "arch_scores": [0.9, 0.8],
        "arch_expanded_query": "старый запрос | term1",
        "arch_empty_kind": "",
        "arch_searched": True,
    }


def test_make_snapshot_copies_form_and_result_state():
    state = _state_with_results()

    snapshot = search_history.make_snapshot(
        "arch",
        state,
        query="старый запрос",
        source_mode="local",
        filter_selection=["OBSERVATION"],
        index_fingerprint=("sig",),
        now=123.5,
        entry_id="entry-1",
    )

    assert snapshot["id"] == "entry-1"
    assert snapshot["created_at"] == 123.5
    assert snapshot["query"] == "старый запрос"
    assert snapshot["source_mode"] == "local"
    assert snapshot["filter_selection"] == ["OBSERVATION"]
    assert snapshot["index_fingerprint"] == ("sig",)
    assert snapshot["expand"]["expand_terms"] == ["term1", "term2"]
    assert snapshot["expand"]["expand_selected"] == ["term1"]
    assert snapshot["result"]["top_indices"] == [2, 1]
    assert snapshot["result"]["result_groups"] == [[2], [1]]
    assert snapshot["result"]["translation_note"] == "translated"
    assert snapshot["result"]["searched"] is True

    # Снимок не должен меняться, если потом изменить текущее состояние.
    state["arch_top_indices"].append(99)
    state["arch_match_debug"][2]["matched_unique"].append("other")
    assert snapshot["result"]["top_indices"] == [2, 1]
    assert snapshot["result"]["match_debug"][2]["matched_unique"] == ["body"]


def test_append_snapshot_keeps_ten_newest_entries():
    history: list[dict] = []
    for number in range(12):
        snapshot = {"id": f"entry-{number}"}
        history = search_history.append_snapshot(history, snapshot)

    assert len(history) == 10
    assert [item["id"] for item in history] == [
        f"entry-{number}" for number in range(11, 1, -1)
    ]


def test_index_and_docs_validation():
    snapshot = {
        "index_fingerprint": ("a",),
        "result": {
            "top_indices": [2],
            "result_groups": [[2]],
            "suggestions": [{"index": 1, "sim": 0.3}],
        },
    }

    assert search_history.snapshot_matches_index(snapshot, ("a",)) is True
    assert search_history.snapshot_matches_index(snapshot, ("b",)) is False
    assert search_history.snapshot_fits_docs(snapshot, 3) is True
    assert search_history.snapshot_fits_docs(snapshot, 2) is False
    assert search_history.snapshot_fits_docs(snapshot, -1) is False


def test_restore_form_state_fills_widgets_and_clears_old_terminals():
    state = _state_with_results()
    snapshot = search_history.make_snapshot(
        "arch",
        state,
        query="новый запрос",
        source_mode="ckm",
        filter_selection=["OBSERVATION", "BAD"],
        index_fingerprint=("sig",),
        entry_id="entry-1",
    )
    state["arch_query"] = "другой"
    state["arch_source_mode"] = "local"
    state["arch_class_filter"] = []
    state["arch_expand_term_old"] = True

    search_history.restore_form_state(
        "arch",
        state,
        snapshot,
        filter_key="arch_class_filter",
        filter_options=["OBSERVATION", "EVALUATION"],
        source_modes=["local", "ckm", "__all__"],
        show_source_picker=True,
    )

    assert state["arch_query"] == "новый запрос"
    assert state["arch_query_saved"] == "новый запрос"
    assert state["arch_source_mode"] == "ckm"
    assert state["arch_source_mode_saved"] == "ckm"
    assert state["arch_class_filter"] == ["OBSERVATION"]
    assert state["arch_class_filter_saved"] == ["OBSERVATION"]
    assert "arch_expand_term_old" not in state
    assert state["arch_expand_terms"] == ["term1", "term2"]
    assert state["arch_expand_selected"] == ["term1"]
    assert state["arch_expand_query"] == "старый запрос"
    assert state["arch_expand_open"] is True
    assert state["arch_expand_last_msg"] == "Предложено: 2"


def test_restore_form_state_falls_back_if_source_mode_not_available():
    state = {"arch_source_mode": "local"}
    snapshot = {
        "query": "запрос",
        "source_mode": "ckm",
        "filter_selection": [],
        "expand": {},
    }

    search_history.restore_form_state(
        "arch",
        state,
        snapshot,
        filter_key="arch_class_filter",
        filter_options=[],
        source_modes=["local", "__all__"],
        show_source_picker=True,
    )

    assert state["arch_source_mode"] == "local"


def test_restore_result_state_resets_selection_and_keeps_snapshot_isolated():
    state = _state_with_results()
    snapshot = search_history.make_snapshot(
        "arch",
        state,
        query="старый запрос",
        source_mode="local",
        filter_selection=[],
        index_fingerprint=("sig",),
    )
    state["arch_pick_all"] = True
    state["arch_pick_keys"] = ["arch_pick_old"]
    state["arch_pick_group_old"] = True
    state["arch_selected"] = [2]
    state["arch_selected_persisted"] = [2]
    state["arch_chat_messages"] = [{"role": "user", "content": "история чата"}]
    state["arch_top_indices"] = []
    state["arch_searched"] = False

    search_history.reset_selection_state("arch", state)
    search_history.restore_result_state("arch", state, snapshot)

    assert state["arch_pick_all"] is False
    assert state["arch_selection_epoch"] == 1
    assert search_history.pick_widget_key("arch", "arch_pick_new", state) == (
        "arch_pick_new__sel1"
    )
    search_history.reset_selection_state("arch", state)
    assert state["arch_selection_epoch"] == 2
    assert search_history.pick_widget_key("arch", "arch_pick_new", state) == (
        "arch_pick_new__sel2"
    )
    assert state["arch_pick_keys"] == []
    assert "arch_pick_old" not in state
    assert "arch_pick_group_old" not in state
    assert state["arch_selected"] == []
    assert state["arch_selected_persisted"] == []
    assert state["arch_chat_messages"] == [{"role": "user", "content": "история чата"}]
    assert state["arch_top_indices"] == [2, 1]
    assert state["arch_result_groups"] == [[2], [1]]
    assert state["arch_visible_count"] == 1
    assert state["arch_translation_note"] == "translated"
    assert state["arch_searched"] is True

    state["arch_top_indices"].append(99)
    assert snapshot["result"]["top_indices"] == [2, 1]


def test_clear_result_state_returns_empty_defaults():
    state = _state_with_results()

    search_history.clear_result_state("arch", state)

    assert state["arch_top_indices"] == []
    assert state["arch_result_groups"] == []
    assert state["arch_visible_count"] == 0
    assert state["arch_match_debug"] == {}
    assert state["arch_searched"] is False
    assert state["arch_empty_kind"] == ""
    assert state["arch_translation_note"] == ""
