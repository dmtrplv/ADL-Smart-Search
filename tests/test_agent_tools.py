import numpy as np

from adl_smart_search.agent import AgentSearchConfig, AgentToolkit


class _FixedEmbedder:
    is_loaded = True

    def encode(self, texts, normalize_embeddings=True):
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))


class _ColdEmbedder(_FixedEmbedder):
    is_loaded = False


def _docs():
    return [
        {
            "file": "Local/Observations/openEHR-EHR-OBSERVATION.body_temperature.v2.adl",
            "source": "local",
            "anchor": "body temperature temperature body temperature",
            "full_context": (
                "МЕТАДАННЫЕ:\n"
                'ЦЕЛЬ: "Измерить температуру тела."\n'
                'ИСПОЛЬЗОВАНИЕ: "Для наблюдения за температурой."\n'
                "СТРУКТУРА:\n"
                "- Температура тела (at0004) | DV_QUANTITY\n"
                "    Описание: Значение температуры"
            ),
        },
        {
            "file": "entry/observation/openEHR-EHR-OBSERVATION.body_temperature.v2.adl",
            "source": "ckm",
            "anchor": "body temperature temperature body temperature",
            "full_context": (
                "ЦЕЛЬ: \"Record body temperature.\"\n"
                "СТРУКТУРА:\n"
                "- Temperature (at0004) | DV_QUANTITY"
            ),
        },
        {
            "file": "Local/Observations/openEHR-EHR-OBSERVATION.blood_pressure.v1.adl",
            "source": "local",
            "anchor": "blood pressure",
            "full_context": 'ЦЕЛЬ: "Измерить давление."\nСТРУКТУРА:\n- Систолическое (at0001) | DV_QUANTITY',
        },
    ]


def _field_docs():
    return [
        {
            "file": "Local/Observations/openEHR-EHR-OBSERVATION.body_temperature.v2.adl",
            "source": "local",
            "at_code": "at0004",
            "field": "Температура тела",
            "rm_type": "ELEMENT",
            "value_types": ["DV_QUANTITY"],
            "path": "Body temperature > Температура тела",
            "text": "- Температура тела (at0004) | DV_QUANTITY\n    Значения: Число (Cel)",
            "anchor": "температура тела at0004",
        },
        {
            "file": "entry/observation/openEHR-EHR-OBSERVATION.blood_pressure.v1.adl",
            "source": "ckm",
            "at_code": "at0005",
            "field": "Systolic blood pressure",
            "rm_type": "ELEMENT",
            "value_types": ["DV_QUANTITY"],
            "path": "Blood pressure > Systolic blood pressure",
            "text": "- Systolic blood pressure (at0005) | DV_QUANTITY\n    Значения: Число (mm[Hg])",
            "anchor": "systolic blood pressure at0005",
        },
    ]


def _toolkit(**kwargs):
    docs = kwargs.pop("docs", None)
    if docs is None:
        docs = _docs()
    field_docs = kwargs.pop("field_docs", None)
    if field_docs is None:
        field_docs = _field_docs()
    config = kwargs.pop(
        "config",
        AgentSearchConfig(
            sim_floor=0.0,
            sim_floor_pure=0.0,
            sim_floor_pure_cross=0.0,
            simi_pref_eps=1e-4,
            max_results=10,
        ),
    )
    embedder = kwargs.pop("embedder", _FixedEmbedder())
    return AgentToolkit(
        docs=docs,
        vectors=np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(docs), 1)),
        embedder=embedder,
        field_docs=field_docs,
        field_vectors=np.tile(
            np.array([[1.0, 0.0]], dtype=np.float32), (len(field_docs), 1)
        ),
        config=config,
        enabled_sources=["local", "ckm"],
        source_labels={"local": "Локальная", "ckm": "CKM"},
        **kwargs,
    )


def test_openai_tools_use_registry_and_dynamic_sources():
    toolkit = _toolkit()
    tools = toolkit.openai_tools()

    assert [t["function"]["name"] for t in tools] == [
        "search_archetypes",
        "search_fields",
        "get_archetype",
    ]
    sources_enum = tools[0]["function"]["parameters"]["properties"]["sources"]["items"]["enum"]
    assert sources_enum == ["local", "ckm"]


def test_search_archetypes_groups_sources_and_exposes_source_refs():
    toolkit = _toolkit()

    result = toolkit.execute("search_archetypes", {"query": "body temperature"})

    assert result.ok is True
    matched = [
        item
        for item in result.payload["results"]
        if item["id"] == "openEHR-EHR-OBSERVATION.body_temperature.v2"
    ]
    assert len(matched) == 1
    item = matched[0]
    assert item["class"] == "OBSERVATION"
    assert set(item["sources"]) == {"local", "ckm"}
    assert "температур" in item["snippet"].lower() or "body" in item["snippet"].lower()
    assert {ref["source"] for ref in result.sources} >= {"local", "ckm"}
    assert all(ref["kind"] == "archetype" for ref in result.sources)


def test_search_archetypes_honors_source_and_class_filters():
    toolkit = _toolkit()

    ckm_only = toolkit.execute(
        "search_archetypes", {"query": "body temperature", "sources": ["ckm"], "limit": 1}
    )
    filtered_out = toolkit.execute(
        "search_archetypes", {"query": "body temperature", "class_filter": ["ACTION"]}
    )

    assert ckm_only.payload["count"] == 1
    assert ckm_only.payload["results"][0]["sources"] == ["ckm"]
    assert [ref["source"] for ref in ckm_only.sources] == ["ckm"]
    assert filtered_out.payload["count"] == 0
    assert "note" in filtered_out.payload


def test_search_archetypes_translates_query_for_ckm():
    calls = []

    def translate(query):
        calls.append(query)
        return "body temperature"

    toolkit = _toolkit(translate_query=translate)

    result = toolkit.execute(
        "search_archetypes", {"query": "температура тела", "sources": ["ckm"]}
    )

    assert calls == ["температура тела"]
    assert result.payload["query"] == "температура тела"
    assert result.payload["count"] >= 1


def test_search_fields_returns_archetype_at_code_units_and_refs():
    toolkit = _toolkit()

    result = toolkit.execute("search_fields", {"query": "температура тела"})

    assert result.ok is True
    assert result.payload["count"] >= 1
    item = result.payload["results"][0]
    assert item["archetype_id"] == "openEHR-EHR-OBSERVATION.body_temperature.v2"
    assert item["at_code"] == "at0004"
    assert item["field"] == "Температура тела"
    assert item["value_types"] == ["DV_QUANTITY"]
    assert item["units"] == ["Cel"]
    assert result.sources[0]["kind"] == "field"
    assert result.sources[0]["at_code"] == "at0004"


def test_search_fields_dv_filter_and_validation():
    toolkit = _toolkit()

    no_match = toolkit.execute(
        "search_fields", {"query": "температура тела", "dv_filter": ["DV_TEXT"]}
    )
    bad_filter = toolkit.execute(
        "search_fields", {"query": "температура тела", "dv_filter": ["NOT_A_TYPE"]}
    )
    bad_limit = toolkit.execute(
        "search_archetypes", {"query": "body temperature", "limit": "много"}
    )

    assert no_match.payload["count"] == 0
    assert "error" in bad_filter.payload
    assert "error" in bad_limit.payload
    assert bad_filter.ok is False and bad_limit.ok is False


def test_get_archetype_prefers_local_and_supports_explicit_source():
    toolkit = _toolkit()

    default = toolkit.execute(
        "get_archetype", {"id": "openEHR-EHR-OBSERVATION.body_temperature.v2"}
    )
    from_ckm = toolkit.execute(
        "get_archetype",
        {"id": "openEHR-EHR-OBSERVATION.body_temperature.v2", "source": "ckm"},
    )
    by_path = toolkit.execute(
        "get_archetype",
        {
            "file": "Local/Observations/openEHR-EHR-OBSERVATION.body_temperature.v2.adl"
        },
    )

    assert default.ok is True
    assert default.payload["source"] == "local"
    assert default.payload["available_sources"] == ["local", "ckm"]
    assert "at0004" in default.payload["structure"]
    assert default.payload["truncated"] is False
    assert "note" in default.payload
    assert from_ckm.payload["source"] == "ckm"
    assert "Record body temperature" in from_ckm.payload["purpose"]
    assert by_path.payload["id"] == "openEHR-EHR-OBSERVATION.body_temperature.v2"


def test_get_archetype_missing_returns_error_and_sources_are_not_added():
    toolkit = _toolkit()

    result = toolkit.execute("get_archetype", {"id": "openEHR-EHR-OBSERVATION.unknown.v1"})

    assert result.ok is False
    assert "не найден" in result.payload["error"].lower()
    assert result.sources == []


def test_search_warmup_callback_fires_only_when_model_is_not_loaded():
    cold_calls = []
    cold = _toolkit(
        embedder=_ColdEmbedder(),
        on_model_warmup=lambda: cold_calls.append("cold"),
    )
    warm_calls = []
    warm = _toolkit(
        embedder=_FixedEmbedder(),
        on_model_warmup=lambda: warm_calls.append("warm"),
    )

    cold_result = cold.execute("search_archetypes", {"query": "body temperature"})
    warm_result = warm.execute("search_archetypes", {"query": "body temperature"})

    assert cold_result.ok is True
    assert warm_result.ok is True
    assert cold_calls == ["cold"]
    assert warm_calls == []


def test_unknown_tool_and_missing_query_return_errors():
    toolkit = _toolkit()

    unknown = toolkit.execute("no_such_tool", {})
    no_query = toolkit.execute("search_archetypes", {})

    assert unknown.ok is False
    assert "available_tools" in unknown.payload
    assert no_query.ok is False
    assert "query" in no_query.payload["error"]
