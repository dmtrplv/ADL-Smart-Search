import json
from pathlib import Path
from types import SimpleNamespace

from scripts.eval_agent import evaluate_result, load_dataset

DATASET = Path(__file__).resolve().parents[1] / "eval" / "agent_queries.json"


def _result(answer: str, tools=None):
    return SimpleNamespace(
        answer=answer,
        tool_calls=[{"name": name} for name in (tools or [])],
        sources=[],
    )


def test_agent_dataset_is_valid():
    queries = load_dataset(str(DATASET))

    assert len(queries) >= 3
    assert all(item.get("question") for item in queries)
    assert all(item.get("expected_mentions") for item in queries)


def test_evaluate_agent_result_checks_mentions_and_tools():
    spec = {
        "expected_mentions": ["openEHR-EHR-OBSERVATION.body_temperature.v2", "at0004"],
        "expected_tools_any": ["search_archetypes", "search_fields"],
    }

    good = evaluate_result(
        spec,
        _result(
            "Подходит openEHR-EHR-OBSERVATION.body_temperature.v2, поле at0004.",
            ["search_fields"],
        ),
    )
    no_tool = evaluate_result(
        spec,
        _result(
            "openEHR-EHR-OBSERVATION.body_temperature.v2 и at0004",
            ["get_archetype"],
        ),
    )
    missing = evaluate_result(
        spec,
        _result("openEHR-EHR-OBSERVATION.body_temperature.v2", ["search_archetypes"]),
    )

    assert good["passed"] is True
    assert good["missing_mentions"] == []
    assert no_tool["passed"] is False
    assert no_tool["tool_ok"] is False
    assert missing["passed"] is False
    assert missing["missing_mentions"] == ["at0004"]


def test_agent_dataset_load_rejects_invalid_shape(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"queries": [{"id": "x"}]}), encoding="utf-8")

    try:
        load_dataset(str(bad))
    except ValueError as e:
        assert "question" in str(e)
    else:
        raise AssertionError("ValueError expected")
