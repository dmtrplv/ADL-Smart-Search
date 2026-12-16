from types import SimpleNamespace

from scripts.eval_ranking import evaluate_result, validate_queries


def _ctx():
    return SimpleNamespace(
        docs=[
            {"file": "a.v1.adl", "source": "local"},
            {"file": "b.v1.adl", "source": "ckm"},
        ],
        field_docs=[
            {"file": "a.v1.adl", "at_code": "at0001", "source": "local"},
        ],
    )


def test_evaluate_result_recall_mrr_and_hit():
    spec = {"expected": ["a.v1", "b.v1"]}

    result = evaluate_result(["c.v1", "b.v1", "a.v1"], spec)

    assert result["recall_at_10"] == 1.0
    assert result["hit_at_10"] is True
    assert result["first_rank"] == 2
    assert result["mrr"] == 0.5
    assert result["passed"] is True


def test_evaluate_result_miss_and_expect_empty():
    miss = evaluate_result(["c.v1"], {"expected": ["a.v1"]})
    assert miss["recall_at_10"] == 0.0
    assert miss["mrr"] == 0.0
    assert miss["passed"] is False

    empty = evaluate_result([], {"expect_empty": True})
    assert empty["passed"] is True
    assert empty["false_positives"] == 0

    false_positive = evaluate_result(["x.v1"], {"expect_empty": True})
    assert false_positive["passed"] is False
    assert false_positive["false_positives"] == 1


def test_validate_queries_checks_existing_ids_and_sources():
    ctx = _ctx()
    good = [
        {
            "id": "ok",
            "kind": "archetype",
            "query": "q",
            "sources": ["ckm"],
            "expected": ["b.v1"],
        },
        {
            "id": "field",
            "kind": "field",
            "query": "q",
            "expected": ["a.v1#at0001"],
        },
    ]
    assert validate_queries(good, ctx) == []

    bad = [
        {
            "id": "bad_source",
            "kind": "archetype",
            "query": "q",
            "sources": ["ckm"],
            "expected": ["a.v1"],
        },
        {
            "id": "bad_field",
            "kind": "field",
            "query": "q",
            "expected": ["a.v1#at9999"],
        },
        {"id": "empty", "kind": "archetype", "query": "q"},
    ]
    errors = validate_queries(bad, ctx)
    assert any("bad_source" in item for item in errors)
    assert any("bad_field" in item for item in errors)
    assert any("empty" in item for item in errors)
