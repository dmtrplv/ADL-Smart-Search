from types import SimpleNamespace

import numpy as np

import scripts.eval_ranking as eval_ranking
from adl_smart_search.search_service import run_search


class _FixedEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        return np.ones((len(texts), 2), dtype=np.float32)


def _doc(path: str, source: str, text: str) -> dict:
    return {"file": path, "source": source, "anchor": text, "text": text}


def test_run_search_returns_scores_groups_and_remapped_positions():
    docs_all = [
        _doc("Local/other.v1.adl", "local", "other"),
        _doc(
            "Local/openEHR-EHR-OBSERVATION.body_weight.v2.adl",
            "local",
            "body weight",
        ),
        _doc(
            "ckm/openEHR-EHR-OBSERVATION.body_weight.v2.adl",
            "ckm",
            "body weight",
        ),
    ]
    docs = docs_all[1:]
    vectors = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)

    result = run_search(
        docs=docs,
        vectors=vectors,
        embedder=_FixedEmbedder(),
        query="body weight",
        all_docs=docs_all,
        positions=[1, 2],
        group_key=lambda d: d["file"].split("/")[-1],
    )

    assert result.top_indices == [1, 2]
    assert result.result_groups == [[1, 2]]
    assert result.visible_count == 1
    assert set(result.debug_back) == {1, 2}
    assert set(result.score_back) == {1, 2}
    assert sorted(item["index"] for item in result.suggestions) == [1, 2]


def test_run_search_empty_docs_returns_empty_result():
    result = run_search(
        docs=[],
        vectors=np.zeros((0, 2), dtype=np.float32),
        embedder=_FixedEmbedder(),
        query="body weight",
    )

    assert result.scores.size == 0
    assert result.similarities.size == 0
    assert result.top_indices == []
    assert result.result_groups == []


def _eval_ctx(docs, field_docs):
    cfg = SimpleNamespace(
        keyword_bonus=0.5,
        phrase_bonus=0.0,
        misuse_penalty=0.5,
        weak_match_penalty=0.25,
        enable_misuse_penalty=True,
        enable_weak_match_penalty=True,
        auto_strictness=0.6,
        max_results=10,
        sim_floor=0.3,
        sim_floor_pure=0.55,
        sim_floor_pure_cross=0.42,
        simi_pref_eps=1e-4,
    )
    return SimpleNamespace(
        cfg=cfg,
        embedder=object(),
        docs=docs,
        vectors=np.zeros((len(docs), 2), dtype=np.float32),
        field_docs=field_docs,
        field_vectors=np.zeros((len(field_docs), 2), dtype=np.float32),
        arch_vocab={"body"},
        field_vocab={"pulse"},
        arch_lexical=object(),
        field_lexical=object(),
    )


def test_eval_search_ids_uses_shared_service_for_archetypes(monkeypatch):
    captured = {}

    def fake_run_search(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(result_groups=[[1]], top_indices=[1])

    monkeypatch.setattr(eval_ranking, "run_search", fake_run_search)
    docs = [
        _doc("Local/a.v1.adl", "local", "body weight"),
        _doc("ckm/openEHR-EHR-OBSERVATION.body_weight.v2.adl", "ckm", "body weight"),
    ]
    ctx = _eval_ctx(docs, [])

    ids = eval_ranking.search_ids(
        ctx, {"kind": "archetype", "query": "вес", "sources": ["ckm"]}
    )

    assert ids == ["openEHR-EHR-OBSERVATION.body_weight.v2"]
    assert captured["positions"] == [1]
    assert [d["file"] for d in captured["docs"]] == [docs[1]["file"]]
    assert captured["extend_k"] == 0
    assert captured["group_key"] is eval_ranking._archetype_version_key
    assert captured["lexical_index"] is ctx.arch_lexical
    assert captured["cross_floor"] == 0.42


def test_eval_search_ids_uses_shared_service_for_fields(monkeypatch):
    captured = {}

    def fake_run_search(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(result_groups=[[0]], top_indices=[0])

    monkeypatch.setattr(eval_ranking, "run_search", fake_run_search)
    field_docs = [
        {
            "file": "Local/openEHR-EHR-OBSERVATION.body_weight.v2.adl",
            "at_code": "at0001",
            "source": "local",
            "anchor": "pulse",
            "text": "pulse",
        }
    ]
    ctx = _eval_ctx([], field_docs)

    ids = eval_ranking.search_ids(ctx, {"kind": "field", "query": "пульс"})

    assert ids == ["openEHR-EHR-OBSERVATION.body_weight.v2#at0001"]
    assert captured["group_key"] is None
    assert captured["extend_k"] == 0
    assert captured["lexical_index"] is ctx.field_lexical
    assert captured["min_k"] == 5
    assert captured["cross_floor"] == eval_ranking.FIELD_CROSS_FLOOR
