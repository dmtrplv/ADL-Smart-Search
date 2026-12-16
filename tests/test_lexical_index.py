import numpy as np

from adl_smart_search.lexical_index import LexicalIndex
from adl_smart_search.rag import build_token_vocab
from adl_smart_search.scoring import (
    _compile_lexical_patterns,
    _compile_phrase_patterns,
    _extract_keywords_for_bonus,
    _phrase_candidates,
    _scan_lexical_stats,
    compute_scores,
    compute_scores_multilingual,
)


class _Emb:
    def encode(self, texts, normalize_embeddings=True):
        return np.ones((len(texts), 2), dtype=np.float32)


def _docs():
    return [
        {
            "file": "blood_pressure.v1.adl",
            "anchor": "артериальное давление давление давление | поля: систолическое",
            "text": "измерение давления крови",
            "source": "local",
        },
        {
            "file": "ventilator.v0.adl",
            "anchor": "настройки аппарата ИВЛ",
            "text": "вентиляция лёгких и параметры вентиляции",
            "source": "local",
        },
        {
            "file": "pain.v0.adl",
            "anchor": "боль в груди",
            "text": "оценка боли",
            "source": "local",
        },
        {
            "file": "misuse.v0.adl",
            "anchor": "обычный документ",
            "text": "описание без совпадений",
            "misuse": "не применять при давлении",
            "source": "local",
        },
        {
            "file": "anchor_only.v0.adl",
            "anchor": "давление",
            "text": "совершенно другое описание",
            "source": "local",
        },
        {
            "file": "ckm_pressure.v1.adl",
            "anchor": "blood pressure",
            "text": "measurement of pressure",
            "source": "ckm",
        },
    ]


def _query_parts(query, vocab):
    kws = _extract_keywords_for_bonus(query, token_vocab=vocab)
    patterns = _compile_lexical_patterns(kws)
    phrase_patterns = _compile_phrase_patterns(_phrase_candidates(query))
    return kws, patterns, phrase_patterns


def _assert_stats_equal(old, new):
    for key in old:
        a, b = old[key], new[key]
        if isinstance(a, np.ndarray):
            assert a.shape == b.shape, key
            assert np.allclose(a, b), key
        else:
            assert a == b, (key, a, b)


def test_lexical_index_matches_old_scan_for_keywords_and_phrases():
    docs = _docs()
    vocab = build_token_vocab(docs, field="anchor")
    idx = LexicalIndex(docs)
    for query in (
        "артериальное давление",
        "вентиляция",
        "ИВЛ",
        "боль в груди",
        "давление",
        "квантовый двигатель",
    ):
        kws, patterns, phrase_patterns = _query_parts(query, vocab)
        old = _scan_lexical_stats(docs, kws, patterns, phrase_patterns)
        new = idx.scan(docs, kws, patterns, phrase_patterns)
        _assert_stats_equal(old, new)


def test_lexical_index_matches_old_scan_with_filtered_positions():
    docs = _docs()
    vocab = build_token_vocab(docs, field="anchor")
    idx = LexicalIndex(docs)
    positions = [1, 2, 4, 5]
    filtered = [docs[i] for i in positions]
    kws, patterns, phrase_patterns = _query_parts("давление в груди", vocab)

    old = _scan_lexical_stats(filtered, kws, patterns, phrase_patterns)
    new = idx.scan(
        filtered, kws, patterns, phrase_patterns, doc_positions=positions
    )

    _assert_stats_equal(old, new)


def test_compute_scores_matches_with_and_without_lexical_index():
    docs = _docs()
    vectors = np.ones((len(docs), 2), dtype=np.float32)
    embedder = _Emb()
    idx = LexicalIndex(docs)
    vocab = build_token_vocab(docs, field="anchor")
    kwargs = dict(
        query="давление",
        docs=docs,
        vectors=vectors,
        embedder=embedder,
        keyword_bonus=0.5,
        phrase_bonus=0.15,
        token_vocab=vocab,
    )

    old = compute_scores(**kwargs)
    new = compute_scores(**kwargs, lexical_index=idx)

    for a, b in zip(old, new):
        if isinstance(a, np.ndarray):
            assert np.allclose(a, b)
        else:
            assert a == b


def test_multilingual_scores_match_with_lexical_index_and_positions():
    docs = _docs()
    vectors = np.ones((len(docs), 2), dtype=np.float32)
    embedder = _Emb()
    idx = LexicalIndex(docs)
    vocab = build_token_vocab(docs, field="anchor")
    positions = [0, 1, 2, 3, 4, 5]
    kwargs = dict(
        query="давление",
        docs=docs,
        vectors=vectors,
        embedder=embedder,
        query_en="blood pressure",
        keyword_bonus=0.5,
        phrase_bonus=0.15,
        token_vocab=vocab,
    )

    old = compute_scores_multilingual(**kwargs)
    new = compute_scores_multilingual(
        **kwargs, lexical_index=idx, lexical_positions=positions
    )

    for a, b in zip(old, new):
        if isinstance(a, np.ndarray):
            assert np.allclose(a, b)
        else:
            assert a == b
