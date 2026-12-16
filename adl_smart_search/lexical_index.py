"""Предвычисленный словарь для лексической части поиска.

Индекс строится один раз для корпуса документов (архетипов или полей) и
позволяет на каждый запрос брать только документы, где встретились слова
запроса, вместо полного прохода регулярками по всем текстам.

Семантика совпадает с ``scoring._scan_lexical_stats``: те же зоны
(file/anchor/body/misuse), те же правила морфологии (``is_lexical_match``),
та же проверка фраз и тот же результат ``stats`` для BM25.
"""

from __future__ import annotations

import bisect
import re
from collections import defaultdict
from typing import Any

import numpy as np


class LexicalIndex:
    """Обратный индекс слов по зонам документов."""

    def __init__(self, docs: list[dict]):
        from .scoring import (
            _misuse_text_for_doc,
            _phrase_tokens,
            _search_body_for_doc,
            _stem_prefix,
            _strip_known_misuse,
        )

        self.n = len(docs)
        self._dl = np.zeros(self.n, dtype=np.float32)
        self._token_ids: dict[str, int] = {}
        self._tokens: list[str] = []
        self._hay_counts: list[dict[int, int]] = []
        self._short_counts: list[dict[int, int]] = []
        self._misuse_counts: list[dict[int, int]] = []
        self._file_ids: list[set[int]] = []
        self._anchor_ids: list[set[int]] = []
        postings_hay: dict[int, list[int]] = defaultdict(list)
        postings_misuse: dict[int, list[int]] = defaultdict(list)
        token_re = re.compile(r"\w+")

        def ids_for(text: str) -> list[int]:
            out: list[int] = []
            for token in token_re.findall((text or "").lower()):
                tid = self._token_ids.get(token)
                if tid is None:
                    tid = len(self._tokens)
                    self._token_ids[token] = tid
                    self._tokens.append(token)
                out.append(tid)
            return out

        def counts_for(text: str) -> dict[int, int]:
            counts: dict[int, int] = {}
            for tid in ids_for(text):
                counts[tid] = counts.get(tid, 0) + 1
            return counts

        for i, doc in enumerate(docs):
            misuse_text = _misuse_text_for_doc(doc)
            file_t = doc.get("file") or ""
            anchor_t = _strip_known_misuse(doc.get("anchor") or "", misuse_text)
            body_t = _search_body_for_doc(doc)
            hay = f"{file_t}\n{anchor_t}\n{body_t}"
            short = f"{file_t}\n{anchor_t}"
            self._dl[i] = float(len(hay.split()))

            hay_counts = counts_for(hay)
            short_counts = counts_for(short)
            misuse_counts = counts_for(misuse_text)
            file_ids = set(ids_for(file_t))
            anchor_ids = set(ids_for(anchor_t))
            self._hay_counts.append(hay_counts)
            self._short_counts.append(short_counts)
            self._misuse_counts.append(misuse_counts)
            self._file_ids.append(file_ids)
            self._anchor_ids.append(anchor_ids)
            for tid in hay_counts:
                postings_hay[tid].append(i)
            for tid in misuse_counts:
                postings_misuse[tid].append(i)

        self._postings_hay = dict(postings_hay)
        self._postings_misuse = dict(postings_misuse)
        self._sorted_tokens = sorted(self._tokens)
        self._sorted_ids = [self._token_ids[t] for t in self._sorted_tokens]

        # Используем те же функции, что и старый проход. Импорт здесь, чтобы
        # избежать циклической зависимости на уровне модулей.
        self._phrase_tokens = _phrase_tokens
        self._stem_prefix = _stem_prefix

    def _token_ids_for_prefix(self, prefix: str) -> list[int]:
        """Все ID токенов, начинающихся с префикса."""
        if not prefix:
            return []
        lo = bisect.bisect_left(self._sorted_tokens, prefix)
        out: list[int] = []
        for token, tid in zip(
            self._sorted_tokens[lo:],
            self._sorted_ids[lo:],
        ):
            if not token.startswith(prefix):
                break
            out.append(tid)
        return out

    def _match_token_ids(self, kw: str) -> list[int]:
        from .scoring import _stem_prefix, is_lexical_match

        stem = _stem_prefix(kw)
        if stem == kw:
            tid = self._token_ids.get(kw)
            return [tid] if tid is not None else []
        ids: list[int] = []
        for tid in self._token_ids_for_prefix(stem):
            token = self._tokens[tid]
            if is_lexical_match(kw, token):
                ids.append(tid)
        return ids

    def _phrase_prefix(self, token: str) -> str:
        from .scoring import _PREFIX_MIN_LEN, _stem_prefix

        if len(token) >= _PREFIX_MIN_LEN:
            return _stem_prefix(token)
        if len(token) >= 4:
            return token[:-1] if token.endswith("ь") else token[:4]
        return token

    def _phrase_candidate_docs(self, phrase: str) -> set[int]:
        tokens = self._phrase_tokens(phrase)
        if not tokens:
            return set()
        docs: set[int] | None = None
        for token in tokens:
            if len(token) < 4:
                tid = self._token_ids.get(token)
                ids = [tid] if tid is not None else []
            else:
                ids = self._token_ids_for_prefix(self._phrase_prefix(token))
            token_docs: set[int] = set()
            for tid in ids:
                token_docs.update(self._postings_hay.get(tid, ()))
            if docs is None:
                docs = token_docs
            else:
                docs &= token_docs
            if not docs:
                return set()
        return docs or set()

    def scan(
        self,
        docs: list[dict],
        kws: list[str],
        patterns: list[Any] | None = None,
        phrase_patterns: list[tuple[str, re.Pattern, re.Pattern]] | None = None,
        *,
        doc_positions: list[int] | None = None,
    ) -> dict:
        """Возвращает stats в формате ``scoring._scan_lexical_stats``."""
        _ = patterns
        n = len(docs)
        if doc_positions is None:
            positions = list(range(n))
        else:
            if len(doc_positions) != n:
                raise ValueError("lexical: doc_positions не совпадает с docs")
            positions = [int(x) for x in doc_positions]
        orig_to_local = {orig: local for local, orig in enumerate(positions)}

        n_kw = len(kws)
        df = np.zeros(n_kw, dtype=np.float32)
        tf = np.zeros((n, n_kw), dtype=np.float32)
        tf_short = np.zeros((n, n_kw), dtype=np.float32)
        tf_misuse = np.zeros((n, n_kw), dtype=np.float32)
        phrase_score = np.zeros(n, dtype=np.float32)
        dl = np.array([self._dl[orig] for orig in positions], dtype=np.float32)
        in_file: list[list[str]] = [[] for _ in range(n)]
        in_anchor: list[list[str]] = [[] for _ in range(n)]
        in_searchable: list[list[str]] = [[] for _ in range(n)]
        in_misuse: list[list[str]] = [[] for _ in range(n)]
        in_phrases: list[list[str]] = [[] for _ in range(n)]

        for k, kw in enumerate(kws):
            token_ids = self._match_token_ids(kw)
            if not token_ids:
                continue
            hay_hits: dict[int, int] = {}
            for tid in token_ids:
                for orig in self._postings_hay.get(tid, ()):
                    local = orig_to_local.get(orig)
                    if local is None:
                        continue
                    hay_hits[local] = hay_hits.get(local, 0) + self._hay_counts[orig][tid]

            mis_hits: dict[int, int] = {}
            for tid in token_ids:
                for orig in self._postings_misuse.get(tid, ()):
                    local = orig_to_local.get(orig)
                    if local is None:
                        continue
                    mis_hits[local] = mis_hits.get(local, 0) + self._misuse_counts[orig][tid]

            for local, c_hay in hay_hits.items():
                orig = positions[local]
                df[k] += 1.0
                tf[local, k] = c_hay
                c_short = sum(
                    self._short_counts[orig].get(tid, 0) for tid in token_ids
                )
                tf_short[local, k] = c_short
                if c_hay - c_short > 0:
                    in_searchable[local].append(kw)
                if any(tid in self._file_ids[orig] for tid in token_ids):
                    in_file[local].append(kw)
                if any(tid in self._anchor_ids[orig] for tid in token_ids):
                    in_anchor[local].append(kw)

            for local, c_mis in mis_hits.items():
                tf_misuse[local, k] = c_mis
                in_misuse[local].append(kw)

        if phrase_patterns:
            from .scoring import _search_haystack_for_doc

            phrase_hits: dict[int, list[tuple[float, str]]] = defaultdict(list)
            for phrase, exact_re, any_re in phrase_patterns:
                candidate_orig = self._phrase_candidate_docs(phrase)
                for orig in candidate_orig:
                    local = orig_to_local.get(orig)
                    if local is None:
                        continue
                    hay = _search_haystack_for_doc(docs[local])
                    if exact_re.search(hay):
                        phrase_score[local] = max(phrase_score[local], 1.0)
                        phrase_hits[local].append((1.0, phrase))
                    elif any_re.search(hay):
                        phrase_score[local] = max(
                            phrase_score[local], 0.8
                        )
                        phrase_hits[local].append((0.8, phrase))
            for local, items in phrase_hits.items():
                # phrase_patterns уже отсортированы по длине фразы; сохраняем
                # порядок найденных фраз как в исходном проходе.
                in_phrases[local] = [phrase for _score, phrase in items]

        return {
            "df": df,
            "tf": tf,
            "tf_short": tf_short,
            "tf_misuse": tf_misuse,
            "phrase_score": phrase_score,
            "dl": dl,
            "in_file": in_file,
            "in_anchor": in_anchor,
            "in_searchable": in_searchable,
            "in_misuse": in_misuse,
            "in_phrases": in_phrases,
        }
