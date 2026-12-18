"""Чистый сервис поиска: скоринг, отбор и группировка без Streamlit.

``ui/search_tab.py`` отвечает за виджеты и состояние сессии, а этот модуль
считает оценки и выбирает результаты. ``scripts/eval_ranking.py`` использует
тот же путь, чтобы оценка качества проверяла реальный поиск.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .rag import reorder_picked_with_simi_preference
from .scoring import compute_scores_multilingual, pure_floor_by_doc_lang
from .ui.settings import select_indices_by_relevance

SHOW_MORE_LIMIT = 50

# Порог сильного лексического совпадения (понижает требуемую схожесть).
STRONG_LEX_MIN = 0.9
STRONG_LEX_SIM_FLOOR = 0.22

ARCHETYPE_CLASS_OPTIONS = [
    "ACTION",
    "CLUSTER",
    "COMPOSITION",
    "EVALUATION",
    "INSTRUCTION",
    "OBSERVATION",
    "SECTION",
    "ADMIN_ENTRY",
]

DV_TYPE_OPTIONS = [
    "DV_BOOLEAN",
    "DV_CODED_TEXT",
    "DV_COUNT",
    "DV_DATE",
    "DV_DATE_TIME",
    "DV_DURATION",
    "DV_IDENTIFIER",
    "DV_MULTIMEDIA",
    "DV_ORDINAL",
    "DV_PARSABLE",
    "DV_PROPORTION",
    "DV_QUANTITY",
    "DV_TEXT",
    "DV_TIME",
    "DV_URI",
    "DV_EHR_URI",
    "DV_STATE",
    "DV_INTERVAL",
]


def archetype_class_from_file(fn: str) -> str:
    """Класс архетипа из пути: OBSERVATION, ACTION и т.д.

    ``doc["file"]`` хранится как относительный путь внутри папки .adl
    (``International/Observations/openEHR-EHR-OBSERVATION...``), поэтому
    сравнивать нужно только имя файла, а не всю строку с начала.
    """
    name = os.path.basename(str(fn or "").replace("\\", "/"))
    m = re.search(r"(?i)openEHR-EHR-([A-Z_]+)\.", name)
    return m.group(1).upper() if m else ""


def archetype_version_key(doc: dict) -> str:
    """Идентичность архетипа для схлопывания local+CKM: имя файла с версией.

    Каталог источника не входит в ключ, поэтому одна и та же версия архетипа
    из local и CKM попадает в одну группу. Версия сохраняется: между версиями
    структура может заметно отличаться, и склеивать их нельзя.
    """
    name = os.path.basename(str(doc.get("file") or "").replace("\\", "/"))
    if name.lower().endswith(".adl"):
        name = name[:-4]
    return name.lower()


def value_types_from_field_doc(d: dict) -> set[str]:
    vt = d.get("value_types")
    if isinstance(vt, list) and vt:
        return {str(x) for x in vt if str(x).startswith("DV_")}
    txt = d.get("text") or ""
    return set(re.findall(r"(DV_[A-Z_]+)", txt))


def extract_values_and_units(d: dict) -> tuple[list[str], list[str]]:
    """
    Достаёт:
    - значения: из строки "Значения: ..." в d["text"]
    - единицы: из фрагментов "Число (<units>)"
    """
    txt = d.get("text") or ""
    values: list[str] = []
    units: list[str] = []
    if txt:
        m = re.search(r"(?im)^\s*Значения:\s*(.+?)\s*$", txt)
        if m:
            raw = m.group(1).strip()
            if raw:
                parts = [p.strip() for p in raw.split(";") if p.strip()]
                values = list(dict.fromkeys(parts))[:20]
                for u in re.findall(r"Число\s*\(([^)]+)\)", raw):
                    uu = u.strip()
                    if uu:
                        units.append(uu)
        if not units:
            for u in re.findall(r"Число\s*\(([^)]+)\)", txt):
                uu = u.strip()
                if uu:
                    units.append(uu)
    units = list(dict.fromkeys(units))[:12]
    return values, units


def effective_cross_floor(ctx, spec) -> float:
    """Порог «только по смыслу» для другого языка: спецификация важнее контекста."""
    if getattr(spec, "sim_floor_pure_cross", None) is not None:
        return float(spec.sim_floor_pure_cross)
    return float(ctx.sim_floor_pure_cross)


def nearest_suggestions(similarities, docs, limit: int = 3) -> list[dict]:
    """Ближайшие по смыслу документы, даже не прошедшие порог отбора."""
    try:
        sims = np.asarray(similarities, dtype=np.float32)
    except Exception:
        return []
    if sims.size == 0:
        return []
    k = max(0, int(limit))
    if not k:
        return []
    order = np.argsort(sims)[::-1][:k]
    return [{"index": int(i), "sim": float(sims[i])} for i in order]


def group_result_indices(
    indices: list[int],
    docs: list[dict],
    group_key: Callable[[dict], str] | None,
) -> list[list[int]]:
    """Схлопывает результаты с одинаковым ключом из разных источников.

    ``indices`` уже упорядочены по релевантности, поэтому группа встаёт на
    место первого (лучшего) представителя. Документы одного и того же источника
    не сливаются: одинаковое имя в local дважды — это два разных результата.
    """
    if group_key is None:
        return [[int(i)] for i in indices]

    groups: list[list[int]] = []
    by_key: dict[str, list[int]] = {}
    for idx in indices:
        idx = int(idx)
        doc = docs[idx]
        key = str(group_key(doc) or "")
        if not key:
            groups.append([idx])
            continue
        source = str(doc.get("source") or "local")
        for gi in by_key.get(key, []):
            group_sources = {
                str(docs[i].get("source") or "local") for i in groups[gi]
            }
            if source not in group_sources:
                groups[gi].append(idx)
                break
        else:
            groups.append([idx])
            by_key.setdefault(key, []).append(len(groups) - 1)
    return groups


@dataclass
class SearchResult:
    scores: np.ndarray
    similarities: np.ndarray
    bonus: np.ndarray
    penalty: np.ndarray
    match_debug: dict[int, dict]
    top_local: list[int]
    selection: dict
    candidate_local: list[int]
    top_indices: list[int]
    debug_back: dict[int, dict] = field(default_factory=dict)
    score_back: dict[int, float] = field(default_factory=dict)
    sim_back: dict[int, float] = field(default_factory=dict)
    bonus_back: dict[int, float] = field(default_factory=dict)
    penalty_back: dict[int, float] = field(default_factory=dict)
    z_back: dict[int, float] = field(default_factory=dict)
    result_groups: list[list[int]] = field(default_factory=list)
    picked_groups: list[list[int]] = field(default_factory=list)
    visible_count: int = 0
    suggestions: list[dict] = field(default_factory=list)


def run_search(
    *,
    docs: list[dict],
    vectors: np.ndarray,
    embedder,
    query: str,
    query_en: str | None = None,
    expanded_query: str | None = None,
    keyword_bonus: float = 0.5,
    phrase_bonus: float = 0.0,
    misuse_penalty: float = 0.5,
    weak_match_penalty: float = 0.25,
    enable_misuse_penalty: bool = True,
    enable_weak_match_penalty: bool = True,
    token_vocab: set[str] | None = None,
    lexical_index=None,
    strictness: float = 0.6,
    max_results: int = 10,
    min_k: int = 3,
    sim_floor: float = 0.30,
    sim_floor_pure: float = 0.55,
    cross_floor: float = 0.30,
    simi_pref_eps: float = 1e-4,
    extend_k: int = SHOW_MORE_LIMIT,
    group_key: Callable[[dict], str] | None = None,
    all_docs: list[dict] | None = None,
    positions: list[int] | None = None,
    strong_lex_min: float = STRONG_LEX_MIN,
    strong_lex_sim_floor: float = STRONG_LEX_SIM_FLOOR,
) -> SearchResult:
    """Считает score, отбирает результаты и группирует их.

    ``docs``/``vectors`` — уже отфильтрованный набор. ``positions`` переводит
    его индексы в индексы полного ``all_docs`` (для группировки local+CKM и
    ``lexical_index``). Если ``positions`` не задан, набор считается полным.
    """
    n = len(docs)
    if n == 0:
        empty = np.zeros(0, dtype=np.float32)
        return SearchResult(
            scores=empty,
            similarities=empty.copy(),
            bonus=empty.copy(),
            penalty=np.ones(0, dtype=np.float32),
            match_debug={},
            top_local=[],
            selection={},
            candidate_local=[],
            top_indices=[],
        )

    full_docs = all_docs if all_docs is not None else docs
    pos = [int(i) for i in positions] if positions is not None else list(range(n))
    if len(pos) != n:
        raise ValueError("search_service: positions не совпадает с docs")

    scores, similarities, bonus, penalty, match_debug = compute_scores_multilingual(
        query=query,
        docs=docs,
        vectors=vectors,
        embedder=embedder,
        query_en=query_en,
        keyword_bonus=float(keyword_bonus),
        misuse_penalty=float(misuse_penalty),
        weak_match_penalty=float(weak_match_penalty),
        enable_misuse_penalty=bool(enable_misuse_penalty),
        enable_weak_match_penalty=bool(enable_weak_match_penalty),
        token_vocab=token_vocab,
        expanded_query=expanded_query,
        phrase_bonus=float(phrase_bonus),
        lexical_index=lexical_index,
        lexical_positions=pos if lexical_index is not None else None,
    )

    adjusted_scores: dict[int, float] = {}

    def _rank_group(indices: list[int]):
        ordered, group_scores = reorder_picked_with_simi_preference(
            [int(i) for i in indices],
            docs,
            scores,
            eps=float(simi_pref_eps),
        )
        for key, value in (group_scores or {}).items():
            adjusted_scores[int(key)] = float(value)
        return ordered, group_scores

    pure_floors = pure_floor_by_doc_lang(
        docs,
        query=query,
        expanded_query=expanded_query,
        same_floor=float(sim_floor_pure),
        cross_floor=float(cross_floor),
    )
    top_local, selection = select_indices_by_relevance(
        scores,
        similarities,
        bonus,
        strictness=float(strictness),
        max_k=int(max_results),
        min_k=int(min_k),
        sources=[str(d.get("source") or "local") for d in docs],
        sim_floor=float(sim_floor),
        sim_floor_pure=float(sim_floor_pure),
        sim_floor_pure_by_idx=pure_floors,
        extend_k=int(extend_k),
        rank_within_group=_rank_group,
        strong_lex_min=float(strong_lex_min),
        strong_lex_sim_floor=float(strong_lex_sim_floor),
    )

    candidate_local = list(selection.get("candidates") or top_local)
    top_indices = [pos[i] for i in candidate_local]

    debug_back = {pos[i]: value for i, value in match_debug.items()}
    score_back = {
        pos[i]: float(adjusted_scores.get(i, scores[i])) for i in candidate_local
    }
    sim_back = {pos[i]: float(similarities[i]) for i in candidate_local}
    bonus_back = {pos[i]: float(bonus[i]) for i in candidate_local}
    penalty_back = {pos[i]: float(penalty[i]) for i in candidate_local}
    zscores = selection.get("zscores") or {}
    z_back = {pos[i]: float(zscores.get(i, 0.0)) for i in candidate_local}

    result_groups = group_result_indices(top_indices, full_docs, group_key)
    picked_groups = group_result_indices(
        [pos[i] for i in top_local], full_docs, group_key
    )
    visible_count = min(
        len(picked_groups) if picked_groups else len(result_groups),
        int(extend_k),
    )
    suggestions = [
        {"index": pos[item["index"]], "sim": item["sim"]}
        for item in nearest_suggestions(similarities, docs, limit=3)
        if item["index"] < len(pos)
    ]

    return SearchResult(
        scores=scores,
        similarities=similarities,
        bonus=bonus,
        penalty=penalty,
        match_debug=match_debug,
        top_local=top_local,
        selection=selection,
        candidate_local=candidate_local,
        top_indices=top_indices,
        debug_back=debug_back,
        score_back=score_back,
        sim_back=sim_back,
        bonus_back=bonus_back,
        penalty_back=penalty_back,
        z_back=z_back,
        result_groups=result_groups,
        picked_groups=picked_groups,
        visible_count=visible_count,
        suggestions=suggestions,
    )
