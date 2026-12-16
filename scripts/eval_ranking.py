"""Оценка качества поиска на контрольном наборе запросов.

Запуск из корня проекта (нужен .venv с sentence-transformers и моделью в models/):

    .venv\\Scripts\\python.exe scripts\\eval_ranking.py

Скрипт не использует Streamlit: он повторяет основную цепочку поиска
(фильтр источника -> multilingual scoring -> отбор -> схлопывание local+CKM
для архетипов) и печатает метрики по каждому запросу:

* recall@10 — доля ожидаемых результатов в первой десятке;
* MRR — обратная позиция первого ожидаемого результата;
* «мусор → 0» — проверка, что мусорный запрос не вернул результатов;
* время запроса.

Контрольный набор лежит в ``eval/golden_queries.json``. Ожидаемые ID
проверяются по фактическим индексам до запуска поиска.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from adl_smart_search import __version__  # noqa: E402
from adl_smart_search.config import from_env  # noqa: E402
from adl_smart_search.embedder import get_default_embedder  # noqa: E402
from adl_smart_search.index_cache import _normalize_rows  # noqa: E402
from adl_smart_search.lexical_index import LexicalIndex  # noqa: E402
from adl_smart_search.rag import build_token_vocab, reorder_picked_with_simi_preference  # noqa: E402
from adl_smart_search.scoring import compute_scores_multilingual, pure_floor_by_doc_lang  # noqa: E402
from adl_smart_search.sources import discover_sources_from_values, load_all  # noqa: E402
from adl_smart_search.ui.search_tab import (  # noqa: E402
    _STRONG_LEX_MIN,
    _STRONG_LEX_SIM_FLOOR,
    _group_result_indices,
)
from adl_smart_search.ui.settings import (  # noqa: E402
    apply_search_settings,
    load_settings,
    select_indices_by_relevance,
)
from adl_smart_search.ui.tab_archetypes import _archetype_version_key  # noqa: E402

DEFAULT_DATASET = os.path.join("eval", "golden_queries.json")
DEFAULT_INDEX_DIR = "data"
DEFAULT_CONFIG_DIR = "config"
TOP_N = 10
FIELD_CROSS_FLOOR = 0.50


@dataclass
class EvalContext:
    cfg: Any
    embedder: Any
    docs: list[dict]
    vectors: np.ndarray
    field_docs: list[dict]
    field_vectors: np.ndarray
    arch_vocab: set[str]
    field_vocab: set[str]
    arch_lexical: LexicalIndex
    field_lexical: LexicalIndex


def _basename(path: str) -> str:
    name = os.path.basename(str(path or "").replace("\\", "/"))
    if name.lower().endswith(".adl"):
        name = name[:-4]
    return name


def archetype_id(doc: dict) -> str:
    """ID архетипа для отчёта: имя файла без каталога и .adl."""
    return _basename(doc.get("file") or "")


def field_id(doc: dict) -> str:
    """ID поля для отчёта: file_basename#at_code."""
    return f"{_basename(doc.get('file') or '')}#{doc.get('at_code') or ''}"


def norm_id(value: str) -> str:
    return str(value or "").strip().casefold()


def load_context(index_dir: str, config_dir: str, model_name: str = "") -> EvalContext:
    cfg = from_env(default_adl_dir="")
    settings = load_settings(config_dir) if os.path.isdir(config_dir) else {}
    apply_search_settings(cfg, settings)
    cfg.index_dir = os.path.abspath(index_dir)
    if model_name:
        cfg.embed_model_name = model_name

    specs = discover_sources_from_values("", cfg.index_dir, "")
    merged = load_all(None, specs)
    docs = list(merged.docs or [])
    field_docs = list(merged.field_docs or [])
    vectors = _normalize_rows(merged.vectors)
    field_vectors = _normalize_rows(merged.field_vectors)
    if vectors is None:
        vectors = np.empty((0, 0), dtype=np.float32)
    if field_vectors is None:
        field_vectors = np.empty((0, 0), dtype=np.float32)
    if len(vectors) != len(docs):
        raise RuntimeError(
            f"Размер вектора архетипов ({len(vectors)}) не совпадает с числом документов ({len(docs)})"
        )
    if len(field_vectors) != len(field_docs):
        raise RuntimeError(
            f"Размер вектора полей ({len(field_vectors)}) не совпадает с числом документов ({len(field_docs)})"
        )
    embedder = get_default_embedder(cfg.embed_model_name)
    return EvalContext(
        cfg=cfg,
        embedder=embedder,
        docs=docs,
        vectors=vectors,
        field_docs=field_docs,
        field_vectors=field_vectors,
        arch_vocab=build_token_vocab(docs, field="anchor"),
        field_vocab=build_token_vocab(field_docs, field="anchor"),
        arch_lexical=LexicalIndex(docs),
        field_lexical=LexicalIndex(field_docs),
    )


def load_dataset(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("queries"), list):
        raise ValueError(f"{path}: ожидается объект с массивом queries")
    return data["queries"]


def validate_queries(queries: list[dict], ctx: EvalContext) -> list[str]:
    """Проверяет структуру и существование ожидаемых ID в индексах."""
    errors: list[str] = []
    cache: dict[tuple[str, tuple[str, ...]], set[str]] = {}

    def known_ids(kind: str, sources: list[str] | None) -> set[str]:
        key = (kind, tuple(sources or ()))
        if key in cache:
            return cache[key]
        docs = ctx.docs if kind == "archetype" else ctx.field_docs
        allowed = (
            {str(s).strip().lower() for s in sources if str(s).strip()}
            if sources
            else None
        )
        id_fn = archetype_id if kind == "archetype" else field_id
        ids = {
            norm_id(id_fn(d))
            for d in docs
            if allowed is None
            or str(d.get("source") or "local").strip().lower() in allowed
        }
        cache[key] = ids
        return ids

    seen: set[str] = set()
    for i, item in enumerate(queries):
        qid = str(item.get("id") or f"query[{i}]")
        if qid in seen:
            errors.append(f"{qid}: повторяющийся id")
        seen.add(qid)
        kind = item.get("kind")
        if kind not in ("archetype", "field"):
            errors.append(f"{qid}: kind должен быть archetype или field")
            continue
        if not str(item.get("query") or "").strip():
            errors.append(f"{qid}: пустой query")
        expected = item.get("expected") or []
        expect_empty = bool(item.get("expect_empty"))
        if expect_empty and expected:
            errors.append(f"{qid}: ожидается либо expected, либо expect_empty")
        if not expect_empty and not expected:
            errors.append(f"{qid}: нет ни expected, ни expect_empty")
        sources = item.get("sources")
        if sources is not None and not isinstance(sources, list):
            errors.append(f"{qid}: sources должен быть массивом или отсутствовать")
            sources = None
        known = known_ids(kind, sources)
        for value in expected:
            if norm_id(value) not in known:
                errors.append(f"{qid}: ожидаемый ID не найден в выбранных источниках: {value}")
    return errors


def _filtered_docs(
    docs: list[dict], vectors: np.ndarray, sources: list[str] | None
) -> tuple[list[dict], np.ndarray, list[int]]:
    if not sources:
        return docs, vectors, list(range(len(docs)))
    allowed = {str(s).strip().lower() for s in sources if str(s).strip()}
    if not allowed:
        return docs, vectors, list(range(len(docs)))
    kept = [
        i
        for i, d in enumerate(docs)
        if str(d.get("source") or "local").strip().lower() in allowed
    ]
    if not kept:
        return [], vectors[:0], []
    return [docs[i] for i in kept], vectors[kept], kept


def search_ids(ctx: EvalContext, spec: dict) -> list[str]:
    """Возвращает упорядоченный список ID результатов (без «Показать ещё»)."""
    kind = spec["kind"]
    if kind == "archetype":
        docs_all, vectors_all, vocab = ctx.docs, ctx.vectors, ctx.arch_vocab
        lexical_all = ctx.arch_lexical
    else:
        docs_all, vectors_all, vocab = (
            ctx.field_docs,
            ctx.field_vectors,
            ctx.field_vocab,
        )
        lexical_all = ctx.field_lexical

    docs, vectors, positions = _filtered_docs(
        docs_all, vectors_all, spec.get("sources")
    )
    if not docs:
        return []

    query = str(spec.get("query") or "").strip()
    query_en = str(spec.get("query_en") or "").strip() or query
    expanded_query = spec.get("expanded_query")
    if expanded_query is not None:
        expanded_query = str(expanded_query).strip() or None

    scores, similarities, bonus, _demotion, _debug = compute_scores_multilingual(
        query=query,
        docs=docs,
        vectors=vectors,
        embedder=ctx.embedder,
        query_en=query_en,
        keyword_bonus=float(ctx.cfg.keyword_bonus),
        misuse_penalty=float(ctx.cfg.misuse_penalty),
        weak_match_penalty=float(ctx.cfg.weak_match_penalty),
        enable_misuse_penalty=bool(ctx.cfg.enable_misuse_penalty),
        enable_weak_match_penalty=bool(ctx.cfg.enable_weak_match_penalty),
        token_vocab=vocab,
        expanded_query=expanded_query,
        phrase_bonus=float(ctx.cfg.phrase_bonus),
        lexical_index=lexical_all,
        lexical_positions=positions,
    )

    def rank_group(indices: list[int]):
        return reorder_picked_with_simi_preference(
            [int(i) for i in indices],
            docs,
            scores,
            eps=float(ctx.cfg.simi_pref_eps),
        )

    cross_floor = (
        float(ctx.cfg.sim_floor_pure_cross)
        if kind == "archetype"
        else FIELD_CROSS_FLOOR
    )
    pure_floors = pure_floor_by_doc_lang(
        docs,
        query=query,
        expanded_query=expanded_query,
        same_floor=float(ctx.cfg.sim_floor_pure),
        cross_floor=cross_floor,
    )
    top_local, _selection = select_indices_by_relevance(
        scores,
        similarities,
        bonus,
        strictness=float(ctx.cfg.auto_strictness),
        max_k=int(ctx.cfg.max_results),
        min_k=3 if kind == "archetype" else 5,
        sources=[str(d.get("source") or "local") for d in docs],
        sim_floor=float(ctx.cfg.sim_floor),
        sim_floor_pure=float(ctx.cfg.sim_floor_pure),
        sim_floor_pure_by_idx=pure_floors,
        extend_k=0,
        rank_within_group=rank_group,
        strong_lex_min=_STRONG_LEX_MIN,
        strong_lex_sim_floor=_STRONG_LEX_SIM_FLOOR,
    )
    if kind == "archetype":
        groups = _group_result_indices(top_local, docs, _archetype_version_key)
        ids = [archetype_id(docs[group[0]]) for group in groups]
    else:
        ids = [field_id(docs[i]) for i in top_local]

    result: list[str] = []
    seen: set[str] = set()
    for value in ids:
        key = norm_id(value)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def evaluate_result(result_ids: list[str], spec: dict, *, top_n: int = TOP_N) -> dict:
    top = result_ids[:top_n]
    if spec.get("expect_empty"):
        return {
            "expect_empty": True,
            "passed": len(result_ids) == 0,
            "false_positives": len(result_ids),
            "recall_at_10": None,
            "hit_at_10": False,
            "mrr": None,
            "first_rank": None,
            "top": top[:5],
        }

    expected = list(dict.fromkeys(norm_id(x) for x in (spec.get("expected") or [])))
    top_norm = [norm_id(x) for x in top]
    found = [x for x in expected if x in top_norm]
    first_rank = None
    for pos, rid in enumerate(top_norm, start=1):
        if rid in expected:
            first_rank = pos
            break
    return {
        "expect_empty": False,
        "passed": first_rank is not None,
        "false_positives": None,
        "recall_at_10": len(found) / len(expected) if expected else 0.0,
        "hit_at_10": first_rank is not None,
        "mrr": (1.0 / first_rank) if first_rank else 0.0,
        "first_rank": first_rank,
        "found": found,
        "top": top[:5],
    }


def _rel(path: str) -> str:
    try:
        return os.path.relpath(os.path.abspath(path), ROOT).replace("\\", "/")
    except ValueError:
        return path


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(rows: list[dict]) -> dict:
    expected_rows = [r for r in rows if not r["metrics"]["expect_empty"]]
    garbage_rows = [r for r in rows if r["metrics"]["expect_empty"]]
    latencies = [r["latency_ms"] for r in rows]
    ordered = sorted(latencies)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))] if ordered else 0.0

    def block(items: list[dict]) -> dict:
        exp = [r for r in items if not r["metrics"]["expect_empty"]]
        garbage = [r for r in items if r["metrics"]["expect_empty"]]
        return {
            "total": len(items),
            "hit_at_10": _mean([1.0 if r["metrics"]["hit_at_10"] else 0.0 for r in exp]),
            "recall_at_10": _mean([float(r["metrics"]["recall_at_10"]) for r in exp]),
            "mrr": _mean([float(r["metrics"]["mrr"]) for r in exp]),
            "expected_passed": sum(1 for r in exp if r["metrics"]["passed"]),
            "expected_total": len(exp),
            "garbage_passed": sum(1 for r in garbage if r["metrics"]["passed"]),
            "garbage_total": len(garbage),
        }

    by_kind: dict[str, list[dict]] = {}
    by_tag: dict[str, list[dict]] = {}
    for row in rows:
        by_kind.setdefault(row["kind"], []).append(row)
        for tag in row.get("tags") or []:
            by_tag.setdefault(tag, []).append(row)

    return {
        **block(rows),
        "expected_total": len(expected_rows),
        "garbage_total": len(garbage_rows),
        "latency_ms_median": statistics.median(latencies) if latencies else 0.0,
        "latency_ms_p95": p95,
        "by_kind": {key: block(items) for key, items in by_kind.items()},
        "by_tag": {key: block(items) for key, items in sorted(by_tag.items())},
    }


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def print_report(rows: list[dict], summary: dict) -> None:
    print(
        f"Запросов: {len(rows)} | hit@10: {_fmt(summary['hit_at_10'])} | "
        f"recall@10: {_fmt(summary['recall_at_10'])} | MRR: {_fmt(summary['mrr'])} | "
        f"мусор: {summary['garbage_passed']}/{summary['garbage_total']}"
    )
    print(
        f"Время: медиана {summary['latency_ms_median']:.1f} мс, "
        f"p95 {summary['latency_ms_p95']:.1f} мс (после прогрева модели)"
    )
    print("")
    print(f"{'id':<32} {'kind':<10} {'status':<6} {'recall':>6} {'hit':>4} {'MRR':>5} {'ms':>8}  top")
    print("-" * 120)
    for row in rows:
        m = row["metrics"]
        if m["expect_empty"]:
            status = "OK" if m["passed"] else "FAIL"
            recall, hit, mrr = "-", "-", "-"
            top = f"FP={m['false_positives']} {', '.join(m.get('top') or [])}"
        else:
            status = "OK" if m["passed"] else "FAIL"
            recall = f"{m['recall_at_10']:.2f}"
            hit = "yes" if m["hit_at_10"] else "no"
            mrr = f"{m['mrr']:.2f}"
            top = ", ".join(m.get("top") or [])
        print(
            f"{row['id']:<32} {row['kind']:<10} {status:<6} {recall:>6} {hit:>4} "
            f"{mrr:>5} {row['latency_ms']:>8.1f}  {top}"
        )
    print("")
    print("По типам:")
    for kind, info in summary["by_kind"].items():
        print(
            f"  {kind}: hit@10={_fmt(info['hit_at_10'])}, "
            f"recall@10={_fmt(info['recall_at_10'])}, MRR={_fmt(info['mrr'])}, "
            f"garbage={info['garbage_passed']}/{info['garbage_total']}"
        )


def run(dataset_path: str, index_dir: str, config_dir: str, model_name: str = "") -> dict:
    queries = load_dataset(dataset_path)
    ctx = load_context(index_dir, config_dir, model_name)
    errors = validate_queries(queries, ctx)
    if errors:
        raise ValueError("Ошибки в контрольном наборе:\n  " + "\n  ".join(errors))

    # Прогреваем модель до замеров, чтобы первый запрос не включал загрузку.
    ctx.embedder.embedding_dim()

    rows: list[dict] = []
    for spec in queries:
        started = time.perf_counter()
        result_ids = search_ids(ctx, spec)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        metrics = evaluate_result(result_ids, spec)
        rows.append(
            {
                "id": str(spec.get("id") or ""),
                "kind": spec.get("kind"),
                "query": spec.get("query"),
                "query_en": spec.get("query_en"),
                "sources": spec.get("sources"),
                "tags": list(spec.get("tags") or []),
                "metrics": metrics,
                "result_ids": result_ids,
                "latency_ms": elapsed_ms,
            }
        )
    return {
        "schema": 1,
        "dataset": _rel(dataset_path),
        "app_version": __version__,
        "model": ctx.embedder.model_name,
        "index_dir": _rel(index_dir),
        "config_dir": _rel(config_dir),
        "corpus": {
            "archetypes": len(ctx.docs),
            "fields": len(ctx.field_docs),
        },
        "summary": summarize(rows),
        "queries": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Оценка качества поиска на контрольном наборе.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="JSON с контрольными запросами.")
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="Корень индексов (local/ckm).")
    parser.add_argument("--config-dir", default=DEFAULT_CONFIG_DIR, help="Папка config/ с settings.json.")
    parser.add_argument("--model", default="", help="Модель эмбеддингов (по умолчанию из конфига).")
    parser.add_argument("--json-out", default="", help="Куда сохранить полный отчёт в JSON.")
    args = parser.parse_args(argv)

    try:
        report = run(args.dataset, args.index_dir, args.config_dir, args.model)
    except Exception as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1

    print_report(report["queries"], report["summary"])
    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"\nОтчёт сохранён: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
