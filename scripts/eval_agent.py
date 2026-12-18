"""Ручная проверка агентского режима на контрольных вопросах.

Запуск из корня проекта (нужны .venv с моделью эмбеддингов, индексы и настроенная LLM):

    .venv\\Scripts\\python.exe scripts\\eval_agent.py

Скрипт прогоняет вопросы из ``eval/agent_queries.json`` через настоящий
агентский цикл с выбранным провайдером и проверяет, что в ответе есть
ожидаемые ID/at-коды и что модель вызывала инструменты. Это не часть CI:
ответы LLM недетерминированы, а запуск расходует токены API.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from adl_smart_search.agent import AgentSearchConfig, AgentToolkit, run_agent  # noqa: E402
from adl_smart_search.config import from_env  # noqa: E402
from adl_smart_search.env_file import load_env_file  # noqa: E402
from adl_smart_search.llm import build_provider  # noqa: E402
from adl_smart_search.llm_providers import (  # noqa: E402
    build_provider_params,
    resolve_chat_provider,
)
from adl_smart_search.prompts import load_prompts  # noqa: E402
from adl_smart_search.ui.settings import (  # noqa: E402
    apply_llm_settings,
    apply_search_settings,
    load_llm_settings,
    load_settings,
)
from scripts.eval_ranking import load_context  # noqa: E402

DEFAULT_DATASET = os.path.join("eval", "agent_queries.json")
DEFAULT_INDEX_DIR = "data"
DEFAULT_CONFIG_DIR = "config"


def load_dataset(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("queries"), list):
        raise ValueError(f"{path}: ожидается объект с массивом queries")
    out: list[dict[str, Any]] = []
    for i, item in enumerate(data["queries"]):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: queries[{i}] должен быть объектом")
        if not str(item.get("question") or "").strip():
            raise ValueError(f"{path}: queries[{i}] без question")
        out.append(item)
    return out


def evaluate_result(spec: dict[str, Any], result: Any) -> dict[str, Any]:
    """Проверяет упоминания в ответе и вызванные инструменты."""
    answer = str(getattr(result, "answer", "") or "").casefold()
    missing = [
        str(value)
        for value in (spec.get("expected_mentions") or [])
        if str(value).casefold() not in answer
    ]
    called = {
        str(call.get("name") or "")
        for call in (getattr(result, "tool_calls", None) or [])
        if isinstance(call, dict)
    }
    expected_tools = {
        str(name) for name in (spec.get("expected_tools_any") or []) if str(name)
    }
    tool_ok = True if not expected_tools else bool(called & expected_tools)
    return {
        "passed": bool(tool_ok and not missing),
        "missing_mentions": missing,
        "tool_ok": tool_ok,
        "called_tools": sorted(name for name in called if name),
        "sources_count": len(getattr(result, "sources", None) or []),
    }


def _build_toolkit(ev) -> AgentToolkit:
    cfg = ev.cfg
    resources = SimpleNamespace(
        get_lexical=lambda kind: ev.field_lexical if kind == "field" else ev.arch_lexical
    )
    config = AgentSearchConfig(
        keyword_bonus=cfg.keyword_bonus,
        phrase_bonus=cfg.phrase_bonus,
        misuse_penalty=cfg.misuse_penalty,
        weak_match_penalty=cfg.weak_match_penalty,
        enable_misuse_penalty=cfg.enable_misuse_penalty,
        enable_weak_match_penalty=cfg.enable_weak_match_penalty,
        strictness=cfg.auto_strictness,
        max_results=cfg.max_results,
        sim_floor=cfg.sim_floor,
        sim_floor_pure=cfg.sim_floor_pure,
        sim_floor_pure_cross=cfg.sim_floor_pure_cross,
        simi_pref_eps=cfg.simi_pref_eps,
        arch_token_vocab=ev.arch_vocab,
        field_token_vocab=ev.field_vocab,
    )
    return AgentToolkit(
        docs=ev.docs,
        vectors=ev.vectors,
        embedder=ev.embedder,
        field_docs=ev.field_docs,
        field_vectors=ev.field_vectors,
        resources=resources,
        config=config,
        enabled_sources=["local", "ckm"],
        source_labels={"local": "Локальная", "ckm": "CKM"},
    )


def run(
    dataset_path: str,
    index_dir: str,
    config_dir: str,
    *,
    provider_id: str = "",
    model_name: str = "",
    max_steps: int = 6,
) -> list[dict[str, Any]]:
    env_file = os.path.join(config_dir, ".env")
    if os.path.isfile(env_file):
        load_env_file(env_file)
    cfg = from_env("")
    cfg.config_dir = config_dir
    cfg.index_dir = index_dir
    apply_search_settings(cfg, load_settings(config_dir))
    apply_llm_settings(cfg, load_llm_settings(config_dir))
    cfg.api_kind = resolve_chat_provider(provider_id, cfg.chat_provider)
    provider = build_provider(**build_provider_params(cfg))

    ev = load_context(index_dir, config_dir, model_name)
    toolkit = _build_toolkit(ev)
    prompts = load_prompts(config_dir)
    queries = load_dataset(dataset_path)

    rows: list[dict[str, Any]] = []
    for spec in queries:
        result = run_agent(
            question=str(spec["question"]),
            history=[],
            prompts=prompts,
            provider=provider,
            toolkit=toolkit,
            max_steps=max_steps,
        )
        metrics = evaluate_result(spec, result)
        rows.append(
            {
                "id": str(spec.get("id") or ""),
                "question": str(spec["question"]),
                "answer": result.answer,
                **metrics,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверка агентского режима на контрольных вопросах.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    parser.add_argument("--config-dir", default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--provider", default="", help="ID провайдера; пусто = из config/llm.json")
    parser.add_argument("--model", default="", help="Модель эмбеддингов; пусто = из конфига")
    parser.add_argument("--max-steps", type=int, default=6)
    args = parser.parse_args(argv)

    try:
        rows = run(
            args.dataset,
            args.index_dir,
            args.config_dir,
            provider_id=args.provider,
            model_name=args.model,
            max_steps=args.max_steps,
        )
    except Exception as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1

    passed = sum(1 for row in rows if row["passed"])
    print(f"Агентских вопросов: {len(rows)} | пройдено: {passed}/{len(rows)}")
    for row in rows:
        status = "OK" if row["passed"] else "FAIL"
        print(f"\n[{status}] {row['id']}: {row['question']}")
        print(
            "  инструменты: "
            + (", ".join(row["called_tools"]) or "—")
            + f" | источников: {row['sources_count']}"
        )
        if row["missing_mentions"]:
            print("  не найдено в ответе: " + ", ".join(row["missing_mentions"]))
        print("  ответ: " + row["answer"].replace("\n", " ")[:500])
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
