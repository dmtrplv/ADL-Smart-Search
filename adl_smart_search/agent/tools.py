"""Read-only инструменты агентского режима поверх общего сервиса поиска.

Модуль не зависит от Streamlit: ``AgentToolkit`` получает индексы, эмбеддер
и настройки поиска явно. Благодаря этому тот же реестр можно позже обернуть
во внешний MCP-сервер без переписывания логики.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .. import search_service
from ..context_builder import (
    _extract_keywords_line,
    _extract_metadata_lines,
    _structure_lines,
)
from ..query_expand import looks_latin

logger = logging.getLogger(__name__)

FIELD_CROSS_FLOOR = 0.50
MAX_TOOL_RESULTS = 10


class ToolInputError(ValueError):
    """Неверные аргументы инструмента (ошибка возвращается модели)."""


@dataclass
class AgentSearchConfig:
    keyword_bonus: float = 0.5
    phrase_bonus: float = 0.15
    misuse_penalty: float = 0.5
    weak_match_penalty: float = 0.25
    enable_misuse_penalty: bool = True
    enable_weak_match_penalty: bool = True
    strictness: float = 0.6
    max_results: int = 10
    sim_floor: float = 0.30
    sim_floor_pure: float = 0.55
    sim_floor_pure_cross: float = 0.30
    simi_pref_eps: float = 1e-4
    arch_token_vocab: set[str] = field(default_factory=set)
    field_token_vocab: set[str] = field(default_factory=set)


@dataclass
class ToolExecution:
    payload: dict[str, Any]
    sources: list[dict[str, Any]] = field(default_factory=list)
    ok: bool = True


@dataclass(frozen=True)
class AgentToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], ToolExecution]


def _compact_ws(text: str) -> str:
    return " ".join(str(text or "").split())


def _clip(text: str, limit: int) -> str:
    raw = str(text or "")
    if limit <= 0:
        return ""
    if len(raw) <= limit:
        return raw
    return raw[: max(0, limit - 1)].rstrip() + "…"


def _clip_ws(text: str, limit: int) -> str:
    return _clip(_compact_ws(text), limit)


def _archetype_id(doc: dict) -> str:
    name = os.path.basename(str(doc.get("file") or "").replace("\\", "/"))
    if name.lower().endswith(".adl"):
        name = name[:-4]
    return name


def _normalize_archetype_ref(value: str) -> str:
    text = str(value or "").strip().strip('"').strip("'").replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    text = text.casefold()
    if text.endswith(".adl"):
        text = text[:-4]
    return text


def _structure_text(full_context: str) -> str:
    lines = _structure_lines(full_context or "")
    return "\n".join(lines).strip()


class AgentToolkit:
    """Реестр инструментов агента и их исполнитель."""

    def __init__(
        self,
        *,
        docs: list[dict] | None,
        vectors: Any,
        embedder: Any,
        field_docs: list[dict] | None = None,
        field_vectors: Any = None,
        resources: Any = None,
        config: AgentSearchConfig | None = None,
        enabled_sources: list[str] | tuple[str, ...] | None = None,
        source_labels: dict[str, str] | None = None,
        translate_query: Callable[[str], str] | None = None,
        on_model_warmup: Callable[[], None] | None = None,
    ):
        self.docs = list(docs or [])
        self.vectors = vectors
        self.embedder = embedder
        self.field_docs = list(field_docs or [])
        self.field_vectors = field_vectors
        self.resources = resources
        self.config = config or AgentSearchConfig()
        self.source_labels = dict(source_labels or {})
        self.on_model_warmup = on_model_warmup
        cleaned: list[str] = []
        for name in enabled_sources or ():
            value = str(name or "").strip().lower()
            if value and value not in cleaned:
                cleaned.append(value)
        if not cleaned:
            cleaned = ["local"]
        self.enabled_sources = tuple(cleaned)
        self.translate_query = translate_query

    # ── описания инструментов ─────────────────────────────────────────────

    def _source_description(self) -> str:
        parts = []
        for name in self.enabled_sources:
            label = self.source_labels.get(name, "")
            parts.append(f"{name} ({label})" if label and label != name else name)
        return ", ".join(parts)

    def specs(self) -> list[AgentToolSpec]:
        sources_schema = {
            "type": "array",
            "items": {"type": "string", "enum": list(self.enabled_sources)},
            "description": (
                "Источники поиска: " + self._source_description() + ". "
                "Если не указать — используются все доступные."
            ),
        }
        return [
            AgentToolSpec(
                name="search_archetypes",
                description=(
                    "Поиск openEHR-архетипов по смыслу и ключевым словам в базе "
                    "архетипов. Возвращает лучшие архетипы: id, источники, "
                    "оценку релевантности и краткий сниппет. Используй для подбора "
                    "архетипа под клиническую задачу."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Поисковый запрос на русском или английском: "
                                "клиническая сущность, измерение или задача."
                            ),
                        },
                        "sources": sources_schema,
                        "class_filter": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": list(search_service.ARCHETYPE_CLASS_OPTIONS),
                            },
                            "description": "Фильтр по классу RM-архетипа (необязательно).",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_TOOL_RESULTS,
                            "description": "Сколько результатов вернуть (по умолчанию 5).",
                        },
                    },
                    "required": ["query"],
                },
                handler=self._search_archetypes,
            ),
            AgentToolSpec(
                name="search_fields",
                description=(
                    "Поиск конкретных полей внутри openEHR-архетипов. Возвращает "
                    "родительский архетип, at-код, имя поля, тип DV_*, единицы, "
                    "значения и сниппет. Используй, когда нужен параметр или поле, "
                    "а не архетип целиком."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Поисковый запрос на русском или английском: "
                                "название параметра или измерения."
                            ),
                        },
                        "sources": sources_schema,
                        "dv_filter": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": list(search_service.DV_TYPE_OPTIONS),
                            },
                            "description": "Фильтр по типу данных поля DV_* (необязательно).",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_TOOL_RESULTS,
                            "description": "Сколько результатов вернуть (по умолчанию 5).",
                        },
                    },
                    "required": ["query"],
                },
                handler=self._search_fields,
            ),
            AgentToolSpec(
                name="get_archetype",
                description=(
                    "Открыть метаданные и структуру конкретного архетипа по его id "
                    "(имени файла без .adl) или пути файла. Используй после "
                    "search_archetypes, чтобы проверить состав полей и детали."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": (
                                "ID архетипа из search_archetypes, например "
                                "openEHR-EHR-OBSERVATION.body_temperature.v2, "
                                "или путь файла."
                            ),
                        },
                        "source": {
                            "type": "string",
                            "enum": list(self.enabled_sources),
                            "description": (
                                "Источник, если нужна конкретная версия из local или CKM. "
                                "По умолчанию предпочитается local."
                            ),
                        },
                    },
                    "required": ["id"],
                },
                handler=self._get_archetype,
            ),
        ]

    def spec_by_name(self) -> dict[str, AgentToolSpec]:
        return {spec.name: spec for spec in self.specs()}

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self.specs()
        ]

    def tool_prompt_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            }
            for spec in self.specs()
        ]

    # ── исполнение ────────────────────────────────────────────────────────

    def execute(self, name: str, arguments: Any) -> ToolExecution:
        spec = self.spec_by_name().get(str(name or ""))
        if spec is None:
            return ToolExecution(
                payload={
                    "error": f"Неизвестный инструмент: {name}",
                    "available_tools": [s.name for s in self.specs()],
                },
                ok=False,
            )
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return ToolExecution(
                payload={"error": "Аргументы инструмента должны быть JSON-объектом."},
                ok=False,
            )
        try:
            return spec.handler(arguments)
        except ToolInputError as e:
            return ToolExecution(payload={"error": str(e)}, ok=False)
        except Exception as e:
            logger.exception("agent tool %s failed", name)
            return ToolExecution(
                payload={"error": f"Ошибка выполнения инструмента {name}: {e}"},
                ok=False,
            )

    def _normalize_sources(self, raw: Any) -> list[str]:
        if raw is None or raw == "":
            return list(self.enabled_sources)
        if isinstance(raw, str):
            parts = [p.strip() for p in raw.split(",") if p.strip()]
        elif isinstance(raw, (list, tuple)):
            parts = [str(p).strip() for p in raw if str(p).strip()]
        else:
            raise ToolInputError("sources должен быть массивом строк.")
        if not parts:
            return list(self.enabled_sources)
        out: list[str] = []
        for part in parts:
            source = part.strip().lower()
            if source in ("all", "*", "все"):
                return list(self.enabled_sources)
            if source not in self.enabled_sources:
                raise ToolInputError(
                    f"Неизвестный источник «{part}». Доступные: "
                    + ", ".join(self.enabled_sources)
                    + "."
                )
            if source not in out:
                out.append(source)
        return out or list(self.enabled_sources)

    def _normalize_filter(
        self, args: dict[str, Any], key: str, allowed: list[str]
    ) -> set[str]:
        raw = args.get(key)
        if raw is None or raw == "":
            return set()
        if isinstance(raw, str):
            parts = [p.strip() for p in raw.split(",") if p.strip()]
        elif isinstance(raw, (list, tuple)):
            parts = [str(p).strip() for p in raw if str(p).strip()]
        else:
            raise ToolInputError(f"{key} должен быть массивом строк.")
        allowed_upper = {item.upper() for item in allowed}
        out: set[str] = set()
        for part in parts:
            value = part.upper()
            if value not in allowed_upper:
                raise ToolInputError(
                    f"Недопустимое значение {key}: «{part}». Доступные: "
                    + ", ".join(allowed)
                    + "."
                )
            out.add(value)
        return out

    def _normalize_limit(self, args: dict[str, Any]) -> int:
        raw = args.get("limit", 5)
        if raw is None or raw == "":
            return 5
        if isinstance(raw, bool):
            raise ToolInputError(f"limit должен быть целым числом от 1 до {MAX_TOOL_RESULTS}.")
        try:
            value = int(raw)
        except (TypeError, ValueError):
            raise ToolInputError(
                f"limit должен быть целым числом от 1 до {MAX_TOOL_RESULTS}."
            ) from None
        return max(1, min(MAX_TOOL_RESULTS, value))

    def _require_query(self, args: dict[str, Any]) -> str:
        raw = args.get("query")
        if not isinstance(raw, str) or not raw.strip():
            raise ToolInputError("Параметр query обязателен и должен быть непустой строкой.")
        return raw.strip()

    def _filtered_docs(
        self,
        kind: str,
        sources: list[str],
        *,
        class_filter: set[str] | None = None,
        dv_filter: set[str] | None = None,
    ) -> tuple[list[dict], Any, list[int]]:
        docs_all = self.docs if kind == "archetype" else self.field_docs
        vectors_all = self.vectors if kind == "archetype" else self.field_vectors
        allowed_sources = set(sources)

        def _keep(doc: dict) -> bool:
            source = str(doc.get("source") or "local").strip().lower()
            if source not in allowed_sources:
                return False
            if kind == "archetype" and class_filter:
                cls = search_service.archetype_class_from_file(str(doc.get("file") or ""))
                if cls not in class_filter:
                    return False
            if kind == "field" and dv_filter:
                types = search_service.value_types_from_field_doc(doc)
                if not (types & dv_filter):
                    return False
            return True

        kept = [i for i, doc in enumerate(docs_all) if _keep(doc)]
        if not kept:
            return [], np.zeros((0, 0), dtype=np.float32), []
        vec_arr = (
            np.asarray(vectors_all)
            if vectors_all is not None
            else np.zeros((0, 0), dtype=np.float32)
        )
        if int(getattr(vec_arr, "ndim", 0)) != 2 or int(vec_arr.shape[0]) != len(docs_all):
            logger.warning(
                "agent tool: vectors shape mismatch for %s (%s vs %s docs)",
                kind,
                getattr(vec_arr, "shape", None),
                len(docs_all),
            )
            return [], np.zeros((0, 0), dtype=np.float32), []
        return [docs_all[i] for i in kept], vec_arr[kept], kept

    def _run_search(
        self,
        kind: str,
        query: str,
        sources: list[str],
        *,
        class_filter: set[str] | None = None,
        dv_filter: set[str] | None = None,
    ):
        docs, vectors, positions = self._filtered_docs(
            kind,
            sources,
            class_filter=class_filter,
            dv_filter=dv_filter,
        )
        if not docs:
            return None, docs, positions
        query_en = query
        if "ckm" in sources and not looks_latin(query) and self.translate_query is not None:
            try:
                query_en = self.translate_query(query) or query
            except Exception:
                logger.exception("agent: CKM query translation failed")
                query_en = query
        lexical = None
        if self.resources is not None and hasattr(self.resources, "get_lexical"):
            try:
                lexical = self.resources.get_lexical(kind)
            except Exception:
                logger.warning("agent: lexical index unavailable for %s", kind, exc_info=True)
        if self.on_model_warmup is not None and not bool(
            getattr(self.embedder, "is_loaded", True)
        ):
            try:
                self.on_model_warmup()
            except Exception:
                logger.debug("agent: warmup callback failed", exc_info=True)
        cfg = self.config
        docs_all = self.docs if kind == "archetype" else self.field_docs
        result = search_service.run_search(
            docs=docs,
            vectors=vectors,
            embedder=self.embedder,
            query=query,
            query_en=query_en,
            expanded_query=None,
            keyword_bonus=float(cfg.keyword_bonus),
            phrase_bonus=float(cfg.phrase_bonus),
            misuse_penalty=float(cfg.misuse_penalty),
            weak_match_penalty=float(cfg.weak_match_penalty),
            enable_misuse_penalty=bool(cfg.enable_misuse_penalty),
            enable_weak_match_penalty=bool(cfg.enable_weak_match_penalty),
            token_vocab=cfg.arch_token_vocab if kind == "archetype" else cfg.field_token_vocab,
            lexical_index=lexical,
            strictness=float(cfg.strictness),
            max_results=int(cfg.max_results),
            min_k=3 if kind == "archetype" else 5,
            sim_floor=float(cfg.sim_floor),
            sim_floor_pure=float(cfg.sim_floor_pure),
            cross_floor=(
                float(cfg.sim_floor_pure_cross) if kind == "archetype" else FIELD_CROSS_FLOOR
            ),
            simi_pref_eps=float(cfg.simi_pref_eps),
            extend_k=search_service.SHOW_MORE_LIMIT,
            group_key=search_service.archetype_version_key if kind == "archetype" else None,
            all_docs=docs_all,
            positions=positions,
            strong_lex_min=search_service.STRONG_LEX_MIN,
            strong_lex_sim_floor=search_service.STRONG_LEX_SIM_FLOOR,
        )
        return result, docs, positions

    def _search_archetypes(self, args: dict[str, Any]) -> ToolExecution:
        query = self._require_query(args)
        sources = self._normalize_sources(args.get("sources"))
        class_filter = self._normalize_filter(
            args, "class_filter", search_service.ARCHETYPE_CLASS_OPTIONS
        )
        limit = self._normalize_limit(args)
        result, _docs, _positions = self._run_search(
            "archetype", query, sources, class_filter=class_filter
        )
        results: list[dict[str, Any]] = []
        source_refs: list[dict[str, Any]] = []
        if result is not None:
            groups = result.result_groups
            if result.visible_count > 0:
                groups = groups[: result.visible_count]
            for group in groups[:limit]:
                primary = int(group[0])
                doc = self.docs[primary]
                root = doc.get("full_context") or ""
                purpose, use, _misuse = _extract_metadata_lines(root)
                snippet = _clip_ws(
                    " ".join(bit for bit in (purpose, use) if bit), 320
                ) or _clip_ws(doc.get("anchor") or "", 320)
                group_sources: list[str] = []
                for idx in group:
                    member = self.docs[int(idx)]
                    src = str(member.get("source") or "local").strip().lower()
                    if src not in group_sources:
                        group_sources.append(src)
                    source_refs.append(
                        {
                            "kind": "archetype",
                            "source": src,
                            "file": str(member.get("file") or ""),
                            "id": _archetype_id(member),
                        }
                    )
                results.append(
                    {
                        "id": _archetype_id(doc),
                        "class": search_service.archetype_class_from_file(
                            str(doc.get("file") or "")
                        ),
                        "sources": group_sources,
                        "score": round(float(result.score_back.get(primary, 0.0)), 4),
                        "similarity": round(float(result.sim_back.get(primary, 0.0)), 4),
                        "snippet": snippet,
                    }
                )
        payload: dict[str, Any] = {
            "query": query,
            "sources": sources,
            "count": len(results),
            "results": results,
        }
        if class_filter:
            payload["class_filter"] = sorted(class_filter)
        if not results:
            payload["note"] = "Ничего не найдено: уточни формулировку или фильтры."
        return ToolExecution(payload=payload, sources=source_refs)

    def _search_fields(self, args: dict[str, Any]) -> ToolExecution:
        query = self._require_query(args)
        sources = self._normalize_sources(args.get("sources"))
        dv_filter = self._normalize_filter(args, "dv_filter", search_service.DV_TYPE_OPTIONS)
        limit = self._normalize_limit(args)
        result, _docs, _positions = self._run_search(
            "field", query, sources, dv_filter=dv_filter
        )
        results: list[dict[str, Any]] = []
        source_refs: list[dict[str, Any]] = []
        if result is not None:
            groups = result.result_groups
            if result.visible_count > 0:
                groups = groups[: result.visible_count]
            for group in groups[:limit]:
                idx = int(group[0])
                doc = self.field_docs[idx]
                src = str(doc.get("source") or "local").strip().lower()
                file_key = str(doc.get("file") or "")
                at_code = str(doc.get("at_code") or "").strip()
                field_name = str(doc.get("field") or "").strip()
                path = str(doc.get("path") or "").strip()
                rm_type = str(doc.get("rm_type") or "").strip()
                value_types = sorted(search_service.value_types_from_field_doc(doc))
                values, units = search_service.extract_values_and_units(doc)
                arch_id = _archetype_id(doc)
                snippet = _clip_ws(doc.get("text") or doc.get("anchor") or "", 300)
                results.append(
                    {
                        "id": f"{arch_id}#{at_code}" if at_code else arch_id,
                        "archetype_id": arch_id,
                        "source": src,
                        "field": field_name,
                        "at_code": at_code,
                        "rm_type": rm_type,
                        "value_types": value_types or ([rm_type] if rm_type else []),
                        "units": units[:8],
                        "values": values[:8],
                        "path": _clip_ws(path, 240),
                        "score": round(float(result.score_back.get(idx, 0.0)), 4),
                        "similarity": round(float(result.sim_back.get(idx, 0.0)), 4),
                        "snippet": snippet,
                    }
                )
                source_refs.append(
                    {
                        "kind": "field",
                        "source": src,
                        "file": file_key,
                        "at_code": at_code,
                        "path": path,
                        "field": field_name,
                        "archetype_id": arch_id,
                    }
                )
        payload: dict[str, Any] = {
            "query": query,
            "sources": sources,
            "count": len(results),
            "results": results,
        }
        if dv_filter:
            payload["dv_filter"] = sorted(dv_filter)
        if not results:
            payload["note"] = "Ничего не найдено: уточни формулировку или фильтры."
        return ToolExecution(payload=payload, sources=source_refs)

    def _get_archetype(self, args: dict[str, Any]) -> ToolExecution:
        raw_id = (
            args.get("id")
            or args.get("file")
            or args.get("archetype")
            or args.get("archetype_id")
            or args.get("name")
        )
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ToolInputError("Параметр id обязателен: укажи id архетипа из search_archetypes.")
        raw_source = args.get("source")
        source_filter: str | None = None
        if raw_source not in (None, ""):
            if not isinstance(raw_source, str):
                raise ToolInputError("source должен быть строкой.")
            source_filter = raw_source.strip().lower()
            if source_filter in ("all", "*", "все"):
                source_filter = None
            elif source_filter not in self.enabled_sources:
                raise ToolInputError(
                    f"Неизвестный источник «{raw_source}». Доступные: "
                    + ", ".join(self.enabled_sources)
                    + "."
                )

        norm_input = _normalize_archetype_ref(raw_id)
        input_base = _normalize_archetype_ref(os.path.basename(raw_id.replace("\\", "/")))
        matched: list[dict] = []
        for doc in self.docs:
            src = str(doc.get("source") or "local").strip().lower()
            if src not in self.enabled_sources:
                continue
            file_value = str(doc.get("file") or "")
            full_key = _normalize_archetype_ref(file_value)
            base_key = _normalize_archetype_ref(
                os.path.basename(file_value.replace("\\", "/"))
            )
            if norm_input in (full_key, base_key) or input_base == base_key:
                matched.append(doc)
        if source_filter:
            matched = [
                d for d in matched
                if str(d.get("source") or "local").strip().lower() == source_filter
            ]
        if not matched:
            detail = f" в источнике {source_filter}" if source_filter else ""
            return ToolExecution(
                payload={
                    "error": f"Архетип «{raw_id}» не найден{detail}.",
                    "hint": "Найди точный id через search_archetypes.",
                },
                ok=False,
            )

        available_sources: list[str] = []
        for d in matched:
            src = str(d.get("source") or "local").strip().lower()
            if src not in available_sources:
                available_sources.append(src)
        doc = next(
            (d for d in matched if str(d.get("source") or "local").strip().lower() == "local"),
            matched[0],
        )
        source = str(doc.get("source") or "local").strip().lower()
        full_context = str(doc.get("full_context") or "")
        purpose, use, misuse = _extract_metadata_lines(full_context)
        keywords = _extract_keywords_line(full_context)
        structure = _structure_text(full_context)

        purpose_out = _clip_ws(purpose, 700)
        use_out = _clip_ws(use, 1200)
        misuse_out = _clip_ws(misuse, 800)
        keywords_out = _clip_ws(keywords, 400)
        structure_out = _clip(structure, 5000)
        truncated = (
            len(_compact_ws(purpose)) > 700
            or len(_compact_ws(use)) > 1200
            or len(_compact_ws(misuse)) > 800
            or len(_compact_ws(keywords)) > 400
            or len(structure) > 5000
        )
        payload: dict[str, Any] = {
            "id": _archetype_id(doc),
            "source": source,
            "available_sources": available_sources,
            "file": str(doc.get("file") or ""),
            "purpose": purpose_out,
            "use": use_out,
            "misuse": misuse_out,
            "keywords": keywords_out,
            "structure": structure_out,
            "truncated": truncated,
        }
        if source_filter is None and len(available_sources) > 1:
            payload["note"] = (
                "Доступны источники: "
                + ", ".join(available_sources)
                + ". Для другого источника передай параметр source."
            )
        return ToolExecution(
            payload=payload,
            sources=[
                {
                    "kind": "archetype",
                    "source": source,
                    "file": str(doc.get("file") or ""),
                    "id": _archetype_id(doc),
                }
            ],
        )
