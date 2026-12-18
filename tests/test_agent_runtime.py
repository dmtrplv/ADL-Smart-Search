import json

import pytest

from adl_smart_search.agent import AgentError, ToolExecution, run_agent
from adl_smart_search.llm import LLMAssistantTurn, LLMProvider, LLMToolCall
from adl_smart_search.prompts import PromptConfigError

PROMPTS = {"agent_system": "Ты — тестовый ИИ-помощник."}
SOURCE_REF = {"kind": "archetype", "source": "local", "file": "x.adl", "id": "x"}


class _StubToolkit:
    def openai_tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "probe",
                    "description": "Тестовый инструмент",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    def tool_prompt_schemas(self):
        return [
            {
                "name": "probe",
                "description": "Тестовый инструмент",
                "parameters": {"type": "object", "properties": {}},
            }
        ]

    def execute(self, name, arguments):
        if name != "probe":
            return ToolExecution(payload={"error": f"Неизвестный инструмент: {name}"}, ok=False)
        return ToolExecution(payload={"echo": arguments}, sources=[dict(SOURCE_REF)])


class _NativeProvider(LLMProvider):
    supports_native_tools = True

    def __init__(self, turns, final_answer="Итоговый ответ после лимита"):
        self.turns = list(turns)
        self.final_answer = final_answer
        self.calls = []
        self.chat_calls = []

    def chat_with_tools(self, messages, tools, *, tool_choice="auto"):
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        turn = self.turns.pop(0)
        return turn

    def chat(self, messages):
        self.chat_calls.append([dict(m) for m in messages])
        return self.final_answer


class _FallbackProvider(LLMProvider):
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages):
        self.calls.append([dict(m) for m in messages])
        return self.responses.pop(0)


def test_native_provider_tool_loop_returns_answer_and_sources():
    provider = _NativeProvider(
        [
            LLMAssistantTurn(
                tool_calls=[
                    LLMToolCall(id="call-1", name="probe", arguments={"q": "temp"})
                ]
            ),
            LLMAssistantTurn(content="Ответ по результатам поиска."),
        ]
    )
    events = []

    result = run_agent(
        question="Какой архетип?",
        history=[],
        prompts=PROMPTS,
        provider=provider,
        toolkit=_StubToolkit(),
        on_event=events.append,
    )

    assert result.answer == "Ответ по результатам поиска."
    assert result.sources == [SOURCE_REF]
    assert [c["name"] for c in result.tool_calls] == ["probe"]
    assert len(provider.calls) == 2
    assert [m["role"] for m in provider.calls[1]["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    tool_message = provider.calls[1]["messages"][-1]
    assert tool_message["tool_call_id"] == "call-1"
    assert json.loads(tool_message["content"]) == {"echo": {"q": "temp"}}
    assert {"type": "tool_start", "name": "probe"} in events
    assert {"type": "tool_end", "name": "probe", "ok": True} in events


def test_native_provider_can_answer_without_tools():
    provider = _NativeProvider([LLMAssistantTurn(content="Просто ответ.")])

    result = run_agent(
        question="Привет",
        history=[],
        prompts=PROMPTS,
        provider=provider,
        toolkit=_StubToolkit(),
    )

    assert result.answer == "Просто ответ."
    assert result.sources == []
    assert len(provider.calls) == 1


def test_native_provider_deduplicates_sources_and_keeps_history():
    provider = _NativeProvider(
        [
            LLMAssistantTurn(
                tool_calls=[LLMToolCall(id="1", name="probe", arguments={})]
            ),
            LLMAssistantTurn(
                tool_calls=[LLMToolCall(id="2", name="probe", arguments={})]
            ),
            LLMAssistantTurn(content="Готово"),
        ]
    )

    result = run_agent(
        question="Вопрос",
        history=[
            {"role": "user", "content": "Раньше"},
            {"role": "assistant", "content": "Ответ раньше"},
        ],
        prompts=PROMPTS,
        provider=provider,
        toolkit=_StubToolkit(),
    )

    assert result.answer == "Готово"
    assert result.sources == [SOURCE_REF]
    roles = [m["role"] for m in provider.calls[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert provider.calls[0]["messages"][-1]["content"] == "Вопрос"


def test_fallback_provider_json_tool_call_and_result_followup():
    provider = _FallbackProvider(
        [
            json.dumps({"tool": "probe", "arguments": {"q": "temp"}}, ensure_ascii=False),
            "Ответ из JSON-цикла.",
        ]
    )

    result = run_agent(
        question="Найди температуру",
        history=[],
        prompts=PROMPTS,
        provider=provider,
        toolkit=_StubToolkit(),
    )

    assert result.answer == "Ответ из JSON-цикла."
    assert result.sources == [SOURCE_REF]
    first_call = provider.calls[0]
    assert "ДОСТУПНЫЕ ИНСТРУМЕНТЫ" in first_call[0]["content"]
    assert "probe" in first_call[0]["content"]
    second_call = provider.calls[1]
    assert second_call[-2]["role"] == "assistant"
    assert '"tool": "probe"' in second_call[-2]["content"].replace("'", '"')
    assert second_call[-1]["role"] == "user"
    assert "РЕЗУЛЬТАТЫ ИНСТРУМЕНТОВ" in second_call[-1]["content"]
    assert '"echo"' in second_call[-1]["content"]


def test_fallback_invalid_json_retries_once_with_correction():
    provider = _FallbackProvider(
        [
            '{"tool": "probe", "arguments": {',
            json.dumps({"tool": "probe", "arguments": {"q": "ok"}}),
            "Готово после повтора.",
        ]
    )

    result = run_agent(
        question="Вопрос",
        history=[],
        prompts=PROMPTS,
        provider=provider,
        toolkit=_StubToolkit(),
    )

    assert result.answer == "Готово после повтора."
    assert len(provider.calls) == 3
    correction = provider.calls[1][-1]["content"]
    assert "Ошибка формата вызова инструмента" in correction
    assert provider.calls[2][-1]["content"].startswith("РЕЗУЛЬТАТЫ ИНСТРУМЕНТОВ")


def test_fallback_invalid_json_twice_raises_agent_error():
    provider = _FallbackProvider(['{"tool": "probe"', '{"tool": "probe"'])

    with pytest.raises(AgentError) as exc:
        run_agent(
            question="Вопрос",
            history=[],
            prompts=PROMPTS,
            provider=provider,
            toolkit=_StubToolkit(),
        )

    assert "некорректный формат" in exc.value.user_message.lower()


def test_fallback_multiple_calls_and_unknown_tool_are_handled():
    provider = _FallbackProvider(
        [
            json.dumps(
                {
                    "calls": [
                        {"tool": "probe", "arguments": {"a": 1}},
                        {"tool": "missing", "arguments": {}},
                    ]
                }
            ),
            "Финальный ответ.",
        ]
    )

    result = run_agent(
        question="Вопрос",
        history=[],
        prompts=PROMPTS,
        provider=provider,
        toolkit=_StubToolkit(),
    )

    assert result.answer == "Финальный ответ."
    assert [c["ok"] for c in result.tool_calls] == [True, False]
    result_message = provider.calls[1][-1]["content"]
    assert "Неизвестный инструмент: missing" in result_message
    assert result.sources == [SOURCE_REF]


def test_native_step_limit_forces_final_answer():
    provider = _NativeProvider(
        [
            LLMAssistantTurn(tool_calls=[LLMToolCall(id="1", name="probe", arguments={})]),
            LLMAssistantTurn(tool_calls=[LLMToolCall(id="2", name="probe", arguments={})]),
        ],
        final_answer="Ответ после лимита",
    )
    events = []

    result = run_agent(
        question="Вопрос",
        history=[],
        prompts=PROMPTS,
        provider=provider,
        toolkit=_StubToolkit(),
        max_steps=2,
        on_event=events.append,
    )

    assert result.answer == "Ответ после лимита"
    assert len(provider.calls) == 2
    assert len(provider.chat_calls) == 1
    assert "Лимит вызовов инструментов исчерпан" in provider.chat_calls[0][-1]["content"]
    assert {"type": "finalizing"} in events


def test_fallback_step_limit_forces_final_answer():
    tool_call = json.dumps({"tool": "probe", "arguments": {}})
    provider = _FallbackProvider([tool_call, tool_call, "Ответ после лимита"])

    result = run_agent(
        question="Вопрос",
        history=[],
        prompts=PROMPTS,
        provider=provider,
        toolkit=_StubToolkit(),
        max_steps=2,
    )

    assert result.answer == "Ответ после лимита"
    assert len(provider.calls) == 3
    assert "Лимит вызовов инструментов исчерпан" in provider.calls[2][-1]["content"]


def test_missing_agent_prompt_raises_config_error():
    provider = _NativeProvider([])

    with pytest.raises(PromptConfigError) as exc:
        run_agent(
            question="Вопрос",
            history=[],
            prompts={},
            provider=provider,
            toolkit=_StubToolkit(),
        )

    assert "agent_system" in exc.value.user_message
    assert "prompts.json" in exc.value.user_message


def test_empty_question_raises_agent_error():
    with pytest.raises(AgentError):
        run_agent(
            question="   ",
            history=[],
            prompts=PROMPTS,
            provider=_NativeProvider([]),
            toolkit=_StubToolkit(),
        )
