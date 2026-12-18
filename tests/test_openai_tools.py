from adl_smart_search.llm import (
    LLMProvider,
    OpenAICompatibleConfig,
    OpenAICompatibleProvider,
)


class _OpenAIResponse:
    def __init__(self, *, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


def _cfg():
    return OpenAICompatibleConfig(
        base_url="https://openai.test/v1/",
        api_key="secret",
        model="test-model",
    )


def _tool_def():
    return [
        {
            "type": "function",
            "function": {
                "name": "search_archetypes",
                "description": "Поиск архетипов",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]


def test_openai_provider_native_tool_calling_sends_tools_and_parses_calls(monkeypatch):
    import requests

    captured = {}

    def _post(url, headers=None, json=None, timeout=None):
        captured.update(url=url, headers=headers, json=json, timeout=timeout)
        return _OpenAIResponse(
            payload={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_archetypes",
                                        "arguments": '{"query": "температура тела"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        )

    monkeypatch.setattr(requests, "post", _post)
    provider = OpenAICompatibleProvider(_cfg())
    tools = _tool_def()

    turn = provider.chat_with_tools(
        [{"role": "user", "content": "Найди температуру"}], tools
    )

    assert provider.supports_native_tools is True
    assert type(provider).chat_with_tools is not LLMProvider.chat_with_tools
    assert captured["json"]["tools"] == tools
    assert captured["json"]["tool_choice"] == "auto"
    assert captured["json"]["messages"] == [{"role": "user", "content": "Найди температуру"}]
    assert turn.content == ""
    assert provider.last_finish_reason == "tool_calls"
    assert len(turn.tool_calls) == 1
    call = turn.tool_calls[0]
    assert call.id == "call_1"
    assert call.name == "search_archetypes"
    assert call.arguments == {"query": "температура тела"}
    assert call.arguments_error == ""


def test_openai_provider_chat_with_tools_handles_malformed_arguments(monkeypatch):
    import requests

    response = _OpenAIResponse(
        payload={
            "choices": [
                {
                    "message": {
                        "content": "думаю",
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "search_fields", "arguments": "{bad"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
    )
    monkeypatch.setattr(requests, "post", lambda *a, **k: response)
    provider = OpenAICompatibleProvider(_cfg())

    turn = provider.chat_with_tools([{"role": "user", "content": "q"}], _tool_def())

    assert turn.content == "думаю"
    call = turn.tool_calls[0]
    assert call.arguments == {}
    assert "JSON" in call.arguments_error


def test_openai_provider_chat_with_tools_without_tool_calls_returns_content(monkeypatch):
    import requests

    response = _OpenAIResponse(
        payload={
            "choices": [
                {"message": {"content": "  Готовый ответ  "}, "finish_reason": "stop"}
            ]
        }
    )
    captured = {}

    def _post(url, headers=None, json=None, timeout=None):
        captured.update(json=json)
        return response

    monkeypatch.setattr(requests, "post", _post)
    provider = OpenAICompatibleProvider(_cfg())

    turn = provider.chat_with_tools([{"role": "user", "content": "q"}], _tool_def())

    assert turn.content == "Готовый ответ"
    assert turn.tool_calls == []
    assert captured["json"]["tools"] == _tool_def()
