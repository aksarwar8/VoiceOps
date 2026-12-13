"""Responses adapter tests with mock clients and no network calls."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from voiceops.openai_provider import OpenAIProvider
from voiceops.provider import Message, ModelRequest, ToolCall, ToolDefinition, ToolOutput, Usage


def test_responses_adapter_round_trip():
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(
        status="completed", output_text="",
        output=[
            SimpleNamespace(type="reasoning"),
            SimpleNamespace(type="function_call", call_id="next", name="find_contact", arguments="{}"),
        ],
        usage=SimpleNamespace(input_tokens=20, output_tokens=4),
    )
    provider = OpenAIProvider(client, model="configured-model", timeout=5, max_output_tokens=128)
    reply = provider.respond(ModelRequest(
        "rules", (Message("user", "hello"), ToolCall("prev", "find_contact", "{}"),
                  ToolOutput("prev", '{"code":"ok"}')),
        (ToolDefinition("find_contact", "Lookup", {"type": "object"}),), 2,
    ))
    request = client.responses.create.call_args.kwargs
    assert request["model"] == "configured-model"
    assert request["timeout"] == 2
    assert request["instructions"] == "rules"
    assert request["max_output_tokens"] == 128
    assert request["store"] is False
    assert request["parallel_tool_calls"] is False
    assert request["tools"] == [{
        "type": "function", "name": "find_contact", "description": "Lookup",
        "parameters": {"type": "object"}, "strict": False,
    }]
    assert request["input"] == [
        {"role": "user", "content": "hello"},
        {"type": "function_call", "name": "find_contact", "call_id": "prev", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "prev", "output": '{"code":"ok"}'},
    ]
    assert reply.calls == (ToolCall("next", "find_contact", "{}"),)
    assert reply.usage == Usage(20, 4)


def test_incomplete_response_rejected():
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(status="incomplete")
    provider = OpenAIProvider(client, model="test", timeout=5, max_output_tokens=128)
    with pytest.raises(RuntimeError, match="Incomplete"):
        provider.respond(ModelRequest("rules", (), (), 10))


def test_openai_environment(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIProvider.from_environment()
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-placeholder")
    monkeypatch.setenv("VOICEOPS_OPENAI_MODEL", "fixture-model")
    monkeypatch.setenv("VOICEOPS_OPENAI_TIMEOUT", "nan")
    with pytest.raises(ValueError, match="finite"):
        OpenAIProvider.from_environment()


def test_sdk_parses_mock_http_response():
    openai = pytest.importorskip("openai")
    import httpx

    def respond(request):
        payload = json.loads(request.content)
        assert request.url.path == "/v1/responses"
        assert payload["input"] == [{"role": "user", "content": "Hello"}]
        assert payload["model"] == "fixture-model"
        return httpx.Response(200, json={
            "id": "resp_fixture", "object": "response", "status": "completed",
            "output": [{"type": "message", "role": "assistant", "status": "completed", "id": "msg_fixture",
                        "content": [{"type": "output_text", "text": "Offline reply", "annotations": []}]}],
        })

    with openai.OpenAI(api_key="fixture-placeholder",
                       http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
        provider = OpenAIProvider(client, model="fixture-model", timeout=2, max_output_tokens=128)
        reply = provider.respond(ModelRequest("rules", (Message("user", "Hello"),), (), 3))
        assert reply.text == "Offline reply"
        assert reply.calls == ()
