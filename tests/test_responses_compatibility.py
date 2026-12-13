"""Exercise the installed official SDK with HTTP mocks and no network requests."""

import json
from types import SimpleNamespace

import pytest

from voiceops.agent import AgentSession
from voiceops.agent_cli import load_fixture
from voiceops.crm import CRMService
from voiceops.crm_repository import InMemoryCRMRepository
from voiceops.crm_types import SessionBinding
from voiceops.knowledge import build_chunks
from voiceops.live_cases import BUSINESS, CONTACT
from voiceops.openai_provider import OpenAIProvider
from voiceops.provider import ModelRequest, ProviderError, Usage
from voiceops.retrieval import BM25Retriever


@pytest.fixture
def mock_client():
    sdk = pytest.importorskip("openai")
    import httpx

    def setup(handler):
        return sdk.OpenAI(
            api_key="fixture-placeholder", base_url="https://mock.invalid/v1", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    return setup


def response(output, *, status="completed"):
    import httpx

    return httpx.Response(200, json={
        "id": "resp_fixture", "object": "response", "status": status, "output": output,
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    })


def function(call_id, name, arguments):
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": arguments,
            "status": "completed"}


def message(content):
    return {"type": "message", "role": "assistant", "status": "completed", "id": "msg_fixture",
            "content": [content]}


def test_sdk_continuation_schemas_correlation_and_usage(mock_client):
    payloads = []

    def handler(request):
        payload = json.loads(request.content)
        payloads.append(payload)
        assert request.url.path == "/v1/responses"
        assert payload["model"] == "provider-configured-model"
        assert payload["max_output_tokens"] == 400
        assert payload["store"] is False
        assert payload["parallel_tool_calls"] is False
        assert len(payload["tools"]) == 8
        schedule = next(tool for tool in payload["tools"] if tool["name"] == "schedule_callback")
        assert set(schedule["parameters"]["properties"]) == {"phone", "scheduled_for"}
        assert set(schedule["parameters"]["required"]) == {"phone", "scheduled_for"}
        assert schedule["parameters"]["additionalProperties"] is False
        assert schedule["strict"] is False
        if len(payloads) == 1:
            return response([function("call_search", "search_knowledge", '{"query":"battery"}')])
        if len(payloads) == 2:
            assert payload["input"][-1]["call_id"] == "call_search"
            assert payload["input"][-1]["type"] == "function_call_output"
            assert json.loads(payload["input"][-1]["output"])["facts"][0]["fact_id"] == "fact-battery-option"
            return response([function("call_contact", "find_contact", "{}")])
        assert [item["call_id"] for item in payload["input"] if "call_id" in item] == [
            "call_search", "call_search", "call_contact", "call_contact",
        ]
        return response([message({"type": "output_text", "text": "Storage is optional.", "annotations": []})])

    fixture = load_fixture()
    with mock_client(handler) as client:
        agent = AgentSession(
            fixture, CRMService(InMemoryCRMRepository(fixture)),
            SessionBinding(session_id="compat", business_id=BUSINESS, verified_contact_id=CONTACT),
            BM25Retriever(build_chunks(fixture.knowledge_facts)),
            OpenAIProvider(client, model="provider-configured-model", timeout=2, max_output_tokens=400),
        )
        turn = agent.send("Do I have a battery option?")
    assert turn.status == "completed"
    assert turn.text == "Storage is optional."
    assert [event.call_id for event in turn.events] == ["call_search", "call_contact"]
    assert [event.arguments for event in turn.events] == ['{"query":"battery"}', "{}"]
    assert len(turn.model_events) == 3
    assert turn.usage == (Usage(10, 5),) * 3


@pytest.mark.parametrize("mode, code", [
    ("incomplete", "provider_incomplete"), ("refusal", "provider_refusal"),
    ("malformed", "provider_malformed"), ("timeout", "provider_timeout"),
    ("rate-limit", "provider_rate_limit"), ("server", "provider_error"),
])
def test_sdk_redacts_failures_and_does_not_retry(mock_client, mode, code):
    import httpx

    attempts = []

    def handler(request):
        attempts.append(request)
        if mode == "timeout":
            raise httpx.ReadTimeout("mock private debug text", request=request)
        if mode in ("rate-limit", "server"):
            return httpx.Response(429 if mode == "rate-limit" else 500,
                                  json={"error": {"message": "mock private debug text"}})
        if mode == "incomplete":
            return response([function("call_partial", "create_contact", '{"name":')], status="incomplete")
        if mode == "refusal":
            return response([
                function("ignored_write", "create_contact", "{}"),
                message({"type": "refusal", "refusal": "mock private debug text"}),
            ])
        return response([function("", "find_contact", "{}")])

    with mock_client(handler) as client:
        provider = OpenAIProvider(client, model="mock-model", timeout=2, max_output_tokens=400)
        with pytest.raises(ProviderError) as caught:
            provider.respond(ModelRequest("rules", (), (), 1))
    assert caught.value.code == code
    assert "mock private debug text" not in str(caught.value)
    assert len(attempts) == 1
    if mode in ("incomplete", "refusal", "malformed"):
        assert caught.value.usage == Usage(10, 5)


def test_negative_usage_is_rejected():
    with pytest.raises(ProviderError, match="provider_malformed"):
        OpenAIProvider._parse(SimpleNamespace(usage=SimpleNamespace(input_tokens=-1, output_tokens=0)))
