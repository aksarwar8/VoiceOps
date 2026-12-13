"""OpenAI Responses API adapter. Imported only for explicit OpenAI mode."""

from math import isfinite
import os
from dataclasses import dataclass

from voiceops.provider import Message, ModelReply, ModelRequest, ProviderError, ToolCall, Usage


@dataclass(frozen=True)
class OpenAISettings:
    model: str
    timeout: float
    max_output_tokens: int

    @classmethod
    def from_environment(cls) -> "OpenAISettings":
        try:
            settings = cls(
                os.getenv("VOICEOPS_OPENAI_MODEL", "").strip(),
                float(os.getenv("VOICEOPS_OPENAI_TIMEOUT", "20")),
                int(os.getenv("VOICEOPS_OPENAI_MAX_OUTPUT_TOKENS", "800")),
            )
            if not isfinite(settings.timeout) or settings.timeout <= 0 or settings.max_output_tokens <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("OpenAI timeout and output-token limits must be positive and finite.") from None
        return settings


class OpenAIProvider:
    def __init__(self, client, *, model: str, timeout: float, max_output_tokens: int) -> None:
        self._client = client
        self._model = model
        self._timeout = timeout
        self._max_output_tokens = max_output_tokens

    @classmethod
    def from_environment(cls, settings: OpenAISettings | None = None) -> "OpenAIProvider":
        settings = settings or OpenAISettings.from_environment()
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key or not settings.model:
            raise ValueError("Set OPENAI_API_KEY and VOICEOPS_OPENAI_MODEL for OpenAI mode.")
        try:
            from openai import OpenAI
        except ImportError:
            raise ValueError("Install VoiceOps with the openai extra to use OpenAI mode.") from None
        return cls(
            OpenAI(api_key=key, max_retries=0), model=settings.model,
            timeout=settings.timeout, max_output_tokens=settings.max_output_tokens,
        )

    def respond(self, request: ModelRequest) -> ModelReply:
        items = []
        for item in request.items:
            if isinstance(item, Message):
                items.append({"role": item.role, "content": item.text})
            elif isinstance(item, ToolCall):
                items.append({
                    "type": "function_call", "call_id": item.call_id,
                    "name": item.name, "arguments": item.arguments,
                })
            else:
                items.append({"type": "function_call_output", "call_id": item.call_id, "output": item.output})
        try:
            response = self._client.responses.create(
                model=self._model, instructions=request.instructions, input=items,
                tools=[
                    {
                        "type": "function", "name": tool.name, "description": tool.description,
                        "parameters": tool.parameters, "strict": False,
                    }
                    for tool in request.tools
                ],
                max_output_tokens=self._max_output_tokens,
                timeout=min(request.timeout_seconds, self._timeout),
                parallel_tool_calls=False, store=False,
            )
        except Exception as error:
            # Keep the SDK optional for the scripted CLI and mock-client tests.
            try:
                from openai import APITimeoutError, RateLimitError
            except ImportError:
                raise ProviderError("provider_error") from None

            if isinstance(error, (APITimeoutError, TimeoutError)):
                raise ProviderError("provider_timeout") from None
            if isinstance(error, RateLimitError):
                raise ProviderError("provider_rate_limit") from None
            raise ProviderError("provider_error") from None
        return self._parse(response)

    @staticmethod
    def _parse(response) -> ModelReply:
        usage = None
        observed = []
        try:
            for item in getattr(response, "output", None) or ():
                if getattr(item, "type", None) == "function_call":
                    fields = tuple(getattr(item, field, None) for field in ("call_id", "name", "arguments"))
                    if all(isinstance(field, str) for field in fields):
                        observed.append(ToolCall(*fields))
            raw_usage = getattr(response, "usage", None)
            if raw_usage is not None:
                counts = (raw_usage.input_tokens, raw_usage.output_tokens)
                if any(type(count) is not int or count < 0 for count in counts):
                    raise ValueError
                usage = Usage(*counts)
            if response.status == "incomplete":
                raise ProviderError(
                    "provider_incomplete", "Incomplete model response", usage=usage, calls=tuple(observed),
                )
            if response.status != "completed":
                raise ProviderError("provider_error", usage=usage, calls=tuple(observed))
            calls = []
            for item in response.output:
                if item.type == "function_call":
                    if getattr(item, "status", None) not in (None, "completed"):
                        raise ValueError
                    fields = (item.call_id, item.name, item.arguments)
                    if any(not isinstance(field, str) for field in fields) or not item.call_id or not item.name:
                        raise ValueError
                    calls.append(ToolCall(*fields))
                elif item.type == "message":
                    if any(part.type == "refusal" for part in item.content):
                        raise ProviderError("provider_refusal", usage=usage, calls=tuple(observed))
                    if getattr(item, "status", "completed") != "completed" or any(
                        part.type != "output_text" or not isinstance(part.text, str) for part in item.content
                    ):
                        raise ValueError
                elif item.type != "reasoning":
                    raise ValueError
            if not isinstance(response.output_text, str) or (
                not calls and not response.output_text.strip()
            ):
                raise ValueError
            return ModelReply(text=response.output_text, calls=tuple(calls), usage=usage)
        except (AttributeError, TypeError, ValueError):
            raise ProviderError("provider_malformed", usage=usage, calls=tuple(observed)) from None
