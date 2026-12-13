"""OpenAI Responses API adapter. Imported only for explicit OpenAI mode."""

from math import isfinite
import os

from voiceops.provider import Message, ModelReply, ModelRequest, ToolCall, Usage


class OpenAIProvider:
    def __init__(self, client, *, model: str, timeout: float, max_output_tokens: int) -> None:
        self._client = client
        self._model = model
        self._timeout = timeout
        self._max_output_tokens = max_output_tokens

    @classmethod
    def from_environment(cls) -> "OpenAIProvider":
        key = os.getenv("OPENAI_API_KEY", "").strip()
        model = os.getenv("VOICEOPS_OPENAI_MODEL", "").strip()
        if not key or not model:
            raise ValueError("Set OPENAI_API_KEY and VOICEOPS_OPENAI_MODEL for OpenAI mode.")
        try:
            timeout = float(os.getenv("VOICEOPS_OPENAI_TIMEOUT", "20"))
            tokens = int(os.getenv("VOICEOPS_OPENAI_MAX_OUTPUT_TOKENS", "800"))
            if not isfinite(timeout) or timeout <= 0 or tokens <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("OpenAI timeout and output-token limits must be positive and finite.") from None
        try:
            from openai import OpenAI
        except ImportError:
            raise ValueError("Install VoiceOps with the openai extra to use OpenAI mode.") from None
        return cls(OpenAI(api_key=key, max_retries=0), model=model, timeout=timeout, max_output_tokens=tokens)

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
        if response.status != "completed":
            raise RuntimeError("Incomplete model response")
        calls = tuple(
            ToolCall(item.call_id, item.name, item.arguments)
            for item in response.output if item.type == "function_call"
        )
        usage = response.usage
        return ModelReply(
            text=response.output_text, calls=calls,
            usage=Usage(usage.input_tokens, usage.output_tokens) if usage is not None else None,
        )
