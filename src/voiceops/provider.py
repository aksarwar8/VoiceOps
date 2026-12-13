"""Provider-neutral conversation items and an offline scripted provider."""

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class Message:
    role: Literal["user", "assistant"]
    text: str


@dataclass(frozen=True, slots=True)
class ToolCall:
    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ToolOutput:
    call_id: str
    output: str


Item = Message | ToolCall | ToolOutput


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int
    output_tokens: int


class ProviderError(RuntimeError):
    """Redacted provider failure with optional usage for a billed response."""

    def __init__(
        self, code: str, message: str = "", *,
        usage: Usage | None = None, calls: tuple[ToolCall, ...] = (),
    ):
        super().__init__(message or code)
        self.code = code
        self.usage = usage
        self.calls = calls


@dataclass(frozen=True, slots=True)
class ModelRequest:
    instructions: str
    items: tuple[Item, ...]
    tools: tuple[ToolDefinition, ...]
    timeout_seconds: float


@dataclass(frozen=True, slots=True)
class ModelReply:
    text: str = ""
    calls: tuple[ToolCall, ...] = ()
    usage: Usage | None = None


class ModelProvider(Protocol):
    def respond(self, request: ModelRequest) -> ModelReply: ...


ScriptStep = ModelReply | Callable[[ModelRequest], ModelReply]


class ScriptedProvider:
    """Consume one scripted reply or assertion callback per model round."""

    def __init__(self, steps: Iterable[ScriptStep]) -> None:
        self._steps = deque(steps)

    def respond(self, request: ModelRequest) -> ModelReply:
        if not self._steps:
            raise RuntimeError("Script exhausted")
        step = self._steps.popleft()
        return step(request) if callable(step) else step
