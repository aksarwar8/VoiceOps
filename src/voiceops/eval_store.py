"""Atomic local evaluation artifacts and durable request reservations."""

from contextlib import contextmanager
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic

from voiceops.provider import ModelProvider, ModelRequest, ProviderError, Usage


def save_json(path: Path, value) -> None:
    """Publish one complete JSON file, preserving the prior version if interrupted."""
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
            temp = Path(stream.name)
            json.dump(value, stream, ensure_ascii=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def run_lock(directory: Path):
    """Prevent concurrent resume writers. The OS releases the lock on process exit."""
    with (directory / ".lock").open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class RequestBudget:
    """Reserve requests and estimated tokens before network dispatch."""

    def __init__(self, path: Path, *, max_requests: int, max_tokens: int, output_tokens: int):
        self.path = path
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.output_tokens = output_tokens
        self._requests = load_json(path) if path.exists() else []
        self._lock = Lock()
        self._closed = False

    def close(self) -> None:
        with self._lock:
            self._closed = True

    @property
    def blocked(self) -> bool:
        with self._lock:
            return len(self._requests) >= self.max_requests or sum(
                item["charged_tokens"] for item in self._requests
            ) >= self.max_tokens

    def reserve(self, scenario: str, request: ModelRequest, deadline: float) -> int:
        estimate = 0
        if self.output_tokens:
            # UTF-8 bytes of the local request representation plus framing allowance and
            # the provider output cap. Billing tokenization can differ from this estimate.
            estimate = len(json.dumps({
                "instructions": request.instructions,
                "items": [asdict(item) for item in request.items],
                "tools": [asdict(tool) for tool in request.tools],
            }, ensure_ascii=False).encode("utf-8")) + 256 + self.output_tokens
        with self._lock:
            if self._closed or monotonic() >= deadline:
                raise ProviderError("time_limit")
            if len(self._requests) >= self.max_requests or estimate + sum(
                item["charged_tokens"] for item in self._requests
            ) > self.max_tokens:
                raise ProviderError("budget_exhausted")
            index = len(self._requests)
            self._requests.append({
                "request": index + 1, "scenario": scenario, "charged_tokens": estimate,
                "reserved_tokens": estimate, "usage": None, "status": "reserved",
            })
            save_json(self.path, self._requests)
            return index

    def settle(self, index: int, status: str, usage: Usage | None) -> None:
        with self._lock:
            if self._closed:
                return
            item = self._requests[index]
            item["status"] = status
            if usage is not None:
                item["usage"] = asdict(usage)
                item["charged_tokens"] = usage.input_tokens + usage.output_tokens
            save_json(self.path, self._requests)

    def wrap(self, scenario: str, provider: ModelProvider) -> ModelProvider:
        return _MeteredProvider(self, scenario, provider)


class _MeteredProvider:
    def __init__(self, budget: RequestBudget, scenario: str, provider: ModelProvider):
        self.budget = budget
        self.scenario = scenario
        self.provider = provider

    def respond(self, request: ModelRequest):
        deadline = monotonic() + request.timeout_seconds
        index = self.budget.reserve(self.scenario, request, deadline)
        remaining = deadline - monotonic()
        if remaining <= 0:
            self.budget.settle(index, "not_sent", Usage(0, 0))
            raise ProviderError("time_limit")
        try:
            reply = self.provider.respond(replace(request, timeout_seconds=remaining))
        except ProviderError as error:
            self.budget.settle(index, error.code, error.usage)
            raise
        except Exception:
            self.budget.settle(index, "provider_error", None)
            raise
        self.budget.settle(index, "ok", reply.usage)
        return reply
