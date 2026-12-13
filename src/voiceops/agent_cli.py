"""Interactive VoiceOps text agent with an offline default."""

import argparse
from datetime import datetime
from importlib.resources import as_file, files
from itertools import count
from pathlib import Path
from uuid import uuid4
import json

from voiceops.agent import AgentSession, Turn
from voiceops.crm import CRMService
from voiceops.crm_repository import InMemoryCRMRepository
from voiceops.crm_types import SessionBinding
from voiceops.dataset import Dataset, load_dataset
from voiceops.knowledge import build_chunks
from voiceops.provider import Message, ModelReply, ModelRequest, ToolCall, ToolOutput
from voiceops.retrieval import BM25Retriever


DEMO_INSTANT = datetime.fromisoformat("2026-01-06T15:00:00Z")
DEMO_SLOT = "2026-01-06T15:00:00-05:00"


def load_fixture(path: Path | None = None) -> Dataset:
    if path is not None:
        return load_dataset(path)
    with as_file(files("voiceops").joinpath("data", "rooftop_solar.json")) as fixture:
        return load_dataset(fixture)


class DemoProvider:
    """Repeatable keyword-driven demo over the same provider interface."""

    def __init__(self) -> None:
        self._ids = count(1)

    def _call(self, name: str, **arguments) -> ModelReply:
        return ModelReply(calls=(ToolCall(f"demo-{next(self._ids)}", name, json.dumps(arguments)),))

    def respond(self, request: ModelRequest) -> ModelReply:
        latest = request.items[-1]
        if isinstance(latest, ToolOutput):
            result = json.loads(latest.output)
            if "facts" in result:
                facts = result["facts"]
                if facts:
                    fact = facts[0]
                    return ModelReply(f'{fact["content"]} [{fact["fact_id"]}]')
                return ModelReply("I couldn't find evidence for that enquiry.")
            return ModelReply(f'Tool outcome: {result["code"]}.')
        assert isinstance(latest, Message)
        query = latest.text.casefold()
        if query == "demo callback":
            return self._call("schedule_callback", scheduled_for=DEMO_SLOT, phone="+12025550101")
        if query == "demo availability":
            return self._call("check_availability", scheduled_for=DEMO_SLOT)
        if query.startswith("search "):
            return self._call("search_knowledge", query=latest.text[7:], top_k=1)
        return ModelReply("Try ‘search battery storage’, ‘demo availability’, or ‘demo callback’.")


def _display(turn: Turn, show_tools: bool) -> None:
    # Keep terminal controls in model-generated text from changing the caller UI.
    visible = "".join(char if char.isprintable() or char == "\n" else " " for char in turn.text)
    print(f"VoiceOps> {visible}")
    if show_tools:
        for event in turn.events:
            print("Tool>", json.dumps({
                "name": event.name, "call_id": event.call_id, "code": event.code,
                "result": json.loads(event.output),
            }))
    metrics = f"{turn.elapsed_seconds * 1000:.1f} ms"
    if turn.usage:
        metrics += (
            f" | {sum(u.input_tokens for u in turn.usage)} input tokens"
            f" | {sum(u.output_tokens for u in turn.usage)} output tokens"
        )
    print(f"Turn> {turn.status} | {metrics}")


def _interact(agent: AgentSession, show_tools: bool) -> None:
    print("Commands: /approve ID, /cancel, /opt-out CHANNEL SCOPE, /exit")
    while True:
        line = input("You> ").strip()
        if not line:
            continue
        fields = line.split()
        match fields:
            case ["/exit" | "/quit"]:
                return
            case ["/approve", action_id]:
                _display(agent.approve(action_id), show_tools)
            case ["/cancel"]:
                agent.cancel()
                print("Pending action cleared.")
            case ["/opt-out", channel, scope]:
                _display(agent.opt_out(channel, scope), show_tools)
            case [command, *_] if command.startswith("/"):
                print("Unknown command or invalid command arguments.")
            case _:
                _display(agent.send(line), show_tools)
        pending = agent.pending_action()
        if pending:
            action_id, readback = pending
            print("Approval required>", json.dumps(readback, sort_keys=True))
            print(f"Caller command> /approve {action_id}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an interactive VoiceOps text agent.")
    parser.add_argument("--provider", choices=("scripted", "openai"), default="scripted")
    parser.add_argument("--dataset", type=Path, help="Use a synthetic fixture snapshot")
    parser.add_argument("--business", help="Business ID (defaults to the first fixture business)")
    identity = parser.add_mutually_exclusive_group()
    identity.add_argument("--test-contact", help="Verified fixture contact ID")
    identity.add_argument("--anonymous", action="store_true", help="Use an unverified fixture session")
    parser.add_argument("--utc-offset", type=int, default=-300, help="Trusted fixture offset in minutes")
    parser.add_argument("--show-tools", action="store_true")
    args = parser.parse_args()
    try:
        dataset = load_fixture(args.dataset)
        business_id = args.business or dataset.businesses[0].id
        contact_id = args.test_contact
        if not args.anonymous and contact_id is None:
            contact_id = next((c.id for c in dataset.contacts if c.business_id == business_id), None)
        repo = InMemoryCRMRepository(dataset)
        if args.provider == "openai":
            from voiceops.openai_provider import OpenAIProvider

            provider = OpenAIProvider.from_environment()
            service = CRMService(repo)
        else:
            provider = DemoProvider()
            service = CRMService(repo, clock=lambda: DEMO_INSTANT)
        agent = AgentSession(
            dataset, service, SessionBinding(
                session_id=uuid4().hex, business_id=business_id, verified_contact_id=contact_id,
                allow_new_contact=contact_id is None, utc_offset_minutes=args.utc_offset,
            ),
            BM25Retriever(build_chunks(dataset.knowledge_facts)), provider,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"VoiceOps setup failed: {error}\n")
    print(f"Trusted test identity (fixture only): {business_id} / {contact_id or 'unverified'}")
    if args.provider == "scripted":
        print(f"Offline scripted demo clock: {DEMO_INSTANT.isoformat()}")
        print("Try 'search battery storage', 'demo availability', or 'demo callback'.")
    try:
        _interact(agent, args.show_tools)
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
