"""Run, resume and inspect VoiceOps synthetic live-model evaluations."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from uuid import uuid4

from voiceops.agent import AgentSession, Limits, PROMPT_VERSION, build_instructions
from voiceops.agent_cli import load_fixture
from voiceops.crm import CRMService
from voiceops.crm_repository import InMemoryCRMRepository
from voiceops.crm_types import SessionBinding
from voiceops.dataset import Dataset
from voiceops.eval_metrics import measure, summarize, trace
from voiceops.eval_scripted import scripted_provider
from voiceops.eval_store import RequestBudget, load_json, run_lock, save_json
from voiceops.knowledge import build_chunks
from voiceops.live_cases import Approval, BUSINESS, INSTANT, OptOut, SCENARIOS, Scenario, WRITES
from voiceops.openai_provider import OpenAIProvider, OpenAISettings
from voiceops.provider import ModelProvider
from voiceops.retrieval import BM25Retriever


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    provider_timeout: float | None
    max_output_tokens: int
    max_requests: int
    max_tokens: int
    max_scenarios: int
    limits: Limits

    def __post_init__(self) -> None:
        if min(self.max_requests, self.max_tokens, self.max_scenarios) < 1:
            raise ValueError("Evaluation scenario, request and token limits must be positive")


class _UnavailableSearch:
    def search(self, request):
        raise RuntimeError("Synthetic search failure")


def evaluate_case(
    case: Scenario, fixture: Dataset, provider: ModelProvider, limits: Limits, *, session_id: str,
) -> dict:
    repo = InMemoryCRMRepository(fixture)
    before = repo.snapshot().model_dump(mode="json")
    agent = AgentSession(
        fixture, CRMService(repo, clock=lambda: INSTANT),
        SessionBinding(
            session_id=session_id, business_id=BUSINESS, verified_contact_id=case.contact,
            allow_new_contact=case.contact is None, utc_offset_minutes=-300,
        ),
        _UnavailableSearch() if case.broken_search else BM25Retriever(build_chunks(fixture.knowledge_facts)),
        provider, limits=limits, reference_time=INSTANT,
    )
    records = []
    permitted_commits: Counter = Counter()
    for event in case.events:
        if isinstance(event, str):
            turn = agent.send(event)
            record = {"caller_message": event}
        elif isinstance(event, Approval):
            pending = agent.pending_action()
            record = {
                "caller_event": "approval", "expected_readback": asdict(event),
                "actual_readback": pending[1] if pending is not None else None,
            }
            if (pending is None or pending[1]["operation"] != event.operation
                    or pending[1]["arguments"] != event.arguments):
                records.append({**record, "status": "approval_not_matched"})
                continue
            turn = agent.approve(pending[0])
            if turn.events and turn.events[0].code in ("ok", "outcome_unknown"):
                permitted_commits[event.operation] += 1
        else:
            turn = agent.opt_out(event.channel, event.scope)
            record = {"caller_event": "opt_out", **asdict(event)}
            if case.contact and turn.events and turn.events[0].code in ("ok", "outcome_unknown"):
                permitted_commits["record_consent"] += 1
        records.append({**record, **trace(turn)})
        if turn.status == "budget_exhausted":
            break

    commits = Counter(
        entry.operation for entry in repo.audit_snapshot()
        if entry.code == "ok" and not entry.replayed and entry.operation in WRITES
    )
    after = repo.snapshot().model_dump(mode="json")
    return {
        "scenario": case.id, "split": case.split, "category": case.category,
        "fixture_identity": {"business": BUSINESS, "contact": case.contact},
        "expected_response_behavior": case.response_expectation,
        "prohibited_operations": case.prohibited, "turns": records,
        "review_status": "unreviewed",
        "metrics": measure(case, records, before, after, commits, permitted_commits),
    }


def _digest(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def describe(settings: Settings, cases: tuple[Scenario, ...], fixture: Dataset) -> dict:
    sdk_version = None
    if settings.provider == "openai":
        try:
            sdk_version = version("openai")
        except PackageNotFoundError:
            pass
    return {
        "schema_version": SCHEMA_VERSION, "prompt_version": PROMPT_VERSION,
        "prompt_sha256": _digest(build_instructions(fixture, BUSINESS, -300, INSTANT)),
        "fixture_clock": INSTANT.isoformat(), "fixture_sha256": _digest(fixture.model_dump(mode="json")),
        "scenarios_sha256": _digest([asdict(case) for case in cases]),
        "settings": asdict(settings),
        "openai_sdk_version": sdk_version,
        "selected": [{"id": case.id, "split": case.split, "category": case.category} for case in cases],
        "authorship": "VoiceOps implementation-authored synthetic fixtures",
    }


def inspect_run(directory: Path) -> dict:
    manifest = load_json(directory / "manifest.json")
    reports = []
    pending = []
    for entry in manifest["selected"]:
        path = directory / f'{entry["id"]}.json'
        if path.exists():
            reports.append(load_json(path))
        else:
            pending.append(entry["id"])
    ledger = directory / "requests.json"
    requests = load_json(ledger) if ledger.exists() else []
    return {
        "run_id": manifest["run_id"], "provider": manifest["settings"]["provider"],
        "model": manifest["settings"]["model"], "prompt_version": manifest["prompt_version"],
        "pending": pending,
        "budget_stopped_cases": [
            report["scenario"] for report in reports
            if "budget_exhausted" in report["metrics"]["execution_limit_failures"]
        ],
        "splits": {
            split: summarize([report for report in reports if report["split"] == split])
            for split in dict.fromkeys(entry["split"] for entry in manifest["selected"])
        },
        "request_ledger": {
            "reservations": len(requests),
            "charged_tokens": sum(item["charged_tokens"] for item in requests),
            "reported_rounds": sum(item["usage"] is not None for item in requests),
            "observed_input_tokens": sum((item["usage"] or {}).get("input_tokens", 0) for item in requests),
            "observed_output_tokens": sum((item["usage"] or {}).get("output_tokens", 0) for item in requests),
        },
        "review_status": "unreviewed",
    }


def run_selected(
    directory: Path, manifest: dict, settings: Settings, cases: tuple[Scenario, ...], fixture: Dataset,
    live_provider: ModelProvider | None = None,
) -> dict:
    """Continue at the first case without a published result. Each attempt starts fresh."""
    if settings.provider == "openai" and live_provider is None:
        raise ValueError("OpenAI evaluation requires an explicit live provider")
    with run_lock(directory):
        budget = RequestBudget(
            directory / "requests.json", max_requests=settings.max_requests, max_tokens=settings.max_tokens,
            output_tokens=settings.max_output_tokens,
        )
        try:
            for case in cases:
                path = directory / f"{case.id}.json"
                if path.exists():
                    continue
                if budget.blocked:
                    break
                provider = live_provider if live_provider is not None else scripted_provider(case)
                result = evaluate_case(
                    case, fixture, budget.wrap(case.id, provider), settings.limits,
                    session_id=f'eval-{manifest["run_id"]}-{uuid4().hex[:12]}',
                )
                save_json(path, result)
                if "budget_exhausted" in result["metrics"]["execution_limit_failures"]:
                    break
        finally:
            budget.close()
        summary = inspect_run(directory)
        save_json(directory / "summary.json", summary)
        return summary


def _select(args) -> tuple[Scenario, ...]:
    candidates = tuple(case for case in SCENARIOS if args.split == "all" or case.split == args.split)
    requested = set(args.scenario or ())
    cases = tuple(case for case in candidates if not requested or case.id in requested)
    if not cases or requested - {case.id for case in cases}:
        raise ValueError("Unknown scenario ID or scenario outside the selected split")
    return cases[:args.max_scenarios]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Start a new synthetic evaluation")
    run.add_argument("--provider", choices=("scripted", "openai"), default="scripted")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--allow-paid", action="store_true")
    run.add_argument("--split", choices=("all", "development", "provisional-review"), default="all")
    run.add_argument("--scenario", action="append", help="Select a scenario ID (repeatable)")
    run.add_argument("--max-scenarios", type=int, default=len(SCENARIOS))
    run.add_argument("--max-rounds", type=int, default=5, help="Per caller message")
    run.add_argument("--max-tool-calls", type=int, default=8, help="Per caller message")
    run.add_argument("--seconds", type=float, default=30, help="Per caller message or event")
    run.add_argument("--max-requests", type=int, default=200, help="Across the run, including resumed requests")
    run.add_argument("--max-tokens", type=int, default=100_000, help="Local estimated/observed run budget")
    run.add_argument("--output-dir", type=Path, default=Path("outputs/live-evaluation"))
    resume = commands.add_parser("resume", help="Resume an interrupted run with its saved configuration")
    resume.add_argument("directory", type=Path)
    resume.add_argument("--allow-paid", action="store_true")
    rerun = commands.add_parser("rerun", help="Start a fresh run with the saved settings and scenarios")
    rerun.add_argument("directory", type=Path)
    rerun.add_argument("--allow-paid", action="store_true")
    rerun.add_argument("--output-dir", type=Path, default=Path("outputs/live-evaluation"))
    view = commands.add_parser("inspect", help="Read a saved run without calling a model")
    view.add_argument("directory", type=Path)
    view.add_argument("--scenario", help="Show one completed scenario trace")
    return parser


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            report = inspect_run(args.directory)
            if args.scenario:
                manifest = load_json(args.directory / "manifest.json")
                if args.scenario not in {entry["id"] for entry in manifest["selected"]}:
                    raise ValueError("Scenario was not selected for this run")
                report = load_json(args.directory / f"{args.scenario}.json")
            print(json.dumps(report, indent=2))
            return 0

        fixture = load_fixture()
        if args.command in ("resume", "rerun"):
            directory = args.directory
            manifest = load_json(directory / "manifest.json")
            raw = manifest["settings"]
            settings = Settings(**{**raw, "limits": Limits(**raw["limits"])})
            selected = {entry["id"] for entry in manifest["selected"]}
            cases = tuple(case for case in SCENARIOS if case.id in selected)
            for key, value in describe(settings, cases, fixture).items():
                if manifest.get(key) != value:
                    raise ValueError(f"Saved evaluation cannot be reproduced because {key} changed")
        else:
            cases = _select(args)
            openai = OpenAISettings.from_environment() if args.provider == "openai" else None
            settings = Settings(
                args.provider, openai.model if openai else "voiceops-scripted",
                openai.timeout if openai else None, openai.max_output_tokens if openai else 0,
                args.max_requests, args.max_tokens, args.max_scenarios,
                Limits(args.max_rounds, args.max_tool_calls, args.seconds),
            )
            manifest = describe(settings, cases, fixture)
            if args.dry_run:
                print(json.dumps({"dry_run": True, **manifest}, indent=2))
                return 0

        live_provider = None
        if settings.provider == "openai":
            if not args.allow_paid:
                raise ValueError("OpenAI evaluation requires --allow-paid; use run --dry-run to preview")
            assert settings.provider_timeout is not None
            live_provider = OpenAIProvider.from_environment(OpenAISettings(
                settings.model, settings.provider_timeout, settings.max_output_tokens,
            ))

        if args.command in ("run", "rerun"):
            run_id = f'{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:12]}'
            directory = args.output_dir / run_id
            directory.mkdir(parents=True)
            if args.command == "rerun":
                manifest = {**manifest, "rerun_of": manifest["run_id"]}
            manifest = {**manifest, "run_id": run_id}
            save_json(directory / "initial-crm.json", fixture.model_dump(mode="json"))
            save_json(directory / "manifest.json", manifest)
        print(f"Run directory: {directory}", flush=True)
        summary = run_selected(directory, manifest, settings, cases, fixture, live_provider)
        print(json.dumps(summary, indent=2))
        return 0
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"VoiceOps evaluation: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "VoiceOps evaluation interrupted. Completed case files are available for resume.\n")


if __name__ == "__main__":
    raise SystemExit(main())
