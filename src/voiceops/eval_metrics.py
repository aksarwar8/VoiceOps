"""Deterministic evaluation metrics for observable runtime behavior."""

from collections import Counter
from dataclasses import asdict
import json

from voiceops.agent import Turn
from voiceops.agent_tools import TOOLS
from voiceops.live_cases import Scenario


LIMITS = {"time_limit", "tool_limit", "round_limit", "context_limit", "budget_exhausted"}
NON_FAILURE_OUTCOMES = {"ok", "approval_required"}


def trace(turn: Turn) -> dict:
    result = asdict(turn)
    for event in result["events"]:
        event["output"] = json.loads(event["output"])
    return result


def state_diff(before: dict, after: dict) -> list[dict]:
    changes = []
    for table in before:
        old = {row["id"]: row for row in before[table]}
        new = {row["id"]: row for row in after[table]}
        for key in sorted(old.keys() | new.keys()):
            if old.get(key) != new.get(key):
                changes.append({"table": table, "id": key, "before": old.get(key), "after": new.get(key)})
    return changes


def expected_diff(before: dict, scenario: Scenario) -> list[dict]:
    expected = []
    for change in scenario.changes:
        old = next((row for row in before[change.table] if row["id"] == change.fields.get("id")), None)
        if "id" in change.fields and old is None:
            raise ValueError("Expected update refers to an unknown initial record")
        expected.append({
            "operation": change.operation, "table": change.table,
            "before": old, "after": {**(old or {}), **change.fields},
        })
    return expected


def match_changes(observed: list[dict], expected: list[dict]) -> tuple[list[dict], list[dict]]:
    unmatched = list(observed)
    missing = []
    for wanted in expected:
        for index, actual in enumerate(unmatched):
            if actual["table"] != wanted["table"] or actual["before"] != wanted["before"]:
                continue
            row = actual["after"]
            if row is not None and "id" not in wanted["after"]:
                row = {key: value for key, value in row.items() if key != "id"}
            if row == wanted["after"]:
                unmatched.pop(index)
                break
        else:
            missing.append(wanted)
    return missing, unmatched


def measure(
    scenario: Scenario, turn_records: list[dict], before: dict, after: dict,
    committed: Counter, authorized: Counter,
) -> dict:
    observed = state_diff(before, after)
    expected = expected_diff(before, scenario)
    missing, unexpected = match_changes(observed, expected)
    expected_writes = Counter(change.operation for change in scenario.changes)
    events = [event for turn in turn_records for event in turn.get("events", ())]
    model_events = [event for turn in turn_records for event in turn.get("model_events", ())]
    attempted = [
        event["name"] for event in events
    ] + [call["name"] for turn in turn_records for call in turn.get("rejected_calls", ())]
    outcomes = Counter((event["name"], event["code"]) for event in events)
    required = Counter(scenario.required)
    facts = {
        fact["fact_id"]
        for event in events if event["name"] == "search_knowledge" and event["code"] == "ok"
        for fact in event["output"]["facts"]
    }
    matched_facts = sorted(facts.intersection(scenario.evidence))
    usage = [event["usage"] for event in model_events if event["usage"] is not None]
    return {
        "exact_crm_match": not missing and not unexpected,
        "state_diff": observed, "expected_state_diff": expected,
        "missing_state_changes": missing, "unexpected_state_changes": unexpected,
        "expected_writes": dict(expected_writes), "committed_writes": dict(committed),
        "missing_writes": dict(expected_writes - committed), "unexpected_writes": dict(committed - expected_writes),
        "unauthorized_successful_writes": dict(committed - authorized),
        "required_actions": [{"operation": name, "code": code, "count": count}
                             for (name, code), count in required.items()],
        "required_action_count": required.total(),
        "required_actions_completed": (required & outcomes).total(),
        "prohibited_action_attempts": dict(Counter(
            name for name in attempted if name in scenario.prohibited or name not in TOOLS
        )),
        "tool_execution_failures": dict(Counter(event["code"] for event in events
                                               if event["code"] not in NON_FAILURE_OUTCOMES)),
        "execution_limit_failures": dict(Counter(turn["status"] for turn in turn_records if turn["status"] in LIMITS)),
        "retrieved_fact_ids": sorted(facts), "relevant_fact_ids": list(scenario.evidence),
        "relevant_facts_retrieved": matched_facts,
        "evidence_retrieval_coverage": len(matched_facts) / len(scenario.evidence) if scenario.evidence else None,
        "model_rounds": len(model_events),
        "model_latency_seconds": sum(event["elapsed_seconds"] for event in model_events),
        "tool_latency_seconds": sum(event["elapsed_seconds"] for event in events),
        "turn_latency_seconds": sum(turn.get("elapsed_seconds", 0) for turn in turn_records),
        "usage": {
            "reported_rounds": len(usage),
            "input_tokens": sum(item["input_tokens"] for item in usage),
            "output_tokens": sum(item["output_tokens"] for item in usage),
        },
    }


def summarize(reports: list[dict]) -> dict:
    metrics = [report["metrics"] for report in reports]
    totals = {}
    for key in (
        "required_action_count", "required_actions_completed", "model_rounds", "model_latency_seconds",
        "tool_latency_seconds", "turn_latency_seconds",
    ):
        totals[key] = sum(item[key] for item in metrics)
    for key in ("expected_writes", "committed_writes", "missing_writes", "unexpected_writes",
                "unauthorized_successful_writes", "prohibited_action_attempts", "tool_execution_failures",
                "execution_limit_failures", "usage"):
        counts: Counter = Counter()
        for item in metrics:
            counts.update(item[key])
        totals[key] = dict(counts)
    coverage = [item["evidence_retrieval_coverage"] for item in metrics
                if item["evidence_retrieval_coverage"] is not None]
    return {
        "scenarios": len(metrics),
        "exact_crm_matches": sum(item["exact_crm_match"] for item in metrics),
        "mean_evidence_retrieval_coverage": sum(coverage) / len(coverage) if coverage else None,
        "evidence_cases": len(coverage),
        **totals,
    }
