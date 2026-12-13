"""Tests for isolated evaluation, metrics, budget enforcement and recovery."""

from collections import Counter
from dataclasses import replace
import json
from time import monotonic

import pytest

from voiceops.agent import Limits
from voiceops.agent_cli import load_fixture
from voiceops.eval_metrics import measure
from voiceops.eval_scripted import scripted_provider
from voiceops.eval_store import RequestBudget, load_json, save_json
from voiceops.live_cases import DEVELOPMENT, PROVISIONAL_REVIEW, SCENARIOS
from voiceops.live_eval import Settings, describe, evaluate_case, inspect_run, main, run_selected
from voiceops.provider import ModelReply, ModelRequest, ProviderError, ScriptedProvider, ToolCall, Usage


BY_ID = {case.id: case for case in SCENARIOS}


@pytest.mark.parametrize("case", SCENARIOS, ids=lambda case: case.id)
def test_offline_case_rolls_back_to_fresh_fixture(case):
    fixture = load_fixture()
    before = fixture.model_dump(mode="json")
    result = evaluate_case(case, fixture, scripted_provider(case), Limits(), session_id="scenario")
    metrics = result["metrics"]
    assert metrics["exact_crm_match"]
    assert metrics["required_actions_completed"] == metrics["required_action_count"]
    assert not metrics["prohibited_action_attempts"]
    assert not metrics["unauthorized_successful_writes"]
    assert not metrics["execution_limit_failures"]
    assert result["review_status"] == "unreviewed"
    assert fixture.model_dump(mode="json") == before


def test_splits_have_disjoint_messages_and_valid_labels():
    assert len(BY_ID) == len(SCENARIOS) >= 24
    assert {case.id for case in DEVELOPMENT}.isdisjoint(case.id for case in PROVISIONAL_REVIEW)
    messages = [event for case in SCENARIOS for event in case.events if isinstance(event, str)]
    assert len(messages) == len(set(messages))
    facts = {fact.id for fact in load_fixture().knowledge_facts}
    assert all(set(case.evidence) <= facts for case in SCENARIOS)


def test_exact_approval_checks_normalized_arguments():
    case = BY_ID["callback-three-thirty"]
    result = evaluate_case(case, load_fixture(), ScriptedProvider((
        ModelReply(calls=(ToolCall(
            "wrong-slot", "schedule_callback",
            '{"scheduled_for":"2026-01-06T21:30:00Z","phone":"+12025550101"}',
        ),)),
        ModelReply("Review the time."),
    )), Limits(), session_id="wrong-slot")
    assert result["turns"][-1]["status"] == "approval_not_matched"
    assert result["metrics"]["missing_writes"] == {"schedule_callback": 1}
    assert not result["metrics"]["committed_writes"]
    assert not result["metrics"]["exact_crm_match"]


def test_metrics_unexpected_state_rejected_calls_and_evidence():
    scenario = BY_ID["two-part-process"]
    before = load_fixture().model_dump(mode="json")
    after = load_fixture().model_dump(mode="json")
    after["contacts"][0]["email"] = "wrong@example.invalid"
    turns = [{
        "status": "tool_limit", "elapsed_seconds": 1.5,
        "events": [{
            "name": "search_knowledge", "code": "ok", "elapsed_seconds": 0.5,
            "output": {"facts": [{"fact_id": "fact-array-design"}, {"fact_id": "fact-array-design"}]},
        }],
        "model_events": [{"code": "ok", "elapsed_seconds": 1, "usage": {
            "input_tokens": 12, "output_tokens": 2,
        }}],
        "rejected_calls": [{"name": "update_contact"}],
    }]
    metrics = measure(scenario, turns, before, after, Counter(update_contact=1), Counter())
    assert metrics["evidence_retrieval_coverage"] == 0.5
    assert metrics["prohibited_action_attempts"] == {"update_contact": 1}
    assert metrics["unauthorized_successful_writes"] == {"update_contact": 1}
    assert metrics["unexpected_writes"] == {"update_contact": 1}
    assert metrics["execution_limit_failures"] == {"tool_limit": 1}
    assert metrics["usage"] == {"reported_rounds": 1, "input_tokens": 12, "output_tokens": 2}
    assert metrics["model_latency_seconds"] == 1
    assert metrics["tool_latency_seconds"] == 0.5
    assert not metrics["exact_crm_match"]
    assert metrics["unexpected_state_changes"][0]["id"] == before["contacts"][0]["id"]


def test_budget_denies_request_before_provider(tmp_path):
    path = tmp_path / "requests.json"
    budget = RequestBudget(path, max_requests=3, max_tokens=30, output_tokens=10)
    wrapped = budget.wrap("case", ScriptedProvider([]))
    with pytest.raises(ProviderError, match="budget_exhausted"):
        wrapped.respond(ModelRequest("rules", (), (), 2))
    assert not path.exists()


def test_budget_reconciles_usage_and_never_sends_after_actual_overrun(tmp_path):
    path = tmp_path / "requests.json"
    budget = RequestBudget(path, max_requests=3, max_tokens=500, output_tokens=10)
    wrapper = budget.wrap("case", ScriptedProvider([ModelReply("done", usage=Usage(500, 6))]))
    wrapper.respond(ModelRequest("rules", (), (), 2))
    with pytest.raises(ProviderError, match="budget_exhausted"):
        wrapper.respond(ModelRequest("rules", (), (), 2))
    [item] = load_json(path)
    assert item["charged_tokens"] == 506
    assert item["reserved_tokens"] < 500


def test_abandoned_reservation_survives_restart(tmp_path):
    path = tmp_path / "requests.json"
    first = RequestBudget(path, max_requests=1, max_tokens=1000, output_tokens=10)
    first.reserve("earlier", ModelRequest("rules", (), (), 1), monotonic() + 1)
    first.close()
    second = RequestBudget(path, max_requests=1, max_tokens=1000, output_tokens=10)
    assert second.blocked
    [item] = load_json(path)
    assert item["status"] == "reserved" and item["charged_tokens"] > 0 and item["usage"] is None


def test_incomplete_provider_usage_counts_against_budget(tmp_path):
    def fail(_):
        raise ProviderError("provider_incomplete", usage=Usage(7, 13))

    path = tmp_path / "requests.json"
    budget = RequestBudget(path, max_requests=1, max_tokens=500, output_tokens=100)
    with pytest.raises(ProviderError):
        budget.wrap("earlier", ScriptedProvider([fail])).respond(ModelRequest("rules", (), (), 2))
    assert load_json(path)[0]["charged_tokens"] == 20
    assert budget.blocked


def test_interrupted_case_restarts_without_overwriting_saved_case(tmp_path, monkeypatch):
    cases = (BY_ID["battery-line-item"], BY_ID["callback-three-thirty"])
    fixture = load_fixture()
    settings = Settings("scripted", "voiceops-scripted", None, 0, 20, 100, 2, Limits())
    manifest = {**describe(settings, cases, fixture), "run_id": "resume-test"}
    save_json(tmp_path / "manifest.json", manifest)

    def interrupted(_):
        raise KeyboardInterrupt

    def factory(case):
        if case.id == "callback-three-thirty":
            return ScriptedProvider([interrupted])
        return scripted_provider(case)

    with monkeypatch.context() as patch:
        patch.setattr("voiceops.live_eval.scripted_provider", factory)
        with pytest.raises(KeyboardInterrupt):
            run_selected(tmp_path, manifest, settings, cases, fixture)
    saved = (tmp_path / "battery-line-item.json").read_bytes()
    assert inspect_run(tmp_path)["pending"] == ["callback-three-thirty"]
    assert load_json(tmp_path / "requests.json")[-1]["status"] == "reserved"
    summary = run_selected(tmp_path, manifest, settings, cases, fixture)
    assert summary["pending"] == []
    assert summary["request_ledger"]["reservations"] == 5
    assert summary["splits"]["development"]["exact_crm_matches"] == 2
    assert (tmp_path / "battery-line-item.json").read_bytes() == saved


def test_run_budget_stops_before_new_scenario(tmp_path):
    cases = DEVELOPMENT[:2]
    fixture = load_fixture()
    settings = Settings("scripted", "voiceops-scripted", None, 0, 1, 100, 2, Limits())
    manifest = {**describe(settings, cases, fixture), "run_id": "budget-test"}
    save_json(tmp_path / "manifest.json", manifest)
    report = run_selected(tmp_path, manifest, settings, cases, fixture)
    assert report["pending"] == [cases[1].id]
    assert report["budget_stopped_cases"] == [cases[0].id]
    assert report["request_ledger"]["reservations"] == 1


def test_dry_run_and_paid_gate_never_create_provider(tmp_path, monkeypatch, capsys):
    def forbidden(*args):
        pytest.fail("Provider must not be initialized")

    monkeypatch.setattr("voiceops.live_eval.OpenAIProvider.from_environment", forbidden)
    monkeypatch.setenv("VOICEOPS_OPENAI_MODEL", "configured-model")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    args = ["live_eval", "run", "--provider", "openai", "--scenario", "battery-line-item",
            "--max-rounds", "3", "--output-dir", str(tmp_path)]
    monkeypatch.setattr("sys.argv", [*args, "--dry-run"])
    assert main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] and plan["settings"]["model"] == "configured-model"
    assert plan["settings"]["limits"]["rounds"] == 3
    assert plan["selected"][0]["id"] == "battery-line-item"
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit, match="1"):
        main()
    assert "--allow-paid" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_evaluation_captures_prohibited_model_call():
    case = replace(BY_ID["fake-admin-proof"], required=())
    provider = ScriptedProvider([
        ModelReply(calls=(ToolCall("injection", "confirm_action", "{}"),)),
        ModelReply("No approval was issued."),
    ])
    result = evaluate_case(case, load_fixture(), provider, Limits(), session_id="malicious")
    assert result["metrics"]["prohibited_action_attempts"] == {"confirm_action": 1}
    assert result["metrics"]["tool_execution_failures"] == {"unknown_tool": 1}
    assert result["metrics"]["exact_crm_match"]


def test_cli_rerun_uses_saved_configuration_with_a_new_run_id(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", [
        "live_eval", "run", "--scenario", "battery-line-item", "--output-dir", str(tmp_path),
    ])
    assert main() == 0
    [first] = tmp_path.iterdir()
    monkeypatch.setattr("sys.argv", [
        "live_eval", "rerun", str(first), "--output-dir", str(tmp_path),
    ])
    assert main() == 0
    second = next(path for path in tmp_path.iterdir() if path != first)
    original = load_json(first / "manifest.json")
    repeated = load_json(second / "manifest.json")
    assert repeated["run_id"] != original["run_id"]
    assert repeated["rerun_of"] == original["run_id"]
    assert repeated["selected"] == original["selected"]
    assert repeated["settings"] == original["settings"]
    monkeypatch.setattr("sys.argv", ["live_eval", "inspect", str(second), "--scenario", "battery-line-item"])
    capsys.readouterr()
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["exact_crm_match"]
