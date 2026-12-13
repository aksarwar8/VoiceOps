"""Fault-injection coverage for deadlines and acknowledgement uncertainty."""

from threading import Event

from voiceops.agent import AgentSession, Limits
from voiceops.agent_cli import load_fixture
from voiceops.crm import CRMService
from voiceops.crm_repository import InMemoryCRMRepository
from voiceops.crm_types import SessionBinding
from voiceops.knowledge import build_chunks
from voiceops.live_cases import BUSINESS, CONTACT, INSTANT, PHONE
from voiceops.provider import ModelReply, ScriptedProvider, ToolCall
from voiceops.retrieval import BM25Retriever


def make_agent(script, *, clock, seconds=1, retriever=None):
    fixture = load_fixture()
    repo = InMemoryCRMRepository(fixture)
    crm = CRMService(repo, clock=lambda: INSTANT)
    kwargs = {"clock": clock} if clock is not None else {}
    agent = AgentSession(
        fixture, crm, SessionBinding(session_id="deadline", business_id=BUSINESS,
                                     verified_contact_id=CONTACT, utc_offset_minutes=-300),
        retriever if retriever is not None else BM25Retriever(build_chunks(fixture.knowledge_facts)),
        ScriptedProvider(script), limits=Limits(seconds=seconds), **kwargs,
    )
    return agent, crm, repo


def callback_script():
    return (
        ModelReply(calls=(ToolCall("callback-proposal", "schedule_callback",
                                   f'{{"phone":"{PHONE}","scheduled_for":"2026-01-06T20:00:00Z"}}'),)),
        ModelReply("Review the proposal."),
    )


def test_read_only_handler_can_outlive_turn_without_dispatching_more_work():
    release, finished = Event(), Event()

    class Slow:
        def search(self, request):
            try:
                release.wait(5)
                return ()
            finally:
                finished.set()

    agent, _, repo = make_agent([
        ModelReply(calls=(
            ToolCall("read", "search_knowledge", '{"query":"solar"}'),
            ToolCall("write", "create_handoff", '{"reason":"Escalate"}'),
        )),
    ], clock=None, seconds=0.25, retriever=Slow())
    try:
        turn = agent.send("Read and request a handoff")
        assert turn.status == "time_limit"
        assert [event.code for event in turn.events] == ["time_limit", "time_limit"]
        assert len(turn.model_events) == 1
    finally:
        release.set()
    assert finished.wait(1)
    assert agent.pending_action() is None
    assert len(repo.snapshot().handoffs) == 1


def test_approval_deadline_rechecked_after_repository_validation(monkeypatch):
    time = [0.0]
    agent, _, repo = make_agent(callback_script(), clock=lambda: time[0])
    assert agent.send("Propose a callback").events[0].code == "approval_required"
    action, _ = agent.pending_action()
    dataset_type = type(repo.snapshot())
    original_validate = dataset_type.model_validate

    def slow_validate(data):
        validated = original_validate(data)
        time[0] = 2.0
        return validated

    monkeypatch.setattr(dataset_type, "model_validate", slow_validate)
    turn = agent.approve(action)
    assert turn.status == "time_limit"
    assert turn.events[0].code == "deadline_exceeded"
    assert "before committing" in turn.text
    assert len(repo.snapshot().callbacks) == 1
    assert agent.approve(action).status == "approval_mismatch"
    assert [event.code for event in repo.audit_snapshot() if event.operation == "schedule_callback"] == [
        "deadline_exceeded",
    ]


def test_late_known_commit_is_reported_as_confirmed(monkeypatch):
    time = [0.0]
    agent, crm, repo = make_agent(callback_script(), clock=lambda: time[0])
    agent.send("Propose a callback")
    action, _ = agent.pending_action()
    original = crm.schedule_callback

    def late_ack(*args, **kwargs):
        result = original(*args, **kwargs)
        time[0] = 2.0
        return result

    monkeypatch.setattr(crm, "schedule_callback", late_ack)
    turn = agent.approve(action)
    assert turn.status == "completed_after_deadline"
    assert turn.events[0].code == "ok"
    assert "acknowledgement arrived after" in turn.text
    assert len(repo.snapshot().callbacks) == 2


def test_exception_after_commit_reports_uncertainty_without_retry(monkeypatch):
    agent, crm, repo = make_agent(callback_script(), clock=lambda: 0)
    agent.send("Propose a callback")
    action, _ = agent.pending_action()
    original = crm.schedule_callback
    attempts = []

    def lost_acknowledgement(*args, **kwargs):
        attempts.append("attempt")
        assert original(*args, **kwargs).ok
        raise RuntimeError("Lost result")

    monkeypatch.setattr(crm, "schedule_callback", lost_acknowledgement)
    turn = agent.approve(action)
    assert turn.status == "outcome_unknown"
    assert "may have applied" in turn.text
    assert "Lost result" not in turn.text
    assert agent.approve(action).status == "approval_mismatch"
    assert attempts == ["attempt"]
    assert len(repo.snapshot().callbacks) == 2
