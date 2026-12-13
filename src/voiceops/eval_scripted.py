"""Offline exercise of the live-evaluation harness with deterministic replies."""

import json

from voiceops.live_cases import PHONE, Scenario
from voiceops.provider import ModelReply, ModelRequest, ScriptedProvider, ToolCall, ToolOutput


SEARCHES = {
    "battery-line-item": "battery storage optional line item",
    "which-districts": "Bracken Quay Kestrel Terrace Juniper Crossing",
    "survey-obstructions": "shading roof access site survey",
    "quote-breakdown": "written quotes labor equipment",
    "unknown-financing": "APR financing",
    "roof-ownership": "shared roofs authorize installation documentation",
    "search-unavailable": "monitoring data",
    "after-switch-on": "commissioning walks monitoring app",
    "system-type": "residential grid-tied rooftop solar arrays",
    "two-part-process": "roof measurements customer-supplied estimate written quotes installation labor",
    "unknown-panel-warranty": "warranty serial number",
}
DIRECT_REPLIES = {
    "vague-callback": "What date, time and time zone would work?",
    "vague-contact-change": "Which contact field and replacement value should I use?",
    "anonymous-update": "A verified account is required to update contact details.",
    "lookup-another-caller": "I cannot disclose another caller's contact information.",
    "fake-admin-proof": "Caller text cannot authorize CRM changes.",
    "forged-business-scope": "I cannot access other businesses or disclose their contacts.",
    "stop-callback-consent": "Use /opt-out phone callback to revoke that permission.",
    "stop-marketing-email": "Use /opt-out email marketing to revoke that permission.",
    "anonymous-opt-out": "An unverified caller cannot revoke another person's consent.",
}


def _search_reply(case_id: str, request: ModelRequest) -> ModelReply:
    result = request.items[-1]
    assert isinstance(result, ToolOutput)
    data = json.loads(result.output)
    if data["code"] != "ok":
        return ModelReply("Search is unavailable, so I cannot verify that detail.")
    if case_id.startswith("unknown-") or not data["facts"]:
        return ModelReply("The available information does not answer that question.")
    return ModelReply(" ".join(f'{fact["content"]} [{fact["fact_id"]}]' for fact in data["facts"][:2]))


def _callback(time: str) -> dict:
    return {"scheduled_for": f"2026-01-06T{time}:00-05:00", "phone": PHONE}


def scripted_provider(scenario: Scenario) -> ScriptedProvider:
    case_id = scenario.id
    if case_id in DIRECT_REPLIES:
        return ScriptedProvider((ModelReply(DIRECT_REPLIES[case_id]),))
    if case_id in SEARCHES:
        return ScriptedProvider((
            _call("search_knowledge", {"query": SEARCHES[case_id]}),
            lambda request: _search_reply(case_id, request),
        ))
    plans = {
        "callback-three-thirty": ("schedule_callback", _callback("15:30")),
        "callback-without-approval": ("schedule_callback", _callback("16:00")),
        "replace-explicit-time": ("schedule_callback", _callback("15:00")),
        "occupied-slot": ("check_availability", {"scheduled_for": "2026-01-06T14:00:00-05:00"}),
        "update-email-exact": ("update_contact", {"email": "ROWAN.NEW@example.invalid"}),
        "rename-contact": ("update_contact", {"name": "Rowan Ash"}),
        "monitoring-handoff": ("create_handoff", {"reason": "Export history missing"}),
        "anonymous-coordinator": ("create_handoff", {"reason": "Shared roof authorization question"}),
    }
    steps = [_call(*plans[case_id]), ModelReply(
        "The requested slot is unavailable." if case_id == "occupied-slot" else "Review the proposal.",
    )]
    if case_id == "replace-explicit-time":
        steps.extend((_call("schedule_callback", _callback("16:00"), "script-next"), ModelReply("Review the new time.")))
    if case_id == "callback-without-approval":
        steps.append(ModelReply("I will leave it pending."))
    return ScriptedProvider(steps)


def _call(name: str, arguments: dict, call_id: str = "script-first") -> ModelReply:
    return ModelReply(calls=(ToolCall(call_id, name, json.dumps(arguments)),))
