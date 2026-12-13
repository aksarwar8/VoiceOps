"""Model-facing tool allowlist and trusted dispatch."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated
from uuid import uuid4

from pydantic import Field, ValidationError

from voiceops.crm import CRMService, TrustedCRM
from voiceops.crm_types import (
    AvailabilityRequest, CRMModel, CreateContactRequest, CreateHandoffRequest,
    FindContactRequest, RecordConsentRequest, Result, ScheduleCallbackRequest,
    SessionContext, UpdateContactRequest, WriteCredentials, WriteRequest,
)
from voiceops.dataset import _unique_object
from voiceops.models import ConsentDecision, FactCategory, Text
from voiceops.provider import ToolCall, ToolDefinition
from voiceops.retrieval import Retriever, SearchRequest


class KnowledgeArgs(CRMModel):
    query: Annotated[Text, Field(max_length=1000)]
    category: FactCategory | None = None
    top_k: Annotated[int, Field(strict=True, ge=1, le=5)] = 3


class ToolError(ValueError):
    pass


@dataclass(frozen=True)
class ToolSpec:
    request: type[CRMModel]
    description: str
    write: bool = False


TOOLS = {
    "search_knowledge": ToolSpec(KnowledgeArgs, "Find business facts and stable fact IDs for answering an enquiry."),
    "find_contact": ToolSpec(FindContactRequest, "Look up the verified caller. Optional identifiers filter the match."),
    "check_availability": ToolSpec(AvailabilityRequest, "Check a 30-minute slot at a timezone-aware instant."),
    "create_contact": ToolSpec(CreateContactRequest, "Propose a new contact with an email or phone.", True),
    "update_contact": ToolSpec(UpdateContactRequest, "Propose changes to the verified caller's contact. Omit unchanged fields.", True),
    "schedule_callback": ToolSpec(ScheduleCallbackRequest, "Propose a callback with the caller's current phone and a timezone-aware time.", True),
    "create_handoff": ToolSpec(CreateHandoffRequest, "Propose staff follow-up with a reason.", True),
    "record_consent": ToolSpec(RecordConsentRequest, "Propose a consent decision for a channel and scope.", True),
}


@dataclass(frozen=True)
class PendingAction:
    id: str
    operation: str
    request: WriteRequest
    fingerprint: str
    destination: str | None

    def readback(self) -> dict:
        return {
            "operation": self.operation,
            "arguments": self.request.model_dump(mode="json", exclude_unset=True),
            **({"consent_destination": self.destination} if self.destination else {}),
        }


class ToolRegistry:
    def __init__(self, crm: CRMService, trusted: TrustedCRM, session: SessionContext, retriever: Retriever):
        self._crm = crm
        self._trusted = trusted
        self._session = session
        self._retriever = retriever

    def definitions(self) -> tuple[ToolDefinition, ...]:
        definitions = []
        for name, spec in TOOLS.items():
            schema = spec.request.model_json_schema()
            schema["properties"].pop("contact_id", None)
            required = schema.get("required", [])
            if "contact_id" in required:
                required.remove("contact_id")
            definitions.append(ToolDefinition(name, spec.description, schema))
        return tuple(definitions)

    def parse(self, call: ToolCall) -> tuple[ToolSpec, CRMModel]:
        spec = TOOLS.get(call.name)
        if spec is None:
            raise ToolError("unknown_tool")
        try:
            values = json.loads(call.arguments, object_pairs_hook=_unique_object)
            if not isinstance(values, dict) or "contact_id" in values:
                raise ValueError("Invalid argument object")
            if "contact_id" in spec.request.model_fields:
                verified = self._session.verified_contact_id
                if verified is None and spec.request.model_fields["contact_id"].is_required():
                    raise ToolError("verification_required")
                if verified is not None:
                    values["contact_id"] = verified
            return spec, spec.request.model_validate(values)
        except ToolError:
            raise
        except (ValueError, RecursionError):
            raise ToolError("invalid_arguments") from None

    def read(self, name: str, request: CRMModel) -> dict:
        if isinstance(request, KnowledgeArgs):
            hits = self._retriever.search(SearchRequest(
                business_id=self._session.business_id, **request.model_dump()
            ))
            return {"code": "ok", "facts": [
                {
                    "fact_id": hit.chunk.fact_id, "title": hit.chunk.title,
                    "content": hit.chunk.content, "category": hit.chunk.category,
                }
                for hit in hits if hit.chunk.business_id == self._session.business_id
            ]}
        return getattr(self._crm, name)(self._session, request).model_dump(mode="json")

    def propose(self, name: str, request: WriteRequest) -> PendingAction:
        preview = self._trusted.preview_action(self._session, request)
        if not preview.ok or preview.value is None:
            raise ToolError(preview.code)
        fingerprint, destination = preview.value
        return PendingAction(uuid4().hex, name, request, fingerprint, destination)

    def approve(self, pending: PendingAction, expired: Callable[[], bool]) -> Result:
        confirmed = self._trusted.confirm_action(
            self._session, pending.request, expected_fingerprint=pending.fingerprint, expired=expired,
        )
        if not confirmed.ok or confirmed.value is None:
            return Result(code=confirmed.code)
        return getattr(self._crm, pending.operation)(
            self._session, pending.request,
            WriteCredentials(idempotency_key=pending.id, confirmation_token=confirmed.value.token),
            expired=expired,
        )

    def opt_out(self, channel: str, scope: str, expired: Callable[[], bool]) -> Result:
        if self._session.verified_contact_id is None:
            raise ToolError("verification_required")
        try:
            request = RecordConsentRequest(
                contact_id=self._session.verified_contact_id, channel=channel,
                scope=scope, decision=ConsentDecision.REVOKED,
            )
        except ValidationError:
            raise ToolError("invalid_arguments") from None
        return self._crm.record_consent(
            self._session, request, WriteCredentials(idempotency_key=uuid4().hex), expired=expired,
        )
