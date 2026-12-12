"""Domain records and their field-level invariants."""

import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    StrictBool,
    StringConstraints,
    field_validator,
    model_validator,
)

RecordId = Annotated[
    str,
    StringConstraints(min_length=1, max_length=64, pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$"),
]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Phone = Annotated[str, StringConstraints(pattern=r"^\+[1-9][0-9]{1,14}$")]


def parse_timestamp(value: object) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    raise ValueError("timestamp must be an ISO 8601 string or a datetime")


Timestamp = Annotated[AwareDatetime, BeforeValidator(parse_timestamp)]


class FactCategory(StrEnum):
    SERVICE = "service"
    ELIGIBILITY = "eligibility"
    PROCESS = "process"
    SUPPORT = "support"


class PolicyCategory(StrEnum):
    COMMUNICATION = "communication"
    QUALIFICATION = "qualification"
    COMMERCIAL = "commercial"
    PRIVACY = "privacy"
    ESCALATION = "escalation"


class CallbackStatus(StrEnum):
    SCHEDULED = "scheduled"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class ConsentChannel(StrEnum):
    PHONE = "phone"
    EMAIL = "email"


class ConsentScope(StrEnum):
    CALLBACK = "callback"
    MARKETING = "marketing"


class ConsentDecision(StrEnum):
    GRANTED = "granted"
    DENIED = "denied"
    REVOKED = "revoked"


class HandoffStatus(StrEnum):
    OPEN = "open"
    RESOLVED = "resolved"


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    id: RecordId
    created_at: Timestamp


class _BusinessRecord(_Record):
    business_id: RecordId


class Business(_Record):
    name: Text
    description: Text


class KnowledgeFact(_BusinessRecord):
    category: FactCategory
    title: Text
    content: Text
    is_synthetic: StrictBool


class BusinessPolicy(_BusinessRecord):
    category: PolicyCategory
    title: Text
    rule: Text


class Contact(_BusinessRecord):
    name: Text
    email: Text | None = None
    phone: Phone | None = None

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str | None) -> str | None:
        if value is None:
            return None
        local, _, domain = value.partition("@")
        local_pattern = r"[A-Za-z0-9_+%'-]+(\.[A-Za-z0-9_+%'-]+)*"
        domain_label = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
        if (
            len(value) > 254
            or len(local) > 64
            or not re.fullmatch(local_pattern, local)
            or not re.fullmatch(rf"(?:{domain_label}\.)+{domain_label}", domain)
        ):
            raise ValueError("email must use the supported ASCII address format")
        return value

    @model_validator(mode="after")
    def require_contact_method(self) -> Self:
        if self.email is None and self.phone is None:
            raise ValueError("a contact requires an email or phone")
        return self


class Callback(_BusinessRecord):
    contact_id: RecordId
    scheduled_for: Timestamp
    status: CallbackStatus
    closed_at: Timestamp | None = None

    @model_validator(mode="after")
    def validate_lifecycle(self) -> Self:
        if self.scheduled_for < self.created_at:
            raise ValueError("scheduled_for cannot precede created_at")
        is_closed = self.status != CallbackStatus.SCHEDULED
        if (self.closed_at is not None) != is_closed:
            raise ValueError("closed_at is required exactly for completed or cancelled callbacks")
        if self.closed_at is not None and self.closed_at < self.created_at:
            raise ValueError("closed_at cannot precede created_at")
        return self


class Consent(_BusinessRecord):
    contact_id: RecordId
    channel: ConsentChannel
    scope: ConsentScope
    decision: ConsentDecision
    source: Text


class Handoff(_BusinessRecord):
    contact_id: RecordId | None = None
    reason: Text
    status: HandoffStatus
    resolved_at: Timestamp | None = None

    @model_validator(mode="after")
    def validate_lifecycle(self) -> Self:
        if (self.resolved_at is not None) != (self.status == HandoffStatus.RESOLVED):
            raise ValueError("resolved_at is required exactly when a handoff is resolved")
        if self.resolved_at is not None and self.resolved_at < self.created_at:
            raise ValueError("resolved_at cannot precede created_at")
        return self
